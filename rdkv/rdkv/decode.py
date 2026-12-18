"""Eq. (7) (spec Sec 8): packed-decode output decomposition.

    o_tau = sum_{t in T_kept \\ T_V16} a_{tau,t} * v_hat_t   (Zone A, quantized V)
          + sum_{t in T_V16}           a_{tau,t} * v_t       (Zone B, FP16 retained)
          + sum_{t in T_new}           a_{tau,t} * v_t       (Zone C, FP16 new)

This module is the NATIVE reference implementation: it unpacks and
dequantizes Zone A's K rows into a real tensor before computing attention
scores. This is intentional here (correctness reference for the fused
kernel to be checked against) but is exactly what rdkv.kernel.fused_decode
must NOT do -- the whole point of Sec 8's algebraic rewrite is to never
materialize a dequantized FP16 K tile in the fast path.
"""

import torch

from .trizone import PackedCache, unpack_segment


def packed_decode(
    packed: PackedCache,
    q_tau: torch.Tensor,
    k_new: torch.Tensor,
    v_new: torch.Tensor,
    sqrt_d: float,
    backend: str = "native",
) -> torch.Tensor:
    """q_tau: (d,) query for this decode step. k_new, v_new: (n_new, d) --
    Zone C, the new tokens generated since the last packing (n_new >= 1,
    the current step's own token at minimum). Returns o_tau: (d,).

    backend: "native" (default, this module's own unpack-dequantize-then-matmul
    reference) or "kernel" (GPU-only, fuses Zone A's K unpack + dequantization
    into the score computation -- see rdkv.kernel.fused_decode).
    """
    if backend not in ("native", "kernel"):
        raise ValueError(f"backend must be 'native' or 'kernel', got {backend!r}")
    if backend == "kernel":
        from .kernel._require import require_kernel_backend

        device = "cuda" if q_tau.is_cuda else "cpu"
        require_kernel_backend(device)
        from .kernel.fused_decode import fused_packed_decode

        return fused_packed_decode(packed, q_tau, k_new, v_new, sqrt_d)

    d = q_tau.shape[0]
    device = q_tau.device
    dtype = q_tau.dtype
    n_kept = packed.kept_token_idx.shape[0]

    # Reconstruct Zone A's K rows (native reference -- see module docstring
    # for why this is NOT how the fused kernel does it).
    if n_kept > 0:
        k_parts = []
        for bits in (0, 2, 4, 8):
            seg = packed.zone_a_k[bits]
            if seg.scale.shape[0] == 0:
                continue
            k_parts.append(unpack_segment(seg, dtype=dtype).to(device))
        if packed.zone_k16.shape[1] > 0:
            k_parts.append(packed.zone_k16.to(device=device, dtype=dtype))
        k_zone_a_permuted = torch.cat(k_parts, dim=1)
        # Undo the channel permutation applied at packing time so scores
        # align with q_tau's original channel order.
        inv_perm = torch.argsort(packed.k_channel_perm)
        k_zone_a = k_zone_a_permuted[:, inv_perm]
    else:
        k_zone_a = torch.empty(0, d, device=device, dtype=dtype)

    # Zone A's V rows: unpack each {2,4,8}-bit sub-segment and concatenate in
    # the dict's iteration order. Gather matching K rows in the SAME order via
    # searchsorted so K and V stay aligned per original token.
    zone_a_v_parts = []
    k_for_zone_a_v_parts = []
    for bits, seg in packed.zone_a_v.items():
        if seg.n_rows == 0:
            continue
        zone_a_v_parts.append(unpack_segment(seg, dtype=dtype).to(device))
        rows = torch.searchsorted(packed.kept_token_idx, packed.zone_a_v_token_idx[bits])
        k_for_zone_a_v_parts.append(k_zone_a[rows])
    v_zone_a = (
        torch.cat(zone_a_v_parts, dim=0)
        if zone_a_v_parts
        else torch.empty(0, d, device=device, dtype=dtype)
    )
    k_for_zone_a_v = (
        torch.cat(k_for_zone_a_v_parts, dim=0)
        if k_for_zone_a_v_parts
        else torch.empty(0, d, device=device, dtype=dtype)
    )
    non16_selector = _non16bit_row_selector(packed)

    scores_parts = []
    values_parts = []

    if v_zone_a.shape[0] > 0:
        scores_a = (q_tau @ k_for_zone_a_v.T) / sqrt_d
        scores_parts.append(scores_a)
        values_parts.append(v_zone_a)

    if packed.zone_b_v.shape[0] > 0:
        k_zone_b = k_zone_a[~non16_selector]
        scores_b = (q_tau @ k_zone_b.T) / sqrt_d
        scores_parts.append(scores_b)
        values_parts.append(packed.zone_b_v)

    scores_c = (q_tau @ k_new.T) / sqrt_d
    scores_parts.append(scores_c)
    values_parts.append(v_new)

    all_scores = torch.cat(scores_parts, dim=0)
    all_values = torch.cat(values_parts, dim=0)
    all_weights = torch.softmax(all_scores, dim=0)

    return all_weights @ all_values


def _non16bit_row_selector(packed: PackedCache) -> torch.Tensor:
    """Boolean mask over kept_token_idx selecting the non-16-bit-V kept
    tokens (Zone A's K rows cover every kept token; only the subset with
    b_v != 16 pairs with Zone A's V sub-segments)."""
    return ~packed.zone_b_mask
