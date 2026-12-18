"""Algorithm 1 Stage 4 (spec Sec 8/9): TriZone packing.

Packs a prefill K/V cache plus an Sec 7 AllocationResult into three storage
zones:

  Zone A -- old cache: retained K rows from T_kept split by per-channel
    bit-width into {0, 2, 4, 8}-bit per-column PackedSegments (plus
    unquantized b_k == 16 channels in zone_k16), and V rows with b_v in
    {2, 4, 8} quantized per-channel and byte-packed into PackedSegments.
  Zone B -- FP16, retained: V rows with b_v == 16. Their K rows still
    live in Zone A (K bit-widths follow the independent per-channel
    allocation, not b_v).
  Zone C -- FP16, new decode tokens -- NOT produced here. Zone C grows
    one entry per decode step and is owned by the decode loop
    (rdkv.decode), not by this one-shot post-prefill packing step.

This is memory-layout bookkeeping: it runs in plain PyTorch on CPU or GPU
and requires no Triton kernel.
"""

from dataclasses import dataclass

import torch

from .bitpack import pack_bits, unpack_bits_2d
from .pipeline import AllocationResult

_ZONE_A_V_BITS = (2, 4, 8)
_ZONE_A_K_BITS = (0, 2, 4, 8)


@dataclass
class PackedSegment:
    """One bit-width's worth of quantized, per-column bit-packed rows."""

    packed: torch.Tensor  # (ceil(n_rows * bits / 8), n_cols) uint8 (or (0, n_cols) for bits == 0)
    scale: torch.Tensor  # (n_cols,) float32 per-channel affine scale
    zero_point: torch.Tensor  # (n_cols,) float32 per-channel affine zero-point (original value units)
    n_rows: int  # exact row count (packed may be byte-padded)
    bits: int  # 0, 2, 4, or 8


@dataclass
class PackedCache:
    zone_a_v: dict[int, PackedSegment]  # bit_width in {2,4,8} -> segment (n_cols == d)
    zone_a_k: dict[int, PackedSegment]  # bit_width in {0,2,4,8} -> segment over a K-channel subset
    zone_b_v: torch.Tensor  # (n_16bit, d) FP16-equivalent retained V rows
    zone_b_token_idx: torch.Tensor  # original token indices of Zone B rows
    zone_b_mask: torch.Tensor  # (n_kept,) bool, True where the kept token is 16-bit (Zone B)
    kept_token_idx: torch.Tensor  # (n_kept,) ascending original token indices
    zone_a_v_token_idx: dict[int, torch.Tensor]  # bit_width -> original token indices for that zone_a_v segment
    zone_k16: torch.Tensor  # (n_kept, n_16bit_channels) unquantized retained K channels (b_k == 16)
    k16_channel_idx: torch.Tensor  # (n_16bit_channels,) original pre-permutation channel indices
    k_channel_perm: torch.Tensor  # (d,) permutation applied to K's channel axis (ascending by b_k)


def _affine_quantize_channel(col: torch.Tensor, bits: int) -> tuple[torch.Tensor, float, float]:
    """Per-channel affine (asymmetric) quantization: k_hat = s*k_tilde + z.
    Returns (quantized_int_tensor, scale, zero_point) such that
    dequant = quantized * scale + zero_point approximately reconstructs col.
    """
    if bits <= 0 or col.numel() == 0:
        return torch.zeros_like(col, dtype=torch.int64), 1.0, 0.0
    lo, hi = col.min().item(), col.max().item()
    if hi - lo < 1e-12:
        return torch.zeros_like(col, dtype=torch.int64), 1.0, lo
    n_levels = 2**bits
    scale = (hi - lo) / (n_levels - 1)
    zero_point = lo
    quantized = torch.clamp(torch.round((col - zero_point) / scale), 0, n_levels - 1).long()
    return quantized, scale, zero_point


def _pack_segment(tensor_2d: torch.Tensor, bits: int) -> PackedSegment:
    """Affine-quantize each column of tensor_2d and bit-pack along the row axis."""
    n_rows, n_cols = tensor_2d.shape
    device = tensor_2d.device
    if bits == 0:
        return PackedSegment(
            packed=torch.empty((0, n_cols), dtype=torch.uint8, device=device),
            scale=torch.zeros(n_cols, dtype=torch.float32, device=device),
            zero_point=torch.zeros(n_cols, dtype=torch.float32, device=device),
            n_rows=n_rows,
            bits=0,
        )
    if n_rows == 0 or n_cols == 0:
        return PackedSegment(
            packed=torch.empty((0, n_cols), dtype=torch.uint8, device=device),
            scale=torch.ones(n_cols, dtype=torch.float32, device=device),
            zero_point=torch.zeros(n_cols, dtype=torch.float32, device=device),
            n_rows=n_rows,
            bits=bits,
        )

    scale = torch.ones(n_cols, dtype=torch.float32, device=device)
    zero_point = torch.zeros(n_cols, dtype=torch.float32, device=device)
    packed_cols = []
    for c in range(n_cols):
        quantized, s, z = _affine_quantize_channel(tensor_2d[:, c], bits)
        packed_cols.append(pack_bits(quantized, bits))
        scale[c] = s
        zero_point[c] = z
    return PackedSegment(
        packed=torch.stack(packed_cols, dim=1),
        scale=scale,
        zero_point=zero_point,
        n_rows=n_rows,
        bits=bits,
    )


def pack_trizone(k: torch.Tensor, v: torch.Tensor, allocation: AllocationResult) -> PackedCache:
    """k, v: (T, d) prefill K/V cache for one (layer, head) pair."""
    kept = allocation.kept_tokens
    b_v_kept = allocation.b_v[kept]

    # Zone B: V rows with b_v == 16.
    zone_b_mask = b_v_kept == 16
    zone_b_token_idx = kept[zone_b_mask]
    zone_b_v = v[zone_b_token_idx]

    # Zone A(V): kept, non-16-bit V rows, quantized and packed per bit-width.
    zone_a_v: dict[int, PackedSegment] = {}
    zone_a_v_token_idx: dict[int, torch.Tensor] = {}
    for bits in _ZONE_A_V_BITS:
        mask = b_v_kept == bits
        idx = kept[mask]
        zone_a_v[bits] = _pack_segment(v[idx], bits)
        zone_a_v_token_idx[bits] = idx

    # Zone A(K) + Zone K16: kept tokens' K rows, channels sorted by b_k ascending.
    k_channel_perm = torch.argsort(allocation.b_k, stable=True)
    k_kept_permuted = k[kept][:, k_channel_perm]  # (n_kept, d)
    b_k_sorted = allocation.b_k[k_channel_perm]

    zone_a_k: dict[int, PackedSegment] = {}
    for bits in _ZONE_A_K_BITS:
        col_mask = b_k_sorted == bits
        zone_a_k[bits] = _pack_segment(k_kept_permuted[:, col_mask], bits)

    mask16 = b_k_sorted == 16
    zone_k16 = k_kept_permuted[:, mask16]
    k16_channel_idx = k_channel_perm[mask16]

    return PackedCache(
        zone_a_v=zone_a_v,
        zone_a_k=zone_a_k,
        zone_b_v=zone_b_v,
        zone_b_token_idx=zone_b_token_idx,
        zone_b_mask=zone_b_mask,
        kept_token_idx=kept,
        zone_a_v_token_idx=zone_a_v_token_idx,
        zone_k16=zone_k16,
        k16_channel_idx=k16_channel_idx,
        k_channel_perm=k_channel_perm,
    )


def unpack_segment(seg: PackedSegment, dtype: torch.dtype = torch.float32) -> torch.Tensor:
    """Unpack and affine-dequantize a PackedSegment into a dense 2-D tensor."""
    n_cols = seg.scale.shape[0]
    device = seg.scale.device
    if seg.bits == 0:
        return torch.zeros((seg.n_rows, n_cols), dtype=dtype, device=device)
    if seg.n_rows == 0 or n_cols == 0:
        return torch.empty((seg.n_rows, n_cols), dtype=dtype, device=device)
    unpacked = unpack_bits_2d(seg.packed, seg.bits, seg.n_rows).to(dtype)
    return unpacked * seg.scale.to(dtype) + seg.zero_point.to(dtype)


def packed_cache_bytes(packed: PackedCache) -> int:
    """Return measured storage bytes for a PackedCache (packed Zone A + FP16 Zone B / K16)."""
    total = 0
    for seg in list(packed.zone_a_k.values()) + list(packed.zone_a_v.values()):
        if seg.bits > 0 and seg.n_rows > 0 and seg.scale.numel() > 0:
            total += seg.packed.numel() * seg.packed.element_size()
            total += seg.scale.numel() * seg.scale.element_size()
            total += seg.zero_point.numel() * seg.zero_point.element_size()
    # Zone B(V) and Zone K16 represent FP16-retained values (2 bytes per element).
    total += packed.zone_b_v.numel() * 2
    total += packed.zone_k16.numel() * 2
    return total
