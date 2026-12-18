"""Fused Triton kernel for RDKV's packed decode (spec Sec 8).

Fuses Zone A's sub-byte unpacking and algebraic K dequantization directly
into the attention score computation:

    q_tau^T k_hat_t = sum_c (s_c * q_{tau,c}) * k_tilde_{t,c} + bias

where k_hat_{t,c} = s_c * k_tilde_{t,c} + z_c is the per-channel affine
dequantization used by rdkv.trizone.pack_trizone, and k_tilde_{t,c} is
stored bit-packed in {2, 4, 8}-bit PackedSegments (with b_k == 16 channels
stored unquantized in zone_k16 and b_k == 0 channels omitted).
Sub-byte values are unpacked inline in registers inside the Triton kernel
from the packed uint8 buffer, never materializing an unpacked integer or
dequantized FP16/FP32 (n_kept, d) K tile in global memory.
"""

import torch
import triton
import triton.language as tl

from ..trizone import PackedSegment, unpack_segment

# Multiple of 8 // bits for every supported bit-width in {2, 4, 8} so no
# block boundary splits a packed byte across programs.
_BLOCK_N = 128


@triton.jit
def _load_unpacked_tile(
    packed_ptr,
    offs_n,
    offs_d,
    stride_row,
    stride_col,
    mask_2d,
    BITS: tl.constexpr,
    PER_BYTE: tl.constexpr,
    MASK: tl.constexpr,
):
    """Load a (BLOCK_N, BLOCK_D) tile from a per-column bit-packed uint8
    buffer and unpack LSB-first sub-byte integers in registers."""
    byte_row = offs_n // PER_BYTE
    bit_shift = (offs_n % PER_BYTE) * BITS
    raw_bytes = tl.load(
        packed_ptr + byte_row[:, None] * stride_row + offs_d[None, :] * stride_col,
        mask=mask_2d,
        other=0,
    )
    return (raw_bytes.to(tl.int32) >> bit_shift[:, None]) & MASK


@triton.jit
def _unpack_segment_kernel(
    packed_ptr,
    out_ptr,
    stride_packed_row,
    stride_packed_col,
    stride_out_row,
    stride_out_col,
    N,
    D_SEG: tl.constexpr,
    BITS: tl.constexpr,
    PER_BYTE: tl.constexpr,
    MASK: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    """Reference/test kernel isolating inline Triton sub-byte unpacking."""
    pid_n = tl.program_id(0)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_d = tl.arange(0, BLOCK_D)
    mask_n = offs_n < N
    mask_d = offs_d < D_SEG
    mask_2d = mask_n[:, None] & mask_d[None, :]

    unpacked = _load_unpacked_tile(
        packed_ptr,
        offs_n,
        offs_d,
        stride_packed_row,
        stride_packed_col,
        mask_2d,
        BITS=BITS,
        PER_BYTE=PER_BYTE,
        MASK=MASK,
    )
    tl.store(
        out_ptr + offs_n[:, None] * stride_out_row + offs_d[None, :] * stride_out_col,
        unpacked.to(tl.int64),
        mask=mask_2d,
    )


def _triton_unpack_segment(seg: PackedSegment) -> torch.Tensor:
    """Unpack a PackedSegment on CUDA using Triton's inline _load_unpacked_tile."""
    n_rows = seg.n_rows
    n_cols = seg.scale.shape[0]
    device = seg.packed.device
    if seg.bits == 0:
        return torch.zeros((n_rows, n_cols), dtype=torch.int64, device=device)
    if n_rows == 0 or n_cols == 0:
        return torch.empty((n_rows, n_cols), dtype=torch.int64, device=device)

    packed_buf = seg.packed.contiguous()
    out = torch.empty((n_rows, n_cols), dtype=torch.int64, device=device)
    per_byte = 8 // seg.bits
    mask = (1 << seg.bits) - 1
    block_d = triton.next_power_of_2(n_cols)
    grid = (triton.cdiv(n_rows, _BLOCK_N),)

    _unpack_segment_kernel[grid](
        packed_buf,
        out,
        packed_buf.stride(0),
        packed_buf.stride(1),
        out.stride(0),
        out.stride(1),
        n_rows,
        D_SEG=n_cols,
        BITS=seg.bits,
        PER_BYTE=per_byte,
        MASK=mask,
        BLOCK_N=_BLOCK_N,
        BLOCK_D=block_d,
    )
    return out


@triton.jit
def _fused_packed_score_kernel(
    q_scaled_ptr,
    packed_ptr,
    bias_ptr,
    scores_ptr,
    stride_row,
    stride_col,
    N,
    D_SEG: tl.constexpr,
    BITS: tl.constexpr,
    PER_BYTE: tl.constexpr,
    MASK: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    """Accumulate seg_score[n] = sum_d q_scaled[d] * k_tilde[n, d] + bias
    into scores_ptr[n], unpacking sub-byte k_tilde values inline in registers."""
    pid_n = tl.program_id(0)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_d = tl.arange(0, BLOCK_D)
    mask_n = offs_n < N
    mask_d = offs_d < D_SEG
    mask_2d = mask_n[:, None] & mask_d[None, :]

    q_scaled = tl.load(q_scaled_ptr + offs_d, mask=mask_d, other=0.0)
    k_tilde_int = _load_unpacked_tile(
        packed_ptr,
        offs_n,
        offs_d,
        stride_row,
        stride_col,
        mask_2d,
        BITS=BITS,
        PER_BYTE=PER_BYTE,
        MASK=MASK,
    )
    k_tilde = k_tilde_int.to(tl.float32)
    bias = tl.load(bias_ptr)

    raw_score = tl.sum(k_tilde * q_scaled[None, :], axis=1)
    prev = tl.load(scores_ptr + offs_n, mask=mask_n, other=0.0)
    tl.store(scores_ptr + offs_n, prev + raw_score + bias, mask=mask_n)


def _fused_zone_a_scores(q_tau: torch.Tensor, packed) -> torch.Tensor:
    """Compute Zone A's raw (pre-softmax, pre-sqrt_d) scores against ALL
    kept tokens' K rows, fusing sub-byte unpacking and dequantization."""
    n_kept = packed.kept_token_idx.shape[0]
    device = q_tau.device

    if n_kept == 0:
        return torch.empty(0, device=device, dtype=torch.float32)

    scores = torch.zeros(n_kept, device=device, dtype=torch.float32)
    q_permuted = q_tau[packed.k_channel_perm].float()

    col_offset = 0
    for bits in (0, 2, 4, 8):
        seg = packed.zone_a_k[bits]
        n_cols = seg.scale.shape[0]
        if n_cols == 0:
            continue
        if bits == 0:
            col_offset += n_cols
            continue

        q_seg = q_permuted[col_offset : col_offset + n_cols]
        col_offset += n_cols

        q_scaled = (q_seg * seg.scale.to(device=device, dtype=torch.float32)).contiguous()
        bias = (q_seg * seg.zero_point.to(device=device, dtype=torch.float32)).sum().reshape(1)
        packed_buf = seg.packed.to(device).contiguous()

        per_byte = 8 // bits
        mask = (1 << bits) - 1
        block_d = max(triton.next_power_of_2(n_cols), 2)
        grid = (triton.cdiv(n_kept, _BLOCK_N),)

        _fused_packed_score_kernel[grid](
            q_scaled,
            packed_buf,
            bias,
            scores,
            packed_buf.stride(0),
            packed_buf.stride(1),
            n_kept,
            D_SEG=n_cols,
            BITS=bits,
            PER_BYTE=per_byte,
            MASK=mask,
            BLOCK_N=_BLOCK_N,
            BLOCK_D=block_d,
        )

    if packed.zone_k16.shape[1] > 0:
        q_k16 = q_tau[packed.k16_channel_idx].float()
        scores = scores + (packed.zone_k16.to(device=device, dtype=torch.float32) @ q_k16)

    return scores


def fused_packed_decode(
    packed, q_tau: torch.Tensor, k_new: torch.Tensor, v_new: torch.Tensor, sqrt_d: float
) -> torch.Tensor:
    """GPU-only fused equivalent of rdkv.decode.packed_decode(..., backend="native")."""
    d = q_tau.shape[0]
    device = q_tau.device
    dtype = q_tau.dtype
    zone_a_scores = (_fused_zone_a_scores(q_tau, packed) / sqrt_d).to(dtype)

    zone_a_v_parts = []
    scores_for_zone_a_v_parts = []
    for bits, seg in packed.zone_a_v.items():
        if seg.n_rows == 0:
            continue
        zone_a_v_parts.append(unpack_segment(seg, dtype=dtype).to(device))
        rows = torch.searchsorted(packed.kept_token_idx, packed.zone_a_v_token_idx[bits])
        scores_for_zone_a_v_parts.append(zone_a_scores[rows])
    v_zone_a = (
        torch.cat(zone_a_v_parts, dim=0)
        if zone_a_v_parts
        else torch.empty(0, d, device=device, dtype=dtype)
    )
    scores_for_zone_a_v = (
        torch.cat(scores_for_zone_a_v_parts, dim=0)
        if scores_for_zone_a_v_parts
        else torch.empty(0, device=device, dtype=dtype)
    )

    scores_parts, values_parts = [], []
    if v_zone_a.shape[0] > 0:
        scores_parts.append(scores_for_zone_a_v)
        values_parts.append(v_zone_a)

    if packed.zone_b_v.shape[0] > 0:
        scores_zone_b = zone_a_scores[packed.zone_b_mask]
        scores_parts.append(scores_zone_b)
        values_parts.append(packed.zone_b_v)

    scores_c = (q_tau @ k_new.T) / sqrt_d
    scores_parts.append(scores_c)
    values_parts.append(v_new)

    all_scores = torch.cat(scores_parts, dim=0)
    all_values = torch.cat(values_parts, dim=0)
    all_weights = torch.softmax(all_scores, dim=0)
    return all_weights @ all_values
