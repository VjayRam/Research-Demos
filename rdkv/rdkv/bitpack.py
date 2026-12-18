"""Generic LSB-first sub-byte bit-packing for {2, 4, 8}-bit integer tensors.

Pure PyTorch integer bit manipulation; works identically on CPU and CUDA
without Triton or host-device synchronization.
"""

import torch

_VALID_BITS = (2, 4, 8)


def _validate_bits(bits: int) -> None:
    if bits not in _VALID_BITS:
        raise ValueError(f"bits must be one of {_VALID_BITS}, got {bits!r}")


def pack_bits(values: torch.Tensor, bits: int) -> torch.Tensor:
    """Pack a 1-D integer tensor with values in [0, 2**bits) into uint8 bytes.

    Packing order is LSB-first within each byte; trailing unused slots in the
    final byte are zero-padded when len(values) is not a multiple of (8 // bits).
    """
    _validate_bits(bits)
    if values.ndim != 1:
        raise ValueError(f"values must be 1-D, got shape {tuple(values.shape)}")
    n = values.shape[0]
    if n == 0:
        return torch.empty(0, dtype=torch.uint8, device=values.device)
    if bits == 8:
        return values.to(torch.uint8).contiguous()

    per_byte = 8 // bits
    rem = n % per_byte
    if rem != 0:
        pad = per_byte - rem
        values = torch.cat([values, torch.zeros(pad, dtype=values.dtype, device=values.device)])
    grouped = values.to(torch.uint8).view(-1, per_byte)
    shifts = torch.arange(0, 8, bits, dtype=torch.uint8, device=values.device)
    packed = torch.zeros(grouped.shape[0], dtype=torch.uint8, device=values.device)
    for k in range(per_byte):
        packed = packed | (grouped[:, k] << shifts[k])
    return packed


def unpack_bits(packed: torch.Tensor, bits: int, n: int) -> torch.Tensor:
    """Inverse of pack_bits: unpack `n` values from a 1-D uint8 tensor."""
    _validate_bits(bits)
    if packed.ndim != 1:
        raise ValueError(f"packed must be 1-D, got shape {tuple(packed.shape)}")
    if n < 0:
        raise ValueError(f"n must be non-negative, got {n}")
    if n == 0:
        return torch.empty(0, dtype=torch.int64, device=packed.device)
    if bits == 8:
        return packed[:n].to(torch.int64)

    mask = (1 << bits) - 1
    shifts = torch.arange(0, 8, bits, dtype=torch.int32, device=packed.device)
    unpacked = (packed.to(torch.int32).unsqueeze(1) >> shifts.unsqueeze(0)) & mask
    return unpacked.reshape(-1)[:n].to(torch.int64)


def unpack_bits_2d(packed: torch.Tensor, bits: int, n_rows: int) -> torch.Tensor:
    """Vectorized column-wise inverse of packing each column with pack_bits.

    packed: (ceil(n_rows * bits / 8), n_cols) uint8.
    Returns: (n_rows, n_cols) int64.
    """
    _validate_bits(bits)
    if packed.ndim != 2:
        raise ValueError(f"packed must be 2-D, got shape {tuple(packed.shape)}")
    if n_rows < 0:
        raise ValueError(f"n_rows must be non-negative, got {n_rows}")
    n_cols = packed.shape[1]
    if n_rows == 0 or n_cols == 0:
        return torch.empty((n_rows, n_cols), dtype=torch.int64, device=packed.device)
    if bits == 8:
        return packed[:n_rows].to(torch.int64)

    mask = (1 << bits) - 1
    shifts = torch.arange(0, 8, bits, dtype=torch.int32, device=packed.device)
    unpacked = (packed.to(torch.int32).unsqueeze(1) >> shifts.view(1, -1, 1)) & mask
    return unpacked.reshape(-1, n_cols)[:n_rows].to(torch.int64)
