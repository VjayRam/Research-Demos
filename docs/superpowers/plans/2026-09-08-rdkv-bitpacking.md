# RDKV Real Bit-Packing Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Implement true sub-byte bit-packing (`{2, 4, 8}`-bit LSB-first) for both Zone A(K) and Zone A(V), split K's `b_k == 16` channels into unquantized `zone_k16`, add inline sub-byte unpacking to the fused Triton decode kernel, and update examples/benchmarks/READMEs with real measured compression and AC-power decode latency numbers.

**Architecture:** A standalone `rdkv/rdkv/bitpack.py` module provides pure-PyTorch `pack_bits`, `unpack_bits`, and `unpack_bits_2d` over `{2, 4, 8}`-bit integers. `rdkv/rdkv/trizone.py` replaces flat `int64` `zone_a_k` and unquantized `float32` `zone_a_v` tensors with `PackedSegment` dataclasses (per-column bit-packed `uint8` buffers plus per-channel affine `scale`/`zero_point`) and moves K's `b_k == 16` channels to `zone_k16`. Both `rdkv/rdkv/decode.py` (native reference) and `rdkv/rdkv/kernel/fused_decode.py` (CUDA/Triton inline bit-shift + mask without materializing a dequantized K tile) consume the new layout under the unchanged `packed_decode` dispatch API.

**Tech Stack:** Python >=3.10, PyTorch >=2.0, pytest, Triton >=3.0 (`triton-windows` >=3.7.0 on Windows) for the `kernel` extra.

**Spec:** [`docs/superpowers/specs/2026-09-08-rdkv-bitpacking-design.md`](../specs/2026-09-08-rdkv-bitpacking-design.md)

## Global Constraints

- `AllocationResult`, `RDKVAllocator`, and Phase 1 allocation math remain untouched (except threading `device=` on zero-init tensors in `mckp.py` and `pipeline.py`).
- `packed_decode(..., backend="native" | "kernel")` keeps its exact signature and CUDA-only runtime guard.
- Packing is per-column along the row axis, LSB-first within each byte (`{2, 4, 8}` bits). `bits=8` goes through `bitpack` uniformly.
- `bitpack.py` must have no Triton dependency and no `.item()` host-GPU sync calls.
- K's `b_k == 16` channels are stored unquantized in `PackedCache.zone_k16` (`float32`), and `b_k == 0` channels are stored as degenerate empty-`packed` `PackedSegment`s under `zone_a_k[0]`.
- The fused Triton kernel must unpack sub-byte K values inline inside `_fused_packed_score_kernel` (never materializing an unpacked or dequantized `(n_kept, d)` K tile on the host or in global memory), using `_BLOCK_N = 128` (a multiple of `8 // bits` for `bits in {2, 4, 8}`).
- On Windows, run Triton/CUDA tests (`test_kernel_backend.py`) and CUDA benchmarks outside the sandbox (`BypassSandbox: true`) due to `tcc.exe` DLL relocation errors inside the sandbox, and run latency benchmarks on AC power (`pstate=P0`).
- Out of scope: empirically calibrated `eps_u(b)` table and real per-model Q/K extraction in examples.

---

### Task 1: Cheap Cleanup (`mckp.py`, `pipeline.py`, `trizone.py`, `decode.py`)

**Files:**
- Modify: `rdkv/rdkv/mckp.py:65`
- Modify: `rdkv/rdkv/pipeline.py:79`
- Modify: `rdkv/rdkv/trizone.py:26,41`
- Modify: `rdkv/rdkv/decode.py:59,78,80,82-83`
- Test: `rdkv/tests/test_mckp.py`, `rdkv/tests/test_pipeline.py`

**Interfaces:**
- Consumes: existing `mckp_bisect`, `RDKVAllocator.allocate`, `pack_trizone`, `packed_decode`.
- Produces: device-consistent `b_star` / `b_k` / empty tensors and clean imports/docstrings.

- [ ] **Step 1: Add device-consistency regression tests if CUDA is available**

In `rdkv/tests/test_mckp.py` and `rdkv/tests/test_pipeline.py` (or verify CPU/CUDA device matching when `torch.cuda.is_available()`):

```python
def test_zero_target_budget_preserves_device():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    w = torch.tensor([1.0, 0.5, 0.25], device=device)
    sigma = torch.ones_like(w)
    b_star, _ = mckp_bisect(w, sigma, target_avg_bits=0.0, max_iter=0)
    assert b_star.device == w.device
```

- [ ] **Step 2: Apply cleanup edits**

1. `rdkv/rdkv/mckp.py`: change line 65 from `b_star = torch.zeros(n_units, dtype=torch.float32)` to:
   ```python
   b_star = torch.zeros(n_units, dtype=torch.float32, device=w.device)
   ```
2. `rdkv/rdkv/pipeline.py`: change line 79 from `b_k = torch.zeros(d, dtype=torch.long)` to:
   ```python
   b_k = torch.zeros(d, dtype=torch.long, device=q.device)
   ```
3. `rdkv/rdkv/trizone.py`: remove unused `field` from `from dataclasses import dataclass, field` -> `from dataclasses import dataclass`, and fix `"module docstring below"` -> `"module docstring above"`.
4. `rdkv/rdkv/decode.py`: remove unused `n_16bit` and `n_non16bit` (lines 82-83) and pass `device=q_tau.device` to `torch.empty(0, d, device=q_tau.device)` on lines 59, 78, 80.

- [ ] **Step 3: Run non-kernel tests to verify they pass**

Run: `.venv\Scripts\python.exe -m pytest rdkv\tests -k "not kernel_backend" -v`
Expected: PASS (all non-kernel tests pass).

- [ ] **Step 4: Commit**

```bash
git add rdkv/rdkv/mckp.py rdkv/rdkv/pipeline.py rdkv/rdkv/trizone.py rdkv/rdkv/decode.py rdkv/tests/test_mckp.py
git commit -m "fix(rdkv): thread device= on zero-init tensors and clean up unused code"
```

---

### Task 2: Generic Sub-Byte Bit-Packing (`rdkv/rdkv/bitpack.py`)

**Files:**
- Create: `rdkv/rdkv/bitpack.py`
- Create: `rdkv/tests/test_bitpack.py`

**Interfaces:**
- Produces:
  - `pack_bits(values: torch.Tensor, bits: int) -> torch.Tensor`
  - `unpack_bits(packed: torch.Tensor, bits: int, n: int) -> torch.Tensor`
  - `unpack_bits_2d(packed: torch.Tensor, bits: int, n_rows: int) -> torch.Tensor`

- [ ] **Step 1: Write failing tests in `rdkv/tests/test_bitpack.py`**

```python
import math
import pytest
import torch

from rdkv.bitpack import pack_bits, unpack_bits, unpack_bits_2d


@pytest.mark.parametrize("bits", [2, 4, 8])
@pytest.mark.parametrize("n", [0, 1, 2, 3, 4, 5, 7, 8, 13, 100])
def test_pack_unpack_roundtrip(bits, n):
    torch.manual_seed(bits * 100 + n)
    values = torch.randint(0, 2**bits, (n,), dtype=torch.int64)
    packed = pack_bits(values, bits)
    assert packed.dtype == torch.uint8
    assert packed.shape == (math.ceil(n * bits / 8),)
    unpacked = unpack_bits(packed, bits, n)
    assert unpacked.dtype == torch.int64
    assert unpacked.shape == (n,)
    assert torch.equal(unpacked, values)


def test_lsb_first_layout():
    # bits=2: [1, 2, 3, 0] -> (0<<6) | (3<<4) | (2<<2) | 1 = 0x39
    p2 = pack_bits(torch.tensor([1, 2, 3, 0], dtype=torch.int64), bits=2)
    assert p2.tolist() == [0x39]
    # bits=4: [0x5, 0xA] -> (0xA<<4) | 0x5 = 0xA5
    p4 = pack_bits(torch.tensor([0x5, 0xA], dtype=torch.int64), bits=4)
    assert p4.tolist() == [0xA5]


@pytest.mark.parametrize("bits", [2, 4, 8])
@pytest.mark.parametrize("n_rows", [0, 1, 5, 16])
def test_unpack_bits_2d_matches_columnwise(bits, n_rows):
    torch.manual_seed(42)
    n_cols = 5
    vals = torch.randint(0, 2**bits, (n_rows, n_cols), dtype=torch.int64)
    cols = [pack_bits(vals[:, c], bits) for c in range(n_cols)]
    packed_2d = torch.stack(cols, dim=1) if n_rows > 0 else torch.empty((0, n_cols), dtype=torch.uint8)
    unpacked_2d = unpack_bits_2d(packed_2d, bits, n_rows)
    assert unpacked_2d.dtype == torch.int64
    assert torch.equal(unpacked_2d, vals)


@pytest.mark.parametrize("bad_bits", [0, 1, 3, 16])
def test_invalid_bits_raises(bad_bits):
    with pytest.raises(ValueError):
        pack_bits(torch.tensor([0, 1], dtype=torch.int64), bad_bits)
    with pytest.raises(ValueError):
        unpack_bits(torch.tensor([0], dtype=torch.uint8), bad_bits, 1)


def test_cuda_roundtrip_when_available():
    if not torch.cuda.is_available():
        pytest.skip("CUDA not available")
    for bits in (2, 4, 8):
        vals = torch.randint(0, 2**bits, (37,), dtype=torch.int64, device="cuda")
        packed = pack_bits(vals, bits)
        assert packed.device.type == "cuda"
        unpacked = unpack_bits(packed, bits, 37)
        assert unpacked.device.type == "cuda"
        assert torch.equal(unpacked, vals)
```

- [ ] **Step 2: Run test to verify it fails**

Run: `.venv\Scripts\python.exe -m pytest rdkv\tests\test_bitpack.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'rdkv.bitpack'`.

- [ ] **Step 3: Implement `rdkv/rdkv/bitpack.py`**

```python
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

    per_byte = 8 // bits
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

    per_byte = 8 // bits
    mask = (1 << bits) - 1
    shifts = torch.arange(0, 8, bits, dtype=torch.int32, device=packed.device)
    # (n_bytes, per_byte, n_cols) -> (n_bytes * per_byte, n_cols)[:n_rows]
    unpacked = (packed.to(torch.int32).unsqueeze(1) >> shifts.view(1, -1, 1)) & mask
    return unpacked.reshape(-1, n_cols)[:n_rows].to(torch.int64)
```

- [ ] **Step 4: Run test to verify it passes**

Run: `.venv\Scripts\python.exe -m pytest rdkv\tests\test_bitpack.py -v`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add rdkv/rdkv/bitpack.py rdkv/tests/test_bitpack.py
git commit -m "feat(rdkv): add generic LSB-first sub-byte bit-packing module"
```

---

### Task 3: `PackedSegment` & Restructured `PackedCache` (`rdkv/rdkv/trizone.py`)

**Files:**
- Modify: `rdkv/rdkv/trizone.py`
- Modify: `rdkv/tests/test_trizone.py`

**Interfaces:**
- Consumes: `pack_bits` from `rdkv.bitpack`, `AllocationResult` from `rdkv.pipeline`.
- Produces:
  - `PackedSegment(packed, scale, zero_point, n_rows, bits)`
  - `PackedCache(zone_a_v, zone_a_k, zone_b_v, zone_b_token_idx, zone_b_mask, kept_token_idx, zone_a_v_token_idx, zone_k16, k16_channel_idx, k_channel_perm)`
  - `pack_trizone(k, v, allocation) -> PackedCache`
  - `packed_cache_bytes(packed: PackedCache) -> int`

- [ ] **Step 1: Update `rdkv/tests/test_trizone.py` with failing tests for the new structure**

Update tests for `PackedSegment` fields (`zone_a_v[bits]` is `PackedSegment`, `zone_a_k` is `dict[int, PackedSegment]` keyed `{0, 2, 4, 8}`, `zone_k16` holds exact unquantized `b_k == 16` K columns, `k16_channel_idx` holds their original channel indices, `b_k == 0` channels have empty `packed` tensor, `zone_a_v` actually quantizes & packs and unpacks close to original `v`).

- [ ] **Step 2: Run tests to verify they fail**

Run: `.venv\Scripts\python.exe -m pytest rdkv\tests\test_trizone.py -v`
Expected: FAIL (old `PackedCache` schema has no `zone_k16` / `PackedSegment`).

- [ ] **Step 3: Implement `PackedSegment`, restructured `PackedCache`, `pack_trizone`, and `packed_cache_bytes` in `rdkv/rdkv/trizone.py`**

Key behaviors:
- `_ZONE_A_V_BITS = (2, 4, 8)` and `_ZONE_A_K_BITS = (0, 2, 4, 8)`.
- `k_channel_perm = torch.argsort(allocation.b_k, stable=True)`.
- Split `k_kept_permuted` channels by `b_k_sorted`:
  - For `bits in (0, 2, 4, 8)`: build `PackedSegment` via `_pack_segment(k_kept_permuted[:, mask], bits)`.
  - For `bits == 16`: `zone_k16 = k_kept_permuted[:, mask16]`, `k16_channel_idx = k_channel_perm[mask16]`.
- For `bits in (2, 4, 8)` on V: build `PackedSegment` via `_pack_segment(v[idx], bits)`.
- `packed_cache_bytes(packed)` sums `seg.packed.numel() * seg.packed.element_size() + seg.scale.numel() * seg.scale.element_size() + seg.zero_point.numel() * seg.zero_point.element_size()` across `zone_a_k` and `zone_a_v`, plus `packed.zone_b_v.numel() * 2 + packed.zone_k16.numel() * 2` (FP16-equivalent bytes for retained Zone B(V) and Zone K16).

- [ ] **Step 4: Run `test_trizone.py` to verify all tests pass**

Run: `.venv\Scripts\python.exe -m pytest rdkv\tests\test_trizone.py -v`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add rdkv/rdkv/trizone.py rdkv/tests/test_trizone.py
git commit -m "feat(rdkv): bit-pack Zone A(K) and Zone A(V) into PackedSegment and split zone_k16"
```

---

### Task 4: Native Packed Decode (`rdkv/rdkv/decode.py`)

**Files:**
- Modify: `rdkv/rdkv/decode.py`
- Modify: `rdkv/tests/test_decode.py`

**Interfaces:**
- Consumes: `unpack_bits_2d` from `rdkv.bitpack`, `PackedCache`/`PackedSegment` from `rdkv.trizone`.
- Produces: updated `packed_decode(..., backend="native")` matching the new `PackedCache`.

- [ ] **Step 1: Update `rdkv/tests/test_decode.py`**

- Rewrite `test_multiple_zone_a_v_bitwidths_keep_k_v_aligned_per_token` to use exact quantization-grid values in `{0.0, 1.0, 2.0, 3.0}` (spanning `{2, 4, 8, 16}` bits with distinct rows so misalignment breaks output) and pass through `pack_trizone` with zero quantization error, asserting `atol=1e-4`.
- Add `test_packed_decode_handles_zero_and_16bit_k_channels` with `b_k = [0, 2, 4, 8, 16]` verifying exact match to full-precision reference where 0-bit K channels are zeroed.

- [ ] **Step 2: Run `test_decode.py` to verify it fails**

Run: `.venv\Scripts\python.exe -m pytest rdkv\tests\test_decode.py -v`
Expected: FAIL against old `decode.py`.

- [ ] **Step 3: Update `rdkv/rdkv/decode.py`**

- Reconstruct `k_zone_a` by iterating `bits in (0, 2, 4, 8)` in `packed.zone_a_k` (zero tensor for `bits == 0`, `unpack_bits_2d` + affine dequant for `2, 4, 8`), appending `packed.zone_k16` if `shape[1] > 0`, concatenating along `dim=1`, and applying `inv_perm = torch.argsort(packed.k_channel_perm)`.
- Reconstruct each non-empty `PackedSegment` in `packed.zone_a_v` via `unpack_bits_2d(seg.packed, bits, seg.n_rows).to(q_tau.dtype) * seg.scale + seg.zero_point` and gather matching K rows via `torch.searchsorted(packed.kept_token_idx, packed.zone_a_v_token_idx[bits])`.

- [ ] **Step 4: Run all non-kernel tests to verify they pass**

Run: `.venv\Scripts\python.exe -m pytest rdkv\tests -k "not kernel_backend" -v`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add rdkv/rdkv/decode.py rdkv/tests/test_decode.py
git commit -m "feat(rdkv): update native packed_decode to unpack PackedSegments and zone_k16"
```

---

### Task 5: Fused Triton Packed-Decode Kernel (`rdkv/rdkv/kernel/fused_decode.py`)

**Files:**
- Modify: `rdkv/rdkv/kernel/fused_decode.py`
- Modify: `rdkv/tests/test_kernel_backend.py`

**Interfaces:**
- Consumes: `PackedCache`, `PackedSegment`, `unpack_bits_2d`.
- Produces: `_load_unpacked_tile`, `_triton_unpack_segment`, `_fused_packed_score_kernel`, `_fused_zone_a_scores`, `fused_packed_decode`.

- [ ] **Step 1: Update `rdkv/tests/test_kernel_backend.py`**

- Add `test_triton_in_kernel_unpack_matches_bitpack_reference` (`bits in (2, 4, 8)`, `n_rows in (1, 5, 13, 129, 260)`, `n_cols in (1, 7, 16, 64)`) verifying `_triton_unpack_segment(seg)` equals `unpack_bits_2d(seg.packed, bits, seg.n_rows)`.
- Update `test_fused_kernel_does_not_materialize_dequantized_k_tile` to read `n_kept = packed.kept_token_idx.shape[0]`.
- Add `test_fused_kernel_parity_with_0bit_and_16bit_k_channels` testing `b_k` containing `{0, 2, 4, 8, 16}` and non-multiple-of-4 `n_kept` (e.g. `T=47`).

- [ ] **Step 2: Run kernel tests (`BypassSandbox: true`) to verify they fail**

Run: `.venv\Scripts\python.exe -m pytest rdkv\tests\test_kernel_backend.py -v` (`BypassSandbox: true`)
Expected: FAIL (`_triton_unpack_segment` missing / old `zone_a_k.shape` error).

- [ ] **Step 3: Implement inline Triton sub-byte unpacking in `rdkv/rdkv/kernel/fused_decode.py`**

- Implement `_load_unpacked_tile` `@triton.jit` helper, `_unpack_segment_kernel` + `_triton_unpack_segment`, and `_fused_packed_score_kernel` (accumulating each `{2, 4, 8}`-bit K segment's score contribution into `scores_ptr` with `_BLOCK_N = 128`).
- In `_fused_zone_a_scores(q_tau, packed)`: loop over `bits in (0, 2, 4, 8)`, slice `q_permuted[col_offset : col_offset + n_cols]`, launch `_fused_packed_score_kernel` for non-empty `{2, 4, 8}` segments, and add `packed.zone_k16.to(device) @ q_tau[packed.k16_channel_idx]` when `zone_k16.shape[1] > 0`.
- In `fused_packed_decode`: unpack each non-empty `zone_a_v` `PackedSegment` via `unpack_bits_2d` + affine dequant.

- [ ] **Step 4: Run full `rdkv` test suite (`BypassSandbox: true`) to verify all pass**

Run: `.venv\Scripts\python.exe -m pytest rdkv\tests -v` (`BypassSandbox: true`)
Expected: PASS (all tests pass, 0 failures, 0 skipped CUDA tests).

- [ ] **Step 5: Commit**

```bash
git add rdkv/rdkv/kernel/fused_decode.py rdkv/tests/test_kernel_backend.py
git commit -m "feat(rdkv): unpack sub-byte K segments inline in fused Triton decode kernel"
```

---

### Task 6: Update Examples, Re-Run Benchmarks (AC Power), Update READMEs

**Files:**
- Modify: `rdkv/examples/packed_decode_demo.py`
- Modify: `rdkv/examples/run_allocation_sweep.py`
- Modify: `rdkv/README.md`
- Modify: `README.md`

- [ ] **Step 1: Update `packed_decode_demo.py` and `run_allocation_sweep.py`**

- `packed_decode_demo.py`: use `packed_cache_bytes(packed)` vs `fp16_bytes = T * d * 2 * 2`, print real measured compression, remove the aspirational/illustrative disclaimer.
- `run_allocation_sweep.py`: generate `v = torch.randn(T, d)` with fixed seed, call `pack_trizone(k, v, result)`, compute real compression `fp16_bytes / max(packed_cache_bytes(packed), 1)`, rename CSV column `compression_x_illustrative` -> `compression_x`, remove the illustrative disclaimer.

- [ ] **Step 2: Verify AC power & run benchmarks (`BypassSandbox: true`)**

1. Check `(Get-CimInstance Win32_Battery).BatteryStatus` and `nvidia-smi --query-gpu=pstate --format=csv,noheader`.
2. Run:
   - `.venv\Scripts\python.exe rdkv\examples\packed_decode_demo.py --model sshleifer/tiny-gpt2 --b-tok 4.0`
   - `.venv\Scripts\python.exe rdkv\examples\run_allocation_sweep.py --model sshleifer/tiny-gpt2 --b-tok-values 0.25 0.5 1 2 4 8 16 --layer 0`
   - `.venv\Scripts\python.exe rdkv\examples\run_perf_benchmark.py --repeats 50` (8 runs or per README protocol if practical, with AC power verified).

- [ ] **Step 3: Update `rdkv/README.md` and `README.md`**

- Remove the "Disclosed gap (Zone A(V))" and "illustrative" compression caveats.
- Update the allocation sweep table and decode latency benchmark table with the new measured numbers.

- [ ] **Step 4: Run full test suite (`BypassSandbox: true`) and check `git status`**

Run: `.venv\Scripts\python.exe -m pytest rdkv\tests -v` (`BypassSandbox: true`)
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add rdkv/examples/packed_decode_demo.py rdkv/examples/run_allocation_sweep.py rdkv/README.md README.md
git commit -m "docs(rdkv): update examples, measured benchmarks, and READMEs for real bit-packing"
```
