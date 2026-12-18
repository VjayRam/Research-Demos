"""Correctness parity between the native and fused-kernel packed-decode
backends. Skipped entirely on machines without CUDA or without triton
installed -- the kernel backend is CUDA-only by design (spec Sec 8;
mirrors turbo-quant/tests/test_kernel_backend.py's pattern)."""

import math

import pytest
import torch

from rdkv.bitpack import unpack_bits_2d
from rdkv.decode import packed_decode
from rdkv.pipeline import AllocationResult
from rdkv.trizone import _pack_segment, pack_trizone

CUDA_AND_TRITON_AVAILABLE = torch.cuda.is_available()
if CUDA_AND_TRITON_AVAILABLE:
    try:
        import triton  # noqa: F401
    except ImportError:
        CUDA_AND_TRITON_AVAILABLE = False

requires_kernel_backend = pytest.mark.skipif(
    not CUDA_AND_TRITON_AVAILABLE, reason="kernel backend requires CUDA and triton"
)


def _random_packed_cache(T, d, device, b_k_pattern=(8, 4, 16, 2)):
    torch.manual_seed(0)
    k = torch.randn(T, d, device=device)
    v = torch.randn(T, d, device=device)
    b_v = torch.tensor([16, 8, 4, 2, 0] * (T // 5 + 1))[:T].to(device)
    b_k = torch.tensor(list(b_k_pattern) * (d // len(b_k_pattern) + 1))[:d].to(device)
    kept = torch.nonzero(b_v > 0, as_tuple=True)[0]
    allocation = AllocationResult(
        b_v=b_v,
        b_k=b_k,
        kept_tokens=kept,
        w_t=torch.ones_like(b_v, dtype=torch.float32),
        w_c=torch.ones_like(b_k, dtype=torch.float32),
    )
    return pack_trizone(k, v, allocation)


@requires_kernel_backend
@pytest.mark.parametrize("bits", [2, 4, 8])
@pytest.mark.parametrize("n_rows", [1, 5, 13, 129, 260])
@pytest.mark.parametrize("n_cols", [1, 7, 16, 64])
def test_triton_in_kernel_unpack_matches_bitpack_reference(bits, n_rows, n_cols):
    from rdkv.kernel.fused_decode import _triton_unpack_segment

    torch.manual_seed(bits * 1000 + n_rows * 10 + n_cols)
    x = torch.randn(n_rows, n_cols, device="cuda")
    seg = _pack_segment(x, bits)

    expected = unpack_bits_2d(seg.packed, bits, seg.n_rows)
    actual = _triton_unpack_segment(seg)
    assert actual.dtype == torch.int64
    assert torch.equal(actual, expected)


@requires_kernel_backend
def test_fused_kernel_matches_native_output():
    d = 64
    packed = _random_packed_cache(T=40, d=d, device="cuda")
    q_tau = torch.randn(d, device="cuda")
    k_new = torch.randn(2, d, device="cuda")
    v_new = torch.randn(2, d, device="cuda")
    sqrt_d = math.sqrt(d)

    native_out = packed_decode(packed, q_tau, k_new, v_new, sqrt_d, backend="native")
    kernel_out = packed_decode(packed, q_tau, k_new, v_new, sqrt_d, backend="kernel")

    assert torch.allclose(native_out, kernel_out, atol=1e-3)


@requires_kernel_backend
def test_fused_kernel_parity_with_0bit_and_16bit_k_channels():
    # Exercises 0-bit (evicted) K channels, single-column and multi-column
    # {2, 4, 8}-bit K segments, zone_k16, and non-multiple-of-4 n_kept.
    d = 17
    packed = _random_packed_cache(T=47, d=d, device="cuda", b_k_pattern=(0, 2, 4, 8, 16))
    q_tau = torch.randn(d, device="cuda")
    k_new = torch.randn(3, d, device="cuda")
    v_new = torch.randn(3, d, device="cuda")
    sqrt_d = math.sqrt(d)

    native_out = packed_decode(packed, q_tau, k_new, v_new, sqrt_d, backend="native")
    kernel_out = packed_decode(packed, q_tau, k_new, v_new, sqrt_d, backend="kernel")

    assert torch.allclose(native_out, kernel_out, atol=1e-3)


@requires_kernel_backend
def test_fused_kernel_does_not_materialize_dequantized_k_tile():
    # Structural check (spec Sec 8's core requirement): _fused_zone_a_scores
    # must not allocate a full (n_kept, d) FP16 (or larger) tensor for Zone A's
    # dequantized K. We check this via peak CUDA memory around _fused_zone_a_scores.
    from rdkv.kernel.fused_decode import _fused_zone_a_scores

    d = 64
    packed = _random_packed_cache(T=2000, d=d, device="cuda")  # large n_kept
    q_tau = torch.randn(d, device="cuda")

    # Warm up (first call triggers Triton JIT compilation, which allocates
    # one-time compiler/workspace memory).
    _fused_zone_a_scores(q_tau, packed)
    torch.cuda.synchronize()

    torch.cuda.reset_peak_memory_stats()
    mem_before = torch.cuda.memory_allocated()
    _fused_zone_a_scores(q_tau, packed)
    torch.cuda.synchronize()
    peak_delta = torch.cuda.max_memory_allocated() - mem_before

    n_kept = packed.kept_token_idx.shape[0]
    dequantized_fp16_tile_bytes = n_kept * d * 2  # what a materialized tile WOULD cost
    assert peak_delta < dequantized_fp16_tile_bytes * 0.5


@requires_kernel_backend
def test_fused_kernel_end_to_end_decode_still_runs_with_large_kept_set():
    d = 64
    packed = _random_packed_cache(T=2000, d=d, device="cuda")
    q_tau = torch.randn(d, device="cuda")
    k_new = torch.randn(1, d, device="cuda")
    v_new = torch.randn(1, d, device="cuda")
    sqrt_d = math.sqrt(d)

    out = packed_decode(packed, q_tau, k_new, v_new, sqrt_d, backend="kernel")
    assert out.shape == (d,)
    assert torch.isfinite(out).all()


@requires_kernel_backend
def test_backend_kernel_raises_clearly_off_cuda():
    from rdkv.kernel._require import require_kernel_backend as _guard

    with pytest.raises(RuntimeError):
        _guard("cpu")
