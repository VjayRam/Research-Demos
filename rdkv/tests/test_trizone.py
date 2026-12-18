import math

import torch

from rdkv.bitpack import unpack_bits_2d
from rdkv.pipeline import AllocationResult
from rdkv.trizone import PackedSegment, pack_trizone, packed_cache_bytes


def _make_allocation(b_v, b_k):
    b_v = torch.tensor(b_v, dtype=torch.long)
    b_k = torch.tensor(b_k, dtype=torch.long)
    kept = torch.nonzero(b_v > 0, as_tuple=True)[0]
    return AllocationResult(
        b_v=b_v,
        b_k=b_k,
        kept_tokens=kept,
        w_t=torch.ones_like(b_v, dtype=torch.float32),
        w_c=torch.ones_like(b_k, dtype=torch.float32),
    )


def test_zone_b_holds_exactly_the_16bit_tokens():
    T, d = 6, 4
    k = torch.randn(T, d)
    v = torch.randn(T, d)
    allocation = _make_allocation(b_v=[16, 8, 0, 4, 16, 2], b_k=[8, 4, 2, 16])

    packed = pack_trizone(k, v, allocation)

    expected_zone_b_idx = torch.tensor([0, 4])
    assert torch.equal(packed.zone_b_token_idx, expected_zone_b_idx)
    assert packed.zone_b_v.shape == (2, d)
    assert torch.allclose(packed.zone_b_v, v[expected_zone_b_idx])


def test_zone_a_v_subsegments_partition_the_non16bit_kept_tokens():
    T, d = 6, 4
    k = torch.randn(T, d)
    v = torch.randn(T, d)
    allocation = _make_allocation(b_v=[16, 8, 0, 4, 16, 2], b_k=[8, 4, 2, 16])

    packed = pack_trizone(k, v, allocation)

    assert set(packed.zone_a_v.keys()) == {2, 4, 8}
    for bit_width, segment in packed.zone_a_v.items():
        assert isinstance(segment, PackedSegment)
        assert segment.bits == bit_width
        assert segment.packed.dtype == torch.uint8
        assert segment.n_rows == 1
        assert segment.packed.shape == (math.ceil(segment.n_rows * bit_width / 8), d)
        assert segment.scale.shape == (d,)
        assert segment.zero_point.shape == (d,)


def test_zone_a_k_partitions_channels_and_splits_k16():
    T, d = 6, 5
    k = torch.randn(T, d)
    v = torch.randn(T, d)
    allocation = _make_allocation(b_v=[16, 8, 0, 4, 16, 2], b_k=[8, 0, 4, 2, 16])

    packed = pack_trizone(k, v, allocation)
    n_kept = allocation.kept_tokens.shape[0]

    assert set(packed.zone_a_k.keys()) == {0, 2, 4, 8}
    assert packed.zone_a_k[0].packed.numel() == 0
    assert packed.zone_a_k[0].scale.shape == (1,)
    assert packed.zone_a_k[0].n_rows == n_kept

    for bits in (2, 4, 8):
        seg = packed.zone_a_k[bits]
        assert isinstance(seg, PackedSegment)
        assert seg.bits == bits
        assert seg.n_rows == n_kept
        assert seg.packed.dtype == torch.uint8
        assert seg.packed.shape == (math.ceil(n_kept * bits / 8), 1)

    assert torch.equal(packed.k16_channel_idx, torch.tensor([4]))
    assert packed.zone_k16.shape == (n_kept, 1)
    assert torch.equal(packed.zone_k16, k[allocation.kept_tokens][:, packed.k16_channel_idx])


def test_channel_permutation_sorts_by_bit_width():
    T, d = 4, 4
    k = torch.randn(T, d)
    v = torch.randn(T, d)
    allocation = _make_allocation(b_v=[16, 8, 4, 2], b_k=[2, 16, 4, 8])

    packed = pack_trizone(k, v, allocation)

    sorted_b_k = allocation.b_k[packed.k_channel_perm]
    assert torch.equal(sorted_b_k, torch.sort(allocation.b_k).values)


def test_all_evicted_v_yields_empty_zones():
    T, d = 4, 4
    k = torch.randn(T, d)
    v = torch.randn(T, d)
    allocation = _make_allocation(b_v=[0, 0, 0, 0], b_k=[8, 4, 2, 16])

    packed = pack_trizone(k, v, allocation)

    assert packed.zone_b_v.shape[0] == 0
    assert packed.zone_k16.shape[0] == 0
    for segment in packed.zone_a_k.values():
        assert segment.n_rows == 0
        assert segment.packed.numel() == 0
    for segment in packed.zone_a_v.values():
        assert segment.n_rows == 0
        assert segment.packed.numel() == 0


def test_zone_a_k_and_v_unpack_and_dequantize_close_to_original():
    torch.manual_seed(0)
    T, d = 10, 8
    k = torch.randn(T, d)
    v = torch.randn(T, d)
    allocation = _make_allocation(b_v=[16, 8, 4, 2, 0, 8, 4, 2, 16, 8], b_k=[8, 4, 16, 2, 8, 4, 16, 2])

    packed = pack_trizone(k, v, allocation)

    # Reconstruct K from {2, 4, 8}-bit packed segments and zone_k16.
    k_parts = []
    for bits in (0, 2, 4, 8):
        seg = packed.zone_a_k[bits]
        if seg.scale.shape[0] == 0 or bits == 0:
            continue
        unpacked = unpack_bits_2d(seg.packed, bits, seg.n_rows).float()
        k_parts.append(unpacked * seg.scale + seg.zero_point)
    k_parts.append(packed.zone_k16)
    reconstructed_k_permuted = torch.cat(k_parts, dim=1)
    original_k_permuted = k[allocation.kept_tokens][:, packed.k_channel_perm]
    assert torch.allclose(reconstructed_k_permuted, original_k_permuted, atol=1.0)

    # Reconstruct V from {2, 4, 8}-bit packed segments.
    for bits in (2, 4, 8):
        seg = packed.zone_a_v[bits]
        unpacked = unpack_bits_2d(seg.packed, bits, seg.n_rows).float()
        dequant_v = unpacked * seg.scale + seg.zero_point
        orig_v = v[packed.zone_a_v_token_idx[bits]]
        assert torch.allclose(dequant_v, orig_v, atol=1.0)


def test_packed_cache_bytes_reports_real_packed_storage():
    torch.manual_seed(1)
    T, d = 16, 8
    k = torch.randn(T, d)
    v = torch.randn(T, d)
    allocation = _make_allocation(b_v=[2] * 16, b_k=[2] * 8)
    packed = pack_trizone(k, v, allocation)

    # 16 rows * 8 cols at 2-bit = 4 bytes * 8 = 32 packed bytes for K and 32 for V,
    # plus 2 * 8 * 4 = 64 bytes scale/zero_point for K and 64 for V -> 192 bytes total.
    assert packed_cache_bytes(packed) == 192
