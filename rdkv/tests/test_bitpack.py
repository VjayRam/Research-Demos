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
