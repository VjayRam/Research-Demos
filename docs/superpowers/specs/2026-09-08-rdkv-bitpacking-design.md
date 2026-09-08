# RDKV Real Bit-Packing Design

## Goal

Close three disclosed gaps in the existing `rdkv` Phase 2 implementation
(TriZone packing, `docs/superpowers/specs/2026-08-31-rdkv-design.md` §8/§9):

1. **Cheap cleanup**: a stale docstring line in `trizone.py`, two remaining
   CPU-default tensors in `mckp.py`/`pipeline.py` missing `device=`
   threading, and two unused variables (`decode.py`'s `n_non16bit`,
   `trizone.py`'s unused `field` import).
2. **K storage downsizing**: `PackedCache.zone_a_k` is currently one
   `(n_kept, d)` `int64` tensor regardless of each channel's actual
   `b_k` bit-width (`{0,2,4,8,16}`) — 8 bytes per value no matter what,
   which is *larger* than the FP16 tile the fused kernel exists to avoid
   materializing.
3. **Real Zone A(V) quantization + byte-packing**: `PackedCache.zone_a_v`
   currently only *groups* V rows by target bit-width (`{2,4,8}`) — the
   values themselves are still full-precision `float32`, never actually
   quantized. The "compression ratio" both benchmark scripts print is
   explicitly labeled illustrative because of this.

Out of scope (deferred, per explicit user decision in the brainstorming
session): a real empirically-calibrated `ε_u(b)` distortion table (still
using the Bennett-curve stand-in), and real per-model Q/K extraction in
the example scripts (still `torch.randn` placeholders).

## Background: current state

`PackedCache` (`rdkv/rdkv/trizone.py`) today:

```python
@dataclass
class PackedCache:
    zone_a_v: dict[int, torch.Tensor]       # bit_width -> (n_at_bits, d) float32, UNQUANTIZED
    zone_a_k: torch.Tensor                  # (n_kept, d) int64, quantized but not bit-packed
    zone_b_v: torch.Tensor                  # (n_16bit, d) float32, FP16-equivalent retained
    zone_b_token_idx: torch.Tensor
    zone_b_mask: torch.Tensor               # (n_kept,) bool
    kept_token_idx: torch.Tensor            # (n_kept,) ascending original token indices
    zone_a_v_token_idx: dict[int, torch.Tensor]
    k_channel_perm: torch.Tensor            # (d,) permutation, ascending by b_k
    k_scale: torch.Tensor                   # (d,) per-channel affine scale
    k_zero_point: torch.Tensor              # (d,) per-channel affine zero-point, ORIGINAL value units
```

`_affine_quantize_channel(col, bits) -> (quantized_int, scale, zero_point)`
already implements per-channel affine quantization
(`dequant = quantized * scale + zero_point`), used today for every K
channel regardless of `bits` (including `bits=16`, which quantizes to
65536 levels rather than truly retaining full precision — an
implementation detail, not a hard requirement of the spec's "16 = FP16
retained" intent).

`decode.py`'s native `packed_decode` and `kernel/fused_decode.py`'s
`fused_packed_decode` both already implement the per-bit-width
`searchsorted(kept_token_idx, zone_a_v_token_idx[bits])` realignment
pattern (fixed during the original Task 11/12 review cycle) to keep K and
V rows paired to the same original token when Zone A(V)'s per-bit-width
grouping doesn't match `zone_a_k`'s ascending-kept-token order. This
pattern is preserved, not replaced, by this design — it just now also
applies to K's own per-bit-width channel segments (see below).

## Design

### 1. `rdkv/rdkv/bitpack.py` (new module)

Generic sub-byte bit-packing, independent of RDKV's quantization logic —
pure integer tensor bit manipulation, works on CPU or GPU, no Triton
dependency (the Triton kernel does its own unpacking inline; see §4).

```python
def pack_bits(values: torch.Tensor, bits: int) -> torch.Tensor:
    """values: 1-D int tensor (any int dtype), each element in [0, 2**bits).
    bits in {2, 4, 8}. Returns a 1-D uint8 tensor of packed bytes,
    ceil(len(values) * bits / 8) bytes long.

    Packing order (LSB-first within each byte): for bits=2, byte i holds
    values[4*i : 4*i+4] as value[4*i] in bits[0:2], value[4*i+1] in
    bits[2:4], value[4*i+2] in bits[4:6], value[4*i+3] in bits[6:8].
    For bits=4: byte i holds values[2*i] in bits[0:4], values[2*i+1] in
    bits[4:8]. For bits=8: no packing, one value per byte (still goes
    through this function for a uniform call site -- just a dtype cast).

    If len(values) isn't a multiple of (8 // bits), the last byte's
    unused high-order slot(s) are zero-padded. unpack_bits' `n` parameter
    is what recovers the true length.
    """

def unpack_bits(packed: torch.Tensor, bits: int, n: int) -> torch.Tensor:
    """Inverse of pack_bits. packed: 1-D uint8 tensor. n: exact number of
    values to return (trims any zero-padding from the last byte).
    Returns a 1-D int64 tensor, length n, values in [0, 2**bits)."""
```

`bits=8` is a real code path here (not special-cased away) so every
caller (native decode, `PackedSegment` construction, tests) goes through
one uniform interface regardless of bit-width — simpler than branching at
every call site.

**Test file**: `rdkv/tests/test_bitpack.py`. Property-style: for each
`bits in (2, 4, 8)`, generate random int values in range, `pack_bits` then
`unpack_bits`, assert exact round-trip equality. Also test the zero-length
input case and a length that isn't a multiple of `8 // bits` (exercises
padding/trimming).

### 2. `PackedSegment` and `PackedCache` restructuring (`trizone.py`)

```python
@dataclass
class PackedSegment:
    """One bit-width's worth of quantized, bit-packed rows for a fixed
    set of columns (channels). Packing is per-column (see §3): each
    column's own `n_rows` values are packed independently via
    bitpack.pack_bits, so `packed`'s shape is
    (ceil(n_rows * bits / 8), n_cols) uint8 -- NOT a flat 1-D buffer,
    because per-channel affine quantization needs per-channel scale/
    zero-point, and packing per-column keeps unpacking a single channel
    (or a tile of channels) a contiguous, independent operation.
    """
    packed: torch.Tensor       # (ceil(n_rows*bits/8), n_cols) uint8
    scale: torch.Tensor        # (n_cols,) per-channel affine scale
    zero_point: torch.Tensor   # (n_cols,) per-channel affine zero-point (original value units)
    n_rows: int                # exact row count (packed may be byte-padded)
    bits: int                  # 2, 4, or 8 -- redundant with the dict key but carried for clarity
```

`PackedCache`'s new shape:

```python
@dataclass
class PackedCache:
    zone_a_v: dict[int, PackedSegment]       # bit_width in {2,4,8} -> segment; n_cols == d always (V groups by TOKEN bit-width, so every column/channel is present in each segment)
    zone_a_k: dict[int, PackedSegment]       # bit_width in {0,2,4,8} -> segment over a K-CHANNEL subset; n_cols varies per bit-width (however many channels landed at that bits value). The "0" key holds evicted-but-listed channels as a degenerate all-zero-cost placeholder (packed is an empty tensor) -- see the b_k==0 note below.
    zone_b_v: torch.Tensor                   # unchanged: (n_16bit, d) float32
    zone_b_token_idx: torch.Tensor           # unchanged
    zone_b_mask: torch.Tensor                # unchanged
    kept_token_idx: torch.Tensor             # unchanged
    zone_a_v_token_idx: dict[int, torch.Tensor]  # unchanged
    zone_k16: torch.Tensor                   # NEW: (n_kept, n_16bit_channels) float32, K channels with b_k==16, UNQUANTIZED (true FP16-equivalent retention, not 65536-level quantization)
    k16_channel_idx: torch.Tensor            # NEW: (n_16bit_channels,) original (pre-permutation) channel indices for zone_k16's columns
    k_channel_perm: torch.Tensor             # unchanged: (d,) full permutation, ascending by b_k -- still needed to map q's channels into EITHER zone_a_k's segments or zone_k16, consistently
```

`k_scale`/`k_zero_point` are removed as top-level fields (they move inside
each `PackedSegment`); `zone_k16` needs no scale/zero-point since it's
unquantized.

`pack_trizone`'s K-side logic changes from "quantize every channel via
`_affine_quantize_channel`, regardless of `bits`" to: after computing
`k_channel_perm` and `b_k_sorted` (unchanged), split channels into
`{2,4,8}`-bit groups (contiguous slices of the sorted, permuted channel
axis -- same slicing pattern V already uses for its token-axis bit-width
groups) plus a `bits==16` group that's copied through unquantized into
`zone_k16`. Each `{2,4,8}`-bit group's columns are affine-quantized
per-channel (reusing `_affine_quantize_channel`, unchanged) then
bit-packed per-column via `bitpack.pack_bits` into a `PackedSegment`.

V's side changes similarly: today's `zone_a_v[bits] = v[idx]` (raw slice)
becomes: affine-quantize each of the segment's `d` columns independently
(new use of `_affine_quantize_channel`, applied to V instead of K -- same
function, no changes needed there) then bit-pack per-column into a
`PackedSegment`.

**`b_k==0` and `b_v==0` channels/tokens**: already excluded before reaching
this logic (K: never included in `zone_a_k`... wait, K channels are never
evicted in the current design -- re-check: `b_k` comes from `mckp_bisect`
over the *retained* tokens' channels, so `b_k==0` is possible and means an
evicted channel. Today's `_affine_quantize_channel` already handles
`bits<=0` by returning an all-zero placeholder. Under the new design,
`bits==0` channels get their own group too -- pack them as a degenerate
0-bit-width `PackedSegment` (an empty `packed` tensor, `n_rows` set, no
real storage cost) so the channel-splitting logic doesn't need a special
case beyond what "0 bits" already implies structurally. Same treatment
for V tokens with `b_v==0` -- but those are already excluded entirely
from `kept_tokens` upstream in `pipeline.py`, so V never actually needs
a 0-bit group; only K can have retained-but-0-bit channels.

### 3. Packing granularity: per-column, along the row axis

For both K's `PackedSegment`s (rows = kept tokens, columns = a subset of
channels) and V's (rows = tokens at this bit-width, columns = all `d`
channels), packing is **per-column, along the row axis**: for a fixed
channel, consecutive tokens' quantized values are packed together (4 per
byte at 2-bit, 2 per byte at 4-bit). This keeps each channel's pack/unpack
independent of every other channel -- important for the Triton kernel
(§4), which processes one channel-tile at a time per its existing
`BLOCK_D` structure, and for `bitpack.pack_bits`/`unpack_bits`'s clean 1-D
interface (called once per column via a vmapped/looped call, mirroring
`_affine_quantize_channel`'s existing per-column Python loop in
`pack_trizone` -- no new looping pattern, same shape as what's already
there).

### 4. `decode.py` (native) and `kernel/fused_decode.py` changes

**Native (`decode.py`)**: for each `PackedSegment` (in both the K-side and
V-side dicts), unpack fully into a dense tensor
(`bitpack.unpack_bits` per column, or a vectorized per-segment unpack
helper -- implementer's choice, whichever is cleaner) before applying the
existing affine dequant (`dequant = unpacked * scale + zero_point`) and
existing `searchsorted`-based K/V realignment (unchanged in structure).
`zone_k16` needs no dequant step -- it's already the true value, just
needs the same channel-realignment treatment `zone_a_k` gets today (via
`k_channel_perm`, restricted to `k16_channel_idx`'s columns).

**Fused kernel (`kernel/fused_decode.py`)**: this is the higher-risk part.
The Triton kernel must unpack sub-byte values *inside* the kernel body
(shift + mask on the loaded raw byte tile), not materialize an unpacked
tile host-side first -- otherwise this reintroduces exactly the
materialized-tile problem Task 12 already fixed once. Recommended
approach to keep the indexing tractable: choose `BLOCK_N` (the kernel's
existing per-launch token-block size) as a multiple of `8 // bits` for
whichever segment is being processed (e.g. a multiple of 4 for a 2-bit K
segment, 2 for a 4-bit segment) so each block's token range never splits
a packed byte across a block boundary. The kernel loads the raw packed
byte tile, computes each element's bit-offset via
`(local_token_idx % (8 // bits)) * bits`, and extracts via
`(byte >> offset) & mask`. `zone_k16`'s columns need no such step -- they
enter the kernel's score computation as a separate, already-full-precision
tile added to the same running sum the packed segments contribute to
(structurally similar to how Zone B's contribution is already handled
downstream of `_fused_zone_a_scores` today).

Given this is genuinely new hand-written Triton kernel logic (not an
adaptation of an existing pattern), the implementation task for this part
must include, beyond the existing correctness-parity test pattern:
- An exact round-trip unpack test comparing the kernel's in-kernel
  unpacked values against `bitpack.unpack_bits`'s reference output, not
  just the final attention output (isolates a shift/mask bug from a
  downstream dequant or realignment bug).
- The existing `test_fused_kernel_matches_native_output` and
  `test_fused_kernel_does_not_materialize_dequantized_k_tile` continue to
  apply and must be re-verified empirically on real CUDA hardware (per
  the project's established rule: hand-written GPU kernel changes are
  verified by running them, not by code review alone), **on AC power**
  (per the project's own recently-documented battery-power measurement
  artifact) for any latency comparison.

### 5. What does NOT change

- `AllocationResult`, `RDKVAllocator`, the entire Phase 1 allocation math
  -- untouched. This design only touches TriZone packing and decode.
- The `backend="native"`/`backend="kernel"` dispatch API on `packed_decode`
  -- unchanged signature.
- The existing per-bit-width `searchsorted(kept_token_idx,
  zone_a_v_token_idx[bits])` K/V token-realignment *pattern* -- reused,
  not replaced, now also applied to K's own channel segments (a smaller,
  analogous realignment: which of `zone_a_k`'s or `zone_k16`'s columns
  correspond to which of `q_tau`'s original channels, via
  `k_channel_perm`/`k16_channel_idx`).

## Implementation decisions (recorded for the plan/implementer)

1. **Packing scheme**: true sub-byte bit-packing (not uint8-per-value
   dtype narrowing) -- user's explicit choice, matches the paper's
   "byte-pack" language in Algorithm 1 Stage 4 and delivers the real
   compression ratio, at the cost of added kernel complexity.
2. **V quantization granularity**: per-channel affine (reuses
   `_affine_quantize_channel` as-is), not per-token -- consistent with
   K's existing scheme, more accurate, no new quantization math needed.
3. **K's `b_k==16` channels**: split out into a new unquantized
   `zone_k16` field (true FP16-equivalent retention), rather than
   continuing to route them through 65536-level affine quantization --
   more faithful to the spec's "16 = retained" intent, and avoids needing
   a 3-byte-per-value packed representation for a case that shouldn't be
   quantized at all.
4. **Expected metric impact** (discussed with user before approval):
   compression-ratio numbers become real measurements (replacing the
   "illustrative" label) at roughly the same order of magnitude as today's
   illustrative numbers, possibly slightly lower due to real per-segment
   metadata (scale/zero-point) and byte-boundary padding overhead. Decode
   latency is expected to get **modestly worse**, not better, for both
   backends -- more zone-splitting bookkeeping (K now split into segments
   too) and real unpack computation on top of the existing affine dequant.
   This is accepted as the correct tradeoff (real memory savings over
   latency) per explicit user approval, not a defect to chase.
5. **Benchmarks must be re-run after implementation**, on AC power,
   updating both READMEs (`rdkv/README.md`, root `README.md`) with the
   new real numbers and removing the "illustrative" compression caveat.

## Scope boundary for the implementation plan

This spec covers items 2 and 3 from the Goal (K downsizing, V real
quantization/packing) as one integrated change, since they share the
`bitpack.py` module, the `PackedSegment` type, and touch the same files.
Item 1 (cheap cleanup) is small and unrelated enough to fold into the
same plan as an early, independent task (no dependency on the
bit-packing work) rather than a separate plan.
