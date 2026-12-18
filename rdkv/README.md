# RDKV

Paper-accurate implementation of [RDKV: Rate-Distortion Bit Allocation for
Joint Eviction and Quantization of the KV Cache](https://arxiv.org/abs/2605.08317)
(arXiv:2605.08317).

See [`rdkv-primer.html`](rdkv-primer.html) for the interactive derivation
walkthrough, and
[`../docs/superpowers/specs/2026-08-31-rdkv-design.md`](../docs/superpowers/specs/2026-08-31-rdkv-design.md)
for the full spec this implementation follows.

**Phase 1:** continuous water-filling (Theorem 3.3), discrete MCKP bit
allocation (Algorithm 2), per-unit weight computation (Propositions
3.1/3.2), and the three-stage allocation pipeline (Algorithm 1 Stages 1-3).
Pure PyTorch, no custom GPU kernel.

**Phase 2:** TriZone packing (Algorithm 1 Stage 4) with per-column
sub-byte `{2, 4, 8}`-bit LSB-first packing (`rdkv.bitpack`) for both
Zone A(K) and Zone A(V) (plus unquantized `zone_k16` for `b_k == 16`),
and packed decode (Eq. 7) with a native PyTorch reference implementation
and a GPU-only fused Triton kernel (`backend="kernel"`) that unpacks
sub-byte K values inline in registers and never materializes a
dequantized FP16 K tile for the packed zone. Requires the `kernel` extra
and CUDA; falls back to a clear `RuntimeError` (not a silent CPU fallback)
otherwise.

**Disclosed approximation (both phases):** `ε_u(b)` is the analytic
Bennett curve `σ_u · 2^(−b)`, standing in for the paper's
empirically-calibrated per-coordinate distortion table (Appendix B). This
affects which bit-widths Phase 1 chooses; Phase 2 packs and decodes
whatever bit-widths it's given and does not depend on how they were chosen.

## Install

```bash
pip install -e ".[test]"          # core + tests
pip install -e ".[examples]"      # + real-model example scripts
pip install -e ".[kernel]"        # + fused Triton decode kernel (CUDA only)
```

## Benchmarks

Two scripts under `examples/` (see their `--help` for full options):

```bash
python examples/run_allocation_sweep.py          # allocation tradeoff vs. b_tok
python examples/run_perf_benchmark.py            # native vs. kernel decode latency
```

**Allocation sweep** (`sshleifer/tiny-gpt2`, layer 0, `T=81`, `d=1` --
this model's embedding is only 2-dim split across 2 heads, so `mean_b_k`
doesn't move; try a larger model to see the K-channel axis vary too):

| b_tok | kept | kept % | mean b_v | mean b_k | compress (measured) |
|---|---|---|---|---|---|
| 0.25 | 2/81 | 2.5% | 0.05 | 2.00 | 18.00x |
| 0.5 | 4/81 | 4.9% | 0.10 | 2.00 | 18.00x |
| 1.0 | 8/81 | 9.9% | 0.20 | 2.00 | 16.20x |
| 2.0 | 16/81 | 19.8% | 0.40 | 2.00 | 13.50x |
| 4.0 | 30/81 | 37.0% | 0.79 | 2.00 | 8.10x |
| 8.0 | 51/81 | 63.0% | 1.58 | 2.00 | 6.00x |
| 16.0 | 72/81 | 88.9% | 3.14 | 2.00 | 3.95x |

"compress (measured)" compares `packed_cache_bytes(packed)` (actual
`uint8` sub-byte packed buffers plus per-segment affine `scale` /
`zero_point` metadata and FP16-equivalent Zone B / `zone_k16` bytes)
against the full-cache FP16 baseline (`2 * T * d * 2` bytes). At `d=1`,
per-segment scale/zero-point metadata and byte-boundary padding are
clearly visible in the measured ratio.

**Decode latency, native vs. fused-kernel backend** (RTX 4070 Laptop GPU,
`torch==2.11.0+cu130`, `triton==3.8.0`, synthetic bit-packed cache, **on AC
power** -- see the power-state note below for why that matters. 8
independent runs per config, `--repeats 50` each; native (cuda)/kernel
(cuda) columns are mean +/- stdev across those 8 runs):

| d | n_kept | native (cuda) | kernel (cuda) | speedup |
|---|---|---|---|---|
| 64 | 50 | 2.07 +/- 0.09ms | 1.99 +/- 0.18ms | 1.04x |
| 64 | 200 | 2.20 +/- 0.37ms | 1.78 +/- 0.11ms | 1.24x |
| 64 | 1,000 | 2.00 +/- 0.17ms | 1.92 +/- 0.44ms | 1.04x |
| 64 | 5,000 | 2.14 +/- 0.15ms | 1.81 +/- 0.15ms | 1.18x |
| 64 | 20,000 | 2.07 +/- 0.13ms | 1.91 +/- 0.19ms | 1.09x |
| 128 | 50 | 2.06 +/- 0.11ms | 2.08 +/- 0.45ms | 0.99x |
| 128 | 200 | 2.04 +/- 0.34ms | 1.75 +/- 0.08ms | 1.17x |
| 128 | 1,000 | 2.05 +/- 0.15ms | 2.03 +/- 0.33ms | 1.01x |
| 128 | 5,000 | 2.02 +/- 0.26ms | 1.71 +/- 0.05ms | 1.18x |
| 128 | 20,000 | 5.07 +/- 0.42ms | 1.89 +/- 0.25ms | 2.68x |

Compared to the pre-bit-packing numbers (~0.9ms native, ~0.75ms kernel),
both backends show the expected modest latency increase from real
sub-byte unpacking and per-bit-width K segment splitting. The fused
kernel stays flat (~1.71-2.08ms) across `n_kept` and reaches **2.68x**
speedup at `d=128, n_kept=20000`, where native's explicit `(n_kept, d)`
unpack + dequantized K materialization dominates.

**Power-state note (root-caused via `superpowers:systematic-debugging`).**
An earlier version of this table, gathered while the laptop was running on
**battery power**, reported a reproducible-looking 0.68x regression at
`d=64, n_kept=20000` -- but that claim was wrong. Root-causing it: calling
the benchmark harness's own `benchmark_config()` directly for that exact
config showed the kernel *winning*; three consecutive full-script battery
runs each disagreed on which config (if any) "regressed"; GPU clocks were
confirmed stable (ruling out thermal/boost-ramp effects) via
`nvidia-smi` sampling during a run; and switching to pure on-device
`torch.cuda.Event` timing (removing host-side Python/OS scheduling from
the measurement) *still* showed the same config's full latency
distribution shift in one battery trial and none in the next -- a max
outlier of 8.2ms against a ~1ms typical value. `nvidia-smi` showed the GPU
pinned at `pstate=P3` and never exceeding 1980MHz (its boost max is
3105MHz) throughout every battery run. Re-running the identical sweep
twice on AC power (`pstate=P0`) produced consistently tighter, lower
latencies and the kernel winning nearly everywhere, confirmed again with
`torch.cuda.Event` timing on the previously-worst config. Root cause:
these decode calls are sub-2ms, and on battery power this laptop's GPU
runs in a throttled power state (P3, capped well below its boost clock)
that appears to transition/stall more unpredictably under Windows' WDDM
driver scheduling than the stable P0 state AC power allows -- at this
timescale, that's enough occasional tail latency to flip which backend
looks faster in a mean-of-50 comparison. This was a measurement artifact,
not a kernel or architecture defect; the original "confirmed regression"
claim in this README was incorrect and has been corrected above.
**If benchmarking this on a laptop, plug into AC power first.**
