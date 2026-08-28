# Grouped Q8 Attention-Low Fixed-Shape Result

Date: 2026-08-25

Device: Apple M1 Max, 64 GiB

Decision: retain only as a test/benchmark kernel; remove production runtime
selection because full-model throughput did not improve repeatably.

## Candidate

- One token, 8 groups, group dimension 4096, rank 1024
- Q8_0 weights with F32 RHS and F32 output
- Fixed 32x4 threads, `nr0=2`, `ib0=sg*8+ix`, and `ib+=32`
- Unchanged eight scalar products, `sumq*d`, two-stage SIMD/shared reduction,
  and F32 stores
- Removed only generic id/dimension reconstruction and hoisted fixed group and
  row pointers

## Exactness

The resident benchmark poisoned the complete output before both variants. All
8192 F32 outputs (32,768 bytes) were finite, fully written, and byte-identical.

Both 4096-prefix paired decode runs reported 81 exact full-vocabulary rows,
10,471,680 exact logits, and 80 exact selected token IDs.

## Resident GPU Timing

Each independent process warmed both variants 16 times and collected 64
balanced alternating Metal GPU timestamp samples per variant.

Run 1:

| Variant | Median us | Trimmed mean us | Min us | p95 us |
|---|---:|---:|---:|---:|
| Control | 278.396 | 278.713 | 276.125 | 289.417 |
| Fixed shape | 259.729 | 260.674 | 256.375 | 337.375 |

Median gain: 6.71%. Trimmed-mean speedup: 1.0692x.

Run 2:

| Variant | Median us | Trimmed mean us | Min us | p95 us |
|---|---:|---:|---:|---:|
| Control | 278.167 | 281.073 | 276.792 | 382.500 |
| Fixed shape | 259.604 | 267.448 | 256.083 | 654.417 |

Median gain: 6.67%. Trimmed-mean speedup: 1.0509x.

A post-integration recheck measured 278.146 us control and 259.375 us fixed
shape, a 6.75% median gain.

## Full-Model A/B

The balanced paired harness used a 4096-token prefix, 16 warmup tokens, 64
measured tokens, a 20 GiB SSD-streaming cache, and full-vocabulary comparison.

| Run | Control tok/s | Candidate tok/s | Candidate change |
|---:|---:|---:|---:|
| 1 | 0.3754 | 0.3630 | -3.30% |
| 2 | 0.6551 | 0.7048 | +7.59% |

The direction reversed between runs. The fixed kernel remains available for
focused measurement, while the generic kernel remains the only production
path.

A later 64-prefix paired run used 16 warmup steps and 256 measured steps. It
remained exact across 273 rows, 35,293,440 logits, and 272 selected token IDs,
but measured 2.7777 tok/s for fixed shape versus 2.8902 tok/s for control
(-3.89%). Independent 160-token A/B/A runs were dominated by SSD variance and
did not establish a whole-model gain. The production environment gate was
therefore removed.
