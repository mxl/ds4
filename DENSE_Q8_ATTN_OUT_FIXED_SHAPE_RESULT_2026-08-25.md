# Dense Q8 Attention Output Fixed-Shape Result

Date: 2026-08-25

Device: Apple M1 Max, 64 GiB

Decision: reject and remove the fixed-shape candidate. The two local repeats
improved median GPU time by only 0.73% and 0.55%, below the required 2% gate.
The generic production path remains unchanged, and no full-vocabulary A/B was
run because the kernel-level threshold was not met.

## Candidate

- One token, input 8192, output 4096
- Q8_0 weights with F32 RHS and F32 output
- Fixed 32x4 threads, `nr0=2`, `ib0=sg*8+ix`, and `ib+=32`
- Unchanged eight scalar products and order, `sumq*d`, two-stage SIMD/shared
  reduction, and F32 store
- Removed only generic multidimensional argument/stride reconstruction and
  hoisted invariant row and RHS pointers

## Exactness

The resident benchmark poisoned the complete output before both variants. All
4096 F32 outputs (16,384 bytes) were finite, fully written, and byte-identical.

## Resident GPU Timing

Each independent process warmed both variants 16 times and collected 64
balanced alternating Metal GPU timestamp samples per variant.

Run 1:

| Variant | Median us | Trimmed mean us | Min us | p95 us |
|---|---:|---:|---:|---:|
| Control | 284.313 | 284.286 | 282.750 | 289.875 |
| Fixed shape | 282.229 | 282.464 | 279.125 | 297.500 |

Median gain: 0.73%. Trimmed-mean speedup: 1.0065x.

Run 2:

| Variant | Median us | Trimmed mean us | Min us | p95 us |
|---|---:|---:|---:|---:|
| Control | 284.604 | 284.833 | 282.875 | 384.125 |
| Fixed shape | 283.042 | 282.970 | 280.667 | 287.167 |

Median gain: 0.55%. Trimmed-mean speedup: 1.0066x.

## Retained Infrastructure

`speed-bench/metal_dense_q8_8192x4096_bench.c` and the public Metal test hook
retain the deterministic resident fixture, poison/determinism check, GPU-only
timing, 16 warmups, and 64-sample baseline for future candidates. CUDA and ROCm
provide matching unsupported stubs.
