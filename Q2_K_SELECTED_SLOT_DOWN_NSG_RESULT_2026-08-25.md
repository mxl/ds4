# Q2_K Selected-Slot Down SIMDgroup Result

Date: 2026-08-25

Hardware: Apple M1 Max, 64 GiB unified memory

## Fixture

- One token, six selected experts
- F32 RHS, input 2048, output 4096
- Six compact resident synthetic Q2_K experts
- 15.750 MiB weights, 0.047 MiB RHS, 0.016 MiB output
- 15.812 MiB total resident fixture
- SSD, allocation, fixture initialization, pipeline setup, and readback excluded
  from Metal GPU timestamps
- Same `kernel_mul_mv_slots6_q2_K_sum6_f32` function for NSG1, NSG2, and
  NSG4; each SIMDgroup owns four rows and only launch row coverage changes

## Exactness

The output buffer was poisoned before each exactness run. All 4096 F32 results
(16,384 bytes) were fully written, finite, and byte-identical across NSG1,
NSG2, and NSG4.

## Timing

Each independent process warmed every variant 16 times and collected 64 Metal
GPU timestamp samples per variant in balanced six-permutation order.

Run 1:

| Variant | Median us | Trimmed mean us | Min us | p95 us | Median vs NSG2 |
|---|---:|---:|---:|---:|---:|
| NSG1 | 328.187 | 330.034 | 281.250 | 449.125 | -16.71% |
| NSG2 | 281.188 | 282.240 | 268.750 | 340.375 | control |
| NSG4 | 291.521 | 290.248 | 267.292 | 501.458 | -3.67% |

Run 2:

| Variant | Median us | Trimmed mean us | Min us | p95 us | Median vs NSG2 |
|---|---:|---:|---:|---:|---:|
| NSG1 | 325.521 | 332.669 | 277.625 | 443.000 | -16.21% |
| NSG2 | 280.125 | 281.720 | 276.250 | 428.125 | control |
| NSG4 | 291.792 | 292.509 | 265.833 | 702.250 | -4.16% |

## Decision

Neither NSG1 nor NSG4 produced a repeatable 5% kernel-only gain. NSG2 remains
the production selection. No production candidate environment variable or
full-vocabulary/end-to-end A/B was added or run.
