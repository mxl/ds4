# Q2_K Selected-Slot Shared F32 RHS Result

Date: 2026-08-25

Hardware: Apple M1 Max, 64 GiB unified memory

## Candidate

- Production shape: one token, six experts, F32 RHS, input 2048, output 4096,
  Q2_K weights
- NSG2 control geometry: two SIMDgroups per threadgroup and four rows per
  SIMDgroup
- For each expert and existing `ib` step, SIMDgroup 0 staged the same 32 F32
  values required by each lane into a transposed 4 KiB threadgroup tile exactly
  once; both SIMDgroups then loaded the same `yl` positions
- One threadgroup barrier preceded reads and one preceded tile reuse; the final
  reuse barrier was omitted
- Scalar `sumy`, `acc1`/`acc2`, scale/min, block/expert, `simd_sum`, and store
  order were unchanged

## Exactness

The output was poisoned before each variant. In both independent processes, all
4096 F32 outputs (16,384 bytes) were fully written, finite, and byte-identical
between the NSG2 control and staged candidate.

## Timing

Each process warmed both variants 16 times and collected 96 alternating Metal
GPU timestamp samples per variant.

Run 1:

| Variant | Median us | Trimmed mean us | Min us | p95 us |
|---|---:|---:|---:|---:|
| NSG2 control | 282.250 | 286.378 | 277.167 | 479.500 |
| NSG2 staged | 327.313 | 327.982 | 312.375 | 428.708 |

Staged median gain: -15.97% (0.8623x). Trimmed-mean speedup: 0.8732x.

Run 2:

| Variant | Median us | Trimmed mean us | Min us | p95 us |
|---|---:|---:|---:|---:|
| NSG2 control | 281.833 | 288.879 | 276.125 | 671.375 |
| NSG2 staged | 328.437 | 331.242 | 309.500 | 487.625 |

Staged median gain: -16.54% (0.8581x). Trimmed-mean speedup: 0.8721x.

## Decision

The staged candidate missed the repeatable 5% gain gate and regressed median
GPU time by about 16% in both runs. The staged kernel, test API, and test-only
pipeline additions were removed. The generic Q2_K NSG benchmark remains, NSG2
remains the production control, and no production environment variable or
full-vocabulary/end-to-end A/B was added or run.
