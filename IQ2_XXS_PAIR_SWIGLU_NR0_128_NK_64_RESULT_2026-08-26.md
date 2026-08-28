# IQ2_XXS pair SwiGLU prefill kernel optimization candidates

Date: 2026-08-26
Target kernel: `kernel_mul_mm_id_pair_swiglu_f16_impl` in `metal/moe.metal`
Profiler hotspot: 566ms at 8K tokens, layer 42 (dominant prefill bottleneck)
Baseline tile: NR0=64, NR1=32, NK=32, 4 SIMD groups (128 threads), 2 barriers per K-step

## M1 Max limits

- `maxTotalThreadsPerThreadgroup`: 1024
- `maxThreadgroupMemoryLength`: 32768 bytes (32 KiB)

## Candidate 1: NR0=128 (8 SIMD groups, 256 threads)

Doubles the output-row tile from 64 to 128 rows.

- **Threadgroup memory**: 32768 bytes (exactly at the M1 Max limit)
  - A staging: 8192 bytes (gate) + 8192 bytes (up) = 16384
  - B staging: 2048 bytes (first 128 of 256 threads stage B, guard `tiitg/NL1 < NR1`)
  - Reduction buffer: 2 × 128 × 32 × 4 = 32768 bytes (reuses shmem after staging)
  - Total: max(16384+2048, 32768) = 32768 bytes
- **Layout**: `ib = 16*sx + sy` (4 col-blocks × 16 row-blocks), `lsma += 16*64`
- **SG dispatch**: `sgitg%4` → A row-quarter, `sgitg/4` → B row-half
- **MMA accumulation order**: identical to the 64x32 kernel (same K-sequence, same mc registers)

### Results (8K prefill, balanced A/B, 2 repeats ABBA/BAAB)

| Metric | Control | Candidate | Delta |
|---|---|---|---|
| Tokens/s (aggregate) | 67.76 | 64.90 | **-4.22%** |
| Exact runs | 8/8 | 8/8 | ✅ bit-exact |
| Floats compared | 1,034,240 | 1,034,240 | 0 differences |

### Decision: REVERT

The 32 KiB threadgroup memory limits the GPU to 1 concurrent threadgroup per
core (vs 2 with the original 16 KiB), destroying occupancy. Halving
threadgroups does not compensate. -4.22% regression.

## Candidate 2: NK=64 (double K-step, 4 SIMD groups, 128 threads)

Doubles the K-loop step from 32 to 64, halving threadgroup barriers. Each
thread performs 2 dequantize calls and 2 B loads per K-step, staging 64
K-columns in one barrier-bounded phase.

- **Threadgroup memory**: 20480 bytes (well within limit)
  - A staging: 8192 (gate) + 8192 (up) = 16384 bytes (64×64 halves each)
  - B staging: 4096 bytes (32×64 halves)
  - Reduction buffer: 2 × 64 × 32 × 4 = 16384 bytes
  - Total: max(16384+4096, 16384) = 20480 bytes
- **Staging**: first dequantize (il) → sx 0..3 (K-cols 0..31), second (il+2) → sx 4..7 (K-cols 32..63)
- **B staging**: first load at y (cols 0..31), second at y+32 (cols 32..63)
- **il advance**: `il += 4` (wraps at `il < 4`), pointer advance `(4+nl-1)/nl`
- **MMA inner loop**: 8 iterations (NK/8=8) vs 4, accumulating K[0..7] through K[56..63]
- **MMA accumulation order**: identical to two consecutive NK=32 steps

### Results (8K prefill, balanced A/B, 2 repeats ABBA/BAAB)

| Metric | Control | Candidate | Delta |
|---|---|---|---|
| Tokens/s (aggregate) | 63.06 | 63.58 | **+0.83%** |
| Exact runs | 8/8 | 8/8 | ✅ bit-exact |
| Floats compared | 1,034,240 | 1,034,240 | 0 differences |

### ds4-bench absolute (single run, 8K prefill, 0 gen tokens)

| Variant | Prefill t/s |
|---|---|
| Control | 65.92 |
| NK=64 candidate | 67.89 (+3.0%) |

### Decision: REVERT

Bit-exact and a small positive signal, but +0.83% (balanced A/B) is well
below the >=5% threshold. The barrier reduction (halved barriers per K-step)
is offset by the doubled per-thread staging work (2 dequantize + 2 B loads
per step). The kernel is barrier-bound on the MMA itself, not the threadgroup
barriers between steps.

## Summary

Both candidates are bit-exact but neither achieves the >=5% prefill throughput
gain threshold. Both have been reverted.

| Candidate | Exact | Balanced A/B | ds4-bench | Retain/Revert |
|---|---|---|---|---|
| NR0=128 (256 threads) | ✅ 8/8 runs | -4.22% | N/A | Revert |
| NK=64 (128 threads) | ✅ 8/8 runs | +0.83% | +3.0% | Revert |

### Analysis

The IQ2_XXS pair SwiGLU kernel's 566ms at 8K is dominated by MMA compute, not
barrier overhead. The two barriers per K-step (one before staging to protect
previous MMA reads, one after staging to ensure completion) are a small
fraction of the per-step MMA time. Reducing barriers by 50% (NK=64) yields
only ~1% because the MMA work per step doubles proportionally. Increasing
the tile (NR0=128) reduces dispatch overhead but the 32 KiB memory ceiling
halves concurrent threadgroup occupancy, causing a net regression.

Future directions that may help:
- **Double buffering** (alternate staging/MMA buffers): eliminates the pre-staging
  barrier without changing tile size. Requires ~24.5 KiB (2× A+B staging), within
  the 32 KiB limit. Does not change MMA compute, only barrier latency.
- **Reducing MMA per-thread work** via larger SIMDgroup utilization or the
  `matmul2d` framework with `execution_simdgroups<8>` (if supported).
- **Fusing the down projection** into the pair kernel to eliminate a separate
  kernel dispatch and intermediate memory round-trip.
