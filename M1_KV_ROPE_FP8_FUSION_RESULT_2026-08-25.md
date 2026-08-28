# M1 KV RoPE/FP8 Fusion Result

Date: 2026-08-25
Device: Apple M1 Max, 64 GiB
Decision: rejected; M1 enable and focused test changes reverted

## Candidate

The existing decode-only `kernel_dsv4_kv_rope_fp8_store_f32` path was enabled
on M1 behind `DS4_METAL_ENABLE_M1_KV_ROPE_FP8_FUSE=1`. The candidate also
enabled the one-token affine/in-place RoPE prerequisite on M1. Default behavior
remained unchanged during measurement, and
`DS4_METAL_DISABLE_PRE_M5_KV_ROPE_FP8_FUSE` remained the intended rollback if
the candidate qualified for promotion.

The starting intrusive profile at layer 42, position 4096 measured
`kv_path=5.148 ms`.

## Exactness

- A focused poisoned-buffer Metal oracle compared standalone affine RoPE plus
  the existing FP8/raw-store finalizer against the fused kernel at shape
  512/64 and positions 0, 4096, and 65535. The complete KV buffers, raw-cache
  rows, and surrounding guards were byte-identical in all three cases.
- Two balanced paired runs used a 4096-token prefix, 64 decode steps, a 20 GB
  SSD-streaming cache, and full-vocabulary comparison. Each run reported 65
  exact rows, 8,403,200 exact logits, and 64 exact selected token IDs.

## Performance

Balanced paired harness:

| Run | Control | Candidate | Candidate change |
|---:|---:|---:|---:|
| 1 | 0.4945 tok/s | 0.6445 tok/s | +30.3% |
| 2 | 1.3321 tok/s | 1.6378 tok/s | +22.9% |

Independent-process control/candidate/control runs used the same production
SSD-streaming environment, a 20 GB cache, a 64-token prefix, and 160 generated
tokens:

| Run | Path | Aggregate | Steady | First token |
|---:|---|---:|---:|---:|
| 1 | Control | 2.39 tok/s | 2.63 tok/s | 6503.565 ms |
| 2 | Candidate | 2.57 tok/s | 2.84 tok/s | 6305.286 ms |
| 3 | Control | 2.83 tok/s | 3.13 tok/s | 5832.758 ms |

The candidate was below the two-control mean: -1.5% aggregate and -1.4%
steady. It was faster than the first control but slower than the second, so the
independent A/B/A did not establish a repeatable end-to-end improvement.

## Other Tests

- Existing in-place RoPE tests remained byte-exact across 841,216 floats.
- The focused fused KV/raw-cache oracle passed before it was removed with the
  rejected candidate.
- `./ds4_test --metal-kernels` still ended with 29 failures in unrelated
  compressor-pair and gathered-KV required-kernel-selection tests already
  present in the dirty worktree.

Following the promotion gate, all M1 enable, prerequisite-selection, supported
shape guard, header declaration, and focused-test changes were removed. The
pre-existing M3/M5 fusion implementation and unrelated dirty changes were left
untouched.
