# Indexed Attention SG8 Split Reducer Result

Date: 2026-08-25
Device: Apple M1 Max, 64 GiB
Decision: rejected; implementation and focused test reverted

## Candidate

The one-token indexed-attention split reducer was duplicated exactly, except
that it launched eight SIMDgroups (`32x8`) and assigned float4 outputs with
`i += 8` instead of launching four SIMDgroups (`32x4`) with `i += 4`. The
partial producer and 12-way split count were unchanged. The candidate was first
behind `DS4_METAL_ENABLE_INDEXED_ATTN_REDUCE_SG8=1`, with a 256-thread pipeline
limit check and SG4 fallback.

## Exactness

- A production-shape poisoned-output Metal test used 64 heads, head dimension
  512, 12 splits, nonzero sink values, and 256-byte guards. All 32,768 output
  floats and both guards were byte-identical between SG4 and SG8.
- Three balanced 4096-prefix, 64-measured-token, 20 GB SSD-streaming A/B runs
  each reported 81 exact full-vocabulary rows, 10,471,680 exact logits, and 80
  exact selected token IDs.

## Timing

Balanced paired runs:

| Run | SG4 | SG8 | SG8 change |
|---:|---:|---:|---:|
| 1 | 1.9300 tok/s | 2.2858 tok/s | +18.44% |
| 2 | 1.4775 tok/s | 1.7935 tok/s | +21.39% |
| 3 | 4.9522 tok/s | 4.3131 tok/s | -12.90% |

The final run used SG8 as the default control and SG4 through the proposed
rollback environment, confirming that the result reversed despite exact output.

Independent 64-prefix, 160-token A/B/A:

| Run | Path | Aggregate | Steady | First token |
|---:|---|---:|---:|---:|
| 1 | SG4 control | 1.22 tok/s | 1.31 tok/s | 10224.312 ms |
| 2 | SG8 candidate | 2.09 tok/s | 2.56 tok/s | 14346.387 ms |
| 3 | SG4 control | 2.35 tok/s | 2.61 tok/s | 7172.187 ms |

SG8 was above the two-control mean but slower than the second control and had
the worst first-token time. Combined with the paired reversal, this does not
establish a repeatable speed improvement.

## Verification

- Full Metal binaries built successfully.
- The focused SG4/SG8 oracle passed before removal.
- `./ds4_test --metal-kernels` retained 29 pre-existing compressor-pair and
  gathered-KV required-kernel-selection failures from the dirty worktree; the
  unrelated exactness suites remained unchanged.
- The SG8 kernel, pipeline, environment switches, dispatch, test hook, focused
  test, and Makefile target were removed. Unrelated dirty changes were preserved.
