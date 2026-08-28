# Indexed Attention Inverse-RoPE Fusion Result

Date: 2026-08-25
Device: Apple M1 Max, 64 GiB
Decision: reverted

## Candidate

The experiment fused the one-token, 64-head, width-512 indexed-attention
12-way split reducer with the existing exact inverse-RoPE helper. The reducer
body was duplicated operation-for-operation before a device barrier and the
shared RoPE call. The rollback was
`DS4_METAL_DISABLE_PRE_M5_INDEXED_ATTN_INV_ROPE_FUSE=1`.

## Exactness

- A poisoned-output Metal microtest compared the production-shape split
  reducer plus standalone inverse RoPE against the fused reducer at position
  4096. All 32,768 output floats were byte-identical.
- The paired decode harness used a 4096-token prefix, 64 decode steps, a 20 GB
  SSD-streaming cache, and full-vocabulary comparison. It reported 65 exact
  rows, 8,403,200 exact logits, and 64 exact selected token IDs.

## Performance

Balanced paired harness, where the default fused path was the control and the
rollback was the candidate:

| Path | Steady throughput |
|---|---:|
| Fused | 0.9198 tok/s |
| Rollback | 0.9853 tok/s |

Independent-process `ds4-bench` control/fused/control runs used a 4096-token
prefix, 64 generated tokens, prefill chunk 4096, and a 20 GB SSD-streaming
cache:

| Run | Path | First token | Steady throughput |
|---|---|---:|---:|
| 1 | Rollback control | 6848.998 ms | 1.26 tok/s |
| 2 | Fused | 6704.260 ms | 0.64 tok/s |
| 3 | Rollback control | 8832.216 ms | 0.23 tok/s |

The independent runs were highly variable and did not establish a repeatable
fused improvement. The balanced paired result directly favored rollback.
Following the promotion gate, the kernel, host dispatch, rollback, and focused
test hook were removed completely.

## Other Tests

- Existing pre-M5 FlashAttention geometry tests passed byte-for-byte.
- Existing in-place RoPE cases inside `./ds4_test --metal-kernels` reported zero
  mismatches across 841,216 elements for pair, shared, and affine paths.
- The broader Metal kernel target still ended with 29 failures in unrelated
  compressor-pair and gathered-KV required-kernel-selection tests in the dirty
  worktree; those failures were outside this reverted experiment.
