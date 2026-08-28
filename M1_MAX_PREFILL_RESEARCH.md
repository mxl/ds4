# DeepSeek V4 Flash prefill research on M1 Max

Date: 2026-08-24

## Goal

Reach 100 prefill tokens/s with DeepSeek V4 Flash q2 on a MacBook Pro with
Apple M1 Max and 64 GiB unified memory, while preserving model output.

The target was not reached. The original runtime-tuning phase ended with a
67.20 tokens/s median. The latest three independent production runs, with
expert readahead enabled, measured 89.01, 84.95, and 83.99 tokens/s, for a
current median of 84.95 tokens/s. Earlier 78.72 and 80.12 medians remain
historical records of prior implementation phases and system states.

## Test system

- SoC: Apple M1 Max
- Unified memory: 64 GiB (68,719,476,736 bytes)
- Storage: internal Apple SSD
- Power: AC connected during testing
- Thermal state: `pmset -g therm` reported no thermal or performance warning
- Repository branch: `main`
- Repository commit: `84cc882352757baf628a1776badf7cc54d584e28`
- Backend: Metal with SSD streaming

## Model

- Link: `ds4flash.gguf`
- Target: `gguf/DeepSeek-V4-Flash-IQ2XXS-w2Q2K-AProjQ8-SExpQ8-OutQ8-chat-v2-imatrix-0731.gguf`
- File size: 86,720,111,488 bytes (80.76 GiB)
- Parameters reported during inspection: 284.33 B
- Routed gate/up weights: IQ2_XXS
- Routed down weights: Q2_K

The model is larger than unified memory after runtime allocations, so full
resident execution is unavailable and SSD streaming is required.

## Benchmark method

The main comparison used `speed-bench/promessi_sposi.txt`, no generated
tokens, and an 8,192-token context. The final configuration can be reproduced
with:

```sh
DS4_METAL_ENABLE_STREAMING_PREFILL_LAYER_PAGEIN=1 \
DS4_METAL_STREAMING_PREFILL_LAYER_PREPARE_THREADS=8 \
DS4_METAL_STREAMING_PREFILL_LAYER_PREPARE_AHEAD=2 \
./ds4-bench \
  -m ./ds4flash.gguf \
  --prompt-file speed-bench/promessi_sposi.txt \
  --ssd-streaming \
  --ssd-streaming-cache-experts 1 \
  --prefill-chunk 8192 \
  --ctx-start 8192 \
  --ctx-max 8192 \
  --gen-tokens 0 \
  --csv /tmp/ds4-prefill.csv
```

For interactive long-prompt use, the same configuration is stored in
`run-m1-max-prefill.sh`. It is intentionally prefill-oriented. The one-expert
cache will cause heavy thrashing during generation; use `run-m1-max.sh` for a
balanced generation workload.

## Results

The durable machine-readable summary is in
`speed-bench/results/m1-max-prefill-2026-08-24.csv`. Candidate-level balanced
A/B results are in
`speed-bench/results/m1-max-prefill-kernel-ab-2026-08-24.csv`. The latest exact
rechecks are in
`speed-bench/results/m1-max-prefill-rechecks-2026-08-24.csv`, with the combined
prefill/generation synthesis in
`M1_MAX_PREFILL_GENERATION_HYPOTHESES_2026-08-24.md`.

| Configuration | Tokens | Prefill chunk | Result |
| --- | ---: | ---: | ---: |
| Initial 28 GB generation-oriented expert cache | 4,096 | 4,096 | 55.84 tok/s |
| 4-expert cache, prepare-ahead 2 | 4,096 | 4,096 | 65.93 tok/s |
| 4-expert cache, prepare-ahead 2 | 8,192 | 8,192 | 68.23 tok/s |
| 4-expert cache, 8 page-in threads, ahead 2 | 8,192 | 8,192 | 70.37 tok/s |
| 4-expert cache, 16 page-in threads, ahead 4 | 8,192 | 8,192 | 69.20 tok/s |
| 1-expert cache, 8 page-in threads, ahead 2, run 1 | 8,192 | 8,192 | 73.49 tok/s |
| Same final configuration, run 2 | 8,192 | 8,192 | 67.20 tok/s |
| Same final configuration, run 3 | 8,192 | 8,192 | 67.19 tok/s |
| Final configuration median | 8,192 | 8,192 | **67.20 tok/s** |
| Layer preparation disabled | 8,192 | 8,192 | 52.30 tok/s |
| Historical Darwin expert readahead run, later found confounded | 8,192 | 8,192 | 52.93 tok/s |
| Two 4,096-token chunks | 8,192 | 4,096 | 69.54 tok/s |
| Selected-address small-prefill path | 512 | 512 | 17.59 tok/s |
| Instrumented profile run | 8,192 | 8,192 | 64.09 tok/s |
| Single 16,384-token chunk | 16,384 | 16,384 | failed |

The 16,384-token run stopped with:

```text
ds4: gpu layer 2 attention batch encode failed
```

The original table above records runtime and SSD-streaming tuning before the
kernel implementation phase.

### Kernel implementation phase

| Result set | Run 1 | Run 2 | Run 3 | Median |
| --- | ---: | ---: | ---: | ---: |
| Current production, expert readahead enabled | 89.01 | 84.95 | 83.99 | **84.95 tok/s** |
| Prior independent production defaults | 78.72 | 78.37 | 79.27 | **78.72 tok/s** |
| Earlier tail-cull-only, system-state-sensitive set | 82.42 | 80.12 | 79.58 | **80.12 tok/s** |

The final defaults retain IQ2 pair tail cull, Q2 down tail cull, and NSG4
attention. The latest full-vocabulary exact rollback measurements attribute
+1.754% to the IQ2 default (85.6421 versus 84.1657), +0.771% to the Q2 default
(84.9390 versus 84.2893), and +5.199% to NSG4 (84.5474 versus 80.3687).

The higher earlier tail-only absolute set is preserved separately because
absolute throughput varies with system state under sustained workload. It is
not valid to infer candidate impact by subtracting these independent sets.
Balanced A/B deltas are attribution evidence; absolute sets describe the
production throughput observed in their respective system states.

Rejected candidates were removed: zero-prefix mask cache (-10.5956%), IQ2
shared LUT (-0.6619%), IQ2 compact (-0.9678%), Q2 compact (-9.3246%), and
pre-M5 HC specialization (-12.6172%). Q8 direct-RHS was rejected for
correctness because all 129,280 final logits differed.

## Findings

### Layer preparation is essential

Disabling streaming layer preparation reduced 8,192-token prefill from the
high-60s/low-70s range to 52.30 tokens/s. Preparing two layers ahead with eight
page-in threads gave the best tested balance. Increasing to 16 threads and
four layers ahead was slower at 69.20 tokens/s.

### Expert readahead should remain enabled

The earlier 52.93 tokens/s readahead run was confounded by other configuration
differences and does not isolate readahead. The authoritative full-vocabulary
exact recheck measured 85.3762 tokens/s enabled versus 84.5758 disabled across
eight runs. Disabling readahead was -0.9375%; enabled was +0.946%. The prefill
launcher therefore no longer disables expert readahead.

### A large dynamic expert cache hurts pure prefill

Reducing the expert cache from the generation-oriented 28 GB configuration
to four experts, then one expert, left more unified-memory bandwidth available
for Metal prefill. This optimization is specific to prefill. A one-expert
cache is unsuitable for efficient decode and produces the engine's expected
heavy-thrashing warning.

### An 8,192-token chunk is the best supported tested size

Processing the same 8,192 tokens as two 4,096-token chunks reached 69.54
tokens/s, below the best one-chunk result. A 16,384-token chunk is unsupported
on this device/runtime path and failed in attention encoding.

### SSD throughput is not the final bottleneck

The instrumented run took approximately 127.83 seconds. Approximately 124.45
seconds were attributed to Metal attention and FFN work. Layer page-in was
largely hidden by overlap. Further SSD and page-in tuning therefore cannot
close the remaining gap by itself.

### No dormant M1 IQ2/Q2 fast path was found

Source inspection focused on `ds4_metal.m` around the routed-MoE selection in
the `40700-40900` range and the corresponding kernels in `metal/moe.metal`.

- IQ2_XXS gate/up plus SwiGLU fusion is already selected for the tested model.
- The MPP/TensorOps path is unavailable because the runtime disables the
  Metal 4 tensor API on pre-M5 hardware.
- The pre-M5 fast paths explicitly disabled in SSD-streaming mode in this area
  are MXFP4-specific; this model uses IQ2_XXS gate/up and Q2_K down weights.
- No safe environment toggle was found that exposes an unused, compatible
  M1-specific IQ2_XXS/Q2_K acceleration path.

### DSpark now runs behind an experimental SSD-streaming gate

The 5.58 GiB Flash 0731 support GGUF is mapped independently from the rotating
base-model views. Support FFNs explicitly bypass the base model's SSD expert
cache, whose layer/expert keys do not include model identity. The combination
requires `DS4_ENABLE_EXPERIMENTAL_SSD_DSPARK=1`.

A forced eight-token smoke produced direct full and partial commits with zero
verifier errors: 16 drafts proposed, four accepted, 25% acceptance. This proves
the support path is functional, but the current tiny-batch target verifier is
still too expensive for the 10 tok/s goal. A separate full-layer verifier-map
candidate increased verification time to about 5.0 seconds and was removed.

## Interpretation of the 100 tokens/s target

Relative to the current independent production median of 84.95 tokens/s,
reaching 100 tokens/s requires a further 17.72% throughput increase. The
median 8,192-token run takes about 96.43 seconds, versus 81.92 seconds at the
target, so about 15.0% of current wall time must be removed. The earlier 67.20,
78.72, and 80.12 medians remain baselines for their respective historical
phases and system states, not the current production-default result.

Because approximately 97% of the profiled time is in Metal attention/FFN,
runtime flags are insufficient. Reaching the target on this exact machine and
model would require substantial new pre-M5 Metal kernel work, principally for
IQ2_XXS routed gate/up, Q2_K routed down, and/or attention. Any such change
must be A/B checked for identical logits or accepted numerical tolerances.

Practical alternatives are:

1. Use hardware with enough unified memory to keep the model resident.
2. Develop and benchmark new M1-specific IQ2_XXS/Q2_K Metal kernels.
3. Evaluate distributed prefill across multiple Macs; this was not tested in
   this research.
4. Use a smaller model if the 100 tokens/s target is more important than exact
   model equivalence.

## Final status

- Current independent production result: **84.95 tokens/s median**
- Current production runs: **89.01, 84.95, 83.99 tokens/s**
- Expert readahead: **enabled**, supported by an exact +0.946% recheck
- Prior independent production result: **78.72 tokens/s median**
- Earlier tail-cull-only system-state-sensitive result: **80.12 tokens/s median**
- Improvement over the 55.84 tokens/s initial run: **52.1%** at the current
  independent median
- Retained defaults: IQ2 pair tail cull, Q2 down tail cull, NSG4 attention
- Rejected candidates: removed from production rather than retained as variants
- Target reached: **no**
- Best tested runtime settings preserved in: `run-m1-max-prefill.sh`

Remaining work is M1 GPU-counter capture, a reduction-order-preserving IQ2/Q2
redesign, a correctness-preserving grouped-Q8 redesign, and further
head-dimension-512 attention geometry work beyond NSG4. The ranked portfolio is
documented in `M1_MAX_PREFILL_GENERATION_HYPOTHESES_2026-08-24.md`.
