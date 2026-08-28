# Pre-M5 Metal kernel optimization research

Date: 2026-08-24

## Scope

This report investigates how to improve DeepSeek V4 Flash 8,192-token
prefill on pre-M5 Apple Silicon, with measurements taken on an Apple M1 Max
with 64 GiB unified memory and SSD-streamed IQ2_XXS/Q2_K weights.

The research combines:

- direct inspection of the DS4 Metal execution paths;
- local stage profiling on the target M1 Max;
- comparison with Apple Metal guidance;
- comparison with llama.cpp and Metal FlashAttention designs;
- one runtime A/B rollback experiment.

The previous baseline and runtime-tuning results are documented in
`M1_MAX_PREFILL_RESEARCH.md`.

## Executive conclusion

The remaining bottleneck is not an unenabled runtime option. DS4 already uses
the important high-level MoE optimizations for large prefill:

- expert-major route mapping;
- batched grouped matmul rather than per-token GEMV;
- fused IQ2_XXS gate/up matmul plus SwiGLU and route weighting;
- an F16 routed intermediate;
- SIMD-group matrix operations;
- layer-major SSD page-in overlap.

The original profile concentrated the remaining work in four kernel families:

1. IQ2_XXS fused routed gate/up;
2. head-dimension-512 prefill attention;
3. grouped Q8_0 attention low projection;
4. Q2_K routed down projection.

These families account for most of the measured GPU time. The implementation
phase retained three default-safe changes: IQ2 pair tail cull, Q2 down tail
cull, and NSG4 attention. The latest independent production runs, with expert
readahead enabled, are 89.01, 84.95, and 83.99 tokens/s, for an 84.95 tokens/s
median. Reaching 100 tokens/s from that median requires 17.72% more throughput,
or about a 15.0% wall-time reduction, so the target continues to require a
portfolio of work in the dominant kernels rather than more runtime tuning
alone.

## Pre-M5 constraints

### Available matrix primitive

The portable pre-M5 path uses 8x8 SIMD-group matrices:

- `simdgroup_half8x8` and `simdgroup_float8x8`;
- `simdgroup_load` and `simdgroup_store`;
- `simdgroup_multiply_accumulate`;
- 32 threads per SIMD group.

Metal matrix operations must execute in uniform SIMD-group control flow. The
M1 Max path cannot use the M5 widening MMA or Neural Accelerator path.

DS4 enforces this distinction in `ds4_metal.m:2344-2356` and
`ds4_metal.m:2495-2510`. `ds4_gpu_routed_mm_mpp_mask()` consequently returns
zero on this machine (`ds4_metal.m:29650-29655`).

### Resource pressure matters more than thread count alone

Apple recommends correlating occupancy with ALU, buffer, LLC, MMU, and
threadgroup-memory limiters. Low occupancy is only actionable when another
limiter is not already saturated. Register spills and large threadgroup
allocations can reduce the number of resident threadgroups.

The current IQ2 pair kernel holds sixteen F32 SIMD-matrix accumulators and
uses 16 KiB of threadgroup memory. It is therefore a strong candidate for
register- and threadgroup-limited occupancy, but this must be confirmed with
Xcode compiler statistics and GPU counters before redesigning the tile.

### Threadgroup staging remains relevant on M1

Apple Family 9 guidance says direct device-buffer access can sometimes replace
software-managed threadgroup caching on M3-class GPUs. That guidance does not
remove the need to test threadgroup staging on Apple Family 7. The current DS4
M1 kernels already stage A and B tiles in threadgroup memory.

Community Metal GEMM and FlashAttention implementations report substantial M1
benefits from `simdgroup_async_copy`, but that intrinsic is not part of the
documented portable MSL surface used by DS4. It should be treated as an
experimental, gated path with toolchain and correctness risk, not as the first
production patch.

## Actual 8K execution path

### Routed MoE

The one-expert SSD cache does not enable selected-address batch execution. The
8K run uses the full layer mapping and grouped `mm_id` path.

The path is:

```text
route IDs
  -> kernel_mul_mm_id_map0_ne20_6
  -> kernel_mul_mm_id_iq2_xxs_pair_swiglu_f16
  -> kernel_mul_mm_id_q2_K_f16
  -> kernel_dsv4_moe_sum6_f32
```

Relevant code:

- grouped-map and pair selection: `ds4_metal.m:40648-40723`;
- map dispatch: `ds4_metal.m:41235-41247`;
- pair dispatch: `ds4_metal.m:41248-41274`;
- down and sum dispatch: `ds4_metal.m:41536-41595`;
- IQ2 pair implementation: `metal/moe.metal:8240-8451`;
- generic Q2 down implementation: `metal/moe.metal:7793-8030`;
- IQ2 dequantization: `metal/moe.metal:2540-2559`;
- Q2_K dequantization: `metal/moe.metal:595-612`.

The IQ2 pair tile is currently:

- 64 output rows;
- 32 routed rows;
- K tile of 32;
- four SIMD groups, 128 threads;
- 16 KiB threadgroup memory;
- eight F32 accumulators for gate and eight for up.

The loop performs synchronous dequantization and staging, two threadgroup
barriers per K tile, then 8x8 SIMD-group MMA. It is not double-buffered.

### Attention

Raw and static-mixed prefill use an eight-SIMD-group FlashAttention kernel for
head dimension 512:

- eight query rows per threadgroup;
- 64 keys per traversal block;
- F16 Q/K/V staging;
- F32 online-softmax/output accumulation.

Relevant code:

- raw path selection and dispatch: `ds4_metal.m:26984-27213`;
- static-mixed path: `ds4_metal.m:26293-26616`;
- core implementation: `metal/flash_attn.metal:308-813`;
- 512-wide host instantiation: `metal/flash_attn.metal:916-933`.

Ratio-4 layers also pay compressor and indexer setup. Ratio-128 layers follow a
different compressed-attention path and are not fully covered by the inner
FlashAttention profiler used below.

### Q8 attention projections

`output_proj` consists of two Q8_0 projections:

1. grouped low projection into an F32 intermediate;
2. dense output projection from that intermediate.

The M1 path uses generic SIMD-group Q8 kernels because the direct-RHS MPP
variants require Metal 4 TensorOps. Relevant code:

- grouped low projection: `ds4_metal.m:24200-24503`;
- dense output projection: `ds4_metal.m:24505-24510`;
- generic Q8 prefill dispatch: `ds4_metal.m:18025-18120`;
- grouped dispatch geometry: `ds4_metal.m:31147-31211`.

The Q path is dominated by `attn_q_b`, followed by smaller Q8, normalization,
and RoPE stages. The attempted Q8-to-F16 fused q_b path currently returns zero
and is not selected (`ds4_metal.m:21314-21343`).

## Local profiling results

The complete aggregates are stored in
`speed-bench/results/m1-max-prefill-stage-profile-2026-08-24.csv`.

Stage profilers intentionally split command buffers and wait at boundaries.
Their absolute times are therefore not normal production timings. They are
appropriate for ranking stages within the same profiler run. Aggregates from
different profiler runs must not be added as if they came from one timeline.

### Whole-layer ranking

The all-layer profiler produced a 119.73-second valid-stage subtotal after
excluding the known duplicate FFN `hc_post` label.

| Stage | Total | Share of valid subtotal |
| --- | ---: | ---: |
| Routed MoE | 41.107 s | 34.3% |
| Attention core/path | 26.355 s | 22.0% |
| Attention output projection | 20.013 s | 16.7% |
| Q path | 7.604 s | 6.4% |
| Attention HC pre | 4.557 s | 3.8% |
| Shared expert gate/up | 3.653 s | 3.1% |
| FFN HC pre | 3.315 s | 2.8% |
| Compressor prefill | 2.834 s | 2.4% |
| Attention HC post | 2.772 s | 2.3% |
| Shared expert down | 2.703 s | 2.3% |
| Indexer setup | 2.363 s | 2.0% |

The first three outer stages account for 73.0% of this subtotal.

### Routed-MoE breakdown

| MoE substage | Total | Share of MoE profiler |
| --- | ---: | ---: |
| IQ2 fused gate/up | 30.730 s | 65.1% |
| Q2_K down | 14.976 s | 31.7% |
| Six-expert sum | 1.140 s | 2.4% |
| Route map | 0.308 s | 0.7% |

The route map is already negligible. Optimizing map construction or command
submission before gate/up and down would target the wrong part of the 8K
workload.

### Attention-output breakdown

| Q8 output substage | Total | Share |
| --- | ---: | ---: |
| Grouped low projection | 14.995 s | 70.2% |
| Dense output projection | 6.372 s | 29.8% |

The grouped low projection is the first Q8 kernel worth replacing.

### Inner FlashAttention breakdown

For the 20 static-mixed ratio-4 calls captured by the inner profiler:

| Substage | Total |
| --- | ---: |
| Attention kernel | 7.468 s |
| Mask fill | 1.705 s |
| Block map | 0.259 s |
| Raw/compact KV copies | 0.173 s |

Mask generation is material but not dominant. KV F32-to-F16 copies are too
small to justify a major attention rewrite by themselves.

### Q-path breakdown

| Q substage | Total |
| --- | ---: |
| q_b | 5.492 s |
| pre_q | 4.193 s |
| q_a | 1.143 s |
| q_a_norm | 0.761 s |
| head_norm | 0.501 s |
| RoPE | 0.053 s |

Layer 0 showed unusually high cold-stage values. The first use can include PSO
creation, scratch growth, and initial mapped-weight page-in, so later-layer
medians are more representative than layer-0 values.

### Profiling defect discovered

`ds4.c:30496-30502` records `ffn.hc_post` twice with no GPU operation between
the two boundaries. The second entry measures boundary/scheduling overhead,
not a second HC kernel. The combined 86-entry `ffn.hc_post` total must not be
used to rank optimization work until the profiler is corrected.

## Runtime rollback experiment

Disabling the fused IQ2 pair-SwiGLU path with
`DS4_METAL_DISABLE_MOE_MM_ID_PAIR_SWIGLU=1` produced 66.62 tokens/s in one
8K run. The recent enabled-path controls were 67.20 and 67.19 tokens/s.

This does not establish a statistically significant delta, but it rules out a
large hidden gain from simply splitting gate and up to reduce register
pressure. The fused path should remain the control while changing its tile and
dequantization implementation.

## Implementation execution results

### Retained defaults

| Candidate | Balanced A/B evidence | Correctness | Decision |
| --- | ---: | --- | --- |
| IQ2 pair tail cull | Default 85.6421 tok/s vs rollback 84.1657 tok/s; default +1.754% | Full-vocabulary bit-exact | Retained as default |
| Q2 down tail cull | Default 84.9390 tok/s vs rollback 84.2893 tok/s; default +0.771% | Full-vocabulary bit-exact | Retained as default |
| NSG4 attention | Default 84.5474 tok/s vs rollback 80.3687 tok/s; default +5.199% | Full-vocabulary bit-exact | Retained as default |

These exact comparisons are attribution evidence for the individual changes.
They should not be reconstructed by subtracting unrelated absolute runs.

### Rejected and removed candidates

| Candidate | Balanced A/B result or rejection reason | Decision |
| --- | ---: | --- |
| Zero-prefix mask cache | -10.5956% | Rejected and removed |
| IQ2 shared LUT | -0.6619% | Rejected and removed |
| IQ2 compact tile | -0.9678% | Rejected and removed |
| Q2 compact tile | -9.3246% | Rejected and removed |
| Pre-M5 HC specialization | -12.6172% | Rejected and removed |
| Q8 direct-RHS | All 129,280 final logits differed | Rejected for correctness and removed |

The Q8 direct-RHS candidate did not satisfy the full-logit correctness gate;
its timing is therefore irrelevant to a production decision.

### Absolute production runs

| Run set | Run 1 | Run 2 | Run 3 | Median |
| --- | ---: | ---: | ---: | ---: |
| Current production, expert readahead enabled | 89.01 | 84.95 | 83.99 | **84.95 tok/s** |
| Prior independent production defaults | 78.72 | 78.37 | 79.27 | **78.72 tok/s** |
| Earlier tail-cull-only, system-state-sensitive set | 82.42 | 80.12 | 79.58 | **80.12 tok/s** |

Absolute throughput varied with system state under sustained workload. The
earlier tail-only set is preserved as a separate measurement set, not treated
as evidence that removing NSG4 attention would help. Balanced A/B deltas are
the evidence used to attribute performance to a candidate; independent
absolute runs describe production throughput under the system state present
for that run set.

Machine-readable execution results are stored in:

- `speed-bench/results/m1-max-prefill-kernel-ab-2026-08-24.csv`;
- `speed-bench/results/m1-max-prefill-2026-08-24.csv`;
- `speed-bench/results/m1-max-prefill-rechecks-2026-08-24.csv`.

## Execution plan status and remaining next steps

Completed in this phase:

1. IQ2 pair and Q2 down tail-cull candidates were implemented, checked against
   exact full-vocabulary rollbacks, and retained as defaults.
2. NSG4 attention was rechecked against an exact full-vocabulary rollback and
   retained as the default geometry.
3. Mask caching, shared-LUT, compact-tile, HC-specialization, and direct-RHS
   Q8 candidates were rejected and removed rather than left as dormant
   production variants.
4. Independent production runs were separated from balanced attribution runs.

Remaining work:

1. Repeat independent production sets under a recorded, controlled system
   state to narrow the absolute-throughput variance.
2. Capture M1 GPU counters for the retained IQ2, Q2, attention, and grouped Q8
   kernels before selecting another redesign.
3. Continue Q8 grouped-low work only with an arithmetic/order design that can
   pass the full-logit correctness gate; do not revive the rejected direct-RHS
   implementation unchanged.
4. Explore additional attention geometry or D-blocking beyond NSG4 while
   preserving the successful full-model bit-exact A/B gate.
5. Consider asynchronous copy/double buffering only if counters identify
   buffer stalls and the documented paths cannot close the remaining gap.

## Original ranked optimization program

Impact ranges below are hypotheses to prioritize experiments, not promised
speedups. Every candidate needs full-logit A/B validation and repeated ABBA or
BAAB timing. The execution status above supersedes the original hypotheses for
candidates already tested.

### Priority 0: measurement and A/B infrastructure

#### 0.1 Fix duplicate FFN HC profiling

- Remove or relocate the second empty `hc_post` boundary at `ds4.c:30501`.
- Runtime impact: none.
- Value: prevents false attribution of several seconds.

#### 0.2 Capture M1 GPU counters for the four dominant kernels

Use Xcode Metal capture or Metal System Trace to collect:

- ALU utilization and limiter;
- FP16/FP32/int instruction mix;
- buffer, LLC, memory-bandwidth, and MMU limiters;
- occupancy and theoretical occupancy;
- threadgroup-memory use;
- register spill bytes;
- threadgroup launch count and tail utilization.

Without these counters, changing tile size is guesswork. In particular, the
IQ2 pair kernel may be ALU-limited by unpacking, register-limited by sixteen
F32 accumulators, or threadgroup-limited by 16 KiB staging.

#### 0.3 Extend exact A/B coverage to SSD streaming

`speed-bench/metal_prefill_variant_bench.c` provides same-engine warmup,
ABBA/BAAB ordering, poisoned logit buffers, and byte comparison, but it does
not expose SSD-streaming options. Add a streaming-capable mode or create
kernel microbenches that bind one prepared layer while retaining the existing
full-model final-logit check.

### Priority 1: low-risk, bit-exact candidates

#### 1.1 IQ2 pair tail-SIMDgroup culling

Execution status: retained as the default; 85.6421 tok/s versus 84.1657 tok/s
rollback, +1.754%, full-vocabulary bit-exact.

Before this phase, the pair template already had `CULL_TAIL_SIMDGROUPS`, but
the IQ2 instantiation used the default `false`. The implementation added and
validated the pre-M5 culled path.

- Expected scope: tail work in the 30.73-second IQ2 stage.
- Hypothesized total improvement: 0.5-2%.
- Risk: low if all threads still participate in staging and barriers.
- Correctness: should remain bit-exact because active rows retain the same MMA
  order.

#### 1.2 Q2 down tail-SIMDgroup culling

Execution status: retained as the default; 84.9390 tok/s versus 84.2893 tok/s
rollback, +0.771%, full-vocabulary bit-exact.

Before this phase, `kernel_mul_mm_id` had `CULL_TAIL_SIMDGROUPS`, but Q2_K did
not instantiate a culled variant. The implementation added and validated it.

- Expected scope: tail work in the 14.98-second Q2 stage.
- Hypothesized total improvement: 0.3-1%.
- Risk: low with the same barrier discipline.

#### 1.3 Enable zero-prefix mask/block-map caching on M1 as an A/B candidate

Execution status: rejected at -10.5956% and removed.

`ds4_gpu_zero_prefix_prefill_mask_cache_enabled()` currently enables the cache
only when the device name contains `M3` (`ds4_metal.m:2010-2016`). The cache
key already includes shape, window, ratio, and padding state.

- Measured opportunity: about 1.94 seconds of raw/static mask fill and 0.34
  seconds of block-map work in the profiled calls.
- Hypothesized total improvement: 1-2%.
- Risk: low-to-medium; verify all compressed visibility and causal-mask cases.

#### 1.4 Specialize fixed Flash dimensions with function constants

The loaded model fixes hidden, expert, route-count, head, and head-dimension
shapes. Move frequently tested runtime branches and divisions into function
constants or dedicated host-name variants for this exact model.

- Targets: IQ2 pair, Q2 down, grouped Q8 low projection, attention.
- Hypothesized total improvement: 1-3% across several kernels.
- Risk: low if arithmetic order is unchanged.

### Priority 2: medium-risk kernel redesigns

#### 2.1 Stage IQ2 lookup tables in threadgroup memory

Execution status: the IQ2 shared-LUT candidate measured -0.6619% and was
removed.

`dequantize_iq2_xxs()` performs divergent constant-table accesses to the
2,048-byte grid and 128-byte sign table on every K step. Other IQ2 kernels in
the same file already copy these tables into threadgroup memory, for example
around `metal/moe.metal:3041-3044` and `metal/moe.metal:3140-3143`.

Prototype a pair kernel that cooperatively stages the grid/sign tables once
per threadgroup, then uses the existing dequantization and MMA order.

- Target: the largest single MoE substage.
- Hypothesized IQ2-kernel improvement: 5-15%.
- Hypothesized total improvement: 1-4%.
- Risk: medium; extra threadgroup memory may reduce occupancy and erase the
  lookup benefit.

#### 2.2 Port the compact 32x32 tile from MXFP4 to IQ2

Execution status: rejected at -0.9678% and removed.

The repository already contains an MXFP4 32x32, two-SIMD-group pair kernel at
`metal/moe.metal:8453-8675`. The IQ2 pair remains 64x32 with four SIMD groups.

Build an IQ2-specific compact variant instead of making the generic template
more complex.

- Potential benefits: half-sized output tile, lower threadgroup footprint,
  lower register footprint per group, better scheduling of irregular tails.
- Hypothesized IQ2-kernel improvement: 5-20%.
- Hypothesized total improvement: 1-5%.
- Risk: medium; doubling output-tile count can increase launch and weight-load
  overhead.

#### 2.3 Add a compact Q2_K down tile

Execution status: rejected at -9.3246% and removed.

Apply the same 32x32/two-SIMD-group experiment to the routed down kernel.

- Target: 31.7% of routed-MoE profiler time.
- Hypothesized Q2-kernel improvement: 5-15%.
- Hypothesized total improvement: 0.5-2%.
- Risk: medium; F16 RHS and expert-scratch writes may respond differently from
  the IQ2 pair path.

#### 2.4 Pre-M5 direct-RHS Q8 grouped low projection

Execution status: rejected and removed because all 129,280 final logits
differed.

The MPP implementation demonstrates a direct-RHS layout, but M1 cannot execute
its TensorOps path. Implement the same dataflow with 8x8 SIMD-group matrices:

- dequantize Q8 weights into a compact threadgroup tile;
- read the dense RHS directly or with less staging;
- specialize for the grouped low-projection shape.

- Measured target: 14.995 seconds in the projection profiler.
- Hypothesized low-projection improvement: 10-25%.
- Hypothesized total improvement: 1-3%.
- Risk: medium-to-high; generic and MPP output-projection paths are not
  guaranteed to be bit-identical per row.

#### 2.5 Implement Q8 q_b to F16 plus head-norm/RoPE fusion

The existing fused entry point is dormant. A pre-M5 implementation could write
directly into the F16 Q buffer and avoid the intermediate F32 Q tensor before
the existing head-normalization/RoPE operation.

- Measured q_b target: 5.492 seconds.
- Hypothesized q_b improvement: 10-25%.
- Hypothesized total improvement: below 1.5%.
- Risk: medium-to-high because F16 narrowing changes numerical behavior unless
  the current path already narrows at an equivalent point.

#### 2.6 Tune attention geometry for head dimension 512

Execution status: NSG4 was retained as the default after an exact rollback
measured 84.5474 tok/s versus 80.3687 tok/s, a +5.199% default advantage.
Further geometry work remains open.

Create explicit variants sweeping:

- query rows per threadgroup: 4, 8, 16;
- keys per traversal block: 32, 64, 128 where memory permits;
- SIMD groups: 4 versus 8;
- D blocking and deliberate threadgroup spill versus large register-resident
  accumulators.

Metal FlashAttention reports that large head dimensions require D blocking and
carefully controlled spilling to avoid register collapse. DS4's head dimension
512 is larger than the common 64-256 range and should not inherit a geometry
without local autotuning.

- Measured target: 26.355 seconds in the outer profiler.
- Hypothesized attention improvement: 10-30%.
- Hypothesized total improvement: 2-7%.
- Risk: high; preserve online-softmax order, masks, compressed-key visibility,
  and F32 output semantics.

#### 2.7 Pre-M5 HC RMS-scale-project fusion

Execution status: rejected at -12.6172% and removed.

M1 currently uses separate RMSNorm and F16 projection because the existing
specialized mode is automatically enabled only for M3-shaped cases
(`ds4_metal.m:20618-20664`). Prototype a pre-M5 variant and validate with the
existing HC fusion checker.

- Measured combined HC-pre opportunity: about 7.87 seconds across attention
  and FFN profiler labels.
- Hypothesized total improvement: 0.5-2%.
- Risk: medium; existing HC checks use tolerance rather than byte identity.

### Priority 3: high-risk architectural experiments

#### 3.1 M1-only asynchronous copy and double buffering

Prototype a separately compiled, opt-in kernel using the community-documented
M1 hardware async-copy path:

- double-buffer A/B K tiles;
- overlap copy/dequantization of K+1 with MMA of K;
- test B-only double buffering before duplicating all 16 KiB of pair staging;
- retain a fully documented fallback.

- Potential target: IQ2 pair, Q2 down, Q8 grouped low projection, attention.
- Potential impact: large if kernels are buffer-stall limited.
- Risk: high; intrinsic availability and behavior can vary with Xcode and GPU
  generation, and 32 KiB staging can force one resident threadgroup.

#### 3.2 Offline IQ2 repacking without expansion

Reorder packed IQ2 blocks to match lane consumption and eliminate address
arithmetic or divergent lookup patterns. Do not expand weights to F16: the
80.76 GiB model already exceeds unified memory.

- Potential impact: moderate if IQ2 unpacking is ALU/constant-cache limited.
- Risk: high; requires a new GGUF-side or load-time layout and careful SSD
  streaming compatibility.

#### 3.3 Fused Q2 down plus six-expert reduction

The explicit sum kernel is only 2.4% of MoE profiler time, so removing that
dispatch alone has a low ceiling. A useful design would also need to avoid a
large portion of expert-scratch traffic without introducing global atomics or
destroying expert-major weight locality.

- Priority: low despite conceptual appeal.
- Risk: very high; changes accumulation order and cross-workgroup ownership.

## What not to prioritize

### Metal 4 MPP/TensorOps on M1

The runtime correctly disables this path. Porting M5 16x16/widening kernels is
not a pre-M5 optimization strategy.

### Replacing GEMV with grouped GEMM

Already implemented. Upstream llama.cpp reports large MoE prefill gains from
this transition, but DS4's 8K path already follows that design.

### Adding gate/up fusion

Already implemented. Disabling it measured 66.62 tokens/s, not an improvement.

### Route-map micro-optimization

The map is 0.7% of MoE profile time. It is not the current bottleneck.

### Focusing on KV copy alone

Raw/compact KV copies were approximately 0.17 seconds across the captured
static-mixed calls, far below the attention and mask kernels.

### Cache or prefetch tuning as the sole strategy

The earlier blanket conclusion about expert readahead was confounded. An exact
eight-run recheck measured 85.3762 tok/s enabled versus 84.5758 disabled, so
readahead remains enabled. Layer page-in is still largely hidden by overlap,
and cache/prefetch policy alone cannot close the remaining target gap; kernel
work dominates the required portfolio.

## Path to 100 tokens/s

At the current independent median of 84.95 tokens/s, 8,192-token prefill takes
about 96.43 seconds. The 100 tokens/s target requires 81.92 seconds, a
reduction of about 14.51 seconds or 15.0% of current runtime.

The original profile showed that no single small patch could close the gap.
The implementation phase confirmed that conclusion: the retained incremental
changes improved attribution-tested performance, while the mask-cache,
shared-LUT, compact-tile, HC-specialization, and direct-RHS candidates could
not contribute to the remaining portfolio. GPU counters are now needed before
assigning another family-specific acceleration target.

The first implementation pass completed the low-risk tail-cull work, rejected
the mask-cache and compact/shared-LUT variants, retained NSG4 attention, and
rejected the direct-RHS Q8 path on correctness. The next engineering sequence
is the remaining-next-steps list above: controlled production repetition,
counters, exact Q8 work, and further attention geometry before any high-risk
async-copy experiment.

Reaching 100 on the same M1 Max and exact model requires a portfolio whose
leading hypotheses are an IQ2 pair redesign, D-blocked head-dimension-512
attention, an exact grouped-Q8 low projection, Q2 down work, and smaller
specialization/fusion gains. No single low-risk hypothesis closes the remaining
17.72% throughput gap. The detailed ranking and generation research are in
`M1_MAX_PREFILL_GENERATION_HYPOTHESES_2026-08-24.md`.

## Sources

### Apple

- Metal Compute on MacBook Pro:
  https://developer.apple.com/videos/play/tech-talks/10580/
- Optimize Metal apps and games with GPU counters:
  https://developer.apple.com/videos/play/wwdc2020/10603/
- Scale compute workloads across Apple GPUs:
  https://developer.apple.com/videos/play/wwdc2022/10159/
- Learn performance best practices for Metal shaders:
  https://developer.apple.com/videos/play/tech-talks/111373/
- Metal Shading Language Specification:
  https://developer.apple.com/metal/Metal-Shading-Language-Specification.pdf
- Metal Performance Primitives Programming Guide:
  https://developer.apple.com/download/files/Metal-Performance-Primitives-Programming-Guide.pdf

### Upstream and independent implementations

- llama.cpp large-batch Metal MoE optimization:
  https://github.com/ggml-org/llama.cpp/pull/13388
- Metal FlashAttention:
  https://github.com/philipturner/metal-flash-attention
- Metal GPU microarchitecture benchmarks:
  https://github.com/philipturner/metal-benchmarks

## Environment

- Apple M1 Max, 64 GiB
- Xcode 26.6, build 17F113
- macOS SDK 26.5
- Metal toolchain 17.6.109.0
- DS4 commit `84cc882352757baf628a1776badf7cc54d584e28`
