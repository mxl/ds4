# M1 Max prefill and generation hypotheses

Date: 2026-08-24

## Scope

This report consolidates the latest exact prefill rechecks, production
generation experiments, cache-policy telemetry, and the next ranked research
program for DeepSeek V4 Flash on an Apple M1 Max with 64 GiB unified memory and
SSD-streamed routed experts.

It supersedes earlier conclusions only where the newer isolated measurements
are stronger. In particular, it supersedes the old production prefill baseline
and the earlier conclusion that expert readahead should be disabled. Historical
measurements remain useful as records of the configurations and system states
in which they were collected.

The machine-readable aggregates are:

- `speed-bench/results/m1-max-prefill-rechecks-2026-08-24.csv`;
- `speed-bench/results/m1-max-generation-experiments-2026-08-24.csv`.

## Evidence conventions

Four evidence classes are kept separate throughout this report:

1. **DS4 production measurements** are independent-process measurements of the
   launchers and are the only production throughput baselines.
2. **DS4 exact paired measurements** compare two sessions following the same
   token trace and require full-vocabulary bit identity. They isolate a feature,
   but their shared global cache makes their absolute throughput diagnostic.
3. **DS4 scheduling experiments** change cache, I/O, or submission policy. They
   should preserve arithmetic, but an experiment is not labeled bit-exact unless
   the exact harness checked it.
4. **External evidence** motivates hypotheses only. Upstream speedups are not
   DS4 measurements and must not be transferred numerically without a local A/B.

## Executive conclusions

- Current 8K production prefill with expert readahead enabled measured 89.01,
  84.95, and 83.99 tok/s, for a median of **84.95 tok/s**.
- Reaching 100 tok/s from 84.95 requires **+17.72% throughput**. The median run
  takes about 96.43 seconds for 8,192 tokens; 100 tok/s takes 81.92 seconds, so
  the wall-time reduction required is about **15.0%**.
- The new generation launcher configuration raises mean steady generation from
  4.15 to **4.49 tok/s** (+8.19%), aggregate generation from 3.15 to **3.66
  tok/s** (+16.19%), and reduces first-token latency from 5,114.966 to
  **3,448.272 ms** (-32.58%).
- The 10 tok/s steady-generation target remains far away. It requires
  **2.227x** the current 4.49 tok/s, equivalent to about a **55.1% token-latency
  reduction**. Cache policy alone cannot close that gap.
- Uniform per-layer quota is a real generation win. Hotlist preloading is not a
  steady-state win under quota, but disabling it materially improves TTFT and
  short-generation aggregate throughput.
- Exact rechecks confirm that static map, layer batching, selected shared
  overlap, selected asynchronous loading, asynchronous early commit, and decode
  readahead are already valuable. These consume much of the generic scheduling
  opportunity and make another cache-only doubling implausible.
- Prefill still needs a portfolio. No single low-risk hypothesis closes the
  remaining 17.72% throughput gap. Metal counters for ALU, buffer, LLC/MMU,
  occupancy, threadgroup limits, and spills are a prerequisite for choosing the
  next kernel geometry.

## Current production baselines

### 8K prefill

| Run | Prefill throughput | Approximate wall time |
| --- | ---: | ---: |
| 1 | 89.01 tok/s | 92.03 s |
| 2 | 84.95 tok/s | 96.43 s |
| 3 | 83.99 tok/s | 97.54 s |
| Median | **84.95 tok/s** | **96.43 s** |
| Target | **100.00 tok/s** | **81.92 s** |

The target arithmetic is:

```text
throughput uplift = 100 / 84.95 - 1 = 17.72%
current wall time = 8192 / 84.95 = 96.43 s
target wall time  = 8192 / 100   = 81.92 s
wall reduction    = 1 - 81.92 / 96.43 = 15.0%
```

The three independent measurements show meaningful system-state variance. The
median is therefore the planning baseline; the 89.01 run is not used alone to
set the remaining gap.

### Generation launcher transition

The old launcher and the new launcher were measured in ABBA order using
independent processes.

| Metric | Old runs | New runs | Old mean | New mean | Change |
| --- | --- | --- | ---: | ---: | ---: |
| Steady tok/s | 4.14, 4.16 | 4.58, 4.40 | 4.15 | **4.49** | **+8.19%** |
| Aggregate tok/s | 3.14, 3.16 | 3.72, 3.60 | 3.15 | **3.66** | **+16.19%** |
| First token | 5135.234, 5094.698 ms | 3476.598, 3419.946 ms | 5114.966 ms | **3448.272 ms** | **-32.58%** |

The new configuration uses per-layer quota, disables the hotlist, enables
expert readahead, and uses seed 8, pread 18, and a 28 GB cache budget.

At 4.49 tok/s, mean token latency is approximately 222.7 ms. A 10 tok/s target
allows 100 ms per token. The required reduction is therefore:

```text
speed multiple = 10 / 4.49 = 2.227x
latency cut    = 1 - 100 / 222.7 = 55.1%
```

## Prefill exact rechecks

All rechecks in this section used full-vocabulary exact comparison.

| Candidate or rollback | Control | Candidate | Candidate delta | Equivalent retained-default advantage | Decision |
| --- | ---: | ---: | ---: | ---: | --- |
| IQ2 pair tail-cull rollback | 85.6421 | 84.1657 | -1.7239% | +1.754% | Retain default |
| Q2 down tail-cull rollback | 84.9390 | 84.2893 | -0.7649% | +0.771% | Retain default |
| NSG4 rollback | 84.5474 | 80.3687 | -4.9424% | +5.199% | Retain default |
| MTL `useResource` hint | 91.8598 | 86.4665 | -5.8712% | n/a | Reject |
| Read-overwrite `mem_none` barrier, preliminary | not retained | not retained | +0.8152% | n/a | Repeat |
| Read-overwrite `mem_none` barrier, larger 8-run A/B | not retained | not retained | -2.2622% | n/a | Remove entirely |
| Disable expert readahead | 85.3762 enabled | 84.5758 disabled | -0.9375% | +0.946% enabled | Keep enabled |

The larger read-overwrite experiment reversed the preliminary result. The
candidate was removed rather than left as a dormant option.

The expert-readahead result is the authoritative prefill conclusion. The old
measurement that appeared to show a large readahead regression was confounded
by other configuration differences. The prefill launcher no longer disables
expert readahead.

Previously rejected candidates remain rejected as documented:

- zero-prefix mask cache: -10.5956%;
- IQ2 shared LUT: -0.6619%;
- IQ2 compact tile: -0.9678%;
- Q2 compact tile: -9.3246%;
- pre-M5 HC specialization: -12.6172%;
- Q8 direct-RHS: all 129,280 final logits differed.

## Generation cache-policy findings

### Uniform per-layer quota

The isolated ABBA used readahead disabled in both arms.

| Arm | Runs | Mean steady throughput |
| --- | --- | ---: |
| Uniform-cache controls | 4.29, 4.28 | 4.285 tok/s |
| Per-layer quota | 4.64, 4.53 | **4.585 tok/s** |

The quota gain is **+7.00%**.

The policy remains opt-in through:

```text
DS4_METAL_ENABLE_STREAMING_EXPERT_PER_LAYER_QUOTA=1
```

The launcher now enables it. The 3,735 slots are distributed over 43 layers as
37 layers with 87 slots and 6 layers with 86 slots:

```text
37 * 87 + 6 * 86 = 3,735
```

### Quota telemetry

| Metric | Control | Per-layer quota | Interpretation |
| --- | ---: | ---: | --- |
| Hits | 8,261 | 16,656 | More selected experts already resident |
| Misses | 14,050 | 9,390 | 4,660 fewer misses |
| Hit rate | 0.370 | 0.639 | Large locality improvement |
| Miss pread | 67.99 GiB | 37.28 GiB | 45.2% less miss-read volume |
| `pread` time | 23,712.822 ms | 6,785.091 ms | 71.4% lower measured read time |
| Missing-wait total | 14,406.698 ms | 34.462 ms | Wait nearly eliminated |
| Six-expert classification | not recorded | 4.56 resident, 1.44 missing | Most routed experts resident at selection |

The access accounting includes more than decode selections:

```text
hotlist preload       3,735
prefill seed          2,064
decode selections    16,512
                     ------
logical accesses     22,311
```

The control hit/miss total is exactly 22,311. The quota hit/miss total is
26,046, exactly one additional 3,735-operation sweep. Current telemetry does
not separate that sweep by phase, so its source should not be inferred from the
aggregate counters. Raw hit-plus-miss totals should not be interpreted as
different token traces or compared as decode-only access counts. Phase-specific
hotlist, seed, and decode counters remain a measurement prerequisite.

### Borrowing globally unused quota

Late-token profiling found that the cache could finish with 3,602 of 3,735
slots populated while low layers were already evicting at their 86/87-slot
local quotas. The borrowing option lets an at-quota layer consume a still-free
global slot. Once the global budget fills, local-first replacement resumes;
under-quota layers can still reclaim borrowed capacity through the global
fallback.

```text
DS4_METAL_ENABLE_STREAMING_EXPERT_QUOTA_BORROW=1
```

Independent-process measurements classify this as another first-token and
short-generation improvement, not a sustained-throughput breakthrough:

| Prefix | Metric | Control | Borrow | Change |
| --- | --- | ---: | ---: | ---: |
| 64 | Median steady tok/s, 3+3 runs | 5.81 | 5.85 | +0.69% |
| 64 | Median aggregate tok/s | 4.69 | 4.83 | +2.99% |
| 64 | Median first token | 2690.831 ms | 2389.936 ms | **-11.18%** |
| 512 | Mean steady tok/s, 2+2 runs | 4.995 | 4.98 | -0.30% |
| 512 | Mean aggregate tok/s | 3.465 | 3.52 | +1.59% |
| 512 | Mean first token | 5843.010 ms | 5515.135 ms | **-5.61%** |

An eight-token paired full-model check compared 1,163,520 logits over nine
frontiers and eight selected token IDs with byte-identical outputs. The M1 Max
launcher enables borrowing because it reduces startup latency while remaining
neutral within repeatability for sustained decode.

### Hotlist under quota

The hotlist was isolated with quota enabled and readahead disabled.

| Metric | Hotlist runs | No-hotlist runs | Means | No-hotlist change |
| --- | --- | --- | --- | ---: |
| Steady tok/s | 4.33, 4.51 | 4.48, 4.40 | 4.42 vs 4.44 | +0.45% |
| Aggregate tok/s | 3.23, 3.41 | 3.63, 3.58 | 3.32 vs 3.605 | **+8.58%** |
| First token | 5290.470, 4810.423 ms | 3535.352, 3556.616 ms | 5050.447 vs 3545.984 ms | **-29.79%** |

The correct interpretation is not that hotlist removal improves steady decode.
Steady throughput is neutral within ordinary repeatability. It is a TTFT and
short-generation win because it avoids expensive eager preload work. The
launcher therefore disables the hotlist.

## Exact paired generation rechecks

Every comparison below was full-vocabulary bit-identical. The paired harness
shares one global cache across two sessions following the same token trace.
Its approximately 6.5-7 tok/s values are diagnostic isolation measurements,
not production throughput baselines and not directly comparable to the
independent-process 4.49 tok/s result.

| Feature | Enabled/default | Disabled/candidate | Reported effect | Decision |
| --- | ---: | ---: | ---: | --- |
| Current split 2/32 vs no split 0/0 | 7.0680 | 6.9829 | no-split -1.20% | Keep split |
| Static map | 6.6071 | 5.0577 | default +30.63% | Keep |
| Layer batch | 7.1140 | 5.1536 | default +38.04% | Keep |
| Selected shared overlap | 6.5664 | 5.7069 | default +15.06% | Keep |
| Selected async load | 6.8674 | 6.4308 | default +6.79% | Keep |
| Async early commit | 6.7623 | 6.0082 | default +12.55% | Keep |
| Decode expert readahead, pooled | 6.747 | 6.516 | enabled +3.55% | Keep enabled |

The two exact readahead pairs were 6.7075 enabled versus 6.3964 disabled and
6.7880 enabled versus 6.6399 disabled. The launcher no longer disables
readahead when quota is enabled.

With quota borrowing enabled, further SSD split-schedule checks favored the
production `4/0` schedule. Every run compared 10,471,680 logits over 81
frontiers and 80 selected token IDs exactly:

| Control | Candidate | Control tok/s | Candidate tok/s | Candidate change |
| --- | --- | ---: | ---: | ---: |
| 4/0 | 4/16 | 8.0921 | 8.0107 | -1.01% |
| 4/0 | 2/32 | 8.4941 | 8.4395 | -0.64% |
| 4/0 | 0/0 | 8.2692 | 8.1548 | -1.38% |

Do not enable a second SSD decode split from these results.

Two address-layout ideas did not clear promotion gates:

- Expert address table: a first short run was +13.3%, but long runs were
  -2.18% and +0.25%. The two long runs pool to about -0.98%; reject.
- Compact address: +0.71% in one run, below the repeatability threshold; do not
  promote without stronger evidence.
- Fixed-top-6 Q2 selected-slot loop expansion: byte-identical, +0.26% at a
  64-token prefix and -0.05% at a 512-token prefix. The change was neutral and
  added a second kernel/pipeline, so it was reverted.
- Parallelizing the four-row selected IQ2 SwiGLU epilogue was byte-identical but
  measured 8.3221 tok/s versus 8.3799 tok/s for the original serial epilogue;
  it was reverted.
- Replacing the IQ2 scalar signed products with `float4` dot products improved
  one independent steady run from 6.03 to 6.15 tok/s, but changed 129,277 of
  129,280 logits at the first paired frontier. The top token remained stable in
  that short check, but the arithmetic drift and small gain fail the exactness
  requirement; it was reverted.
- A tiny-batch IQ2 grouped-address MMA verifier completed correctly but took
  about 1.38 seconds per five-row DSpark verifier call, materially slower than
  the selected-address path; it was reverted.
- Capping forced DSpark proposals at two tokens raised draft acceptance to
  72.22%, but end-to-end generation was only 3.43 tok/s. The 6 GiB resident
  support model itself reduced target-only generation to 3.01 tok/s with the
  28 GB cache; reducing the cache budget to 20 GB recovered only 3.68 tok/s.
  DSpark cannot close the single-M1 target while its support weights remain
  resident in this memory configuration.
- Increasing the routed cache budget to 44 GB reduced steady generation to
  4.42 tok/s. Leaving those buffers pageable instead of locked was catastrophic
  at 1.00 steady tok/s. The 64 GiB machine cannot turn the 80.76 GiB model into
  an effectively resident workload by enlarging or paging this cache.
- Implemented an opt-in lossless IQ2_XXS cache representation that expands each
  cached gate/up block from 66 to 70 bytes: the original half scale and grid
  indices are retained, while packed 7-bit sign indices are replaced with exact
  sign-mask bytes and the exponent nibble is stored separately. The Metal kernel
  preserves the original scalar product, block scaling, SIMD reduction, and
  final quarter-scale order. Focused raw-versus-derived tests are byte-exact for
  the F32 mid buffer, expert outputs, and final outputs across synchronous,
  pending, GPU-copy, and mixed raw-fallback cache routes. The representation is
  behind `DS4_METAL_ENABLE_STREAMING_EXPERT_PREDECODE_IQ2=1`, expands combined
  expert residency by about 1.037x, and remains disabled by default. Conversion
  runs in parallel with the expert pread workers, and the resident/missing split
  can overlap derived resident work with missing-expert I/O. The official
  `metal-ssd-streaming-cache-pressure` logprob vector passes with the production
  path enabled. A longer 160-token, 20 GB A/B measured 3.09 aggregate / 3.52
  steady tok/s for predecode versus raw controls of 3.83 / 4.28 and 3.52 / 4.07;
  candidate steady throughput was about 15.7% below the control mean. At 8K,
  prefill was effectively neutral at 72.48 tok/s versus 72.79 tok/s (-0.43%).
  Separate 28 GB runs ranged from effectively neutral to materially slower under
  SSD variance. The representation
  is exact, but removing IQ2 sign-table decoding does not offset conversion,
  larger cache entries, and remaining routed/attention costs on this machine.
- A size-neutral 66-byte variant embedded the four exponent bits in the parity
  of four expanded sign bytes. It remained byte-exact, but parity recovery in
  the Metal inner loop reduced the 20 GB run to 2.10 aggregate / 2.45 steady
  tok/s, so it was reverted in favor of the faster 70-byte research path.
- An actual-shape resident microbenchmark then isolated the IQ2 pair SwiGLU
  kernels from SSD I/O, conversion, Q2 down projection, and command scheduling.
  At input 4096, expert width 2048, top-6, 256 tokens, and 1536 pair rows, the
  complete 12,582,912-byte F32 mid output was byte-identical. A repeated run
  measured raw median 103,072.625 us versus predecoded 101,608.438 us, only a
  1.0144x median speedup (1.75% by trimmed mean). This is far below the 15%
  threshold needed to justify a dual raw/predecoded hot-expert pool. Lazy hot
  promotion is therefore rejected; IQ2 sign decoding is not a material enough
  bottleneck to move end-to-end generation toward 20 tok/s.

## Audit corrections

Three audit corrections are now part of the durable record:

1. The IQ2 focused test selector does reach the intended pair candidate. It
   bypasses an MPP-mask exclusion; it does not disable pair fusion.
2. Existing README MXFP4 examples were valid, not stale. New IQ2/Q2 streaming
   examples were added alongside them.
3. The earlier expert-readahead conclusion was confounded. The exact isolated
   prefill and decode results above supersede it.

## Why cache policy cannot reach 10 tok/s alone

Per-layer quota converts a badly distributed global capacity budget into useful
layer-local residency. The telemetry proves that it removes a large amount of
miss I/O and nearly all measured missing wait. Once that correction is made,
the remaining decode time is not dominated by the same cache-policy defect.

The exact rechecks also show that DS4 already has large generic runtime wins in
place:

- static map: +30.63% over disabled;
- layer batching: +38.04%;
- selected shared overlap: +15.06%;
- selected asynchronous load: +6.79%;
- asynchronous early commit: +12.55%;
- decode readahead: +3.55% pooled.

These percentages are isolated feature effects in the diagnostic harness and
are not additive. They do show that mapping, batching, overlap, asynchronous
loading, early submission, and readahead are already doing substantial work.
Another policy adjustment may yield a few percent, but a 2.227x step requires a
new algorithmic or kernel-level source of parallelism.

## Ranked generation hypotheses

### 1. Reduce DSpark target-verifier cost under SSD streaming

**Class:** working experimental speculative path; architecture-dependent
acceleration.

The SSD-streaming guard, support-model availability, persistent support views,
and support/base expert-cache collision are resolved behind
`DS4_ENABLE_EXPERIMENTAL_SSD_DSPARK=1`. A forced eight-token smoke proposed 16
drafts, accepted four, made one direct full commit and two direct partial
commits, and reported zero verifier errors.

The remaining blocker is target verification cost. In a 32-token exploratory
run at confidence 0.6, DSpark measured 2.56 aggregate and 5.27 steady tok/s,
versus 3.66 aggregate and 5.58 steady tok/s for a separate ordinary run. The
DSpark run proposed only three tokens and accepted one; its one verifier pass
spent about 1.54 seconds in target layers. These are not balanced promotion
measurements, but they show that the current verifier cannot reach 10 tok/s.
Confidence-pruned one-token drafts now use the ordinary IQ2/Q2 one-token SSD
cache path instead of attempting an unmapped full-tensor batch fallback; a
two-frontier smoke then reported zero unavailable verifiers and zero errors.

The working hypothesis is **1.3-1.8x**, not a forecast. The result depends on:

- draft acceptance rate on the actual DS4 trace;
- cost of the MTP head and verification pass;
- extra routed-expert reads caused by draft/verify execution;
- whether accepted tokens amortize SSD and Metal submission overhead;
- cache rollback and KV state cost on rejection.

For greedy generation, accepted output must remain exactly the same as normal
greedy generation. Measure accepted drafts per proposal, accepted tokens per
verify call, MTP-head time, verify time, extra miss bytes, and net tok/s. A high
acceptance rate is insufficient if verification doubles expert traffic.

External MLX evidence reports architecture-dependent MTP gains, including about
1.5-1.57x on a dense model and smaller gains on some MoE models. Those are
external results on different models and hardware; they justify measuring MTP,
not assuming the same DS4 speedup.

### 2. Redesign selected IQ2/Q2 GEMV while preserving reduction order

**Class:** exact kernel redesign.

Decode repeatedly executes selected routed-expert IQ2_XXS gate/up and Q2_K
down work at very small batch sizes. The next kernel should target the actual
selected-row shapes, preserve the current lane and reduction order, and reduce
one or more of:

- codebook and sign-table address work;
- packed-weight extraction instructions;
- repeated expert-base address calculation;
- underfilled SIMD groups;
- temporary-buffer traffic between gate/up, activation, and down stages.

The expert-address-table and compact-address experiments show that address
changes alone are not enough. A useful redesign must alter the instruction and
memory balance of the GEMV, not merely move pointer arithmetic.

### 3. Speculative next-token expert prefetch

**Class:** scheduling-only and exact if predictions affect only prefetch.

Use current-token hidden/router information to rank experts likely to be needed
by the next token, issue low-priority reads, and discard incorrect predictions
without changing routing. Measure prediction precision, useful bytes, wasted
bytes, on-time arrivals, and interference with current-token reads.

This is more promising after quota because a correct prefetched expert now has
a stable layer-local slot. It must be throttled: aggressive wrong prefetch can
recreate the page-cache and I/O contention that quota removed.

### 4. Weighted per-layer quota and hot set

**Class:** scheduling-only.

Uniform quota gives each layer 86 or 87 slots. The next incremental policy can
weight layers by measured miss cost, expert entropy, or reuse distance while
keeping a hard minimum per layer. This is expected to be incremental after the
uniform +7.00% win.

Do not reintroduce the eager global hotlist. A weighted hot set should be
learned from sustained decode and populated lazily or within an explicit TTFT
budget.

### 5. Separate expert-read file descriptor with Darwin no-cache semantics

**Class:** scheduling/I/O-only.

Test a dedicated expert-read descriptor using Darwin `F_NOCACHE` or the closest
safe equivalent to an `O_DIRECT`-style path. Keep metadata and ordinary model
reads on the existing descriptor. The goal is to prevent streamed expert reads
from evicting more valuable pages while preserving predictable positional I/O.

This must be an A/B, not a presumed win. External Darwin adaptations have also
reported cases where bypassing cache slowed decode because prefill had warmed
useful expert pages. Record page-cache pressure, miss bytes, read latency, and
TTFT/steady effects separately.

### 6. Reduce bind and buffer-preparation overhead

**Class:** exact runtime optimization.

Static map and layer batching are already large wins, but per-token resource
binding, temporary argument construction, and buffer preparation may still be
visible. Profile CPU submission time and GPU idle gaps before changing this
path. Reuse immutable argument state and persistent buffers only where counters
show repeated host work.

### 7. Persistent dispatch or indirect command buffers

**Class:** exact runtime/dispatch optimization, conditional priority.

Pursue persistent kernels or indirect command buffers only if Metal System
Trace shows dispatch-bound gaps after I/O waits are removed. These designs add
state-management and debugging cost and will not help an ALU-, buffer-, or
MMU-bound selected GEMV.

## Ranked prefill portfolio

The current gap is 17.72% throughput. The ranges below are hypotheses for total
prefill improvement, not promises and not additive without overlap analysis.

| Rank | Hypothesis | Kernel-local hypothesis | Estimated total effect | Exactness class | Primary gate |
| ---: | --- | ---: | ---: | --- | --- |
| 1 | IQ2 pair kernel redesign | 10-25% | about 2.6-6.4% | Exact if reduction order is preserved | ALU/register/TG-memory counters |
| 2 | D-blocked head-dimension-512 attention | n/a | about 2-5% | Exact only with preserved online-softmax order | Occupancy and spill counters |
| 3 | Exact grouped Q8 low projection | n/a | about 1.3-3.1% | Exact | Full-logit identity |
| 4 | Q2 down redesign | n/a | about 0.6-1.9% | Exact if reduction order is preserved | Buffer/ALU counters |
| 5 | `q_b`/norm fusion | n/a | below 1.5% | Exact path preferred; narrowing is lossy | Numerical placement audit |
| 6 | Function specialization | n/a | about 1-3% | Exact | Compiler statistics and A/B |

### IQ2 pair kernel

The IQ2 routed gate/up stage remains the largest single MoE substage in the
existing profile. A 10-25% kernel improvement maps to only about 2.6-6.4% total
prefill because the whole runtime includes attention, Q8 projections, Q2 down,
shared experts, and other work. The rejected shared-LUT and compact-tile
experiments eliminate two simple implementations, not the redesign space.

The next design should be selected only after counters distinguish among:

- integer/codebook ALU pressure;
- constant or buffer read pressure;
- register-limited occupancy from accumulators;
- threadgroup-memory residency limits;
- tail underutilization;
- spills introduced by dequantization state.

### D-blocked `dk=512` attention

NSG4 is retained and exact, but head dimension 512 remains unusually large for
register-resident attention. Deliberate D blocking can trade extra movement for
higher occupancy and controlled spills. The online-softmax update order, mask
semantics, compressed visibility, and F32 output semantics must remain stable
for the exact path.

### Exact grouped Q8 low projection

The rejected direct-RHS candidate changed every final logit, so it cannot be
revived unchanged. A replacement must preserve the existing arithmetic and
reduction order while reducing staging or improving grouped geometry. The full
129,280-logit comparison remains the gate.

### Q2 down redesign

The retained Q2 tail cull is a measured +0.771% default advantage. The rejected
compact tile shows that simply shrinking the tile is harmful. Counter-guided
work should focus on packed decode, RHS reuse, and tails without doubling
dispatch or weight-load overhead.

### `q_b`/norm fusion

This has a low total ceiling. A fusion that narrows F32 to F16 earlier is lossy
unless the narrowing occurs at the same semantic point as the control. Keep an
exact fusion as the primary hypothesis; classify an early-narrowing version as
lossy and do not mix its performance result with the exact target.

### Function specialization

The model fixes dimensions and route count. Function constants or dedicated
pipeline variants can remove branches, divisions, and dynamic geometry across
several kernels. This is lower risk than a new arithmetic path, but compiler
statistics must show that specialization actually removes work rather than
only multiplying pipeline variants.

## Hypothesis classes and promotion gates

### Exact

These may change implementation but must retain full-vocabulary bit identity:

- selected IQ2/Q2 GEMV redesign preserving reduction order;
- exact grouped Q8 low projection;
- exact function specialization;
- bind/buffer preparation reduction;
- persistent/ICB submission changes;
- greedy MTP with exact verification and rollback.

Promotion gate: repeated paired or balanced A/B, full-vocabulary byte identity,
and a gain above the experiment's repeatability threshold.

### Scheduling-only

These change when or where bytes are loaded, not model arithmetic:

- speculative expert prefetch;
- weighted per-layer quota;
- lazy layer-local hot sets;
- expert-read descriptor/cache policy;
- expert readahead.

Promotion gate: exact output check where supported, independent-process ABBA,
and telemetry showing that the gain comes from reduced waits or overhead rather
than a changed trace.

### Lossy

These are outside the exact-output target unless explicitly accepted:

- changed reduction order;
- early F16 narrowing;
- approximate lookup/dequantization;
- reduced-vocabulary verification;
- altered sampling or routing.

Lossy candidates require separate quality and tolerance criteria. Their speed
must never be reported as progress toward the exact target without qualification.

### Blocked

These cannot be measured locally without prerequisite work:

- Metal 4 MPP/TensorOps on M1: unavailable hardware/API path;
- fully resident execution: model and runtime allocation exceed unified memory;
- 16K single-chunk prefill: current path failed during attention batch encode.

DSpark with SSD streaming is no longer blocked, but it remains experimental and
is not promoted because verifier overhead currently outweighs its accepted
drafts on the measured M1 Max trace.

## Counter and measurement prerequisites

Before another major Metal kernel is selected, capture per-encoder or
per-dispatch evidence for:

- top limiter and ALU utilization;
- integer, FP16, and FP32 instruction mix;
- buffer read/write limiter and bytes;
- LLC and MMU limiter/activity;
- occupancy and theoretical occupancy;
- threadgroup-memory allocation and limiting residency;
- register allocation and spill bytes;
- active SIMD lanes and tail utilization;
- CPU encode time, queue gaps, and GPU duty cycle.

Apple's profiling guidance explicitly recommends starting with limiter counters
and correlating occupancy with resource use. Low occupancy alone does not prove
that a larger grid or smaller tile will help.

Every performance experiment should state:

- production independent processes or shared-cache diagnostic harness;
- ABBA/BAAB order and run counts;
- cold, warm, or mixed cache state;
- exactness method and vocabulary size;
- median/mean definition;
- throughput, TTFT, and aggregate latency when generation is involved;
- relevant cache and I/O telemetry.

## External transfer evidence

The following sources motivate experiments but do not establish DS4 gains.

| Source | External observation | DS4 implication |
| --- | --- | --- |
| Apple Metal feature tables and documentation | Features vary by GPU family; newer Metal/Tensor paths cannot be assumed on M1 | Keep M1 paths separate from M5/Metal 4 hypotheses |
| Apple WWDC GPU-counter guidance | Start with limiters; correlate bandwidth, occupancy, and resource exhaustion | Counters are prerequisite to tile redesign |
| llama.cpp PR #9698 | Reduced Metal command-encoding overhead improved token generation on external models, while prompt processing changed little | Profile DS4 submission gaps; do not assume prefill gain |
| llama.cpp PR #11427 | Residency sets removed external memory-residency overhead in a different runtime | Audit residency/buffer lifetime only if counters show it |
| llama.cpp PR #13388 | Expert-major mapping plus regular matmul produced large MoE prefill gains on external models | DS4 already consumes this major generic opportunity |
| llama.cpp PR #25294 | External SSD-routed-expert streaming uses per-layer slots, async positional reads, and direct-I/O-style policy | Supports local quota and separate-FD experiments; Darwin result remains workload-dependent |
| llama.cpp discussion #5617 | IQ codebook lookup can be compute-unfriendly on older Apple Silicon | Supports an IQ2 instruction-balance redesign, not a simple thread-count sweep |
| Metal FlashAttention | Large head dimensions can require D blocking and deliberate controlled spilling | Strong transfer hypothesis for DS4 `dk=512`, subject to exact local validation |
| MLX-LM PR #990 | Native MTP can improve generation, with speedup strongly dependent on acceptance and verify/head cost | Measure DS4 acceptance and SSD traffic before forecasting benefit |

URLs:

- Apple Metal feature set tables:
  https://developer.apple.com/metal/Metal-Feature-Set-Tables.pdf
- Apple Metal documentation:
  https://developer.apple.com/documentation/metal/
- Apple, “Optimize Metal apps and games with GPU counters”:
  https://developer.apple.com/videos/play/wwdc2020/10603/
- llama.cpp PR #9698:
  https://github.com/ggml-org/llama.cpp/pull/9698
- llama.cpp PR #11427:
  https://github.com/ggml-org/llama.cpp/pull/11427
- llama.cpp PR #13388:
  https://github.com/ggml-org/llama.cpp/pull/13388
- llama.cpp PR #25294:
  https://github.com/ggml-org/llama.cpp/pull/25294
- llama.cpp discussion #5617:
  https://github.com/ggml-org/llama.cpp/discussions/5617
- Metal FlashAttention:
  https://github.com/philipturner/metal-flash-attention
- MLX-LM PR #990:
  https://github.com/ml-explore/mlx-lm/pull/990

## Recommended execution order

1. Capture Metal counters for selected decode IQ2/Q2 kernels and the dominant
   prefill IQ2, attention, Q8-low, and Q2 kernels.
2. Build an SSD-streaming-compatible MTP measurement path and obtain the support
   GGUF; measure acceptance, verify cost, and extra expert traffic before broad
   implementation.
3. Prototype one reduction-order-preserving selected IQ2/Q2 GEMV redesign based
   on the decode counters.
4. Prototype D-blocked `dk=512` attention based on occupancy/spill evidence.
5. Run weighted per-layer quota and speculative expert-prefetch simulations from
   recorded traces before changing the runtime policy.
6. Test a separate Darwin expert-read descriptor in both cold-start and
   prefill-warmed decode conditions.
7. Pursue bind reduction or persistent/ICB execution only if traces show CPU or
   dispatch gaps.

## Final position

The latest work materially improves both phases: production prefill is now
84.95 tok/s median, and the production generation configuration improves
steady throughput, aggregate throughput, and TTFT. Exact isolation also removes
ambiguity around readahead and confirms that several major scheduling features
must remain enabled.

The remaining targets require different strategies. Prefill needs a measured
kernel portfolio capable of removing about 15% wall time. Generation needs more
than cache tuning: the 2.227x gap makes MTP/speculation or a major selected-GEMV
redesign the leading paths. In both cases, the next decision should be driven by
Metal counters and exact A/B gates rather than another broad flag sweep.
