## Benchmarking

Here we collect prefill and generation speed obtained with different hardware.

Run `ds4-bench` as:

```
./ds4-bench \
  -m ds4flash.gguf \
  --prompt-file speed-bench/promessi_sposi.txt \
  --ctx-start 2048 \
  --ctx-max 65536 \
  --step-incr 2048 \
  --gen-tokens 128
```

Provide PR including your numbers if your hardware was not already tested.
Call the benchmark csv file something like `m3_max.csv` or alike, so that
it is clear what hardware was used for the benchmark.

To generate an SVG graph from a CSV file:

```
python3 speed-bench/plot_speed.py speed-bench/m3_max.csv --title "M3 Max t/s"
```

The script uses only the Python standard library. By default it writes a file
next to the CSV using the `_ts.svg` suffix, such as `speed-bench/m3_max_ts.svg`.

### Metal IQ2 pair kernel benchmark

Build and run the resident, production-shape IQ2_XXS pair SwiGLU comparison:

```sh
make metal-iq2-pair-bench
./speed-bench/metal_iq2_pair_bench
```

The harness compares the production raw 66-byte and lossless predecoded
70-byte selected-address kernels at the DeepSeek V4 Flash shape: input 4096,
expert width 2048, top-6, and 256 tokens. Six compact expert fixtures remain
resident; SSD reads and predecode conversion are outside the timed region. It
first requires the complete F32 mid buffer to be byte-identical, then reports
Metal GPU median, trimmed mean, minimum, p95, and speedup across alternating
raw/predecoded iterations.

### Metal Q2_K selected-slot down kernel benchmark

Build and run the resident one-token selected-slot down comparison:

```sh
make metal-q2-selected-down-bench
./speed-bench/metal_q2_selected_down_bench
```

The harness keeps six compact synthetic Q2_K experts resident and compares the
same selected-slot F32-RHS kernel with 1, 2, and 4 SIMDgroups per threadgroup.
Every SIMDgroup owns four output rows; only threadgroup row coverage and launch
geometry change. Setup is outside the timed command buffers. The harness
poisons and verifies all 4096 F32 outputs byte-for-byte, warms every variant 16
times, then collects 64 balanced-order GPU timestamp samples per variant and
reports median, 10% trimmed mean, minimum, p95, speedups, and fixture memory.

### Metal dense Q8 8192x4096 benchmark

Build and run the resident one-token `8192 -> 4096` Q8_0 baseline:

```sh
make metal-dense-q8-8192x4096-bench
./speed-bench/metal_dense_q8_8192x4096_bench
```

The harness keeps a deterministic 34 MiB Q8_0 fixture resident and times the
generic `kernel_mul_mv_q8_0_f32` with the production 32x4 launch and `nr0=2`.
It poisons all 4096 outputs, requires two complete runs to be byte-identical,
warms the kernel 16 times, and collects 64 Metal GPU timestamp samples. It is
the reusable baseline for future arithmetic-identical candidates at this shape.

### Metal decode schedule A/B

Build the balanced, same-engine Metal decode comparison with:

```
make metal-decode-schedule-bench
./speed-bench/metal_decode_schedule_bench \
  -m ds4flash.gguf \
  --include-selection
```

The harness prefills two sessions and alternates both variant order and
variant-to-session assignment. It aborts unless every full-vocabulary logit
row is bit-identical and, with `--include-selection`, both variants select the
same non-EOS token. Use `--candidate-env NAME` to measure a rollback control,
or `--help` to compare explicit split schedules.

For a real 80.76 GiB IQ2_XXS/Q2_K SSD decode A/B on a 64 GiB M1 Max, using
the generation-oriented 28 GB expert cache, run:

```sh
DS4_METAL_ENABLE_STREAMING_PREFILL_CACHE_SEED=1 \
DS4_METAL_STREAMING_PREFILL_CACHE_SEED_K=8 \
DS4_METAL_DISABLE_STREAMING_EXPERT_READAHEAD=1 \
DS4_METAL_STREAMING_EXPERT_PREAD_THREADS=18 \
./speed-bench/metal_decode_schedule_bench \
  -m ./ds4flash.gguf \
  --prompt-file speed-bench/promessi_sposi.txt \
  --ssd-streaming \
  --ssd-streaming-cache-experts 28GB \
  --prefill-chunk 4096 \
  --include-selection
```

This retains the harness's two sessions and exact full-vocabulary frontier
comparison; SSD streaming only changes model residency and disables the
whole-file weight warmup.

To try the rollback-safe per-layer expert-cache quota candidate for SSD decode,
run a separate process with:

```sh
DS4_METAL_ENABLE_STREAMING_EXPERT_PER_LAYER_QUOTA=1 \
./speed-bench/metal_decode_schedule_bench \
  -m ./ds4flash.gguf \
  --prompt-file speed-bench/promessi_sposi.txt \
  --ssd-streaming \
  --ssd-streaming-cache-experts 3735 \
  --prefill-chunk 4096 \
  --include-selection
```

The candidate partitions the configured global expert count across the model's
actual layers without increasing that count. For 3735 experts and 43 layers,
the base quota is 86 and the first 37 layers receive 87. At quota, admission
prefers a safe victim from the same layer using the existing hotness and
last-used ordering; global pruning remains the fallback. The policy is off
unless the environment variable is exactly `1`.

Use independent processes for control and candidate measurements. Expert-cache
state is global to the Metal engine, so changing this environment variable per
token inside the one-engine A/B harness does not produce isolated cache states.

To compare the default pre-M5 ratio-4 compressor pack/transpose fusion with the
legacy decode path, including token selection, use:

```
./speed-bench/metal_decode_schedule_bench \
  --candidate-env DS4_METAL_DISABLE_PRE_M5_COMPRESSOR_RATIO4_DECODE_PACK_FUSION \
  --include-selection \
  --tokens 1024
```

### Metal prefill variant A/B

Build the balanced prefill comparison. To compare the default resident pre-M5
MXFP4 pair tail-SIMDgroup cull against the original pair kernel, make the
rollback path the candidate:

```
make metal-prefill-variant-bench
./speed-bench/metal_prefill_variant_bench \
  --candidate-env DS4_METAL_DISABLE_PRE_M5_MXFP4_MOE_MM_ID_PAIR_TAIL_SIMDGROUP_CULL
```

To isolate the default routed-down tail-SIMDgroup cull from the retained pair
default, use its down-specific rollback as the candidate:

```
./speed-bench/metal_prefill_variant_bench \
  --candidate-env DS4_METAL_DISABLE_PRE_M5_MXFP4_MOE_MM_ID_DOWN_TAIL_SIMDGROUP_CULL
```

The harness uses one Metal engine. Resident runs retain fresh sessions for every
run; SSD-streaming runs reuse one session and invalidate it before each warmup
and measured prefill, avoiding repeated large Metal graph allocation/free while
still forcing a full prefill-state reset from token zero. It warms both variants
with at least 32 tokens, prints each run before starting it, alternates
control/candidate order in ABBA and BAAB blocks, poisons host logit buffers
before copying, and aborts unless every final full-vocabulary logit row is
bit-identical. Defaults are an 8192-token prefix, an automatically sized
8193-token context, and two repeats; the resident default uses a 4096-token
prefill chunk and warms mapped weights. Use `--help` to override them.

To compare the default pre-M5 large-prefill head-dimension-512 FlashAttention
geometry (`nqptg=8`, `ncpsg=64`, `nsg=4`) against the original
eight-SIMD-group kernel, make the rollback path the candidate:

```sh
./speed-bench/metal_prefill_variant_bench \
  --candidate-env DS4_METAL_DISABLE_PRE_M5_FLASH_ATTN_PREFILL_NSG4
```

The default applies only on pre-M5 Apple Silicon for non-vector dk512 raw or
static-mixed prefill with at least 2048 query rows. Smaller and tail calls keep
NSG8; automatic selection requires complete eight-query and 64-key blocks. Both
geometries keep eight query rows and 64-key traversal blocks, so the
8x8-matrix, key traversal, and online-softmax orders remain unchanged; only the
compile-time SIMD-group function constant changes.

For the real 80.76 GiB SSD-streaming configuration used for 8192-token prefill
measurements on the 64 GiB M1 Max, run the same harness with:

```sh
DS4_METAL_ENABLE_STREAMING_PREFILL_LAYER_PAGEIN=1 \
DS4_METAL_STREAMING_PREFILL_LAYER_PREPARE_THREADS=8 \
DS4_METAL_STREAMING_PREFILL_LAYER_PREPARE_AHEAD=2 \
DS4_METAL_DISABLE_STREAMING_EXPERT_READAHEAD=1 \
./speed-bench/metal_prefill_variant_bench \
  -m ./ds4flash.gguf \
  --prompt-file speed-bench/promessi_sposi.txt \
  --candidate-env DS4_METAL_DISABLE_PRE_M5_IQ2_XXS_MOE_MM_ID_PAIR_TAIL_SIMDGROUP_CULL \
  --ssd-streaming \
  --ssd-streaming-cache-experts 1 \
  --prefill-chunk 8192
```

To measure the Q2_K routed-down rollback with the same streaming setup, use:

```sh
DS4_METAL_ENABLE_STREAMING_PREFILL_LAYER_PAGEIN=1 \
DS4_METAL_STREAMING_PREFILL_LAYER_PREPARE_THREADS=8 \
DS4_METAL_STREAMING_PREFILL_LAYER_PREPARE_AHEAD=2 \
DS4_METAL_DISABLE_STREAMING_EXPERT_READAHEAD=1 \
./speed-bench/metal_prefill_variant_bench \
  -m ./ds4flash.gguf \
  --prompt-file speed-bench/promessi_sposi.txt \
  --candidate-env DS4_METAL_DISABLE_PRE_M5_Q2_K_MOE_MM_ID_DOWN_TAIL_SIMDGROUP_CULL \
  --ssd-streaming \
  --ssd-streaming-cache-experts 1 \
  --prefill-chunk 8192
```

The resident MXFP4 pair and routed-down rollback examples above remain the
appropriate controls for MXFP4 models.

`--ssd-streaming-cache-experts N` selects an exact dynamic expert count;
`NGB` supplies the routed memory budget understood by the engine. SSD-streaming
runs skip the resident harness's whole-file weight warmup, matching
`ds4-bench`; variant warmups, ABBA/BAAB ordering, and full-logit equality checks
remain unchanged.
