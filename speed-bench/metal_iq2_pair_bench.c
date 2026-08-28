#include "ds4_gpu.h"

#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define BENCH_NAME "metal-iq2-pair-bench"

enum {
    INPUT_DIM = 4096,
    MID_DIM = 2048,
    TOTAL_EXPERTS = 256,
    TOP_K = 6,
    N_TOKENS = 256,
    PAIR_ROWS = N_TOKENS * TOP_K,
    QK_K = 256,
    BLOCKS_PER_ROW = INPUT_DIM / QK_K,
    WARMUP_SAMPLES = 16,
    TIMED_SAMPLES = 64,
};

typedef struct {
    _Float16 d;
    uint16_t qs[QK_K / 8];
} block_iq2_xxs;

typedef struct {
    _Float16 d;
    uint8_t grid[32];
    uint8_t sign_mask[32];
    uint8_t packed_exponent[4];
} block_iq2_xxs_predecoded;

typedef struct {
    double median;
    double trimmed_mean;
    double minimum;
    double p95;
} sample_stats;

bool ds4_log_is_tty(FILE *fp) {
    (void)fp;
    return false;
}

static double now_seconds(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec / 1.0e9;
}

static int compare_double(const void *a, const void *b) {
    const double av = *(const double *)a;
    const double bv = *(const double *)b;
    return (av > bv) - (av < bv);
}

static sample_stats summarize(const double *samples, size_t count) {
    double sorted[TIMED_SAMPLES];
    memcpy(sorted, samples, count * sizeof(sorted[0]));
    qsort(sorted, count, sizeof(sorted[0]), compare_double);
    const size_t trim = count / 10u;
    double sum = 0.0;
    for (size_t i = trim; i < count - trim; i++) sum += sorted[i];
    return (sample_stats) {
        .median = count % 2u ? sorted[count / 2u] :
            0.5 * (sorted[count / 2u - 1u] + sorted[count / 2u]),
        .trimmed_mean = sum / (double)(count - 2u * trim),
        .minimum = sorted[0],
        .p95 = sorted[(95u * count + 99u) / 100u - 1u],
    };
}

static void fill_raw_expert(block_iq2_xxs *blocks,
                            uint32_t expert_slot,
                            uint32_t salt) {
    for (uint32_t row = 0; row < MID_DIM; row++) {
        for (uint32_t block = 0; block < BLOCKS_PER_ROW; block++) {
            block_iq2_xxs *value =
                blocks + ((uint64_t)row * BLOCKS_PER_ROW + block);
            value->d = (_Float16)(
                (float)(1u + ((salt + expert_slot + row + block) & 3u)) /
                2048.0f);
            for (uint32_t i = 0; i < QK_K / 8u; i++) {
                value->qs[i] = (uint16_t)(
                    salt * 257u + expert_slot * 911u + row * 37u +
                    block * 101u + i * 53u);
            }
        }
    }
}

static bool prepare_expert_pair(ds4_gpu_tensor *raw,
                                ds4_gpu_tensor *predecoded,
                                uint32_t expert_slot,
                                uint32_t salt) {
    const uint64_t raw_bytes =
        (uint64_t)MID_DIM * BLOCKS_PER_ROW * sizeof(block_iq2_xxs);
    const uint64_t predecoded_bytes =
        (uint64_t)MID_DIM * BLOCKS_PER_ROW *
        sizeof(block_iq2_xxs_predecoded);
    block_iq2_xxs *raw_data = ds4_gpu_tensor_contents(raw);
    uint8_t *predecoded_data = ds4_gpu_tensor_contents(predecoded);
    if (!raw_data || !predecoded_data) return false;
    fill_raw_expert(raw_data, expert_slot, salt);
    memcpy(predecoded_data, raw_data, (size_t)raw_bytes);
    return ds4_gpu_predecode_iq2_xxs(
        predecoded_data, raw_bytes, predecoded_bytes) != 0;
}

static bool run_variant(bool predecoded,
                        ds4_gpu_tensor *mid,
                        ds4_gpu_tensor *gate_scratch,
                        ds4_gpu_tensor *up_scratch,
                        ds4_gpu_tensor *const raw_gate[TOP_K],
                        ds4_gpu_tensor *const raw_up[TOP_K],
                        ds4_gpu_tensor *const pre_gate[TOP_K],
                        ds4_gpu_tensor *const pre_up[TOP_K],
                        const int32_t expert_ids[TOP_K],
                        const ds4_gpu_tensor *x,
                        const ds4_gpu_tensor *selected,
                        const ds4_gpu_tensor *weights,
                        double *gpu_us,
                        double *wall_us) {
    const ds4_gpu_tensor *gate[TOP_K];
    const ds4_gpu_tensor *up[TOP_K];
    for (uint32_t i = 0; i < TOP_K; i++) {
        gate[i] = predecoded ? pre_gate[i] : raw_gate[i];
        up[i] = predecoded ? pre_up[i] : raw_up[i];
    }
    ds4_gpu_test_metal_timing timing = { 0 };
    const double start = now_seconds();
    const bool ok = ds4_gpu_test_iq2_pair_swiglu(
        mid, gate_scratch, up_scratch, gate, up, expert_ids,
        x, selected, weights, INPUT_DIM, MID_DIM, TOTAL_EXPERTS,
        N_TOKENS, 7.0f, predecoded, &timing) != 0;
    const double end = now_seconds();
    if (!ok) return false;
    if (gpu_us) {
        *gpu_us = (timing.gpu_end_seconds - timing.gpu_start_seconds) * 1.0e6;
    }
    if (wall_us) *wall_us = (end - start) * 1.0e6;
    return true;
}

static void report_first_difference(const float *raw,
                                    const float *predecoded,
                                    uint64_t count) {
    for (uint64_t i = 0; i < count; i++) {
        if (memcmp(raw + i, predecoded + i, sizeof(float)) != 0) {
            uint32_t raw_bits = 0;
            uint32_t predecoded_bits = 0;
            memcpy(&raw_bits, raw + i, sizeof(raw_bits));
            memcpy(&predecoded_bits, predecoded + i, sizeof(predecoded_bits));
            fprintf(stderr,
                    BENCH_NAME ": first mid mismatch at float %llu: "
                    "%g (0x%08x) != %g (0x%08x)\n",
                    (unsigned long long)i,
                    (double)raw[i], raw_bits,
                    (double)predecoded[i], predecoded_bits);
            return;
        }
    }
}

static bool outputs_written_finite(const float *values, uint64_t count) {
    for (uint64_t i = 0; i < count; i++) {
        uint32_t bits = 0;
        memcpy(&bits, values + i, sizeof(bits));
        if (bits == 0xa5a5a5a5u || !isfinite(values[i])) return false;
    }
    return true;
}

int main(void) {
    _Static_assert(sizeof(block_iq2_xxs) == 66u, "IQ2_XXS block layout");
    _Static_assert(sizeof(block_iq2_xxs_predecoded) == 70u,
                   "predecoded IQ2_XXS block layout");
    _Static_assert(PAIR_ROWS == 1536u, "production pair-row shape");

    const int32_t expert_ids[TOP_K] = { 3, 17, 42, 89, 144, 233 };
    const uint64_t raw_expert_bytes =
        (uint64_t)MID_DIM * BLOCKS_PER_ROW * sizeof(block_iq2_xxs);
    const uint64_t pre_expert_bytes =
        (uint64_t)MID_DIM * BLOCKS_PER_ROW *
        sizeof(block_iq2_xxs_predecoded);
    const uint64_t input_count = (uint64_t)N_TOKENS * INPUT_DIM;
    const uint64_t mid_count = (uint64_t)PAIR_ROWS * MID_DIM;
    const uint64_t route_count = PAIR_ROWS;
    const uint64_t mid_bytes = mid_count * sizeof(float);
    ds4_gpu_tensor *raw_gate[TOP_K] = { 0 };
    ds4_gpu_tensor *raw_up[TOP_K] = { 0 };
    ds4_gpu_tensor *pre_gate[TOP_K] = { 0 };
    ds4_gpu_tensor *pre_up[TOP_K] = { 0 };
    ds4_gpu_tensor *x = NULL;
    ds4_gpu_tensor *selected = NULL;
    ds4_gpu_tensor *weights = NULL;
    ds4_gpu_tensor *gate_scratch = NULL;
    ds4_gpu_tensor *up_scratch = NULL;
    ds4_gpu_tensor *mid = NULL;
    float *raw_output = NULL;
    float *pre_output = NULL;
    bool ok = ds4_gpu_init() != 0;

    for (uint32_t i = 0; ok && i < TOP_K; i++) {
        raw_gate[i] = ds4_gpu_tensor_alloc(raw_expert_bytes);
        raw_up[i] = ds4_gpu_tensor_alloc(raw_expert_bytes);
        pre_gate[i] = ds4_gpu_tensor_alloc(pre_expert_bytes);
        pre_up[i] = ds4_gpu_tensor_alloc(pre_expert_bytes);
        ok = raw_gate[i] && raw_up[i] && pre_gate[i] && pre_up[i] &&
             prepare_expert_pair(raw_gate[i], pre_gate[i], i, 3u) &&
             prepare_expert_pair(raw_up[i], pre_up[i], i, 101u);
    }

    if (ok) {
        x = ds4_gpu_tensor_alloc(input_count * sizeof(float));
        selected = ds4_gpu_tensor_alloc(route_count * sizeof(int32_t));
        weights = ds4_gpu_tensor_alloc(route_count * sizeof(float));
        gate_scratch = ds4_gpu_tensor_alloc(mid_bytes);
        up_scratch = ds4_gpu_tensor_alloc(mid_bytes);
        mid = ds4_gpu_tensor_alloc(mid_bytes);
        raw_output = malloc((size_t)mid_bytes);
        pre_output = malloc((size_t)mid_bytes);
        ok = x && selected && weights && gate_scratch && up_scratch && mid &&
             raw_output && pre_output;
    }

    if (ok) {
        float *x_data = ds4_gpu_tensor_contents(x);
        int32_t *selected_data = ds4_gpu_tensor_contents(selected);
        float *weight_data = ds4_gpu_tensor_contents(weights);
        ok = x_data && selected_data && weight_data;
        for (uint32_t token = 0; ok && token < N_TOKENS; token++) {
            for (uint32_t col = 0; col < INPUT_DIM; col++) {
                x_data[(uint64_t)token * INPUT_DIM + col] =
                    (float)((int32_t)((token * 17u + col * 13u) % 67u) - 33) /
                    256.0f;
            }
            for (uint32_t slot = 0; slot < TOP_K; slot++) {
                const uint64_t pair = (uint64_t)token * TOP_K + slot;
                selected_data[pair] = expert_ids[slot];
                weight_data[pair] = (float)(TOP_K - slot) / 21.0f;
            }
        }
    }

    if (!ok) {
        fprintf(stderr, BENCH_NAME ": fixture allocation/predecode failed\n");
        goto cleanup;
    }

    printf("shape input=%u mid=%u total_experts=%u top_k=%u tokens=%u pair_rows=%u\n",
           INPUT_DIM, MID_DIM, TOTAL_EXPERTS, TOP_K, N_TOKENS, PAIR_ROWS);
    printf("resident fixture raw=%.2f MiB predecoded=%.2f MiB compact_experts=%u\n",
           (double)(2u * TOP_K * raw_expert_bytes) / (1024.0 * 1024.0),
           (double)(2u * TOP_K * pre_expert_bytes) / (1024.0 * 1024.0),
           TOP_K);

    memset(raw_output, 0xa5, (size_t)mid_bytes);
    ok = ds4_gpu_tensor_write(mid, 0, raw_output, mid_bytes) &&
         run_variant(false, mid, gate_scratch, up_scratch,
                     raw_gate, raw_up, pre_gate, pre_up, expert_ids,
                     x, selected, weights, NULL, NULL) &&
         ds4_gpu_tensor_read(mid, 0, raw_output, mid_bytes);
    memset(pre_output, 0xa5, (size_t)mid_bytes);
    ok = ok && ds4_gpu_tensor_write(mid, 0, pre_output, mid_bytes) &&
         run_variant(true, mid, gate_scratch, up_scratch,
                     raw_gate, raw_up, pre_gate, pre_up, expert_ids,
                     x, selected, weights, NULL, NULL) &&
         ds4_gpu_tensor_read(mid, 0, pre_output, mid_bytes);
    if (!ok) {
        fprintf(stderr, BENCH_NAME ": exactness execution/readback failed\n");
        goto cleanup;
    }
    if (!outputs_written_finite(raw_output, mid_count) ||
        !outputs_written_finite(pre_output, mid_count)) {
        fprintf(stderr, BENCH_NAME ": poisoned mid buffer was not fully written with finite values\n");
        ok = false;
        goto cleanup;
    }
    if (memcmp(raw_output, pre_output, (size_t)mid_bytes) != 0) {
        report_first_difference(raw_output, pre_output, mid_count);
        ok = false;
        goto cleanup;
    }
    printf("exactness poisoned byte-exact full F32 mid buffer: %llu bytes (%llu floats)\n",
           (unsigned long long)mid_bytes,
           (unsigned long long)mid_count);

    for (uint32_t round = 0; ok && round < WARMUP_SAMPLES; round++) {
        const bool first_predecoded = (round & 1u) != 0u;
        ok = run_variant(first_predecoded, mid, gate_scratch, up_scratch,
                         raw_gate, raw_up, pre_gate, pre_up, expert_ids,
                         x, selected, weights, NULL, NULL) &&
             run_variant(!first_predecoded, mid, gate_scratch, up_scratch,
                         raw_gate, raw_up, pre_gate, pre_up, expert_ids,
                         x, selected, weights, NULL, NULL);
    }
    if (!ok) {
        fprintf(stderr, BENCH_NAME ": warmup failed\n");
        goto cleanup;
    }

    double gpu_us[2][TIMED_SAMPLES] = { { 0 } };
    double wall_us[2][TIMED_SAMPLES] = { { 0 } };
    for (uint32_t round = 0; ok && round < TIMED_SAMPLES; round++) {
        const uint32_t first = round & 1u;
        const uint32_t second = first ^ 1u;
        ok = run_variant(first != 0u, mid, gate_scratch, up_scratch,
                         raw_gate, raw_up, pre_gate, pre_up, expert_ids,
                         x, selected, weights,
                         &gpu_us[first][round], &wall_us[first][round]) &&
             run_variant(second != 0u, mid, gate_scratch, up_scratch,
                         raw_gate, raw_up, pre_gate, pre_up, expert_ids,
                         x, selected, weights,
                         &gpu_us[second][round], &wall_us[second][round]);
    }
    if (!ok) {
        fprintf(stderr, BENCH_NAME ": timed execution failed\n");
        goto cleanup;
    }

    const sample_stats raw_gpu = summarize(gpu_us[0], TIMED_SAMPLES);
    const sample_stats pre_gpu = summarize(gpu_us[1], TIMED_SAMPLES);
    const sample_stats raw_wall = summarize(wall_us[0], TIMED_SAMPLES);
    const sample_stats pre_wall = summarize(wall_us[1], TIMED_SAMPLES);
    const double median_speedup = raw_gpu.median / pre_gpu.median;
    const double trimmed_speedup = raw_gpu.trimmed_mean / pre_gpu.trimmed_mean;
    const double gain_percent = (1.0 - pre_gpu.median / raw_gpu.median) * 100.0;
    printf("raw GPU us: median=%.3f trimmed_mean=%.3f min=%.3f p95=%.3f\n",
           raw_gpu.median, raw_gpu.trimmed_mean, raw_gpu.minimum, raw_gpu.p95);
    printf("predecoded GPU us: median=%.3f trimmed_mean=%.3f min=%.3f p95=%.3f\n",
           pre_gpu.median, pre_gpu.trimmed_mean, pre_gpu.minimum, pre_gpu.p95);
    printf("speedup: median=%.4fx trimmed_mean=%.4fx kernel_gain=%.2f%%\n",
           median_speedup, trimmed_speedup, gain_percent);
    printf("host wall us (secondary): raw_median=%.3f predecoded_median=%.3f\n",
           raw_wall.median, pre_wall.median);
    printf("recommendation: lazy hot promotion %s (15%% kernel-only threshold)\n",
           gain_percent >= 15.0 ? "JUSTIFIED" : "NOT JUSTIFIED");

cleanup:
    free(pre_output);
    free(raw_output);
    ds4_gpu_tensor_free(mid);
    ds4_gpu_tensor_free(up_scratch);
    ds4_gpu_tensor_free(gate_scratch);
    ds4_gpu_tensor_free(weights);
    ds4_gpu_tensor_free(selected);
    ds4_gpu_tensor_free(x);
    for (uint32_t i = 0; i < TOP_K; i++) {
        ds4_gpu_tensor_free(pre_up[i]);
        ds4_gpu_tensor_free(pre_gate[i]);
        ds4_gpu_tensor_free(raw_up[i]);
        ds4_gpu_tensor_free(raw_gate[i]);
    }
    ds4_gpu_cleanup();
    return ok ? 0 : 1;
}
