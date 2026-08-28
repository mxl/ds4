#include "ds4_gpu.h"

#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define BENCH_NAME "metal-attn-low-q8-fixed-bench"

enum {
    GROUPS = 8,
    GROUP_DIM = 4096,
    RANK = 1024,
    QK8_0 = 32,
    BLOCKS_PER_ROW = GROUP_DIM / QK8_0,
    OUTPUTS = GROUPS * RANK,
    WARMUP_SAMPLES = 16,
    TIMED_SAMPLES = 64,
    VARIANTS = 2,
};

typedef struct {
    _Float16 d;
    int8_t qs[QK8_0];
} block_q8_0;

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

static int compare_double(const void *a, const void *b) {
    const double av = *(const double *)a;
    const double bv = *(const double *)b;
    return (av > bv) - (av < bv);
}

static sample_stats summarize(const double samples[TIMED_SAMPLES]) {
    double sorted[TIMED_SAMPLES];
    memcpy(sorted, samples, sizeof(sorted));
    qsort(sorted, TIMED_SAMPLES, sizeof(sorted[0]), compare_double);
    const size_t trim = TIMED_SAMPLES / 10u;
    double sum = 0.0;
    for (size_t i = trim; i < TIMED_SAMPLES - trim; i++) sum += sorted[i];
    return (sample_stats) {
        .median = 0.5 * (sorted[TIMED_SAMPLES / 2u - 1u] +
                         sorted[TIMED_SAMPLES / 2u]),
        .trimmed_mean = sum / (double)(TIMED_SAMPLES - 2u * trim),
        .minimum = sorted[0],
        .p95 = sorted[(95u * TIMED_SAMPLES + 99u) / 100u - 1u],
    };
}

static void fill_weights(block_q8_0 *weights) {
    for (uint32_t group = 0; group < GROUPS; group++) {
        for (uint32_t row = 0; row < RANK; row++) {
            for (uint32_t block = 0; block < BLOCKS_PER_ROW; block++) {
                block_q8_0 *value = weights +
                    ((uint64_t)group * RANK + row) * BLOCKS_PER_ROW + block;
                value->d = (_Float16)(
                    (float)(1u + ((group * 3u + row + block) & 7u)) /
                    2048.0f);
                for (uint32_t i = 0; i < QK8_0; i++) {
                    value->qs[i] = (int8_t)(
                        (int32_t)((group * 31u + row * 17u + block * 13u +
                                   i * 7u) % 255u) - 127);
                }
            }
        }
    }
}

static void fill_rhs(float *rhs) {
    for (uint32_t group = 0; group < GROUPS; group++) {
        for (uint32_t col = 0; col < GROUP_DIM; col++) {
            rhs[(uint64_t)group * GROUP_DIM + col] =
                (float)((int32_t)((group * 43u + col * 19u) % 257u) - 128) /
                512.0f;
        }
    }
}

static bool run_variant(
        bool fixed_shape,
        ds4_gpu_tensor *out,
        const ds4_gpu_tensor *weights,
        const ds4_gpu_tensor *rhs,
        double *gpu_us) {
    ds4_gpu_test_metal_timing timing = { 0 };
    if (!ds4_gpu_test_attn_out_low_q8_fixed_shape(
            out, weights, rhs, fixed_shape, &timing)) {
        return false;
    }
    if (gpu_us) {
        *gpu_us =
            (timing.gpu_end_seconds - timing.gpu_start_seconds) * 1.0e6;
    }
    return true;
}

static bool output_written_finite(const float *values) {
    for (uint32_t i = 0; i < OUTPUTS; i++) {
        uint32_t bits = 0;
        memcpy(&bits, values + i, sizeof(bits));
        if (bits == 0xa5a5a5a5u || !isfinite(values[i])) return false;
    }
    return true;
}

static void report_first_difference(
        const float *candidate,
        const float *control) {
    for (uint32_t i = 0; i < OUTPUTS; i++) {
        if (memcmp(candidate + i, control + i, sizeof(float)) != 0) {
            uint32_t candidate_bits = 0;
            uint32_t control_bits = 0;
            memcpy(&candidate_bits, candidate + i, sizeof(candidate_bits));
            memcpy(&control_bits, control + i, sizeof(control_bits));
            fprintf(stderr,
                    BENCH_NAME ": first mismatch at output %u: "
                    "%g (0x%08x) != control %g (0x%08x)\n",
                    i, (double)candidate[i], candidate_bits,
                    (double)control[i], control_bits);
            return;
        }
    }
}

int main(void) {
    _Static_assert(sizeof(block_q8_0) == 34u, "Q8_0 block layout");
    static const char *variant_names[VARIANTS] = {
        "control", "fixed-shape",
    };
    const uint64_t row_bytes =
        (uint64_t)BLOCKS_PER_ROW * sizeof(block_q8_0);
    const uint64_t weights_bytes =
        (uint64_t)GROUPS * RANK * row_bytes;
    const uint64_t rhs_bytes =
        (uint64_t)GROUPS * GROUP_DIM * sizeof(float);
    const uint64_t out_bytes = (uint64_t)OUTPUTS * sizeof(float);
    const uint64_t resident_bytes = weights_bytes + rhs_bytes + out_bytes;
    ds4_gpu_tensor *weights = NULL;
    ds4_gpu_tensor *rhs = NULL;
    ds4_gpu_tensor *out = NULL;
    float *outputs[VARIANTS] = { 0 };
    uint8_t *poison = NULL;
    bool ok = ds4_gpu_init() != 0;

    if (ok) {
        weights = ds4_gpu_tensor_alloc(weights_bytes);
        rhs = ds4_gpu_tensor_alloc(rhs_bytes);
        out = ds4_gpu_tensor_alloc(out_bytes);
        poison = malloc((size_t)out_bytes);
        for (uint32_t i = 0; i < VARIANTS; i++) {
            outputs[i] = malloc((size_t)out_bytes);
        }
        ok = weights && rhs && out && poison && outputs[0] && outputs[1];
    }
    if (ok) {
        block_q8_0 *weight_values = ds4_gpu_tensor_contents(weights);
        float *rhs_values = ds4_gpu_tensor_contents(rhs);
        ok = weight_values && rhs_values;
        if (ok) {
            fill_weights(weight_values);
            fill_rhs(rhs_values);
            memset(poison, 0xa5, (size_t)out_bytes);
        }
    }
    if (!ok) {
        fprintf(stderr, BENCH_NAME ": fixture allocation failed\n");
        goto cleanup;
    }

    printf("shape tokens=1 groups=%u group_dim=%u rank=%u weight=Q8_0 "
           "rhs=F32 output=F32 threads=32x4 nr0=2\n",
           GROUPS, GROUP_DIM, RANK);
    printf("resident fixture weights=%.3f MiB rhs=%.3f MiB output=%.3f MiB "
           "total=%.3f MiB\n",
           (double)weights_bytes / (1024.0 * 1024.0),
           (double)rhs_bytes / (1024.0 * 1024.0),
           (double)out_bytes / (1024.0 * 1024.0),
           (double)resident_bytes / (1024.0 * 1024.0));

    for (uint32_t variant = 0; ok && variant < VARIANTS; variant++) {
        ok = ds4_gpu_tensor_write(out, 0, poison, out_bytes) &&
             run_variant(variant != 0, out, weights, rhs, NULL) &&
             ds4_gpu_tensor_read(out, 0, outputs[variant], out_bytes);
        if (ok && !output_written_finite(outputs[variant])) {
            fprintf(stderr,
                    BENCH_NAME ": %s did not overwrite all poison with finite values\n",
                    variant_names[variant]);
            ok = false;
        }
    }
    if (ok && memcmp(outputs[0], outputs[1], (size_t)out_bytes) != 0) {
        report_first_difference(outputs[1], outputs[0]);
        ok = false;
    }
    if (!ok) goto cleanup;
    printf("exactness poisoned byte-exact control/fixed-shape: %llu bytes "
           "(%u F32 outputs)\n",
           (unsigned long long)out_bytes, OUTPUTS);

    for (uint32_t round = 0; ok && round < WARMUP_SAMPLES; round++) {
        const uint32_t first = round & 1u;
        ok = run_variant(first != 0, out, weights, rhs, NULL) &&
             run_variant(first == 0, out, weights, rhs, NULL);
    }
    if (!ok) {
        fprintf(stderr, BENCH_NAME ": warmup failed\n");
        goto cleanup;
    }

    double gpu_us[VARIANTS][TIMED_SAMPLES] = { { 0 } };
    for (uint32_t round = 0; ok && round < TIMED_SAMPLES; round++) {
        const uint32_t first = round & 1u;
        const uint32_t second = first ^ 1u;
        ok = run_variant(first != 0, out, weights, rhs,
                         &gpu_us[first][round]) &&
             run_variant(second != 0, out, weights, rhs,
                         &gpu_us[second][round]);
    }
    if (!ok) {
        fprintf(stderr, BENCH_NAME ": timed execution failed\n");
        goto cleanup;
    }

    sample_stats stats[VARIANTS];
    for (uint32_t variant = 0; variant < VARIANTS; variant++) {
        stats[variant] = summarize(gpu_us[variant]);
        printf("%s GPU us: median=%.3f trimmed_mean=%.3f min=%.3f "
               "p95=%.3f samples=%u\n",
               variant_names[variant], stats[variant].median,
               stats[variant].trimmed_mean, stats[variant].minimum,
               stats[variant].p95, TIMED_SAMPLES);
    }
    printf("fixed-shape vs control: median_speedup=%.4fx "
           "trimmed_speedup=%.4fx median_gain=%.2f%%\n",
           stats[0].median / stats[1].median,
           stats[0].trimmed_mean / stats[1].trimmed_mean,
           (1.0 - stats[1].median / stats[0].median) * 100.0);
    printf("measurement warmup=%u samples_per_variant=%u "
           "order=balanced-alternating timing=Metal-GPU-only\n",
           WARMUP_SAMPLES, TIMED_SAMPLES);

cleanup:
    free(poison);
    for (uint32_t i = 0; i < VARIANTS; i++) free(outputs[i]);
    ds4_gpu_tensor_free(out);
    ds4_gpu_tensor_free(rhs);
    ds4_gpu_tensor_free(weights);
    ds4_gpu_cleanup();
    return ok ? 0 : 1;
}
