#include "ds4_gpu.h"

#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define BENCH_NAME "metal-dense-q8-8192x4096-bench"

enum {
    INPUT_DIM = 8192,
    OUTPUT_DIM = 4096,
    QK8_0 = 32,
    BLOCKS_PER_ROW = INPUT_DIM / QK8_0,
    WARMUP_SAMPLES = 16,
    TIMED_SAMPLES = 64,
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
    for (uint32_t row = 0; row < OUTPUT_DIM; row++) {
        for (uint32_t block = 0; block < BLOCKS_PER_ROW; block++) {
            block_q8_0 *value = weights + (uint64_t)row * BLOCKS_PER_ROW + block;
            value->d = (_Float16)(
                (float)(1u + ((row * 3u + block * 5u) & 7u)) / 2048.0f);
            for (uint32_t i = 0; i < QK8_0; i++) {
                value->qs[i] = (int8_t)(
                    (int32_t)((row * 17u + block * 13u + i * 7u) % 255u) - 127);
            }
        }
    }
}

static void fill_rhs(float *rhs) {
    for (uint32_t col = 0; col < INPUT_DIM; col++) {
        rhs[col] = (float)((int32_t)((col * 19u + 43u) % 257u) - 128) /
                   512.0f;
    }
}

static bool run_variant(
        ds4_gpu_tensor *out,
        const ds4_gpu_tensor *weights,
        const ds4_gpu_tensor *rhs,
        double *gpu_us) {
    ds4_gpu_test_metal_timing timing = { 0 };
    if (!ds4_gpu_test_dense_q8_0_8192x4096(
            out, weights, rhs, &timing)) {
        return false;
    }
    if (gpu_us) {
        *gpu_us =
            (timing.gpu_end_seconds - timing.gpu_start_seconds) * 1.0e6;
    }
    return true;
}

static bool output_written_finite(const float *values) {
    for (uint32_t i = 0; i < OUTPUT_DIM; i++) {
        uint32_t bits = 0;
        memcpy(&bits, values + i, sizeof(bits));
        if (bits == 0xa5a5a5a5u || !isfinite(values[i])) return false;
    }
    return true;
}

static void report_first_difference(
        const float *candidate,
        const float *control) {
    for (uint32_t i = 0; i < OUTPUT_DIM; i++) {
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
    const uint64_t row_bytes =
        (uint64_t)BLOCKS_PER_ROW * sizeof(block_q8_0);
    const uint64_t weights_bytes = (uint64_t)OUTPUT_DIM * row_bytes;
    const uint64_t rhs_bytes = (uint64_t)INPUT_DIM * sizeof(float);
    const uint64_t out_bytes = (uint64_t)OUTPUT_DIM * sizeof(float);
    const uint64_t resident_bytes = weights_bytes + rhs_bytes + out_bytes;
    ds4_gpu_tensor *weights = NULL;
    ds4_gpu_tensor *rhs = NULL;
    ds4_gpu_tensor *out = NULL;
    float *outputs[2] = { 0 };
    uint8_t *poison = NULL;
    bool ok = ds4_gpu_init() != 0;

    if (ok) {
        weights = ds4_gpu_tensor_alloc(weights_bytes);
        rhs = ds4_gpu_tensor_alloc(rhs_bytes);
        out = ds4_gpu_tensor_alloc(out_bytes);
        poison = malloc((size_t)out_bytes);
        for (uint32_t i = 0; i < 2; i++) {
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

    printf("shape tokens=1 input=%u output=%u weight=Q8_0 "
           "rhs=F32 output_type=F32 threads=32x4 nr0=2\n",
           INPUT_DIM, OUTPUT_DIM);
    printf("resident fixture weights=%.3f MiB rhs=%.3f MiB output=%.3f MiB "
           "total=%.3f MiB\n",
           (double)weights_bytes / (1024.0 * 1024.0),
           (double)rhs_bytes / (1024.0 * 1024.0),
           (double)out_bytes / (1024.0 * 1024.0),
           (double)resident_bytes / (1024.0 * 1024.0));

    for (uint32_t repeat = 0; ok && repeat < 2; repeat++) {
        ok = ds4_gpu_tensor_write(out, 0, poison, out_bytes) &&
             run_variant(out, weights, rhs, NULL) &&
             ds4_gpu_tensor_read(out, 0, outputs[repeat], out_bytes);
        if (ok && !output_written_finite(outputs[repeat])) {
            fprintf(stderr,
                    BENCH_NAME ": repeat %u did not overwrite all poison with finite values\n",
                    repeat + 1u);
            ok = false;
        }
    }
    if (ok && memcmp(outputs[0], outputs[1], (size_t)out_bytes) != 0) {
        report_first_difference(outputs[1], outputs[0]);
        ok = false;
    }
    if (!ok) goto cleanup;
    printf("exactness poisoned deterministic generic repeats: %llu bytes "
           "(%u F32 outputs)\n",
           (unsigned long long)out_bytes, OUTPUT_DIM);

    for (uint32_t round = 0; ok && round < WARMUP_SAMPLES; round++) {
        ok = run_variant(out, weights, rhs, NULL);
    }
    if (!ok) {
        fprintf(stderr, BENCH_NAME ": warmup failed\n");
        goto cleanup;
    }

    double gpu_us[TIMED_SAMPLES] = { 0 };
    for (uint32_t round = 0; ok && round < TIMED_SAMPLES; round++) {
        ok = run_variant(out, weights, rhs, &gpu_us[round]);
    }
    if (!ok) {
        fprintf(stderr, BENCH_NAME ": timed execution failed\n");
        goto cleanup;
    }

    const sample_stats stats = summarize(gpu_us);
    printf("generic GPU us: median=%.3f trimmed_mean=%.3f min=%.3f "
           "p95=%.3f samples=%u\n",
           stats.median, stats.trimmed_mean, stats.minimum, stats.p95,
           TIMED_SAMPLES);
    printf("measurement warmup=%u samples=%u timing=Metal-GPU-only\n",
           WARMUP_SAMPLES, TIMED_SAMPLES);

cleanup:
    free(poison);
    for (uint32_t i = 0; i < 2; i++) free(outputs[i]);
    ds4_gpu_tensor_free(out);
    ds4_gpu_tensor_free(rhs);
    ds4_gpu_tensor_free(weights);
    ds4_gpu_cleanup();
    return ok ? 0 : 1;
}
