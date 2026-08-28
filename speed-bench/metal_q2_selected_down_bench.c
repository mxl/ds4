#include "ds4_gpu.h"

#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define BENCH_NAME "metal-q2-selected-down-bench"

enum {
    INPUT_DIM = 2048,
    OUTPUT_DIM = 4096,
    SELECTED_EXPERTS = 6,
    QK_K = 256,
    BLOCKS_PER_ROW = INPUT_DIM / QK_K,
    WARMUP_SAMPLES = 16,
    TIMED_SAMPLES = 64,
    VARIANTS = 3,
};

typedef struct {
    uint8_t scales[QK_K / 16];
    uint8_t qs[QK_K / 4];
    _Float16 d;
    _Float16 dmin;
} block_q2_k;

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

static void fill_expert(block_q2_k *blocks, uint32_t slot) {
    for (uint32_t row = 0; row < OUTPUT_DIM; row++) {
        for (uint32_t block = 0; block < BLOCKS_PER_ROW; block++) {
            block_q2_k *value =
                blocks + (uint64_t)row * BLOCKS_PER_ROW + block;
            for (uint32_t i = 0; i < QK_K / 16u; i++) {
                const uint8_t lo = (uint8_t)(
                    1u + ((slot * 5u + row * 3u + block * 7u + i) % 7u));
                const uint8_t hi = (uint8_t)(
                    (slot * 3u + row + block * 11u + i * 5u) % 5u);
                value->scales[i] = (uint8_t)(lo | (hi << 4u));
            }
            for (uint32_t i = 0; i < QK_K / 4u; i++) {
                value->qs[i] = (uint8_t)(
                    19u + slot * 29u + row * 13u + block * 17u + i * 11u);
            }
            value->d = (_Float16)(
                (float)(1u + ((slot + row + block) & 3u)) / 1024.0f);
            value->dmin = (_Float16)(
                (float)(1u + ((slot * 2u + row + block) & 1u)) / 2048.0f);
        }
    }
}

static bool run_variant(
        uint32_t simdgroups,
        ds4_gpu_tensor *out,
        const ds4_gpu_tensor *const experts[SELECTED_EXPERTS],
        const ds4_gpu_tensor *rhs,
        double *gpu_us) {
    ds4_gpu_test_metal_timing timing = { 0 };
    if (!ds4_gpu_test_q2_k_selected_down(
            out, experts, rhs, INPUT_DIM, OUTPUT_DIM, simdgroups, &timing)) {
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
        uint32_t candidate_nsg,
        const float *candidate,
        const float *control) {
    for (uint32_t i = 0; i < OUTPUT_DIM; i++) {
        if (memcmp(candidate + i, control + i, sizeof(float)) != 0) {
            uint32_t candidate_bits = 0;
            uint32_t control_bits = 0;
            memcpy(&candidate_bits, candidate + i, sizeof(candidate_bits));
            memcpy(&control_bits, control + i, sizeof(control_bits));
            fprintf(stderr,
                    BENCH_NAME ": NSG%u first mismatch at row %u: "
                    "%g (0x%08x) != NSG2 %g (0x%08x)\n",
                    candidate_nsg, i, (double)candidate[i], candidate_bits,
                    (double)control[i], control_bits);
            return;
        }
    }
}

int main(void) {
    static const uint32_t nsg[VARIANTS] = { 1u, 2u, 4u };
    static const uint32_t order[6][VARIANTS] = {
        { 0u, 1u, 2u },
        { 2u, 1u, 0u },
        { 1u, 2u, 0u },
        { 0u, 2u, 1u },
        { 2u, 0u, 1u },
        { 1u, 0u, 2u },
    };
    _Static_assert(sizeof(block_q2_k) == 84u, "Q2_K block layout");

    const uint64_t row_bytes =
        (uint64_t)BLOCKS_PER_ROW * sizeof(block_q2_k);
    const uint64_t expert_bytes = (uint64_t)OUTPUT_DIM * row_bytes;
    const uint64_t rhs_count = (uint64_t)SELECTED_EXPERTS * INPUT_DIM;
    const uint64_t rhs_bytes = rhs_count * sizeof(float);
    const uint64_t out_bytes = (uint64_t)OUTPUT_DIM * sizeof(float);
    const uint64_t resident_bytes =
        (uint64_t)SELECTED_EXPERTS * expert_bytes + rhs_bytes + out_bytes;
    ds4_gpu_tensor *experts[SELECTED_EXPERTS] = { 0 };
    ds4_gpu_tensor *rhs = NULL;
    ds4_gpu_tensor *out = NULL;
    float *outputs[VARIANTS] = { 0 };
    uint8_t *poison = NULL;
    bool ok = ds4_gpu_init() != 0;

    for (uint32_t slot = 0; ok && slot < SELECTED_EXPERTS; slot++) {
        experts[slot] = ds4_gpu_tensor_alloc(expert_bytes);
        block_q2_k *contents = experts[slot] ?
            ds4_gpu_tensor_contents(experts[slot]) : NULL;
        ok = contents != NULL;
        if (ok) fill_expert(contents, slot);
    }
    if (ok) {
        rhs = ds4_gpu_tensor_alloc(rhs_bytes);
        out = ds4_gpu_tensor_alloc(out_bytes);
        poison = malloc((size_t)out_bytes);
        for (uint32_t i = 0; i < VARIANTS; i++) {
            outputs[i] = malloc((size_t)out_bytes);
        }
        ok = rhs && out && poison && outputs[0] && outputs[1] && outputs[2];
    }
    if (ok) {
        float *values = ds4_gpu_tensor_contents(rhs);
        ok = values != NULL;
        for (uint32_t slot = 0; ok && slot < SELECTED_EXPERTS; slot++) {
            for (uint32_t col = 0; col < INPUT_DIM; col++) {
                values[(uint64_t)slot * INPUT_DIM + col] =
                    (float)((int32_t)((slot * 29u + col * 17u) % 97u) - 48) /
                    256.0f;
            }
        }
        memset(poison, 0xa5, (size_t)out_bytes);
    }
    if (!ok) {
        fprintf(stderr, BENCH_NAME ": fixture allocation failed\n");
        goto cleanup;
    }

    printf("shape tokens=1 selected_experts=%u rhs=F32 input=%u output=%u "
           "weight=Q2_K rows_per_simdgroup=4\n",
           SELECTED_EXPERTS, INPUT_DIM, OUTPUT_DIM);
    printf("resident fixture weights=%.3f MiB rhs=%.3f MiB output=%.3f MiB "
           "total=%.3f MiB\n",
           (double)(SELECTED_EXPERTS * expert_bytes) / (1024.0 * 1024.0),
           (double)rhs_bytes / (1024.0 * 1024.0),
           (double)out_bytes / (1024.0 * 1024.0),
           (double)resident_bytes / (1024.0 * 1024.0));

    for (uint32_t variant = 0; ok && variant < VARIANTS; variant++) {
        ok = ds4_gpu_tensor_write(out, 0, poison, out_bytes) &&
             run_variant(nsg[variant], out,
                         (const ds4_gpu_tensor *const *)experts, rhs, NULL) &&
             ds4_gpu_tensor_read(out, 0, outputs[variant], out_bytes);
        if (ok && !output_written_finite(outputs[variant])) {
            fprintf(stderr,
                     BENCH_NAME ": NSG%u did not fully overwrite poison with finite values\n",
                     nsg[variant]);
            ok = false;
        }
    }
    for (uint32_t variant = 0; ok && variant < VARIANTS; variant++) {
        if (variant == 1u) continue;
        if (memcmp(outputs[variant], outputs[1], (size_t)out_bytes) != 0) {
            report_first_difference(nsg[variant], outputs[variant], outputs[1]);
            ok = false;
        }
    }
    if (!ok) goto cleanup;
    printf("exactness poisoned byte-exact NSG1/2/4: %llu bytes (%u F32 results)\n",
           (unsigned long long)out_bytes, OUTPUT_DIM);

    for (uint32_t round = 0; ok && round < WARMUP_SAMPLES; round++) {
        const uint32_t *round_order = order[round % 6u];
        for (uint32_t position = 0; ok && position < VARIANTS; position++) {
            const uint32_t variant = round_order[position];
            ok = run_variant(nsg[variant], out,
                             (const ds4_gpu_tensor *const *)experts,
                             rhs, NULL);
        }
    }
    if (!ok) {
        fprintf(stderr, BENCH_NAME ": warmup failed\n");
        goto cleanup;
    }

    double gpu_us[VARIANTS][TIMED_SAMPLES] = { { 0 } };
    for (uint32_t round = 0; ok && round < TIMED_SAMPLES; round++) {
        const uint32_t *round_order = order[round % 6u];
        for (uint32_t position = 0; ok && position < VARIANTS; position++) {
            const uint32_t variant = round_order[position];
            ok = run_variant(nsg[variant], out,
                             (const ds4_gpu_tensor *const *)experts,
                             rhs, &gpu_us[variant][round]);
        }
    }
    if (!ok) {
        fprintf(stderr, BENCH_NAME ": timed execution failed\n");
        goto cleanup;
    }

    sample_stats stats[VARIANTS];
    for (uint32_t variant = 0; variant < VARIANTS; variant++) {
        stats[variant] = summarize(gpu_us[variant]);
        printf("NSG%u GPU us: median=%.3f trimmed_mean=%.3f min=%.3f p95=%.3f "
                "samples=%u\n",
                nsg[variant], stats[variant].median,
               stats[variant].trimmed_mean, stats[variant].minimum,
               stats[variant].p95, TIMED_SAMPLES);
    }
    for (uint32_t variant = 0; variant < VARIANTS; variant++) {
        const double median_speedup =
            stats[1].median / stats[variant].median;
        const double trimmed_speedup =
            stats[1].trimmed_mean / stats[variant].trimmed_mean;
        const double median_gain =
            (1.0 - stats[variant].median / stats[1].median) * 100.0;
        printf("NSG%u vs NSG2: median_speedup=%.4fx trimmed_speedup=%.4fx "
               "median_gain=%.2f%%\n",
               nsg[variant], median_speedup, trimmed_speedup, median_gain);
    }
    printf("measurement warmup=%u samples_per_variant=%u "
            "order=balanced-six-permutation timing=Metal-GPU-only\n",
           WARMUP_SAMPLES, TIMED_SAMPLES);

cleanup:
    free(poison);
    for (uint32_t i = 0; i < VARIANTS; i++) free(outputs[i]);
    ds4_gpu_tensor_free(out);
    ds4_gpu_tensor_free(rhs);
    for (uint32_t i = 0; i < SELECTED_EXPERTS; i++) {
        ds4_gpu_tensor_free(experts[i]);
    }
    ds4_gpu_cleanup();
    return ok ? 0 : 1;
}
