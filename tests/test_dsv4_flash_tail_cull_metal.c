#define _DARWIN_C_SOURCE

#include "ds4_gpu.h"

#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <unistd.h>

#define IQ2_XXS_TYPE 16u
#define Q2_K_TYPE 10u
#define QK_K 256u
#define N_TOTAL_EXPERT 8u
#define N_EXPERT 6u
#define DIM 256u
#define N_TOKENS 48u

typedef struct {
    _Float16 d;
    uint16_t qs[QK_K / 8u];
} block_iq2_xxs;

typedef struct {
    _Float16 d;
    uint8_t grid[32];
    uint8_t sign_mask[32];
    uint8_t packed_exponent[4];
} block_iq2_xxs_predecoded;

typedef struct {
    uint8_t scales[QK_K / 16u];
    uint8_t qs[QK_K / 4u];
    _Float16 d;
    _Float16 dmin;
} block_q2_k;

bool ds4_log_is_tty(FILE *fp) {
    (void)fp;
    return false;
}

static uint64_t align_up(uint64_t value, uint64_t alignment) {
    return (value + alignment - 1u) / alignment * alignment;
}

static bool restore_env(const char *name, const char *value) {
    return value ? setenv(name, value, 1) == 0 : unsetenv(name) == 0;
}

static void fill_iq2(block_iq2_xxs *matrix, uint32_t salt) {
    for (uint32_t expert = 0; expert < N_TOTAL_EXPERT; expert++) {
        for (uint32_t row = 0; row < DIM; row++) {
            block_iq2_xxs *b = matrix + (uint64_t)expert * DIM + row;
            b->d = (_Float16)((float)(1u + ((salt + expert + row) & 3u)) / 256.0f);
            for (uint32_t i = 0; i < QK_K / 8u; i++) {
                b->qs[i] = (uint16_t)(salt * 257u + expert * 911u +
                                      row * 37u + i * 101u);
            }
        }
    }
}

static void fill_q2(block_q2_k *matrix, uint32_t salt) {
    for (uint32_t expert = 0; expert < N_TOTAL_EXPERT; expert++) {
        for (uint32_t row = 0; row < DIM; row++) {
            block_q2_k *b = matrix + (uint64_t)expert * DIM + row;
            for (uint32_t i = 0; i < QK_K / 16u; i++) {
                const uint8_t lo = (uint8_t)(1u + ((salt + expert + row + i) % 7u));
                const uint8_t hi = (uint8_t)((salt + expert * 3u + row + i * 5u) % 5u);
                b->scales[i] = (uint8_t)(lo | (hi << 4u));
            }
            for (uint32_t i = 0; i < QK_K / 4u; i++) {
                b->qs[i] = (uint8_t)(salt + expert * 13u + row * 7u + i * 11u);
            }
            b->d = (_Float16)((float)(1u + ((salt + expert + row) & 3u)) / 512.0f);
            b->dmin = (_Float16)((float)(1u + ((salt + expert * 2u + row) & 1u)) / 1024.0f);
        }
    }
}

static bool predecode_iq2_tensor(
        uint8_t *dst,
        const block_iq2_xxs *src,
        uint64_t experts,
        uint64_t rows) {
    const uint64_t raw_expert_bytes = rows * sizeof(*src);
    const uint64_t derived_expert_bytes =
        rows * sizeof(block_iq2_xxs_predecoded);
    for (uint64_t expert = 0; expert < experts; expert++) {
        uint8_t *derived = dst + expert * derived_expert_bytes;
        memcpy(derived, src + expert * rows, (size_t)raw_expert_bytes);
        if (!ds4_gpu_predecode_iq2_xxs(derived,
                                       raw_expert_bytes,
                                       derived_expert_bytes)) {
            return false;
        }
    }
    return true;
}

static bool half_outputs_written_finite(const _Float16 *values, uint64_t count) {
    for (uint64_t i = 0; i < count; i++) {
        uint16_t bits;
        memcpy(&bits, values + i, sizeof(bits));
        if (bits == 0xa5a5u || !isfinite((float)values[i])) return false;
    }
    return true;
}

static bool float_outputs_written_finite(const float *values, uint64_t count) {
    for (uint64_t i = 0; i < count; i++) {
        uint32_t bits;
        memcpy(&bits, values + i, sizeof(bits));
        if (bits == 0xa5a5a5a5u || !isfinite(values[i])) return false;
    }
    return true;
}

static void report_first_difference(
        const char *name,
        const void *candidate,
        const void *baseline,
        uint64_t bytes) {
    const uint8_t *a = candidate;
    const uint8_t *b = baseline;
    for (uint64_t i = 0; i < bytes; i++) {
        if (a[i] != b[i]) {
            fprintf(stderr,
                    "DSV4 Flash %s first byte mismatch at %llu: %02x != %02x\n",
                    name, (unsigned long long)i, a[i], b[i]);
            return;
        }
    }
}

static bool run_variant(
        uint32_t flags,
        bool force_resident,
        bool expect_mid_f16,
        ds4_gpu_tensor *out,
        ds4_gpu_tensor *gate,
        ds4_gpu_tensor *up,
        ds4_gpu_tensor *mid,
        ds4_gpu_tensor *experts,
        const void *model,
        uint64_t model_size,
        uint64_t gate_offset,
        uint64_t up_offset,
        uint64_t down_offset,
        uint64_t iq2_expert_bytes,
        uint64_t iq2_row_bytes,
        uint64_t q2_expert_bytes,
        uint64_t q2_row_bytes,
        const ds4_gpu_tensor *selected,
        const ds4_gpu_tensor *weights,
        const ds4_gpu_tensor *x,
        const uint8_t *mid_poison,
        const uint8_t *experts_poison,
        const uint8_t *out_poison,
        void *mid_host,
        float *experts_host,
        float *out_host) {
    const uint64_t pair_rows = (uint64_t)N_TOKENS * N_EXPERT;
    const uint64_t mid_count = pair_rows * DIM;
    const uint64_t out_count = (uint64_t)N_TOKENS * DIM;
    const uint64_t experts_count = out_count * N_EXPERT;
    const uint64_t mid_bytes = mid_count *
        (expect_mid_f16 ? sizeof(_Float16) : sizeof(float));
    bool mid_is_f16 = false;

    ds4_gpu_test_set_flags(flags);
    bool ok =
        ds4_gpu_tensor_fill_f32(gate, -101.0f, mid_count) &&
        ds4_gpu_tensor_fill_f32(up, -102.0f, mid_count) &&
        ds4_gpu_tensor_write(mid, 0, mid_poison, mid_bytes) &&
        ds4_gpu_tensor_write(experts, 0, experts_poison,
                             experts_count * sizeof(float)) &&
        ds4_gpu_tensor_write(out, 0, out_poison,
                             out_count * sizeof(float));
    if (ok) {
        ok = ds4_gpu_routed_moe_batch_tensor(
            out, gate, up, mid, experts,
            model, model_size, gate_offset, up_offset, down_offset,
            IQ2_XXS_TYPE, Q2_K_TYPE,
            iq2_expert_bytes, iq2_row_bytes,
            q2_expert_bytes, q2_row_bytes,
            DIM, DIM, DIM, selected, weights,
            N_TOTAL_EXPERT, N_EXPERT, 7.0f, x,
            (flags & DS4_GPU_TEST_IQ2_XXS_PREDECODED) != 0 ? 1u : 0u,
            N_TOKENS, &mid_is_f16, force_resident);
        if (!ok) fprintf(stderr, "DSV4 Flash routed MoE execution returned false\n");
    }
    if (ok && mid_is_f16 != expect_mid_f16) {
        fprintf(stderr, "DSV4 Flash mid type mismatch actual=%d expected=%d\n",
                mid_is_f16, expect_mid_f16);
        ok = false;
    }
    if (ok) {
        ok = ds4_gpu_tensor_read(mid, 0, mid_host, mid_bytes) &&
             ds4_gpu_tensor_read(experts, 0, experts_host,
                                 experts_count * sizeof(float)) &&
             ds4_gpu_tensor_read(out, 0, out_host,
                                 out_count * sizeof(float));
        if (!ok) fprintf(stderr, "DSV4 Flash output readback failed\n");
    }
    ds4_gpu_test_set_flags(0);
    return ok;
}

int main(void) {
    _Static_assert(sizeof(block_iq2_xxs) == 66u, "IQ2_XXS block layout");
    _Static_assert(sizeof(block_iq2_xxs_predecoded) == 70u,
                   "predecoded IQ2_XXS block layout");
    _Static_assert(sizeof(block_q2_k) == 84u, "Q2_K block layout");

    const uint64_t page = (uint64_t)getpagesize();
    const uint64_t iq2_row_bytes = sizeof(block_iq2_xxs);
    const uint64_t q2_row_bytes = sizeof(block_q2_k);
    const uint64_t iq2_expert_bytes = DIM * iq2_row_bytes;
    const uint64_t q2_expert_bytes = DIM * q2_row_bytes;
    const uint64_t iq2_tensor_bytes = N_TOTAL_EXPERT * iq2_expert_bytes;
    const uint64_t q2_tensor_bytes = N_TOTAL_EXPERT * q2_expert_bytes;
    const uint64_t gate_offset = 0;
    const uint64_t up_offset = align_up(iq2_tensor_bytes, page);
    const uint64_t down_offset = align_up(up_offset + iq2_tensor_bytes, page);
    const uint64_t raw_end = align_up(down_offset + q2_tensor_bytes, page);
    const uint64_t pre_iq2_row_bytes = sizeof(block_iq2_xxs_predecoded);
    const uint64_t pre_iq2_expert_bytes = DIM * pre_iq2_row_bytes;
    const uint64_t pre_iq2_tensor_bytes =
        N_TOTAL_EXPERT * pre_iq2_expert_bytes;
    const uint64_t pre_gate_offset = raw_end;
    const uint64_t pre_up_offset =
        align_up(pre_gate_offset + pre_iq2_tensor_bytes, page);
    const uint64_t pre_down_offset = down_offset;
    const uint64_t model_size =
        align_up(pre_up_offset + pre_iq2_tensor_bytes, page);
    char model_path[] = "/tmp/ds4-iq2-predecode-XXXXXX";
    const int model_fd = mkstemp(model_path);
    if (model_fd < 0 || unlink(model_path) != 0 ||
        ftruncate(model_fd, (off_t)model_size) != 0) {
        fprintf(stderr, "DSV4 Flash tail-cull Metal model allocation failed\n");
        if (model_fd >= 0) close(model_fd);
        return 1;
    }
    void *model = mmap(NULL, (size_t)model_size,
                       PROT_READ | PROT_WRITE, MAP_SHARED, model_fd, 0);
    if (model == MAP_FAILED) {
        fprintf(stderr, "DSV4 Flash tail-cull Metal model mapping failed\n");
        close(model_fd);
        return 1;
    }
    memset(model, 0, (size_t)model_size);
    fill_iq2((block_iq2_xxs *)((uint8_t *)model + gate_offset), 3u);
    fill_iq2((block_iq2_xxs *)((uint8_t *)model + up_offset), 11u);
    fill_q2((block_q2_k *)((uint8_t *)model + down_offset), 19u);
    bool fixtures_predecoded =
        predecode_iq2_tensor(
            (uint8_t *)model + pre_gate_offset,
            (const block_iq2_xxs *)((const uint8_t *)model + gate_offset),
            N_TOTAL_EXPERT, DIM) &&
        predecode_iq2_tensor(
            (uint8_t *)model + pre_up_offset,
            (const block_iq2_xxs *)((const uint8_t *)model + up_offset),
            N_TOTAL_EXPERT, DIM);

    const uint64_t pair_rows = (uint64_t)N_TOKENS * N_EXPERT;
    const uint64_t mid_count = pair_rows * DIM;
    const uint64_t out_count = (uint64_t)N_TOKENS * DIM;
    const uint64_t experts_count = out_count * N_EXPERT;
    float *x = calloc((size_t)N_TOKENS * DIM, sizeof(float));
    int32_t *selected = calloc((size_t)pair_rows, sizeof(int32_t));
    float *weights = calloc((size_t)pair_rows, sizeof(float));
    _Float16 *mid_baseline = malloc((size_t)mid_count * sizeof(_Float16));
    _Float16 *mid_candidate = malloc((size_t)mid_count * sizeof(_Float16));
    float *mid_addr_baseline = malloc((size_t)mid_count * sizeof(float));
    float *mid_addr_candidate = malloc((size_t)mid_count * sizeof(float));
    float *experts_baseline = malloc((size_t)experts_count * sizeof(float));
    float *experts_candidate = malloc((size_t)experts_count * sizeof(float));
    float *experts_addr_baseline = malloc((size_t)experts_count * sizeof(float));
    float *out_baseline = malloc((size_t)out_count * sizeof(float));
    float *out_candidate = malloc((size_t)out_count * sizeof(float));
    float *out_addr_baseline = malloc((size_t)out_count * sizeof(float));
    uint8_t *mid_poison = malloc((size_t)mid_count * sizeof(_Float16));
    uint8_t *mid_f32_poison = malloc((size_t)mid_count * sizeof(float));
    uint8_t *experts_poison = malloc((size_t)experts_count * sizeof(float));
    uint8_t *out_poison = malloc((size_t)out_count * sizeof(float));
    if (!x || !selected || !weights || !mid_baseline || !mid_candidate ||
        !mid_addr_baseline || !mid_addr_candidate || !experts_baseline ||
        !experts_candidate || !experts_addr_baseline || !out_baseline ||
        !out_candidate || !out_addr_baseline || !mid_poison ||
        !mid_f32_poison || !experts_poison || !out_poison) {
        fprintf(stderr, "DSV4 Flash tail-cull Metal host allocation failed\n");
        return 1;
    }
    memset(mid_poison, 0xa5, (size_t)mid_count * sizeof(_Float16));
    memset(mid_f32_poison, 0xa5, (size_t)mid_count * sizeof(float));
    memset(experts_poison, 0xa5, (size_t)experts_count * sizeof(float));
    memset(out_poison, 0xa5, (size_t)out_count * sizeof(float));

    for (uint32_t token = 0; token < N_TOKENS; token++) {
        for (uint32_t i = 0; i < DIM; i++) {
            x[(uint64_t)token * DIM + i] =
                (float)((int32_t)((token * 17u + i * 13u) % 41u) - 20) / 128.0f;
        }
        for (uint32_t slot = 0; slot < N_EXPERT - 1u; slot++) {
            selected[(uint64_t)token * N_EXPERT + slot] = (int32_t)slot;
        }
        selected[(uint64_t)token * N_EXPERT + N_EXPERT - 1u] =
            token < 33u ? 5 : 6;
        for (uint32_t slot = 0; slot < N_EXPERT; slot++) {
            weights[(uint64_t)token * N_EXPERT + slot] =
                (float)(N_EXPERT - slot) / 21.0f;
        }
    }

    bool ok = fixtures_predecoded && ds4_gpu_init() &&
              ds4_gpu_set_model_fd(model_fd) &&
              ds4_gpu_set_model_fd_for_map(model_fd, model) &&
              ds4_gpu_set_model_map(model, model_size);
    ds4_gpu_set_quality(false);
    ds4_gpu_set_ssd_streaming(true);
    const char *pair_rollback =
        "DS4_METAL_DISABLE_PRE_M5_IQ2_XXS_MOE_MM_ID_PAIR_TAIL_SIMDGROUP_CULL";
    const char *down_rollback =
        "DS4_METAL_DISABLE_PRE_M5_Q2_K_MOE_MM_ID_DOWN_TAIL_SIMDGROUP_CULL";
    const char *pair_value = getenv(pair_rollback);
    const char *down_value = getenv(down_rollback);
    char *saved_pair = pair_value ? strdup(pair_value) : NULL;
    char *saved_down = down_value ? strdup(down_value) : NULL;
    ok = ok && (!pair_value || saved_pair) && (!down_value || saved_down);
    if (ok && ds4_gpu_device_is_pre_m5_apple_silicon()) {
        const uint32_t both = DS4_GPU_TEST_IQ2_XXS_PAIR_TAIL_CULL |
                               DS4_GPU_TEST_Q2_K_DOWN_TAIL_CULL;
        ok = unsetenv(pair_rollback) == 0 && unsetenv(down_rollback) == 0 &&
             ds4_gpu_test_dsv4_flash_tail_cull_default_mask(8192u) == both;
        ok = ok && setenv(pair_rollback, "1", 1) == 0 &&
             ds4_gpu_test_dsv4_flash_tail_cull_default_mask(8192u) ==
                 DS4_GPU_TEST_Q2_K_DOWN_TAIL_CULL;
        ok = ok && unsetenv(pair_rollback) == 0 &&
             setenv(down_rollback, "1", 1) == 0 &&
             ds4_gpu_test_dsv4_flash_tail_cull_default_mask(8192u) ==
                 DS4_GPU_TEST_IQ2_XXS_PAIR_TAIL_CULL;
        ok = ok && setenv(pair_rollback, "1", 1) == 0 &&
             ds4_gpu_test_dsv4_flash_tail_cull_default_mask(8192u) == 0u;
        if (ok) {
            fprintf(stderr,
                    "DSV4 Flash 8K streaming defaults and both rollback envs select expected pipelines\n");
        }
    }
    ok = restore_env(pair_rollback, saved_pair) &&
         restore_env(down_rollback, saved_down) && ok;
    free(saved_down);
    free(saved_pair);
    ds4_gpu_tensor *x_tensor = ds4_gpu_tensor_alloc(
        (uint64_t)N_TOKENS * DIM * sizeof(float));
    ds4_gpu_tensor *selected_tensor = ds4_gpu_tensor_alloc(
        pair_rows * sizeof(int32_t));
    ds4_gpu_tensor *weights_tensor = ds4_gpu_tensor_alloc(
        pair_rows * sizeof(float));
    ds4_gpu_tensor *gate_tensor = ds4_gpu_tensor_alloc(mid_count * sizeof(float));
    ds4_gpu_tensor *up_tensor = ds4_gpu_tensor_alloc(mid_count * sizeof(float));
    ds4_gpu_tensor *mid_tensor = ds4_gpu_tensor_alloc(mid_count * sizeof(float));
    ds4_gpu_tensor *experts_tensor = ds4_gpu_tensor_alloc(
        experts_count * sizeof(float));
    ds4_gpu_tensor *out_tensor = ds4_gpu_tensor_alloc(out_count * sizeof(float));
    ok = ok && x_tensor && selected_tensor && weights_tensor && gate_tensor &&
         up_tensor && mid_tensor && experts_tensor && out_tensor;
    ok = ok && ds4_gpu_tensor_write(
        x_tensor, 0, x, (uint64_t)N_TOKENS * DIM * sizeof(float));
    ok = ok && ds4_gpu_tensor_write(
        selected_tensor, 0, selected, pair_rows * sizeof(int32_t));
    ok = ok && ds4_gpu_tensor_write(
        weights_tensor, 0, weights, pair_rows * sizeof(float));

    ok = ok && run_variant(
        0,
        true,
        true,
        out_tensor, gate_tensor, up_tensor, mid_tensor, experts_tensor,
        model, model_size, gate_offset, up_offset, down_offset,
        iq2_expert_bytes, iq2_row_bytes, q2_expert_bytes, q2_row_bytes,
        selected_tensor, weights_tensor, x_tensor,
        mid_poison, experts_poison, out_poison,
        mid_baseline, experts_baseline, out_baseline);
    if (ok &&
        (!half_outputs_written_finite(mid_baseline, mid_count) ||
         !float_outputs_written_finite(experts_baseline, experts_count) ||
         !float_outputs_written_finite(out_baseline, out_count))) {
        fprintf(stderr, "DSV4 Flash tail-cull Metal baseline did not fully write finite outputs\n");
        ok = false;
    }

    ok = ok && run_variant(
        DS4_GPU_TEST_IQ2_XXS_PAIR_TAIL_CULL,
        true,
        true,
        out_tensor, gate_tensor, up_tensor, mid_tensor, experts_tensor,
        model, model_size, gate_offset, up_offset, down_offset,
        iq2_expert_bytes, iq2_row_bytes, q2_expert_bytes, q2_row_bytes,
        selected_tensor, weights_tensor, x_tensor,
        mid_poison, experts_poison, out_poison,
        mid_candidate, experts_candidate, out_candidate);
    if (ok &&
        (memcmp(mid_candidate, mid_baseline,
                mid_count * sizeof(_Float16)) != 0 ||
         memcmp(experts_candidate, experts_baseline,
                experts_count * sizeof(float)) != 0 ||
         memcmp(out_candidate, out_baseline,
                out_count * sizeof(float)) != 0)) {
        fprintf(stderr, "DSV4 Flash IQ2_XXS pair tail-cull poisoned A/B mismatch\n");
        ok = false;
    } else if (ok) {
        fprintf(stderr,
                "DSV4 Flash IQ2_XXS pair tail-cull poisoned A/B byte-exact "
                 "for expert occupancies 48,48,48,48,48,33,15,0\n");
    }

    const bool raw_addr_ok = ok && run_variant(
             DS4_GPU_TEST_IQ2_XXS_SELECTED_ADDR,
             false,
             false,
             out_tensor, gate_tensor, up_tensor, mid_tensor, experts_tensor,
             model, model_size, gate_offset, up_offset, down_offset,
             iq2_expert_bytes, iq2_row_bytes,
             q2_expert_bytes, q2_row_bytes,
             selected_tensor, weights_tensor, x_tensor,
             mid_f32_poison, experts_poison, out_poison,
             mid_addr_baseline, experts_addr_baseline, out_addr_baseline);
    if (ok && !raw_addr_ok) {
        fprintf(stderr, "DSV4 Flash IQ2_XXS raw selected-addr execution failed\n");
    }
    ok = raw_addr_ok;
    ok = ok && run_variant(
        DS4_GPU_TEST_IQ2_XXS_SELECTED_ADDR |
            DS4_GPU_TEST_IQ2_XXS_PREDECODED,
        false,
        false,
        out_tensor, gate_tensor, up_tensor, mid_tensor, experts_tensor,
        model, model_size,
        pre_gate_offset, pre_up_offset, pre_down_offset,
        pre_iq2_expert_bytes, pre_iq2_row_bytes,
        q2_expert_bytes, q2_row_bytes,
        selected_tensor, weights_tensor, x_tensor,
        mid_f32_poison, experts_poison, out_poison,
        mid_addr_candidate, experts_candidate, out_candidate);
    if (ok &&
        (memcmp(mid_addr_candidate, mid_addr_baseline,
                mid_count * sizeof(float)) != 0 ||
         memcmp(experts_candidate, experts_addr_baseline,
                experts_count * sizeof(float)) != 0 ||
         memcmp(out_candidate, out_addr_baseline,
                out_count * sizeof(float)) != 0)) {
        fprintf(stderr, "DSV4 Flash IQ2_XXS predecoded poisoned A/B mismatch\n");
        report_first_difference("predecoded mid", mid_addr_candidate,
                                mid_addr_baseline, mid_count * sizeof(float));
        report_first_difference("predecoded expert", experts_candidate,
                                experts_addr_baseline,
                                experts_count * sizeof(float));
        report_first_difference("predecoded final", out_candidate,
                                out_addr_baseline,
                                out_count * sizeof(float));
        fprintf(stderr,
                "DSV4 Flash predecoded first values mid=%g/%g expert=%g/%g final=%g/%g\n",
                (double)mid_addr_candidate[0],
                (double)mid_addr_baseline[0],
                (double)experts_candidate[0],
                (double)experts_addr_baseline[0],
                (double)out_candidate[0],
                (double)out_addr_baseline[0]);
        ok = false;
    } else if (ok) {
        fprintf(stderr,
                "DSV4 Flash IQ2_XXS 70-byte predecoded gate/up poisoned A/B "
                "byte-exact for mid/expert/final outputs\n");
    }

    const char *predecode_env =
        "DS4_METAL_ENABLE_STREAMING_EXPERT_PREDECODE_IQ2";
    const char *predecode_disable_env =
        "DS4_METAL_DISABLE_STREAMING_EXPERT_PREDECODE_IQ2";
    const char *selected_addr_env =
        "DS4_METAL_ENABLE_STREAMING_PREFILL_BATCH_SELECTED_ADDR";
    const char *predecode_value = getenv(predecode_env);
    const char *predecode_disable_value = getenv(predecode_disable_env);
    const char *selected_addr_value = getenv(selected_addr_env);
    char *saved_predecode = predecode_value ? strdup(predecode_value) : NULL;
    char *saved_predecode_disable = predecode_disable_value ?
        strdup(predecode_disable_value) : NULL;
    char *saved_selected_addr = selected_addr_value ?
        strdup(selected_addr_value) : NULL;
    const uint64_t expected_raw_resident =
        iq2_expert_bytes * 2u + q2_expert_bytes;
    const uint64_t expected_predecoded_resident =
        pre_iq2_expert_bytes * 2u + q2_expert_bytes;
    ok = ok && (!predecode_value || saved_predecode) &&
         (!predecode_disable_value || saved_predecode_disable) &&
         (!selected_addr_value || saved_selected_addr) &&
         setenv(predecode_env, "1", 1) == 0 &&
         setenv(predecode_disable_env, "1", 1) == 0;
    if (ok && ds4_gpu_stream_expert_cache_resident_bytes_for_expert_size(
                  iq2_expert_bytes, q2_expert_bytes) !=
                  expected_raw_resident) {
        fprintf(stderr, "DSV4 Flash IQ2_XXS rollback resident accounting mismatch\n");
        ok = false;
    }
    ok = ok &&
         unsetenv(predecode_disable_env) == 0 &&
         setenv(selected_addr_env, "1", 1) == 0;
    if (ok && ds4_gpu_stream_expert_cache_resident_bytes_for_expert_size(
                  iq2_expert_bytes, q2_expert_bytes) !=
                  expected_predecoded_resident) {
        fprintf(stderr, "DSV4 Flash IQ2_XXS resident byte accounting mismatch\n");
        ok = false;
    }
    ds4_gpu_set_streaming_expert_cache_budget(N_TOTAL_EXPERT);
    ok = ok && run_variant(
        0,
        false,
        false,
        out_tensor, gate_tensor, up_tensor, mid_tensor, experts_tensor,
        model, model_size, gate_offset, up_offset, down_offset,
        iq2_expert_bytes, iq2_row_bytes,
        q2_expert_bytes, q2_row_bytes,
        selected_tensor, weights_tensor, x_tensor,
        mid_f32_poison, experts_poison, out_poison,
        mid_addr_candidate, experts_candidate, out_candidate);
    if (ok &&
        (memcmp(mid_addr_candidate, mid_addr_baseline,
                mid_count * sizeof(float)) != 0 ||
         memcmp(experts_candidate, experts_addr_baseline,
                experts_count * sizeof(float)) != 0 ||
         memcmp(out_candidate, out_addr_baseline,
                out_count * sizeof(float)) != 0)) {
        fprintf(stderr, "DSV4 Flash production IQ2_XXS cache predecode A/B mismatch\n");
        ok = false;
    } else if (ok) {
        fprintf(stderr,
                "DSV4 Flash production IQ2_XXS cache predecode raw=%llu resident=%llu byte-exact\n",
                (unsigned long long)expected_raw_resident,
                (unsigned long long)expected_predecoded_resident);
    }
    const int32_t seed_ids[N_EXPERT] = { 0, 1, 2, 3, 4, 5 };
    const ds4_gpu_stream_expert_table seed_table = {
        .model_map = model,
        .model_size = model_size,
        .layer = 0,
        .n_total_expert = N_TOTAL_EXPERT,
        .gate_offset = gate_offset,
        .up_offset = up_offset,
        .down_offset = down_offset,
        .gate_expert_bytes = iq2_expert_bytes,
        .down_expert_bytes = q2_expert_bytes,
    };
    ds4_gpu_set_streaming_expert_cache_budget(N_TOTAL_EXPERT);
    ok = ok && ds4_gpu_stream_expert_cache_seed_selected(
        &seed_table, seed_ids, N_EXPERT);
    ok = ok && run_variant(
        0, false, false,
        out_tensor, gate_tensor, up_tensor, mid_tensor, experts_tensor,
        model, model_size, gate_offset, up_offset, down_offset,
        iq2_expert_bytes, iq2_row_bytes, q2_expert_bytes, q2_row_bytes,
        selected_tensor, weights_tensor, x_tensor,
        mid_f32_poison, experts_poison, out_poison,
        mid_addr_candidate, experts_candidate, out_candidate);
    if (ok &&
        (memcmp(mid_addr_candidate, mid_addr_baseline,
                mid_count * sizeof(float)) != 0 ||
         memcmp(experts_candidate, experts_addr_baseline,
                experts_count * sizeof(float)) != 0 ||
         memcmp(out_candidate, out_addr_baseline,
                out_count * sizeof(float)) != 0)) {
        fprintf(stderr, "DSV4 Flash synchronous cache seed A/B mismatch\n");
        ok = false;
    }

    ds4_gpu_set_streaming_expert_cache_budget(N_TOTAL_EXPERT);
    ok = ok && ds4_gpu_stream_expert_cache_begin_selected_load(
        &seed_table, seed_ids, N_EXPERT) &&
         ds4_gpu_stream_expert_cache_seed_experts_gpu_copy(
             &seed_table, seed_ids, NULL, N_EXPERT);
    ok = ok && run_variant(
        0, false, false,
        out_tensor, gate_tensor, up_tensor, mid_tensor, experts_tensor,
        model, model_size, gate_offset, up_offset, down_offset,
        iq2_expert_bytes, iq2_row_bytes, q2_expert_bytes, q2_row_bytes,
        selected_tensor, weights_tensor, x_tensor,
        mid_f32_poison, experts_poison, out_poison,
        mid_addr_candidate, experts_candidate, out_candidate);
    if (ok &&
        (memcmp(mid_addr_candidate, mid_addr_baseline,
                mid_count * sizeof(float)) != 0 ||
         memcmp(experts_candidate, experts_addr_baseline,
                experts_count * sizeof(float)) != 0 ||
         memcmp(out_candidate, out_addr_baseline,
                out_count * sizeof(float)) != 0)) {
        fprintf(stderr, "DSV4 Flash pending cache seed A/B mismatch\n");
        ok = false;
    }

    ds4_gpu_set_streaming_expert_cache_budget(N_TOTAL_EXPERT);
    ok = ok && ds4_gpu_stream_expert_cache_seed_experts_gpu_copy(
        &seed_table, seed_ids, NULL, N_EXPERT);
    ok = ok && run_variant(
        0, false, false,
        out_tensor, gate_tensor, up_tensor, mid_tensor, experts_tensor,
        model, model_size, gate_offset, up_offset, down_offset,
        iq2_expert_bytes, iq2_row_bytes, q2_expert_bytes, q2_row_bytes,
        selected_tensor, weights_tensor, x_tensor,
        mid_f32_poison, experts_poison, out_poison,
        mid_addr_candidate, experts_candidate, out_candidate);
    if (ok &&
        (memcmp(mid_addr_candidate, mid_addr_baseline,
                mid_count * sizeof(float)) != 0 ||
         memcmp(experts_candidate, experts_addr_baseline,
                experts_count * sizeof(float)) != 0 ||
         memcmp(out_candidate, out_addr_baseline,
                out_count * sizeof(float)) != 0)) {
        fprintf(stderr, "DSV4 Flash GPU-copy cache seed A/B mismatch\n");
        ok = false;
    } else if (ok) {
        fprintf(stderr,
                "DSV4 Flash synchronous, pending, and GPU-copy cache population routes byte-exact\n");
    }
    ds4_gpu_set_streaming_expert_cache_budget(2);
    ok = ok && run_variant(
        DS4_GPU_TEST_IQ2_XXS_SELECTED_ADDR_CACHE,
        false,
        false,
        out_tensor, gate_tensor, up_tensor, mid_tensor, experts_tensor,
        model, model_size, gate_offset, up_offset, down_offset,
        iq2_expert_bytes, iq2_row_bytes,
        q2_expert_bytes, q2_row_bytes,
        selected_tensor, weights_tensor, x_tensor,
        mid_f32_poison, experts_poison, out_poison,
        mid_addr_candidate, experts_candidate, out_candidate);
    if (ok &&
        (memcmp(mid_addr_candidate, mid_addr_baseline,
                mid_count * sizeof(float)) != 0 ||
         memcmp(experts_candidate, experts_addr_baseline,
                experts_count * sizeof(float)) != 0 ||
         memcmp(out_candidate, out_addr_baseline,
                out_count * sizeof(float)) != 0)) {
        fprintf(stderr, "DSV4 Flash mixed derived/raw fallback A/B mismatch\n");
        ok = false;
    } else if (ok) {
        fprintf(stderr,
                "DSV4 Flash mixed derived-cache/raw-fallback dispatch safely used raw kernel\n");
    }
    ds4_gpu_set_streaming_expert_cache_budget(0);
    ok = restore_env(predecode_env, saved_predecode) &&
         restore_env(predecode_disable_env, saved_predecode_disable) &&
         restore_env(selected_addr_env, saved_selected_addr) && ok;
    free(saved_selected_addr);
    free(saved_predecode_disable);
    free(saved_predecode);

    ok = ok && run_variant(
        DS4_GPU_TEST_Q2_K_DOWN_TAIL_CULL,
        true,
        true,
        out_tensor, gate_tensor, up_tensor, mid_tensor, experts_tensor,
        model, model_size, gate_offset, up_offset, down_offset,
        iq2_expert_bytes, iq2_row_bytes, q2_expert_bytes, q2_row_bytes,
        selected_tensor, weights_tensor, x_tensor,
        mid_poison, experts_poison, out_poison,
        mid_candidate, experts_candidate, out_candidate);
    if (ok &&
        (memcmp(mid_candidate, mid_baseline,
                mid_count * sizeof(_Float16)) != 0 ||
         memcmp(experts_candidate, experts_baseline,
                experts_count * sizeof(float)) != 0 ||
         memcmp(out_candidate, out_baseline,
                out_count * sizeof(float)) != 0)) {
        fprintf(stderr, "DSV4 Flash Q2_K f16-RHS down tail-cull poisoned A/B mismatch\n");
        ok = false;
    } else if (ok) {
        fprintf(stderr,
                "DSV4 Flash Q2_K f16-RHS down tail-cull poisoned A/B byte-exact "
                "for expert occupancies 48,48,48,48,48,33,15,0\n");
    }

    ds4_gpu_test_set_flags(0);
    ds4_gpu_tensor_free(out_tensor);
    ds4_gpu_tensor_free(experts_tensor);
    ds4_gpu_tensor_free(mid_tensor);
    ds4_gpu_tensor_free(up_tensor);
    ds4_gpu_tensor_free(gate_tensor);
    ds4_gpu_tensor_free(weights_tensor);
    ds4_gpu_tensor_free(selected_tensor);
    ds4_gpu_tensor_free(x_tensor);
    ds4_gpu_cleanup();
    free(out_poison);
    free(experts_poison);
    free(mid_poison);
    free(mid_f32_poison);
    free(out_addr_baseline);
    free(out_candidate);
    free(out_baseline);
    free(experts_addr_baseline);
    free(experts_candidate);
    free(experts_baseline);
    free(mid_addr_candidate);
    free(mid_addr_baseline);
    free(mid_candidate);
    free(mid_baseline);
    free(weights);
    free(selected);
    free(x);
    munmap(model, (size_t)model_size);
    close(model_fd);

    fprintf(stderr, "DSV4 Flash pre-M5 tail-SIMDgroup culling: %s\n",
            ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}
