#define _DARWIN_C_SOURCE

#include "ds4_gpu.h"

#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#define ROLLBACK_ENV "DS4_METAL_DISABLE_PRE_M5_FLASH_ATTN_PREFILL_NSG4"
#define HEAD_DIM 512u
#define N_HEAD 2u

typedef struct {
    const char *name;
    bool mixed;
    uint32_t q_row0;
    uint32_t n_q;
    uint32_t n_tokens;
    uint32_t n_comp;
    uint32_t window;
    uint32_t ratio;
} attention_case;

bool ds4_log_is_tty(FILE *fp) {
    (void)fp;
    return false;
}

static bool restore_env(const char *value) {
    return value ? setenv(ROLLBACK_ENV, value, 1) == 0
                 : unsetenv(ROLLBACK_ENV) == 0;
}

static bool outputs_written_finite(const float *values, uint64_t count) {
    for (uint64_t i = 0; i < count; i++) {
        uint32_t bits;
        memcpy(&bits, values + i, sizeof(bits));
        if (bits == 0xa5a5a5a5u || !isfinite(values[i])) return false;
    }
    return true;
}

static int run_attention(
        const attention_case *c,
        ds4_gpu_tensor       *heads,
        const void           *model,
        uint64_t              model_size,
        const ds4_gpu_tensor *q,
        const ds4_gpu_tensor *raw,
        const ds4_gpu_tensor *comp) {
    if (c->mixed) {
        return ds4_gpu_attention_prefill_static_mixed_heads_range_tensor(
            heads, model, model_size, 0, q, raw, comp, 1,
            c->q_row0, c->n_q, c->n_tokens, c->n_comp,
            c->window, c->ratio, N_HEAD, HEAD_DIM);
    }
    return ds4_gpu_attention_prefill_raw_heads_range_tensor(
        heads, model, model_size, 0, q, raw,
        c->q_row0, c->n_q, c->n_tokens, c->window, N_HEAD, HEAD_DIM);
}

static bool run_case(const attention_case *c, void *model, uint64_t model_size) {
    const uint64_t q_count = (uint64_t)c->n_q * N_HEAD * HEAD_DIM;
    const uint64_t raw_count = (uint64_t)c->n_tokens * HEAD_DIM;
    const uint64_t comp_count = (uint64_t)c->n_comp * HEAD_DIM;
    const uint64_t q_bytes = q_count * sizeof(float);
    const uint64_t raw_bytes = raw_count * sizeof(float);
    const uint64_t comp_bytes = comp_count * sizeof(_Float16);

    float *q_host = malloc((size_t)q_bytes);
    float *raw_host = malloc((size_t)raw_bytes);
    _Float16 *comp_host = c->n_comp ? malloc((size_t)comp_bytes) : NULL;
    float *baseline = malloc((size_t)q_bytes);
    float *candidate = malloc((size_t)q_bytes);
    uint8_t *poison = malloc((size_t)q_bytes);
    ds4_gpu_tensor *q = ds4_gpu_tensor_alloc(q_bytes);
    ds4_gpu_tensor *raw = ds4_gpu_tensor_alloc(raw_bytes);
    ds4_gpu_tensor *comp = c->n_comp ? ds4_gpu_tensor_alloc(comp_bytes) : NULL;
    ds4_gpu_tensor *heads = ds4_gpu_tensor_alloc(q_bytes);
    bool ok = q_host && raw_host && baseline && candidate && poison &&
              q && raw && heads && (!c->n_comp || (comp_host && comp));

    if (ok) {
        for (uint64_t i = 0; i < q_count; i++) {
            const int32_t value = (int32_t)((i * 29u + (i >> 3u) * 11u +
                                              c->q_row0 * 17u) % 127u) - 63;
            q_host[i] = (float)value / 256.0f;
        }
        for (uint64_t i = 0; i < raw_count; i++) {
            const int32_t value = (int32_t)((i * 23u + (i >> 4u) * 7u +
                                              c->n_tokens * 13u) % 131u) - 65;
            raw_host[i] = (float)value / 224.0f;
        }
        for (uint64_t i = 0; i < comp_count; i++) {
            const int32_t value = (int32_t)((i * 19u + (i >> 5u) * 5u +
                                              c->n_comp * 31u) % 113u) - 56;
            comp_host[i] = (_Float16)((float)value / 192.0f);
        }
        memset(poison, 0xa5, (size_t)q_bytes);
        ok = ds4_gpu_tensor_write(q, 0, q_host, q_bytes) &&
             ds4_gpu_tensor_write(raw, 0, raw_host, raw_bytes) &&
             (!c->n_comp || ds4_gpu_tensor_write(comp, 0, comp_host, comp_bytes));
    }

    if (ok) {
        ds4_gpu_test_set_flags(0);
        ok = unsetenv(ROLLBACK_ENV) == 0 &&
             ds4_gpu_tensor_write(heads, 0, poison, q_bytes) &&
             run_attention(c, heads, model, model_size, q, raw, comp) &&
             ds4_gpu_tensor_read(heads, 0, baseline, q_bytes) &&
             outputs_written_finite(baseline, q_count);
    }
    if (ok) {
        const bool large = c->n_q >= 2048u;
        ds4_gpu_test_set_flags(
            large ? 0u : DS4_GPU_TEST_FLASH_ATTN_PREFILL_NSG4);
        ok = (large ? setenv(ROLLBACK_ENV, "1", 1)
                    : unsetenv(ROLLBACK_ENV)) == 0 &&
             ds4_gpu_tensor_write(heads, 0, poison, q_bytes) &&
             run_attention(c, heads, model, model_size, q, raw, comp) &&
             ds4_gpu_tensor_read(heads, 0, candidate, q_bytes) &&
             outputs_written_finite(candidate, q_count);
    }
    ds4_gpu_test_set_flags(0);
    if (ok && memcmp(baseline, candidate, (size_t)q_bytes) != 0) {
        uint64_t first = UINT64_MAX;
        uint64_t mismatches = 0;
        for (uint64_t i = 0; i < q_count; i++) {
            if (memcmp(baseline + i, candidate + i, sizeof(float)) != 0) {
                if (first == UINT64_MAX) first = i;
                mismatches++;
            }
        }
        fprintf(stderr,
                "%s: mismatch=%llu/%llu first=%llu baseline=%a candidate=%a\n",
                c->name,
                (unsigned long long)mismatches,
                (unsigned long long)q_count,
                (unsigned long long)first,
                baseline[first],
                candidate[first]);
        ok = false;
    } else if (ok) {
        fprintf(stderr,
                "%s: byte-exact q_row0=%u n_q=%u raw=%u comp=%u keys=%u\n",
                c->name, c->q_row0, c->n_q, c->n_tokens, c->n_comp,
                c->n_tokens + c->n_comp);
    }

    ds4_gpu_tensor_free(heads);
    ds4_gpu_tensor_free(comp);
    ds4_gpu_tensor_free(raw);
    ds4_gpu_tensor_free(q);
    free(poison);
    free(candidate);
    free(baseline);
    free(comp_host);
    free(raw_host);
    free(q_host);
    return ok;
}

int main(void) {
    const attention_case cases[] = {
        { "raw-8192", false, 0, 8192, 8192, 0, 128, 0 },
        { "static-mixed-ratio4-8192", true, 0, 8192, 8192, 2048, 128, 4 },
        { "static-mixed-ratio128-8192", true, 0, 8192, 8192, 64, 128, 128 },
        { "raw-aligned", false, 0, 64, 64, 0, 64, 0 },
        { "raw-query-and-key-tail", false, 11, 67, 137, 0, 73, 0 },
        { "static-mixed-aligned", true, 0, 48, 48, 16, 48, 4 },
        { "static-mixed-query-and-key-tail", true, 7, 69, 133, 34, 81, 4 },
    };
    const char *value = getenv(ROLLBACK_ENV);
    char *saved = value ? strdup(value) : NULL;
    bool ok = !value || saved;

    if (!ds4_gpu_init()) {
        fprintf(stderr, "FlashAttention geometry Metal initialization failed\n");
        free(saved);
        return 1;
    }
    if (!ds4_gpu_device_is_pre_m5_apple_silicon()) {
        fprintf(stderr, "FlashAttention geometry test skipped: device is not pre-M5 Apple silicon\n");
        ds4_gpu_cleanup();
        free(saved);
        return 0;
    }

    const uint64_t page = (uint64_t)getpagesize();
    void *model = NULL;
    ok = ok && posix_memalign(&model, (size_t)page, (size_t)page) == 0;
    if (ok) {
        memset(model, 0, (size_t)page);
        ((float *)model)[0] = -0.3125f;
        ((float *)model)[1] = 0.1875f;
        ok = ds4_gpu_set_model_map(model, page);
    }
    if (ok) {
        ds4_gpu_test_set_flags(0);
        ok = unsetenv(ROLLBACK_ENV) == 0 &&
             ds4_gpu_test_flash_attn_prefill_nsg(8192u, 8192u, HEAD_DIM) == 4u &&
             ds4_gpu_test_flash_attn_prefill_nsg(2048u, 2048u, HEAD_DIM) == 4u &&
             ds4_gpu_test_flash_attn_prefill_nsg(2047u, 2048u, HEAD_DIM) == 8u &&
             ds4_gpu_test_flash_attn_prefill_nsg(2049u, 2112u, HEAD_DIM) == 8u &&
             ds4_gpu_test_flash_attn_prefill_nsg(2048u, 2050u, HEAD_DIM) == 8u &&
             ds4_gpu_test_flash_attn_prefill_nsg(8192u, 8192u, 256u) == 8u;
        ok = ok && setenv(ROLLBACK_ENV, "1", 1) == 0 &&
             ds4_gpu_test_flash_attn_prefill_nsg(8192u, 8192u, HEAD_DIM) == 8u;
        ds4_gpu_test_set_flags(DS4_GPU_TEST_FLASH_ATTN_PREFILL_NSG4);
        ok = ok &&
             ds4_gpu_test_flash_attn_prefill_nsg(67u, 137u, HEAD_DIM) == 4u &&
             ds4_gpu_test_flash_attn_prefill_nsg(8192u, 8192u, HEAD_DIM) == 4u;
        ds4_gpu_test_set_flags(0);
        if (ok) {
            fprintf(stderr,
                    "pre-M5 NSG4 default, threshold, rollback, head-dim, and force selection: PASS\n");
        }
    }
    for (size_t i = 0; ok && i < sizeof(cases) / sizeof(cases[0]); i++) {
        ok = run_case(&cases[i], model, page);
    }

    ok = restore_env(saved) && ok;
    ds4_gpu_test_set_flags(0);
    free(saved);
    ds4_gpu_cleanup();
    free(model);
    fprintf(stderr, "pre-M5 FlashAttention Q8/C64/NSG4 geometry: %s\n", ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}
