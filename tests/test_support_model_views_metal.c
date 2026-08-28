#include "ds4_gpu.h"

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#define CHECK(cond, message) do { \
    if (!(cond)) { \
        fprintf(stderr, "FAIL: %s\n", message); \
        ok = 0; \
        goto done; \
    } \
} while (0)

enum {
    DS4_TEST_VIEW_NONE = 0,
    DS4_TEST_VIEW_BASE = 1,
    DS4_TEST_VIEW_SUPPORT = 2,
};

bool ds4_log_is_tty(FILE *fp) {
    (void)fp;
    return false;
}

int main(void) {
    const uint64_t page = (uint64_t)getpagesize();
    void *base_a = NULL;
    void *support_b = NULL;
    void *base_c = NULL;
    int ok = 1;

    CHECK(posix_memalign(&base_a, (size_t)page, (size_t)page) == 0,
          "allocate base A");
    CHECK(posix_memalign(&support_b, (size_t)page, (size_t)page) == 0,
          "allocate support B");
    CHECK(posix_memalign(&base_c, (size_t)page, (size_t)(2 * page)) == 0,
          "allocate base C");
    memset(base_a, 0x11, (size_t)page);
    memset(support_b, 0x22, (size_t)page);
    memset(base_c, 0x33, (size_t)(2 * page));

    CHECK(setenv("DS4_METAL_NO_RESIDENCY", "1", 1) == 0,
          "disable residency for focused view-state test");
    CHECK(setenv("DS4_METAL_NO_MODEL_WARMUP", "1", 1) == 0,
          "disable warmup for focused view-state test");
    CHECK(ds4_gpu_init(), "initialize Metal");

    CHECK(ds4_gpu_set_model_map_range(base_a, page, 0, page, page),
          "install base A");
    CHECK(ds4_gpu_test_base_model_view_count() == 1,
          "base A creates one base view");
    CHECK(ds4_gpu_test_support_model_view_count() == 0,
          "base A does not create support views");
    CHECK(ds4_gpu_test_model_range_collection(base_a, page, 0, 16) ==
              DS4_TEST_VIEW_BASE,
          "base A resolves only through base views");

    CHECK(ds4_gpu_set_support_model_map_range(support_b, page, 0, page, page),
          "install support B");
    CHECK(ds4_gpu_test_base_model_view_count() == 1,
          "support B does not replace base A");
    CHECK(ds4_gpu_test_support_model_view_count() == 1,
          "support B creates one support view");
    CHECK(ds4_gpu_test_model_range_collection(support_b, page, 0, 16) ==
              DS4_TEST_VIEW_SUPPORT,
          "support B resolves through support views");

    const uint64_t base_c_offsets[] = { 0, page };
    const uint64_t base_c_sizes[] = { page, page };
    CHECK(ds4_gpu_set_model_map_spans(base_c, 2 * page,
                                      base_c_offsets, base_c_sizes, 2, page),
          "rotate base to C with span replacement");
    CHECK(ds4_gpu_test_base_model_view_count() == 2,
          "base span replacement installs C views");
    CHECK(ds4_gpu_test_support_model_view_count() == 1,
          "base span replacement preserves support B");
    CHECK(ds4_gpu_test_model_range_collection(base_a, page, 0, 16) ==
              DS4_TEST_VIEW_NONE,
          "base span replacement removes base A");
    CHECK(ds4_gpu_test_model_range_collection(base_c, 2 * page, 0, 16) ==
              DS4_TEST_VIEW_BASE,
          "base C resolves through base views");
    CHECK(ds4_gpu_test_model_range_collection(support_b, page, 0, 16) ==
              DS4_TEST_VIEW_SUPPORT,
          "support B remains after base rotation");
    CHECK(ds4_gpu_test_model_range_collection((const uint8_t *)support_b + 16,
                                               page, 0, 16) ==
              DS4_TEST_VIEW_NONE,
          "lookup requires exact model-map pointer identity");
    CHECK(ds4_gpu_test_model_range_collection(support_b, page * 2, 0, 16) ==
              DS4_TEST_VIEW_NONE,
          "lookup requires exact model-size identity");

    CHECK(ds4_gpu_clear_support_model_map(), "clear support B");
    CHECK(ds4_gpu_test_support_model_view_count() == 0,
          "support clear removes support views");
    CHECK(ds4_gpu_test_model_range_collection(support_b, page, 0, 16) ==
              DS4_TEST_VIEW_NONE,
          "support B no longer resolves after clear");
    CHECK(ds4_gpu_test_base_model_view_count() == 2,
          "support clear does not affect base views");
    CHECK(ds4_gpu_test_model_range_collection(base_c, 2 * page, 0, 16) ==
              DS4_TEST_VIEW_BASE,
          "base C remains after support clear");

done:
    ds4_gpu_cleanup();
    free(base_c);
    free(support_b);
    free(base_a);
    fprintf(stderr, "persistent Metal support-model views: %s\n",
            ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}
