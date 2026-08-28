#include <stdio.h>
#include <string.h>
#include <stdlib.h>

#define DS4_METAL_STREAM_EXPERT_CACHE_MAX_LAYER 80
#define DS4_METAL_STREAM_EXPERT_CACHE_MAX_EXPERT 384
#define DS4_METAL_STREAM_EXPERT_CACHE_MAX_SELECTED 8

static uint32_t
    g_test_hotness[DS4_METAL_STREAM_EXPERT_CACHE_MAX_LAYER]
                  [DS4_METAL_STREAM_EXPERT_CACHE_MAX_EXPERT];

static uint32_t test_predict_top_hotness(
        uint32_t  layer,
        int32_t  *out_ids,
        uint32_t  max_count) {
    if (layer >= DS4_METAL_STREAM_EXPERT_CACHE_MAX_LAYER ||
        !out_ids || max_count == 0) {
        return 0;
    }
    const uint32_t n_expert = DS4_METAL_STREAM_EXPERT_CACHE_MAX_EXPERT;
    uint32_t total_hotness = 0;
    for (uint32_t e = 0; e < n_expert; e++) {
        total_hotness += g_test_hotness[layer][e];
        if (total_hotness > 0) break;
    }
    if (total_hotness == 0) return 0;

    typedef struct { uint32_t expert; uint32_t hotness; } hot_entry;
    hot_entry entries[DS4_METAL_STREAM_EXPERT_CACHE_MAX_EXPERT];
    for (uint32_t e = 0; e < n_expert; e++) {
        entries[e].expert = e;
        entries[e].hotness = g_test_hotness[layer][e];
    }
    for (uint32_t i = 1; i < n_expert; i++) {
        hot_entry key = entries[i];
        int32_t j = (int32_t)i - 1;
        while (j >= 0 && (entries[j].hotness < key.hotness ||
               (entries[j].hotness == key.hotness &&
                entries[j].expert > key.expert))) {
            entries[j + 1] = entries[j];
            j--;
        }
        entries[j + 1] = key;
    }
    uint32_t count = max_count < n_expert ? max_count : n_expert;
    for (uint32_t i = 0; i < count; i++) {
        if (entries[i].hotness == 0) {
            count = i;
            break;
        }
        out_ids[i] = (int32_t)entries[i].expert;
    }
    return count;
}

#define CHECK(condition, message) do { \
    if (!(condition)) { \
        fprintf(stderr, "speculative prefetch prediction: %s\n", message); \
        return 1; \
    } \
} while (0)

int main(void) {
    memset(g_test_hotness, 0, sizeof(g_test_hotness));

    int32_t ids[DS4_METAL_STREAM_EXPERT_CACHE_MAX_SELECTED];
    uint32_t count;

    count = test_predict_top_hotness(0, ids, 6);
    CHECK(count == 0, "cold start must return 0 predictions");

    g_test_hotness[5][3] = 10;
    g_test_hotness[5][7] = 20;
    g_test_hotness[5][1] = 5;
    g_test_hotness[5][9] = 20;

    count = test_predict_top_hotness(5, ids, 6);
    CHECK(count == 4, "must return 4 predictions for 4 non-zero experts");
    CHECK(ids[0] == 7, "hottest expert 7 must be first (tie-break: lower id)");
    CHECK(ids[1] == 9, "second hottest expert 9 must be second (tie-break: lower id)");
    CHECK(ids[2] == 3, "third hottest expert 3 must be third");
    CHECK(ids[3] == 1, "fourth hottest expert 1 must be fourth");

    count = test_predict_top_hotness(5, ids, 2);
    CHECK(count == 2, "must return at most max_count predictions");
    CHECK(ids[0] == 7, "top-2: first must be expert 7");
    CHECK(ids[1] == 9, "top-2: second must be expert 9");

    memset(g_test_hotness, 0, sizeof(g_test_hotness));
    for (uint32_t e = 0; e < 10; e++) {
        g_test_hotness[10][e] = 100 - e;
    }
    count = test_predict_top_hotness(10, ids, 8);
    CHECK(count == 8, "must return exactly 8 when 10 non-zero and max=8");
    CHECK(ids[0] == 0, "expert 0 has highest hotness");
    CHECK(ids[7] == 7, "expert 7 is 8th hottest");

    CHECK(test_predict_top_hotness(DS4_METAL_STREAM_EXPERT_CACHE_MAX_LAYER,
                                   ids, 6) == 0,
          "out-of-range layer must return 0");
    CHECK(test_predict_top_hotness(0, NULL, 6) == 0,
          "null out_ids must return 0");
    CHECK(test_predict_top_hotness(0, ids, 0) == 0,
          "max_count=0 must return 0");

    fprintf(stderr, "speculative prefetch prediction: PASS\n");
    return 0;
}
