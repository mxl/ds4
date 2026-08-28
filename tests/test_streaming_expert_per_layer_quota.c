#include "ds4_streaming_expert_policy.h"

#include <stdio.h>

#define CHECK(condition, message) do { \
    if (!(condition)) { \
        fprintf(stderr, "streaming expert per-layer quota: %s\n", message); \
        return 1; \
    } \
} while (0)

int main(void) {
    uint32_t sum = 0;
    for (uint32_t layer = 0; layer < 43u; layer++) {
        const uint32_t quota =
            ds4_streaming_expert_per_layer_quota(3735u, 43u, layer);
        CHECK(quota == (layer < 37u ? 87u : 86u),
              "3735/43 quota distribution mismatch");
        sum += quota;
    }
    CHECK(sum == 3735u, "quota distribution changed the global budget");

    CHECK(!ds4_streaming_expert_per_layer_quota_enabled_value(NULL),
          "policy must default off");
    CHECK(!ds4_streaming_expert_per_layer_quota_enabled_value("0"),
          "only env value 1 may enable the policy");
    CHECK(ds4_streaming_expert_per_layer_quota_enabled_value("1"),
          "env value 1 did not enable the policy");
    CHECK(!ds4_streaming_expert_quota_borrow_enabled_value(NULL),
          "quota borrowing must default off");
    CHECK(!ds4_streaming_expert_quota_borrow_enabled_value("0"),
          "only env value 1 may enable quota borrowing");
    CHECK(ds4_streaming_expert_quota_borrow_enabled_value("1"),
          "env value 1 did not enable quota borrowing");

    CHECK(!ds4_streaming_expert_policy_prefer_local(
              0, 1, 87u, 87u, 1, 3602u, 3735u),
          "inactive quota policy must not force local reuse");
    CHECK(ds4_streaming_expert_policy_prefer_local(
              1, 1, 1u, 87u, 1, 3602u, 3735u),
          "explicit layer reuse must remain local");
    CHECK(ds4_streaming_expert_policy_prefer_local(
              1, 0, 87u, 87u, 0, 3602u, 3735u),
          "legacy quota policy must reuse locally at quota");
    CHECK(!ds4_streaming_expert_policy_prefer_local(
              1, 0, 87u, 87u, 1, 3602u, 3735u),
          "quota borrowing must use free global slots before local reuse");
    CHECK(ds4_streaming_expert_policy_prefer_local(
              1, 0, 87u, 87u, 1, 3735u, 3735u),
          "quota borrowing must restore local reuse at the global budget");

    const ds4_streaming_expert_policy_candidate candidates[] = {
        { .layer = 7u, .expert = 2u, .hotness = 9u, .last_used = 30u, .eligible = 1 },
        { .layer = 7u, .expert = 3u, .hotness = 9u, .last_used = 20u, .eligible = 1 },
        { .layer = 5u, .expert = 4u, .hotness = 0u, .last_used = 1u, .eligible = 1 },
    };
    ds4_streaming_expert_policy_victim victim;
    int used_local = 0;
    CHECK(ds4_streaming_expert_policy_select_victim(
              candidates, 3u, 7u, 1, &victim, &used_local),
          "local victim selection failed");
    CHECK(used_local && victim.layer == 7u && victim.expert == 3u,
          "local preference or hotness/last-used ordering mismatch");

    const ds4_streaming_expert_policy_candidate fallback[] = {
        { .layer = 7u, .expert = 2u, .hotness = 0u, .last_used = 1u, .eligible = 0 },
        { .layer = 5u, .expert = 4u, .hotness = 3u, .last_used = 9u, .eligible = 1 },
        { .layer = 6u, .expert = 1u, .hotness = 2u, .last_used = 10u, .eligible = 1 },
    };
    CHECK(ds4_streaming_expert_policy_select_victim(
              fallback, 3u, 7u, 1, &victim, &used_local),
          "global fallback selection failed");
    CHECK(!used_local && victim.layer == 6u && victim.expert == 1u,
          "global fallback did not use existing victim ordering");

    CHECK(ds4_streaming_expert_policy_select_victim(
              candidates, 3u, 7u, 0, &victim, &used_local),
          "default global selection failed");
    CHECK(!used_local && victim.layer == 5u && victim.expert == 4u,
          "default-off policy did not retain global victim preference");

    fprintf(stderr, "streaming expert per-layer quota policy: PASS\n");
    return 0;
}
