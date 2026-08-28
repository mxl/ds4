#ifndef DS4_STREAMING_EXPERT_POLICY_H
#define DS4_STREAMING_EXPERT_POLICY_H

#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#define DS4_STREAMING_EXPERT_PER_LAYER_QUOTA_ENV \
    "DS4_METAL_ENABLE_STREAMING_EXPERT_PER_LAYER_QUOTA"
#define DS4_STREAMING_EXPERT_QUOTA_BORROW_ENV \
    "DS4_METAL_ENABLE_STREAMING_EXPERT_QUOTA_BORROW"

typedef struct {
    uint32_t layer;
    uint32_t expert;
    uint32_t hotness;
    uint64_t last_used;
    int eligible;
} ds4_streaming_expert_policy_candidate;

typedef struct {
    uint32_t layer;
    uint32_t expert;
    uint32_t hotness;
    uint64_t last_used;
    int found;
} ds4_streaming_expert_policy_victim;

static inline int ds4_streaming_expert_per_layer_quota_enabled_value(
        const char *value) {
    return value && strcmp(value, "1") == 0;
}

static inline int ds4_streaming_expert_per_layer_quota_enabled(void) {
    return ds4_streaming_expert_per_layer_quota_enabled_value(
            getenv(DS4_STREAMING_EXPERT_PER_LAYER_QUOTA_ENV));
}

static inline int ds4_streaming_expert_quota_borrow_enabled_value(
        const char *value) {
    return value && strcmp(value, "1") == 0;
}

static inline int ds4_streaming_expert_quota_borrow_enabled(void) {
    return ds4_streaming_expert_quota_borrow_enabled_value(
            getenv(DS4_STREAMING_EXPERT_QUOTA_BORROW_ENV));
}

static inline uint32_t ds4_streaming_expert_per_layer_quota(
        uint32_t count,
        uint32_t layers,
        uint32_t layer) {
    if (count == 0 || layers == 0 || layer >= layers) return 0;
    return count / layers + (layer < count % layers ? 1u : 0u);
}

static inline int ds4_streaming_expert_policy_prefer_local(
        int quota_active,
        int force_layer_reuse,
        uint32_t layer_count,
        uint32_t layer_quota,
        int borrow_unused_quota,
        uint32_t entry_count,
        uint32_t budget) {
    if (!quota_active) return 0;
    if (force_layer_reuse) return 1;
    if (layer_count < layer_quota) return 0;
    return !borrow_unused_quota || entry_count >= budget;
}

static inline void ds4_streaming_expert_policy_victim_init(
        ds4_streaming_expert_policy_victim *victim) {
    if (!victim) return;
    victim->layer = UINT32_MAX;
    victim->expert = UINT32_MAX;
    victim->hotness = UINT32_MAX;
    victim->last_used = UINT64_MAX;
    victim->found = 0;
}

static inline void ds4_streaming_expert_policy_victim_consider(
        ds4_streaming_expert_policy_victim *victim,
        uint32_t layer,
        uint32_t expert,
        uint32_t hotness,
        uint64_t last_used) {
    if (!victim) return;
    if (!victim->found || hotness < victim->hotness ||
        (hotness == victim->hotness && last_used < victim->last_used)) {
        victim->layer = layer;
        victim->expert = expert;
        victim->hotness = hotness;
        victim->last_used = last_used;
        victim->found = 1;
    }
}

static inline int ds4_streaming_expert_policy_select_victim(
        const ds4_streaming_expert_policy_candidate *candidates,
        uint32_t candidate_count,
        uint32_t incoming_layer,
        int prefer_local,
        ds4_streaming_expert_policy_victim *victim,
        int *used_local) {
    if (!victim) return 0;
    ds4_streaming_expert_policy_victim_init(victim);
    if (used_local) *used_local = 0;
    if (!candidates) return 0;

    const uint32_t passes = prefer_local ? 2u : 1u;
    for (uint32_t pass = 0; pass < passes; pass++) {
        const int local_only = prefer_local && pass == 0;
        ds4_streaming_expert_policy_victim_init(victim);
        for (uint32_t i = 0; i < candidate_count; i++) {
            const ds4_streaming_expert_policy_candidate *candidate =
                &candidates[i];
            if (!candidate->eligible ||
                (local_only && candidate->layer != incoming_layer)) {
                continue;
            }
            ds4_streaming_expert_policy_victim_consider(victim,
                                                        candidate->layer,
                                                        candidate->expert,
                                                        candidate->hotness,
                                                        candidate->last_used);
        }
        if (victim->found) {
            if (used_local) *used_local = local_only;
            return 1;
        }
    }
    return 0;
}

#endif
