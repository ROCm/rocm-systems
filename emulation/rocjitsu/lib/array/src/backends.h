// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// Private pointer-only backend ABI. Each callable carries its compilation tier.
#pragma once
#include <stdint.h>

extern "C" {
// The dispatcher passes a nonempty prefix whose expected addresses cannot wrap.
int rj_array_stride_baseline(const uint64_t *values, int count, uint32_t stride);
#if defined(RJ_ARRAY_HAVE_X86_64_V3)
int rj_array_stride_x86_64_v3(const uint64_t *values, int count, uint32_t stride);
#endif
#if defined(RJ_ARRAY_HAVE_X86_64_V4)
int rj_array_stride_x86_64_v4(const uint64_t *values, int count, uint32_t stride);
#endif
void rj_array_copy_u32_baseline(uint32_t *, const uint32_t *, int, uint32_t);
void rj_array_copy_masked_u32_baseline(uint32_t *, const uint32_t *, int, uint64_t, uint32_t);
#if defined(RJ_ARRAY_HAVE_X86_64_V3)
void rj_array_copy_u32_x86_64_v3(uint32_t *, const uint32_t *, int, uint32_t);
void rj_array_copy_masked_u32_x86_64_v3(uint32_t *, const uint32_t *, int, uint64_t, uint32_t);
#endif
#if defined(RJ_ARRAY_HAVE_X86_64_V4)
void rj_array_copy_u32_x86_64_v4(uint32_t *, const uint32_t *, int, uint32_t);
void rj_array_copy_masked_u32_x86_64_v4(uint32_t *, const uint32_t *, int, uint64_t, uint32_t);
#endif

uint64_t rj_array_count_bits_baseline(const uint64_t *a, int count);
#if defined(RJ_ARRAY_HAVE_X86_64_V3)
uint64_t rj_array_count_bits_x86_64_v3(const uint64_t *a, int count);
#endif
#if defined(RJ_ARRAY_HAVE_X86_64_ZEN4)
uint64_t rj_array_count_bits_x86_64_zen4(const uint64_t *a, int count);
#endif

bool rj_array_update_liveness_baseline(uint64_t *live_in, uint64_t *live_out, const uint64_t *kill,
                                       const uint64_t *gen, const uint64_t *const *successors,
                                       int successor_count, int word_count);
#if defined(RJ_ARRAY_HAVE_X86_64_V3)
// Fixed 35-word kernel; the dispatcher handles other lengths with the baseline.
bool rj_array_update_liveness_x86_64_v3(uint64_t *live_in, uint64_t *live_out, const uint64_t *kill,
                                        const uint64_t *gen, const uint64_t *const *successors,
                                        int successor_count);
#endif

int64_t rj_array_first_intersection_baseline(const uint64_t *, const uint64_t *, const uint64_t *,
                                             int);
int64_t rj_array_first_difference_baseline(const uint64_t *, const uint64_t *, int);
#if defined(RJ_ARRAY_HAVE_X86_64_V3)
int64_t rj_array_first_intersection_x86_64_v3(const uint64_t *, const uint64_t *, const uint64_t *,
                                              int);
int64_t rj_array_first_difference_x86_64_v3(const uint64_t *, const uint64_t *, int);
#endif
#if defined(RJ_ARRAY_HAVE_X86_64_V4)
int64_t rj_array_first_intersection_x86_64_v4(const uint64_t *, const uint64_t *, const uint64_t *,
                                              int);
#endif

int64_t rj_array_find_zero_run_baseline(const uint64_t *, int, int, int, int);
#if defined(RJ_ARRAY_HAVE_X86_64_V3)
int64_t rj_array_find_zero_run_x86_64_v3(const uint64_t *, int, int, int, int);
#endif
#if defined(RJ_ARRAY_HAVE_X86_64_V4)
int64_t rj_array_find_zero_run_x86_64_v4(const uint64_t *, int, int, int, int);
#endif

#if defined(RJ_ARRAY_HAVE_X86_64_V4)
bool rj_array_update_liveness_x86_64_v4(uint64_t *, uint64_t *, const uint64_t *, const uint64_t *,
                                        const uint64_t *const *, int);
#endif

void rj_array_gather_b128_baseline(uint32_t *const *, const uint8_t *, const uint64_t *, int);
void rj_array_writeback_lanes_baseline(uint32_t format, uint32_t *const *destinations,
                                       const uint8_t *source, int count, uint64_t element_mask,
                                       uint32_t flags);
#if defined(RJ_ARRAY_HAVE_X86_64_V3)
// The dispatcher passes a positive multiple of eight lanes.
void rj_array_gather_b128_x86_64_v3(uint32_t *const *, const uint8_t *, const uint64_t *, int);
void rj_array_writeback_lanes_x86_64_v3(uint32_t format, uint32_t *const *destinations,
                                        const uint8_t *source, int count, uint64_t element_mask,
                                        uint32_t flags);
#endif
#if defined(RJ_ARRAY_HAVE_X86_64_V4)
void rj_array_writeback_lanes_x86_64_v4(uint32_t format, uint32_t *const *destinations,
                                        const uint8_t *source, int count, uint64_t element_mask,
                                        uint32_t flags);
#endif

void rj_array_lane_addresses_u32_baseline(uint64_t *, const uint32_t *, int, uint64_t, uint64_t);
void rj_array_lane_addresses_s32_baseline(uint64_t *, const uint32_t *, int, uint64_t, uint64_t,
                                          uint32_t);
void rj_array_lane_addresses_u64_baseline(uint64_t *, const uint32_t *, const uint32_t *, int,
                                          uint64_t, uint64_t);
uint64_t rj_array_lanes_in_window_u64_baseline(const uint64_t *, int, uint64_t, uint64_t, uint64_t);
#if defined(RJ_ARRAY_HAVE_X86_64_V3)
void rj_array_lane_addresses_u32_x86_64_v3(uint64_t *, const uint32_t *, int, uint64_t, uint64_t);
void rj_array_lane_addresses_s32_x86_64_v3(uint64_t *, const uint32_t *, int, uint64_t, uint64_t,
                                           uint32_t);
void rj_array_lane_addresses_u64_x86_64_v3(uint64_t *, const uint32_t *, const uint32_t *, int,
                                           uint64_t, uint64_t);
uint64_t rj_array_lanes_in_window_u64_x86_64_v3(const uint64_t *, int, uint64_t, uint64_t,
                                                uint64_t);
#endif
#if defined(RJ_ARRAY_HAVE_X86_64_V4)
void rj_array_lane_addresses_u32_x86_64_v4(uint64_t *, const uint32_t *, int, uint64_t, uint64_t);
void rj_array_lane_addresses_s32_x86_64_v4(uint64_t *, const uint32_t *, int, uint64_t, uint64_t,
                                           uint32_t);
void rj_array_lane_addresses_u64_x86_64_v4(uint64_t *, const uint32_t *, const uint32_t *, int,
                                           uint64_t, uint64_t);
uint64_t rj_array_lanes_in_window_u64_x86_64_v4(const uint64_t *, int, uint64_t, uint64_t,
                                                uint64_t);
#endif
}
