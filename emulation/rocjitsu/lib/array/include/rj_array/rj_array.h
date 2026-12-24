// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// Runtime-dispatched operations on caller-owned arrays; no vector types cross this API.
#ifndef RJ_ARRAY_H_
#define RJ_ARRAY_H_

#include "rj_cpu/rj_cpu.h"
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

// All calls are reentrant: no allocation, synchronization, system calls, CPU
// detection, or FP-control changes. cpu_flags selects a host-supported RJ_INTERNAL_CPU
// level (or lower); backends not compiled into this library fall back.

// Count consecutive words equal to values[0] + i * stride, stopping before wrap.
// count is nonnegative and stride is positive. Only natural alignment is required.
// Empty input returns zero and permits a null pointer. No padding is accessed.
int rj_internal_array_strided_prefix_u64(uint64_t cpu_flags, const uint64_t *values, int count,
                                         uint32_t stride);

// Copy count words, applying bit_mask to each source word. count is nonnegative;
// empty arrays may be null. Source and destination are identical or disjoint.
// Only natural alignment is required, and no padding is accessed.
void rj_internal_array_copy_u32(uint64_t cpu_flags, uint32_t *destination, const uint32_t *source,
                                int count, uint32_t bit_mask);

// Merge (source[i] & bit_mask) into each selected destination[i], retaining its
// other bits. count is in [0, 64]; out-of-range mask bits are ignored.
// Unselected elements are not accessed. Selected writes follow ascending index
// order, including when source and destination overlap.
// Only natural alignment is required, without padding. Empty arrays may be null.
void rj_internal_array_copy_masked_u32(uint64_t cpu_flags, uint32_t *destination,
                                       const uint32_t *source, int count, uint64_t element_mask,
                                       uint32_t bit_mask);

// Count set bits in count readable words, requiring only natural alignment.
// count is nonnegative; zero count returns 0 and allows a null pointer.
// No padding or word past count is accessed.
uint64_t rj_internal_array_count_bits_u64(uint64_t cpu_flags, const uint64_t *words, int count);

// Update bitsets with out = union(successors) and in = (out & ~kill) | gen.
// Return whether in changed; an out-only change is still written. word_count
// and successor_count are nonnegative; an empty union is zero. Each bitset has
// word_count elements, with only natural alignment and no padding required.
// in and out are disjoint. An input overlapping a destination must equal it
// exactly; read-only inputs may overlap each other. The pointer list must not
// overlap outputs.
// With zero words, all pointers may be null; with zero successors, the list may
// be null. No input is changed except through an aliased destination.
bool rj_internal_array_update_liveness_u64(uint64_t cpu_flags, uint64_t *live_in,
                                           uint64_t *live_out, const uint64_t *kill,
                                           const uint64_t *gen, const uint64_t *const *successors,
                                           int successor_count, int word_count);

// Return the first set-bit index of (a & b & ~excluded), or -1 when empty.
// A null excluded pointer means no exclusion. Each non-null input has count
// words; count is nonnegative and zero allows all null pointers. Inputs may
// overlap and require only natural alignment. No padding is accessed.
int64_t rj_internal_array_first_intersection_u64(uint64_t cpu_flags, const uint64_t *a,
                                                 const uint64_t *b, const uint64_t *excluded,
                                                 int count);

// Return the first differing bit index between count words of a and b, or -1
// when equal. The same count/alignment/bounds rules as first_intersection apply.
int64_t rj_internal_array_first_difference_u64(uint64_t cpu_flags, const uint64_t *a,
                                               const uint64_t *b, int count);

// Find the first alignment-multiple start >= search_start whose length bits are
// zero in words, or -1. bit_count/search_start are nonnegative, length > 0, and
// alignment is a positive power of two. words contains ceil(bit_count/64)
// naturally aligned words, without padding; unused bits in its last word are
// ignored. If bit_count is zero words may be null. Inputs are read-only.
int64_t rj_internal_array_find_zero_run_u64(uint64_t cpu_flags, const uint64_t *words,
                                            int bit_count, int search_start, int length,
                                            int alignment);

// Gather one 16-byte payload at source + offsets[i] for each lane i, into
// four destination arrays in word order. The caller validates each offset
// and payload. Reads may be unaligned or overlap. Destination arrays have
// count elements and are disjoint from each other and both inputs.
// count is in [0, 64]. Zero count permits null pointers.
void rj_internal_array_gather_b128(uint64_t cpu_flags, uint32_t *const *destinations,
                                   const uint8_t *source, const uint64_t *offsets, int count);

// Lane writeback formats for rj_internal_array_writeback_lanes.
// Dword formats transpose 1..4 32-bit words per lane into separate destination
// arrays. Narrow formats widen 8- or 16-bit elements into 1 destination array;
// D16 formats update one 16-bit half and preserve the other half unless
// RJ_INTERNAL_ARRAY_WB_FLAG_ZERO_OTHER_HALF is set.
constexpr uint32_t RJ_INTERNAL_ARRAY_WB_B32 = 0U;
constexpr uint32_t RJ_INTERNAL_ARRAY_WB_B64 = 1U;
constexpr uint32_t RJ_INTERNAL_ARRAY_WB_B96 = 2U;
constexpr uint32_t RJ_INTERNAL_ARRAY_WB_B128 = 3U;
constexpr uint32_t RJ_INTERNAL_ARRAY_WB_U8 = 4U;
constexpr uint32_t RJ_INTERNAL_ARRAY_WB_I8 = 5U;
constexpr uint32_t RJ_INTERNAL_ARRAY_WB_U16 = 6U;
constexpr uint32_t RJ_INTERNAL_ARRAY_WB_I16 = 7U;
constexpr uint32_t RJ_INTERNAL_ARRAY_WB_D16_LO_U8 = 8U;
constexpr uint32_t RJ_INTERNAL_ARRAY_WB_D16_LO_I8 = 9U;
constexpr uint32_t RJ_INTERNAL_ARRAY_WB_D16_LO_B16 = 10U;
constexpr uint32_t RJ_INTERNAL_ARRAY_WB_D16_HI_U8 = 11U;
constexpr uint32_t RJ_INTERNAL_ARRAY_WB_D16_HI_I8 = 12U;
constexpr uint32_t RJ_INTERNAL_ARRAY_WB_D16_HI_B16 = 13U;

constexpr uint32_t RJ_INTERNAL_ARRAY_WB_FLAG_NONE = 0U;
constexpr uint32_t RJ_INTERNAL_ARRAY_WB_FLAG_ZERO_OTHER_HALF = 1U;

// Scatter lane-major bytes from source into destination 32-bit word arrays
// according to format (one of RJ_INTERNAL_ARRAY_WB_*). destinations holds 1..4 pointers
// (1 for B32 and narrow/D16 formats; 2, 3, or 4 for B64, B96, B128), each with
// count naturally aligned 32-bit words. source holds count tightly packed lane
// elements of the format's per-lane byte width, requiring only byte alignment
// and no padding. count is in [0, 64]; out-of-range element_mask bits are
// ignored. Unselected elements are not accessed in source or destinations.
// source and destinations are disjoint, and destination arrays are disjoint.
// Empty count or empty clipped selection permits null pointers.
// flags is a bitmask of RJ_INTERNAL_ARRAY_WB_FLAG_* (affects only D16 formats).
void rj_internal_array_writeback_lanes(uint64_t cpu_flags, uint32_t format,
                                       uint32_t *const *destinations, const uint8_t *source,
                                       int count, uint64_t element_mask, uint32_t flags);

// Compute destination[i] = bias + uint64_t(offsets[i]) modulo 2^64 for each
// selected lane i < count. count is in [0, 64]; out-of-range mask bits are
// ignored. Unselected elements are not accessed and destination retains their
// prior values. Zero count or zero effective mask does nothing and permits null
// pointers. destination and offsets are disjoint and require only natural
// alignment, with no padding past count elements.
void rj_internal_array_lane_addresses_u32(uint64_t cpu_flags, uint64_t *destination,
                                          const uint32_t *offsets, int count, uint64_t element_mask,
                                          uint64_t bias);

// Compute destination[i] = bias + uint64_t(int64_t(int32_t(offsets[i])) * scale)
// modulo 2^64 for each selected lane i < count. scale <= INT32_MAX. The same
// count, mask, disjointness, alignment, and bounds rules as lane_addresses_u32
// apply.
void rj_internal_array_lane_addresses_s32(uint64_t cpu_flags, uint64_t *destination,
                                          const uint32_t *offsets, int count, uint64_t element_mask,
                                          uint64_t bias, uint32_t scale);

// Compute destination[i] = bias + ((uint64_t(hi[i]) << 32) | lo[i]) modulo 2^64
// for each selected lane i < count. destination is disjoint from lo and hi;
// read-only inputs lo and hi may overlap. The same count, mask, alignment, and
// bounds rules as lane_addresses_u32 apply.
void rj_internal_array_lane_addresses_u64(uint64_t cpu_flags, uint64_t *destination,
                                          const uint32_t *lo, const uint32_t *hi, int count,
                                          uint64_t element_mask, uint64_t bias);

// Return the subset of element_mask (clipped to indices < count) whose
// (((addresses[i] & keep) - base) >> 32) == 0. count is in [0, 64]; zero count
// or zero effective mask returns 0 and permits a null pointer. Unselected
// elements are not accessed. Only natural alignment is required, with no
// padding past count elements.
uint64_t rj_internal_array_lanes_in_window_u64(uint64_t cpu_flags, const uint64_t *addresses,
                                               int count, uint64_t element_mask, uint64_t keep,
                                               uint64_t base);

#ifdef __cplusplus
}
#endif
#endif // RJ_ARRAY_H_
