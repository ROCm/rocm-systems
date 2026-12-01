/* Copyright (c) 2026 Advanced Micro Devices, Inc.
 * SPDX-License-Identifier: MIT
 *
 * Every size and offset of the public hip_tools_copy.h records, with its LP64 value, so the same
 * list is measured by a strict C99 build (test_hip_tools_copy_c.c) and by C++.
 */

#ifndef HIP_TOOLS_COPY_ABI_H
#define HIP_TOOLS_COPY_ABI_H

#include <hip/amd_detail/hip_tools_copy.h>

#include <stddef.h>

#define HIP_TOOLS_COPY_ABI_FIELDS(X)                                                               \
  X(entry_size, sizeof(hipToolsCopyEntry), 40)                                                     \
  X(entry_direction, offsetof(hipToolsCopyEntry, direction), 0)                                    \
  X(entry_kind, offsetof(hipToolsCopyEntry, kind), 4)                                              \
  X(entry_src_gpu, offsetof(hipToolsCopyEntry, src_gpu), 8)                                        \
  X(entry_dst_gpu, offsetof(hipToolsCopyEntry, dst_gpu), 12)                                       \
  X(entry_src, offsetof(hipToolsCopyEntry, src), 16)                                               \
  X(entry_dst, offsetof(hipToolsCopyEntry, dst), 24)                                               \
  X(entry_bytes, offsetof(hipToolsCopyEntry, bytes), 32)                                           \
  X(record_size, sizeof(hipToolsCopyRecord), 88)                                                   \
  X(record_size_off, offsetof(hipToolsCopyRecord, size), 0)                                        \
  X(record_phase, offsetof(hipToolsCopyRecord, phase), 8)                                          \
  X(record_engine, offsetof(hipToolsCopyRecord, engine), 12)                                       \
  X(record_flags, offsetof(hipToolsCopyRecord, flags), 16)                                         \
  X(record_engine_gpu, offsetof(hipToolsCopyRecord, engine_gpu), 20)                               \
  X(record_entry_count, offsetof(hipToolsCopyRecord, entry_count), 24)                             \
  X(record_entries, offsetof(hipToolsCopyRecord, entries), 32)                                     \
  X(record_signal, offsetof(hipToolsCopyRecord, signal), 40)                                       \
  X(record_ring_va, offsetof(hipToolsCopyRecord, ring_va), 48)                                     \
  X(record_position, offsetof(hipToolsCopyRecord, position), 56)                                   \
  X(record_start, offsetof(hipToolsCopyRecord, start), 64)                                         \
  X(record_end, offsetof(hipToolsCopyRecord, end), 72)                                             \
  X(record_tool_data, offsetof(hipToolsCopyRecord, tool_data), 80)

#define HIP_TOOLS_COPY_ABI_MEMBER(name, value, lp64) size_t name;
typedef struct HipToolsCopyAbiLayout {
  HIP_TOOLS_COPY_ABI_FIELDS(HIP_TOOLS_COPY_ABI_MEMBER)
} HipToolsCopyAbiLayout;

#ifdef __cplusplus
extern "C" {
#endif
void hip_tools_copy_get_c_layout(HipToolsCopyAbiLayout* out);
#ifdef __cplusplus
}
#endif

#endif /* HIP_TOOLS_COPY_ABI_H */
