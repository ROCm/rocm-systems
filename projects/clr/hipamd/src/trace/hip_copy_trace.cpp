/*
 * Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
 *
 * SPDX-License-Identifier: MIT
 */

// The built-in copy tool: rocclr reports each copy unit through __hipToolsCopy_fn, and this writes
// the rocm_hip copy events. One *_submit per entry and one *_complete per unit, joined by copy_id.

#include "hip_trace.hpp"

#include <rocm/trace/trace.h>

#include <atomic>
#include <cstddef>
#include <cstdint>

#if !defined(_WIN32)
#include <time.h>
#endif

// Defined in hip_trace.cpp.
TRACELOGGING_DECLARE_PROVIDER(rocm_hip);

namespace hip {
namespace trace {
namespace {

// The unit's copy id, carried in tool_data from SUBMIT to COMPLETE; 0 means not captured.
std::atomic<uint64_t> g_next_id{0};

// One write site per event: LTTng registers an event per TraceLoggingWrite.
void EmitSdmaSubmit(const hipToolsCopyRecord& r, const hipToolsCopyEntry& e, uint32_t index) {
  TraceLoggingWrite(
      rocm_hip, "sdma_copy_submit", TraceLoggingLevel(ROCM_TRACE_LEVEL_INFORMATION),
      TraceLoggingKeyword(ROCM_TRACE_KW_COPY_TIME), TraceLoggingUInt64(r.tool_data, "copy_id"),
      TraceLoggingUInt32(index, "op_index"), TraceLoggingUInt32(r.entry_count, "op_count"),
      TraceLoggingUInt64(r.signal, "signal"), TraceLoggingUInt32(r.engine, "engine"),
      TraceLoggingUInt32(r.engine_gpu, "engine_gpu"), TraceLoggingUInt32(e.direction, "direction"),
      TraceLoggingUInt64(static_cast<uint64_t>(e.bytes), "bytes"),
      TraceLoggingPointer(e.src, "src"), TraceLoggingPointer(e.dst, "dst"),
      TraceLoggingUInt32(e.src_gpu, "src_gpu"), TraceLoggingUInt32(e.dst_gpu, "dst_gpu"),
      TraceLoggingUInt32(e.kind, "kind"), TraceLoggingUInt32(r.flags, "flags"));
}

void EmitBlitSubmit(const hipToolsCopyRecord& r, const hipToolsCopyEntry& e, uint32_t index) {
  TraceLoggingWrite(
      rocm_hip, "blit_copy_submit", TraceLoggingLevel(ROCM_TRACE_LEVEL_INFORMATION),
      TraceLoggingKeyword(ROCM_TRACE_KW_COPY_TIME), TraceLoggingUInt64(r.tool_data, "copy_id"),
      TraceLoggingUInt32(index, "op_index"), TraceLoggingUInt32(r.entry_count, "op_count"),
      TraceLoggingUInt32(r.engine_gpu, "engine_gpu"), TraceLoggingUInt32(e.direction, "direction"),
      TraceLoggingUInt64(static_cast<uint64_t>(e.bytes), "bytes"),
      TraceLoggingPointer(e.src, "src"), TraceLoggingPointer(e.dst, "dst"),
      TraceLoggingUInt32(e.src_gpu, "src_gpu"), TraceLoggingUInt32(e.dst_gpu, "dst_gpu"),
      TraceLoggingUInt32(e.kind, "kind"), TraceLoggingUInt32(r.flags, "flags"),
      TraceLoggingUInt64(r.ring_va, "ring_va"), TraceLoggingUInt64(r.position, "position"));
}

void EmitSdmaComplete(const hipToolsCopyRecord& r, uint64_t start, uint64_t end) {
  TraceLoggingWrite(rocm_hip, "sdma_copy_complete", TraceLoggingLevel(ROCM_TRACE_LEVEL_INFORMATION),
                    TraceLoggingKeyword(ROCM_TRACE_KW_COPY_TIME),
                    TraceLoggingUInt64(r.tool_data, "copy_id"),
                    TraceLoggingUInt64(r.signal, "signal"), TraceLoggingUInt64(start, "start_ns"),
                    TraceLoggingUInt64(end, "end_ns"), TraceLoggingUInt32(r.flags, "flags"));
}

void EmitBlitComplete(const hipToolsCopyRecord& r, uint64_t start, uint64_t end) {
  TraceLoggingWrite(rocm_hip, "blit_copy_complete", TraceLoggingLevel(ROCM_TRACE_LEVEL_INFORMATION),
                    TraceLoggingKeyword(ROCM_TRACE_KW_COPY_TIME),
                    TraceLoggingUInt64(r.tool_data, "copy_id"),
                    TraceLoggingUInt64(r.signal, "signal"), TraceLoggingUInt64(start, "start_ns"),
                    TraceLoggingUInt64(end, "end_ns"), TraceLoggingUInt32(r.flags, "flags"));
}

// HSA system time is CLOCK_BOOTTIME on Linux; the trace uses CLOCK_MONOTONIC. The offset is the
// time spent suspended, read now: a copy that finished before a suspend that ends before this
// call is shifted by that suspend. Returns false if the clocks can't be read.
bool BoottimeMinusMonotonicNs(uint64_t* offset) {
#if !defined(_WIN32)
  timespec boot{}, mono{};
  if (clock_gettime(CLOCK_BOOTTIME, &boot) != 0 || clock_gettime(CLOCK_MONOTONIC, &mono) != 0) {
    return false;
  }
  const int64_t diff = (static_cast<int64_t>(boot.tv_sec) - mono.tv_sec) * 1000000000LL +
                       (static_cast<int64_t>(boot.tv_nsec) - mono.tv_nsec);
  *offset = diff > 0 ? static_cast<uint64_t>(diff) : 0;
#else
  *offset = 0;
#endif
  return true;
}

// The record fields the tool reads; a caller may pass a larger, newer record.
constexpr size_t kMinRecordSize =
    offsetof(hipToolsCopyRecord, tool_data) + sizeof(hipToolsCopyRecord::tool_data);

}  // namespace

void CopyTraceTool(hipToolsCopyRecord* r) {
  if (r == nullptr || r->size < kMinRecordSize) {
    return;
  }
  const bool kernel = r->engine == HIP_TOOLS_COPY_ENGINE_COPY_KERNEL;
  switch (r->phase) {
    case HIP_TOOLS_COPY_SUBMIT: {
      // The *_complete events are the controls: leave tool_data 0 so the copy is not captured.
      const bool enabled =
          kernel ? ROCM_TRACE_ENABLED(rocm_hip, "blit_copy_complete", ROCM_TRACE_LEVEL_INFORMATION,
                                      ROCM_TRACE_KW_COPY_TIME)
                 : ROCM_TRACE_ENABLED(rocm_hip, "sdma_copy_complete", ROCM_TRACE_LEVEL_INFORMATION,
                                      ROCM_TRACE_KW_COPY_TIME);
      if (!enabled) break;
      r->tool_data = g_next_id.fetch_add(1) + 1;
      for (uint32_t i = 0; i < r->entry_count; ++i) {
        if (kernel) {
          EmitBlitSubmit(*r, r->entries[i], i);
        } else {
          EmitSdmaSubmit(*r, r->entries[i], i);
        }
      }
      break;
    }
    case HIP_TOOLS_COPY_COMPLETE: {
      // 0/0 is no data, emitted as is so the unit is closed. So are times that can't be
      // converted: unreadable clocks, or an offset above them, which would wrap
      uint64_t start = 0, end = 0;
      uint64_t offset = 0;
      if (r->end != 0 && BoottimeMinusMonotonicNs(&offset) && r->start >= offset &&
          r->end >= offset) {
        start = r->start - offset;
        end = r->end - offset;
      }
      if (kernel) {
        EmitBlitComplete(*r, start, end);
      } else {
        EmitSdmaComplete(*r, start, end);
      }
      break;
    }
    default:
      break;
  }
}

}  // namespace trace
}  // namespace hip
