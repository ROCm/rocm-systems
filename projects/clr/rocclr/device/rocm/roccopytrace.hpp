/*
 * Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
 *
 * SPDX-License-Identifier: MIT
 */

// Copy-tracing bookkeeping for one signal use. Kept free of device and HSA types so it can be unit
// tested on the host; HwQueueTracker applies it under its owner's serialization.

#pragma once

#include "hipamd/include/hip/amd_detail/hip_tools_copy.h"

#include <cstdint>

namespace amd::roc {

//! The traced copy unit completing on the current use of a signal
struct CopyTraceTag {
  uint64_t tool_data = 0;  //!< 0: the use is not traced
  uint32_t engine = 0;     //!< hipToolsCopyEngine of the unit
  uint32_t flags = 0;      //!< HIP_TOOLS_COPY_FLAG_SHARED / _PARTIAL for COMPLETE
};

//! Tags an untraced use and counts it in pending. Refuses (false) a second tag on the same use, or
//! a tool_data of 0, which means "not captured"
inline bool TagCopyUse(CopyTraceTag& tag, uint32_t& pending, uint64_t tool_data, uint32_t engine,
                       uint32_t flags) {
  if (tag.tool_data != 0 || tool_data == 0) {
    return false;
  }
  tag.tool_data = tool_data;
  tag.engine = engine;
  tag.flags = flags;
  ++pending;
  return true;
}

//! Drops the tag of a use; returns whether the use was tagged
inline bool ClearCopyUse(CopyTraceTag& tag, uint32_t& pending) {
  if (tag.tool_data == 0) {
    return false;
  }
  tag = CopyTraceTag{};
  --pending;
  return true;
}

//! Moves a tagged use into a COMPLETE record for signal, without times, and clears the tag
inline hipToolsCopyRecord TakeCopyComplete(CopyTraceTag& tag, uint32_t& pending, uint64_t signal) {
  hipToolsCopyRecord rec = {};
  rec.size = sizeof(rec);
  rec.phase = HIP_TOOLS_COPY_COMPLETE;
  rec.engine = tag.engine;
  rec.flags = tag.flags;
  rec.signal = signal;
  rec.tool_data = tag.tool_data;
  ClearCopyUse(tag, pending);
  return rec;
}

//! COMPLETE times: an unproven completion or failed query (valid false), no start, or a reversed
//! interval is reported as no data (0/0)
inline void SetCopyTimes(hipToolsCopyRecord& rec, bool valid, uint64_t start, uint64_t end) {
  const bool usable = valid && start != 0 && end >= start;
  rec.start = usable ? start : 0;
  rec.end = usable ? end : 0;
}

}  // namespace amd::roc
