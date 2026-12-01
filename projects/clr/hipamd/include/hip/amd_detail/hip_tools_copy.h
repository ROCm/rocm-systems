/*
 * Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
 *
 * SPDX-License-Identifier: MIT
 */

// The record type of HipToolsDispatchTable::__hipToolsCopy_fn (hip_api_trace.hpp). Standalone, so
// rocclr, which is also built for OpenCL, can include it without the HIP headers.

#pragma once

#include <stddef.h>
#include <stdint.h>

// Copy tracing: rocclr reports each copy unit through __hipToolsCopy_fn.
typedef enum { HIP_TOOLS_COPY_SUBMIT = 0, HIP_TOOLS_COPY_COMPLETE = 1 } hipToolsCopyPhase;
typedef enum {
  HIP_TOOLS_COPY_ENGINE_SDMA = 1,           // CLR forced SDMA through the ROCr copy API
  HIP_TOOLS_COPY_ENGINE_ROCR_SELECTED = 2,  // ROCr copy API; ROCr picks SDMA or its blit kernel
  HIP_TOOLS_COPY_ENGINE_COPY_KERNEL = 3     // CLR copy kernel
} hipToolsCopyEngine;
enum {
  HIP_TOOLS_COPY_FLAG_ASYNC = 1u << 0,    // SUBMIT: called from an async HIP API
  HIP_TOOLS_COPY_FLAG_SHARED = 1u << 1,   // COMPLETE: one start/end covers every entry of the unit
  HIP_TOOLS_COPY_FLAG_PARTIAL = 1u << 2,  // COMPLETE: rect row fallback; rows covered are unproven
};

// One copy inside a trace unit.
typedef struct hipToolsCopyEntry {
  uint32_t direction;         // 0 H2H, 1 H2D, 2 D2H, 3 D2D same GPU, 4 D2D peer
  uint32_t kind;              // 0 direct, 1 stage in, 2 stage out
  uint32_t src_gpu, dst_gpu;  // KFD gpu_id, 0 = host
  const void* src;
  const void* dst;
  size_t bytes;
} hipToolsCopyEntry;

// One trace unit: everything that completes on one signal (ROCr op) or one dispatch (copy
// kernel). Append-only, checked by size.
typedef struct hipToolsCopyRecord {
  size_t size;                       // sizeof(hipToolsCopyRecord)
  uint32_t phase;                    // hipToolsCopyPhase
  uint32_t engine;                   // hipToolsCopyEngine
  uint32_t flags;                    // HIP_TOOLS_COPY_FLAG_*
  uint32_t engine_gpu;               // KFD gpu_id of the queue or engine owner
  uint32_t entry_count;              // SUBMIT: >= 1
  const hipToolsCopyEntry* entries;  // SUBMIT: valid only during the call
  uint64_t signal;                   // handle, no hint bits; SDMA: both phases, kernel: COMPLETE
  uint64_t ring_va, position;        // copy kernels (SUBMIT)
  uint64_t start, end;               // COMPLETE: HSA system ns (CLOCK_BOOTTIME); 0/0 = no data
  uint64_t tool_data;                // SUBMIT: tool sets nonzero to capture; echoed in COMPLETE
} hipToolsCopyRecord;

// Called inside CLR's queue lock, from any thread. Must not call HIP. Set once, at init.
typedef void (*t___hipToolsCopy)(hipToolsCopyRecord* record);
