/*
 * Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
 *
 * SPDX-License-Identifier: MIT
 */

// Crash-surviving hang tracer for the WSL/DXG thunk (ROCM-33817 debug aid).
//
// Every record is written with write()+fdatasync() so the trace survives a
// Windows host bugcheck/hang that takes the WSL VM down with it. A watcher
// thread polls each HW queue's monitored progress fence and emits STALL
// records when a submitted command fails to retire, so the last records on
// disk identify the wedged submission.
//
// Enable with:  WSL_HANG_TRACE=/path/to/trace.log
// Stall threshold (ms) before STALL records: WSL_HANG_TRACE_STALL_MS (def 2000)
// Disabled (zero overhead beyond one branch) when the env var is unset.

#pragma once

#include <cstdarg>
#include <cstdint>

namespace wsl {
namespace trace {

// True when WSL_HANG_TRACE is set; cheap inlineable check.
bool Enabled();

// printf-style, one record per call: "<wall-time> <mono-ms> <tid> | <text>\n",
// fdatasync'd before returning.
void Record(const char* fmt, ...) __attribute__((format(printf, 1, 2)));

// Register a HW queue's monitored progress fence with the watcher thread.
// sync_addr is the CPU VA the KMD advances as submissions retire. `name`
// must be a string literal / static ("AQL", "SDMA", ...).
void WatchQueue(const void* queue, const char* name, const volatile uint64_t* sync_addr);
void UnwatchQueue(const void* queue);

// Note a submission on a watched queue: fence_id is the HwQueueProgressFenceId
// the KMD will write on retirement. The watcher flags a STALL when
// *sync_addr stays below the newest fence_id past the threshold.
void NoteSubmit(const void* queue, uint64_t fence_id);

}  // namespace trace
}  // namespace wsl
