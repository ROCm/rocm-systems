/*
Copyright © Advanced Micro Devices, Inc., or its affiliates.
SPDX-License-Identifier: MIT
*/

#ifndef HSA_RUNTIME_LOADER_CODEOBJ_DEBUG_EVENT_HPP_
#define HSA_RUNTIME_LOADER_CODEOBJ_DEBUG_EVENT_HPP_

#include <atomic>
#include <cstdint>
#include <cstring>

#include "inc/amd_hsa_codeobj_debug_event.h"

namespace rocr {
namespace amd {
namespace hsa {
namespace loader {

using CodeObjectDebugMarker = void (*)(const amd_codeobj_debug_event_t* event);

struct CodeObjectDebugInfo {
  uint64_t agent_handle;
  uint64_t executable_handle;
  uint64_t loaded_code_object_handle;
  const char* uri;  // Must outlive the descriptor's publication (link_map.l_name).
  uint64_t elf_size;
  bool has_load_range;
  int64_t load_delta;
  uint64_t load_base;
  uint64_t load_size;
};

// Load IDs never wrap or reuse. Zero permanently disables strong tracking after exhaustion.
inline uint64_t NextCodeObjectDebugId(std::atomic<uint64_t>& counter) {
  uint64_t previous = counter.load();
  do {
    if (previous == UINT64_MAX) return 0;
  } while (!counter.compare_exchange_weak(previous, previous + 1));
  return previous + 1;
}

// Sequence labels may wrap modulo 2^64, skipping zero; this never affects load_id correctness.
inline uint64_t NextCodeObjectDebugSequence(std::atomic<uint64_t>& counter) {
  uint64_t previous = counter.load();
  uint64_t next;
  do {
    next = previous == UINT64_MAX ? 1 : previous + 1;
  } while (!counter.compare_exchange_weak(previous, next));
  return next;
}

// Fills the snapshot state of a successfully loaded object. It carries no ELF address.
inline void InitCodeObjectDebugState(amd_codeobj_debug_event_t* state,
                                     const CodeObjectDebugInfo& info, uint64_t load_id,
                                     uint64_t sequence) {
  *state = {};
  state->size = sizeof(*state);
  state->version = AMD_CODEOBJ_DEBUG_EVENT_VERSION;
  state->kind = AMD_CODEOBJ_DEBUG_EVENT_LOAD;
  state->magic = AMD_CODEOBJ_DEBUG_EVENT_MAGIC;
  state->sequence = sequence;
  state->load_id = load_id;
  state->agent_handle = info.agent_handle;
  state->executable_handle = info.executable_handle;
  state->loaded_code_object_handle = info.loaded_code_object_handle;
  state->uri_address = reinterpret_cast<uintptr_t>(info.uri);
  state->uri_length = std::strlen(info.uri);
  state->elf_size = info.elf_size;
  if (info.has_load_range) {
    state->flags = AMD_CODEOBJ_DEBUG_EVENT_FLAG_LOAD_RANGE;
    state->load_delta = info.load_delta;
    state->load_base = info.load_base;
    state->load_size = info.load_size;
  }
}

// elf must hold state.elf_size bytes and stay valid until this returns.
inline void AnnounceCodeObjectLoad(const amd_codeobj_debug_event_t& state, const void* elf,
                                   CodeObjectDebugMarker marker) {
  amd_codeobj_debug_event_t event = state;
  event.flags |= AMD_CODEOBJ_DEBUG_EVENT_FLAG_ELF;
  event.elf_address = reinterpret_cast<uintptr_t>(elf);
  marker(&event);
}

inline void AnnounceCodeObjectGap(uint64_t sequence, CodeObjectDebugMarker marker) {
  amd_codeobj_debug_event_t event = {};
  event.size = sizeof(event);
  event.version = AMD_CODEOBJ_DEBUG_EVENT_VERSION;
  event.kind = AMD_CODEOBJ_DEBUG_EVENT_GAP;
  event.magic = AMD_CODEOBJ_DEBUG_EVENT_MAGIC;
  event.sequence = sequence;
  marker(&event);
}

// Upsert by load_id: closes LOAD-before-attach followed by PUBLISH-after-attach at Freeze.
inline void AnnounceCodeObjectPublish(const amd_codeobj_debug_event_t& state, uint64_t sequence,
                                      CodeObjectDebugMarker marker) {
  amd_codeobj_debug_event_t event = state;
  event.kind = AMD_CODEOBJ_DEBUG_EVENT_PUBLISH;
  event.sequence = sequence;
  marker(&event);
}

// Only for a state whose load was announced (load_id != 0).
inline void AnnounceCodeObjectUnload(const amd_codeobj_debug_event_t& state, uint64_t sequence,
                                     CodeObjectDebugMarker marker) {
  amd_codeobj_debug_event_t event = state;
  event.kind = AMD_CODEOBJ_DEBUG_EVENT_UNLOAD;
  event.sequence = sequence;
  marker(&event);
}

}  // namespace loader
}  // namespace hsa
}  // namespace amd
}  // namespace rocr

#endif  // HSA_RUNTIME_LOADER_CODEOBJ_DEBUG_EVENT_HPP_
