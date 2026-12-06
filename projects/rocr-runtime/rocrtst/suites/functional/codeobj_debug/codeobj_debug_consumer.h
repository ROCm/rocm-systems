/*
Copyright © Advanced Micro Devices, Inc., or its affiliates.
SPDX-License-Identifier: MIT
*/

#ifndef ROCRTST_CODEOBJ_DEBUG_CONSUMER_H_
#define ROCRTST_CODEOBJ_DEBUG_CONSUMER_H_

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <map>

#include "inc/amd_hsa_codeobj_debug_event.h"

namespace codeobj_debug_test {

enum class AttachResult { kComplete, kRetry, kGap };

inline bool CopiedUriValid(const char* uri, size_t length) {
  return uri[length] == '\0' && std::memchr(uri, '\0', length) == nullptr;
}

// Minimal external-consumer model: load_id is the only key and ambiguity invalidates the session.
class Consumer {
 public:
  AttachResult BeginAttach(bool all_stopped, bool marker_armed, bool r_debug_consistent,
                           bool inside_marker) {
    if (gap_) return AttachResult::kGap;
    if (!all_stopped || !marker_armed || !r_debug_consistent || inside_marker)
      return AttachResult::kRetry;
    baseline_complete_ = true;
    return AttachResult::kComplete;
  }

  bool AddBaseline(const amd_codeobj_debug_event_t& state) {
    if (gap_ || !baseline_complete_ || state.load_id == 0) return Fail();
    auto [it, inserted] = objects_.try_emplace(state.load_id, state);
    if (!inserted && (!SameObject(it->second.state, state) || it->second.unloaded)) return Fail();
    it->second.published = true;
    return true;
  }

  bool OnEvent(const amd_codeobj_debug_event_t& event) {
    if (gap_ || event.magic != AMD_CODEOBJ_DEBUG_EVENT_MAGIC) return Fail();
    if (event.kind == AMD_CODEOBJ_DEBUG_EVENT_GAP) return Fail();
    if (event.load_id == 0) return Fail();
    auto it = objects_.find(event.load_id);
    if (event.kind == AMD_CODEOBJ_DEBUG_EVENT_UNLOAD) {
      if (it == objects_.end() || it->second.unloaded) return Fail();
      it->second.unloaded = true;
      return true;
    }
    if (event.kind != AMD_CODEOBJ_DEBUG_EVENT_LOAD && event.kind != AMD_CODEOBJ_DEBUG_EVENT_PUBLISH)
      return Fail();
    if (it == objects_.end()) it = objects_.try_emplace(event.load_id, event).first;
    if (!SameObject(it->second.state, event) || it->second.unloaded) return Fail();
    if (event.kind == AMD_CODEOBJ_DEBUG_EVENT_PUBLISH) it->second.published = true;
    return true;
  }

  bool gap() const { return gap_; }
  bool Contains(uint64_t load_id) const { return objects_.count(load_id) != 0; }
  bool Published(uint64_t load_id) const {
    auto it = objects_.find(load_id);
    return it != objects_.end() && it->second.published && !it->second.unloaded;
  }
  bool Unloaded(uint64_t load_id) const {
    auto it = objects_.find(load_id);
    return it != objects_.end() && it->second.unloaded;
  }

 private:
  struct Record {
    explicit Record(const amd_codeobj_debug_event_t& value) : state(value) {}
    amd_codeobj_debug_event_t state;
    bool published = false;
    bool unloaded = false;
  };

  static bool SameObject(const amd_codeobj_debug_event_t& a, const amd_codeobj_debug_event_t& b) {
    return a.load_id == b.load_id && a.agent_handle == b.agent_handle &&
        a.executable_handle == b.executable_handle &&
        a.loaded_code_object_handle == b.loaded_code_object_handle &&
        a.uri_address == b.uri_address && a.uri_length == b.uri_length &&
        a.elf_size == b.elf_size && a.load_delta == b.load_delta && a.load_base == b.load_base &&
        a.load_size == b.load_size;
  }

  bool Fail() {
    gap_ = true;
    return false;
  }

  std::map<uint64_t, Record> objects_;
  bool baseline_complete_ = false;
  bool gap_ = false;
};

}  // namespace codeobj_debug_test

#endif  // ROCRTST_CODEOBJ_DEBUG_CONSUMER_H_
