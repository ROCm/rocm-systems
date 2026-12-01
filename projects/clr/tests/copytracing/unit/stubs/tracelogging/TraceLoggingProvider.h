// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT
//
// Host-side stub for <tracelogging/TraceLoggingProvider.h>, included by <rocm/trace/trace.h>:
// records the events hip_copy_trace.cpp writes in memory instead of sending them to LTTng.

#pragma once

#include <cstdint>
#include <mutex>
#include <set>
#include <string>
#include <utility>
#include <vector>

#define TRACE_LEVEL_INFORMATION 4

namespace rocm_trace_stub {

struct ProviderHandle {
  const char* name;
};

struct LevelArg {
  uint8_t value;
};
struct KeywordArg {
  uint64_t value;
};
using FieldArg = std::pair<std::string, uint64_t>;

struct RecordedEvent {
  std::string provider;
  std::string name;
  uint8_t level = 0;
  uint64_t keyword = 0;
  std::vector<FieldArg> fields;

  uint64_t GetU64(const std::string& field_name, bool* found = nullptr) const {
    for (const auto& f : fields) {
      if (f.first == field_name) {
        if (found != nullptr) *found = true;
        return f.second;
      }
    }
    if (found != nullptr) *found = false;
    return 0;
  }

  void Apply(const LevelArg& a) { level = a.value; }
  void Apply(const KeywordArg& a) { keyword |= a.value; }
  void Apply(const FieldArg& a) { fields.push_back(a); }
};

// Which events a session enabled, and what was written; shared by all threads.
class State {
 public:
  static State& Instance() {
    static State s;
    return s;
  }

  void Reset() {
    std::lock_guard<std::mutex> lock(mu_);
    enabled_events_.clear();
    events_.clear();
  }

  void ClearEvents() {
    std::lock_guard<std::mutex> lock(mu_);
    events_.clear();
  }

  void SetEventEnabled(const std::string& event_name, bool enabled) {
    std::lock_guard<std::mutex> lock(mu_);
    if (enabled) {
      enabled_events_.insert(event_name);
    } else {
      enabled_events_.erase(event_name);
    }
  }

  bool IsEnabled(const char* event_name) const {
    std::lock_guard<std::mutex> lock(mu_);
    return enabled_events_.count(event_name) > 0;
  }

  void PushEvent(RecordedEvent ev) {
    std::lock_guard<std::mutex> lock(mu_);
    events_.push_back(std::move(ev));
  }

  std::vector<RecordedEvent> SnapshotEvents() const {
    std::lock_guard<std::mutex> lock(mu_);
    return events_;
  }

 private:
  mutable std::mutex mu_;
  std::set<std::string> enabled_events_;
  std::vector<RecordedEvent> events_;
};

template <typename... Args>
void RecordEvent(const ProviderHandle& provider, const char* event_name, const Args&... args) {
  RecordedEvent ev;
  ev.provider = provider.name;
  ev.name = event_name;
  (ev.Apply(args), ...);
  State::Instance().PushEvent(std::move(ev));
}

}  // namespace rocm_trace_stub

#define TRACELOGGING_DECLARE_PROVIDER(handle) extern ::rocm_trace_stub::ProviderHandle handle
#define TRACELOGGING_DEFINE_PROVIDER(handle, providerName, ...)                                    \
  ::rocm_trace_stub::ProviderHandle handle { (providerName) }

#define TraceLoggingEventEnabled(provider, eventName)                                              \
  ((void)(provider), ::rocm_trace_stub::State::Instance().IsEnabled(eventName))

#define TraceLoggingLevel(level)                                                                   \
  ::rocm_trace_stub::LevelArg { static_cast<uint8_t>(level) }
#define TraceLoggingKeyword(kw)                                                                    \
  ::rocm_trace_stub::KeywordArg { static_cast<uint64_t>(kw) }
#define TraceLoggingUInt64(val, name)                                                              \
  ::rocm_trace_stub::FieldArg { (name), static_cast<uint64_t>(val) }
#define TraceLoggingUInt32(val, name)                                                              \
  ::rocm_trace_stub::FieldArg { (name), static_cast<uint32_t>(val) }
#define TraceLoggingPointer(val, name)                                                             \
  ::rocm_trace_stub::FieldArg { (name), reinterpret_cast<uintptr_t>(val) }

#define TraceLoggingWrite(provider, eventName, ...)                                                \
  ::rocm_trace_stub::RecordEvent((provider), (eventName), __VA_ARGS__)
