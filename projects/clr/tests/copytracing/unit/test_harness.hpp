// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT
//
// Zero-dependency test runner, and builders for the copy-tracing records the tests feed to the
// real hip::trace::CopyTraceTool.

#pragma once

#include <hip/amd_detail/hip_tools_copy.h>
#include <tracelogging/TraceLoggingProvider.h>

#include <cstdint>
#include <cstdio>
#include <functional>
#include <initializer_list>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

namespace hip::trace {
void CopyTraceTool(hipToolsCopyRecord* record);
}  // namespace hip::trace

namespace copytracing_test {

struct AbortTest {};

class Runner {
 public:
  static Runner& Instance() {
    static Runner r;
    return r;
  }

  void Register(const char* name, std::function<void()> fn) {
    tests_.emplace_back(name, std::move(fn));
  }

  void RecordFailure(const char* file, int line, const std::string& msg) {
    ++current_failures_;
    std::fprintf(stderr, "  FAIL %s:%d: %s\n", file, line, msg.c_str());
  }

  int RunAll(const char* filter) {
    int passed = 0;
    int failed = 0;
    for (const auto& [name, fn] : tests_) {
      if (filter != nullptr && name.find(filter) == std::string::npos) continue;
      current_failures_ = 0;
      std::printf("[ RUN      ] %s\n", name.c_str());
      try {
        fn();
      } catch (const AbortTest&) {
      } catch (const std::exception& ex) {
        RecordFailure(__FILE__, __LINE__, std::string("unhandled exception: ") + ex.what());
      } catch (...) {
        RecordFailure(__FILE__, __LINE__, "unhandled unknown exception");
      }
      if (current_failures_ == 0) {
        std::printf("[       OK ] %s\n", name.c_str());
        ++passed;
      } else {
        std::printf("[  FAILED  ] %s (%d failure(s))\n", name.c_str(), current_failures_);
        ++failed;
      }
    }
    std::printf("[==========] %d passed, %d failed\n", passed, failed);
    return failed == 0 ? 0 : 1;
  }

 private:
  std::vector<std::pair<std::string, std::function<void()>>> tests_;
  int current_failures_ = 0;
};

struct AutoRegister {
  AutoRegister(const char* name, std::function<void()> fn) {
    Runner::Instance().Register(name, std::move(fn));
  }
};

template <typename A, typename B> std::string FormatMismatch(const char* a_expr, const char* op,
                                                             const char* b_expr, const A& a_val,
                                                             const B& b_val) {
  std::ostringstream oss;
  oss << a_expr << " " << op << " " << b_expr << " (lhs=" << a_val << ", rhs=" << b_val << ")";
  return oss.str();
}

// ---------------------------------------------------------------------------
// Copy-tracing records and recorded events
// ---------------------------------------------------------------------------

inline hipToolsCopyEntry Entry(uint32_t direction, uint32_t kind, uint32_t src_gpu,
                               uint32_t dst_gpu, uintptr_t src, uintptr_t dst, size_t bytes) {
  return {direction,
          kind,
          src_gpu,
          dst_gpu,
          reinterpret_cast<const void*>(src),
          reinterpret_cast<const void*>(dst),
          bytes};
}

inline hipToolsCopyRecord Record(uint32_t phase, uint32_t engine) {
  hipToolsCopyRecord r{};
  r.size = sizeof(r);
  r.phase = phase;
  r.engine = engine;
  return r;
}

inline hipToolsCopyRecord Submit(uint32_t engine, const hipToolsCopyEntry* entries, uint32_t count,
                                 uint64_t signal = 0, uint32_t flags = 0, uint32_t engine_gpu = 0) {
  hipToolsCopyRecord r = Record(HIP_TOOLS_COPY_SUBMIT, engine);
  r.entries = entries;
  r.entry_count = count;
  r.signal = signal;
  r.flags = flags;
  r.engine_gpu = engine_gpu;
  return r;
}

inline hipToolsCopyRecord Complete(uint32_t engine, uint64_t tool_data, uint64_t signal,
                                   uint32_t flags, uint64_t start, uint64_t end) {
  hipToolsCopyRecord r = Record(HIP_TOOLS_COPY_COMPLETE, engine);
  r.tool_data = tool_data;
  r.signal = signal;
  r.flags = flags;
  r.start = start;
  r.end = end;
  return r;
}

// Clears the recorded events and enables only the given *_complete controls.
inline rocm_trace_stub::State& ResetStub(bool sdma, bool blit) {
  auto& stub = rocm_trace_stub::State::Instance();
  stub.Reset();
  stub.SetEventEnabled("sdma_copy_complete", sdma);
  stub.SetEventEnabled("blit_copy_complete", blit);
  return stub;
}

// The recorded event names, comma separated.
inline std::string Names(const std::vector<rocm_trace_stub::RecordedEvent>& events) {
  std::string names;
  for (const auto& ev : events) names += (names.empty() ? "" : ",") + ev.name;
  return names;
}

inline void ExpectFields(const char* file, int line, const rocm_trace_stub::RecordedEvent& ev,
                         std::initializer_list<std::pair<const char*, uint64_t>> expected) {
  for (const auto& [name, value] : expected) {
    bool found = false;
    const uint64_t got = ev.GetU64(name, &found);
    if (!found || got != value) {
      Runner::Instance().RecordFailure(file, line,
                                       ev.name + "." + name + " = " +
                                           (found ? std::to_string(got) : "missing") +
                                           ", expected " + std::to_string(value));
    }
  }
}

}  // namespace copytracing_test

#define CT_TEST(name)                                                                              \
  static void ct_test_##name();                                                                    \
  static ::copytracing_test::AutoRegister ct_reg_##name(#name, ct_test_##name);                    \
  static void ct_test_##name()

#define CT_TEST_MAIN()                                                                             \
  int main(int argc, char** argv) {                                                                \
    return ::copytracing_test::Runner::Instance().RunAll(argc > 1 ? argv[1] : nullptr);            \
  }

#define CT_CHECK_BIN(a, b, op, fatal)                                                              \
  do {                                                                                             \
    const auto& ct_a_ = (a);                                                                       \
    const auto& ct_b_ = (b);                                                                       \
    if (!(ct_a_ op ct_b_)) {                                                                       \
      ::copytracing_test::Runner::Instance().RecordFailure(                                        \
          __FILE__, __LINE__, ::copytracing_test::FormatMismatch(#a, #op, #b, ct_a_, ct_b_));      \
      if (fatal) throw ::copytracing_test::AbortTest{};                                            \
    }                                                                                              \
  } while (0)

#define CT_CHECK_BOOL(cond, fatal)                                                                 \
  do {                                                                                             \
    if (!(cond)) {                                                                                 \
      ::copytracing_test::Runner::Instance().RecordFailure(__FILE__, __LINE__,                     \
                                                           "condition false: " #cond);             \
      if (fatal) throw ::copytracing_test::AbortTest{};                                            \
    }                                                                                              \
  } while (0)

#define EXPECT_TRUE(c) CT_CHECK_BOOL((c), false)
#define EXPECT_FALSE(c) CT_CHECK_BOOL(!(c), false)
#define ASSERT_TRUE(c) CT_CHECK_BOOL((c), true)
#define EXPECT_EQ(a, b) CT_CHECK_BIN((a), (b), ==, false)
#define EXPECT_NE(a, b) CT_CHECK_BIN((a), (b), !=, false)
#define EXPECT_LT(a, b) CT_CHECK_BIN((a), (b), <, false)
#define EXPECT_GE(a, b) CT_CHECK_BIN((a), (b), >=, false)
#define ASSERT_EQ(a, b) CT_CHECK_BIN((a), (b), ==, true)
#define ASSERT_NE(a, b) CT_CHECK_BIN((a), (b), !=, true)
#define ASSERT_GT(a, b) CT_CHECK_BIN((a), (b), >, true)
#define ASSERT_GE(a, b) CT_CHECK_BIN((a), (b), >=, true)
#define EXPECT_FIELDS(ev, ...)                                                                     \
  ::copytracing_test::ExpectFields(__FILE__, __LINE__, (ev), __VA_ARGS__)
