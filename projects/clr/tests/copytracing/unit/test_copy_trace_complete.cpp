// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT
//
// COMPLETE handling of the real built-in copy tool (hip_copy_trace.cpp): CLOCK_BOOTTIME to
// CLOCK_MONOTONIC conversion, 0/0 for no data or unconvertible times, batch units, and records
// larger than the tool knows.

#include "test_harness.hpp"

#include <rocm/trace/trace.h>

#include <atomic>
#include <cerrno>
#include <cstdint>
#include <ctime>
#include <dlfcn.h>

using namespace copytracing_test;

namespace {

// Deterministic clock_gettime interposer; when disabled, calls pass through to libc.
struct FakeClockState {
  std::atomic<bool> enabled{false};
  std::atomic<uint64_t> boottime_ns{0};
  std::atomic<uint64_t> monotonic_ns{0};
  std::atomic<bool> fail_boottime{false};
  std::atomic<bool> fail_monotonic{false};
  std::atomic<uint32_t> hits{0};
};
FakeClockState g_fake_clock;

using ClockGettimeFn = int (*)(clockid_t, struct timespec*);
ClockGettimeFn RealClockGettime() {
  static ClockGettimeFn fn = reinterpret_cast<ClockGettimeFn>(dlsym(RTLD_NEXT, "clock_gettime"));
  return fn;
}

struct ScopedFakeClock {
  ScopedFakeClock(uint64_t boottime_ns, uint64_t monotonic_ns, bool fail_boot = false,
                  bool fail_mono = false) {
    g_fake_clock.boottime_ns = boottime_ns;
    g_fake_clock.monotonic_ns = monotonic_ns;
    g_fake_clock.fail_boottime = fail_boot;
    g_fake_clock.fail_monotonic = fail_mono;
    g_fake_clock.hits = 0;
    g_fake_clock.enabled = true;
  }
  ~ScopedFakeClock() {
    g_fake_clock.enabled = false;
    g_fake_clock.fail_boottime = false;
    g_fake_clock.fail_monotonic = false;
  }
};

uint64_t ReadRealClockNs(clockid_t clk) {
  struct timespec ts {};
  auto* fn = RealClockGettime();
  if (fn != nullptr && fn(clk, &ts) == 0) {
    return static_cast<uint64_t>(ts.tv_sec) * 1000000000ULL + static_cast<uint64_t>(ts.tv_nsec);
  }
  return 0;
}

// Runs a COMPLETE through the tool
void RunComplete(uint32_t engine, uint64_t tool_data, uint64_t signal, uint32_t flags,
                 uint64_t start, uint64_t end) {
  hipToolsCopyRecord rec = Complete(engine, tool_data, signal, flags, start, end);
  hip::trace::CopyTraceTool(&rec);
}

uint64_t RequiredField(const rocm_trace_stub::RecordedEvent& ev, const char* name) {
  bool found = false;
  const uint64_t value = ev.GetU64(name, &found);
  EXPECT_TRUE(found);
  return value;
}

void ExpectAllZeroTimes(const std::vector<rocm_trace_stub::RecordedEvent>& events) {
  for (const auto& ev : events) EXPECT_FIELDS(ev, {{"start_ns", 0}, {"end_ns", 0}});
}

}  // namespace

extern "C" int clock_gettime(clockid_t clk_id, struct timespec* tp) {
  if (g_fake_clock.enabled && (clk_id == CLOCK_BOOTTIME || clk_id == CLOCK_MONOTONIC)) {
    const bool boot = clk_id == CLOCK_BOOTTIME;
    g_fake_clock.hits.fetch_add(1);
    if (boot ? g_fake_clock.fail_boottime : g_fake_clock.fail_monotonic) {
      errno = EINVAL;
      return -1;
    }
    const uint64_t ns = boot ? g_fake_clock.boottime_ns : g_fake_clock.monotonic_ns;
    tp->tv_sec = static_cast<time_t>(ns / 1000000000ULL);
    tp->tv_nsec = static_cast<long>(ns % 1000000000ULL);
    return 0;
  }
  auto* fn = RealClockGettime();
  return fn != nullptr ? fn(clk_id, tp) : -1;
}

CT_TEST(LargerRecordWithTrailingBytesWorksAndPreservesTail) {
  auto& stub = ResetStub(true, true);
  struct ExtendedCopyRecord {
    hipToolsCopyRecord base;
    uint64_t future_field_0;
    uint64_t future_field_1;
  };
  constexpr uint64_t kTail0 = 0xDEADBEEFCAFEBABEULL;
  constexpr uint64_t kTail1 = 0x0123456789ABCDEFULL;
  const hipToolsCopyEntry entry = Entry(1, 0, 0, 4001, 0x1000, 0x2000, 8192);

  ExtendedCopyRecord ext{};
  ext.base =
      Submit(HIP_TOOLS_COPY_ENGINE_SDMA, &entry, 1, 0x55AAULL, HIP_TOOLS_COPY_FLAG_ASYNC, 4001);
  ext.base.size = sizeof(ExtendedCopyRecord);
  ext.future_field_0 = kTail0;
  ext.future_field_1 = kTail1;
  hip::trace::CopyTraceTool(&ext.base);
  ASSERT_NE(ext.base.tool_data, 0ULL);
  EXPECT_EQ(ext.future_field_0, kTail0);
  EXPECT_EQ(ext.future_field_1, kTail1);

  ScopedFakeClock fake_clock(500000000ULL, 400000000ULL);
  ext.base.phase = HIP_TOOLS_COPY_COMPLETE;
  ext.base.start = 500001000ULL;
  ext.base.end = 500009000ULL;
  hip::trace::CopyTraceTool(&ext.base);
  EXPECT_EQ(ext.future_field_0, kTail0);
  EXPECT_EQ(ext.future_field_1, kTail1);

  const auto events = stub.SnapshotEvents();
  ASSERT_EQ(Names(events), "sdma_copy_submit,sdma_copy_complete");
  EXPECT_FIELDS(events[0], {{"copy_id", ext.base.tool_data}});
  EXPECT_FIELDS(events[1],
                {{"copy_id", ext.base.tool_data}, {"start_ns", 400001000}, {"end_ns", 400009000}});
}

CT_TEST(CompleteConvertsBoottimeToMonotonicDeterministicOffset) {
  auto& stub = ResetStub(false, false);
  // Inject a large positive (BOOTTIME - MONOTONIC) offset = +200s so sign bugs are caught.
  constexpr uint64_t kFakeMono = 300000000000ULL;
  constexpr uint64_t kOffset = 200000000000ULL;
  constexpr uint64_t kFakeBoot = kFakeMono + kOffset;
  ScopedFakeClock fake_clock(kFakeBoot, kFakeMono);
  constexpr uint64_t kStartBoot = kFakeBoot - 5000000ULL;
  constexpr uint64_t kEndBoot = kFakeBoot - 1250000ULL;

  // SDMA and ROCR_SELECTED map to sdma_copy_complete, COPY_KERNEL to blit_copy_complete
  RunComplete(HIP_TOOLS_COPY_ENGINE_SDMA, 42, 0x55556666ULL, HIP_TOOLS_COPY_FLAG_PARTIAL,
              kStartBoot, kEndBoot);
  RunComplete(HIP_TOOLS_COPY_ENGINE_ROCR_SELECTED, 43, 0x77778888ULL, HIP_TOOLS_COPY_FLAG_SHARED,
              kStartBoot, kEndBoot);
  RunComplete(HIP_TOOLS_COPY_ENGINE_COPY_KERNEL, 44, 0x9999AAAAULL, HIP_TOOLS_COPY_FLAG_SHARED,
              kStartBoot, kEndBoot);

  const auto events = stub.SnapshotEvents();
  ASSERT_EQ(Names(events), "sdma_copy_complete,sdma_copy_complete,blit_copy_complete");
  const uint32_t hits = g_fake_clock.hits;
  EXPECT_GE(hits, 6u);
  for (const auto& ev : events) {
    EXPECT_EQ(ev.provider, "rocm_hip");
    EXPECT_EQ(ev.level, static_cast<uint8_t>(ROCM_TRACE_LEVEL_INFORMATION));
    EXPECT_EQ(ev.keyword, ROCM_TRACE_KW_COPY_TIME);
    const uint64_t start_ns = RequiredField(ev, "start_ns");
    EXPECT_EQ(RequiredField(ev, "end_ns") - start_ns, kEndBoot - kStartBoot);
    if (hits >= 2u) {
      EXPECT_FIELDS(ev, {{"start_ns", kStartBoot - kOffset}, {"end_ns", kEndBoot - kOffset}});
    }
  }
  EXPECT_FIELDS(events[0],
                {{"copy_id", 42}, {"signal", 0x55556666}, {"flags", HIP_TOOLS_COPY_FLAG_PARTIAL}});
  EXPECT_FIELDS(events[1], {{"copy_id", 43}, {"flags", HIP_TOOLS_COPY_FLAG_SHARED}});
  EXPECT_FIELDS(events[2], {{"copy_id", 44}, {"signal", 0x9999AAAA}});
}

CT_TEST(CompleteConvertsBoottimeToMonotonicRealClock) {
  auto& stub = ResetStub(false, false);
  const uint64_t boot_before = ReadRealClockNs(CLOCK_BOOTTIME);
  const uint64_t mono_before = ReadRealClockNs(CLOCK_MONOTONIC);
  ASSERT_GT(boot_before, 10000000ULL);
  const int64_t expected_offset =
      static_cast<int64_t>(boot_before) - static_cast<int64_t>(mono_before);
  const uint64_t start_boot = boot_before - 4000000ULL;
  const uint64_t end_boot = boot_before - 1000000ULL;
  RunComplete(HIP_TOOLS_COPY_ENGINE_SDMA, 99, 0x11223344ULL, 0, start_boot, end_boot);

  const auto events = stub.SnapshotEvents();
  ASSERT_EQ(events.size(), 1u);
  const uint64_t start_ns = RequiredField(events[0], "start_ns");
  EXPECT_EQ(RequiredField(events[0], "end_ns") - start_ns, end_boot - start_boot);
  const int64_t drift =
      static_cast<int64_t>(start_boot) - static_cast<int64_t>(start_ns) - expected_offset;
  // Allow generous 50 ms tolerance for scheduling jitter between two syscalls.
  EXPECT_LT(drift < 0 ? -drift : drift, 50000000LL);
}

CT_TEST(CompleteOffsetExceedingTimestampsReportsZeroZero) {
  auto& stub = ResetStub(false, false);
  // BOOTTIME - MONOTONIC = +400s. Any start or end < 400s must report 0/0, never wrap.
  ScopedFakeClock fake_clock(500000000000ULL, 100000000000ULL);
  for (uint32_t engine : {HIP_TOOLS_COPY_ENGINE_SDMA, HIP_TOOLS_COPY_ENGINE_COPY_KERNEL}) {
    RunComplete(engine, 600 + engine, 0x6000 + engine, 0, 100000000000ULL, 200000000000ULL);
  }
  // Straddling: start < offset <= end (must not wrap start or emit start_ns > end_ns).
  RunComplete(HIP_TOOLS_COPY_ENGINE_SDMA, 610, 0x6010, 0, 399000000000ULL, 401000000000ULL);

  const auto events = stub.SnapshotEvents();
  ASSERT_EQ(events.size(), 3u);
  ExpectAllZeroTimes(events);
}

CT_TEST(CompleteClockQueryFailureReportsZeroZero) {
  auto& stub = ResetStub(false, false);
  // CLOCK_BOOTTIME, CLOCK_MONOTONIC, then both fail: 0/0, never untranslated BOOTTIME times
  const bool fail_boot[] = {true, false, true};
  const bool fail_mono[] = {false, true, true};
  const uint32_t engines[] = {HIP_TOOLS_COPY_ENGINE_SDMA, HIP_TOOLS_COPY_ENGINE_COPY_KERNEL,
                              HIP_TOOLS_COPY_ENGINE_SDMA};
  for (uint32_t i = 0; i < 3; ++i) {
    ScopedFakeClock fake_clock(500000000000ULL, 100000000000ULL, fail_boot[i], fail_mono[i]);
    RunComplete(engines[i], 620 + i, 0x6200 + i, 0, 500001000000ULL, 500002000000ULL);
  }

  const auto events = stub.SnapshotEvents();
  ASSERT_EQ(Names(events), "sdma_copy_complete,blit_copy_complete,sdma_copy_complete");
  ExpectAllZeroTimes(events);
}

CT_TEST(CompleteZeroZeroStaysZeroZero) {
  auto& stub = ResetStub(false, false);
  // Even with a large fake BOOTTIME - MONOTONIC offset, 0/0 must NOT underflow.
  ScopedFakeClock fake_clock(900000000000ULL, 100000000000ULL);
  for (uint32_t engine : {HIP_TOOLS_COPY_ENGINE_SDMA, HIP_TOOLS_COPY_ENGINE_COPY_KERNEL}) {
    RunComplete(engine, 700 + engine, 0xBEEF0000 + engine, HIP_TOOLS_COPY_FLAG_PARTIAL, 0, 0);
  }
  // Boundary: nonzero start with end == 0 is treated as no data (0/0).
  RunComplete(HIP_TOOLS_COPY_ENGINE_SDMA, 799, 0xBEEF0099, 0, 12345678ULL, 0);

  const auto events = stub.SnapshotEvents();
  ASSERT_EQ(Names(events), "sdma_copy_complete,blit_copy_complete,sdma_copy_complete");
  ExpectAllZeroTimes(events);
  EXPECT_FIELDS(events[0], {{"copy_id", 701}});
  EXPECT_FIELDS(events[1], {{"copy_id", 703}});
  EXPECT_FIELDS(events[2], {{"copy_id", 799}});
}

CT_TEST(CompleteJitterBootLessThanMonoDoesNotUnderflow) {
  auto& stub = ResetStub(false, false);
  // CLOCK_MONOTONIC, sampled after CLOCK_BOOTTIME, reads higher: the offset clamps to 0.
  ScopedFakeClock fake_clock(300000000000ULL, 300000005000ULL);
  RunComplete(HIP_TOOLS_COPY_ENGINE_SDMA, 810, 0x1234, 0, 299000000000ULL, 299001000000ULL);

  const auto events = stub.SnapshotEvents();
  ASSERT_EQ(events.size(), 1u);
  EXPECT_FIELDS(events[0], {{"start_ns", 299000000000ULL}, {"end_ns", 299001000000ULL}});
}

CT_TEST(BatchUnitEmitsNSubmitsAndOneComplete) {
  auto& stub = ResetStub(true, true);
  // 4-entry SDMA batch unit
  const hipToolsCopyEntry sdma_entries[4] = {
      Entry(1, 0, 0, 100, 0x1000, 0x5000, 1024), Entry(1, 0, 0, 100, 0x2000, 0x6000, 2048),
      Entry(2, 0, 100, 0, 0x7000, 0x3000, 4096), Entry(4, 0, 100, 101, 0x8000, 0x9000, 8192)};
  hipToolsCopyRecord sdma_sub = Submit(HIP_TOOLS_COPY_ENGINE_ROCR_SELECTED, sdma_entries, 4,
                                       0xD00D0001ULL, HIP_TOOLS_COPY_FLAG_ASYNC, 100);
  hip::trace::CopyTraceTool(&sdma_sub);
  ASSERT_NE(sdma_sub.tool_data, 0ULL);
  ScopedFakeClock fake_clock(10000000ULL, 10000000ULL);
  RunComplete(HIP_TOOLS_COPY_ENGINE_ROCR_SELECTED, sdma_sub.tool_data, sdma_sub.signal,
              HIP_TOOLS_COPY_FLAG_SHARED, 10000000ULL, 10050000ULL);

  const auto events = stub.SnapshotEvents();
  ASSERT_EQ(Names(events),
            "sdma_copy_submit,sdma_copy_submit,sdma_copy_submit,sdma_copy_submit,"
            "sdma_copy_complete");
  for (uint32_t i = 0; i < 4; ++i) {
    const hipToolsCopyEntry& e = sdma_entries[i];
    EXPECT_FIELDS(events[i], {{"copy_id", sdma_sub.tool_data},
                              {"op_index", i},
                              {"op_count", 4},
                              {"direction", e.direction},
                              {"bytes", e.bytes},
                              {"src", reinterpret_cast<uintptr_t>(e.src)},
                              {"dst", reinterpret_cast<uintptr_t>(e.dst)},
                              {"src_gpu", e.src_gpu},
                              {"dst_gpu", e.dst_gpu}});
  }
  EXPECT_FIELDS(events[4],
                {{"copy_id", sdma_sub.tool_data}, {"flags", HIP_TOOLS_COPY_FLAG_SHARED}});

  // 3-entry BLIT shader-batch chunk
  stub.ClearEvents();
  const hipToolsCopyEntry blit_entries[3] = {Entry(3, 0, 100, 100, 0xA100, 0xB100, 512),
                                             Entry(3, 0, 100, 100, 0xA200, 0xB200, 1024),
                                             Entry(3, 0, 100, 100, 0xA300, 0xB300, 2048)};
  hipToolsCopyRecord blit_sub =
      Submit(HIP_TOOLS_COPY_ENGINE_COPY_KERNEL, blit_entries, 3, 0, 0, 100);
  blit_sub.ring_va = 0x88000000ULL;
  blit_sub.position = 77ULL;
  hip::trace::CopyTraceTool(&blit_sub);
  ASSERT_NE(blit_sub.tool_data, 0ULL);
  RunComplete(HIP_TOOLS_COPY_ENGINE_COPY_KERNEL, blit_sub.tool_data, 0xD00D0002ULL,
              HIP_TOOLS_COPY_FLAG_SHARED, 20000000ULL, 20090000ULL);

  const auto blit_events = stub.SnapshotEvents();
  ASSERT_EQ(Names(blit_events),
            "blit_copy_submit,blit_copy_submit,blit_copy_submit,blit_copy_complete");
  for (uint32_t i = 0; i < 3; ++i) {
    EXPECT_FIELDS(blit_events[i], {{"copy_id", blit_sub.tool_data},
                                   {"op_index", i},
                                   {"op_count", 3},
                                   {"bytes", blit_entries[i].bytes},
                                   {"ring_va", 0x88000000},
                                   {"position", 77}});
  }
  EXPECT_FIELDS(blit_events[3],
                {{"copy_id", blit_sub.tool_data}, {"flags", HIP_TOOLS_COPY_FLAG_SHARED}});
}
