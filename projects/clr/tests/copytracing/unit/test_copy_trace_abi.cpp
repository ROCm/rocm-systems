// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT
//
// Host-only unit tests for the real built-in copy tool (hip_copy_trace.cpp), compiled against the
// real hip_tools_copy.h and rocm/trace/trace.h with stub TraceLogging and tools-table headers.
// This file: the public record layout and values, and records the tool must not touch.

#include "hip_tools_copy_abi.h"
#include "test_harness.hpp"

#include <hip/amd_detail/hip_api_trace.hpp>
#include <rocm/trace/trace.h>

#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <vector>

// The rocm_hip provider, normally defined in hip_trace.cpp.
ROCM_TRACE_DEFINE_PROVIDER(rocm_hip, HIP);

using namespace copytracing_test;

CT_TEST(PublicHeaderAbiLayoutMatchesCAndCpp) {
  EXPECT_EQ(HIP_TOOLS_API_TABLE_STEP_VERSION, 2);
  EXPECT_EQ(HIP_TOOLS_COPY_SUBMIT, 0);
  EXPECT_EQ(HIP_TOOLS_COPY_COMPLETE, 1);
  EXPECT_EQ(HIP_TOOLS_COPY_ENGINE_SDMA, 1);
  EXPECT_EQ(HIP_TOOLS_COPY_ENGINE_ROCR_SELECTED, 2);
  EXPECT_EQ(HIP_TOOLS_COPY_ENGINE_COPY_KERNEL, 3);
  EXPECT_EQ(HIP_TOOLS_COPY_FLAG_ASYNC, 1u);
  EXPECT_EQ(HIP_TOOLS_COPY_FLAG_SHARED, 2u);
  EXPECT_EQ(HIP_TOOLS_COPY_FLAG_PARTIAL, 4u);
  EXPECT_EQ(ROCM_TRACE_KW_COPY_TIME, 0x10ULL);

  // C++ and strict C99 agree on every size and offset, and LP64 pins them to fixed values.
  HipToolsCopyAbiLayout c_layout{};
  hip_tools_copy_get_c_layout(&c_layout);
#define CHECK_ABI_FIELD(name, value, lp64)                                                         \
  EXPECT_EQ(c_layout.name, value);                                                                 \
  if constexpr (sizeof(void*) == 8 && sizeof(size_t) == 8) EXPECT_EQ(value, size_t{lp64});
  HIP_TOOLS_COPY_ABI_FIELDS(CHECK_ABI_FIELD)
#undef CHECK_ABI_FIELD
}

CT_TEST(NullRecordIsIgnored) {
  auto& stub = ResetStub(true, true);
  hip::trace::CopyTraceTool(nullptr);
  EXPECT_EQ(stub.SnapshotEvents().size(), 0u);
}

CT_TEST(ShortHeapBuffersAreNotReadOrWrittenPastDeclaredSize) {
  auto& stub = ResetStub(true, true);
  const hipToolsCopyEntry valid_entry = Entry(1, 0, 0, 1001, 0x1000, 0x2000, 4096);

  auto check_short_buffer = [&](size_t alloc_bytes, size_t declared_size, uint32_t phase) {
    ASSERT_GE(alloc_bytes, sizeof(size_t));
    // Allocate EXACTLY alloc_bytes on the heap so ASan puts a redzone immediately at alloc_bytes.
    auto* raw = static_cast<uint8_t*>(std::malloc(alloc_bytes));
    ASSERT_NE(raw, nullptr);
    std::memset(raw, 0xA5, alloc_bytes);

    // Populate prefix fields that fit inside alloc_bytes so a missing size check would proceed.
    hipToolsCopyRecord template_rec =
        Complete(HIP_TOOLS_COPY_ENGINE_SDMA, 77ULL, 0x12345678ULL, 0, 100000ULL, 200000ULL);
    template_rec.phase = phase;
    template_rec.size = declared_size;
    template_rec.entry_count = 1;
    template_rec.entries = &valid_entry;
    std::memcpy(raw, &template_rec, alloc_bytes);

    const std::vector<uint8_t> before(raw, raw + alloc_bytes);
    hip::trace::CopyTraceTool(reinterpret_cast<hipToolsCopyRecord*>(raw));
    EXPECT_EQ(std::memcmp(raw, before.data(), alloc_bytes), 0);
    EXPECT_EQ(stub.SnapshotEvents().size(), 0u);
    std::free(raw);
  };

  // 1) Only the `size` field is allocated (size == 0 and size == sizeof(size_t)).
  check_short_buffer(sizeof(size_t), 0u, HIP_TOOLS_COPY_SUBMIT);
  check_short_buffer(sizeof(size_t), sizeof(size_t), HIP_TOOLS_COPY_SUBMIT);
  check_short_buffer(sizeof(size_t), sizeof(size_t), HIP_TOOLS_COPY_COMPLETE);
  // 2) Prefix up to `tool_data` (tool_data itself is NOT allocated -> OOB under ASan if touched).
  const size_t without_tool_data = offsetof(hipToolsCopyRecord, tool_data);
  check_short_buffer(without_tool_data, without_tool_data, HIP_TOOLS_COPY_SUBMIT);
  check_short_buffer(without_tool_data, without_tool_data, HIP_TOOLS_COPY_COMPLETE);
  // 3) One byte shy of full hipToolsCopyRecord.
  const size_t one_byte_short = sizeof(hipToolsCopyRecord) - 1u;
  check_short_buffer(one_byte_short, one_byte_short, HIP_TOOLS_COPY_SUBMIT);
  check_short_buffer(one_byte_short, one_byte_short, HIP_TOOLS_COPY_COMPLETE);
}

CT_TEST_MAIN()
