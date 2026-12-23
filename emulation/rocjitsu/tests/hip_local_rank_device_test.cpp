// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#include <hip/hip_runtime.h>

#include <cstdlib>

#include <gtest/gtest.h>

// ROCR keeps process-lifetime runtime state allocated after hipDeviceReset().
extern "C" const char *__lsan_default_suppressions() { return "leak:libhsa-runtime64.so\n"; }

// Match the existing HIP tests: external HSA runtime synchronization is not instrumented.
extern "C" const char *__tsan_default_suppressions() {
  return "called_from_lib:libhsa-runtime64.so\n";
}

int main(int argc, char **argv) {
  ::testing::InitGoogleTest(&argc, argv);
  const int result = RUN_ALL_TESTS();
  (void)hipDeviceReset();
  return result;
}

namespace {

TEST(HipLocalRankDeviceTest, LocalRankNamesVisibleDevice) {
  const char *local_rank_env = std::getenv("LOCAL_RANK");
  ASSERT_NE(local_rank_env, nullptr);

  char *end = nullptr;
  const long local_rank = std::strtol(local_rank_env, &end, 10);
  ASSERT_NE(end, local_rank_env);
  ASSERT_EQ(*end, '\0');
  ASSERT_GE(local_rank, 0);

  int device_count = 0;
  ASSERT_EQ(hipGetDeviceCount(&device_count), hipSuccess);
  ASSERT_GT(device_count, 0);
  ASSERT_LT(local_rank, device_count);
  EXPECT_EQ(hipSetDevice(static_cast<int>(local_rank)), hipSuccess);
}

} // namespace
