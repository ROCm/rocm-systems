// Copyright Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// exit() destroys static objects while the process's other threads keep running.

#include <gtest/gtest.h>
#include <unistd.h>

#include <atomic>
#include <chrono>
#include <cstdlib>
#include <thread>

#include "include/amd_cuid.h"

namespace {

std::atomic<bool> armed{false};
std::atomic<int> calls{0};
std::atomic<int> wrong{0};

// Runs after the library's static destructors, being registered before its
// static initializers. The other threads get 40 more calls, then the process
// ends here: 0 when all of them answered.
void calls_after_static_destructors() {
  if (!armed) return;
  const int before = calls;
  const auto end = std::chrono::steady_clock::now() + std::chrono::seconds(20);
  while (calls < before + 40) {
    if (std::chrono::steady_clock::now() > end) _exit(3);
    std::this_thread::sleep_for(std::chrono::milliseconds(1));
  }
  _exit(wrong == 0 ? 0 : 2);
}

__attribute__((constructor(101))) void register_exit_handler() {
  std::atexit(calls_after_static_destructors);
}

void exit_during_calls() {
  uint32_t expected = 0;
  const auto answer = amdcuid_get_all_handles(nullptr, &expected);
  for (int t = 0; t < 4; ++t)
    std::thread([=] {
      while (true) {
        uint32_t count = 0;
        if (amdcuid_get_all_handles(nullptr, &count) != answer || count != expected) ++wrong;
        ++calls;
      }
    }).detach();
  while (calls < 4) std::this_thread::yield();
  armed = true;
  std::exit(0);
}

}  // namespace

TEST(cuidtstUnprivileged, ExitDuringCallsIsClean) {
  // The lifecycle harness also runs this as a user who may not enter the build
  // directory, where gtest starts the new process.
  if (access("/sys/.cuid-path-fixture", F_OK) == 0) GTEST_SKIP() << "under the lifecycle harness";
  ::testing::GTEST_FLAG(death_test_style) = "threadsafe";
  EXPECT_EXIT(exit_during_calls(), ::testing::ExitedWithCode(0), "");
}
