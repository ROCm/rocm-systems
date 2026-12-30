// Copyright Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// exit() while another thread is inside an API call. No GPU required: the call reads a FIFO in a
// fake sysfs tree, so it is still in progress when the static destructors run.

#include <fcntl.h>
#include <gtest/gtest.h>
#include <sys/stat.h>
#include <unistd.h>

#include <atomic>
#include <chrono>
#include <cstdlib>
#include <string>
#include <thread>

#include "amd_smi/amdsmi.h"
#include "test_fixture_utils.h"

namespace {

constexpr uint32_t kNode = 1;
constexpr uint32_t kCard = 0;
constexpr uint64_t kGpuId = 4711;

std::atomic<bool> g_call_finished{false};
std::atomic<int> g_fifo{-1};

// Registered before the first amdsmi_init(), so it runs after the destructors of everything the
// library builds on first use. The call in progress and a late amdsmi_shut_down() must still find
// that state intact.
void FinishTheCallAndShutDown() {
  close(g_fifo);
  for (int i = 0; i < 500 && !g_call_finished; ++i) {
    std::this_thread::sleep_for(std::chrono::milliseconds(10));
  }
  const bool shut_down = amdsmi_shut_down() == AMDSMI_STATUS_SUCCESS;
  _exit((g_call_finished ? 0 : 1) + (shut_down ? 0 : 2));
}

[[noreturn]] void ExitDuringACall() {
  std::atexit(FinishTheCallAndShutDown);

  // Never destroyed: the thread below outlives the static destructors.
  static auto& tree = *new FakeSysfsTree();
  WriteGpuNode(tree, kNode, kCard, kGpuId);
  static const auto& fifo = *new std::string(tree.root() + "/card0/device/max_link_width");
  if (mkfifo(fifo.c_str(), 0600) != 0) _exit(4);
  static auto& topology = *new FakeKfdTopology(tree);

  std::thread([] {
    amdsmi_pcie_info_t info;
    amdsmi_get_pcie_info(topology.handle(kNode), &info);
    g_call_finished = true;
  }).detach();
  // Opening for writing succeeds once the call has opened the file for reading.
  for (int i = 0; i < 1000 && g_fifo < 0; ++i) {
    g_fifo = open(fifo.c_str(), O_WRONLY | O_NONBLOCK | O_CLOEXEC);
    if (g_fifo < 0) std::this_thread::sleep_for(std::chrono::milliseconds(10));
  }
  if (g_fifo < 0) _exit(5);
  std::exit(6);
}

TEST(SystemUnit, ExitKeepsStateForACallOnAnotherThread) {
  SKIP_IF_FAKE_KFD_UNSUPPORTED();
  // Re-run this test alone in the child, so that amdsmi_init() first runs after the atexit() above.
  ::testing::GTEST_FLAG(death_test_style) = "threadsafe";
  EXPECT_EXIT(ExitDuringACall(), ::testing::ExitedWithCode(0), "");
}

}  // namespace
