// Copyright Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// Unit tests for the sock_count check in amdsmi_get_cpu_cores_per_socket() (amd_smi.cc), which
// must equal the CPU socket count from amdsmi_get_cpu_socket_count(). Both read the CPU topology
// from sysfs, so no GPU is involved. Skips if the host reports no CPU sockets.

#include <gtest/gtest.h>

#include <cstdint>
#include <limits>
#include <string>
#include <vector>

#include "amd_smi/amdsmi.h"

#ifdef ENABLE_ESMI_LIB

namespace {

constexpr uint32_t kUnwritten = 0xDEADBEEF;

TEST(SystemUnit, CpuCoresPerSocketWithSocketCountSucceeds) {
  uint32_t num_sockets = 0;
  ASSERT_EQ(amdsmi_get_cpu_socket_count(&num_sockets), AMDSMI_STATUS_SUCCESS);
  if (num_sockets == 0) GTEST_SKIP() << "host reports no CPU sockets";

  amdsmi_sock_info_t info = {kUnwritten, kUnwritten};
  ASSERT_EQ(amdsmi_get_cpu_cores_per_socket(num_sockets, &info), AMDSMI_STATUS_SUCCESS);
  EXPECT_NE(info.cores_per_socket, kUnwritten);
  EXPECT_GT(info.cores_per_socket, 0u);
}

TEST(SystemUnit, CpuCoresPerSocketOtherThanSocketCountIsInval) {
  uint32_t num_sockets = 0;
  ASSERT_EQ(amdsmi_get_cpu_socket_count(&num_sockets), AMDSMI_STATUS_SUCCESS);
  if (num_sockets == 0) GTEST_SKIP() << "host reports no CPU sockets";

  std::vector<uint32_t> bad_counts = {0, num_sockets + 1, std::numeric_limits<uint32_t>::max()};
  if (num_sockets > 1) bad_counts.push_back(num_sockets - 1);

  for (const uint32_t sock_count : bad_counts) {
    SCOPED_TRACE("sock_count=" + std::to_string(sock_count));
    amdsmi_sock_info_t info = {kUnwritten, kUnwritten};
    EXPECT_EQ(amdsmi_get_cpu_cores_per_socket(sock_count, &info), AMDSMI_STATUS_INVAL);
    EXPECT_EQ(info.socket_id, kUnwritten);
    EXPECT_EQ(info.cores_per_socket, kUnwritten);
  }
}

}  // namespace

#endif  // ENABLE_ESMI_LIB
