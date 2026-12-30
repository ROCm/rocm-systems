// Copyright Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// amdsmi_get_link_topology_nearest() skips every device it cannot query, so a NULL or unknown
// processor handle used to return SUCCESS with a count of 0, the same as "no nearest GPU".
// Rejecting the handle needs no GPU, only an initialized library.

#include <gtest/gtest.h>

#include <cstdint>

#include "amd_smi/amdsmi.h"

namespace {

constexpr uint32_t kUnsetCount = 0xABCDu;

class ScopedAmdSmiInit {
 public:
  ScopedAmdSmiInit() { status_ = amdsmi_init(AMDSMI_INIT_AMD_GPUS); }
  ~ScopedAmdSmiInit() {
    if (status_ == AMDSMI_STATUS_SUCCESS) amdsmi_shut_down();
  }
  amdsmi_status_t status() const { return status_; }

 private:
  amdsmi_status_t status_;
};

// Driverless runners (e.g. the ASAN CI container) cannot init; any other init failure is still
// a test failure.
#define REQUIRE_AMDSMI_INIT(init)                             \
  do {                                                        \
    if ((init).status() == AMDSMI_STATUS_DRIVER_NOT_LOADED) { \
      GTEST_SKIP() << "amdgpu driver not loaded";             \
    }                                                         \
    ASSERT_EQ((init).status(), AMDSMI_STATUS_SUCCESS);        \
  } while (0)

}  // namespace

TEST(GpuUnit, GetLinkTopologyNearestNullHandleIsInval) {
  ScopedAmdSmiInit init;
  REQUIRE_AMDSMI_INIT(init);

  for (auto type : {AMDSMI_LINK_TYPE_INTERNAL, AMDSMI_LINK_TYPE_PCIE, AMDSMI_LINK_TYPE_XGMI}) {
    amdsmi_topology_nearest_t info = {};
    info.count = kUnsetCount;
    EXPECT_EQ(amdsmi_get_link_topology_nearest(nullptr, type, &info), AMDSMI_STATUS_INVAL)
        << "link type " << type;
    EXPECT_EQ(info.count, kUnsetCount) << "a rejected call must leave the result alone";
  }
}

TEST(GpuUnit, GetLinkTopologyNearestUnknownHandleIsNotFound) {
  ScopedAmdSmiInit init;
  REQUIRE_AMDSMI_INIT(init);

  auto garbage = reinterpret_cast<amdsmi_processor_handle>(static_cast<uintptr_t>(0xdeadbeef1000));
  amdsmi_topology_nearest_t info = {};
  info.count = kUnsetCount;
  EXPECT_EQ(amdsmi_get_link_topology_nearest(garbage, AMDSMI_LINK_TYPE_PCIE, &info),
            AMDSMI_STATUS_NOT_FOUND);
  EXPECT_EQ(info.count, kUnsetCount) << "a rejected call must leave the result alone";
}
