/*************************************************************************
 * Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
 *
 * See LICENSE.txt for license information
 ************************************************************************/

#include <gtest/gtest.h>
#include <map>

#include "IbVerbsWorld.h"
#include "ScopedDir.h"
#include "../../../common/ProcessIsolatedTestRunner.hpp"
#include "net_ib_multiseg/common_mseg.h"

// Discovery needs a port GID but does not open a data connection in this test.
ncclResult_t IbMsegGidInfoQuery(ibv_context*, uint8_t, ibv_port_attr* port, IbMsegGidInfo* info) {
  info->link_layer = port->link_layer;
  return ncclSuccess;
}

int64_t IbMsegArThreshold = 8192;

namespace {
// Async event handling needs a live verbs context. The fake HCAs only implement discovery.
void* IgnoreAsyncEvents(void*) { return nullptr; }
}  // namespace

#define IbMsegAsyncThreadMain IgnoreAsyncEvents
#include NET_IB_MSEG_INIT_CC_PATH
#undef IbMsegAsyncThreadMain

TEST(NetIbMsegInit, SharedSystemGuidPublishesEachHfiAdapterGuid) {
  RUN_ISOLATED_TEST("IbMsegSharedSystemGuid", []() {
    ScopedDir sysfs("rccl-ib-mseg-hfi");
    IbVerbsWorld world;
    for (int i = 0; i < 2; ++i) {
      const std::string name = "test_hfi_" + std::to_string(i);
      FakeHca& hca = world.AddHca(name.c_str());
      hca.attr.sys_image_guid = 0xabc;
      hca.attr.node_guid = 0x100 + i;
      hca.ports[0] = IbVerbsWorld::ActivePort(IBV_LINK_LAYER_INFINIBAND);
      const auto path = std::filesystem::path(sysfs.path()) / name;
      ASSERT_LT(path.string().size(), sizeof(hca.device.ibdev_path));
      std::strcpy(hca.device.ibdev_path, path.c_str());
      std::filesystem::create_directories(path / "device");
      std::filesystem::create_symlink("/sys/bus/pci/drivers/hfi1", path / "device/driver");
    }

    ASSERT_EQ(IbMsegInitDevices(nullptr, nullptr), ncclSuccess);
    ASSERT_EQ(IbMsegNDevs, 2);
    std::map<std::string, uint64_t> guids;
    for (int d = 0; d < IbMsegNDevs; ++d) guids[IbMsegDevs[d].devName] = IbMsegDevs[d].guid;
    EXPECT_EQ(guids.at("test_hfi_0"), 0x100u);
    EXPECT_EQ(guids.at("test_hfi_1"), 0x101u);
  });
}
