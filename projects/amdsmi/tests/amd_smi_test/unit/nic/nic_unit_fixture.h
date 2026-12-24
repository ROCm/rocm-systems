// Copyright Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// Shared gtest fixture for every unit/nic/*.cc file: the amdsmi-test-conventions
// hook requires one suite name (NicUnit) per component/tier, and gtest requires
// every test in a suite to share one fixture *type* (not just the same name
// used in different translation units). This header is the single definition
// both files include.

#pragma once

#include <gtest/gtest.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>

#include "amd_smi/impl/amd_smi_nic_testing.h"

// Positions in amd::smi::nic_info_getters_t, in declaration order.
constexpr size_t kBus = 0;
constexpr size_t kDriver = 1;
constexpr size_t kAsic = 2;
constexpr size_t kNuma = 3;
constexpr size_t kPort = 4;
constexpr size_t kRdma = 5;
constexpr size_t kKind = 6;
constexpr size_t kCapability = 7;
constexpr size_t kRdmaMtu = 8;
constexpr size_t kCreateContext = 9;
constexpr size_t kRdmaPortStatsCount = 10;
constexpr size_t kRdmaPortStatsList = 11;
constexpr size_t kGetterCount = 12;
static_assert(sizeof(amd::smi::nic_info_getters_t) == kGetterCount * sizeof(void (*)()),
              "a getter was added or removed: update the positions above");
constexpr bool IsGetterAt(size_t offset, size_t position) {
  return offset == position * sizeof(void (*)());
}
static_assert(IsGetterAt(offsetof(amd::smi::nic_info_getters_t, bus), kBus), "kBus");
static_assert(IsGetterAt(offsetof(amd::smi::nic_info_getters_t, driver), kDriver), "kDriver");
static_assert(IsGetterAt(offsetof(amd::smi::nic_info_getters_t, asic), kAsic), "kAsic");
static_assert(IsGetterAt(offsetof(amd::smi::nic_info_getters_t, numa), kNuma), "kNuma");
static_assert(IsGetterAt(offsetof(amd::smi::nic_info_getters_t, port), kPort), "kPort");
static_assert(IsGetterAt(offsetof(amd::smi::nic_info_getters_t, rdma), kRdma), "kRdma");
static_assert(IsGetterAt(offsetof(amd::smi::nic_info_getters_t, kind), kKind), "kKind");
static_assert(IsGetterAt(offsetof(amd::smi::nic_info_getters_t, capability), kCapability),
              "kCapability");
static_assert(IsGetterAt(offsetof(amd::smi::nic_info_getters_t, rdma_mtu), kRdmaMtu), "kRdmaMtu");
static_assert(IsGetterAt(offsetof(amd::smi::nic_info_getters_t, create_context), kCreateContext),
              "kCreateContext");
static_assert(IsGetterAt(offsetof(amd::smi::nic_info_getters_t, rdma_port_stats_count),
                         kRdmaPortStatsCount),
              "kRdmaPortStatsCount");
static_assert(IsGetterAt(offsetof(amd::smi::nic_info_getters_t, rdma_port_stats_list),
                         kRdmaPortStatsList),
              "kRdmaPortStatsList");

// inline (not anonymous-namespace): NicUnit's SetUp/Populate are defined in
// this header and included by multiple .cc files, so the linker folds their
// duplicate inline definitions into one. An anonymous-namespace g_status would
// give every TU its own copy, and whichever TU's fold survives would read a
// copy other TUs' tests never wrote to. inline gives it one true address
// everywhere, matching the single class definition that touches it.
inline std::array<smi_nic_status_t, kGetterCount> g_status;

// The MTU the RDMA getters report for a port whose MTU is unknown.
constexpr uint16_t kUnknownMtu = UINT16_MAX;

// A byte unique to each getter position, so a swapped reinterpret_cast
// destination surfaces as the wrong byte instead of an indistinguishable zero.
constexpr unsigned char FillByte(size_t index) { return static_cast<unsigned char>(0xA0 + index); }

template <size_t Index, typename Info>
smi_nic_status_t Stub(smi_nic_ctx_t, uint64_t, Info* info) {
  std::memset(info, FillByte(Index), sizeof(*info));
  return g_status[Index];
}

// The MTU fill leaves the RDMA info alone unless a test installs its own.
inline smi_nic_status_t NoMtuStub(smi_nic_ctx_t, uint64_t, smi_nic_rdma_devices_info_t*) {
  return g_status[kRdmaMtu];
}

// The RDMA port statistics answer no counters unless a test installs its own.
inline smi_nic_status_t RdmaPortStatsCountStub(smi_nic_ctx_t, uint64_t, uint32_t, uint32_t* count) {
  *count = 0;
  return g_status[kRdmaPortStatsCount];
}

inline smi_nic_status_t RdmaPortStatsListStub(smi_nic_ctx_t, uint64_t, uint32_t,
                                              smi_nic_stat_info_t* stats) {
  stats->count = 0;
  return g_status[kRdmaPortStatsList];
}

// The RDMA stub fills like the rest rather than writing nothing: a non-zero fill
// is what the real getter leaves behind when it takes its ports.empty() early
// return without its own `*info = {}`, so the zeroing the tolerated path is
// asserted to perform still has to come from production.
inline const amd::smi::nic_info_getters_t kStubGetters = {
    Stub<kBus, smi_nic_bus_info_t>,
    Stub<kDriver, smi_nic_driver_info_t>,
    Stub<kAsic, smi_nic_asic_info_t>,
    Stub<kNuma, smi_nic_numa_info_t>,
    Stub<kPort, smi_nic_port_info_t>,
    Stub<kRdma, smi_nic_rdma_devices_info_t>,
    Stub<kKind, uint8_t>,
    Stub<kCapability, uint32_t>,
    NoMtuStub,
    smi_nic_create_context,
    RdmaPortStatsCountStub,
    RdmaPortStatsListStub,
};

class NicUnit : public ::testing::Test {
 protected:
  void SetUp() override {
    g_status.fill(SMI_NIC_STATUS_SUCCESS);
    amd::smi::nic_set_info_getters_for_testing(&kStubGetters);
  }

  // Restores the production getters however a test exits.
  void TearDown() override { amd::smi::nic_set_info_getters_for_testing(nullptr); }

  amdsmi_status_t Populate() {
    smi_nic_ctx_t ctx = nullptr;
    info_ = {};
    std::memset(&info_.rdma_dev, 0xFF, sizeof(info_.rdma_dev));
    return amd::smi::populate_amd_ainic_device(ctx, 0x1000, info_);
  }

  amd::smi::AMDSmiAINICDevice::AINICInfo info_ = {};
};
