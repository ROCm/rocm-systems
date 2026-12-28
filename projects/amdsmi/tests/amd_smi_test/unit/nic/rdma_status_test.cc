// Copyright Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// RDMA info is optional: a tolerated status keeps the NIC with a zeroed
// rdma_dev. Driver/port info is optional too, tolerating NO_DATA alone with no
// zeroing guarantee. Every other failure on any of the five required getters
// drops the NIC. Driven through the test seam, so each getter's status is set
// independently and no NIC hardware is needed.
//
// The public getters are reached through an AI-NIC registered with AMDSmiSystem.
// Port and RDMA info go through the same stubs on every call; the rest comes
// from what discovery stored.

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <iterator>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "amd_smi/impl/amd_smi_nic_testing.h"
#include "nic_unit_fixture.h"
#include "test_fixture_utils.h"

namespace {

using amd::smi::AMDSmiAINICDevice;
using amd::smi::nic_set_info_getters_for_testing;
using amd::smi::populate_amd_ainic_device;
using amd::smi::testing::ScopedProcessorRegistration;

// The five getters ahead of the RDMA one; failing any must drop the NIC.
constexpr std::array<size_t, 5> kRequiredGetters = {kBus, kDriver, kAsic, kNuma, kPort};

template <typename T>
bool IsFilledWith(const T& value, unsigned char byte) {
  const auto* bytes = reinterpret_cast<const unsigned char*>(&value);
  return std::all_of(bytes, bytes + sizeof(T), [byte](unsigned char b) { return b == byte; });
}

// Every non-SUCCESS status, paired with the amdsmi_status_t a fatal getter
// failure must surface. Mirrors ainic_status_map in amd_smi_common.h.
struct StatusMapping {
  smi_nic_status_t nic;
  amdsmi_status_t amdsmi;
};

constexpr std::array<StatusMapping, 8> kStatusMappings = {{
    {SMI_NIC_STATUS_ERROR, AMDSMI_STATUS_API_FAILED},
    {SMI_NIC_STATUS_WRONG_PARAM, AMDSMI_STATUS_INVAL},
    {SMI_NIC_STATUS_NOT_FOUND, AMDSMI_STATUS_NOT_FOUND},
    {SMI_NIC_STATUS_NO_RESOURCE, AMDSMI_STATUS_OUT_OF_RESOURCES},
    {SMI_NIC_STATUS_NOT_SUPPORTED, AMDSMI_STATUS_NOT_SUPPORTED},
    {SMI_NIC_STATUS_NOT_INIT, AMDSMI_STATUS_NOT_INIT},
    {SMI_NIC_STATUS_NO_DATA, AMDSMI_STATUS_NO_DATA},
    {SMI_NIC_STATUS_DRIVER_NOT_LOADED, AMDSMI_STATUS_DRIVER_NOT_LOADED},
}};

// DRIVER_NOT_LOADED is the highest enumerator, so its value is the count of
// non-SUCCESS statuses. Appending one breaks here rather than silently
// under-covering this table, ainic_status_map, and smi_nic_status_str at once.
static_assert(kStatusMappings.size() == SMI_NIC_STATUS_DRIVER_NOT_LOADED,
              "kStatusMappings must cover every non-SUCCESS smi_nic_status_t");

// The two the RDMA getter is allowed to return without losing the NIC.
bool IsToleratedForRdma(smi_nic_status_t status) {
  return status == SMI_NIC_STATUS_NO_DATA || status == SMI_NIC_STATUS_DRIVER_NOT_LOADED;
}

// kDriver and kPort additionally forgive NO_DATA alone: a fwctl-only NIC has no
// host netdev to query for driver info or link state. Mirrors the carve-outs in
// populate_amd_ainic_device() (amd_smi_system.cc).
bool IsToleratedForDriverOrPort(size_t getter, smi_nic_status_t status) {
  return (((getter == kDriver) || (getter == kPort)) && (status == SMI_NIC_STATUS_NO_DATA));
}

template <size_t N>
bool IsAllZero(const char (&field)[N]) {
  return std::all_of(std::begin(field), std::end(field), [](char c) { return c == '\0'; });
}

// num_rdma_dev alone would still pass if the tolerated path reset only the
// count. Field by field rather than memcmp: `= {}` says nothing about padding.
void ExpectRdmaZeroed(const amdsmi_nic_rdma_devices_info_t& rdma) {
  EXPECT_EQ(rdma.num_rdma_dev, 0);
  for (const amdsmi_nic_rdma_dev_info_t& dev : rdma.rdma_dev_info) {
    EXPECT_TRUE(IsAllZero(dev.rdma_dev));
    EXPECT_TRUE(IsAllZero(dev.node_guid));
    EXPECT_TRUE(IsAllZero(dev.node_type));
    EXPECT_TRUE(IsAllZero(dev.sys_image_guid));
    EXPECT_TRUE(IsAllZero(dev.fw_ver));
    EXPECT_EQ(dev.num_rdma_ports, 0);
    for (const amdsmi_nic_rdma_port_info_t& port : dev.rdma_port_info) {
      EXPECT_TRUE(IsAllZero(port.netdev));
      EXPECT_TRUE(IsAllZero(port.state));
      EXPECT_EQ(port.rdma_port, 0);
      EXPECT_EQ(port.max_mtu, 0);
      EXPECT_EQ(port.active_mtu, 0);
    }
  }
}

// Each sub-struct must carry its own getter's byte, so a swapped
// reinterpret_cast destination among the six near-identical blocks fails here.
// The rdma_dev byte doubles as the check that nothing zeroes it on the success
// path, which would leave it 0 rather than the fill.
TEST_F(NicUnit, AllGettersSucceed) {
  EXPECT_EQ(Populate(), AMDSMI_STATUS_SUCCESS);
  EXPECT_TRUE(IsFilledWith(info_.bus, FillByte(kBus)));
  EXPECT_TRUE(IsFilledWith(info_.driver, FillByte(kDriver)));
  EXPECT_TRUE(IsFilledWith(info_.asic, FillByte(kAsic)));
  EXPECT_TRUE(IsFilledWith(info_.numa, FillByte(kNuma)));
  EXPECT_TRUE(IsFilledWith(info_.port, FillByte(kPort)));
  EXPECT_TRUE(IsFilledWith(info_.rdma_dev, FillByte(kRdma)));
}

// Covers the lookup-miss branches that a status added to smi_nic_interface.h
// but to neither map would take: nic_status_str() must not throw, and
// ainic_to_amdsmi_status() must report the miss.
TEST_F(NicUnit, UnmappedStatusReportsMapError) {
  g_status[kRdma] = static_cast<smi_nic_status_t>(SMI_NIC_STATUS_DRIVER_NOT_LOADED + 1);
  EXPECT_EQ(Populate(), AMDSMI_STATUS_MAP_ERROR);
}

TEST_F(NicUnit, RdmaDriverNotLoadedKeepsNic) {
  g_status[kRdma] = SMI_NIC_STATUS_DRIVER_NOT_LOADED;
  EXPECT_EQ(Populate(), AMDSMI_STATUS_SUCCESS);
  ExpectRdmaZeroed(info_.rdma_dev);
}

TEST_F(NicUnit, RdmaNoDataKeepsNic) {
  g_status[kRdma] = SMI_NIC_STATUS_NO_DATA;
  EXPECT_EQ(Populate(), AMDSMI_STATUS_SUCCESS);
  ExpectRdmaZeroed(info_.rdma_dev);
}

// Unlike the RDMA getter, driver/port never write on this path (they return
// before touching their output struct), so there is no zeroed-struct contract
// to assert here.
TEST_F(NicUnit, DriverNoDataKeepsNic) {
  g_status[kDriver] = SMI_NIC_STATUS_NO_DATA;
  EXPECT_EQ(Populate(), AMDSMI_STATUS_SUCCESS);
}

TEST_F(NicUnit, PortNoDataKeepsNic) {
  g_status[kPort] = SMI_NIC_STATUS_NO_DATA;
  EXPECT_EQ(Populate(), AMDSMI_STATUS_SUCCESS);
}

// Pins the status translation, not just "something went wrong".
TEST_F(NicUnit, RdmaHardFailureMapsToItsAmdsmiStatus) {
  for (const StatusMapping& mapping : kStatusMappings) {
    if (IsToleratedForRdma(mapping.nic)) {
      continue;
    }
    SetUp();
    g_status[kRdma] = mapping.nic;
    EXPECT_EQ(Populate(), mapping.amdsmi) << "smi_nic_status_t=" << mapping.nic;
  }
}

// The required five must drop the NIC for every status, including the two the
// RDMA path forgives, except NO_DATA on driver/port (see
// IsToleratedForDriverOrPort, covered separately by DriverNoDataKeepsNic and
// PortNoDataKeepsNic).
TEST_F(NicUnit, RequiredGetterFailureDropsNicForEveryStatus) {
  for (size_t getter : kRequiredGetters) {
    for (const StatusMapping& mapping : kStatusMappings) {
      if (IsToleratedForDriverOrPort(getter, mapping.nic)) {
        continue;
      }
      SetUp();
      g_status[getter] = mapping.nic;
      EXPECT_EQ(Populate(), mapping.amdsmi)
          << "getter=" << getter << " smi_nic_status_t=" << mapping.nic;
    }
  }
}

// A restore that silently kept the stubs installed would leave the rest of
// amdsmitst discovering NICs through them. With the production getters back,
// a null context fails in smi_get_nic_bus_info before any hardware is touched.
TEST_F(NicUnit, RestoreRebindsProductionGetters) {
  nic_set_info_getters_for_testing(nullptr);
  AMDSmiAINICDevice::AINICInfo info = {};
  EXPECT_EQ(populate_amd_ainic_device(nullptr, 0x1000, info), AMDSMI_STATUS_INVAL);
}

// An AI-NIC registered with AMDSmiSystem whose discovery copy is all zeros, so a
// stub-filled result from a public getter can only come from a read made when it
// was called. Heap-allocated: the device holds over 600 KB.
class RegisteredNic {
 public:
  explicit RegisteredNic(const AMDSmiAINICDevice::AINICInfo& discovered)
      : nic_(std::make_unique<AMDSmiAINICDevice>(discovered)), registration_(nic_.get()) {}
  RegisteredNic() : RegisteredNic(*std::make_unique<AMDSmiAINICDevice::AINICInfo>()) {}

  amdsmi_processor_handle handle() const { return registration_.handle(); }

 private:
  // Declaration order is setup order; teardown unregisters before amdsmi_shut_down().
  ScopedAmdsmiInit init_;
  std::unique_ptr<AMDSmiAINICDevice> nic_;
  ScopedProcessorRegistration registration_;
};

TEST_F(NicUnit, PortInfoIsReadWhenCalled) {
  RegisteredNic nic;
  auto port = std::make_unique<amdsmi_nic_port_info_t>();
  EXPECT_EQ(amdsmi_get_nic_port_info(nic.handle(), port.get()), AMDSMI_STATUS_SUCCESS);
  EXPECT_TRUE(IsFilledWith(*port, FillByte(kPort)));

  // Every port's driver unbound: the library still fills each port, as for one unbound port among
  // bound ones, so the port info is returned as it left it.
  std::memset(port.get(), 0, sizeof(*port));
  g_status[kPort] = SMI_NIC_STATUS_DRIVER_NOT_LOADED;
  EXPECT_EQ(amdsmi_get_nic_port_info(nic.handle(), port.get()), AMDSMI_STATUS_SUCCESS);
  EXPECT_TRUE(IsFilledWith(*port, FillByte(kPort)));

  // A fwctl-only NIC has no port: as at discovery, an empty port info.
  g_status[kPort] = SMI_NIC_STATUS_NO_DATA;
  EXPECT_EQ(amdsmi_get_nic_port_info(nic.handle(), port.get()), AMDSMI_STATUS_SUCCESS);
  EXPECT_TRUE(IsFilledWith(*port, 0));

  // Any other failure is the call's status.
  for (const StatusMapping& mapping : kStatusMappings) {
    if ((mapping.nic == SMI_NIC_STATUS_DRIVER_NOT_LOADED) ||
        (mapping.nic == SMI_NIC_STATUS_NO_DATA)) {
      continue;
    }
    g_status[kPort] = mapping.nic;
    EXPECT_EQ(amdsmi_get_nic_port_info(nic.handle(), port.get()), mapping.amdsmi)
        << "smi_nic_status_t=" << mapping.nic;
  }
}

// The amdsmi.h contract for a NIC without RDMA, at the public getter: a tolerated
// status is SUCCESS with a zeroed struct, and every other status surfaces.
TEST_F(NicUnit, RdmaDevInfoIsReadWhenCalled) {
  RegisteredNic nic;
  auto rdma = std::make_unique<amdsmi_nic_rdma_devices_info_t>();
  EXPECT_EQ(amdsmi_get_nic_rdma_dev_info(nic.handle(), rdma.get()), AMDSMI_STATUS_SUCCESS);
  EXPECT_TRUE(IsFilledWith(*rdma, FillByte(kRdma)));

  for (const StatusMapping& mapping : kStatusMappings) {
    g_status[kRdma] = mapping.nic;
    const amdsmi_status_t status = amdsmi_get_nic_rdma_dev_info(nic.handle(), rdma.get());
    if (IsToleratedForRdma(mapping.nic)) {
      EXPECT_EQ(status, AMDSMI_STATUS_SUCCESS) << "smi_nic_status_t=" << mapping.nic;
      ExpectRdmaZeroed(*rdma);
    } else {
      EXPECT_EQ(status, mapping.amdsmi) << "smi_nic_status_t=" << mapping.nic;
    }
  }
}

// A byte no getter or stub writes, so a field the call leaves alone keeps it.
constexpr unsigned char kPoisonByte = 0x5A;

// The whole-struct getter keeps the discovery copy and reads port and RDMA info now.
TEST_F(NicUnit, AinicInfoReadsPortAndRdmaWhenCalled) {
  RegisteredNic nic;
  auto info = std::make_unique<AMDSmiAINICDevice::AINICInfo>();
  std::memset(info.get(), kPoisonByte, sizeof(*info));
  EXPECT_EQ(amdsmi_get_ainic_info(nic.handle(), info.get()), AMDSMI_STATUS_SUCCESS);
  EXPECT_TRUE(IsFilledWith(info->asic, 0));
  EXPECT_TRUE(IsFilledWith(info->port, FillByte(kPort)));
  EXPECT_TRUE(IsFilledWith(info->rdma_dev, FillByte(kRdma)));

  // With every port's driver unbound the port read still succeeds, so the RDMA info is read too.
  std::memset(info.get(), kPoisonByte, sizeof(*info));
  g_status[kPort] = SMI_NIC_STATUS_DRIVER_NOT_LOADED;
  EXPECT_EQ(amdsmi_get_ainic_info(nic.handle(), info.get()), AMDSMI_STATUS_SUCCESS);
  EXPECT_TRUE(IsFilledWith(info->rdma_dev, FillByte(kRdma)));
  g_status[kPort] = SMI_NIC_STATUS_SUCCESS;

  g_status[kRdma] = SMI_NIC_STATUS_ERROR;
  EXPECT_EQ(amdsmi_get_ainic_info(nic.handle(), info.get()), AMDSMI_STATUS_API_FAILED);
  // The port is read first, so with both reads failing its status is returned.
  g_status[kPort] = SMI_NIC_STATUS_NOT_FOUND;
  EXPECT_EQ(amdsmi_get_ainic_info(nic.handle(), info.get()), AMDSMI_STATUS_NOT_FOUND);
}

// ASIC, bus, driver and NUMA info do not change while the NIC is present, so they
// come from what discovery stored; a getter call now would fail.
TEST_F(NicUnit, StaticInfoComesFromDiscovery) {
  ASSERT_EQ(Populate(), AMDSMI_STATUS_SUCCESS);
  RegisteredNic nic(info_);
  g_status.fill(SMI_NIC_STATUS_ERROR);

  amdsmi_nic_asic_info_t asic = {};
  EXPECT_EQ(amdsmi_get_nic_asic_info(nic.handle(), &asic), AMDSMI_STATUS_SUCCESS);
  EXPECT_TRUE(IsFilledWith(asic, FillByte(kAsic)));
  amdsmi_nic_bus_info_t bus = {};
  EXPECT_EQ(amdsmi_get_nic_bus_info(nic.handle(), &bus), AMDSMI_STATUS_SUCCESS);
  EXPECT_TRUE(IsFilledWith(bus, FillByte(kBus)));
  amdsmi_nic_driver_info_t driver = {};
  EXPECT_EQ(amdsmi_get_nic_driver_info(nic.handle(), &driver), AMDSMI_STATUS_SUCCESS);
  EXPECT_TRUE(IsFilledWith(driver, FillByte(kDriver)));
  amdsmi_nic_numa_info_t numa = {};
  EXPECT_EQ(amdsmi_get_nic_numa_info(nic.handle(), &numa), AMDSMI_STATUS_SUCCESS);
  EXPECT_TRUE(IsFilledWith(numa, FillByte(kNuma)));
}

// Not derived from std::exception, so only a catch (...) stops it.
struct NotAStdException {};

template <typename Info>
smi_nic_status_t Throw(smi_nic_ctx_t, uint64_t, Info*) {
  throw std::runtime_error("NIC read failed");
}

template <typename Info>
smi_nic_status_t ThrowNonStd(smi_nic_ctx_t, uint64_t, Info*) {
  throw NotAStdException{};
}

smi_nic_status_t ThrowRdmaPortStatsCount(smi_nic_ctx_t, uint64_t, uint32_t, uint32_t*) {
  throw std::runtime_error("NIC read failed");
}

smi_nic_status_t ThrowNonStdRdmaPortStatsCount(smi_nic_ctx_t, uint64_t, uint32_t, uint32_t*) {
  throw NotAStdException{};
}

smi_nic_status_t ThrowRdmaPortStatsList(smi_nic_ctx_t, uint64_t, uint32_t, smi_nic_stat_info_t*) {
  throw std::runtime_error("NIC read failed");
}

smi_nic_status_t ThrowNonStdRdmaPortStatsList(smi_nic_ctx_t, uint64_t, uint32_t,
                                              smi_nic_stat_info_t*) {
  throw NotAStdException{};
}

// A read made on every call must return a status instead of letting an exception from the NIC
// library reach a C caller: the port and RDMA getters, the whole-struct getter, and the RDMA port
// statistics, both the count and the list.
void ExpectThrowingReadsReturnAStatus(const amd::smi::nic_info_getters_t& throwing_getters) {
  RegisteredNic nic;
  nic_set_info_getters_for_testing(&throwing_getters);
  auto port = std::make_unique<amdsmi_nic_port_info_t>();
  EXPECT_EQ(amdsmi_get_nic_port_info(nic.handle(), port.get()), AMDSMI_STATUS_INTERNAL_EXCEPTION);
  auto rdma = std::make_unique<amdsmi_nic_rdma_devices_info_t>();
  EXPECT_EQ(amdsmi_get_nic_rdma_dev_info(nic.handle(), rdma.get()),
            AMDSMI_STATUS_INTERNAL_EXCEPTION);
  auto info = std::make_unique<AMDSmiAINICDevice::AINICInfo>();
  EXPECT_EQ(amdsmi_get_ainic_info(nic.handle(), info.get()), AMDSMI_STATUS_INTERNAL_EXCEPTION);
  uint32_t num_stats = 0;
  EXPECT_EQ(amdsmi_get_nic_rdma_port_statistics(nic.handle(), 0, &num_stats, nullptr),
            AMDSMI_STATUS_INTERNAL_EXCEPTION);
  std::array<amdsmi_nic_stat_t, 1> stats = {};
  num_stats = static_cast<uint32_t>(stats.size());
  EXPECT_EQ(amdsmi_get_nic_rdma_port_statistics(nic.handle(), 0, &num_stats, stats.data()),
            AMDSMI_STATUS_INTERNAL_EXCEPTION);
}

TEST_F(NicUnit, ThrowingNicReadIsAStatus) {
  static const amd::smi::nic_info_getters_t kThrowingGetters = [] {
    amd::smi::nic_info_getters_t getters = kStubGetters;
    getters.port = Throw<smi_nic_port_info_t>;
    getters.rdma = Throw<smi_nic_rdma_devices_info_t>;
    getters.rdma_port_stats_count = ThrowRdmaPortStatsCount;
    getters.rdma_port_stats_list = ThrowRdmaPortStatsList;
    return getters;
  }();
  ExpectThrowingReadsReturnAStatus(kThrowingGetters);
}

TEST_F(NicUnit, NonStdThrowingNicReadIsAStatus) {
  static const amd::smi::nic_info_getters_t kThrowingGetters = [] {
    amd::smi::nic_info_getters_t getters = kStubGetters;
    getters.port = ThrowNonStd<smi_nic_port_info_t>;
    getters.rdma = ThrowNonStd<smi_nic_rdma_devices_info_t>;
    getters.rdma_port_stats_count = ThrowNonStdRdmaPortStatsCount;
    getters.rdma_port_stats_list = ThrowNonStdRdmaPortStatsList;
    return getters;
  }();
  ExpectThrowingReadsReturnAStatus(kThrowingGetters);
}

// The two AI NICs below whose port getter throws, by the BDF discovery passes to the getters.
constexpr uint64_t kStdThrowingNic = 0xb100;     // 0000:b1:00.0
constexpr uint64_t kNonStdThrowingNic = 0xc100;  // 0000:c1:00.0

smi_nic_status_t PortThrowsForTwoNics(smi_nic_ctx_t ctx, uint64_t bdf, smi_nic_port_info_t* info) {
  if (bdf == kStdThrowingNic) {
    throw std::runtime_error("NIC read failed");
  }
  if (bdf == kNonStdThrowingNic) {
    throw NotAStdException{};
  }
  return Stub<kPort, smi_nic_port_info_t>(ctx, bdf, info);
}

// Discovery calls the same getters inside amdsmi_init(): a NIC whose getter throws is skipped like
// one whose getter fails, and discovery goes on to the NICs after it.
TEST_F(NicUnit, ThrowingDiscoveryReadSkipsOnlyThatNic) {
  static const amd::smi::nic_info_getters_t kThrowingGetters = [] {
    amd::smi::nic_info_getters_t getters = kStubGetters;
    getters.port = PortThrowsForTwoNics;
    return getters;
  }();
  uint32_t count = 0;
  ASSERT_EQ(amdsmi_get_socket_handles(&count, nullptr), AMDSMI_STATUS_NOT_INIT)
      << "An earlier test left the library initialized.";
  FakeSysfsTree tree;
  for (const char* bdf : {"0000:a1:00.0", "0000:b1:00.0", "0000:c1:00.0", "0000:d1:00.0"}) {
    WriteAiNic(tree, bdf);
  }
  const FakeNicDiscovery nics(tree, kThrowingGetters);
  ASSERT_EQ(amdsmi_init(AMDSMI_INIT_AMD_NICS), AMDSMI_STATUS_SUCCESS);

  // Each AI NIC is on a socket of its own, named after the domain, bus and device of its BDF. No
  // ASSERT until the shut down below, so a failure cannot leave the library initialized.
  EXPECT_EQ(amdsmi_get_socket_handles(&count, nullptr), AMDSMI_STATUS_SUCCESS);
  std::vector<amdsmi_socket_handle> sockets(count);
  EXPECT_EQ(amdsmi_get_socket_handles(&count, sockets.data()), AMDSMI_STATUS_SUCCESS);
  std::vector<std::string> socket_ids;
  for (uint32_t i = 0; (i < count) && (i < sockets.size()); i++) {
    char id[AMDSMI_MAX_STRING_LENGTH] = {};
    EXPECT_EQ(amdsmi_get_socket_info(sockets[i], sizeof(id), id), AMDSMI_STATUS_SUCCESS);
    socket_ids.emplace_back(id);
  }
  std::sort(socket_ids.begin(), socket_ids.end());
  EXPECT_EQ(socket_ids, (std::vector<std::string>{"0000:A1:00", "0000:D1:00"}));
  EXPECT_EQ(amdsmi_shut_down(), AMDSMI_STATUS_SUCCESS);
}

// Appends an RDMA device named `name`, with no ports yet, as the RDMA getter lists it.
amdsmi_nic_rdma_dev_info_t& AddRdmaDevice(amdsmi_nic_rdma_devices_info_t& rdma, const char* name) {
  amdsmi_nic_rdma_dev_info_t& device = rdma.rdma_dev_info[rdma.num_rdma_dev++];
  std::snprintf(device.rdma_dev, sizeof(device.rdma_dev), "%s", name);
  return device;
}

void AddRdmaPort(amdsmi_nic_rdma_dev_info_t& device, const char* netdev, uint8_t port_num,
                 const char* state, uint16_t max_mtu, uint16_t active_mtu) {
  amdsmi_nic_rdma_port_info_t& port = device.rdma_port_info[device.num_rdma_ports++];
  std::snprintf(port.netdev, sizeof(port.netdev), "%s", netdev);
  std::snprintf(port.state, sizeof(port.state), "%s", state);
  port.rdma_port = port_num;
  port.max_mtu = max_mtu;
  port.active_mtu = active_mtu;
}

// What ReadLiveRdma() returns as the RDMA info read now. Heap: the struct is over 550 KB.
amdsmi_nic_rdma_devices_info_t& LiveRdmaInfo() {
  static const auto info = std::make_unique<amdsmi_nic_rdma_devices_info_t>();
  return *info;
}

smi_nic_status_t ReadLiveRdma(smi_nic_ctx_t, uint64_t, smi_nic_rdma_devices_info_t* info) {
  std::memcpy(info, &LiveRdmaInfo(), sizeof(*info));
  return SMI_NIC_STATUS_SUCCESS;
}

// Installs ReadLiveRdma() as the RDMA getter and returns its emptied list for the test to fill.
amdsmi_nic_rdma_devices_info_t& InstallLiveRdma() {
  static const amd::smi::nic_info_getters_t kLiveRdmaGetters = [] {
    amd::smi::nic_info_getters_t getters = kStubGetters;
    getters.rdma = ReadLiveRdma;
    return getters;
  }();
  std::memset(&LiveRdmaInfo(), 0, sizeof(LiveRdmaInfo()));
  nic_set_info_getters_for_testing(&kLiveRdmaGetters);
  return LiveRdmaInfo();
}

// What the RDMA port statistics getters below were asked, and the status they answer.
struct RdmaPortStatsCalls_t {
  int counts = 0;
  int lists = 0;
  uint64_t bdf = 0;
  uint32_t index = UINT32_MAX;
  smi_nic_status_t status = SMI_NIC_STATUS_SUCCESS;
};
RdmaPortStatsCalls_t g_rdma_port_stats;
int g_rdma_list_reads = 0;

smi_nic_status_t RecordRdmaPortStatsCount(smi_nic_ctx_t, uint64_t bdf, uint32_t index,
                                          uint32_t* count) {
  g_rdma_port_stats.counts++;
  g_rdma_port_stats.bdf = bdf;
  g_rdma_port_stats.index = index;
  *count = 2;
  return g_rdma_port_stats.status;
}

smi_nic_status_t RecordRdmaPortStatsList(smi_nic_ctx_t, uint64_t bdf, uint32_t index,
                                         smi_nic_stat_info_t* stats) {
  g_rdma_port_stats.lists++;
  g_rdma_port_stats.bdf = bdf;
  g_rdma_port_stats.index = index;
  stats->count = 2;
  std::snprintf(stats->stats[0].name, sizeof(stats->stats[0].name), "%s", "rx_write_requests");
  stats->stats[0].value = 7;
  std::snprintf(stats->stats[1].name, sizeof(stats->stats[1].name), "%s", "tx_read_responses");
  stats->stats[1].value = 9;
  return g_rdma_port_stats.status;
}

smi_nic_status_t CountRdmaListRead(smi_nic_ctx_t ctx, uint64_t bdf,
                                   smi_nic_rdma_devices_info_t* info) {
  g_rdma_list_reads++;
  return Stub<kRdma, smi_nic_rdma_devices_info_t>(ctx, bdf, info);
}

// The stub getters, with RDMA port statistics that record their calls and an RDMA device list
// read that counts its calls. Resets both records.
const amd::smi::nic_info_getters_t& RdmaPortStatsGetters() {
  static const amd::smi::nic_info_getters_t kGetters = [] {
    amd::smi::nic_info_getters_t getters = kStubGetters;
    getters.rdma = CountRdmaListRead;
    getters.rdma_port_stats_count = RecordRdmaPortStatsCount;
    getters.rdma_port_stats_list = RecordRdmaPortStatsList;
    return getters;
  }();
  g_rdma_port_stats = {};
  g_rdma_list_reads = 0;
  return kGetters;
}

// An AI NIC whose discovery copy holds only its BDF.
constexpr uint64_t kRdmaStatsNicBdf = 0xa1000;
std::unique_ptr<AMDSmiAINICDevice::AINICInfo> DiscoveredNicAtBdf() {
  auto discovered = std::make_unique<AMDSmiAINICDevice::AINICInfo>();
  discovered->bus.bdf.as_uint = kRdmaStatsNicBdf;
  return discovered;
}

// The NIC library counts the index over the RDMA devices it lists when called
// (test_nic_stats_suite: test_interface_rdma_stats_by_index_follow_the_rdma_device_list), so the
// statistics call hands it the NIC's BDF and the index as they are, and reads no RDMA device list
// of its own: the count without an array, the list with one.
TEST_F(NicUnit, RdmaPortStatisticsAskTheLibraryAndReadNoRdmaList) {
  const auto discovered = DiscoveredNicAtBdf();
  RegisteredNic nic(*discovered);
  nic_set_info_getters_for_testing(&RdmaPortStatsGetters());

  uint32_t num_stats = 0;
  EXPECT_EQ(amdsmi_get_nic_rdma_port_statistics(nic.handle(), 3, &num_stats, nullptr),
            AMDSMI_STATUS_SUCCESS);
  EXPECT_EQ(num_stats, 2u);
  EXPECT_EQ(g_rdma_port_stats.counts, 1);
  EXPECT_EQ(g_rdma_port_stats.lists, 0);
  EXPECT_EQ(g_rdma_port_stats.bdf, kRdmaStatsNicBdf);
  EXPECT_EQ(g_rdma_port_stats.index, 3u);

  std::array<amdsmi_nic_stat_t, 2> stats = {};
  num_stats = static_cast<uint32_t>(stats.size());
  g_rdma_port_stats.bdf = 0;
  EXPECT_EQ(amdsmi_get_nic_rdma_port_statistics(nic.handle(), 5, &num_stats, stats.data()),
            AMDSMI_STATUS_SUCCESS);
  EXPECT_EQ(g_rdma_port_stats.counts, 1);
  EXPECT_EQ(g_rdma_port_stats.lists, 1);
  EXPECT_EQ(g_rdma_port_stats.bdf, kRdmaStatsNicBdf);
  EXPECT_EQ(g_rdma_port_stats.index, 5u);
  EXPECT_EQ(num_stats, 2u);
  EXPECT_STREQ(stats[0].name, "rx_write_requests");
  EXPECT_EQ(stats[0].value, 7u);
  EXPECT_STREQ(stats[1].name, "tx_read_responses");
  EXPECT_EQ(stats[1].value, 9u);

  EXPECT_EQ(g_rdma_list_reads, 0);
}

// No RDMA device and an index past the last RDMA port keep the status the call has always
// returned; the library's other answers are mapped as for every NIC read.
TEST_F(NicUnit, RdmaPortStatisticsKeepTheirStatuses) {
  const auto discovered = DiscoveredNicAtBdf();
  RegisteredNic nic(*discovered);
  nic_set_info_getters_for_testing(&RdmaPortStatsGetters());

  const std::array<std::pair<smi_nic_status_t, amdsmi_status_t>, 6> kAnswers = {{
      {SMI_NIC_STATUS_NOT_FOUND, AMDSMI_STATUS_NOT_SUPPORTED},
      {SMI_NIC_STATUS_NO_DATA, AMDSMI_STATUS_NOT_SUPPORTED},
      {SMI_NIC_STATUS_DRIVER_NOT_LOADED, AMDSMI_STATUS_NOT_SUPPORTED},
      {SMI_NIC_STATUS_ERROR, AMDSMI_STATUS_API_FAILED},
      {SMI_NIC_STATUS_WRONG_PARAM, AMDSMI_STATUS_INVAL},
      {SMI_NIC_STATUS_NOT_INIT, AMDSMI_STATUS_NOT_INIT},
  }};
  for (const auto& [library_status, expected] : kAnswers) {
    g_rdma_port_stats.status = library_status;
    uint32_t num_stats = 0;
    EXPECT_EQ(amdsmi_get_nic_rdma_port_statistics(nic.handle(), 0, &num_stats, nullptr), expected)
        << "count, library status " << library_status;
    std::array<amdsmi_nic_stat_t, 2> stats = {};
    num_stats = static_cast<uint32_t>(stats.size());
    EXPECT_EQ(amdsmi_get_nic_rdma_port_statistics(nic.handle(), 0, &num_stats, stats.data()),
              expected)
        << "list, library status " << library_status;
  }
}

// amdsmi_init wires the statistics to the library calls that take the NIC-wide index.
TEST_F(NicUnit, RdmaPortStatisticsProductionUsesTheByIndexCalls) {
  const auto& getters = amd::smi::nic_production_info_getters_for_testing();

  EXPECT_EQ(getters.rdma_port_stats_count, smi_get_nic_rdma_port_statistics_count_by_index);
  EXPECT_EQ(getters.rdma_port_stats_list, smi_get_nic_rdma_port_statistics_list_by_index);
}

// rdma0's port lost its RDMA driver after discovery, so the list read now holds rdma1 alone, with
// the state read now and its own probed MTUs, not those of the device first at discovery.
TEST_F(NicUnit, RdmaDevInfoMatchesTheProbedMtuByDeviceName) {
  auto discovered = std::make_unique<AMDSmiAINICDevice::AINICInfo>();
  AddRdmaPort(AddRdmaDevice(discovered->rdma_dev, "rdma0"), "eth0", 1, "ACTIVE", 4096, 2048);
  AddRdmaPort(AddRdmaDevice(discovered->rdma_dev, "rdma1"), "eth1", 1, "ACTIVE", 1024, 512);
  RegisteredNic nic(*discovered);
  AddRdmaPort(AddRdmaDevice(InstallLiveRdma(), "rdma1"), "eth1", 1, "DOWN", kUnknownMtu,
              kUnknownMtu);

  auto rdma = std::make_unique<amdsmi_nic_rdma_devices_info_t>();
  ASSERT_EQ(amdsmi_get_nic_rdma_dev_info(nic.handle(), rdma.get()), AMDSMI_STATUS_SUCCESS);
  ASSERT_EQ(rdma->num_rdma_dev, 1);
  const amdsmi_nic_rdma_port_info_t& port = rdma->rdma_dev_info[0].rdma_port_info[0];
  EXPECT_STREQ(port.state, "DOWN");
  EXPECT_EQ(port.max_mtu, 1024);
  EXPECT_EQ(port.active_mtu, 512);

  auto info = std::make_unique<AMDSmiAINICDevice::AINICInfo>();
  ASSERT_EQ(amdsmi_get_ainic_info(nic.handle(), info.get()), AMDSMI_STATUS_SUCCESS);
  ASSERT_EQ(info->rdma_dev.num_rdma_dev, 1);
  EXPECT_STREQ(info->rdma_dev.rdma_dev_info[0].rdma_port_info[0].state, "DOWN");
  EXPECT_EQ(info->rdma_dev.rdma_dev_info[0].rdma_port_info[0].max_mtu, 1024);
  EXPECT_EQ(info->rdma_dev.rdma_dev_info[0].rdma_port_info[0].active_mtu, 512);
}

// Within a device, a port takes the probed MTU of the same port number, as in the MTU probe, so
// the order the ports are listed in does not matter.
TEST_F(NicUnit, RdmaDevInfoMatchesTheProbedMtuByPortNumber) {
  auto discovered = std::make_unique<AMDSmiAINICDevice::AINICInfo>();
  amdsmi_nic_rdma_dev_info_t& probed = AddRdmaDevice(discovered->rdma_dev, "rdma0");
  AddRdmaPort(probed, "eth0", 1, "ACTIVE", 4096, 2048);
  AddRdmaPort(probed, "eth0", 2, "ACTIVE", 1024, 512);
  RegisteredNic nic(*discovered);
  amdsmi_nic_rdma_dev_info_t& live = AddRdmaDevice(InstallLiveRdma(), "rdma0");
  AddRdmaPort(live, "eth0", 2, "ACTIVE", kUnknownMtu, kUnknownMtu);
  AddRdmaPort(live, "eth0", 1, "ACTIVE", kUnknownMtu, kUnknownMtu);

  auto rdma = std::make_unique<amdsmi_nic_rdma_devices_info_t>();
  ASSERT_EQ(amdsmi_get_nic_rdma_dev_info(nic.handle(), rdma.get()), AMDSMI_STATUS_SUCCESS);
  const amdsmi_nic_rdma_port_info_t& port2 = rdma->rdma_dev_info[0].rdma_port_info[0];
  EXPECT_EQ(port2.max_mtu, 1024);
  EXPECT_EQ(port2.active_mtu, 512);
  const amdsmi_nic_rdma_port_info_t& port1 = rdma->rdma_dev_info[0].rdma_port_info[1];
  EXPECT_EQ(port1.max_mtu, 4096);
  EXPECT_EQ(port1.active_mtu, 2048);
}

int g_mtu_probes = 0;

smi_nic_status_t CountMtuProbe(smi_nic_ctx_t, uint64_t, smi_nic_rdma_devices_info_t*) {
  g_mtu_probes++;
  return SMI_NIC_STATUS_SUCCESS;
}

// The stub getters, with an MTU probe that counts its calls.
const amd::smi::nic_info_getters_t& CountingGetters() {
  static const amd::smi::nic_info_getters_t kCountingGetters = [] {
    amd::smi::nic_info_getters_t getters = kStubGetters;
    getters.rdma_mtu = CountMtuProbe;
    return getters;
  }();
  return kCountingGetters;
}

// What discovery stored for the probe tests: one RDMA device with one port of unknown MTU.
std::unique_ptr<AMDSmiAINICDevice::AINICInfo> DiscoveredRdmaPort() {
  auto discovered = std::make_unique<AMDSmiAINICDevice::AINICInfo>();
  AddRdmaPort(AddRdmaDevice(discovered->rdma_dev, "rdma0"), "eth0", 1, "ACTIVE", kUnknownMtu,
              kUnknownMtu);
  return discovered;
}

// A failed port or RDMA read returns its status without the MTU, so it does not start the probe,
// which forks per port. amdsmi_get_ainic_info() reads both, amdsmi_get_nic_rdma_dev_info() only
// the RDMA info.
TEST_F(NicUnit, FailedPortOrRdmaReadDoesNotProbeTheMtu) {
  const auto discovered = DiscoveredRdmaPort();
  RegisteredNic nic(*discovered);
  nic_set_info_getters_for_testing(&CountingGetters());
  g_mtu_probes = 0;
  auto info = std::make_unique<AMDSmiAINICDevice::AINICInfo>();
  auto rdma = std::make_unique<amdsmi_nic_rdma_devices_info_t>();

  g_status[kPort] = SMI_NIC_STATUS_ERROR;
  EXPECT_EQ(amdsmi_get_ainic_info(nic.handle(), info.get()), AMDSMI_STATUS_API_FAILED);
  EXPECT_EQ(g_mtu_probes, 0);
  g_status[kPort] = SMI_NIC_STATUS_SUCCESS;
  g_status[kRdma] = SMI_NIC_STATUS_ERROR;
  EXPECT_EQ(amdsmi_get_ainic_info(nic.handle(), info.get()), AMDSMI_STATUS_API_FAILED);
  EXPECT_EQ(g_mtu_probes, 0);
  EXPECT_EQ(amdsmi_get_nic_rdma_dev_info(nic.handle(), rdma.get()), AMDSMI_STATUS_API_FAILED);
  EXPECT_EQ(g_mtu_probes, 0);

  g_status[kRdma] = SMI_NIC_STATUS_SUCCESS;
  EXPECT_EQ(amdsmi_get_ainic_info(nic.handle(), info.get()), AMDSMI_STATUS_SUCCESS);
  EXPECT_EQ(g_mtu_probes, 1);
}

// A read that lists no RDMA device, as with the RDMA driver unbound, has no port to set the MTU
// on, so it does not start the probe either. The first read that lists one does.
TEST_F(NicUnit, EmptyRdmaReadDoesNotProbeTheMtu) {
  const auto discovered = DiscoveredRdmaPort();
  RegisteredNic nic(*discovered);
  nic_set_info_getters_for_testing(&CountingGetters());
  g_mtu_probes = 0;
  auto info = std::make_unique<AMDSmiAINICDevice::AINICInfo>();
  auto rdma = std::make_unique<amdsmi_nic_rdma_devices_info_t>();

  g_status[kRdma] = SMI_NIC_STATUS_DRIVER_NOT_LOADED;
  EXPECT_EQ(amdsmi_get_ainic_info(nic.handle(), info.get()), AMDSMI_STATUS_SUCCESS);
  EXPECT_EQ(info->rdma_dev.num_rdma_dev, 0);
  EXPECT_EQ(amdsmi_get_nic_rdma_dev_info(nic.handle(), rdma.get()), AMDSMI_STATUS_SUCCESS);
  EXPECT_EQ(rdma->num_rdma_dev, 0);
  EXPECT_EQ(g_mtu_probes, 0);

  g_status[kRdma] = SMI_NIC_STATUS_SUCCESS;
  EXPECT_EQ(amdsmi_get_nic_rdma_dev_info(nic.handle(), rdma.get()), AMDSMI_STATUS_SUCCESS);
  EXPECT_EQ(g_mtu_probes, 1);
}

// The NIC library lists at most AMDSMI_MAX_NIC_RDMA_DEV RDMA devices and AMDSMI_MAX_NIC_PORTS ports
// per device, and the MTU copy stops there too: larger counts must not make it read past either
// struct, which an ASAN build reports. Live device 0 has a name, and live port 0 of the last device
// a number, that nothing probed has, so their searches go through every probed device and port.
TEST_F(NicUnit, RdmaDevInfoStopsAtTheArrayEnds) {
  constexpr uint8_t kOversizedCount = UINT8_MAX;
  constexpr uint8_t kUnprobedPort = 200;
  static_assert(kUnprobedPort > AMDSMI_MAX_NIC_PORTS, "the probed ports are numbered 1 to 32");
  auto discovered = std::make_unique<AMDSmiAINICDevice::AINICInfo>();
  amdsmi_nic_rdma_devices_info_t& live_info = InstallLiveRdma();
  // rdma_last takes the last device slot on both sides; the counts go past the arrays below.
  discovered->rdma_dev.num_rdma_dev = AMDSMI_MAX_NIC_RDMA_DEV - 1;
  live_info.num_rdma_dev = AMDSMI_MAX_NIC_RDMA_DEV - 1;
  std::snprintf(live_info.rdma_dev_info[0].rdma_dev, sizeof(live_info.rdma_dev_info[0].rdma_dev),
                "%s", "rdma_unprobed");
  amdsmi_nic_rdma_dev_info_t& probed = AddRdmaDevice(discovered->rdma_dev, "rdma_last");
  amdsmi_nic_rdma_dev_info_t& live = AddRdmaDevice(live_info, "rdma_last");
  for (uint8_t k = 0; k < AMDSMI_MAX_NIC_PORTS; k++) {
    const auto port_num = static_cast<uint8_t>(k + 1);
    AddRdmaPort(probed, "eth0", port_num, "ACTIVE", 4096, 2048);
    AddRdmaPort(live, "eth0", (k == 0) ? kUnprobedPort : port_num, "ACTIVE", kUnknownMtu,
                kUnknownMtu);
  }
  probed.num_rdma_ports = kOversizedCount;
  live.num_rdma_ports = kOversizedCount;
  discovered->rdma_dev.num_rdma_dev = kOversizedCount;
  live_info.num_rdma_dev = kOversizedCount;
  RegisteredNic nic(*discovered);

  auto rdma = std::make_unique<amdsmi_nic_rdma_devices_info_t>();
  ASSERT_EQ(amdsmi_get_nic_rdma_dev_info(nic.handle(), rdma.get()), AMDSMI_STATUS_SUCCESS);
  const amdsmi_nic_rdma_dev_info_t& last = rdma->rdma_dev_info[AMDSMI_MAX_NIC_RDMA_DEV - 1];
  EXPECT_EQ(last.rdma_port_info[0].max_mtu, kUnknownMtu);
  for (size_t k = 1; k < AMDSMI_MAX_NIC_PORTS; k++) {
    EXPECT_EQ(last.rdma_port_info[k].max_mtu, 4096) << "port slot " << k;
    EXPECT_EQ(last.rdma_port_info[k].active_mtu, 2048) << "port slot " << k;
  }
}

}  // namespace
