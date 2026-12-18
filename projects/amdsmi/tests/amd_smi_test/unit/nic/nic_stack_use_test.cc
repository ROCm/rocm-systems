// Copyright Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

/**
 * The AINICInfo of a NIC is over 600 KB. A getter that needs one field of it must not copy the
 * whole struct onto the stack: a caller on a thread with a small stack would overflow it. The
 * NIC library getters behind them must not put a large struct on the stack either.
 */

#include <gtest/gtest.h>
#include <pthread.h>

#include <cstddef>
#include <cstdint>
#include <memory>

#include "amd_smi/amdsmi.h"
#include "amd_smi/impl/amd_smi_nic_testing.h"
#include "amd_smi/impl/nic/amd_smi_ainic_device.h"
#include "nic_unit_fixture.h"
#include "smi_nic_system.h"
#include "smi_nic_testing.h"
#include "test_fixture_utils.h"

namespace {

using amd::smi::AMDSmiAINICDevice;
using amd::smi::testing::ScopedProcessorRegistration;

constexpr auto kSmallStackBytes = size_t{256} * 1024;
// Larger than any one frame these tests call, so an overflow faults instead of writing into
// whatever is mapped below the stack.
constexpr auto kStackGuardBytes = size_t{1024} * 1024;
// The context the production getters test creates never runs discovery, so it lists no NIC and
// every BDF is absent from it.
constexpr auto kAbsentBdf = uint64_t{0};

// The getters whose only use of the NIC info is its BDF. The status is not the point: reaching
// the end without overflowing the stack is.
void* call_bdf_only_getters(void* arg) {
  const auto handle = static_cast<amdsmi_processor_handle>(arg);
  auto fw_info = amdsmi_nic_fw_info_t{};
  auto telemetry = amdsmi_nic_telemetry_t{};
  auto num_sensors = uint32_t{0};
  auto num_stats = uint32_t{0};

  (void)amdsmi_get_nic_fw_info(handle, &fw_info);
  (void)amdsmi_get_nic_telemetry(handle, &telemetry);
  (void)amdsmi_get_nic_hwmon_sensors(handle, &num_sensors, nullptr);
  (void)amdsmi_get_nic_port_statistics(handle, 0, &num_stats, nullptr);
  return nullptr;
}

// The getters that return one sub-struct of the NIC info. The status is not the point here either.
// The output structs are large themselves, so they live on the heap to leave the stack to the
// getters.
void* call_sub_struct_getters(void* arg) {
  const auto handle = static_cast<amdsmi_processor_handle>(arg);
  auto asic = std::make_unique<amdsmi_nic_asic_info_t>();
  auto bus = std::make_unique<amdsmi_nic_bus_info_t>();
  auto driver = std::make_unique<amdsmi_nic_driver_info_t>();
  auto numa = std::make_unique<amdsmi_nic_numa_info_t>();
  auto port = std::make_unique<amdsmi_nic_port_info_t>();
  auto rdma_dev = std::make_unique<amdsmi_nic_rdma_devices_info_t>();
  auto num_stats = uint32_t{0};

  (void)amdsmi_get_nic_asic_info(handle, asic.get());
  (void)amdsmi_get_nic_bus_info(handle, bus.get());
  (void)amdsmi_get_nic_driver_info(handle, driver.get());
  (void)amdsmi_get_nic_numa_info(handle, numa.get());
  (void)amdsmi_get_nic_port_info(handle, port.get());
  (void)amdsmi_get_nic_rdma_dev_info(handle, rdma_dev.get());
  (void)amdsmi_get_nic_rdma_port_statistics(handle, 0, &num_stats, nullptr);
  return nullptr;
}

void run_on_small_stack(void* (*routine)(void*), void* arg) {
  pthread_attr_t attr;
  ASSERT_EQ(pthread_attr_init(&attr), 0);
  ASSERT_EQ(pthread_attr_setstacksize(&attr, kSmallStackBytes), 0);
  ASSERT_EQ(pthread_attr_setguardsize(&attr, kStackGuardBytes), 0);
  pthread_t thread;
  ASSERT_EQ(pthread_create(&thread, &attr, routine, arg), 0);
  ASSERT_EQ(pthread_join(thread, nullptr), 0);
  pthread_attr_destroy(&attr);
}

TEST_F(NicUnit, SubStructGettersRunOnASmallStack) {
  ASSERT_EQ(amdsmi_init(AMDSMI_INIT_AMD_NICS), AMDSMI_STATUS_SUCCESS);
  {
    auto info = std::make_unique<AMDSmiAINICDevice::AINICInfo>();
    AMDSmiAINICDevice device(*info);
    ScopedProcessorRegistration registration(&device);

    run_on_small_stack(call_sub_struct_getters, registration.handle());
  }
  EXPECT_EQ(amdsmi_shut_down(), AMDSMI_STATUS_SUCCESS);
}

struct ProductionGetterCalls {
  smi_nic_ctx_t ctx = nullptr;
  smi_nic_status_t port_status = SMI_NIC_STATUS_SUCCESS;
  smi_nic_status_t rdma_status = SMI_NIC_STATUS_SUCCESS;
};

// Calls the NIC library's port and RDMA getters that amd-smi reads on every call, not stubs. The
// context lists no NIC, so each getter returns once the lookup fails. An unoptimized build
// reserves a getter's whole frame on entry, so that early return still needs all of it. Only
// unoptimized Clang builds put a temporary of a cleared struct in that frame, so only those
// builds can fail here.
void* call_production_getters(void* arg) {
  auto* calls = static_cast<ProductionGetterCalls*>(arg);
  const auto& getters = amd::smi::nic_production_info_getters_for_testing();
  auto port = std::make_unique<smi_nic_port_info_t>();
  auto rdma_dev = std::make_unique<smi_nic_rdma_devices_info_t>();
  calls->port_status = getters.port(calls->ctx, kAbsentBdf, port.get());
  calls->rdma_status = getters.rdma(calls->ctx, kAbsentBdf, rdma_dev.get());
  return nullptr;
}

TEST_F(NicUnit, ProductionPortAndRdmaGettersRunOnASmallStack) {
  ProductionGetterCalls calls;
  ASSERT_EQ(smi_nic_create_context_for_testing(&calls.ctx, std::make_unique<SmiNicSystem>()),
            SMI_NIC_STATUS_SUCCESS);
  run_on_small_stack(call_production_getters, &calls);
  // NOT_FOUND: each getter got past its checks to the BDF lookup, under the context lock.
  EXPECT_EQ(calls.port_status, SMI_NIC_STATUS_NOT_FOUND);
  EXPECT_EQ(calls.rdma_status, SMI_NIC_STATUS_NOT_FOUND);
  EXPECT_EQ(smi_nic_destroy_context(calls.ctx), SMI_NIC_STATUS_SUCCESS);
}

TEST_F(NicUnit, BdfOnlyGettersRunOnASmallStack) {
  ASSERT_EQ(amdsmi_init(AMDSMI_INIT_AMD_NICS), AMDSMI_STATUS_SUCCESS);
  {
    auto info = std::make_unique<AMDSmiAINICDevice::AINICInfo>();
    AMDSmiAINICDevice device(*info);
    ScopedProcessorRegistration registration(&device);

    run_on_small_stack(call_bdf_only_getters, registration.handle());
  }
  EXPECT_EQ(amdsmi_shut_down(), AMDSMI_STATUS_SUCCESS);
}

}  // namespace
