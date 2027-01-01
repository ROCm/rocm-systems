// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#include "kfd_ioctl_test_util.h"

#include "rocjitsu/code/builders/instruction_builder.h"
#include "rocjitsu/code/kernel_descriptor_abi.h"
#include "rocjitsu/isa/decoder.h"
#include "rocjitsu/isa/isa_family.h"
#include "rocjitsu/kmd/linux/cwsr.h"
#include "rocjitsu/kmd/linux/kfd_ioctl_utils.h"
#include "rocjitsu/kmd/linux/remote_driver.h"
#include "rocjitsu/kmd/linux/rpc.h"
#include "rocjitsu/kmd/linux/simulated_kfd.h"
#include "rocjitsu/vm/amdgpu/aql/aql_packet_types.h"
#include "rocjitsu/vm/amdgpu/command_processor.h"
#include "rocjitsu/vm/amdgpu/cu/compute_unit.h"
#include "rocjitsu/vm/amdgpu/cu/hwreg.h"
#include "rocjitsu/vm/amdgpu/xcd.h"
#include "rocjitsu/vm/plugins/execution_plugin_group.h"
#include "scoped_temp.h"

#include "rocjitsu/base/rj_compiler.h"
RJ_DIAGNOSTIC_PUSH
RJ_DIAGNOSTIC_IGNORE_PEDANTIC
#include "hsa/amd_hsa_queue.h"
#include "hsa/hsa.h"
RJ_DIAGNOSTIC_POP

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cassert>
#include <cerrno>
#include <chrono>
#include <csignal>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <functional>
#include <future>
#include <limits>
#include <memory>
#include <mutex>
#include <optional>
#include <poll.h>
#include <shared_mutex>
#include <span>
#include <spawn.h>
#include <string>
#include <string_view>
#include <sys/eventfd.h>
#include <sys/mman.h>
#include <sys/prctl.h>
#include <sys/ptrace.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <thread>
#include <tuple>
#include <unistd.h>
#include <utility>
#include <vector>

extern char **environ;

namespace rocjitsu::kfd_test {

constexpr std::string_view kIsolatedProbeEnvironment = "ROCJITSU_KFD_IOCTL_TEST_PROBE";

bool is_isolated_probe(std::string_view name) {
  const char *probe = std::getenv(kIsolatedProbeEnvironment.data());
  return probe != nullptr && probe == name;
}

int run_isolated_test_probe(std::string_view name, std::string_view gtest_name,
                            std::chrono::milliseconds timeout) {
  const std::string environment_prefix = std::string(kIsolatedProbeEnvironment) + "=";
  std::string probe_environment = environment_prefix + std::string(name);
  std::vector<char *> child_environment;
  for (char **entry = environ; entry != nullptr && *entry != nullptr; ++entry) {
    if (!std::string_view(*entry).starts_with(environment_prefix)) {
      child_environment.push_back(*entry);
    }
  }
  child_environment.push_back(probe_environment.data());
  child_environment.push_back(nullptr);

  std::string filter = "--gtest_filter=" + std::string(gtest_name);
  char executable[] = "/proc/self/exe";
  char color[] = "--gtest_color=no";
  std::array<char *, 4> arguments{executable, filter.data(), color, nullptr};
  pid_t child = -1;
  const int spawn_result = ::posix_spawn(&child, executable, nullptr, nullptr, arguments.data(),
                                         child_environment.data());
  if (spawn_result != 0) {
    return -spawn_result;
  }
  return wait_for_child_with_timeout(child, timeout);
}

class KfdIoctlCdna3Test : public KfdIoctlTest {
protected:
  void SetUp() override { SetUpWithConfig(CDNA3_CONFIG_PATH); }
};

TEST_F(KfdIoctlRdna3Test, XnackEnableIsRejectedOnUnsupportedTargets) {
  kfd_ioctl_set_xnack_mode_args mode{1};
  EXPECT_EQ(driver_->ioctl(AMDKFD_IOC_SET_XNACK_MODE, &mode), -EPERM);
  mode.xnack_enabled = -1;
  ASSERT_EQ(driver_->ioctl(AMDKFD_IOC_SET_XNACK_MODE, &mode), 0);
  EXPECT_EQ(mode.xnack_enabled, 0);
}

enum class QueueSaveMode { Runtime, AttachedRuntime, Debugger };

class KfdRuntimeSaveTest : public KfdIoctlTest,
                           public ::testing::WithParamInterface<std::tuple<QueueSaveMode, bool>> {};

TEST_P(KfdRuntimeSaveTest, PreservesQueueOwnershipAndRuntimeHeaders) {
  constexpr uint32_t area_size = 0x10000;
  constexpr uint64_t save_address = 0x600100000ULL;
  const auto [mode, sparse] = GetParam();
  const bool debugger_suspended = mode == QueueSaveMode::Debugger;
  if (mode != QueueSaveMode::Runtime) {
    kfd_ioctl_runtime_enable_args runtime{};
    runtime.mode_mask = KFD_RUNTIME_ENABLE_MODE_ENABLE_MASK;
    ASSERT_EQ(driver_->ioctl(AMDKFD_IOC_RUNTIME_ENABLE, &runtime), 0);
    kfd_ioctl_dbg_trap_args enable{};
    enable.pid = static_cast<uint32_t>(getpid());
    enable.op = KFD_IOC_DBG_TRAP_ENABLE;
    enable.enable.dbg_fd = make_debug_fd();
    ASSERT_EQ(driver_->ioctl(AMDKFD_IOC_DBG_TRAP, &enable), 0);
  }
  auto process = driver_->find_process(driver_->local_process_id());
  std::vector<uint8_t> save(static_cast<size_t>(area_size) * soc_->num_xcds());
  process->map_pages(save_address, save.data(), save.size());
  for (uint32_t xcc = 0; xcc < soc_->num_xcds(); ++xcc) {
    // libhsakmt places the shared debugger region after every XCC save area.
    const std::array<uint32_t, 6> owned = {(soc_->num_xcds() - xcc) * area_size,
                                           4096u * soc_->num_xcds(),
                                           0x70000000u + 4096u * xcc,
                                           6u,
                                           900u + xcc,
                                           0xA5A50000u + xcc};
    std::memcpy(save.data() + xcc * area_size + 4 * sizeof(uint32_t), owned.data(), sizeof(owned));
  }
  alignas(64) std::array<hsa_kernel_dispatch_packet_t, 64> ring{};
  uint64_t read_pointer = 0, write_pointer = 0;
  kfd_ioctl_create_queue_args create{};
  create.gpu_id = kGpuId;
  create.queue_type = KFD_IOC_QUEUE_TYPE_COMPUTE_AQL;
  create.ring_base_address = reinterpret_cast<uint64_t>(ring.data());
  create.ring_size = sizeof(ring);
  create.read_pointer_address = reinterpret_cast<uint64_t>(&read_pointer);
  create.write_pointer_address = reinterpret_cast<uint64_t>(&write_pointer);
  create.ctx_save_restore_address = save_address;
  create.ctx_save_restore_size = area_size;
  create.ctl_stack_size = 4096;
  create.queue_percentage = 100;
  ASSERT_EQ(driver_->ioctl(AMDKFD_IOC_CREATE_QUEUE, &create), 0);
  if (debugger_suspended) {
    // A debugger first inspects newly created queues before they have waves.
    // Completed-queue cleanup must preserve the runtime-owned header too.
    kfd_queue_snapshot_entry entry{};
    kfd_ioctl_dbg_trap_args snapshot{};
    snapshot.pid = static_cast<uint32_t>(getpid());
    snapshot.op = KFD_IOC_DBG_TRAP_GET_QUEUE_SNAPSHOT;
    snapshot.queue_snapshot.exception_mask = KFD_EC_MASK(EC_QUEUE_NEW);
    snapshot.queue_snapshot.snapshot_buf_ptr = reinterpret_cast<uint64_t>(&entry);
    snapshot.queue_snapshot.num_queues = 1;
    snapshot.queue_snapshot.entry_size = sizeof(entry);
    ASSERT_EQ(driver_->ioctl(AMDKFD_IOC_DBG_TRAP, &snapshot), 0);
    uint32_t id = create.queue_id;
    kfd_ioctl_dbg_trap_args suspend{};
    suspend.pid = static_cast<uint32_t>(getpid());
    suspend.op = KFD_IOC_DBG_TRAP_SUSPEND_QUEUES;
    suspend.suspend_queues.queue_array_ptr = reinterpret_cast<uint64_t>(&id);
    suspend.suspend_queues.num_queues = 1;
    const auto before = save;
    ASSERT_EQ(driver_->ioctl(AMDKFD_IOC_DBG_TRAP, &suspend), 1);
    EXPECT_EQ(save, before);
  }
  for (uint32_t xcc = 0; xcc < soc_->num_xcds(); ++xcc) {
    if (sparse && xcc != 1) {
      continue;
    }
    auto *cu = soc_->xcd(xcc)->command_processor()->compute_units().front();
    auto *wave = cu->dispatch_wf(xcc, 0x12340000 + xcc * 4, 16, 4);
    ASSERT_NE(wave, nullptr);
    wave->set_process_id(driver_->local_process_id());
    wave->set_queue_id(create.queue_id);
  }
  kfd_ioctl_dbg_trap_args control{};
  uint32_t queue_id = create.queue_id;
  if (debugger_suspended) {
    kfd_queue_snapshot_entry entry{};
    kfd_ioctl_dbg_trap_args snapshot{};
    snapshot.pid = static_cast<uint32_t>(getpid());
    snapshot.op = KFD_IOC_DBG_TRAP_GET_QUEUE_SNAPSHOT;
    snapshot.queue_snapshot.exception_mask = KFD_EC_MASK(EC_QUEUE_NEW);
    snapshot.queue_snapshot.snapshot_buf_ptr = reinterpret_cast<uint64_t>(&entry);
    snapshot.queue_snapshot.num_queues = 1;
    snapshot.queue_snapshot.entry_size = sizeof(entry);
    ASSERT_EQ(driver_->ioctl(AMDKFD_IOC_DBG_TRAP, &snapshot), 0);
    control.pid = static_cast<uint32_t>(getpid());
    control.op = KFD_IOC_DBG_TRAP_SUSPEND_QUEUES;
    control.suspend_queues.queue_array_ptr = reinterpret_cast<uint64_t>(&queue_id);
    control.suspend_queues.num_queues = 1;
    ASSERT_EQ(driver_->ioctl(AMDKFD_IOC_DBG_TRAP, &control), 1);
    ASSERT_EQ(queue_id, create.queue_id);
    for (uint32_t xcc = 0; xcc < soc_->num_xcds(); ++xcc) {
      if (sparse && xcc != 1) {
        continue;
      }
      const uint64_t area = save_address + static_cast<uint64_t>(xcc) * area_size;
      const uint32_t end = vm_read32(area + 8, driver_->local_process_id());
      ASSERT_GT(end, 64u + 128u);
      ASSERT_EQ(
          vm_write32(area + end - 64 - 128 + 4, 0x12348000u + xcc * 4, driver_->local_process_id()),
          rocjitsu::amdgpu::VmAccessOutcome::Complete);
    }
  }
  kfd_ioctl_get_queue_wave_state_args state{};
  state.queue_id = create.queue_id;
  state.ctl_stack_address = save_address;
  EXPECT_EQ(driver_->ioctl(AMDKFD_IOC_GET_QUEUE_WAVE_STATE, &state),
            debugger_suspended ? 0 : -EINVAL);
  kfd_ioctl_update_queue_args update{};
  update.queue_id = create.queue_id;
  // A null base also pauses the runtime queue, independently of the requested
  // scheduling percentage. Its wave-state query must observe that pause.
  update.queue_percentage = 100;
  ASSERT_EQ(driver_->ioctl(AMDKFD_IOC_UPDATE_QUEUE, &update), 0);
  ASSERT_EQ(driver_->ioctl(AMDKFD_IOC_GET_QUEUE_WAVE_STATE, &state), 0);
  update.ring_base_address = create.ring_base_address;
  update.ring_size = create.ring_size;
  update.queue_percentage = 0;
  ASSERT_EQ(driver_->ioctl(AMDKFD_IOC_UPDATE_QUEUE, &update), 0);
  ASSERT_EQ(driver_->ioctl(AMDKFD_IOC_GET_QUEUE_WAVE_STATE, &state), 0);
  if (sparse) {
    EXPECT_EQ(state.ctl_stack_used_size, 0u);
    EXPECT_EQ(state.save_area_used_size, 0u);
  } else {
    EXPECT_GT(state.ctl_stack_used_size, 0u);
    EXPECT_GT(state.save_area_used_size, 0u);
  }
  for (uint32_t xcc = 0; xcc < soc_->num_xcds(); ++xcc) {
    const uint64_t area = save_address + static_cast<uint64_t>(xcc) * area_size;
    const std::array<uint32_t, 6> owned = {(soc_->num_xcds() - xcc) * area_size,
                                           4096u * soc_->num_xcds(),
                                           0x70000000u + 4096u * xcc,
                                           6u,
                                           900u + xcc,
                                           0xA5A50000u + xcc};
    for (uint32_t i = 0; i < owned.size(); ++i) {
      EXPECT_EQ(vm_read32(area + (4 + i) * sizeof(uint32_t), driver_->local_process_id()), owned[i])
          << "XCC " << xcc << " runtime field " << i;
    }
    if (sparse && xcc != 1) {
      for (uint32_t i = 0; i < 4; ++i) {
        EXPECT_EQ(vm_read32(area + i * sizeof(uint32_t), driver_->local_process_id()), 0u);
      }
      continue;
    }
    constexpr uint32_t kWaveStateOffsetField = 2 * sizeof(uint32_t);
    constexpr uint32_t kSavePrefixBytes = 64;
    constexpr uint32_t kHwregBytes = 32 * sizeof(uint32_t);
    constexpr uint32_t kPcLoOffset = sizeof(uint32_t);
    EXPECT_EQ(vm_read32(area, driver_->local_process_id()) +
                  vm_read32(area + sizeof(uint32_t), driver_->local_process_id()),
              create.ctl_stack_size)
        << "hsaKmtGetQueueInfo computes ControlStackTop from this runtime boundary";
    const uint32_t end = vm_read32(area + kWaveStateOffsetField, driver_->local_process_id());
    ASSERT_GT(end, kSavePrefixBytes + kHwregBytes);
    EXPECT_EQ(vm_read32(area + end - kSavePrefixBytes - kHwregBytes + kPcLoOffset,
                        driver_->local_process_id()),
              (debugger_suspended ? 0x12348000u : 0x12340000u) + xcc * 4);
  }
  if (debugger_suspended) {
    control.op = KFD_IOC_DBG_TRAP_RESUME_QUEUES;
    control.resume_queues.queue_array_ptr = reinterpret_cast<uint64_t>(&queue_id);
    control.resume_queues.num_queues = 1;
    ASSERT_EQ(driver_->ioctl(AMDKFD_IOC_DBG_TRAP, &control), 1);
    for (uint32_t xcc = 0; xcc < soc_->num_xcds(); ++xcc) {
      if (sparse && xcc != 1) {
        continue;
      }
      auto *wave = soc_->xcd(xcc)->command_processor()->compute_units().front()->wf(0);
      ASSERT_NE(wave, nullptr);
      wave->pc += 16;
    }
    ASSERT_EQ(driver_->ioctl(AMDKFD_IOC_GET_QUEUE_WAVE_STATE, &state), 0);
    for (uint32_t xcc = 0; xcc < soc_->num_xcds(); ++xcc) {
      if (sparse && xcc != 1) {
        continue;
      }
      const uint64_t area = save_address + static_cast<uint64_t>(xcc) * area_size;
      const uint32_t end = vm_read32(area + 8, driver_->local_process_id());
      EXPECT_EQ(vm_read32(area + end - 64 - 128 + 4, driver_->local_process_id()),
                0x12348010u + xcc * 4);
    }
  }
  // An alternate output is CPU userspace storage, with no GPU mapping.
  std::vector<uint8_t> output(save.size(), 0xA5);
  const auto source_state = save;
  state.ctl_stack_address = reinterpret_cast<uint64_t>(output.data());
  ASSERT_EQ(driver_->ioctl(AMDKFD_IOC_GET_QUEUE_WAVE_STATE, &state), 0);
  for (uint32_t xcc = 0; xcc < soc_->num_xcds(); ++xcc) {
    const size_t offset = static_cast<size_t>(xcc) * area_size;
    std::array<uint32_t, 10> header{};
    std::memcpy(header.data(), source_state.data() + offset, sizeof(header));
    constexpr size_t kWaveHeaderBytes = 4 * sizeof(uint32_t);
    EXPECT_EQ(std::memcmp(output.data() + offset, header.data(), kWaveHeaderBytes), 0);
    EXPECT_TRUE(std::ranges::all_of(
        std::span(output).subspan(offset + kWaveHeaderBytes, sizeof(header) - kWaveHeaderBytes),
        [](uint8_t byte) { return byte == 0xA5; }));
    EXPECT_EQ(std::memcmp(output.data() + offset + header[0],
                          source_state.data() + offset + header[0], header[1]),
              0);
  }
  state.ctl_stack_address = 1;
  EXPECT_EQ(driver_->ioctl(AMDKFD_IOC_GET_QUEUE_WAVE_STATE, &state), -EFAULT);
  state.ctl_stack_address = save_address;
  // A failed image query must not undo the caller's explicit suspension.
#if !defined(RJ_DISABLE_HOST_FAULT_RECOVERY)
  process->unmap_pages(save_address, save.size());
  EXPECT_EQ(driver_->ioctl(AMDKFD_IOC_GET_QUEUE_WAVE_STATE, &state), -EIO);
#endif
  for (uint32_t xcc = 0; xcc < soc_->num_xcds(); ++xcc) {
    EXPECT_TRUE(soc_->xcd(xcc)->command_processor()->queue_runtime_suspended_for_test(
        create.queue_id, driver_->local_process_id()));
  }
  update.queue_percentage = 100;
  EXPECT_EQ(driver_->ioctl(AMDKFD_IOC_UPDATE_QUEUE, &update), 0);
  EXPECT_EQ(driver_->ioctl(AMDKFD_IOC_GET_QUEUE_WAVE_STATE, &state), -EINVAL);
}

INSTANTIATE_TEST_SUITE_P(QueueOwnership, KfdRuntimeSaveTest,
                         ::testing::Combine(::testing::Values(QueueSaveMode::Runtime,
                                                              QueueSaveMode::AttachedRuntime,
                                                              QueueSaveMode::Debugger),
                                            ::testing::Bool()));

#if !defined(RJ_DISABLE_HOST_FAULT_RECOVERY)
TEST_F(KfdIoctlTest, FailedResumeThenRuntimeSaveUsesCurrentWave) {
  constexpr uint64_t save_address = 0x600100000ULL;
  constexpr uint32_t area_size = 0x10000;
  const uint32_t pid = driver_->local_process_id();
  auto process = driver_->find_process(pid);
  std::vector<uint8_t> save(area_size * soc_->num_xcds());
  process->map_pages(save_address, save.data(), save.size());
  kfd_ioctl_runtime_enable_args runtime{};
  runtime.mode_mask = KFD_RUNTIME_ENABLE_MODE_ENABLE_MASK;
  ASSERT_EQ(driver_->ioctl(AMDKFD_IOC_RUNTIME_ENABLE, &runtime), 0);
  kfd_ioctl_dbg_trap_args enable{};
  enable.pid = static_cast<uint32_t>(getpid());
  enable.op = KFD_IOC_DBG_TRAP_ENABLE;
  enable.enable.dbg_fd = make_debug_fd();
  ASSERT_EQ(driver_->ioctl(AMDKFD_IOC_DBG_TRAP, &enable), 0);
  alignas(64) std::array<uint8_t, 4096> ring{};
  uint64_t read_pointer = 0, write_pointer = 0;
  kfd_ioctl_create_queue_args create{};
  create.gpu_id = kGpuId;
  create.queue_type = KFD_IOC_QUEUE_TYPE_COMPUTE_AQL;
  create.queue_percentage = 100;
  create.ring_base_address = reinterpret_cast<uint64_t>(ring.data());
  create.ring_size = ring.size();
  create.read_pointer_address = reinterpret_cast<uint64_t>(&read_pointer);
  create.write_pointer_address = reinterpret_cast<uint64_t>(&write_pointer);
  create.ctx_save_restore_address = save_address;
  create.ctx_save_restore_size = area_size;
  ASSERT_EQ(driver_->ioctl(AMDKFD_IOC_CREATE_QUEUE, &create), 0);
  auto *cu = soc_->xcd(0)->command_processor()->compute_units().front();
  auto *wave = cu->dispatch_wf(0, 0x12340000, 16, 4);
  ASSERT_NE(wave, nullptr);
  wave->set_process_id(pid);
  wave->set_queue_id(create.queue_id);
  kfd_queue_snapshot_entry entry{};
  kfd_ioctl_dbg_trap_args snapshot{};
  snapshot.pid = getpid();
  snapshot.op = KFD_IOC_DBG_TRAP_GET_QUEUE_SNAPSHOT;
  snapshot.queue_snapshot.exception_mask = KFD_EC_MASK(EC_QUEUE_NEW);
  snapshot.queue_snapshot.snapshot_buf_ptr = reinterpret_cast<uint64_t>(&entry);
  snapshot.queue_snapshot.num_queues = 1;
  snapshot.queue_snapshot.entry_size = sizeof(entry);
  ASSERT_EQ(driver_->ioctl(AMDKFD_IOC_DBG_TRAP, &snapshot), 0);
  uint32_t queue_id = create.queue_id;
  kfd_ioctl_dbg_trap_args control{};
  control.pid = getpid();
  control.op = KFD_IOC_DBG_TRAP_SUSPEND_QUEUES;
  control.suspend_queues.queue_array_ptr = reinterpret_cast<uint64_t>(&queue_id);
  control.suspend_queues.num_queues = 1;
  ASSERT_EQ(driver_->ioctl(AMDKFD_IOC_DBG_TRAP, &control), 1);
  ASSERT_TRUE(wave->debug_suspended());
  process->unmap_pages(save_address, save.size());
  control.op = KFD_IOC_DBG_TRAP_RESUME_QUEUES;
  control.resume_queues.queue_array_ptr = reinterpret_cast<uint64_t>(&queue_id);
  control.resume_queues.num_queues = 1;
  ASSERT_EQ(driver_->ioctl(AMDKFD_IOC_DBG_TRAP, &control), 0);
  ASSERT_FALSE(wave->debug_suspended());
  ASSERT_FALSE(wave->debug_halted());
  process->map_pages(save_address, save.data(), save.size());
  wave->pc = 0x12340100;
  kfd_ioctl_update_queue_args update{};
  update.queue_id = create.queue_id;
  update.ring_base_address = create.ring_base_address;
  update.ring_size = create.ring_size;
  update.queue_percentage = 0;
  ASSERT_EQ(driver_->ioctl(AMDKFD_IOC_UPDATE_QUEUE, &update), 0);
  kfd_ioctl_get_queue_wave_state_args state{};
  state.queue_id = create.queue_id;
  state.ctl_stack_address = save_address;
  ASSERT_EQ(driver_->ioctl(AMDKFD_IOC_GET_QUEUE_WAVE_STATE, &state), 0);
  const uint32_t end = vm_read32(save_address + 8, pid);
  ASSERT_GT(end, 64u + 128u);
  EXPECT_EQ(vm_read32(save_address + end - 64 - 128 + 4, pid), wave->pc);
  EXPECT_FALSE(process->queue_snapshot_map_.at(create.queue_id).debugger_owns_cwsr);
}
#endif

class KfdFatalTrapSaveTest : public KfdIoctlTest, public ::testing::WithParamInterface<bool> {
protected:
  void SetUp() override { SetUpWithConfig(GetParam() ? CDNA5_CONFIG_PATH : CONFIG_PATH); }
};

TEST_P(KfdFatalTrapSaveTest, RuntimeImageContainsTheInterruptedApplicationPc) {
  constexpr uint64_t kContext = 0x600100000ULL;
  constexpr uint32_t kAreaSize = 0x10000;
  const uint64_t application_pc = GetParam() ? 0x0100123456789abcULL : 0x0000123456789abcULL;
  constexpr uint64_t kHandlerPc = 0x600200000ULL;
  auto process = driver_->find_process(driver_->local_process_id());
  std::vector<uint8_t> context(kAreaSize * soc_->num_xcds());
  process->map_pages(kContext, context.data(), context.size());
  alignas(64) std::array<uint8_t, 4096> ring{};
  alignas(4096) amd_queue_v2_t descriptor{};
  process->map_pages(reinterpret_cast<uint64_t>(&descriptor), &descriptor, sizeof(descriptor));
  kfd_ioctl_create_queue_args create{};
  create.gpu_id = GetParam() ? kCdna5GpuId : kGpuId;
  create.queue_type = KFD_IOC_QUEUE_TYPE_COMPUTE_AQL;
  create.queue_percentage = 100;
  create.ring_base_address = reinterpret_cast<uint64_t>(ring.data());
  create.ring_size = ring.size();
  create.read_pointer_address = reinterpret_cast<uint64_t>(&descriptor.read_dispatch_id);
  create.write_pointer_address = reinterpret_cast<uint64_t>(&descriptor.write_dispatch_id);
  create.ctx_save_restore_address = kContext;
  create.ctx_save_restore_size = kAreaSize;
  ASSERT_EQ(driver_->ioctl(AMDKFD_IOC_CREATE_QUEUE, &create), 0);
  auto *cu = soc_->xcd(0)->command_processor()->compute_units().front();
  auto *wave = cu->dispatch_wf(0, kHandlerPc, 16, 4);
  ASSERT_NE(wave, nullptr);
  wave->set_process_id(driver_->local_process_id());
  wave->set_queue_id(create.queue_id);
  wave->set_in_trap_handler(true);
  wave->set_fatal_exception_pending(true);
  wave->set_ttmp(0, static_cast<uint32_t>(application_pc));
  wave->set_ttmp(1, static_cast<uint32_t>(application_pc >> 32) | 0xfe000000u);
  wave->set_trap_saved_exec(5);
  wave->set_exec(0x80000000u);
  kfd_ioctl_update_queue_args update{};
  update.queue_id = create.queue_id;
  update.ring_base_address = create.ring_base_address;
  update.ring_size = create.ring_size;
  update.queue_percentage = 0;
  ASSERT_EQ(driver_->ioctl(AMDKFD_IOC_UPDATE_QUEUE, &update), 0);
  kfd_ioctl_get_queue_wave_state_args state{};
  state.queue_id = create.queue_id;
  state.ctl_stack_address = kContext;
  ASSERT_EQ(driver_->ioctl(AMDKFD_IOC_GET_QUEUE_WAVE_STATE, &state), 0);
  const uint32_t end = vm_read32(kContext + 8, driver_->local_process_id());
  const uint32_t suffix = GetParam() ? 0 : 64;
  const uint32_t hwreg_bytes = (GetParam() ? 128 : 32) * sizeof(uint32_t);
  ASSERT_GT(end, suffix + hwreg_bytes);
  EXPECT_EQ(
      vm_read_unaligned64(kContext + end - suffix - hwreg_bytes + 4, driver_->local_process_id()),
      application_pc);
  EXPECT_EQ(wave->pc, kHandlerPc);
}

INSTANTIATE_TEST_SUITE_P(CdnaLayouts, KfdFatalTrapSaveTest, ::testing::Bool());

TEST_F(KfdIoctlTest, SvmAccessGetTracksEachGpuAndHostVmaReplacement) {
  constexpr size_t kPage = 4096;
  constexpr uint32_t kOtherGpuId = kGpuId + 1;
  auto first_soc = load_standalone_soc(CONFIG_PATH);
  auto second_soc = load_standalone_soc(CONFIG_PATH);
  ASSERT_NE(first_soc, nullptr);
  ASSERT_NE(second_soc, nullptr);
  rocjitsu::SimulatedKfd multi_gpu_driver({first_soc.get(), second_soc.get()},
                                          {kGpuId, kOtherGpuId});
  ASSERT_GE(multi_gpu_driver.open(), 0);
  const auto process = multi_gpu_driver.find_process(multi_gpu_driver.local_process_id());
  ASSERT_NE(process, nullptr);
  void *pages =
      ::mmap(nullptr, 2 * kPage, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
  ASSERT_NE(pages, MAP_FAILED);
  const uint64_t base = reinterpret_cast<uint64_t>(pages);

  alignas(kfd_ioctl_svm_args)
      std::array<std::byte, sizeof(kfd_ioctl_svm_args) + 2 * sizeof(kfd_ioctl_svm_attribute)>
          buffer{};
  auto *svm = reinterpret_cast<kfd_ioctl_svm_args *>(buffer.data());
  auto *attrs = reinterpret_cast<kfd_ioctl_svm_attribute *>(svm + 1);
  const auto request = rocjitsu::ioctl_with_size(AMDKFD_IOC_SVM, buffer.size());
  svm->start_addr = base;
  svm->size = 2 * kPage;
  svm->op = KFD_IOCTL_SVM_OP_SET_ATTR;
  svm->nattr = 2;
  attrs[0] = {KFD_IOCTL_SVM_ATTR_NO_ACCESS, kGpuId};
  attrs[1] = {KFD_IOCTL_SVM_ATTR_ACCESS_IN_PLACE, kOtherGpuId};
  ASSERT_EQ(multi_gpu_driver.ioctl(request, svm), 0);

  const auto query = [&](uint64_t address, size_t size, uint32_t first_mode, uint32_t second_mode) {
    svm->start_addr = address;
    svm->size = size;
    svm->op = KFD_IOCTL_SVM_OP_GET_ATTR;
    svm->nattr = 2;
    attrs[0] = {KFD_IOCTL_SVM_ATTR_ACCESS, kGpuId};
    attrs[1] = {KFD_IOCTL_SVM_ATTR_ACCESS, kOtherGpuId};
    ASSERT_EQ(multi_gpu_driver.ioctl(request, svm), 0);
    EXPECT_EQ(attrs[0].type, first_mode);
    EXPECT_EQ(attrs[0].value, kGpuId);
    EXPECT_EQ(attrs[1].type, second_mode);
    EXPECT_EQ(attrs[1].value, kOtherGpuId);
  };
  query(base + kPage, kPage, KFD_IOCTL_SVM_ATTR_NO_ACCESS, KFD_IOCTL_SVM_ATTR_ACCESS_IN_PLACE);
  EXPECT_FALSE(process->gpu_access_grant(kGpuId, base + kPage, 1).allowed);
  EXPECT_TRUE(process->gpu_access_grant(kOtherGpuId, base + kPage, 1).allowed);

  const std::array replaced{std::pair<uint64_t, uint64_t>{base, kPage}};
  void *mapped = MAP_FAILED;
  multi_gpu_driver.run_host_vma_replacement(replaced, [&] {
    mapped = ::mmap(pages, kPage, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_FIXED,
                    -1, 0);
    return mapped != MAP_FAILED;
  });
  ASSERT_EQ(mapped, pages);
  query(base, kPage, KFD_IOCTL_SVM_ATTR_ACCESS, KFD_IOCTL_SVM_ATTR_ACCESS);
  query(base + kPage, kPage, KFD_IOCTL_SVM_ATTR_NO_ACCESS, KFD_IOCTL_SVM_ATTR_ACCESS_IN_PLACE);
  // The first page is an unregistered gap. Only the second page contributes
  // to this aggregate, so its ACCESS_IN_PLACE survives.
  query(base, 2 * kPage, KFD_IOCTL_SVM_ATTR_NO_ACCESS, KFD_IOCTL_SVM_ATTR_ACCESS_IN_PLACE);
  // ACCESS_IN_PLACE and NO_ACCESS are result types, not query selectors.
  svm->start_addr = base;
  svm->size = kPage;
  svm->nattr = 1;
  for (uint32_t type : {KFD_IOCTL_SVM_ATTR_ACCESS_IN_PLACE, KFD_IOCTL_SVM_ATTR_NO_ACCESS}) {
    attrs[0] = {type, kGpuId};
    EXPECT_EQ(multi_gpu_driver.ioctl(request, svm), -EINVAL);
  }
  // Separate ACCESS and ACCESS_IN_PLACE pages have no shared access mode.
  svm->op = KFD_IOCTL_SVM_OP_SET_ATTR;
  attrs[0] = {KFD_IOCTL_SVM_ATTR_ACCESS, kOtherGpuId};
  ASSERT_EQ(multi_gpu_driver.ioctl(request, svm), 0);
  // GET_ATTR describes SVM registration: another GPU's registered range has
  // no ACCESS bit for this GPU, even while its raw host-page admission remains
  // permissive until an explicit target-GPU denial is installed.
  query(base, kPage, KFD_IOCTL_SVM_ATTR_NO_ACCESS, KFD_IOCTL_SVM_ATTR_ACCESS);
  query(base, 2 * kPage, KFD_IOCTL_SVM_ATTR_NO_ACCESS, KFD_IOCTL_SVM_ATTR_NO_ACCESS);
  EXPECT_TRUE(process->gpu_access_grant(kGpuId, base, 1).allowed);
  EXPECT_FALSE(process->gpu_access_grant(kGpuId, base + kPage, 1).allowed);
  EXPECT_EQ(::munmap(pages, 2 * kPage), 0);
  multi_gpu_driver.close();
}

TEST_F(KfdIoctlTest, RuntimeEnableAndDisable) {
  kfd_ioctl_runtime_enable_args args{};
  args.mode_mask = KFD_RUNTIME_ENABLE_MODE_ENABLE_MASK;
  args.r_debug = 0xfeed'beef;
  args.capabilities_mask = KFD_RUNTIME_ENABLE_CAPS_SUPPORTS_CORE_DUMP_MASK;

  int rc = driver_->ioctl(AMDKFD_IOC_RUNTIME_ENABLE, &args);
  EXPECT_EQ(rc, 0);
  // rocjitsu has no runtime capability to report. The core-dump bit in
  // particular must stay clear so ROCr writes the GPU core itself.
  EXPECT_EQ(args.capabilities_mask, 0u);

  args.mode_mask = 0;
  args.capabilities_mask = KFD_RUNTIME_ENABLE_CAPS_SUPPORTS_CORE_DUMP_MASK;
  rc = driver_->ioctl(AMDKFD_IOC_RUNTIME_ENABLE, &args);
  EXPECT_EQ(rc, 0);
  EXPECT_EQ(args.capabilities_mask, 0u);
}

// hsa_shut_down disables the runtime and a later hsa_init enables it again, so
// the cycle has to repeat. kfd_chardev.c's runtime_enable() refuses any state
// but DISABLED with -EBUSY, and runtime_disable() succeeds from any state.
TEST_F(KfdIoctlTest, RuntimeEnableDisableCycleRepeats) {
  kfd_ioctl_runtime_enable_args enable{};
  enable.mode_mask = KFD_RUNTIME_ENABLE_MODE_ENABLE_MASK;
  kfd_ioctl_runtime_enable_args disable{};

  for (int cycle = 0; cycle < 3; ++cycle) {
    SCOPED_TRACE(cycle);
    EXPECT_EQ(driver_->ioctl(AMDKFD_IOC_RUNTIME_ENABLE, &enable), 0);
    EXPECT_EQ(driver_->ioctl(AMDKFD_IOC_RUNTIME_ENABLE, &enable), -EBUSY);
    EXPECT_EQ(driver_->ioctl(AMDKFD_IOC_RUNTIME_ENABLE, &disable), 0);
    EXPECT_EQ(driver_->ioctl(AMDKFD_IOC_RUNTIME_ENABLE, &disable), 0);
  }
}

// A repeated enable must leave the enabled runtime alone. rocdbgapi treats an
// EC_PROCESS_RUNTIME whose runtime_state did not toggle as a fatal "spurious
// runtime exception", so the refused call must raise no second one.
TEST_F(KfdIoctlTest, RuntimeEnableWhileEnabledReturnsEBUSYWithoutEvent) {
  const auto pid = static_cast<uint32_t>(getpid());

  kfd_ioctl_runtime_enable_args runtime{};
  runtime.mode_mask = KFD_RUNTIME_ENABLE_MODE_ENABLE_MASK | KFD_RUNTIME_ENABLE_MODE_TTMP_SAVE_MASK;
  runtime.r_debug = 0x1000;
  ASSERT_EQ(driver_->ioctl(AMDKFD_IOC_RUNTIME_ENABLE, &runtime), 0);

  const int notifier = make_debug_fd();
  kfd_ioctl_dbg_trap_args attach{};
  attach.pid = pid;
  attach.op = KFD_IOC_DBG_TRAP_ENABLE;
  attach.enable.dbg_fd = notifier;
  attach.enable.exception_mask = KFD_EC_MASK(EC_PROCESS_RUNTIME);
  ASSERT_EQ(driver_->ioctl(AMDKFD_IOC_DBG_TRAP, &attach), 0);

  const auto runtime_info = [&] {
    kfd_runtime_info info{};
    kfd_ioctl_dbg_trap_args query{};
    query.pid = pid;
    query.op = KFD_IOC_DBG_TRAP_QUERY_EXCEPTION_INFO;
    query.query_exception_info.exception_code = EC_PROCESS_RUNTIME;
    query.query_exception_info.info_ptr = reinterpret_cast<uint64_t>(&info);
    query.query_exception_info.info_size = sizeof(info);
    // Like rocdbgapi, consume the exception so the next transition posts again.
    query.query_exception_info.clear_exception = 1;
    EXPECT_EQ(driver_->ioctl(AMDKFD_IOC_DBG_TRAP, &query), 0);
    return info;
  };
  const auto pending_events = [&] {
    uint64_t count = 0;
    return ::read(notifier, &count, sizeof(count)) == static_cast<ssize_t>(sizeof(count));
  };
  EXPECT_FALSE(pending_events());

  kfd_ioctl_runtime_enable_args repeat{};
  repeat.mode_mask = KFD_RUNTIME_ENABLE_MODE_ENABLE_MASK;
  repeat.r_debug = 0x2000;
  EXPECT_EQ(driver_->ioctl(AMDKFD_IOC_RUNTIME_ENABLE, &repeat), -EBUSY);

  EXPECT_FALSE(pending_events());
  kfd_ioctl_dbg_trap_args query_event{};
  query_event.pid = pid;
  query_event.op = KFD_IOC_DBG_TRAP_QUERY_DEBUG_EVENT;
  EXPECT_EQ(driver_->ioctl(AMDKFD_IOC_DBG_TRAP, &query_event), -EAGAIN);

  // The refused call did not replace the state the first enable established.
  kfd_runtime_info info = runtime_info();
  EXPECT_EQ(info.runtime_state, static_cast<uint32_t>(DEBUG_RUNTIME_STATE_ENABLED));
  EXPECT_EQ(info.r_debug, 0x1000u);
  EXPECT_EQ(info.ttmp_setup, 1u);

  // After a disable the next enable is a fresh one, and reports as such.
  kfd_ioctl_runtime_enable_args disable{};
  ASSERT_EQ(driver_->ioctl(AMDKFD_IOC_RUNTIME_ENABLE, &disable), 0);
  EXPECT_TRUE(pending_events());
  info = runtime_info();
  EXPECT_EQ(info.runtime_state, static_cast<uint32_t>(DEBUG_RUNTIME_STATE_DISABLED));

  ASSERT_EQ(driver_->ioctl(AMDKFD_IOC_RUNTIME_ENABLE, &repeat), 0);
  EXPECT_TRUE(pending_events());
  info = runtime_info();
  EXPECT_EQ(info.runtime_state, static_cast<uint32_t>(DEBUG_RUNTIME_STATE_ENABLED));
  EXPECT_EQ(info.r_debug, 0x2000u);
  EXPECT_EQ(info.ttmp_setup, 0u);
}

// kfd_chardev.c checks the runtime state before it looks at the queues, so a
// runtime that came up first answers -EBUSY even though queues now exist, while
// a disabled runtime with queues already running answers -EEXIST.
TEST_F(KfdIoctlTest, RuntimeEnableWithActiveQueuesFollowsKfdPrecedence) {
  alignas(4096) std::array<std::byte, 8192> ring{};
  alignas(64) std::array<uint64_t, 8> ptrs{};
  kfd_ioctl_create_queue_args queue{};
  queue.gpu_id = kGpuId;
  queue.queue_type = KFD_IOC_QUEUE_TYPE_COMPUTE_AQL;
  queue.ring_base_address = reinterpret_cast<uint64_t>(ring.data());
  queue.ring_size = static_cast<uint32_t>(ring.size());
  queue.read_pointer_address = reinterpret_cast<uint64_t>(&ptrs[0]);
  queue.write_pointer_address = reinterpret_cast<uint64_t>(&ptrs[1]);
  queue.queue_percentage = 100;
  kfd_ioctl_destroy_queue_args destroy{};
  kfd_ioctl_runtime_enable_args enable{};
  enable.mode_mask = KFD_RUNTIME_ENABLE_MODE_ENABLE_MASK;
  kfd_ioctl_runtime_enable_args disable{};

  ASSERT_EQ(driver_->ioctl(AMDKFD_IOC_CREATE_QUEUE, &queue), 0);
  EXPECT_EQ(driver_->ioctl(AMDKFD_IOC_RUNTIME_ENABLE, &enable), -EEXIST);
  destroy.queue_id = queue.queue_id;
  ASSERT_EQ(driver_->ioctl(AMDKFD_IOC_DESTROY_QUEUE, &destroy), 0);

  ASSERT_EQ(driver_->ioctl(AMDKFD_IOC_RUNTIME_ENABLE, &enable), 0);
  ASSERT_EQ(driver_->ioctl(AMDKFD_IOC_CREATE_QUEUE, &queue), 0);
  EXPECT_EQ(driver_->ioctl(AMDKFD_IOC_RUNTIME_ENABLE, &enable), -EBUSY);
  destroy.queue_id = queue.queue_id;
  ASSERT_EQ(driver_->ioctl(AMDKFD_IOC_DESTROY_QUEUE, &destroy), 0);
  EXPECT_EQ(driver_->ioctl(AMDKFD_IOC_RUNTIME_ENABLE, &disable), 0);
}

// kfd_ioctl() answers -ENOTTY for a number outside its command table. The old
// default case reported success, which hid every command rocjitsu lacks.
TEST_F(KfdIoctlTest, UnknownIoctlNumberReturnsENOTTY) {
  std::array<uint64_t, 32> payload{};
  for (const unsigned nr : {0x00u, 0x7fu, 0x88u, 0xffu}) {
    SCOPED_TRACE(nr);
    EXPECT_EQ(driver_->ioctl(AMDKFD_IOWR(nr, kfd_ioctl_get_version_args), payload.data()), -ENOTTY);
  }
}

// Commands the real KFD serves but rocjitsu does not model. libhsakmt maps
// -ENOTTY to HSAKMT_STATUS_NOT_SUPPORTED, e.g. for the secondary KFD context
// (CREATE_PROCESS) and PC sampling capability queries, and nothing in ROCr's
// normal init, HIP or debugger flows issues them.
TEST_F(KfdIoctlTest, UnimplementedKfdCommandsReturnENOTTY) {
  for (const unsigned long request :
       {AMDKFD_IOC_GET_PROCESS_APERTURES, AMDKFD_IOC_SMI_EVENTS, AMDKFD_IOC_CRIU_OP,
        AMDKFD_IOC_CREATE_PROCESS, AMDKFD_IOC_CROSS_MEMORY_COPY, AMDKFD_IOC_RLC_SPM,
        AMDKFD_IOC_PC_SAMPLE, AMDKFD_IOC_PROFILER, AMDKFD_IOC_AIS_OP}) {
    SCOPED_TRACE(request);
    std::vector<uint64_t> payload((rocjitsu::ioctl_arg_size(request) + 7) / 8);
    EXPECT_EQ(driver_->ioctl(request, payload.data()), -ENOTTY);
  }
}

// The legacy debugger interface is a stub in kfd_chardev.c that fails with
// -EPERM for every caller.
TEST_F(KfdIoctlTest, DeprecatedDbgIoctlsReturnEPERM) {
  for (const unsigned long request :
       {AMDKFD_IOC_DBG_REGISTER_DEPRECATED, AMDKFD_IOC_DBG_UNREGISTER_DEPRECATED,
        AMDKFD_IOC_DBG_ADDRESS_WATCH_DEPRECATED, AMDKFD_IOC_DBG_WAVE_CONTROL_DEPRECATED}) {
    SCOPED_TRACE(request);
    std::vector<uint64_t> payload((rocjitsu::ioctl_arg_size(request) + 7) / 8);
    EXPECT_EQ(driver_->ioctl(request, payload.data()), -EPERM);
  }
}

// Models the interposer's fd lifecycle: the primary KFD fd plus every dup each
// hold one open reference, so the process must survive until the LAST fd is
// closed, not the first. retain_local_open() is what the interposer calls when
// it tracks a dup; close() is what it calls per fd close.
TEST_F(KfdIoctlTest, OpenRefcountSurvivesDupThenPrimaryClose) {
  // SetUp() already performed the primary open().
  EXPECT_EQ(driver_->local_open_ref_count(), 1u);

  // Two dups of the KFD fd. Each retain must succeed while the process is live.
  EXPECT_TRUE(driver_->retain_local_open());
  EXPECT_TRUE(driver_->retain_local_open());
  EXPECT_EQ(driver_->local_open_ref_count(), 3u);

  // Closing the primary fd first must NOT tear the process down.
  driver_->close();
  EXPECT_EQ(driver_->local_open_ref_count(), 2u);

  // Closing the first dup: still alive.
  driver_->close();
  EXPECT_EQ(driver_->local_open_ref_count(), 1u);

  // Closing the last dup: now the process is destroyed.
  driver_->close();
  EXPECT_EQ(driver_->local_open_ref_count(), 0u);

  // Re-open so the fixture's TearDown close() is balanced.
  ASSERT_GE(driver_->open(), 0);
}

// --- AMDKFD_IOC_DBG_TRAP dispatch skeleton (self-debug in local mode) ---

TEST_F(KfdIoctlTest, DbgTrapUnknownPidReturnsESRCH) {
  kfd_ioctl_dbg_trap_args args{};
  args.pid = 0x7fffffff; // a pid that maps to no emulated process
  args.op = KFD_IOC_DBG_TRAP_ENABLE;
  EXPECT_EQ(driver_->ioctl(AMDKFD_IOC_DBG_TRAP, &args), -ESRCH);
}

TEST_F(KfdIoctlTest, DbgTrapInvalidPidReturnsESRCH) {
  kfd_ioctl_dbg_trap_args args{};
  args.pid = UINT32_MAX;
  args.op = KFD_IOC_DBG_TRAP_ENABLE;
  EXPECT_EQ(driver_->ioctl(AMDKFD_IOC_DBG_TRAP, &args), -ESRCH);
}

TEST_F(KfdIoctlTest, DbgTrapOpBeforeEnableReturnsEINVAL) {
  kfd_ioctl_dbg_trap_args args{};
  args.pid = static_cast<uint32_t>(getpid());
  args.op = KFD_IOC_DBG_TRAP_SET_EXCEPTIONS_ENABLED;
  EXPECT_EQ(driver_->ioctl(AMDKFD_IOC_DBG_TRAP, &args), -EINVAL);
}

TEST_F(KfdIoctlTest, DbgTrapBareDisableReturnsEINVAL) {
  // DISABLE with no active session has nothing to tear down. The by-pid gate's
  // DISABLE exemption only skips the cross-process authorization check, not the
  // session-enabled requirement, so a bare DISABLE is still rejected with
  // EINVAL like any other non-ENABLE op on a disabled session.
  kfd_ioctl_dbg_trap_args dis{};
  dis.pid = static_cast<uint32_t>(getpid());
  dis.op = KFD_IOC_DBG_TRAP_DISABLE;
  EXPECT_EQ(driver_->ioctl(AMDKFD_IOC_DBG_TRAP, &dis), -EINVAL);
}

TEST_F(KfdIoctlTest, DbgTrapEnablePopulatesRuntimeInfoThenDisable) {
  // ROCr's runtime-enable must have run for the session to report ENABLED.
  kfd_ioctl_runtime_enable_args rt{};
  rt.mode_mask = KFD_RUNTIME_ENABLE_MODE_ENABLE_MASK | KFD_RUNTIME_ENABLE_MODE_TTMP_SAVE_MASK;
  rt.r_debug = 0xcafef00d;
  ASSERT_EQ(driver_->ioctl(AMDKFD_IOC_RUNTIME_ENABLE, &rt), 0);

  kfd_runtime_info info{};
  info.runtime_state = 0xdeadbeef; // sentinel the driver must overwrite
  kfd_ioctl_dbg_trap_args args{};
  args.pid = static_cast<uint32_t>(getpid());
  args.op = KFD_IOC_DBG_TRAP_ENABLE;
  args.enable.dbg_fd = make_debug_fd();
  args.enable.rinfo_ptr = reinterpret_cast<uint64_t>(&info);
  args.enable.rinfo_size = sizeof(info);

  int enabled = -1;
  auto enable = [&] {
    pthread_cancel(pthread_self());
    enabled = driver_->ioctl(AMDKFD_IOC_DBG_TRAP, &args);
    pthread_testcancel();
  };
  pthread_t thread{};
  ASSERT_EQ(pthread_create(
                &thread, nullptr,
                [](void *arg) -> void * {
                  (*static_cast<decltype(enable) *>(arg))();
                  return nullptr;
                },
                &enable),
            0);
  void *result = nullptr;
  ASSERT_EQ(pthread_join(thread, &result), 0);
  EXPECT_EQ(result, PTHREAD_CANCELED);
  EXPECT_EQ(enabled, 0);
  EXPECT_EQ(args.enable.rinfo_size, sizeof(kfd_runtime_info));
  EXPECT_EQ(info.runtime_state, static_cast<uint32_t>(DEBUG_RUNTIME_STATE_ENABLED));
  EXPECT_EQ(info.r_debug, 0xcafef00dULL);
  EXPECT_EQ(info.ttmp_setup, 1u);

  kfd_ioctl_dbg_trap_args dis{};
  dis.pid = static_cast<uint32_t>(getpid());
  dis.op = KFD_IOC_DBG_TRAP_DISABLE;
  EXPECT_EQ(driver_->ioctl(AMDKFD_IOC_DBG_TRAP, &dis), 0);
}

TEST_F(KfdIoctlTest, DbgTrapDoubleEnableReturnsEALREADY) {
  kfd_ioctl_dbg_trap_args args{};
  args.pid = static_cast<uint32_t>(getpid());
  args.op = KFD_IOC_DBG_TRAP_ENABLE;
  args.enable.dbg_fd = make_debug_fd();
  ASSERT_EQ(driver_->ioctl(AMDKFD_IOC_DBG_TRAP, &args), 0);
  EXPECT_EQ(driver_->ioctl(AMDKFD_IOC_DBG_TRAP, &args), -EALREADY);
}

// Hammers ENABLE/DISABLE on one session from many threads to exercise
// debug_sessions_mutex_ under ThreadSanitizer. Races are legitimate: a losing ENABLE
// sees EALREADY and a losing DISABLE sees EINVAL. The invariant is that the
// driver serializes them without a data race or torn session state — every call
// returns one of the well-defined codes, never a crash or a bogus errno. Uses
// self-debug (target pid == getpid()) so the whole cycle stays on debug_sessions_mutex_
// and runtime_mutex_. The session retains its own reference, so a single
// shared eventfd can back every ENABLE.
TEST_F(KfdIoctlTest, DbgTrapConcurrentEnableDisableIsRaceFree) {
  const int fd = make_debug_fd();
  const auto pid = static_cast<uint32_t>(getpid());
  constexpr int kThreads = 8;
  constexpr int kIters = 250;

  std::vector<std::thread> threads;
  threads.reserve(kThreads);
  for (int t = 0; t < kThreads; ++t) {
    threads.emplace_back([&, t] {
      for (int i = 0; i < kIters; ++i) {
        if ((t + i) & 1) {
          kfd_ioctl_dbg_trap_args en{};
          en.pid = pid;
          en.op = KFD_IOC_DBG_TRAP_ENABLE;
          en.enable.dbg_fd = fd;
          const int rc = driver_->ioctl(AMDKFD_IOC_DBG_TRAP, &en);
          EXPECT_TRUE(rc == 0 || rc == -EALREADY) << "enable rc=" << rc;
        } else {
          kfd_ioctl_dbg_trap_args dis{};
          dis.pid = pid;
          dis.op = KFD_IOC_DBG_TRAP_DISABLE;
          const int rc = driver_->ioctl(AMDKFD_IOC_DBG_TRAP, &dis);
          EXPECT_TRUE(rc == 0 || rc == -EINVAL) << "disable rc=" << rc;
        }
      }
    });
  }
  for (auto &th : threads) {
    th.join();
  }
}

TEST_F(KfdIoctlTest, DbgTrapEnableBadFdReturnsEBADF) {
  // kfd_dbg_trap_enable() fails with -EBADF when it cannot fget(dbg_fd); an
  // unusable notification target must not be stored on the session.
  kfd_ioctl_dbg_trap_args args{};
  args.pid = static_cast<uint32_t>(getpid());
  args.op = KFD_IOC_DBG_TRAP_ENABLE;
  args.enable.dbg_fd = KFD_INVALID_FD;
  EXPECT_EQ(driver_->ioctl(AMDKFD_IOC_DBG_TRAP, &args), -EBADF);

  // The rejected enable left the session disabled, so a follow-up op is refused
  // with -EINVAL rather than admitted against a half-initialized session.
  kfd_ioctl_dbg_trap_args after{};
  after.pid = static_cast<uint32_t>(getpid());
  after.op = KFD_IOC_DBG_TRAP_SET_EXCEPTIONS_ENABLED;
  EXPECT_EQ(driver_->ioctl(AMDKFD_IOC_DBG_TRAP, &after), -EINVAL);
}

// The driver signals the notifier to wake the debugger, so a read-only
// descriptor is an unusable target even though it is a valid open fd. ENABLE
// validates the access mode (fcntl F_GETFL) and rejects a non-writable fd with
// -EBADF, matching a closed one; it must not be stored on the session.
TEST_F(KfdIoctlTest, DbgTrapEnableReadOnlyFdReturnsEBADF) {
  const int ro_fd = ::open("/dev/null", O_RDONLY | O_CLOEXEC);
  ASSERT_GE(ro_fd, 0);
  debug_fds_.push_back(ro_fd); // closed in TearDown

  kfd_ioctl_dbg_trap_args args{};
  args.pid = static_cast<uint32_t>(getpid());
  args.op = KFD_IOC_DBG_TRAP_ENABLE;
  args.enable.dbg_fd = static_cast<uint32_t>(ro_fd);
  EXPECT_EQ(driver_->ioctl(AMDKFD_IOC_DBG_TRAP, &args), -EBADF);

  // The rejected enable left the session disabled.
  kfd_ioctl_dbg_trap_args after{};
  after.pid = static_cast<uint32_t>(getpid());
  after.op = KFD_IOC_DBG_TRAP_SET_EXCEPTIONS_ENABLED;
  EXPECT_EQ(driver_->ioctl(AMDKFD_IOC_DBG_TRAP, &after), -EINVAL);
}

TEST_F(KfdIoctlTest, DbgTrapEnableAcceptsPrimaryKfdDescriptor) {
  constexpr uint64_t kException = KFD_EC_MASK(EC_QUEUE_WAVE_TRAP);
  alignas(rocjitsu::amdgpu::kAqlPacketBytes) std::array<uint8_t, 4096> ring{};
  uint64_t read_pointer = 0;
  uint64_t write_pointer = 0;
  kfd_ioctl_create_queue_args create{};
  create.gpu_id = kGpuId;
  create.queue_type = KFD_IOC_QUEUE_TYPE_COMPUTE_AQL;
  create.ring_base_address = reinterpret_cast<uint64_t>(ring.data());
  create.ring_size = static_cast<uint32_t>(ring.size());
  create.read_pointer_address = reinterpret_cast<uint64_t>(&read_pointer);
  create.write_pointer_address = reinterpret_cast<uint64_t>(&write_pointer);
  ASSERT_EQ(driver_->ioctl(AMDKFD_IOC_CREATE_QUEUE, &create), 0);

  pollfd pfd{kfd_fd_, POLLIN, 0};
  ASSERT_EQ(::poll(&pfd, 1, 0), 0);

  kfd_ioctl_dbg_trap_args enable{};
  enable.pid = static_cast<uint32_t>(getpid());
  enable.op = KFD_IOC_DBG_TRAP_ENABLE;
  enable.enable.dbg_fd = static_cast<uint32_t>(kfd_fd_);
  enable.enable.exception_mask = kException;
  ASSERT_EQ(driver_->ioctl(AMDKFD_IOC_DBG_TRAP, &enable), 0);

  kfd_queue_snapshot_entry snapshot_entry{};
  kfd_ioctl_dbg_trap_args snapshot{};
  snapshot.pid = static_cast<uint32_t>(getpid());
  snapshot.op = KFD_IOC_DBG_TRAP_GET_QUEUE_SNAPSHOT;
  snapshot.queue_snapshot.exception_mask = KFD_EC_MASK(EC_QUEUE_NEW);
  snapshot.queue_snapshot.snapshot_buf_ptr = reinterpret_cast<uint64_t>(&snapshot_entry);
  snapshot.queue_snapshot.num_queues = 1;
  snapshot.queue_snapshot.entry_size = sizeof(snapshot_entry);
  ASSERT_EQ(driver_->ioctl(AMDKFD_IOC_DBG_TRAP, &snapshot), 0);
  ASSERT_EQ(::poll(&pfd, 1, 0), 0);

  ASSERT_TRUE(driver_->notify_debug_event_for_testing(create.queue_id, kException,
                                                      /*retain_on_rejection=*/false));
  ASSERT_EQ(::poll(&pfd, 1, 1000), 1);
  uint64_t notifications = 0;
  ASSERT_EQ(::read(kfd_fd_, &notifications, sizeof(notifications)),
            static_cast<ssize_t>(sizeof(notifications)));
  EXPECT_EQ(notifications, 1u);

  kfd_ioctl_dbg_trap_args query{};
  query.pid = static_cast<uint32_t>(getpid());
  query.op = KFD_IOC_DBG_TRAP_QUERY_DEBUG_EVENT;
  query.query_debug_event.exception_mask = kException;
  ASSERT_EQ(driver_->ioctl(AMDKFD_IOC_DBG_TRAP, &query), 0);
  EXPECT_EQ(query.query_debug_event.queue_id, create.queue_id);
  EXPECT_EQ(query.query_debug_event.exception_mask, kException);

  kfd_ioctl_dbg_trap_args disable{};
  disable.pid = static_cast<uint32_t>(getpid());
  disable.op = KFD_IOC_DBG_TRAP_DISABLE;
  EXPECT_EQ(driver_->ioctl(AMDKFD_IOC_DBG_TRAP, &disable), 0);
}

TEST_F(KfdIoctlTest, DbgTrapNotificationFallsBackWhenClone3IsUnavailable) {
  constexpr uint64_t kException = KFD_EC_MASK(EC_QUEUE_WAVE_TRAP);
  alignas(rocjitsu::amdgpu::kAqlPacketBytes) std::array<uint8_t, 4096> ring{};
  uint64_t read_pointer = 0;
  uint64_t write_pointer = 0;
  kfd_ioctl_create_queue_args create{};
  create.gpu_id = kGpuId;
  create.queue_type = KFD_IOC_QUEUE_TYPE_COMPUTE_AQL;
  create.ring_base_address = reinterpret_cast<uint64_t>(ring.data());
  create.ring_size = static_cast<uint32_t>(ring.size());
  create.read_pointer_address = reinterpret_cast<uint64_t>(&read_pointer);
  create.write_pointer_address = reinterpret_cast<uint64_t>(&write_pointer);
  ASSERT_EQ(driver_->ioctl(AMDKFD_IOC_CREATE_QUEUE, &create), 0);

  const int notifier = eventfd(0, EFD_CLOEXEC | EFD_NONBLOCK);
  ASSERT_GE(notifier, 0);
  debug_fds_.push_back(notifier);
  kfd_ioctl_dbg_trap_args enable{};
  enable.pid = static_cast<uint32_t>(getpid());
  enable.op = KFD_IOC_DBG_TRAP_ENABLE;
  enable.enable.dbg_fd = static_cast<uint32_t>(notifier);
  enable.enable.exception_mask = kException;
  ASSERT_EQ(driver_->ioctl(AMDKFD_IOC_DBG_TRAP, &enable), 0);

  kfd_queue_snapshot_entry snapshot_entry{};
  kfd_ioctl_dbg_trap_args snapshot{};
  snapshot.pid = static_cast<uint32_t>(getpid());
  snapshot.op = KFD_IOC_DBG_TRAP_GET_QUEUE_SNAPSHOT;
  snapshot.queue_snapshot.exception_mask = KFD_EC_MASK(EC_QUEUE_NEW);
  snapshot.queue_snapshot.snapshot_buf_ptr = reinterpret_cast<uint64_t>(&snapshot_entry);
  snapshot.queue_snapshot.num_queues = 1;
  snapshot.queue_snapshot.entry_size = sizeof(snapshot_entry);
  ASSERT_EQ(driver_->ioctl(AMDKFD_IOC_DBG_TRAP, &snapshot), 0);

  struct CloneFailures {
    int clone3_error;
    std::optional<int> clone_pidfd_error;
  };
  for (const auto &[clone3_error, clone_pidfd_error] :
       std::array{CloneFailures{ENOSYS, std::nullopt}, CloneFailures{EPERM, std::nullopt},
                  CloneFailures{ENOSYS, EINVAL}}) {
    driver_->set_debug_notification_clone3_error_for_testing(clone3_error);
    driver_->set_debug_notification_clone_pidfd_error_for_testing(clone_pidfd_error);
    ASSERT_TRUE(driver_->notify_debug_event_for_testing(create.queue_id, kException,
                                                        /*retain_on_rejection=*/false));
    uint64_t notifications = 0;
    ASSERT_EQ(::read(notifier, &notifications, sizeof(notifications)),
              static_cast<ssize_t>(sizeof(notifications)));
    EXPECT_EQ(notifications, 1u);

    kfd_ioctl_dbg_trap_args query{};
    query.pid = static_cast<uint32_t>(getpid());
    query.op = KFD_IOC_DBG_TRAP_QUERY_DEBUG_EVENT;
    query.query_debug_event.exception_mask = kException;
    ASSERT_EQ(driver_->ioctl(AMDKFD_IOC_DBG_TRAP, &query), 0);
    EXPECT_EQ(query.query_debug_event.queue_id, create.queue_id);
    EXPECT_EQ(query.query_debug_event.exception_mask, kException);

    int status = 0;
    errno = 0;
    EXPECT_EQ(::waitpid(-1, &status, WNOHANG | __WCLONE), -1);
    EXPECT_EQ(errno, ECHILD);
  }
  driver_->set_debug_notification_clone3_error_for_testing(std::nullopt);
  driver_->set_debug_notification_clone_pidfd_error_for_testing(std::nullopt);
}

TEST_F(KfdIoctlTest, DbgTrapNotificationWriterStaysOutsidePtraceDomain) {
  constexpr uint64_t kException = KFD_EC_MASK(EC_QUEUE_WAVE_TRAP);
  alignas(rocjitsu::amdgpu::kAqlPacketBytes) std::array<uint8_t, 4096> ring{};
  uint64_t read_pointer = 0;
  uint64_t write_pointer = 0;
  kfd_ioctl_create_queue_args create{};
  create.gpu_id = kGpuId;
  create.queue_type = KFD_IOC_QUEUE_TYPE_COMPUTE_AQL;
  create.ring_base_address = reinterpret_cast<uint64_t>(ring.data());
  create.ring_size = static_cast<uint32_t>(ring.size());
  create.read_pointer_address = reinterpret_cast<uint64_t>(&read_pointer);
  create.write_pointer_address = reinterpret_cast<uint64_t>(&write_pointer);
  ASSERT_EQ(driver_->ioctl(AMDKFD_IOC_CREATE_QUEUE, &create), 0);

  const int notifier = eventfd(0, EFD_CLOEXEC | EFD_NONBLOCK);
  ASSERT_GE(notifier, 0);
  debug_fds_.push_back(notifier);
  kfd_ioctl_dbg_trap_args enable{};
  enable.pid = static_cast<uint32_t>(getpid());
  enable.op = KFD_IOC_DBG_TRAP_ENABLE;
  enable.enable.dbg_fd = static_cast<uint32_t>(notifier);
  enable.enable.exception_mask = kException;
  ASSERT_EQ(driver_->ioctl(AMDKFD_IOC_DBG_TRAP, &enable), 0);

  kfd_queue_snapshot_entry snapshot_entry{};
  kfd_ioctl_dbg_trap_args snapshot{};
  snapshot.pid = static_cast<uint32_t>(getpid());
  snapshot.op = KFD_IOC_DBG_TRAP_GET_QUEUE_SNAPSHOT;
  snapshot.queue_snapshot.exception_mask = KFD_EC_MASK(EC_QUEUE_NEW);
  snapshot.queue_snapshot.snapshot_buf_ptr = reinterpret_cast<uint64_t>(&snapshot_entry);
  snapshot.queue_snapshot.num_queues = 1;
  snapshot.queue_snapshot.entry_size = sizeof(snapshot_entry);
  ASSERT_EQ(driver_->ioctl(AMDKFD_IOC_DBG_TRAP, &snapshot), 0);

  int control[2];
  ASSERT_EQ(::socketpair(AF_UNIX, SOCK_STREAM | SOCK_CLOEXEC, 0, control), 0);
  const pid_t tracer = ::fork();
  ASSERT_GE(tracer, 0);
  if (tracer == 0) {
    ::close(control[0]);
    char command = 0;
    if (::read(control[1], &command, sizeof(command)) != sizeof(command)) {
      _exit(2);
    }
    const pid_t tracee = getppid();
    const long options = PTRACE_O_TRACECLONE | PTRACE_O_TRACEFORK | PTRACE_O_TRACEVFORK;
    int attach_error = 0;
    if (::ptrace(PTRACE_SEIZE, tracee, nullptr, options) != 0) {
      attach_error = errno;
    }
    if (::write(control[1], &attach_error, sizeof(attach_error)) != sizeof(attach_error) ||
        attach_error != 0) {
      _exit(attach_error == 0 ? 3 : 0);
    }

    bool saw_helper = false;
    bool parent_done = false;
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(2);
    while (!parent_done && std::chrono::steady_clock::now() < deadline) {
      pollfd ready{control[1], POLLIN, 0};
      if (::poll(&ready, 1, 10) == 1) {
        if (::read(control[1], &command, sizeof(command)) == sizeof(command)) {
          parent_done = true;
        }
      }
      int status = 0;
      pid_t stopped = -1;
      while ((stopped = ::waitpid(-1, &status, WNOHANG | __WALL)) > 0) {
        saw_helper = true;
        if (WIFSTOPPED(status)) {
          static_cast<void>(::ptrace(PTRACE_CONT, stopped, nullptr, nullptr));
        }
      }
    }

    if (::ptrace(PTRACE_INTERRUPT, tracee, nullptr, nullptr) == 0) {
      int status = 0;
      while (::waitpid(tracee, &status, __WALL) < 0 && errno == EINTR) {
      }
      static_cast<void>(::ptrace(PTRACE_DETACH, tracee, nullptr, nullptr));
    }
    const int observed = saw_helper ? 1 : 0;
    if (::write(control[1], &observed, sizeof(observed)) != sizeof(observed)) {
      _exit(5);
    }
    ::close(control[1]);
    _exit(parent_done ? 0 : 4);
  }

  ChildProcessGuard tracer_guard(tracer);
  ::close(control[1]);
  ASSERT_EQ(::prctl(PR_SET_PTRACER, tracer), 0);
  const char start = 1;
  ASSERT_EQ(::write(control[0], &start, sizeof(start)), sizeof(start));
  int attach_error = 0;
  ASSERT_EQ(::read(control[0], &attach_error, sizeof(attach_error)), sizeof(attach_error));
  if (attach_error != 0) {
    int status = 0;
    ASSERT_EQ(::waitpid(tracer, &status, 0), tracer);
    tracer_guard.release();
    ::close(control[0]);
    GTEST_SKIP() << "ptrace unavailable: " << strerror(attach_error);
  }

  EXPECT_TRUE(driver_->notify_debug_event_for_testing(create.queue_id, kException,
                                                      /*retain_on_rejection=*/false));
  const char done = 1;
  ASSERT_EQ(::write(control[0], &done, sizeof(done)), sizeof(done));
  int observed = -1;
  ASSERT_EQ(::read(control[0], &observed, sizeof(observed)), sizeof(observed));
  EXPECT_EQ(observed, 0) << "notification helper entered the debugger's ptrace domain";
  static_cast<void>(::prctl(PR_SET_PTRACER, 0));
  int status = 0;
  ASSERT_EQ(::waitpid(tracer, &status, 0), tracer);
  EXPECT_TRUE(WIFEXITED(status));
  EXPECT_EQ(WEXITSTATUS(status), 0);
  tracer_guard.release();
  ::close(control[0]);
}

TEST_F(KfdIoctlTest, DbgTrapDirectWakeSurvivesQueryBeforeCommit) {
  expect_queue_wakeup_after_early_query(false);
}

TEST_F(KfdIoctlTest, DbgTrapRetryWakeSurvivesQueryBeforeCommit) {
  expect_queue_wakeup_after_early_query(true);
}

TEST_F(KfdIoctlTest, DbgTrapProcessEventAfterEarlyQueryAndCommitGetsNewWake) {
  expect_process_notification_after_early_query(false);
}

TEST_F(KfdIoctlTest, DbgTrapProcessEventBetweenEarlyQueryAndCommitGetsNewWake) {
  expect_process_notification_after_early_query(true);
}

TEST_F(KfdIoctlTest, DbgTrapProcessEventAfterEarlyInfoClearGetsNewWake) {
  expect_process_notification_after_early_query(false, true);
}

TEST_F(KfdIoctlTest, DbgTrapQueueNewSurvivesFailedWake) {
  const int notifier = make_debug_fd();
  kfd_ioctl_dbg_trap_args enable{};
  enable.pid = static_cast<uint32_t>(getpid());
  enable.op = KFD_IOC_DBG_TRAP_ENABLE;
  enable.enable.dbg_fd = notifier;
  ASSERT_EQ(driver_->ioctl(AMDKFD_IOC_DBG_TRAP, &enable), 0);
  alignas(rocjitsu::amdgpu::kAqlPacketBytes) std::array<uint8_t, 4096> ring{};
  uint64_t read_pointer = 0;
  uint64_t write_pointer = 0;
  kfd_ioctl_create_queue_args create{};
  create.gpu_id = kGpuId;
  create.queue_type = KFD_IOC_QUEUE_TYPE_COMPUTE_AQL;
  create.ring_base_address = reinterpret_cast<uint64_t>(ring.data());
  create.ring_size = ring.size();
  create.read_pointer_address = reinterpret_cast<uint64_t>(&read_pointer);
  create.write_pointer_address = reinterpret_cast<uint64_t>(&write_pointer);
  ASSERT_EQ(driver_->ioctl(AMDKFD_IOC_CREATE_QUEUE, &create), 0);
  const uint64_t saturated = std::numeric_limits<uint64_t>::max() - 1;
  ASSERT_EQ(::write(notifier, &saturated, sizeof(saturated)),
            static_cast<ssize_t>(sizeof(saturated)));
  kfd_ioctl_dbg_trap_args exceptions{};
  exceptions.pid = enable.pid;
  exceptions.op = KFD_IOC_DBG_TRAP_SET_EXCEPTIONS_ENABLED;
  exceptions.set_exceptions_enabled.exception_mask = KFD_EC_MASK(EC_QUEUE_NEW);
  driver_->set_debug_notification_result_hook_for_testing([&](bool delivered) {
    EXPECT_FALSE(delivered);
    driver_->set_debug_notifier_dup_error_for_testing(EMFILE);
  });
  EXPECT_EQ(driver_->ioctl(AMDKFD_IOC_DBG_TRAP, &exceptions), -EAGAIN);
  driver_->set_debug_notification_result_hook_for_testing({});
  kfd_ioctl_dbg_trap_args query{};
  query.pid = enable.pid;
  query.op = KFD_IOC_DBG_TRAP_QUERY_DEBUG_EVENT;
  query.query_debug_event.exception_mask = KFD_EC_MASK(EC_QUEUE_NEW);
  EXPECT_EQ(driver_->ioctl(AMDKFD_IOC_DBG_TRAP, &query), 0);
  EXPECT_EQ(query.query_debug_event.queue_id, create.queue_id);
}

TEST_F(KfdIoctlTest, DbgTrapPendingQueueNewNotificationStillRejectsSuspend) {
  kfd_ioctl_runtime_enable_args runtime{};
  runtime.mode_mask = KFD_RUNTIME_ENABLE_MODE_ENABLE_MASK;
  ASSERT_EQ(driver_->ioctl(AMDKFD_IOC_RUNTIME_ENABLE, &runtime), 0);
  kfd_ioctl_dbg_trap_args enable{};
  enable.pid = static_cast<uint32_t>(getpid());
  enable.op = KFD_IOC_DBG_TRAP_ENABLE;
  enable.enable.dbg_fd = make_debug_fd();
  ASSERT_EQ(driver_->ioctl(AMDKFD_IOC_DBG_TRAP, &enable), 0);

  alignas(rocjitsu::amdgpu::kAqlPacketBytes) std::array<uint8_t, 4096> ring{};
  uint64_t read_pointer = 0;
  uint64_t write_pointer = 0;
  kfd_ioctl_create_queue_args create{};
  create.gpu_id = kGpuId;
  create.queue_type = KFD_IOC_QUEUE_TYPE_COMPUTE_AQL;
  create.ring_base_address = reinterpret_cast<uint64_t>(ring.data());
  create.ring_size = ring.size();
  create.read_pointer_address = reinterpret_cast<uint64_t>(&read_pointer);
  create.write_pointer_address = reinterpret_cast<uint64_t>(&write_pointer);
  ASSERT_EQ(driver_->ioctl(AMDKFD_IOC_CREATE_QUEUE, &create), 0);
  auto suspend = [this, queue_id = create.queue_id, pid = enable.pid] {
    uint32_t requested_queue = queue_id;
    kfd_ioctl_dbg_trap_args control{};
    control.pid = pid;
    control.op = KFD_IOC_DBG_TRAP_SUSPEND_QUEUES;
    control.suspend_queues.num_queues = 1;
    control.suspend_queues.queue_array_ptr = reinterpret_cast<uint64_t>(&requested_queue);
    const int result = driver_->ioctl(AMDKFD_IOC_DBG_TRAP, &control);
    return std::pair{result, requested_queue};
  };
  const auto before = suspend();
  ASSERT_EQ(before.first, 0);
  ASSERT_NE(before.second & KFD_DBG_QUEUE_INVALID_MASK, 0u);

  driver_->set_debug_notifier_dup_error_for_testing(EMFILE);
  kfd_ioctl_dbg_trap_args exceptions{};
  exceptions.pid = enable.pid;
  exceptions.op = KFD_IOC_DBG_TRAP_SET_EXCEPTIONS_ENABLED;
  exceptions.set_exceptions_enabled.exception_mask = KFD_EC_MASK(EC_QUEUE_NEW);
  ASSERT_EQ(driver_->ioctl(AMDKFD_IOC_DBG_TRAP, &exceptions), -EMFILE);

  auto result = std::make_shared<std::promise<std::pair<int, uint32_t>>>();
  auto result_future = result->get_future();
  auto invoked = std::make_shared<std::atomic<bool>>(false);
  driver_->set_debug_notification_result_hook_for_testing(
      [suspend, result, invoked](bool delivered) {
        if (invoked->exchange(true)) {
          return;
        }
        EXPECT_TRUE(delivered);
        result->set_value(suspend());
      });
  driver_->set_debug_notifier_dup_error_for_testing(std::nullopt);
  const auto status = result_future.wait_for(std::chrono::seconds(3));
  driver_->set_debug_notification_result_hook_for_testing({});
  ASSERT_EQ(status, std::future_status::ready);
  const auto during = result_future.get();
  EXPECT_EQ(during.first, 0);
  EXPECT_NE(during.second & KFD_DBG_QUEUE_INVALID_MASK, 0u);
}

volatile sig_atomic_t notification_signal_marker_fd = -1;

void record_notification_signal(int) {
  const uint8_t marker = 1;
  [[maybe_unused]] const auto written =
      ::write(notification_signal_marker_fd, &marker, sizeof(marker));
}

TEST_F(KfdIoctlTest, DbgTrapNotifierChildDoesNotRunApplicationSignalHandler) {
  int notifier[2];
  int marker[2];
  ASSERT_EQ(::pipe2(notifier, O_CLOEXEC | O_NONBLOCK), 0);
  ASSERT_EQ(::pipe2(marker, O_CLOEXEC | O_NONBLOCK), 0);
  ::close(notifier[0]);
  debug_fds_.insert(debug_fds_.end(), {notifier[1], marker[0], marker[1]});
  kfd_ioctl_dbg_trap_args enable{};
  enable.pid = static_cast<uint32_t>(getpid());
  enable.op = KFD_IOC_DBG_TRAP_ENABLE;
  enable.enable.dbg_fd = notifier[1];
  enable.enable.exception_mask = KFD_EC_MASK(EC_PROCESS_RUNTIME);
  ASSERT_EQ(driver_->ioctl(AMDKFD_IOC_DBG_TRAP, &enable), 0);

  struct sigaction action {};
  struct sigaction previous_action {};
  action.sa_handler = record_notification_signal;
  sigemptyset(&action.sa_mask);
  ASSERT_EQ(::sigaction(SIGPIPE, &action, &previous_action), 0);
  notification_signal_marker_fd = marker[1];
  sigset_t unblocked;
  sigset_t previous_mask;
  sigemptyset(&unblocked);
  sigaddset(&unblocked, SIGPIPE);
  EXPECT_EQ(::pthread_sigmask(SIG_UNBLOCK, &unblocked, &previous_mask), 0);
  driver_->raise_process_debug_event_for_testing(enable.pid, KFD_EC_MASK(EC_PROCESS_RUNTIME));
  driver_->set_debug_notifier_dup_error_for_testing(EMFILE);
  sigset_t after_mask;
  EXPECT_EQ(::pthread_sigmask(SIG_SETMASK, nullptr, &after_mask), 0);
  EXPECT_EQ(sigismember(&after_mask, SIGPIPE), 0);
  EXPECT_EQ(::pthread_sigmask(SIG_SETMASK, &previous_mask, nullptr), 0);
  EXPECT_EQ(::sigaction(SIGPIPE, &previous_action, nullptr), 0);
  notification_signal_marker_fd = -1;
  uint8_t received = 0;
  EXPECT_EQ(::read(marker[0], &received, sizeof(received)), -1);
  EXPECT_EQ(errno, EAGAIN);
}

TEST_F(KfdIoctlTest, DbgTrapFifoNotifierWritesOneBytePerEvent) {
  constexpr uint64_t kException = KFD_EC_MASK(EC_QUEUE_WAVE_TRAP);
  alignas(rocjitsu::amdgpu::kAqlPacketBytes) std::array<uint8_t, 4096> ring{};
  uint64_t read_pointer = 0;
  uint64_t write_pointer = 0;
  kfd_ioctl_create_queue_args create{};
  create.gpu_id = kGpuId;
  create.queue_type = KFD_IOC_QUEUE_TYPE_COMPUTE_AQL;
  create.ring_base_address = reinterpret_cast<uint64_t>(ring.data());
  create.ring_size = static_cast<uint32_t>(ring.size());
  create.read_pointer_address = reinterpret_cast<uint64_t>(&read_pointer);
  create.write_pointer_address = reinterpret_cast<uint64_t>(&write_pointer);
  ASSERT_EQ(driver_->ioctl(AMDKFD_IOC_CREATE_QUEUE, &create), 0);

  rocjitsu::test::ScopedTempFile fifo_path;
  ASSERT_TRUE(fifo_path.initialize("rocjitsu-debug-notifier-"));
  ASSERT_EQ(::unlink(fifo_path.path().c_str()), 0);
  ASSERT_EQ(::mkfifo(fifo_path.path().c_str(), 0600), 0);
  const int notifier = ::open(fifo_path.path().c_str(), O_RDWR | O_CLOEXEC | O_NONBLOCK);
  ASSERT_GE(notifier, 0);
  debug_fds_.push_back(notifier);

  kfd_ioctl_dbg_trap_args enable{};
  enable.pid = static_cast<uint32_t>(getpid());
  enable.op = KFD_IOC_DBG_TRAP_ENABLE;
  enable.enable.dbg_fd = static_cast<uint32_t>(notifier);
  enable.enable.exception_mask = kException;
  ASSERT_EQ(driver_->ioctl(AMDKFD_IOC_DBG_TRAP, &enable), 0);

  kfd_queue_snapshot_entry snapshot_entry{};
  kfd_ioctl_dbg_trap_args snapshot{};
  snapshot.pid = static_cast<uint32_t>(getpid());
  snapshot.op = KFD_IOC_DBG_TRAP_GET_QUEUE_SNAPSHOT;
  snapshot.queue_snapshot.exception_mask = KFD_EC_MASK(EC_QUEUE_NEW);
  snapshot.queue_snapshot.snapshot_buf_ptr = reinterpret_cast<uint64_t>(&snapshot_entry);
  snapshot.queue_snapshot.num_queues = 1;
  snapshot.queue_snapshot.entry_size = sizeof(snapshot_entry);
  ASSERT_EQ(driver_->ioctl(AMDKFD_IOC_DBG_TRAP, &snapshot), 0);

  for (int event = 0; event < 2; ++event) {
    ASSERT_TRUE(driver_->notify_debug_event_for_testing(create.queue_id, kException,
                                                        /*retain_on_rejection=*/false));
    pollfd pfd{notifier, POLLIN, 0};
    ASSERT_EQ(::poll(&pfd, 1, 1000), 1);
    uint8_t notification = 0;
    ASSERT_EQ(::read(notifier, &notification, sizeof(notification)),
              static_cast<ssize_t>(sizeof(notification)));
    EXPECT_EQ(notification, 1u);

    // BaseDebug::QueryDebugEvent consumes exactly poll()'s return count (one
    // byte). A wider write would leave stale readable bytes after this read.
    pfd.revents = 0;
    EXPECT_EQ(::poll(&pfd, 1, 0), 0);

    kfd_ioctl_dbg_trap_args query{};
    query.pid = static_cast<uint32_t>(getpid());
    query.op = KFD_IOC_DBG_TRAP_QUERY_DEBUG_EVENT;
    query.query_debug_event.exception_mask = kException;
    ASSERT_EQ(driver_->ioctl(AMDKFD_IOC_DBG_TRAP, &query), 0);
    EXPECT_EQ(query.query_debug_event.queue_id, create.queue_id);
    EXPECT_EQ(query.query_debug_event.exception_mask, kException);
  }
}

TEST_F(KfdIoctlTest, DbgTrapCompetingNotifierWriterCannotBlockPublisher) {
  constexpr std::string_view kProbe = "competing-notifier-writer";
  if (!is_isolated_probe(kProbe)) {
    EXPECT_EQ(run_isolated_test_probe(
                  kProbe, "KfdIoctlTest.DbgTrapCompetingNotifierWriterCannotBlockPublisher",
                  std::chrono::seconds(10)),
              0);
    return;
  }

  constexpr uint64_t kException = KFD_EC_MASK(EC_QUEUE_WAVE_TRAP);
  alignas(rocjitsu::amdgpu::kAqlPacketBytes) std::array<uint8_t, 4096> ring{};
  uint64_t read_pointer = 0;
  uint64_t write_pointer = 0;
  kfd_ioctl_create_queue_args create{};
  create.gpu_id = kGpuId;
  create.queue_type = KFD_IOC_QUEUE_TYPE_COMPUTE_AQL;
  create.ring_base_address = reinterpret_cast<uint64_t>(ring.data());
  create.ring_size = static_cast<uint32_t>(ring.size());
  create.read_pointer_address = reinterpret_cast<uint64_t>(&read_pointer);
  create.write_pointer_address = reinterpret_cast<uint64_t>(&write_pointer);
  ASSERT_EQ(driver_->ioctl(AMDKFD_IOC_CREATE_QUEUE, &create), 0);

  int notifier = eventfd(0, EFD_CLOEXEC | EFD_NONBLOCK);
  ASSERT_GE(notifier, 0);
  debug_fds_.push_back(notifier);

  kfd_ioctl_dbg_trap_args enable{};
  enable.pid = static_cast<uint32_t>(getpid());
  enable.op = KFD_IOC_DBG_TRAP_ENABLE;
  enable.enable.dbg_fd = static_cast<uint32_t>(notifier);
  enable.enable.exception_mask = kException;
  ASSERT_EQ(driver_->ioctl(AMDKFD_IOC_DBG_TRAP, &enable), 0);

  const uint64_t saturated = std::numeric_limits<uint64_t>::max() - 1;
  bool competing_write_ran = false;
  driver_->set_debug_notification_write_hook_for_testing([&] {
    if (competing_write_ran) {
      return;
    }
    competing_write_ran = true;
    const int flags = ::fcntl(notifier, F_GETFL);
    ASSERT_GE(flags, 0);
    ASSERT_EQ(::fcntl(notifier, F_SETFL, flags & ~O_NONBLOCK), 0);
    ASSERT_EQ(::write(notifier, &saturated, sizeof(saturated)),
              static_cast<ssize_t>(sizeof(saturated)));
  });

  // The hook clears O_NONBLOCK and consumes the capacity immediately before
  // delivery. The helper writer blocks, but its deadline must keep the caller
  // bounded even though the shared open-file description is now blocking.
  // The complete test runs in a fresh exec-based helper with a parent-enforced
  // deadline. Force the asynchronous reap branch to model waitpid(WNOHANG)
  // observing a still-live notification writer.
  driver_->set_debug_notification_deferred_reap_for_testing(true);
  const auto start = std::chrono::steady_clock::now();
  EXPECT_FALSE(driver_->notify_debug_event_for_testing(create.queue_id, kException,
                                                       /*retain_on_rejection=*/true));
  EXPECT_LT(std::chrono::steady_clock::now() - start, std::chrono::seconds(1));

  driver_->set_debug_notification_deferred_reap_for_testing(false);
  driver_->set_debug_notification_write_hook_for_testing({});
  EXPECT_TRUE(competing_write_ran);
  EXPECT_EQ(::fcntl(notifier, F_GETFL) & O_NONBLOCK, 0);

  uint64_t notifications = 0;
  ASSERT_EQ(::read(notifier, &notifications, sizeof(notifications)),
            static_cast<ssize_t>(sizeof(notifications)));
  EXPECT_EQ(notifications, saturated);
  pollfd pfd{notifier, POLLIN, 0};
  ASSERT_EQ(::poll(&pfd, 1, 1000), 1);
  ASSERT_EQ(::read(notifier, &notifications, sizeof(notifications)),
            static_cast<ssize_t>(sizeof(notifications)));
  // A retry can write successfully but miss its reap deadline under load,
  // leaving another wakeup for the same retained event. Check delivery rather
  // than the eventfd's accumulated retry count.
  EXPECT_GE(notifications, 1u);

  kfd_ioctl_dbg_trap_args query{};
  query.pid = static_cast<uint32_t>(getpid());
  query.op = KFD_IOC_DBG_TRAP_QUERY_DEBUG_EVENT;
  int query_result = -EAGAIN;
  for (int attempt = 0; attempt < 200 && query_result == -EAGAIN; ++attempt) {
    query.query_debug_event.exception_mask = kException;
    query_result = driver_->ioctl(AMDKFD_IOC_DBG_TRAP, &query);
    if (query_result == -EAGAIN) {
      static_cast<void>(::poll(nullptr, 0, 10));
    }
  }
  ASSERT_EQ(query_result, 0);
  EXPECT_EQ(query.query_debug_event.queue_id, create.queue_id);
  EXPECT_EQ(query.query_debug_event.exception_mask & kException, kException);
  query.query_debug_event.exception_mask = kException;
  EXPECT_EQ(driver_->ioctl(AMDKFD_IOC_DBG_TRAP, &query), -EAGAIN);

  // Stop fixture threads before fork so their temporary allocations are not
  // orphaned in the child. The process-lifetime notification reaper stays alive.
  driver_->close();
  driver_ = nullptr;
  engine_.reset();
  soc_ = nullptr;

  // Initializing the deferred reaper must not leave a joinable static thread
  // that a later fork child tries to destroy. Use exit(), not _exit(), so the
  // child runs process-lifetime destructors under a second bounded wait.
  const pid_t exit_probe = ::fork();
  ASSERT_GE(exit_probe, 0);
  if (exit_probe == 0) {
    std::exit(0);
  }
  EXPECT_EQ(wait_for_child_with_timeout(exit_probe, std::chrono::seconds(2)), 0);
}

TEST_F(KfdIoctlTest, DbgTrapSubscriptionLossAfterWriteRejectsClaim) {
  constexpr uint64_t kDebuggerOnly = KFD_EC_MASK(EC_QUEUE_WAVE_TRAP);
  constexpr uint64_t kRuntimeRoutable = KFD_EC_MASK(EC_QUEUE_WAVE_MEMORY_VIOLATION);
  alignas(rocjitsu::amdgpu::kAqlPacketBytes) std::array<uint8_t, 4096> ring{};
  uint64_t read_pointer = 0;
  uint64_t write_pointer = 0;
  kfd_ioctl_create_queue_args create{};
  create.gpu_id = kGpuId;
  create.queue_type = KFD_IOC_QUEUE_TYPE_COMPUTE_AQL;
  create.ring_base_address = reinterpret_cast<uint64_t>(ring.data());
  create.ring_size = static_cast<uint32_t>(ring.size());
  create.read_pointer_address = reinterpret_cast<uint64_t>(&read_pointer);
  create.write_pointer_address = reinterpret_cast<uint64_t>(&write_pointer);
  ASSERT_EQ(driver_->ioctl(AMDKFD_IOC_CREATE_QUEUE, &create), 0);

  const int notifier = eventfd(0, EFD_CLOEXEC | EFD_NONBLOCK);
  ASSERT_GE(notifier, 0);
  debug_fds_.push_back(notifier);
  kfd_ioctl_dbg_trap_args enable{};
  enable.pid = static_cast<uint32_t>(getpid());
  enable.op = KFD_IOC_DBG_TRAP_ENABLE;
  enable.enable.dbg_fd = notifier;
  enable.enable.exception_mask = kDebuggerOnly | kRuntimeRoutable;
  ASSERT_EQ(driver_->ioctl(AMDKFD_IOC_DBG_TRAP, &enable), 0);

  kfd_ioctl_dbg_trap_args exceptions{};
  exceptions.pid = static_cast<uint32_t>(getpid());
  exceptions.op = KFD_IOC_DBG_TRAP_SET_EXCEPTIONS_ENABLED;
  int mask_update_result = -1;
  int resubscribe_result = -1;
  driver_->set_debug_notification_result_hook_for_testing([&](bool delivered) {
    if (!delivered) {
      return;
    }
    exceptions.set_exceptions_enabled.exception_mask = kRuntimeRoutable;
    mask_update_result = driver_->ioctl(AMDKFD_IOC_DBG_TRAP, &exceptions);
    exceptions.set_exceptions_enabled.exception_mask = kDebuggerOnly | kRuntimeRoutable;
    resubscribe_result = driver_->ioctl(AMDKFD_IOC_DBG_TRAP, &exceptions);
  });
  EXPECT_FALSE(driver_->notify_debug_event_for_testing(create.queue_id, kDebuggerOnly,
                                                       /*retain_on_rejection=*/false));
  driver_->set_debug_notification_result_hook_for_testing({});
  EXPECT_EQ(mask_update_result, 0);
  EXPECT_EQ(resubscribe_result, 0);

  uint64_t notifications = 0;
  ASSERT_EQ(::read(notifier, &notifications, sizeof(notifications)),
            static_cast<ssize_t>(sizeof(notifications)));
  EXPECT_EQ(notifications, 1u);
  ASSERT_EQ(driver_->ioctl(AMDKFD_IOC_DBG_TRAP, &exceptions), 0);
  EXPECT_EQ(::read(notifier, &notifications, sizeof(notifications)), -1);
  EXPECT_EQ(errno, EAGAIN);

  mask_update_result = -1;
  driver_->set_debug_notification_result_hook_for_testing([&](bool delivered) {
    if (!delivered) {
      return;
    }
    exceptions.set_exceptions_enabled.exception_mask = kDebuggerOnly;
    mask_update_result = driver_->ioctl(AMDKFD_IOC_DBG_TRAP, &exceptions);
  });
  EXPECT_FALSE(driver_->notify_debug_event_for_testing(create.queue_id, kRuntimeRoutable,
                                                       /*retain_on_rejection=*/true,
                                                       /*reserve_runtime_on_rejection=*/true));
  driver_->set_debug_notification_result_hook_for_testing({});
  EXPECT_EQ(mask_update_result, 0);
  ASSERT_EQ(::read(notifier, &notifications, sizeof(notifications)),
            static_cast<ssize_t>(sizeof(notifications)));
  EXPECT_EQ(notifications, 1u);

  auto process = driver_->find_process(driver_->local_process_id());
  ASSERT_NE(process, nullptr);
  std::lock_guard<std::mutex> lock(process->alloc_mutex_);
  auto queue = process->queue_snapshot_map_.find(create.queue_id);
  ASSERT_NE(queue, process->queue_snapshot_map_.end());
  EXPECT_NE(queue->second.runtime_exception_pending_status & kRuntimeRoutable, 0u);
}

TEST_F(KfdIoctlTest, DbgTrapUnrelatedMaskChangePreservesDebuggerOwnership) {
  constexpr uint64_t kPublished = KFD_EC_MASK(EC_QUEUE_WAVE_MEMORY_VIOLATION);
  constexpr uint64_t kUnrelated = KFD_EC_MASK(EC_QUEUE_WAVE_TRAP);
  alignas(rocjitsu::amdgpu::kAqlPacketBytes) std::array<uint8_t, 4096> ring{};
  uint64_t read_pointer = 0;
  uint64_t write_pointer = 0;
  kfd_ioctl_create_queue_args create{};
  create.gpu_id = kGpuId;
  create.queue_type = KFD_IOC_QUEUE_TYPE_COMPUTE_AQL;
  create.ring_base_address = reinterpret_cast<uint64_t>(ring.data());
  create.ring_size = static_cast<uint32_t>(ring.size());
  create.read_pointer_address = reinterpret_cast<uint64_t>(&read_pointer);
  create.write_pointer_address = reinterpret_cast<uint64_t>(&write_pointer);
  ASSERT_EQ(driver_->ioctl(AMDKFD_IOC_CREATE_QUEUE, &create), 0);

  const int notifier = eventfd(0, EFD_CLOEXEC | EFD_NONBLOCK);
  ASSERT_GE(notifier, 0);
  debug_fds_.push_back(notifier);
  kfd_ioctl_dbg_trap_args enable{};
  enable.pid = static_cast<uint32_t>(getpid());
  enable.op = KFD_IOC_DBG_TRAP_ENABLE;
  enable.enable.dbg_fd = notifier;
  enable.enable.exception_mask = kPublished | kUnrelated;
  ASSERT_EQ(driver_->ioctl(AMDKFD_IOC_DBG_TRAP, &enable), 0);

  kfd_queue_snapshot_entry snapshot_entry{};
  kfd_ioctl_dbg_trap_args snapshot{};
  snapshot.pid = static_cast<uint32_t>(getpid());
  snapshot.op = KFD_IOC_DBG_TRAP_GET_QUEUE_SNAPSHOT;
  snapshot.queue_snapshot.exception_mask = KFD_EC_MASK(EC_QUEUE_NEW);
  snapshot.queue_snapshot.snapshot_buf_ptr = reinterpret_cast<uint64_t>(&snapshot_entry);
  snapshot.queue_snapshot.num_queues = 1;
  snapshot.queue_snapshot.entry_size = sizeof(snapshot_entry);
  ASSERT_EQ(driver_->ioctl(AMDKFD_IOC_DBG_TRAP, &snapshot), 0);

  kfd_ioctl_dbg_trap_args exceptions{};
  exceptions.pid = static_cast<uint32_t>(getpid());
  exceptions.op = KFD_IOC_DBG_TRAP_SET_EXCEPTIONS_ENABLED;
  int mask_update_result = -1;
  driver_->set_debug_notification_result_hook_for_testing([&](bool delivered) {
    if (!delivered) {
      return;
    }
    exceptions.set_exceptions_enabled.exception_mask = kPublished;
    mask_update_result = driver_->ioctl(AMDKFD_IOC_DBG_TRAP, &exceptions);
  });
  EXPECT_TRUE(driver_->notify_debug_event_for_testing(create.queue_id, kPublished,
                                                      /*retain_on_rejection=*/true,
                                                      /*reserve_runtime_on_rejection=*/true));
  driver_->set_debug_notification_result_hook_for_testing({});
  EXPECT_EQ(mask_update_result, 0);

  uint64_t notifications = 0;
  ASSERT_EQ(::read(notifier, &notifications, sizeof(notifications)),
            static_cast<ssize_t>(sizeof(notifications)));
  EXPECT_EQ(notifications, 1u);

  auto process = driver_->find_process(driver_->local_process_id());
  ASSERT_NE(process, nullptr);
  {
    std::lock_guard<std::mutex> lock(process->alloc_mutex_);
    auto queue = process->queue_snapshot_map_.find(create.queue_id);
    ASSERT_NE(queue, process->queue_snapshot_map_.end());
    EXPECT_EQ(queue->second.runtime_exception_pending_status & kPublished, 0u);
  }

  kfd_ioctl_dbg_trap_args query{};
  query.pid = static_cast<uint32_t>(getpid());
  query.op = KFD_IOC_DBG_TRAP_QUERY_DEBUG_EVENT;
  query.query_debug_event.exception_mask = kPublished;
  ASSERT_EQ(driver_->ioctl(AMDKFD_IOC_DBG_TRAP, &query), 0);
  EXPECT_EQ(query.query_debug_event.queue_id, create.queue_id);
  EXPECT_EQ(query.query_debug_event.exception_mask, kPublished);
}

TEST_F(KfdIoctlTest, DbgTrapAddingCombinedEventBitPreservesDebuggerOwnership) {
  constexpr uint64_t kMemoryViolation = KFD_EC_MASK(EC_QUEUE_WAVE_MEMORY_VIOLATION);
  constexpr uint64_t kCombined = kMemoryViolation | KFD_EC_MASK(EC_QUEUE_WAVE_TRAP);
  expect_combined_event_subscription_transition(kMemoryViolation, kCombined);
}

TEST_F(KfdIoctlTest, DbgTrapReplacingCombinedEventBitPreservesDebuggerOwnership) {
  expect_combined_event_subscription_transition(KFD_EC_MASK(EC_QUEUE_WAVE_MEMORY_VIOLATION),
                                                KFD_EC_MASK(EC_QUEUE_WAVE_TRAP));
}

TEST_F(KfdIoctlTest, DbgTrapRetryPreservesCombinedEventOwnershipAcrossBitReplacement) {
  expect_combined_event_subscription_transition(KFD_EC_MASK(EC_QUEUE_WAVE_MEMORY_VIOLATION),
                                                KFD_EC_MASK(EC_QUEUE_WAVE_TRAP),
                                                /*publish_from_retry=*/true);
}

TEST_F(KfdIoctlTest, DbgTrapNarrowingCombinedEventClaimPreservesDebuggerOwnership) {
  constexpr uint64_t kMemoryViolation = KFD_EC_MASK(EC_QUEUE_WAVE_MEMORY_VIOLATION);
  constexpr uint64_t kCombined = kMemoryViolation | KFD_EC_MASK(EC_QUEUE_WAVE_TRAP);
  expect_combined_event_subscription_transition(kCombined, kMemoryViolation);
}

TEST_F(KfdIoctlTest, DbgTrapHwOpWithoutRuntimeReturnsEPERM) {
  kfd_ioctl_dbg_trap_args en{};
  en.pid = static_cast<uint32_t>(getpid());
  en.op = KFD_IOC_DBG_TRAP_ENABLE;
  en.enable.dbg_fd = make_debug_fd();
  ASSERT_EQ(driver_->ioctl(AMDKFD_IOC_DBG_TRAP, &en), 0);

  // SET_FLAGS is a DBG_HW_OP: it requires AMDKFD_IOC_RUNTIME_ENABLE first.
  kfd_ioctl_dbg_trap_args flags{};
  flags.pid = static_cast<uint32_t>(getpid());
  flags.op = KFD_IOC_DBG_TRAP_SET_FLAGS;
  EXPECT_EQ(driver_->ioctl(AMDKFD_IOC_DBG_TRAP, &flags), -EPERM);
}

TEST_F(KfdIoctlTest, DbgTrapWatchBadGpuReturnsENODEV) {
  kfd_ioctl_runtime_enable_args rt{};
  rt.mode_mask = KFD_RUNTIME_ENABLE_MODE_ENABLE_MASK;
  ASSERT_EQ(driver_->ioctl(AMDKFD_IOC_RUNTIME_ENABLE, &rt), 0);

  kfd_ioctl_dbg_trap_args en{};
  en.pid = static_cast<uint32_t>(getpid());
  en.op = KFD_IOC_DBG_TRAP_ENABLE;
  en.enable.dbg_fd = make_debug_fd();
  ASSERT_EQ(driver_->ioctl(AMDKFD_IOC_DBG_TRAP, &en), 0);

  // Runtime is enabled, so the HW-op gate passes and the gpu-id check runs.
  kfd_ioctl_dbg_trap_args watch{};
  watch.pid = static_cast<uint32_t>(getpid());
  watch.op = KFD_IOC_DBG_TRAP_SET_NODE_ADDRESS_WATCH;
  watch.set_node_address_watch.gpu_id = 0xdeadbeef;
  EXPECT_EQ(driver_->ioctl(AMDKFD_IOC_DBG_TRAP, &watch), -ENODEV);
}

TEST_F(KfdIoctlTest, DbgTrapQueryDebugEventReportsIdle) {
  kfd_ioctl_dbg_trap_args en{};
  en.pid = static_cast<uint32_t>(getpid());
  en.op = KFD_IOC_DBG_TRAP_ENABLE;
  en.enable.dbg_fd = make_debug_fd();
  ASSERT_EQ(driver_->ioctl(AMDKFD_IOC_DBG_TRAP, &en), 0);

  // QUERY_DEBUG_EVENT is not a HW-op, so it is available before runtime enable.
  // EAGAIN is the kernel contract when no exception is pending.
  kfd_ioctl_dbg_trap_args q{};
  q.pid = static_cast<uint32_t>(getpid());
  q.op = KFD_IOC_DBG_TRAP_QUERY_DEBUG_EVENT;
  EXPECT_EQ(driver_->ioctl(AMDKFD_IOC_DBG_TRAP, &q), -EAGAIN);

  // SEND_RUNTIME_EVENT acknowledges the runtime-enable debugger handshake.
  kfd_ioctl_dbg_trap_args event{};
  event.pid = static_cast<uint32_t>(getpid());
  event.op = KFD_IOC_DBG_TRAP_SEND_RUNTIME_EVENT;
  EXPECT_EQ(driver_->ioctl(AMDKFD_IOC_DBG_TRAP, &event), 0);
}

TEST_F(KfdIoctlTest, DbgTrapQueryRuntimeExceptionInfoClampsAndPopulates) {
  kfd_ioctl_runtime_enable_args runtime{};
  runtime.mode_mask = KFD_RUNTIME_ENABLE_MODE_ENABLE_MASK | KFD_RUNTIME_ENABLE_MODE_TTMP_SAVE_MASK;
  runtime.r_debug = 0x123456789abcdef0ULL;
  ASSERT_EQ(driver_->ioctl(AMDKFD_IOC_RUNTIME_ENABLE, &runtime), 0);

  kfd_ioctl_dbg_trap_args enable{};
  enable.pid = static_cast<uint32_t>(getpid());
  enable.op = KFD_IOC_DBG_TRAP_ENABLE;
  enable.enable.dbg_fd = make_debug_fd();
  ASSERT_EQ(driver_->ioctl(AMDKFD_IOC_DBG_TRAP, &enable), 0);

  std::array<uint8_t, sizeof(kfd_runtime_info) + 8> buffer;
  buffer.fill(0xA5);
  kfd_ioctl_dbg_trap_args query{};
  query.pid = static_cast<uint32_t>(getpid());
  query.op = KFD_IOC_DBG_TRAP_QUERY_EXCEPTION_INFO;
  query.query_exception_info.exception_code = EC_PROCESS_RUNTIME;
  query.query_exception_info.info_ptr = reinterpret_cast<uint64_t>(buffer.data());
  query.query_exception_info.info_size = sizeof(kfd_runtime_info);
  ASSERT_EQ(driver_->ioctl(AMDKFD_IOC_DBG_TRAP, &query), 0);
  EXPECT_EQ(query.query_exception_info.info_size, sizeof(kfd_runtime_info));

  kfd_runtime_info info{};
  std::memcpy(&info, buffer.data(), sizeof(info));
  EXPECT_EQ(info.r_debug, runtime.r_debug);
  EXPECT_EQ(info.runtime_state, static_cast<uint32_t>(DEBUG_RUNTIME_STATE_ENABLED));
  EXPECT_EQ(info.ttmp_setup, 1u);
  EXPECT_TRUE(std::ranges::all_of(buffer.begin() + sizeof(info), buffer.end(),
                                  [](uint8_t byte) { return byte == 0xA5; }));
}

// rocdbgapi has to learn that a process's runtime went away. Otherwise it keeps
// driving queues of a process in teardown, and those ops are gated on the
// runtime being enabled: they answer -EPERM, which rocdbgapi escalates to a
// fatal os_driver::resume_queues failure and GDB to an internal error
// (gdb.rocm/multi-inferior-stress.exp).
//
// The target here debugs itself, which is the one shape that reports without
// blocking: the ack would have to come from the thread already inside this
// ioctl. That keeps the test to what a single process can observe -- the event,
// the notifier, and the toggled state rocdbgapi reads back.
TEST_F(KfdIoctlTest, RuntimeDisableReportsProcessRuntimeTransition) {
  const auto pid = static_cast<uint32_t>(getpid());

  kfd_ioctl_runtime_enable_args runtime{};
  runtime.mode_mask = KFD_RUNTIME_ENABLE_MODE_ENABLE_MASK;
  ASSERT_EQ(driver_->ioctl(AMDKFD_IOC_RUNTIME_ENABLE, &runtime), 0);

  const int notifier = eventfd(0, EFD_CLOEXEC | EFD_NONBLOCK);
  ASSERT_GE(notifier, 0);
  debug_fds_.push_back(notifier);

  kfd_ioctl_dbg_trap_args enable{};
  enable.pid = pid;
  enable.op = KFD_IOC_DBG_TRAP_ENABLE;
  enable.enable.dbg_fd = notifier;
  enable.enable.exception_mask = KFD_EC_MASK(EC_PROCESS_RUNTIME);
  ASSERT_EQ(driver_->ioctl(AMDKFD_IOC_DBG_TRAP, &enable), 0);

  // Attaching to an already-enabled runtime reports it through the returned
  // runtime_info rather than the notifier, but drain anyway so the read below
  // can only be answering the disable.
  uint64_t drained = 0;
  // EAGAIN is the expected answer -- the notifier is EFD_NONBLOCK and the attach
  // does not post to it -- so the result is deliberately not asserted on.
  [[maybe_unused]] const ssize_t drained_rc = ::read(notifier, &drained, sizeof(drained));

  kfd_ioctl_runtime_enable_args disable{};
  disable.mode_mask = 0;
  ASSERT_EQ(driver_->ioctl(AMDKFD_IOC_RUNTIME_ENABLE, &disable), 0);

  uint64_t notifications = 0;
  ASSERT_EQ(::read(notifier, &notifications, sizeof(notifications)),
            static_cast<ssize_t>(sizeof(notifications)))
      << strerror(errno);
  EXPECT_EQ(notifications, 1u);

  kfd_ioctl_dbg_trap_args query{};
  query.pid = pid;
  query.op = KFD_IOC_DBG_TRAP_QUERY_DEBUG_EVENT;
  query.query_debug_event.exception_mask = KFD_EC_MASK(EC_PROCESS_RUNTIME);
  ASSERT_EQ(driver_->ioctl(AMDKFD_IOC_DBG_TRAP, &query), 0);
  EXPECT_NE(query.query_debug_event.exception_mask & KFD_EC_MASK(EC_PROCESS_RUNTIME), 0u);

  // The state behind the event has to have toggled: rocdbgapi treats a
  // runtime_state that reads the same as before as a spurious runtime
  // exception and aborts.
  kfd_runtime_info info{};
  kfd_ioctl_dbg_trap_args info_query{};
  info_query.pid = pid;
  info_query.op = KFD_IOC_DBG_TRAP_QUERY_EXCEPTION_INFO;
  info_query.query_exception_info.exception_code = EC_PROCESS_RUNTIME;
  info_query.query_exception_info.info_ptr = reinterpret_cast<uint64_t>(&info);
  info_query.query_exception_info.info_size = sizeof(info);
  ASSERT_EQ(driver_->ioctl(AMDKFD_IOC_DBG_TRAP, &info_query), 0);
  EXPECT_EQ(info.runtime_state, static_cast<uint32_t>(DEBUG_RUNTIME_STATE_DISABLED));

  // The gate the report exists to warn about still stands for anything that
  // would touch hardware.
  kfd_ioctl_dbg_trap_args launch_mode{};
  launch_mode.pid = pid;
  launch_mode.op = KFD_IOC_DBG_TRAP_SET_WAVE_LAUNCH_MODE;
  launch_mode.launch_mode.launch_mode = KFD_DBG_TRAP_WAVE_LAUNCH_MODE_HALT;
  EXPECT_EQ(driver_->ioctl(AMDKFD_IOC_DBG_TRAP, &launch_mode), -EPERM);

  // A resume naming a queue the process does not have is the one shape that is
  // answered instead: it asks nothing of the hardware, and the per-queue INVALID
  // bit is how rocdbgapi learns to retire the queue rather than escalating the
  // refusal to a fatal error.
  constexpr uint32_t kQueueInvalid = uint32_t{1} << KFD_DBG_QUEUE_INVALID_BIT;
  uint32_t queue_id = 7;
  kfd_ioctl_dbg_trap_args resume{};
  resume.pid = pid;
  resume.op = KFD_IOC_DBG_TRAP_RESUME_QUEUES;
  resume.resume_queues.queue_array_ptr = reinterpret_cast<uint64_t>(&queue_id);
  resume.resume_queues.num_queues = 1;
  EXPECT_EQ(driver_->ioctl(AMDKFD_IOC_DBG_TRAP, &resume), 0);
  EXPECT_NE(queue_id & kQueueInvalid, 0u);
}

TEST_F(KfdIoctlTest, RuntimeEnableRetainsMaskedProcessEventUntilEnabled) {
  const auto pid = static_cast<uint32_t>(getpid());
  const int notifier = eventfd(0, EFD_CLOEXEC | EFD_NONBLOCK);
  ASSERT_GE(notifier, 0);
  debug_fds_.push_back(notifier);

  kfd_ioctl_dbg_trap_args enable{};
  enable.pid = pid;
  enable.op = KFD_IOC_DBG_TRAP_ENABLE;
  enable.enable.dbg_fd = notifier;
  enable.enable.exception_mask = KFD_EC_MASK(EC_QUEUE_WAVE_ABORT);
  ASSERT_EQ(driver_->ioctl(AMDKFD_IOC_DBG_TRAP, &enable), 0);

  kfd_ioctl_runtime_enable_args runtime{};
  runtime.mode_mask = KFD_RUNTIME_ENABLE_MODE_ENABLE_MASK;
  ASSERT_EQ(driver_->ioctl(AMDKFD_IOC_RUNTIME_ENABLE, &runtime), 0);

  uint64_t notifications = 0;
  EXPECT_EQ(::read(notifier, &notifications, sizeof(notifications)), -1);
  EXPECT_EQ(errno, EAGAIN);

  kfd_ioctl_dbg_trap_args query{};
  query.pid = pid;
  query.op = KFD_IOC_DBG_TRAP_QUERY_DEBUG_EVENT;
  EXPECT_EQ(driver_->ioctl(AMDKFD_IOC_DBG_TRAP, &query), -EAGAIN);

  kfd_ioctl_dbg_trap_args exceptions{};
  exceptions.pid = pid;
  exceptions.op = KFD_IOC_DBG_TRAP_SET_EXCEPTIONS_ENABLED;
  exceptions.set_exceptions_enabled.exception_mask = KFD_EC_MASK(EC_PROCESS_RUNTIME);
  ASSERT_EQ(driver_->ioctl(AMDKFD_IOC_DBG_TRAP, &exceptions), 0);

  ASSERT_EQ(::read(notifier, &notifications, sizeof(notifications)),
            static_cast<ssize_t>(sizeof(notifications)))
      << strerror(errno);
  EXPECT_EQ(notifications, 1u);

  query.query_debug_event.exception_mask = KFD_EC_MASK(EC_PROCESS_RUNTIME);
  ASSERT_EQ(driver_->ioctl(AMDKFD_IOC_DBG_TRAP, &query), 0);
  EXPECT_NE(query.query_debug_event.exception_mask & KFD_EC_MASK(EC_PROCESS_RUNTIME), 0u);

  kfd_ioctl_dbg_trap_args acknowledge{};
  acknowledge.pid = pid;
  acknowledge.op = KFD_IOC_DBG_TRAP_SEND_RUNTIME_EVENT;
  EXPECT_EQ(driver_->ioctl(AMDKFD_IOC_DBG_TRAP, &acknowledge), 0);
}

TEST_F(KfdIoctlTest, DbgTrapNotifierAvoidsAPendingReplacement) {
  constexpr uint64_t mask = KFD_EC_MASK(EC_PROCESS_RUNTIME);
  const auto pid = static_cast<uint32_t>(getpid());
  const int notifier = eventfd(0, EFD_CLOEXEC | EFD_NONBLOCK);
  ASSERT_GE(notifier, 0);
  debug_fds_.push_back(notifier);
  kfd_ioctl_dbg_trap_args enable{};
  enable.pid = pid;
  enable.op = KFD_IOC_DBG_TRAP_ENABLE;
  enable.enable.dbg_fd = notifier;
  enable.enable.exception_mask = mask;
  ASSERT_EQ(driver_->ioctl(AMDKFD_IOC_DBG_TRAP, &enable), 0);
  const int source = memfd_create("application", MFD_CLOEXEC);
  ASSERT_GE(source, 0);
  const uint64_t sentinel = 42;
  ASSERT_EQ(pwrite(source, &sentinel, sizeof(sentinel), 0), sizeof(sentinel));
  const int keeper = dup(notifier);
  ASSERT_GE(keeper, 0);
  debug_fds_.push_back(keeper);
  ASSERT_EQ(dup2(source, notifier), notifier);
  const int slot = dup(source);
  ASSERT_GE(slot, 0);
  rocjitsu::PrivateKfdFd::Replacement pending;
  ASSERT_TRUE(pending.reserve(source, slot));
  EXPECT_EQ(close(slot), 0);
  driver_->set_debug_notification_write_hook_for_testing(
      [&] { EXPECT_EQ(dup2(source, slot), slot); });
  driver_->raise_process_debug_event_for_testing(pid, mask);
  pollfd ready{keeper, POLLIN, 0};
  EXPECT_EQ(poll(&ready, 1, 2000), 1);
  driver_->set_debug_notification_write_hook_for_testing({});
  pending.returned();
  EXPECT_FALSE(pending.complete());
  EXPECT_TRUE(pending.finish());
  uint64_t value = 0;
  EXPECT_EQ(read(keeper, &value, sizeof(value)), sizeof(value));
  EXPECT_EQ(value, 1u);
  EXPECT_EQ(pread(slot, &value, sizeof(value), 0), sizeof(value));
  EXPECT_EQ(value, sentinel);
  EXPECT_EQ(close(slot), 0);
  EXPECT_EQ(close(source), 0);
}

TEST_F(KfdIoctlTest, DbgTrapProcessRetryPreservesCombinedEventOwnershipAcrossBitReplacement) {
  constexpr uint64_t kRuntime = KFD_EC_MASK(EC_PROCESS_RUNTIME);
  constexpr uint64_t kDeviceRemove = KFD_EC_MASK(EC_PROCESS_DEVICE_REMOVE);
  constexpr uint64_t kCombined = kRuntime | kDeviceRemove;
  const auto pid = static_cast<uint32_t>(getpid());
  const int notifier = eventfd(0, EFD_CLOEXEC | EFD_NONBLOCK);
  ASSERT_GE(notifier, 0);
  debug_fds_.push_back(notifier);

  kfd_ioctl_dbg_trap_args enable{};
  enable.pid = pid;
  enable.op = KFD_IOC_DBG_TRAP_ENABLE;
  enable.enable.dbg_fd = notifier;
  enable.enable.exception_mask = kRuntime;
  ASSERT_EQ(driver_->ioctl(AMDKFD_IOC_DBG_TRAP, &enable), 0);

  driver_->set_debug_notifier_dup_error_for_testing(EMFILE);
  driver_->raise_process_debug_event_for_testing(pid, kCombined);

  auto write_entered = std::make_shared<std::promise<void>>();
  auto write_entered_future = write_entered->get_future();
  auto release_write = std::make_shared<std::promise<void>>();
  auto release_write_future = release_write->get_future().share();
  driver_->set_debug_notification_write_hook_for_testing([write_entered, release_write_future] {
    write_entered->set_value();
    release_write_future.wait();
  });
  driver_->set_debug_notifier_dup_error_for_testing(std::nullopt);
  if (write_entered_future.wait_for(std::chrono::seconds(2)) != std::future_status::ready) {
    release_write->set_value();
    driver_->set_debug_notification_write_hook_for_testing({});
    FAIL() << "background process notification retry did not reach the writer";
    return;
  }

  kfd_ioctl_dbg_trap_args exceptions{};
  exceptions.pid = pid;
  exceptions.op = KFD_IOC_DBG_TRAP_SET_EXCEPTIONS_ENABLED;
  exceptions.set_exceptions_enabled.exception_mask = kDeviceRemove;
  const int mask_update_result = driver_->ioctl(AMDKFD_IOC_DBG_TRAP, &exceptions);
  release_write->set_value();

  pollfd ready{notifier, POLLIN, 0};
  const int poll_result = ::poll(&ready, 1, 2000);
  driver_->set_debug_notification_write_hook_for_testing({});
  ASSERT_EQ(mask_update_result, 0);
  ASSERT_EQ(poll_result, 1);
  uint64_t notifications = 0;
  ASSERT_EQ(::read(notifier, &notifications, sizeof(notifications)),
            static_cast<ssize_t>(sizeof(notifications)));
  EXPECT_EQ(notifications, 1u);

  kfd_ioctl_dbg_trap_args query{};
  query.pid = pid;
  query.op = KFD_IOC_DBG_TRAP_QUERY_DEBUG_EVENT;
  int query_result = -EAGAIN;
  for (int attempt = 0; attempt < 200 && query_result == -EAGAIN; ++attempt) {
    query.query_debug_event.exception_mask = kCombined;
    query_result = driver_->ioctl(AMDKFD_IOC_DBG_TRAP, &query);
    if (query_result == -EAGAIN) {
      static_cast<void>(::poll(nullptr, 0, 10));
    }
  }
  ASSERT_EQ(query_result, 0);
  EXPECT_EQ(query.query_debug_event.queue_id, 0u);
  EXPECT_EQ(query.query_debug_event.exception_mask, kCombined);
  EXPECT_EQ(::poll(&ready, 1, 100), 0);

  query.query_debug_event.exception_mask = kCombined;
  EXPECT_EQ(driver_->ioctl(AMDKFD_IOC_DBG_TRAP, &query), -EAGAIN);
}

TEST_F(KfdIoctlTest, DbgTrapAttachDetachConfigOpsValidateAndResetState) {
  kfd_ioctl_runtime_enable_args rt{};
  rt.mode_mask = KFD_RUNTIME_ENABLE_MODE_ENABLE_MASK;
  ASSERT_EQ(driver_->ioctl(AMDKFD_IOC_RUNTIME_ENABLE, &rt), 0);

  const auto pid = static_cast<uint32_t>(getpid());
  auto enable = [&] {
    kfd_ioctl_dbg_trap_args en{};
    en.pid = pid;
    en.op = KFD_IOC_DBG_TRAP_ENABLE;
    en.enable.dbg_fd = make_debug_fd();
    return driver_->ioctl(AMDKFD_IOC_DBG_TRAP, &en);
  };
  ASSERT_EQ(enable(), 0);

  kfd_ioctl_dbg_trap_args flags{};
  flags.pid = pid;
  flags.op = KFD_IOC_DBG_TRAP_SET_FLAGS;
  flags.set_flags.flags = KFD_DBG_TRAP_FLAG_SINGLE_MEM_OP;
  ASSERT_EQ(driver_->ioctl(AMDKFD_IOC_DBG_TRAP, &flags), 0);
  EXPECT_EQ(flags.set_flags.flags, 0u);
  flags.set_flags.flags = 0;
  ASSERT_EQ(driver_->ioctl(AMDKFD_IOC_DBG_TRAP, &flags), 0);
  EXPECT_EQ(flags.set_flags.flags, static_cast<uint32_t>(KFD_DBG_TRAP_FLAG_SINGLE_MEM_OP));

  kfd_ioctl_dbg_trap_args mode{};
  mode.pid = pid;
  mode.op = KFD_IOC_DBG_TRAP_SET_WAVE_LAUNCH_MODE;
  mode.launch_mode.launch_mode = 2;
  EXPECT_EQ(driver_->ioctl(AMDKFD_IOC_DBG_TRAP, &mode), -EINVAL);
  mode.launch_mode.launch_mode = KFD_DBG_TRAP_WAVE_LAUNCH_MODE_HALT;
  EXPECT_EQ(driver_->ioctl(AMDKFD_IOC_DBG_TRAP, &mode), 0);

  kfd_ioctl_dbg_trap_args override_args{};
  override_args.pid = pid;
  override_args.op = KFD_IOC_DBG_TRAP_SET_WAVE_LAUNCH_OVERRIDE;
  override_args.launch_override.override_mode = KFD_DBG_TRAP_OVERRIDE_OR;
  override_args.launch_override.enable_mask = KFD_DBG_TRAP_MASK_DBG_ADDRESS_WATCH;
  override_args.launch_override.support_request_mask = KFD_DBG_TRAP_MASK_DBG_ADDRESS_WATCH;
  ASSERT_EQ(driver_->ioctl(AMDKFD_IOC_DBG_TRAP, &override_args), 0);
  EXPECT_EQ(override_args.launch_override.enable_mask, 0u);
  EXPECT_EQ(override_args.launch_override.support_request_mask,
            static_cast<uint32_t>(KFD_DBG_TRAP_MASK_DBG_ADDRESS_WATCH));

  override_args.launch_override.override_mode = 99;
  EXPECT_EQ(driver_->ioctl(AMDKFD_IOC_DBG_TRAP, &override_args), -EINVAL);

  kfd_ioctl_dbg_trap_args snapshot{};
  snapshot.pid = pid;
  snapshot.op = KFD_IOC_DBG_TRAP_GET_QUEUE_SNAPSHOT;
  snapshot.queue_snapshot.entry_size = sizeof(kfd_queue_snapshot_entry);
  EXPECT_EQ(driver_->ioctl(AMDKFD_IOC_DBG_TRAP, &snapshot), 0);
  EXPECT_EQ(snapshot.queue_snapshot.num_queues, 0u);
  EXPECT_EQ(snapshot.queue_snapshot.entry_size, sizeof(kfd_queue_snapshot_entry));

  kfd_ioctl_dbg_trap_args queues{};
  queues.pid = pid;
  queues.op = KFD_IOC_DBG_TRAP_SUSPEND_QUEUES;
  std::array<uint32_t, 2> queue_ids{17, 23};
  queues.suspend_queues.queue_array_ptr = reinterpret_cast<uint64_t>(queue_ids.data());
  queues.suspend_queues.num_queues = queue_ids.size();
  EXPECT_EQ(driver_->ioctl(AMDKFD_IOC_DBG_TRAP, &queues), 0);
  constexpr uint32_t kInvalid = uint32_t{1} << KFD_DBG_QUEUE_INVALID_BIT;
  EXPECT_EQ(queue_ids, (std::array<uint32_t, 2>{17 | kInvalid, 23 | kInvalid}));
  queues.op = KFD_IOC_DBG_TRAP_RESUME_QUEUES;
  queues.resume_queues.queue_array_ptr = reinterpret_cast<uint64_t>(queue_ids.data());
  queues.resume_queues.num_queues = queue_ids.size();
  EXPECT_EQ(driver_->ioctl(AMDKFD_IOC_DBG_TRAP, &queues), 0);
  EXPECT_EQ(queue_ids, (std::array<uint32_t, 2>{17 | kInvalid, 23 | kInvalid}));

  kfd_ioctl_dbg_trap_args dis{};
  dis.pid = pid;
  dis.op = KFD_IOC_DBG_TRAP_DISABLE;
  ASSERT_EQ(driver_->ioctl(AMDKFD_IOC_DBG_TRAP, &dis), 0);
  ASSERT_EQ(enable(), 0);

  flags.set_flags.flags = 0;
  ASSERT_EQ(driver_->ioctl(AMDKFD_IOC_DBG_TRAP, &flags), 0);
  EXPECT_EQ(flags.set_flags.flags, 0u);
  override_args.launch_override.override_mode = KFD_DBG_TRAP_OVERRIDE_OR;
  override_args.launch_override.enable_mask = 0;
  override_args.launch_override.support_request_mask = KFD_DBG_TRAP_MASK_DBG_ADDRESS_WATCH;
  ASSERT_EQ(driver_->ioctl(AMDKFD_IOC_DBG_TRAP, &override_args), 0);
  EXPECT_EQ(override_args.launch_override.enable_mask, 0u);
  EXPECT_EQ(override_args.launch_override.support_request_mask,
            static_cast<uint32_t>(KFD_DBG_TRAP_MASK_DBG_ADDRESS_WATCH));
}

TEST_F(KfdIoctlTest, DbgTrapQueueControlOnlyChangesRequestedQueue) {
  kfd_ioctl_runtime_enable_args runtime{};
  runtime.mode_mask = KFD_RUNTIME_ENABLE_MODE_ENABLE_MASK;
  ASSERT_EQ(driver_->ioctl(AMDKFD_IOC_RUNTIME_ENABLE, &runtime), 0);

  kfd_ioctl_dbg_trap_args enable{};
  enable.pid = static_cast<uint32_t>(getpid());
  enable.op = KFD_IOC_DBG_TRAP_ENABLE;
  enable.enable.dbg_fd = make_debug_fd();
  ASSERT_EQ(driver_->ioctl(AMDKFD_IOC_DBG_TRAP, &enable), 0);

  alignas(rocjitsu::amdgpu::kAqlPacketBytes) std::array<std::array<uint8_t, 4096>, 2> rings{};
  std::array<uint64_t, 2> read_pointers{};
  std::array<uint64_t, 2> write_pointers{};
  std::array<kfd_ioctl_create_queue_args, 2> queues{};
  for (size_t index = 0; index < queues.size(); ++index) {
    auto &queue = queues[index];
    queue.gpu_id = kGpuId;
    queue.queue_type = KFD_IOC_QUEUE_TYPE_COMPUTE_AQL;
    queue.ring_base_address = reinterpret_cast<uint64_t>(rings[index].data());
    queue.ring_size = static_cast<uint32_t>(rings[index].size());
    queue.read_pointer_address = reinterpret_cast<uint64_t>(&read_pointers[index]);
    queue.write_pointer_address = reinterpret_cast<uint64_t>(&write_pointers[index]);
    ASSERT_EQ(driver_->ioctl(AMDKFD_IOC_CREATE_QUEUE, &queue), 0);
  }

  std::array<kfd_queue_snapshot_entry, 2> snapshots{};
  kfd_ioctl_dbg_trap_args snapshot{};
  snapshot.pid = static_cast<uint32_t>(getpid());
  snapshot.op = KFD_IOC_DBG_TRAP_GET_QUEUE_SNAPSHOT;
  snapshot.queue_snapshot.exception_mask = KFD_EC_MASK(EC_QUEUE_NEW);
  snapshot.queue_snapshot.snapshot_buf_ptr = reinterpret_cast<uint64_t>(snapshots.data());
  snapshot.queue_snapshot.num_queues = snapshots.size();
  snapshot.queue_snapshot.entry_size = sizeof(kfd_queue_snapshot_entry);
  ASSERT_EQ(driver_->ioctl(AMDKFD_IOC_DBG_TRAP, &snapshot), 0);

  uint32_t queue_id = queues[0].queue_id;
  kfd_ioctl_dbg_trap_args suspend{};
  suspend.pid = static_cast<uint32_t>(getpid());
  suspend.op = KFD_IOC_DBG_TRAP_SUSPEND_QUEUES;
  suspend.suspend_queues.queue_array_ptr = reinterpret_cast<uint64_t>(&queue_id);
  suspend.suspend_queues.num_queues = 1;
  ASSERT_EQ(driver_->ioctl(AMDKFD_IOC_DBG_TRAP, &suspend), 1);

  bool requested_suspended = false;
  bool unrelated_suspended = false;
  soc_->for_each_cp([&](rocjitsu::amdgpu::CommandProcessor *cp) {
    requested_suspended |=
        cp->queue_debug_suspended_for_test(queues[0].queue_id, driver_->local_process_id());
    unrelated_suspended |=
        cp->queue_debug_suspended_for_test(queues[1].queue_id, driver_->local_process_id());
  });
  EXPECT_TRUE(requested_suspended);
  EXPECT_FALSE(unrelated_suspended);

  suspend.op = KFD_IOC_DBG_TRAP_RESUME_QUEUES;
  suspend.resume_queues.queue_array_ptr = reinterpret_cast<uint64_t>(&queue_id);
  suspend.resume_queues.num_queues = 1;
  ASSERT_EQ(driver_->ioctl(AMDKFD_IOC_DBG_TRAP, &suspend), 1);
  soc_->for_each_cp([&](rocjitsu::amdgpu::CommandProcessor *cp) {
    EXPECT_FALSE(
        cp->queue_debug_suspended_for_test(queues[0].queue_id, driver_->local_process_id()));
  });
}

TEST_F(KfdIoctlTest, DbgTrapWaveLaunchOverrideValidatesRequest) {
  kfd_ioctl_runtime_enable_args runtime{};
  runtime.mode_mask = KFD_RUNTIME_ENABLE_MODE_ENABLE_MASK;
  ASSERT_EQ(driver_->ioctl(AMDKFD_IOC_RUNTIME_ENABLE, &runtime), 0);

  kfd_ioctl_dbg_trap_args enable{};
  enable.pid = static_cast<uint32_t>(getpid());
  enable.op = KFD_IOC_DBG_TRAP_ENABLE;
  enable.enable.dbg_fd = make_debug_fd();
  ASSERT_EQ(driver_->ioctl(AMDKFD_IOC_DBG_TRAP, &enable), 0);

  kfd_ioctl_dbg_trap_args request{};
  request.pid = static_cast<uint32_t>(getpid());
  request.op = KFD_IOC_DBG_TRAP_SET_WAVE_LAUNCH_OVERRIDE;
  request.launch_override.override_mode = KFD_DBG_TRAP_OVERRIDE_REPLACE;
  EXPECT_EQ(driver_->ioctl(AMDKFD_IOC_DBG_TRAP, &request), -EINVAL);

  request.launch_override.override_mode = KFD_DBG_TRAP_OVERRIDE_OR;
  request.launch_override.support_request_mask =
      KFD_DBG_TRAP_MASK_DBG_ADDRESS_WATCH | KFD_DBG_TRAP_MASK_FP_INVALID;
  EXPECT_EQ(driver_->ioctl(AMDKFD_IOC_DBG_TRAP, &request), -EACCES);

  request.launch_override.enable_mask = KFD_DBG_TRAP_MASK_DBG_ADDRESS_WATCH;
  request.launch_override.support_request_mask = KFD_DBG_TRAP_MASK_DBG_ADDRESS_WATCH;
  ASSERT_EQ(driver_->ioctl(AMDKFD_IOC_DBG_TRAP, &request), 0);
  EXPECT_EQ(request.launch_override.enable_mask, 0u);
  EXPECT_EQ(request.launch_override.support_request_mask,
            static_cast<uint32_t>(KFD_DBG_TRAP_MASK_DBG_ADDRESS_WATCH));
}

TEST_F(KfdIoctlTest, DbgTrapNodeAddressWatchAllocatesAndFreesSlots) {
  kfd_ioctl_runtime_enable_args runtime{};
  runtime.mode_mask = KFD_RUNTIME_ENABLE_MODE_ENABLE_MASK;
  ASSERT_EQ(driver_->ioctl(AMDKFD_IOC_RUNTIME_ENABLE, &runtime), 0);
  kfd_ioctl_dbg_trap_args enable{};
  enable.pid = static_cast<uint32_t>(getpid());
  enable.op = KFD_IOC_DBG_TRAP_ENABLE;
  enable.enable.dbg_fd = make_debug_fd();
  ASSERT_EQ(driver_->ioctl(AMDKFD_IOC_DBG_TRAP, &enable), 0);

  std::array<uint32_t, 4> slots{};
  for (uint32_t index = 0; index < slots.size(); ++index) {
    kfd_ioctl_dbg_trap_args watch{};
    watch.pid = static_cast<uint32_t>(getpid());
    watch.op = KFD_IOC_DBG_TRAP_SET_NODE_ADDRESS_WATCH;
    watch.set_node_address_watch.gpu_id = kGpuId;
    watch.set_node_address_watch.address = 0x1000 + index * 0x100;
    watch.set_node_address_watch.mask = ~0xFFu;
    watch.set_node_address_watch.mode = KFD_DBG_TRAP_ADDRESS_WATCH_MODE_ALL;
    ASSERT_EQ(driver_->ioctl(AMDKFD_IOC_DBG_TRAP, &watch), 0);
    slots[index] = watch.set_node_address_watch.id;
  }
  EXPECT_EQ(slots, (std::array<uint32_t, 4>{0, 1, 2, 3}));

  kfd_ioctl_dbg_trap_args exhausted{};
  exhausted.pid = static_cast<uint32_t>(getpid());
  exhausted.op = KFD_IOC_DBG_TRAP_SET_NODE_ADDRESS_WATCH;
  exhausted.set_node_address_watch.gpu_id = kGpuId;
  exhausted.set_node_address_watch.mode = KFD_DBG_TRAP_ADDRESS_WATCH_MODE_ALL;
  EXPECT_EQ(driver_->ioctl(AMDKFD_IOC_DBG_TRAP, &exhausted), -ENOMEM);

  kfd_ioctl_dbg_trap_args clear{};
  clear.pid = static_cast<uint32_t>(getpid());
  clear.op = KFD_IOC_DBG_TRAP_CLEAR_NODE_ADDRESS_WATCH;
  clear.clear_node_address_watch.gpu_id = kGpuId;
  clear.clear_node_address_watch.id = 1;
  ASSERT_EQ(driver_->ioctl(AMDKFD_IOC_DBG_TRAP, &clear), 0);
  exhausted.set_node_address_watch.address = 0x9000;
  ASSERT_EQ(driver_->ioctl(AMDKFD_IOC_DBG_TRAP, &exhausted), 0);
  EXPECT_EQ(exhausted.set_node_address_watch.id, 1u);
  clear.clear_node_address_watch.id = 4;
  EXPECT_EQ(driver_->ioctl(AMDKFD_IOC_DBG_TRAP, &clear), -EINVAL);
}

TEST(KfdAddressWatchTest, KfdMaskPreservesImplicitUpperCompareBits) {
  constexpr uint64_t watched_address = 0x00007FFF12345000ULL;
  constexpr auto watch = rocjitsu::KfdProcess::DebugSession::AddressWatch::from_kfd(
      watched_address, 0xFFFFFF80u, KFD_DBG_TRAP_ADDRESS_WATCH_MODE_ALL);

  EXPECT_EQ(watch.mask, 0xFFFFFFFFFFFFFF80ULL);
  EXPECT_TRUE(watch.overlaps(watched_address + 4, sizeof(uint32_t)));
  EXPECT_FALSE(watch.overlaps(watched_address + 128, sizeof(uint32_t)));
  EXPECT_FALSE(watch.overlaps(watched_address ^ (uint64_t{1} << 32), sizeof(uint32_t)))
      << "equal low 32 bits must not alias a different upper address";
}

TEST(KfdAddressWatchTest, OneAccessReportsEveryMatchingHardwareSlot) {
  constexpr uint64_t address = 0x00007FFF12345013ULL;
  rocjitsu::KfdProcess::DebugSession session;
  session.address_watches[0] = rocjitsu::KfdProcess::DebugSession::AddressWatch::from_kfd(
      address & ~uint64_t{3}, 0xFFFFFFFCu, KFD_DBG_TRAP_ADDRESS_WATCH_MODE_ALL);
  session.address_watches[1] = rocjitsu::KfdProcess::DebugSession::AddressWatch::from_kfd(
      address, 0xFFFFFFFFu, KFD_DBG_TRAP_ADDRESS_WATCH_MODE_NONREAD);
  session.address_watches[2] = rocjitsu::KfdProcess::DebugSession::AddressWatch::from_kfd(
      address, 0xFFFFFFFFu, KFD_DBG_TRAP_ADDRESS_WATCH_MODE_ALL);
  session.address_watches[3] = rocjitsu::KfdProcess::DebugSession::AddressWatch::from_kfd(
      address, 0xFFFFFFFFu, KFD_DBG_TRAP_ADDRESS_WATCH_MODE_READ);

  // The mode sets the driver hands down, mirroring on_wave_watchpoint().
  constexpr uint32_t kAll = uint32_t{1} << KFD_DBG_TRAP_ADDRESS_WATCH_MODE_ALL;
  constexpr uint32_t kWriteModes = kAll | (uint32_t{1} << KFD_DBG_TRAP_ADDRESS_WATCH_MODE_NONREAD);
  constexpr uint32_t kReadModes = kAll | (uint32_t{1} << KFD_DBG_TRAP_ADDRESS_WATCH_MODE_READ);
  EXPECT_EQ(session.matching_address_watch_slots(address, 1, kWriteModes), 0b0111u);
  EXPECT_EQ(session.matching_address_watch_slots(address, 1, kReadModes), 0b1101u);
}

// kfd_ioctl.h documents NONREAD as "write or atomic operations only", and
// rocdbgapi maps the STORE_AND_RMW kind a plain `(gdb) watch` requests onto it
// (os_driver.h). An atomic read-modify-write must therefore trip a NONREAD
// watch: comparing the programmed mode against the access mode for equality
// silently dropped every watchpoint on a variable updated by atomicAdd().
TEST(KfdAddressWatchTest, AtomicAccessTripsNonreadAndAtomicWatches) {
  constexpr uint64_t address = 0x00007FFF12345013ULL;
  rocjitsu::KfdProcess::DebugSession session;
  session.address_watches[0] = rocjitsu::KfdProcess::DebugSession::AddressWatch::from_kfd(
      address, 0xFFFFFFFFu, KFD_DBG_TRAP_ADDRESS_WATCH_MODE_NONREAD);
  session.address_watches[1] = rocjitsu::KfdProcess::DebugSession::AddressWatch::from_kfd(
      address, 0xFFFFFFFFu, KFD_DBG_TRAP_ADDRESS_WATCH_MODE_ATOMIC);
  session.address_watches[2] = rocjitsu::KfdProcess::DebugSession::AddressWatch::from_kfd(
      address, 0xFFFFFFFFu, KFD_DBG_TRAP_ADDRESS_WATCH_MODE_READ);

  constexpr uint32_t kAll = uint32_t{1} << KFD_DBG_TRAP_ADDRESS_WATCH_MODE_ALL;
  constexpr uint32_t kNonread = uint32_t{1} << KFD_DBG_TRAP_ADDRESS_WATCH_MODE_NONREAD;
  constexpr uint32_t kAtomic = uint32_t{1} << KFD_DBG_TRAP_ADDRESS_WATCH_MODE_ATOMIC;

  EXPECT_EQ(session.matching_address_watch_slots(address, 4, kAll | kNonread | kAtomic), 0b011u)
      << "an atomic RMW must trip both the write watch and the atomic watch";
  // A plain write is not an atomic, so it must not trip the ATOMIC-only watch.
  EXPECT_EQ(session.matching_address_watch_slots(address, 4, kAll | kNonread), 0b001u);
}

// Local mode borrows the debugger's own fd (the session does not own it), so
// DISABLE must leave it open for the debugger to close. Only daemon mode, which
// dup'd the fd via SCM_RIGHTS, releases it on teardown.
TEST_F(KfdIoctlTest, DbgTrapLocalDisableLeavesDebuggerFdOpen) {
  const int fd = make_debug_fd();
  kfd_ioctl_dbg_trap_args en{};
  en.pid = static_cast<uint32_t>(getpid());
  en.op = KFD_IOC_DBG_TRAP_ENABLE;
  en.enable.dbg_fd = fd;
  ASSERT_EQ(driver_->ioctl(AMDKFD_IOC_DBG_TRAP, &en), 0);

  kfd_ioctl_dbg_trap_args dis{};
  dis.pid = static_cast<uint32_t>(getpid());
  dis.op = KFD_IOC_DBG_TRAP_DISABLE;
  ASSERT_EQ(driver_->ioctl(AMDKFD_IOC_DBG_TRAP, &dis), 0);

  EXPECT_NE(fcntl(fd, F_GETFD), -1) << "local-mode DISABLE must not close the debugger's fd";
}

TEST_F(KfdIoctlTest, DbgTrapDisableResumesStoppedQueue) {
  const int fd = make_debug_fd();
  kfd_ioctl_dbg_trap_args en{};
  en.pid = static_cast<uint32_t>(getpid());
  en.op = KFD_IOC_DBG_TRAP_ENABLE;
  en.enable.dbg_fd = fd;
  ASSERT_EQ(driver_->ioctl(AMDKFD_IOC_DBG_TRAP, &en), 0);

  alignas(rocjitsu::amdgpu::kAqlPacketBytes) std::array<uint8_t, 4096> ring{};
  uint64_t read_pointer = 0;
  uint64_t write_pointer = 0;
  kfd_ioctl_create_queue_args create{};
  create.gpu_id = kGpuId;
  create.queue_type = KFD_IOC_QUEUE_TYPE_COMPUTE_AQL;
  create.ring_base_address = reinterpret_cast<uint64_t>(ring.data());
  create.ring_size = static_cast<uint32_t>(ring.size());
  create.read_pointer_address = reinterpret_cast<uint64_t>(&read_pointer);
  create.write_pointer_address = reinterpret_cast<uint64_t>(&write_pointer);
  ASSERT_EQ(driver_->ioctl(AMDKFD_IOC_CREATE_QUEUE, &create), 0);

  rocjitsu::amdgpu::Wavefront *wave = nullptr;
  soc_->for_each_cp([&](rocjitsu::amdgpu::CommandProcessor *cp) {
    if (wave != nullptr || cp->compute_units().empty()) {
      return;
    }
    wave = cp->compute_units().front()->dispatch_wf(/*wg_id=*/0, /*pc=*/0x600000000ULL,
                                                    /*sgprs=*/16, /*vgprs=*/4);
  });
  ASSERT_NE(wave, nullptr);
  wave->set_process_id(driver_->local_process_id());
  wave->set_queue_id(create.queue_id);
  wave->set_debug_halted(true);
  wave->set_debug_suspended(true);
  wave->set_debug_single_step(true);

  kfd_ioctl_dbg_trap_args dis{};
  dis.pid = static_cast<uint32_t>(getpid());
  dis.op = KFD_IOC_DBG_TRAP_DISABLE;
  ASSERT_EQ(driver_->ioctl(AMDKFD_IOC_DBG_TRAP, &dis), 0);

  EXPECT_FALSE(wave->debug_halted());
  EXPECT_FALSE(wave->debug_suspended());
  EXPECT_FALSE(wave->debug_single_step());
}

// The kernel copies min(user_size, sizeof(runtime_info)) bytes back and reports
// the full struct size. An undersized buffer must truncate the copy — never
// writing past the caller's buffer — while still reporting sizeof(kfd_runtime_info).
TEST_F(KfdIoctlTest, DbgTrapEnableUndersizedRuntimeInfoTruncates) {
  kfd_ioctl_runtime_enable_args rt{};
  rt.mode_mask = KFD_RUNTIME_ENABLE_MODE_ENABLE_MASK;
  rt.r_debug = 0xcafef00d;
  ASSERT_EQ(driver_->ioctl(AMDKFD_IOC_RUNTIME_ENABLE, &rt), 0);

  // Buffer smaller than kfd_runtime_info, backed by a full-size array so an
  // overrunning copy is caught by the sentinel check below.
  constexpr uint32_t kSmall = 8;
  static_assert(kSmall < sizeof(kfd_runtime_info));
  constexpr uint8_t kSentinel = 0xCD;
  std::array<uint8_t, sizeof(kfd_runtime_info)> buf;
  buf.fill(kSentinel);

  kfd_ioctl_dbg_trap_args en{};
  en.pid = static_cast<uint32_t>(getpid());
  en.op = KFD_IOC_DBG_TRAP_ENABLE;
  en.enable.dbg_fd = make_debug_fd();
  en.enable.rinfo_ptr = reinterpret_cast<uint64_t>(buf.data());
  en.enable.rinfo_size = kSmall;
  ASSERT_EQ(driver_->ioctl(AMDKFD_IOC_DBG_TRAP, &en), 0);

  EXPECT_EQ(en.enable.rinfo_size, sizeof(kfd_runtime_info)); // full size reported
  for (size_t i = kSmall; i < buf.size(); ++i) {
    EXPECT_EQ(buf[i], kSentinel) << "runtime-info copy overran the undersized buffer at byte " << i;
  }
}

// Exercises the RemoteDriver client stub against an in-process server that runs
// the real daemon-mode handler. A debugger may hand kfd_dbg_trap_enable a
// runtime-info buffer larger than kfd_runtime_info; the handler fills only
// sizeof(kfd_runtime_info) and reports that size, so bytes past it must survive
// the RPC round trip (local mode preserves them; the daemon path used to clobber
// them). Routing through RemoteDriver also locks in the DBG_TRAP embedded-pointer
// marshalling — a crash there would take the server thread, and thus this test
// process, down.
TEST_F(KfdIoctlTest, DbgTrapEnableOversizedRuntimeInfoPreservesTailInDaemonMode) {
  ASSERT_NE(soc_, nullptr);

  rocjitsu::SimulatedKfd daemon_driver(*soc_, /*daemon_mode=*/true);
  const pid_t kClientPid = getpid();
  uint32_t process_id = daemon_driver.open_process(kClientPid);
  ASSERT_NE(process_id, 0u);

  int sv[2];
  ASSERT_EQ(socketpair(AF_UNIX, SOCK_STREAM, 0, sv), 0) << strerror(errno);

  // Minimal stand-in for the daemon's RPC_IOCTL loop: reconstruct the inlined
  // runtime-info pointer exactly as tools/rocjitsu does, run the real handler,
  // then echo the args (plus any inline tail) back to the client. jthread (not
  // thread) so an ASSERT_* failure below unwinds without calling
  // std::terminate() on a still-joinable thread.
  std::jthread server([&, server_fd = sv[1]] {
    for (;;) {
      rocjitsu::RpcHeader hdr{};
      int in_fds[3] = {-1, -1, -1};
      size_t num_in = 3;
      if (rocjitsu::rpc_recv_msg(server_fd, &hdr, sizeof(hdr), in_fds, &num_in) <= 0) {
        break;
      }
      if (hdr.opcode != rocjitsu::RPC_IOCTL) {
        rocjitsu::RpcHeader resp{};
        resp.request_id = hdr.request_id;
        rocjitsu::rpc_send_exact(server_fd, &resp, sizeof(resp));
        if (hdr.opcode == rocjitsu::RPC_CLOSE) {
          break;
        }
        continue;
      }
      std::vector<uint8_t> payload(hdr.payload_bytes);
      if (!rocjitsu::rpc_recv_exact(server_fd, payload.data(), hdr.payload_bytes)) {
        break;
      }
      auto *ireq = reinterpret_cast<rocjitsu::RpcIoctlRequest *>(payload.data());
      const uint32_t cmd = ireq->ioctl_cmd;
      const size_t buf_size = ireq->args_bytes;
      uint8_t *buf = payload.data() + sizeof(rocjitsu::RpcIoctlRequest);

      const size_t arg_size = rocjitsu::ioctl_arg_size(cmd);
      if (cmd == AMDKFD_IOC_DBG_TRAP && buf_size > arg_size) {
        auto *dbg = reinterpret_cast<kfd_ioctl_dbg_trap_args *>(buf);
        if (dbg->op == KFD_IOC_DBG_TRAP_ENABLE) {
          dbg->enable.rinfo_ptr = reinterpret_cast<uint64_t>(buf + arg_size);
        }
      }

      int mem_fd = num_in > 1 ? in_fds[1] : -1;
      const int proc_fd = num_in > 2 ? in_fds[2] : -1;
      const int result = daemon_driver.ioctl(process_id, cmd, buf, &mem_fd, proc_fd);
      if (num_in > 0 && in_fds[0] >= 0) {
        ::close(in_fds[0]);
      }
      if (mem_fd >= 0) {
        ::close(mem_fd);
      }
      if (proc_fd >= 0) {
        ::close(proc_fd);
      }

      rocjitsu::RpcHeader resp{};
      resp.opcode = rocjitsu::RPC_IOCTL;
      resp.request_id = hdr.request_id;
      resp.result = result;
      resp.payload_bytes = static_cast<uint32_t>(buf_size);
      if (!rocjitsu::rpc_send_exact(server_fd, &resp, sizeof(resp))) {
        break;
      }
      if (buf_size > 0 && !rocjitsu::rpc_send_exact(server_fd, buf, buf_size)) {
        break;
      }
    }
    ::close(server_fd);
  });

  rocjitsu::RemoteDriver rd(sv[0]);

  // Runtime-enable so the session reports ENABLED and carries r_debug/ttmp.
  kfd_ioctl_runtime_enable_args rt{};
  rt.mode_mask = KFD_RUNTIME_ENABLE_MODE_ENABLE_MASK | KFD_RUNTIME_ENABLE_MODE_TTMP_SAVE_MASK;
  rt.r_debug = 0xcafef00d;
  ASSERT_EQ(rd.ioctl(AMDKFD_IOC_RUNTIME_ENABLE, &rt), 0);

  // Oversized runtime-info buffer: the 16-byte struct plus a 32-byte tail,
  // pre-filled with a sentinel the handler must leave untouched.
  constexpr size_t kCapacity = sizeof(kfd_runtime_info) + 32;
  constexpr uint8_t kSentinel = 0xAB;
  std::array<uint8_t, kCapacity> rinfo_buf;
  rinfo_buf.fill(kSentinel);

  // A live fd for the now-active daemon-mode validation; the daemon adopts it on
  // ENABLE and releases it on DISABLE (RAII), so it is not tracked/closed here.
  int notifier = eventfd(0, EFD_CLOEXEC | EFD_NONBLOCK);
  ASSERT_GE(notifier, 0);

  kfd_ioctl_dbg_trap_args args{};
  args.pid = static_cast<uint32_t>(kClientPid);
  args.op = KFD_IOC_DBG_TRAP_ENABLE;
  args.enable.dbg_fd = notifier;
  args.enable.rinfo_ptr = reinterpret_cast<uint64_t>(rinfo_buf.data());
  args.enable.rinfo_size = static_cast<uint32_t>(kCapacity);

  ASSERT_EQ(rd.ioctl(AMDKFD_IOC_DBG_TRAP, &args), 0);

  // Returned info: the handler reports the true struct size, not the capacity,
  // and fills the runtime state the debugger expects.
  EXPECT_EQ(args.enable.rinfo_size, sizeof(kfd_runtime_info));
  kfd_runtime_info info{};
  std::memcpy(&info, rinfo_buf.data(), sizeof(info));
  EXPECT_EQ(info.runtime_state, static_cast<uint32_t>(DEBUG_RUNTIME_STATE_ENABLED));
  EXPECT_EQ(info.r_debug, 0xcafef00dULL);
  EXPECT_EQ(info.ttmp_setup, 1u);

  // Tail: every byte past the struct must retain the sentinel.
  for (size_t i = sizeof(kfd_runtime_info); i < kCapacity; ++i) {
    EXPECT_EQ(rinfo_buf[i], kSentinel) << "runtime-info tail clobbered at byte " << i;
  }

  // Daemon liveness: a follow-up ioctl still round-trips, proving the server
  // survived the embedded-pointer marshalling and is still serving requests.
  kfd_ioctl_dbg_trap_args dis{};
  dis.pid = static_cast<uint32_t>(kClientPid);
  dis.op = KFD_IOC_DBG_TRAP_DISABLE;
  EXPECT_EQ(rd.ioctl(AMDKFD_IOC_DBG_TRAP, &dis), 0);

  rd.close(); // sends RPC_CLOSE so the server loop exits
  server.join();
  EXPECT_EQ(daemon_driver.close(process_id), 0);
}

TEST_F(KfdIoctlCdna5Test, DbgTrapCwsrRoundTripPreservesGfx1250WaveState) {
  constexpr uint64_t kCwsrAddress = 0x600100000ULL;
  constexpr uint32_t kCwsrSize = 0x40000;
  constexpr uint32_t kStatus = 1u | (5u << 1) | (1u << 7) | (1u << 19);
  constexpr uint32_t kMode = (1u << 25) | (0xA5u << 12) | 0xF0u;
  constexpr uint32_t kTrapsts = 0x7Fu | (1u << 7) | (1u << 8) | (1u << 10) | (1u << 11) |
                                (0x7u << 12) | (0x1Fu << 22) | (1u << 28) | (0x3u << 30);
  constexpr uint32_t kTrapCtrl = 0x2AAu;
  constexpr uint32_t kXnackStatePriv = 0x00057F7Fu;
  constexpr uint32_t kEditedXnackStatePriv = 0x00015555u;
  constexpr uint32_t kXnackMask = 0xA5A55A5Au;
  constexpr uint32_t kNumVgprs = 1024;

  std::vector<uint8_t> cwsr(static_cast<size_t>(kCwsrSize) * soc_->num_xcds());
  auto process = driver_->find_process(driver_->local_process_id());
  ASSERT_NE(process, nullptr);
  process->map_pages(kCwsrAddress, cwsr.data(), cwsr.size());

  kfd_ioctl_runtime_enable_args runtime{};
  runtime.mode_mask = KFD_RUNTIME_ENABLE_MODE_ENABLE_MASK;
  ASSERT_EQ(driver_->ioctl(AMDKFD_IOC_RUNTIME_ENABLE, &runtime), 0);

  const int notifier = eventfd(0, EFD_CLOEXEC | EFD_NONBLOCK);
  ASSERT_GE(notifier, 0);
  debug_fds_.push_back(notifier);
  kfd_ioctl_dbg_trap_args enable{};
  enable.pid = static_cast<uint32_t>(getpid());
  enable.op = KFD_IOC_DBG_TRAP_ENABLE;
  enable.enable.dbg_fd = notifier;
  enable.enable.exception_mask = KFD_EC_MASK(EC_QUEUE_WAVE_TRAP);
  ASSERT_EQ(driver_->ioctl(AMDKFD_IOC_DBG_TRAP, &enable), 0);

  alignas(rocjitsu::amdgpu::kAqlPacketBytes) std::array<uint8_t, 4096> ring{};
  amd_queue_v2_t queue_descriptor{};
  const uint64_t queue_descriptor_address = reinterpret_cast<uint64_t>(&queue_descriptor);
  process->map_pages(queue_descriptor_address, &queue_descriptor, sizeof(queue_descriptor));
  kfd_ioctl_create_queue_args create{};
  create.gpu_id = kCdna5GpuId;
  create.queue_type = KFD_IOC_QUEUE_TYPE_COMPUTE_AQL;
  create.ring_base_address = reinterpret_cast<uint64_t>(ring.data());
  create.ring_size = static_cast<uint32_t>(ring.size());
  create.read_pointer_address =
      queue_descriptor_address + offsetof(amd_queue_v2_t, read_dispatch_id);
  create.write_pointer_address =
      queue_descriptor_address + offsetof(amd_queue_v2_t, write_dispatch_id);
  create.ctx_save_restore_address = kCwsrAddress;
  create.ctx_save_restore_size = kCwsrSize;
  ASSERT_EQ(driver_->ioctl(AMDKFD_IOC_CREATE_QUEUE, &create), 0);

  kfd_queue_snapshot_entry snapshot_entry{};
  kfd_ioctl_dbg_trap_args snapshot{};
  snapshot.pid = static_cast<uint32_t>(getpid());
  snapshot.op = KFD_IOC_DBG_TRAP_GET_QUEUE_SNAPSHOT;
  snapshot.queue_snapshot.exception_mask = KFD_EC_MASK(EC_QUEUE_NEW);
  snapshot.queue_snapshot.snapshot_buf_ptr = reinterpret_cast<uint64_t>(&snapshot_entry);
  snapshot.queue_snapshot.num_queues = 1;
  snapshot.queue_snapshot.entry_size = sizeof(snapshot_entry);
  ASSERT_EQ(driver_->ioctl(AMDKFD_IOC_DBG_TRAP, &snapshot), 0);

  rocjitsu::amdgpu::ComputeUnitCore *cu = nullptr;
  soc_->for_each_cp([&](rocjitsu::amdgpu::CommandProcessor *cp) {
    if (cu == nullptr && !cp->compute_units().empty()) {
      cu = cp->compute_units().front();
    }
  });
  ASSERT_NE(cu, nullptr);
  auto *wave = cu->dispatch_wf(/*wg_id=*/0, /*pc=*/0x600000000ULL, /*sgprs=*/16, kNumVgprs);
  ASSERT_NE(wave, nullptr);
  wave->set_process_id(driver_->local_process_id());
  wave->set_queue_id(create.queue_id);
  wave->set_dispatch_id(7);
  wave->set_status_raw(kStatus);
  wave->set_mode_raw(kMode);
  wave->set_trapsts(kTrapsts);
  wave->set_gfx12_trap_ctrl_raw(kTrapCtrl);
  wave->set_gfx1250_xnack_state_priv_raw(kXnackStatePriv);
  wave->set_gfx1250_xnack_mask_raw(kXnackMask);
  auto decoder = rocjitsu::Decoder::create(rocjitsu::IsaFamily::Cdna5);
  const auto issue = [&](rocjitsu::amdgpu::Wavefront &wf, uint32_t word) {
    auto inst = decoder->decode_window(std::span(&word, 1));
    ASSERT_TRUE(inst.succeeded());
    ASSERT_TRUE(cu->execute_instruction(inst.value().get(), wf).succeeded());
  };
  for (uint32_t saved_flags = 0; saved_flags < 4; ++saved_flags) {
    for (uint32_t edited_flags = 0; edited_flags < 4; ++edited_flags) {
      SCOPED_TRACE(testing::Message()
                   << "saved_flags=" << saved_flags << " edited_flags=" << edited_flags);
      const bool incoming = (saved_flags & 1u) != 0;
      const bool edited = (edited_flags & 1u) != 0;
      const bool saved_barrier = (saved_flags & 2u) != 0;
      const bool in_handler = saved_barrier && edited;
      if (incoming) {
        auto *sender = cu->dispatch_wf(0, wave->pc, 16, 4);
        ASSERT_NE(sender, nullptr);
        sender->set_process_id(wave->process_id());
        sender->set_queue_id(wave->queue_id());
        sender->set_dispatch_id(wave->dispatch_id());
        sender->set_status_raw(rocjitsu::amdgpu::Wavefront::kStatusInTgMask);
        issue(*sender, 0xbfb40000u); // s_wakeup
        sender->halt(rocjitsu::amdgpu::Wavefront::CpCompletionNotice::Suppress);
      }
      // The two workgroup flags carry independent values through the record.
      wave->set_workgroup_barrier_complete(saved_barrier);
      issue(*wave, 0xb8820844u); // s_getreg_b32 s2, hwreg(STATE_PRIV,1,2)
      ASSERT_EQ(wave->debug_read_sgpr(2), saved_flags);
      wave->set_gfx1250_xnack_state_priv_raw(kXnackStatePriv);
      wave->set_trap_saved_status(kStatus);
      wave->set_in_trap_handler(in_handler);
      wave->set_debug_halted(true);

      uint32_t queue_id = create.queue_id;
      kfd_ioctl_dbg_trap_args control{};
      control.pid = static_cast<uint32_t>(getpid());
      control.op = KFD_IOC_DBG_TRAP_SUSPEND_QUEUES;
      control.suspend_queues.queue_array_ptr = reinterpret_cast<uint64_t>(&queue_id);
      control.suspend_queues.num_queues = 1;
      ASSERT_EQ(driver_->ioctl(AMDKFD_IOC_DBG_TRAP, &control), 1);

      const auto memory = soc_->gpu_vm().snapshot_vmid(driver_->local_process_id());
      ASSERT_TRUE(memory);
      std::vector<rocjitsu::kmd::CwsrWaveState> states(1);
      states[0].num_sgprs = 16;
      states[0].num_vgprs = kNumVgprs;
      ASSERT_TRUE(rocjitsu::kmd::deserialize_queue_cwsr(
          kCwsrAddress, kCwsrSize, states,
          [&](uint64_t address) {
            const auto value = memory->atomic_load(address, sizeof(uint32_t));
            return value.outcome == rocjitsu::amdgpu::VmAccessOutcome::Complete
                       ? static_cast<uint32_t>(value.value)
                       : 0;
          },
          rocjitsu::IsaFamily::Cdna5));
      EXPECT_EQ((states[0].state_priv >> 1) & 3u, saved_flags);
      EXPECT_EQ(states[0].state_priv & ((1u << 19) | (1u << 20)), (1u << 19) | (1u << 20));
      EXPECT_EQ(states[0].mode, kMode);
      EXPECT_EQ(states[0].trap_ctrl, kTrapCtrl);
      EXPECT_EQ(states[0].xnack_state_priv, kXnackStatePriv);
      EXPECT_EQ(states[0].xnack_mask, kXnackMask);

      states[0].wave_stopped = false;
      states[0].state_priv = (states[0].state_priv & ~6u) | (edited_flags << 1);
      states[0].xnack_state_priv = kEditedXnackStatePriv;
      ASSERT_TRUE(rocjitsu::kmd::serialize_queue_cwsr(
                      kCwsrAddress, kCwsrSize, states,
                      [&](uint64_t address, uint32_t value) {
                        (void)memory->atomic_store(address, sizeof(value), value);
                      },
                      rocjitsu::IsaFamily::Cdna5)
                      .ok);
      control.op = KFD_IOC_DBG_TRAP_RESUME_QUEUES;
      control.resume_queues.queue_array_ptr = reinterpret_cast<uint64_t>(&queue_id);
      control.resume_queues.num_queues = 1;
      // A failed restore releases queue suspension and preserves the existing halt and flags.
      if (edited != incoming) {
        const auto valid_header = vm_read32(kCwsrAddress, driver_->local_process_id());
        ASSERT_EQ(vm_write32(kCwsrAddress, 0, driver_->local_process_id()),
                  rocjitsu::amdgpu::VmAccessOutcome::Complete);
        EXPECT_EQ(driver_->ioctl(AMDKFD_IOC_DBG_TRAP, &control), 0);
        EXPECT_NE(queue_id & KFD_DBG_QUEUE_ERROR_MASK, 0u);
        EXPECT_FALSE(wave->debug_suspended());
        EXPECT_TRUE(wave->debug_halted());
        EXPECT_EQ(wave->sleep_wakeup(), incoming);
        EXPECT_EQ(wave->workgroup_barrier_complete(), saved_barrier);
        ASSERT_EQ(vm_write32(kCwsrAddress, valid_header, driver_->local_process_id()),
                  rocjitsu::amdgpu::VmAccessOutcome::Complete);
        queue_id = create.queue_id;
      }
      ASSERT_EQ(driver_->ioctl(AMDKFD_IOC_DBG_TRAP, &control), 1);

      EXPECT_EQ(wave->status_raw(),
                in_handler ? kStatus | rocjitsu::amdgpu::Wavefront::kStatusPrivMask : kStatus);
      EXPECT_EQ(wave->in_trap_handler(), in_handler);
      EXPECT_EQ(wave->mode_raw(), kMode);
      EXPECT_EQ(wave->trapsts(), kTrapsts);
      EXPECT_EQ(wave->gfx12_trap_ctrl_raw(), kTrapCtrl);
      EXPECT_EQ(wave->gfx1250_xnack_state_priv_raw(), kEditedXnackStatePriv);
      EXPECT_EQ(wave->gfx1250_xnack_mask_raw(), kXnackMask);
      EXPECT_FALSE(wave->debug_halted());
      issue(*wave, 0xb8820844u);
      EXPECT_EQ(wave->debug_read_sgpr(2), edited_flags);
      issue(*wave, 0xbf83007fu); // s_sleep 127
      EXPECT_EQ(wave->sleep_cycles(), edited ? 0u : 8128u);
      EXPECT_FALSE(wave->sleep_wakeup());
      wave->set_sleep_cycles(0);
      wave->set_in_trap_handler(false);
    }
  }
}

TEST_F(KfdIoctlCdna5Test, ScratchScoreboardSlotsRestartOnEachShaderEngine) {
  constexpr uint32_t kScratchSlotsPerCu = 32;
  constexpr uint32_t kCusPerShaderEngine = 16;
  constexpr uint32_t kScratchSlotsPerShaderEngine = kScratchSlotsPerCu * kCusPerShaderEngine;

  auto *xcd = soc_->xcd(0);
  ASSERT_NE(xcd, nullptr);
  ASSERT_EQ(xcd->num_shader_engines(), 2u);
  auto *se0 = xcd->shader_engine(0);
  auto *se1 = xcd->shader_engine(1);
  ASSERT_EQ(se0->num_compute_units(), kCusPerShaderEngine);
  ASSERT_EQ(se1->num_compute_units(), kCusPerShaderEngine);

  auto *se0_last_cu = se0->compute_unit(15);
  auto *se1_first_cu = se1->compute_unit(0);
  ASSERT_EQ(se0_last_cu->scratch_slots_per_cu(), kScratchSlotsPerCu);
  ASSERT_EQ(se1_first_cu->scratch_slots_per_cu(), kScratchSlotsPerCu);
  auto *se0_last_wave = se0_last_cu->dispatch_wf_at(
      /*wf_id=*/kScratchSlotsPerCu - 1, /*wg_id=*/0, /*pc=*/0x600000000ULL,
      /*sgprs=*/16, /*vgprs=*/4);
  auto *se1_first_wave = se1_first_cu->dispatch_wf_at(
      /*wf_id=*/0, /*wg_id=*/1, /*pc=*/0x600001000ULL, /*sgprs=*/16, /*vgprs=*/4);
  ASSERT_NE(se0_last_wave, nullptr);
  ASSERT_NE(se1_first_wave, nullptr);

  EXPECT_EQ(se0_last_wave->shader_engine_id(), 0u);
  EXPECT_EQ(se0_last_wave->scratch_scoreboard_id(), kScratchSlotsPerShaderEngine - 1);
  EXPECT_EQ(se1_first_wave->shader_engine_id(), 1u);
  EXPECT_EQ(se1_first_wave->scratch_scoreboard_id(), 0u);
  EXPECT_EQ(se1_first_wave->shader_engine_id() * kScratchSlotsPerShaderEngine +
                se1_first_wave->scratch_scoreboard_id(),
            kScratchSlotsPerShaderEngine);
}

TEST_F(KfdIoctlCdna5Test, ScratchGrowthPreservesSpillsFromOverlappingDispatches) {
  using namespace rocjitsu;
  using namespace rocjitsu::amdhsa;
  constexpr uint64_t kCodeAddress = 0x10000;
  constexpr uint64_t kScratchPool = 0x1'0000'0000ULL;
  constexpr uint32_t kSentinel = 0x12345678;
  constexpr uint32_t kWaveSize = 32;
  const uint32_t process_id = driver_->local_process_id();
  auto process = driver_->find_process(process_id);
  ASSERT_NE(process, nullptr);

  alignas(4096) std::array<uint8_t, 3 * 4096> code{};
  for (uint32_t i = 0; i < 3; ++i) {
    kernel_descriptor_t kd{};
    kd.kernel_code_entry_byte_offset = sizeof(kd);
    kd.private_segment_fixed_size = 32u << i;
    std::memcpy(code.data() + i * 4096, &kd, sizeof(kd));
    util::FailureOr<uint32_t> maybe_s_endpgm_3 = build_s_endpgm(rocjitsu::IsaFamily::Cdna5);
    ASSERT_TRUE(maybe_s_endpgm_3.succeeded());
    const uint32_t endpgm = maybe_s_endpgm_3.value();
    std::memcpy(code.data() + i * 4096 + sizeof(kd), &endpgm, sizeof(endpgm));
  }
  process->map_pages(kCodeAddress, code.data(), code.size());

  // Use the real KFD scratch callbacks, with one queue on the last XCD and
  // another on XCD zero. Both queues share the process's scratch VA.
  std::array<amdgpu::CommandProcessor *, 2> cps{
      soc_->xcd(soc_->num_xcds() - 1)->command_processor(), soc_->xcd(0)->command_processor()};
  alignas(4096) std::array<std::array<hsa_kernel_dispatch_packet_t, 64>, 2> rings{};
  alignas(64) std::array<std::array<uint64_t, 3>, 2> pointers{};
  std::array<uint64_t, 2> registrations{};
  for (uint32_t i = 0; i < cps.size(); ++i) {
    amdgpu::ComputeQueueConfig queue{};
    queue.address_space = process->gpu(0).address_space;
    queue.process_id = process_id;
    queue.queue_id = i + 1;
    queue.ring_base_va = reinterpret_cast<uint64_t>(rings[i].data());
    queue.ring_size = sizeof(rings[i]);
    queue.read_ptr_va = reinterpret_cast<uint64_t>(&pointers[i][0]);
    queue.write_ptr_va = reinterpret_cast<uint64_t>(&pointers[i][1]);
    queue.doorbell_va = reinterpret_cast<uint64_t>(&pointers[i][2]);
    queue.doorbell_mode = amdgpu::QueueDoorbellMode::VmPolled;
    process->map_pages(queue.ring_base_va, rings[i].data(), sizeof(rings[i]));
    process->map_pages(queue.read_ptr_va, pointers[i].data(), sizeof(pointers[i]));
    registrations[i] = cps[i]->register_queue(std::move(queue));
    ASSERT_NE(registrations[i], 0u);
  }

  class HoldSpillPlugin final : public ExecutionPlugin {
  public:
    explicit HoldSpillPlugin(std::function<void(amdgpu::Wavefront &)> spill)
        : ExecutionPlugin("hold-scratch-spills"), spill_(std::move(spill)) {}
    void onAmdgpuWavefrontDispatched(amdgpu::Wavefront &wf) override {
      spill_(wf);
      wf.set_debug_halted(true);
    }

  private:
    std::function<void(amdgpu::Wavefront &)> spill_;
  };
  std::vector<amdgpu::Wavefront *> waves;
  auto group = std::make_shared<ExecutionPluginGroup>(PluginSinkConfig{});
  ASSERT_TRUE(group->add(std::make_unique<HoldSpillPlugin>([&](amdgpu::Wavefront &wf) {
    EXPECT_EQ(vm_write32(wf.scratch_base(), kSentinel + waves.size(), process_id),
              amdgpu::VmAccessOutcome::Complete);
    waves.push_back(&wf);
  })));
  soc_->set_plugin_group(group);

  const auto mapped_page = [&](uint64_t address) {
    std::shared_lock lock(process->page_table_mutex_);
    const auto page = process->page_table_.find(address >> KfdProcess::kPageShift);
    return page == process->page_table_.end() || page->second.host_extents.empty()
               ? nullptr
               : page->second.host_extents.front().host_ptr;
  };
  std::vector<uint8_t *> spill_pages;
  const auto allocation_bytes = [&]() {
    uint64_t size = 0;
    std::lock_guard lock(process->alloc_mutex_);
    for (const auto &[handle, allocation] : process->allocations_) {
      size += allocation.size;
    }
    return size;
  };
  size_t scratch_slots = 0;
  for (auto *cu : soc_->all_cus()) {
    scratch_slots += cu->scratch_slots_per_cu();
  }
  // Grow twice, then repeat the last size while all earlier spills stay live.
  for (uint32_t dispatch = 0; dispatch < 4; ++dispatch) {
    const uint32_t kernel_index = std::min(dispatch, 2u);
    const uint32_t wave_bytes = 1024u << kernel_index;
    const uint32_t queue = dispatch == 0 ? 0 : 1;
    const uint32_t slot = dispatch == 0 ? 0 : dispatch - 1;
    auto &packet = rings[queue][slot];
    packet.setup = 1;
    packet.workgroup_size_x = packet.grid_size_x = kWaveSize;
    packet.workgroup_size_y = packet.workgroup_size_z = 1;
    packet.grid_size_y = packet.grid_size_z = 1;
    packet.kernel_object = kCodeAddress + kernel_index * 4096;
    packet.header = HSA_PACKET_TYPE_KERNEL_DISPATCH; // Allow overlapping dispatches.
    pointers[queue][1] = pointers[queue][2] = slot + 1;
    engine_->schedule_event_now(cps[queue]->doorbell_event());
    for (unsigned step = 0; step < 1000 && waves.size() <= dispatch; ++step) {
      (void)engine_->step();
    }
    ASSERT_EQ(waves.size(), dispatch + 1);
    spill_pages.push_back(mapped_page(waves.back()->scratch_base()));
    ASSERT_NE(spill_pages.back(), nullptr);
    if (dispatch > 0) {
      EXPECT_LT(waves.back()->scratch_base() + wave_bytes, waves.front()->scratch_base());
    }
    for (uint32_t i = 0; i < waves.size(); ++i) {
      EXPECT_TRUE(waves[i]->debug_halted());
      EXPECT_EQ(mapped_page(waves[i]->scratch_base()), spill_pages[i]);
      EXPECT_EQ(vm_read32(waves[i]->scratch_base(), process_id), kSentinel + i)
          << "dispatch " << dispatch << " replaced the live spill from dispatch " << i;
    }
    const size_t pool_bytes = scratch_slots * wave_bytes;
    EXPECT_EQ(allocation_bytes(), pool_bytes) << "growth should allocate only the missing tail";
    const auto access = soc_->gpu_vm().snapshot_vmid(process_id);
    ASSERT_TRUE(access);
    EXPECT_EQ(access->query_access(kScratchPool, pool_bytes, amdgpu::VmAccessKind::Atomic),
              amdgpu::VmAccessOutcome::Complete);
  }

  // Exercise the actual driver-owned scratch mapping across fork. Private
  // anonymous backing would copy this store instead of sharing it with us.
  const pid_t child = fork();
  ASSERT_GE(child, 0);
  if (child == 0) {
    spill_pages.front()[0] ^= 0xFF;
    _exit(0);
  }
  int status = 0;
  ASSERT_EQ(waitpid(child, &status, 0), child);
  ASSERT_TRUE(WIFEXITED(status));
  ASSERT_EQ(WEXITSTATUS(status), 0);
  EXPECT_EQ(spill_pages.front()[0], static_cast<uint8_t>(kSentinel ^ 0xFF));

  for (uint32_t i = 0; i < cps.size(); ++i) {
    EXPECT_TRUE(cps[i]->unregister_queue_registration(registrations[i]));
  }
  soc_->set_plugin_group(nullptr);
  process->unmap_pages(kCodeAddress, code.size());
}

void KfdIoctlTest::check_debug_resume_across_active_xcc_areas() {
  constexpr uint64_t kQueue0CwsrAddress = 0x610000000ULL;
  constexpr uint64_t kQueue1CwsrAddress = 0x620000000ULL;
  constexpr uint32_t kCwsrSize = 0x40000;
  const uint32_t xcc_count = soc_->num_xcds();
  ASSERT_GT(xcc_count, 1u);

  std::vector<uint8_t> queue0_cwsr(static_cast<size_t>(kCwsrSize) * xcc_count);
  std::vector<uint8_t> queue1_cwsr(static_cast<size_t>(kCwsrSize) * xcc_count);
  auto process = driver_->find_process(driver_->local_process_id());
  ASSERT_NE(process, nullptr);
  process->map_pages(kQueue0CwsrAddress, queue0_cwsr.data(), queue0_cwsr.size());
  process->map_pages(kQueue1CwsrAddress, queue1_cwsr.data(), queue1_cwsr.size());

  kfd_ioctl_runtime_enable_args runtime{};
  runtime.mode_mask = KFD_RUNTIME_ENABLE_MODE_ENABLE_MASK;
  ASSERT_EQ(driver_->ioctl(AMDKFD_IOC_RUNTIME_ENABLE, &runtime), 0);

  kfd_ioctl_dbg_trap_args enable{};
  enable.pid = static_cast<uint32_t>(getpid());
  enable.op = KFD_IOC_DBG_TRAP_ENABLE;
  enable.enable.dbg_fd = make_debug_fd();
  ASSERT_EQ(driver_->ioctl(AMDKFD_IOC_DBG_TRAP, &enable), 0);

  alignas(rocjitsu::amdgpu::kAqlPacketBytes) std::array<std::array<uint8_t, 4096>, 2> rings{};
  std::array<amd_queue_v2_t, 2> queue_descriptors{};
  std::array<kfd_ioctl_create_queue_args, 2> queues{};
  for (size_t index = 0; index < queues.size(); ++index) {
    const uint64_t queue_descriptor_address = reinterpret_cast<uint64_t>(&queue_descriptors[index]);
    process->map_pages(queue_descriptor_address, &queue_descriptors[index],
                       sizeof(queue_descriptors[index]));
    auto &queue = queues[index];
    queue.gpu_id = loaded_.device.gpu_id;
    queue.queue_type = KFD_IOC_QUEUE_TYPE_COMPUTE_AQL;
    queue.ring_base_address = reinterpret_cast<uint64_t>(rings[index].data());
    queue.ring_size = static_cast<uint32_t>(rings[index].size());
    queue.read_pointer_address =
        queue_descriptor_address + offsetof(amd_queue_v2_t, read_dispatch_id);
    queue.write_pointer_address =
        queue_descriptor_address + offsetof(amd_queue_v2_t, write_dispatch_id);
    queue.ctx_save_restore_address = index == 0 ? kQueue0CwsrAddress : kQueue1CwsrAddress;
    queue.ctx_save_restore_size = kCwsrSize;
    ASSERT_EQ(driver_->ioctl(AMDKFD_IOC_CREATE_QUEUE, &queue), 0);
  }

  std::array<kfd_queue_snapshot_entry, 2> snapshots{};
  kfd_ioctl_dbg_trap_args snapshot{};
  snapshot.pid = static_cast<uint32_t>(getpid());
  snapshot.op = KFD_IOC_DBG_TRAP_GET_QUEUE_SNAPSHOT;
  snapshot.queue_snapshot.exception_mask = KFD_EC_MASK(EC_QUEUE_NEW);
  snapshot.queue_snapshot.snapshot_buf_ptr = reinterpret_cast<uint64_t>(snapshots.data());
  snapshot.queue_snapshot.num_queues = snapshots.size();
  snapshot.queue_snapshot.entry_size = sizeof(kfd_queue_snapshot_entry);
  ASSERT_EQ(driver_->ioctl(AMDKFD_IOC_DBG_TRAP, &snapshot), 0);
  EXPECT_EQ(process->queue_snapshot_map_.at(queues[1].queue_id).xcc_id, 1u);

  auto *xcc0 = soc_->xcd(0);
  auto *xcc1 = soc_->xcd(1);
  ASSERT_NE(xcc0, nullptr);
  ASSERT_NE(xcc1, nullptr);
  std::array<rocjitsu::amdgpu::Wavefront *, 2> waves{};
  for (uint32_t xcc_id = 0; xcc_id < waves.size(); ++xcc_id) {
    auto *cp = soc_->xcd(xcc_id)->command_processor();
    ASSERT_NE(cp, nullptr);
    ASSERT_FALSE(cp->compute_units().empty());
    waves[xcc_id] = cp->compute_units().front()->dispatch_wf(
        /*wg_id=*/xcc_id, /*pc=*/0x600000000ULL + xcc_id * 0x1000, /*sgprs=*/16, /*vgprs=*/4);
    ASSERT_NE(waves[xcc_id], nullptr);
    waves[xcc_id]->set_process_id(driver_->local_process_id());
    waves[xcc_id]->set_queue_id(queues[1].queue_id);
    waves[xcc_id]->set_dispatch_id(7);
    waves[xcc_id]->set_debug_wave_id(100 + xcc_id);
    waves[xcc_id]->set_wg_coord(xcc_id, 0, 0);
    waves[xcc_id]->set_debug_halted(true);
  }

  // The first queue's workgroup sits immediately after the second queue's
  // workgroup on XCC 0. Restoring padded CWSR LDS bytes for queue 1 would
  // overwrite this unrelated group's sentinel.
  auto *cu0 = xcc0->command_processor()->compute_units().front();
  const uint32_t live_lds = soc_->arch() == rocjitsu::IsaFamily::Cdna5 ? 256u : 4096u;
  const uint32_t first_lds_base = cu0->allocate_lds(live_lds);
  waves[0]->set_lds_base(first_lds_base);
  waves[0]->set_lds_size(live_lds);
  std::vector<uint8_t> first_lds(live_lds, 0x5a);
  cu0->lds().write(first_lds_base, first_lds.data(), live_lds);
  auto *adjacent = cu0->dispatch_wf(/*wg_id=*/99, /*pc=*/0x600002000ULL,
                                    /*sgprs=*/16, /*vgprs=*/4);
  ASSERT_NE(adjacent, nullptr);
  adjacent->set_process_id(driver_->local_process_id());
  adjacent->set_queue_id(queues[0].queue_id);
  adjacent->set_wg_coord(99, 0, 0);
  const uint32_t adjacent_lds_base = cu0->allocate_lds(256);
  ASSERT_EQ(adjacent_lds_base,
            first_lds_base + rocjitsu::amdgpu::lds_allocation_bytes(cu0->arch(), live_lds));
  adjacent->set_lds_base(adjacent_lds_base);
  adjacent->set_lds_size(256);
  std::array<uint8_t, 256> sentinel{};
  sentinel.fill(0xa5);
  cu0->lds().write(adjacent_lds_base, sentinel.data(), sentinel.size());

  uint32_t queue_id = queues[1].queue_id;
  kfd_ioctl_dbg_trap_args control{};
  control.pid = static_cast<uint32_t>(getpid());
  control.op = KFD_IOC_DBG_TRAP_SUSPEND_QUEUES;
  control.suspend_queues.queue_array_ptr = reinterpret_cast<uint64_t>(&queue_id);
  control.suspend_queues.num_queues = 1;
  ASSERT_EQ(driver_->ioctl(AMDKFD_IOC_DBG_TRAP, &control), 1);

  const uint64_t xcc1_address = kQueue1CwsrAddress + kCwsrSize;
  EXPECT_EQ(vm_read32(kQueue1CwsrAddress, driver_->local_process_id()), 0x100u);
  EXPECT_EQ(vm_read32(xcc1_address, driver_->local_process_id()), 0x100u);

  for (uint32_t xcc_id = 0; xcc_id < waves.size(); ++xcc_id) {
    const uint64_t area_address = kQueue1CwsrAddress + static_cast<uint64_t>(xcc_id) * kCwsrSize;
    std::vector<rocjitsu::kmd::CwsrWaveState> states(1);
    states[0].num_sgprs = 16;
    states[0].num_vgprs = 4;
    if (xcc_id == 0) {
      states[0].lds.resize(live_lds);
    }
    ASSERT_TRUE(rocjitsu::kmd::deserialize_queue_cwsr(
        area_address, kCwsrSize, states,
        [&](uint64_t address) { return vm_read32(address, driver_->local_process_id()); },
        soc_->arch()));
    EXPECT_EQ(states[0].wave_id, 100u + xcc_id);
    EXPECT_TRUE(states[0].wave_stopped);

    states[0].wave_stopped = false;
    ASSERT_TRUE(rocjitsu::kmd::serialize_queue_cwsr(
                    area_address, kCwsrSize, states,
                    [&](uint64_t address, uint32_t value) {
                      (void)vm_write32(address, value, driver_->local_process_id());
                    },
                    soc_->arch())
                    .ok);
  }
  control.op = KFD_IOC_DBG_TRAP_RESUME_QUEUES;
  control.resume_queues.queue_array_ptr = reinterpret_cast<uint64_t>(&queue_id);
  control.resume_queues.num_queues = 1;
  ASSERT_EQ(driver_->ioctl(AMDKFD_IOC_DBG_TRAP, &control), 1);
  for (const auto *wave : waves) {
    EXPECT_FALSE(wave->debug_halted());
  }
  EXPECT_EQ(cu0->lds().read8(adjacent_lds_base), 0xa5u);
  EXPECT_EQ(cu0->lds().read8(adjacent_lds_base + sentinel.size() - 1), 0xa5u);
}

TEST_F(KfdIoctlCdna3Test, DbgTrapRestoresNonzeroAndMultipleXccAreas) {
  check_debug_resume_across_active_xcc_areas();
}

TEST_F(KfdIoctlTest, DbgTrapRestoresNonzeroAndMultipleXccAreas) {
  check_debug_resume_across_active_xcc_areas();
}

TEST_F(KfdIoctlCdna5Test, DbgTrapPublishesAndRestoresSecondQueueAcrossActiveXccAreas) {
  check_debug_resume_across_active_xcc_areas();
}

// rocm-dbgapi enumerates the target's compute queues to locate each queue's
// CWSR area (from which it walks wave save state). GET_QUEUE_SNAPSHOT must
// report the ctx_save_restore address/size captured at CREATE_QUEUE.
TEST_F(KfdIoctlTest, DbgTrapQueueSnapshotEnumeratesQueues) {
  kfd_ioctl_dbg_trap_args en{};
  en.pid = static_cast<uint32_t>(getpid());
  en.op = KFD_IOC_DBG_TRAP_ENABLE;
  en.enable.dbg_fd = make_debug_fd();
  ASSERT_EQ(driver_->ioctl(AMDKFD_IOC_DBG_TRAP, &en), 0);

  // No queues yet: the count call reports zero.
  kfd_ioctl_dbg_trap_args count0{};
  count0.pid = static_cast<uint32_t>(getpid());
  count0.op = KFD_IOC_DBG_TRAP_GET_QUEUE_SNAPSHOT;
  count0.queue_snapshot.entry_size = sizeof(kfd_queue_snapshot_entry);
  ASSERT_EQ(driver_->ioctl(AMDKFD_IOC_DBG_TRAP, &count0), 0);
  EXPECT_EQ(count0.queue_snapshot.num_queues, 0u);

  kfd_ioctl_dbg_trap_args zero_size{};
  zero_size.pid = static_cast<uint32_t>(getpid());
  zero_size.op = KFD_IOC_DBG_TRAP_GET_QUEUE_SNAPSHOT;
  EXPECT_EQ(driver_->ioctl(AMDKFD_IOC_DBG_TRAP, &zero_size), -EINVAL);

  // Create two compute queues with distinct geometry.
  alignas(rocjitsu::amdgpu::kAqlPacketBytes) std::array<uint8_t, 4096> ring1{};
  alignas(rocjitsu::amdgpu::kAqlPacketBytes) std::array<uint8_t, 8192> ring2{};
  alignas(uint64_t) std::array<uint8_t, 4096> rw{};
  constexpr uint64_t kCwsrVa = 0x123400000ULL;
  constexpr uint32_t kCwsrSize = 0x8000;
  std::vector<uint8_t> cwsr(2 * kCwsrSize);
  const std::shared_ptr<rocjitsu::KfdProcess> process =
      driver_->find_process(driver_->local_process_id());
  ASSERT_NE(process, nullptr);
  process->map_pages(kCwsrVa, cwsr.data(), cwsr.size());
  kfd_ioctl_create_queue_args q1{};
  q1.gpu_id = kGpuId;
  q1.queue_type = KFD_IOC_QUEUE_TYPE_COMPUTE_AQL;
  q1.ring_base_address = reinterpret_cast<uint64_t>(ring1.data());
  q1.ring_size = static_cast<uint32_t>(ring1.size());
  q1.read_pointer_address = reinterpret_cast<uint64_t>(rw.data());
  q1.write_pointer_address = reinterpret_cast<uint64_t>(rw.data() + 64);
  q1.ctx_save_restore_address = kCwsrVa;
  q1.ctx_save_restore_size = kCwsrSize;
  ASSERT_EQ(driver_->ioctl(AMDKFD_IOC_CREATE_QUEUE, &q1), 0);

  kfd_ioctl_create_queue_args q2 = q1;
  q2.queue_type = KFD_IOC_QUEUE_TYPE_COMPUTE_AQL;
  q2.ring_base_address = reinterpret_cast<uint64_t>(ring2.data());
  q2.ring_size = static_cast<uint32_t>(ring2.size());
  q2.read_pointer_address = reinterpret_cast<uint64_t>(rw.data() + 128);
  q2.write_pointer_address = reinterpret_cast<uint64_t>(rw.data() + 192);
  q2.ctx_save_restore_address += kCwsrSize;
  ASSERT_EQ(driver_->ioctl(AMDKFD_IOC_CREATE_QUEUE, &q2), 0);

  // Count reports the total, independent of caller capacity.
  kfd_ioctl_dbg_trap_args count1{};
  count1.pid = static_cast<uint32_t>(getpid());
  count1.op = KFD_IOC_DBG_TRAP_GET_QUEUE_SNAPSHOT;
  count1.queue_snapshot.entry_size = sizeof(kfd_queue_snapshot_entry);
  ASSERT_EQ(driver_->ioctl(AMDKFD_IOC_DBG_TRAP, &count1), 0);
  ASSERT_EQ(count1.queue_snapshot.num_queues, 2u);
  EXPECT_EQ(count1.queue_snapshot.entry_size, sizeof(kfd_queue_snapshot_entry));

  // A larger input stride is preserved for addressing while entry_size(OUT) is
  // clamped. Only one entry is written and the stride tail remains untouched.
  constexpr size_t kStride = sizeof(kfd_queue_snapshot_entry) + 16;
  std::array<uint8_t, kStride> partial_buf;
  partial_buf.fill(0xA5);
  kfd_ioctl_dbg_trap_args snap{};
  snap.pid = static_cast<uint32_t>(getpid());
  snap.op = KFD_IOC_DBG_TRAP_GET_QUEUE_SNAPSHOT;
  snap.queue_snapshot.entry_size = kStride;
  snap.queue_snapshot.num_queues = 1;
  snap.queue_snapshot.snapshot_buf_ptr = reinterpret_cast<uint64_t>(partial_buf.data());
  ASSERT_EQ(driver_->ioctl(AMDKFD_IOC_DBG_TRAP, &snap), 0);
  EXPECT_EQ(snap.queue_snapshot.num_queues, 2u);
  EXPECT_EQ(snap.queue_snapshot.entry_size, sizeof(kfd_queue_snapshot_entry));
  const auto *partial = reinterpret_cast<const kfd_queue_snapshot_entry *>(partial_buf.data());
  EXPECT_EQ(partial->queue_id, q1.queue_id);
  EXPECT_TRUE(std::ranges::all_of(partial_buf.begin() + sizeof(*partial), partial_buf.end(),
                                  [](uint8_t byte) { return byte == 0xA5; }));

  // UPDATE_QUEUE changes the live ring geometry reported by the kernel ABI.
  kfd_ioctl_update_queue_args update{};
  update.queue_id = q1.queue_id;
  update.ring_base_address = reinterpret_cast<uint64_t>(ring2.data());
  update.ring_size = static_cast<uint32_t>(ring2.size());
  update.queue_percentage = 0;
  ASSERT_EQ(driver_->ioctl(AMDKFD_IOC_UPDATE_QUEUE, &update), 0);
  uint32_t suspended_queues = 0;
  soc_->for_each_cp([&](rocjitsu::amdgpu::CommandProcessor *cp) {
    suspended_queues +=
        cp->queue_runtime_suspended_for_test(q1.queue_id, driver_->local_process_id());
  });
  // A compute queue is replicated onto every XCD for dispatch fan-out, and the
  // suspension must reach every copy: a replica holds shards of its own, which
  // the CP would otherwise keep draining while the runtime believes the queue is
  // stopped. UPDATE_QUEUE already broadcasts to every command processor, so the
  // count is one per XCD holding the queue rather than one for the owner.
  EXPECT_EQ(suspended_queues, soc_->num_xcds());

  update.queue_percentage = 100;
  ASSERT_EQ(driver_->ioctl(AMDKFD_IOC_UPDATE_QUEUE, &update), 0);
  suspended_queues = 0;
  soc_->for_each_cp([&](rocjitsu::amdgpu::CommandProcessor *cp) {
    suspended_queues +=
        cp->queue_runtime_suspended_for_test(q1.queue_id, driver_->local_process_id());
  });
  EXPECT_EQ(suspended_queues, 0u);

  std::array<kfd_queue_snapshot_entry, 2> entries{};
  snap.queue_snapshot.entry_size = sizeof(entries[0]);
  snap.queue_snapshot.num_queues = entries.size();
  snap.queue_snapshot.snapshot_buf_ptr = reinterpret_cast<uint64_t>(entries.data());
  ASSERT_EQ(driver_->ioctl(AMDKFD_IOC_DBG_TRAP, &snap), 0);
  const auto &entry = entries[0];
  EXPECT_EQ(entry.queue_id, q1.queue_id);
  EXPECT_EQ(entry.gpu_id, kGpuId);
  EXPECT_EQ(entry.ctx_save_restore_address, kCwsrVa);
  EXPECT_EQ(entry.ctx_save_restore_area_size, kCwsrSize);
  EXPECT_EQ(entry.ring_base_address, reinterpret_cast<uint64_t>(ring2.data()));
  EXPECT_EQ(entry.ring_size, ring2.size());
  EXPECT_EQ(entry.read_pointer_address, q1.read_pointer_address);
  EXPECT_EQ(entry.write_pointer_address, q1.write_pointer_address);
  EXPECT_EQ(entry.queue_type, static_cast<uint32_t>(KFD_IOC_QUEUE_TYPE_COMPUTE_AQL));
  EXPECT_EQ(entry.exception_status, KFD_EC_MASK(EC_QUEUE_NEW));
  EXPECT_EQ(entry.reserved, 0u);
  EXPECT_EQ(entries[1].queue_id, q2.queue_id);
  EXPECT_EQ(entries[1].queue_type, static_cast<uint32_t>(KFD_IOC_QUEUE_TYPE_COMPUTE_AQL));

  snap.queue_snapshot.exception_mask = KFD_EC_MASK(EC_QUEUE_NEW);
  ASSERT_EQ(driver_->ioctl(AMDKFD_IOC_DBG_TRAP, &snap), 0);
  EXPECT_EQ(entries[0].exception_status, KFD_EC_MASK(EC_QUEUE_NEW));
  snap.queue_snapshot.exception_mask = 0;
  ASSERT_EQ(driver_->ioctl(AMDKFD_IOC_DBG_TRAP, &snap), 0);
  EXPECT_EQ(entries[0].exception_status, 0u);
  EXPECT_EQ(entries[1].exception_status, 0u);

  kfd_ioctl_dbg_trap_args null_buffer = snap;
  null_buffer.queue_snapshot.snapshot_buf_ptr = 0;
  EXPECT_EQ(driver_->ioctl(AMDKFD_IOC_DBG_TRAP, &null_buffer), -EFAULT);
  EXPECT_EQ(null_buffer.queue_snapshot.num_queues, 2u);

  rocjitsu::amdgpu::Wavefront *halted_wave = nullptr;
  soc_->for_each_cp([&](rocjitsu::amdgpu::CommandProcessor *cp) {
    if (halted_wave != nullptr || cp->compute_units().empty()) {
      return;
    }
    halted_wave = cp->compute_units().front()->dispatch_wf(/*wg_id=*/0, /*pc=*/0x600000000ULL,
                                                           /*sgprs=*/16, /*vgprs=*/4);
  });
  ASSERT_NE(halted_wave, nullptr);
  halted_wave->set_process_id(driver_->local_process_id());
  halted_wave->set_queue_id(q1.queue_id);
  halted_wave->set_debug_halted(true);

  // Destroying queues reclaims resident waves and removes their metadata
  // without disturbing creation order.
  kfd_ioctl_destroy_queue_args dq{};
  dq.queue_id = q1.queue_id;
  ASSERT_EQ(driver_->ioctl(AMDKFD_IOC_DESTROY_QUEUE, &dq), 0);
  EXPECT_TRUE(halted_wave->is_halted());
  kfd_ioctl_dbg_trap_args count2{};
  count2.pid = static_cast<uint32_t>(getpid());
  count2.op = KFD_IOC_DBG_TRAP_GET_QUEUE_SNAPSHOT;
  count2.queue_snapshot.entry_size = sizeof(kfd_queue_snapshot_entry);
  ASSERT_EQ(driver_->ioctl(AMDKFD_IOC_DBG_TRAP, &count2), 0);
  EXPECT_EQ(count2.queue_snapshot.num_queues, 1u);
  dq.queue_id = q2.queue_id;
  ASSERT_EQ(driver_->ioctl(AMDKFD_IOC_DESTROY_QUEUE, &dq), 0);
  ASSERT_EQ(driver_->ioctl(AMDKFD_IOC_DBG_TRAP, &count2), 0);
  EXPECT_EQ(count2.queue_snapshot.num_queues, 0u);
}

TEST_F(KfdIoctlCdna5Test, DbgTrapHandlerExceptionReportsExactMaskBeforeExplicitCwsrSuspend) {
  constexpr uint64_t kKernelAddress = 0x600000000ULL;
  constexpr uint64_t kPeerAddress = 0x600001000ULL;
  constexpr uint64_t kTrapHandlerAddress = 0x600080000ULL;
  constexpr uint64_t kCwsrAddress = 0x600100000ULL;
  constexpr uint32_t kCwsrSize = 0x40000;
  constexpr uint32_t kSTrapBreakpoint = 0xBF900001u;
  constexpr uint32_t kSNop = 0xBF800000u;
  constexpr uint64_t kReportedExceptions =
      KFD_EC_MASK(EC_QUEUE_WAVE_ABORT) | KFD_EC_MASK(EC_QUEUE_WAVE_MATH_ERROR);

  std::vector<uint8_t> code_page(4096);
  std::vector<uint8_t> peer_page(4096);
  std::vector<uint8_t> trap_handler_page(4096);
  std::vector<uint8_t> cwsr(static_cast<size_t>(kCwsrSize) * soc_->num_xcds());
  auto process = driver_->find_process(driver_->local_process_id());
  ASSERT_NE(process, nullptr);
  process->map_pages(kKernelAddress, code_page.data(), code_page.size());
  process->map_pages(kPeerAddress, peer_page.data(), peer_page.size());
  process->map_pages(kTrapHandlerAddress, trap_handler_page.data(), trap_handler_page.size());
  process->map_pages(kCwsrAddress, cwsr.data(), cwsr.size());

  kfd_ioctl_runtime_enable_args runtime{};
  runtime.mode_mask = KFD_RUNTIME_ENABLE_MODE_ENABLE_MASK;
  ASSERT_EQ(driver_->ioctl(AMDKFD_IOC_RUNTIME_ENABLE, &runtime), 0);

  int notifier = eventfd(0, EFD_CLOEXEC | EFD_NONBLOCK);
  ASSERT_GE(notifier, 0);
  debug_fds_.push_back(notifier);

  kfd_ioctl_dbg_trap_args enable{};
  enable.pid = static_cast<uint32_t>(getpid());
  enable.op = KFD_IOC_DBG_TRAP_ENABLE;
  enable.enable.dbg_fd = notifier;
  enable.enable.exception_mask = KFD_EC_MASK(EC_QUEUE_WAVE_ABORT);
  ASSERT_EQ(driver_->ioctl(AMDKFD_IOC_DBG_TRAP, &enable), 0);

  kfd_ioctl_set_trap_handler_args set_handler{};
  set_handler.gpu_id = kCdna5GpuId;
  set_handler.tba_addr = kTrapHandlerAddress;
  ASSERT_EQ(driver_->ioctl(AMDKFD_IOC_SET_TRAP_HANDLER, &set_handler), 0);

  alignas(rocjitsu::amdgpu::kAqlPacketBytes) std::array<uint8_t, 4096> ring{};
  alignas(4096) amd_queue_v2_t queue_descriptor{};
  driver_->find_process(driver_->local_process_id())
      ->map_pages(reinterpret_cast<uint64_t>(&queue_descriptor), &queue_descriptor,
                  sizeof(queue_descriptor));
  volatile uint64_t &read_pointer = queue_descriptor.read_dispatch_id;
  volatile uint64_t &write_pointer = queue_descriptor.write_dispatch_id;
  kfd_ioctl_create_queue_args create{};
  create.gpu_id = kCdna5GpuId;
  create.queue_type = KFD_IOC_QUEUE_TYPE_COMPUTE_AQL;
  create.queue_percentage = 100;
  create.ring_base_address = reinterpret_cast<uint64_t>(ring.data());
  create.ring_size = static_cast<uint32_t>(ring.size());
  create.read_pointer_address = reinterpret_cast<uint64_t>(&read_pointer);
  create.write_pointer_address = reinterpret_cast<uint64_t>(&write_pointer);
  create.ctx_save_restore_address = kCwsrAddress;
  create.ctx_save_restore_size = kCwsrSize;
  ASSERT_EQ(driver_->ioctl(AMDKFD_IOC_CREATE_QUEUE, &create), 0);
  process->map_pages(reinterpret_cast<uint64_t>(&queue_descriptor), &queue_descriptor,
                     sizeof(queue_descriptor));

  rocjitsu::amdgpu::ComputeUnitCore *cu = nullptr;
  soc_->for_each_cp([&](rocjitsu::amdgpu::CommandProcessor *cp) {
    if (cu == nullptr && !cp->compute_units().empty()) {
      cu = cp->compute_units().front();
    }
  });
  ASSERT_NE(cu, nullptr);

  (void)vm_write32(kKernelAddress, kSTrapBreakpoint, driver_->local_process_id());
  for (uint32_t offset = 0; offset < peer_page.size(); offset += sizeof(uint32_t)) {
    (void)vm_write32(kPeerAddress + offset, kSNop, driver_->local_process_id());
  }
  // The CWSR restore below edits the PC past this handler. Keep that continuation
  // valid so resuming the wave tests restoration without a decode failure.
  for (uint32_t offset = 0; offset < trap_handler_page.size(); offset += sizeof(uint32_t)) {
    (void)vm_write32(kTrapHandlerAddress + offset, kSNop, driver_->local_process_id());
  }
  const uint32_t trap_handler[] = {
      0x806C846Cu,              // s_add_u32 ttmp0, ttmp0, 4
      0x826D806Du,              // s_addc_u32 ttmp1, ttmp1, 0
      0xB9800384u, 0x00000001u, // s_setreg_imm32_b32 WAVE_STATE_PRIV.HALT, 1
      0xBFB60001u,              // s_sendmsg sendmsg(MSG_INTERRUPT)
      0xBE804A6Cu,              // s_rfe_i64 ttmp[0:1]
  };
  for (uint32_t i = 0; i < std::size(trap_handler); ++i) {
    (void)vm_write32(kTrapHandlerAddress + i * 4, trap_handler[i], driver_->local_process_id());
  }
  auto *wave = cu->dispatch_wf(/*wg_id=*/0, kKernelAddress, /*sgprs=*/16, /*vgprs=*/4);
  auto *peer = cu->dispatch_wf(/*wg_id=*/1, kPeerAddress, /*sgprs=*/16, /*vgprs=*/4);
  ASSERT_NE(wave, nullptr);
  ASSERT_NE(peer, nullptr);
  for (auto *resident : {wave, peer}) {
    resident->set_process_id(driver_->local_process_id());
    resident->set_queue_id(create.queue_id);
    resident->set_dispatch_id(7);
  }

  kfd_queue_snapshot_entry snapshot_entry{};
  kfd_ioctl_dbg_trap_args snapshot{};
  snapshot.pid = static_cast<uint32_t>(getpid());
  snapshot.op = KFD_IOC_DBG_TRAP_GET_QUEUE_SNAPSHOT;
  snapshot.queue_snapshot.exception_mask = KFD_EC_MASK(EC_QUEUE_NEW);
  snapshot.queue_snapshot.snapshot_buf_ptr = reinterpret_cast<uint64_t>(&snapshot_entry);
  snapshot.queue_snapshot.num_queues = 1;
  snapshot.queue_snapshot.entry_size = sizeof(snapshot_entry);
  ASSERT_EQ(driver_->ioctl(AMDKFD_IOC_DBG_TRAP, &snapshot), 0);

  for (uint32_t i = 0; i < 8 && !wave->debug_halted(); ++i) {
    if (wave->pc == kTrapHandlerAddress + 4 * sizeof(uint32_t)) {
      wave->set_m0((kReportedExceptions << 10) | create.queue_id);
    }
    cu->step();
  }
  ASSERT_TRUE(wave->debug_halted());
  ASSERT_FALSE(peer->debug_halted());
  EXPECT_GT(peer->pc, kPeerAddress);

  uint64_t notifications = 0;
  ASSERT_EQ(::read(notifier, &notifications, sizeof(notifications)),
            static_cast<ssize_t>(sizeof(notifications)))
      << strerror(errno);
  EXPECT_EQ(notifications, 1u);

  // Pending status is retained when its subscription is removed, but QUERY
  // filters it until the matching bit is enabled again.
  kfd_ioctl_dbg_trap_args exceptions{};
  exceptions.pid = static_cast<uint32_t>(getpid());
  exceptions.op = KFD_IOC_DBG_TRAP_SET_EXCEPTIONS_ENABLED;
  exceptions.set_exceptions_enabled.exception_mask = 0;
  ASSERT_EQ(driver_->ioctl(AMDKFD_IOC_DBG_TRAP, &exceptions), 0);

  kfd_ioctl_dbg_trap_args query{};
  query.pid = static_cast<uint32_t>(getpid());
  query.op = KFD_IOC_DBG_TRAP_QUERY_DEBUG_EVENT;
  query.query_debug_event.exception_mask = 0;
  EXPECT_EQ(driver_->ioctl(AMDKFD_IOC_DBG_TRAP, &query), -EAGAIN);

  exceptions.set_exceptions_enabled.exception_mask = KFD_EC_MASK(EC_QUEUE_WAVE_ABORT);
  ASSERT_EQ(driver_->ioctl(AMDKFD_IOC_DBG_TRAP, &exceptions), 0);
  notifications = 0;
  ASSERT_EQ(::read(notifier, &notifications, sizeof(notifications)),
            static_cast<ssize_t>(sizeof(notifications)))
      << strerror(errno);
  EXPECT_EQ(notifications, 1u);

  query.query_debug_event.exception_mask = kReportedExceptions;
  ASSERT_EQ(driver_->ioctl(AMDKFD_IOC_DBG_TRAP, &query), 0);
  EXPECT_EQ(query.query_debug_event.queue_id, create.queue_id);
  EXPECT_EQ(query.query_debug_event.gpu_id, kCdna5GpuId);
  EXPECT_EQ(query.query_debug_event.exception_mask, kReportedExceptions);

  // Notification alone does not publish queue state. ROCdbgapi explicitly
  // suspends the queue before decoding its authoritative CWSR snapshot.
  EXPECT_EQ(vm_read32(kCwsrAddress, driver_->local_process_id()), 0u);
  uint32_t queue_id = create.queue_id;
  kfd_ioctl_dbg_trap_args control{};
  control.pid = static_cast<uint32_t>(getpid());
  control.op = KFD_IOC_DBG_TRAP_SUSPEND_QUEUES;
  control.suspend_queues.queue_array_ptr = reinterpret_cast<uint64_t>(&queue_id);
  control.suspend_queues.num_queues = 1;
  control.suspend_queues.exception_mask = KFD_EC_MASK(EC_QUEUE_WAVE_ABORT);
  ASSERT_EQ(driver_->ioctl(AMDKFD_IOC_DBG_TRAP, &control), 1);
  EXPECT_EQ(vm_read32(kCwsrAddress, driver_->local_process_id()), 0x100u);
  EXPECT_NE(vm_read32(kCwsrAddress + 8, driver_->local_process_id()), 0u);
  EXPECT_NE(vm_read32(kCwsrAddress + 12, driver_->local_process_id()), 0u);
  std::vector<rocjitsu::kmd::CwsrWaveState> states(2);
  for (auto &state : states) {
    state.num_sgprs = 16;
    state.num_vgprs = 4;
  }
  ASSERT_TRUE(rocjitsu::kmd::deserialize_queue_cwsr(
      kCwsrAddress, kCwsrSize, states,
      [&](uint64_t address) { return vm_read32(address, driver_->local_process_id()); },
      rocjitsu::IsaFamily::Cdna5));
  auto stopped = std::ranges::find_if(states, [](const auto &state) { return state.wave_stopped; });
  ASSERT_NE(stopped, states.end());
  auto running =
      std::ranges::find_if(states, [](const auto &state) { return !state.wave_stopped; });
  ASSERT_NE(running, states.end());
  EXPECT_FALSE(stopped->saved_status_halt);
  EXPECT_EQ(stopped->status & (1u << 13), 0u);
  EXPECT_EQ(running->status & (1u << 13), 0u);

  // Exercise the opposite subscription transition on a separate queue. The
  // sendmsg routes this exception to ROCr while it is unsubscribed; enabling
  // the debugger before s_rfe must not let trap completion claim it again.
  constexpr uint64_t kRuntimeCwsrAddress = 0x600500000ULL;
  constexpr uint64_t kExceptionStatusAddress = 0x600900000ULL;
  constexpr uint32_t kExceptionEventId = 73;
  std::vector<uint8_t> runtime_cwsr(static_cast<size_t>(kCwsrSize) * soc_->num_xcds());
  std::array<uint8_t, 4096> exception_page{};
  process->map_pages(kRuntimeCwsrAddress, runtime_cwsr.data(), runtime_cwsr.size());
  process->map_pages(kExceptionStatusAddress, exception_page.data(), exception_page.size());
  (void)vm_write64(kRuntimeCwsrAddress + 6 * sizeof(uint32_t), kExceptionStatusAddress,
                   driver_->local_process_id());
  (void)vm_write64(kRuntimeCwsrAddress + 6 * sizeof(uint32_t) + sizeof(uint64_t), kExceptionEventId,
                   driver_->local_process_id());

  std::atomic<bool> runtime_notified = false;
  std::atomic<bool> hold_runtime_ack = false;
  std::atomic<bool> runtime_ack_announced = false;
  std::atomic<bool> runtime_ack_timed_out = false;
  std::promise<void> runtime_ack_entered;
  auto runtime_ack_entered_future = runtime_ack_entered.get_future();
  std::promise<void> release_runtime_ack;
  auto release_runtime_ack_future = release_runtime_ack.get_future().share();
  driver_->set_interrupt_callback_for_testing([&](uint32_t process_id, uint32_t event_id) {
    if (event_id != kExceptionEventId) {
      return;
    }
    runtime_notified.store(true, std::memory_order_release);
    if (hold_runtime_ack.load(std::memory_order_acquire) &&
        !runtime_ack_announced.exchange(true, std::memory_order_acq_rel)) {
      runtime_ack_entered.set_value();
      if (release_runtime_ack_future.wait_for(std::chrono::seconds(1)) !=
          std::future_status::ready) {
        runtime_ack_timed_out.store(true, std::memory_order_release);
      }
    }
    (void)vm_write64(kExceptionStatusAddress, 0, process_id);
  });

  alignas(rocjitsu::amdgpu::kAqlPacketBytes) std::array<uint8_t, 4096> runtime_ring{};
  alignas(4096) amd_queue_v2_t runtime_descriptor{};
  driver_->find_process(driver_->local_process_id())
      ->map_pages(reinterpret_cast<uint64_t>(&runtime_descriptor), &runtime_descriptor,
                  sizeof(runtime_descriptor));
  volatile uint64_t &runtime_read_pointer = runtime_descriptor.read_dispatch_id;
  volatile uint64_t &runtime_write_pointer = runtime_descriptor.write_dispatch_id;
  kfd_ioctl_create_queue_args runtime_queue = create;
  runtime_queue.ring_base_address = reinterpret_cast<uint64_t>(runtime_ring.data());
  runtime_queue.read_pointer_address = reinterpret_cast<uint64_t>(&runtime_read_pointer);
  runtime_queue.write_pointer_address = reinterpret_cast<uint64_t>(&runtime_write_pointer);
  runtime_queue.ctx_save_restore_address = kRuntimeCwsrAddress;
  ASSERT_EQ(driver_->ioctl(AMDKFD_IOC_CREATE_QUEUE, &runtime_queue), 0);
  process->map_pages(reinterpret_cast<uint64_t>(&runtime_descriptor), &runtime_descriptor,
                     sizeof(runtime_descriptor));
  std::array<kfd_queue_snapshot_entry, 2> runtime_queue_entries{};
  snapshot.queue_snapshot.snapshot_buf_ptr =
      reinterpret_cast<uint64_t>(runtime_queue_entries.data());
  snapshot.queue_snapshot.num_queues = runtime_queue_entries.size();
  snapshot.queue_snapshot.exception_mask = KFD_EC_MASK(EC_QUEUE_NEW);
  ASSERT_EQ(driver_->ioctl(AMDKFD_IOC_DBG_TRAP, &snapshot), 0);
  auto *runtime_wave = cu->dispatch_wf(/*wg_id=*/2, kKernelAddress, /*sgprs=*/16, /*vgprs=*/4);
  ASSERT_NE(runtime_wave, nullptr);
  runtime_wave->set_process_id(driver_->local_process_id());
  runtime_wave->set_queue_id(runtime_queue.queue_id);

  exceptions.set_exceptions_enabled.exception_mask = 0;
  ASSERT_EQ(driver_->ioctl(AMDKFD_IOC_DBG_TRAP, &exceptions), 0);
  const uint64_t runtime_sendmsg_pc = kTrapHandlerAddress + 4 * sizeof(uint32_t);
  for (uint32_t i = 0; i < 8 && runtime_wave->pc != runtime_sendmsg_pc; ++i) {
    cu->step();
  }
  ASSERT_EQ(runtime_wave->pc, runtime_sendmsg_pc);
  runtime_wave->set_m0((kReportedExceptions << 10) | runtime_queue.queue_id);
  hold_runtime_ack.store(true, std::memory_order_release);
  auto runtime_publication = std::async(std::launch::async, [&] { cu->step(); });
  if (runtime_ack_entered_future.wait_for(std::chrono::seconds(1)) != std::future_status::ready) {
    release_runtime_ack.set_value();
    runtime_publication.wait();
    FAIL() << "runtime exception publication did not reach acknowledgement";
  }

  // The queue bit is reserved for ROCr until its acknowledgement resolves.
  // A concurrent debugger mask transition must not wake or consume that event.
  exceptions.set_exceptions_enabled.exception_mask = KFD_EC_MASK(EC_QUEUE_WAVE_ABORT);
  ASSERT_EQ(driver_->ioctl(AMDKFD_IOC_DBG_TRAP, &exceptions), 0);
  notifications = 0;
  EXPECT_EQ(::read(notifier, &notifications, sizeof(notifications)), -1);
  EXPECT_EQ(errno, EAGAIN);
  query.query_debug_event.exception_mask = kReportedExceptions;
  EXPECT_EQ(driver_->ioctl(AMDKFD_IOC_DBG_TRAP, &query), -EAGAIN);

  // A distinct debugger-owned occurrence of the same bit may arrive while
  // ROCr still owns the earlier occurrence. Its successful notification must
  // survive the runtime acknowledgement, while QUERY remains blocked until
  // the earlier ownership decision completes.
  EXPECT_TRUE(driver_->notify_debug_event_for_testing(runtime_queue.queue_id, kReportedExceptions,
                                                      /*retain_on_rejection=*/false));
  ASSERT_EQ(::read(notifier, &notifications, sizeof(notifications)),
            static_cast<ssize_t>(sizeof(notifications)));
  EXPECT_EQ(notifications, 1u);
  query.query_debug_event.exception_mask = kReportedExceptions;
  EXPECT_EQ(driver_->ioctl(AMDKFD_IOC_DBG_TRAP, &query), -EAGAIN);

  release_runtime_ack.set_value();
  ASSERT_EQ(runtime_publication.wait_for(std::chrono::seconds(2)), std::future_status::ready);
  runtime_publication.get();
  EXPECT_FALSE(runtime_ack_timed_out.load(std::memory_order_acquire));
  ASSERT_EQ(runtime_wave->pc, kTrapHandlerAddress + 5 * sizeof(uint32_t));
  ASSERT_TRUE(runtime_notified.load(std::memory_order_acquire));
  pollfd runtime_ready{notifier, POLLIN, 0};
  EXPECT_EQ(::poll(&runtime_ready, 1, 2000), 1);
  EXPECT_EQ(::read(notifier, &notifications, sizeof(notifications)),
            static_cast<ssize_t>(sizeof(notifications)));
  EXPECT_EQ(notifications, 1u);
  query.query_debug_event.exception_mask = kReportedExceptions;
  ASSERT_EQ(driver_->ioctl(AMDKFD_IOC_DBG_TRAP, &query), 0);
  EXPECT_EQ(query.query_debug_event.queue_id, runtime_queue.queue_id);
  EXPECT_EQ(query.query_debug_event.exception_mask, kReportedExceptions);

  // Runtime exception routing already froze this wave, but did not write its
  // context. The debugger's later explicit suspension must still publish a
  // usable CWSR image.
  EXPECT_EQ(vm_read32(kRuntimeCwsrAddress, driver_->local_process_id()), 0u);
  queue_id = runtime_queue.queue_id;
  control.suspend_queues.exception_mask = KFD_EC_MASK(EC_QUEUE_WAVE_ABORT);
  ASSERT_EQ(driver_->ioctl(AMDKFD_IOC_DBG_TRAP, &control), 1);
  EXPECT_EQ(vm_read32(kRuntimeCwsrAddress, driver_->local_process_id()), 0x100u);
  EXPECT_NE(vm_read32(kRuntimeCwsrAddress + 8, driver_->local_process_id()), 0u);
  EXPECT_NE(vm_read32(kRuntimeCwsrAddress + 12, driver_->local_process_id()), 0u);
  std::vector<rocjitsu::kmd::CwsrWaveState> runtime_states(1);
  runtime_states.front().num_sgprs = 16;
  runtime_states.front().num_vgprs = 4;
  ASSERT_TRUE(rocjitsu::kmd::deserialize_queue_cwsr(
      kRuntimeCwsrAddress, kCwsrSize, runtime_states,
      [&](uint64_t address) { return vm_read32(address, driver_->local_process_id()); },
      rocjitsu::IsaFamily::Cdna5));
  EXPECT_EQ(runtime_states.front().pc, runtime_wave->pc);
  EXPECT_FALSE(runtime_states.front().wave_stopped)
      << "the runtime freeze is not an architected debugger halt";

  // A failed restore proves the submitted image unusable. Invalidate the
  // cached-image marker so a retrying suspend replaces it from the still-frozen
  // live wave rather than reporting success with the same malformed payload.
  (void)vm_write32(kRuntimeCwsrAddress, 0, driver_->local_process_id());
  control.op = KFD_IOC_DBG_TRAP_RESUME_QUEUES;
  control.resume_queues.queue_array_ptr = reinterpret_cast<uint64_t>(&queue_id);
  control.resume_queues.num_queues = 1;
  EXPECT_EQ(driver_->ioctl(AMDKFD_IOC_DBG_TRAP, &control), 0);
  EXPECT_NE(queue_id & KFD_DBG_QUEUE_ERROR_MASK, 0u);
  EXPECT_FALSE(runtime_wave->fatal_exception_cwsr_valid());

  queue_id = runtime_queue.queue_id;
  control.op = KFD_IOC_DBG_TRAP_SUSPEND_QUEUES;
  control.suspend_queues.queue_array_ptr = reinterpret_cast<uint64_t>(&queue_id);
  control.suspend_queues.num_queues = 1;
  ASSERT_EQ(driver_->ioctl(AMDKFD_IOC_DBG_TRAP, &control), 1);
  EXPECT_TRUE(runtime_wave->fatal_exception_cwsr_valid());
  std::vector<rocjitsu::kmd::CwsrWaveState> recovered_runtime_states(1);
  recovered_runtime_states.front().num_sgprs = 16;
  recovered_runtime_states.front().num_vgprs = 4;
  ASSERT_TRUE(rocjitsu::kmd::deserialize_queue_cwsr(
      kRuntimeCwsrAddress, kCwsrSize, recovered_runtime_states,
      [&](uint64_t address) { return vm_read32(address, driver_->local_process_id()); },
      rocjitsu::IsaFamily::Cdna5));
  EXPECT_EQ(recovered_runtime_states.front().pc, runtime_wave->pc);

  // A debugger may edit the saved image before it resumes the queue. Repeating
  // SUSPEND_QUEUES for an already-suspended runtime-fatal wave must be
  // idempotent rather than overwrite that edit from the unchanged live wave.
  const uint64_t edited_runtime_pc = runtime_states.front().pc + 4 * sizeof(uint32_t);
  runtime_states.front().pc = edited_runtime_pc;
  ASSERT_TRUE(rocjitsu::kmd::serialize_queue_cwsr(
                  kRuntimeCwsrAddress, kCwsrSize, runtime_states,
                  [&](uint64_t address, uint32_t value) {
                    (void)vm_write32(address, value, driver_->local_process_id());
                  },
                  rocjitsu::IsaFamily::Cdna5)
                  .ok);
  queue_id = runtime_queue.queue_id;
  control.op = KFD_IOC_DBG_TRAP_SUSPEND_QUEUES;
  control.suspend_queues.queue_array_ptr = reinterpret_cast<uint64_t>(&queue_id);
  control.suspend_queues.num_queues = 1;
  ASSERT_EQ(driver_->ioctl(AMDKFD_IOC_DBG_TRAP, &control), 1);
  std::vector<rocjitsu::kmd::CwsrWaveState> repeated_runtime_states(1);
  repeated_runtime_states.front().num_sgprs = 16;
  repeated_runtime_states.front().num_vgprs = 4;
  ASSERT_TRUE(rocjitsu::kmd::deserialize_queue_cwsr(
      kRuntimeCwsrAddress, kCwsrSize, repeated_runtime_states,
      [&](uint64_t address) { return vm_read32(address, driver_->local_process_id()); },
      rocjitsu::IsaFamily::Cdna5));
  EXPECT_EQ(repeated_runtime_states.front().pc, edited_runtime_pc);

  static std::array<uint64_t, 8192> recovery_doorbells{};
  recovery_doorbells.fill(std::numeric_limits<uint64_t>::max());
  hsa_barrier_and_packet_t pending_barrier{};
  pending_barrier.header = HSA_PACKET_TYPE_BARRIER_AND;
  std::memcpy(runtime_ring.data(), &pending_barrier, sizeof(pending_barrier));
  runtime_write_pointer = 1;
  const auto &runtime_doorbell = process->queue_doorbell_map_.at(runtime_queue.queue_id);
  const auto runtime_queue_handle = runtime_doorbell.queue_handle;
  std::atomic_ref<uint64_t>(recovery_doorbells[runtime_doorbell.doorbell_offset / sizeof(uint64_t)])
      .store(0, std::memory_order_release);
  EXPECT_EQ(soc_->queue_registry().submit_producer(runtime_queue_handle, 0).status,
            rocjitsu::amdgpu::QueueSubmissionStatus::Accepted);
  soc_->for_each_cp([&](rocjitsu::amdgpu::CommandProcessor *cp) {
    cp->set_doorbell_base(driver_->local_process_id(), recovery_doorbells.data());
    engine_->schedule_event_now(cp->doorbell_event());
  });
  static_cast<void>(engine_->step());
  EXPECT_EQ(runtime_read_pointer, 0u);

  control.op = KFD_IOC_DBG_TRAP_RESUME_QUEUES;
  control.resume_queues.queue_array_ptr = reinterpret_cast<uint64_t>(&queue_id);
  control.resume_queues.num_queues = 1;
  ASSERT_EQ(driver_->ioctl(AMDKFD_IOC_DBG_TRAP, &control), 1);
  EXPECT_EQ(runtime_wave->pc, edited_runtime_pc);
  EXPECT_FALSE(runtime_wave->fatal_exception_cwsr_valid());
  soc_->for_each_cp([&](rocjitsu::amdgpu::CommandProcessor *cp) {
    EXPECT_FALSE(cp->queue_exception_suspended_for_test(runtime_queue.queue_id,
                                                        driver_->local_process_id()));
  });
  for (uint32_t attempt = 0; attempt < 32 && runtime_read_pointer == 0; ++attempt) {
    static_cast<void>(engine_->step());
  }
  EXPECT_EQ(runtime_read_pointer, 1u);

  std::memcpy(runtime_ring.data() + sizeof(pending_barrier), &pending_barrier,
              sizeof(pending_barrier));
  runtime_write_pointer = 2;
  std::atomic_ref<uint64_t>(recovery_doorbells[runtime_doorbell.doorbell_offset / sizeof(uint64_t)])
      .store(1, std::memory_order_release);
  EXPECT_EQ(soc_->queue_registry().submit_producer(runtime_queue_handle, 1).status,
            rocjitsu::amdgpu::QueueSubmissionStatus::Accepted);
  soc_->for_each_cp([&](rocjitsu::amdgpu::CommandProcessor *cp) {
    engine_->schedule_event_now(cp->doorbell_event());
  });
  for (uint32_t attempt = 0; attempt < 32 && runtime_read_pointer != 2; ++attempt) {
    static_cast<void>(engine_->step());
  }
  EXPECT_EQ(runtime_read_pointer, 2u);

  cu->step();

  notifications = 0;
  EXPECT_EQ(::read(notifier, &notifications, sizeof(notifications)), -1);
  EXPECT_EQ(errno, EAGAIN);
  EXPECT_FALSE(runtime_wave->debug_halted());
  EXPECT_NE(runtime_wave->trap_runtime_exception_status(), 0u);
  std::array<kfd_queue_snapshot_entry, 2> runtime_entries{};
  kfd_ioctl_dbg_trap_args runtime_snapshot{};
  runtime_snapshot.pid = static_cast<uint32_t>(getpid());
  runtime_snapshot.op = KFD_IOC_DBG_TRAP_GET_QUEUE_SNAPSHOT;
  runtime_snapshot.queue_snapshot.snapshot_buf_ptr =
      reinterpret_cast<uint64_t>(runtime_entries.data());
  runtime_snapshot.queue_snapshot.num_queues = runtime_entries.size();
  runtime_snapshot.queue_snapshot.entry_size = sizeof(runtime_entries[0]);
  ASSERT_EQ(driver_->ioctl(AMDKFD_IOC_DBG_TRAP, &runtime_snapshot), 0);
  auto runtime_entry =
      std::find_if(runtime_entries.begin(), runtime_entries.end(),
                   [&](const auto &entry) { return entry.queue_id == runtime_queue.queue_id; });
  ASSERT_NE(runtime_entry, runtime_entries.end());
  EXPECT_EQ(runtime_entry->exception_status & kReportedExceptions, 0u);

  // Now remove the session inside trap completion. The sendmsg initially
  // assigns the event to the debugger, but publication must fall back to ROCr
  // after the detach wins the race.
  // SUSPEND_QUEUES replaced the runtime queue's bootstrap header with the
  // debugger CWSR header. Restore the queue-error bootstrap fields before
  // reusing this test buffer to create another queue.
  (void)vm_write64(kRuntimeCwsrAddress + 6 * sizeof(uint32_t), kExceptionStatusAddress,
                   driver_->local_process_id());
  (void)vm_write64(kRuntimeCwsrAddress + 6 * sizeof(uint32_t) + sizeof(uint64_t), kExceptionEventId,
                   driver_->local_process_id());
  kfd_ioctl_create_queue_args rejected_queue = create;
  rejected_queue.ctx_save_restore_address = kRuntimeCwsrAddress;
  ASSERT_EQ(driver_->ioctl(AMDKFD_IOC_CREATE_QUEUE, &rejected_queue), 0);
  auto *rejected_wave = cu->dispatch_wf(/*wg_id=*/3, kKernelAddress, /*sgprs=*/16, /*vgprs=*/4);
  ASSERT_NE(rejected_wave, nullptr);
  rejected_wave->set_process_id(driver_->local_process_id());
  rejected_wave->set_queue_id(rejected_queue.queue_id);
  runtime_notified.store(false, std::memory_order_release);
  exceptions.set_exceptions_enabled.exception_mask = KFD_EC_MASK(EC_QUEUE_WAVE_ABORT);
  ASSERT_EQ(driver_->ioctl(AMDKFD_IOC_DBG_TRAP, &exceptions), 0);
  driver_->detach_debug_event_claim_for_testing();
  for (uint32_t i = 0; i < 8 && rejected_wave->pc != kTrapHandlerAddress + 5 * sizeof(uint32_t);
       ++i) {
    if (rejected_wave->pc == kTrapHandlerAddress + 4 * sizeof(uint32_t)) {
      rejected_wave->set_m0((kReportedExceptions << 10) | rejected_queue.queue_id);
    }
    cu->step();
  }
  ASSERT_EQ(rejected_wave->pc, kTrapHandlerAddress + 5 * sizeof(uint32_t));
  EXPECT_FALSE(runtime_notified.load(std::memory_order_acquire));
  cu->step();
  EXPECT_TRUE(runtime_notified.load(std::memory_order_acquire));
  notifications = 0;
  EXPECT_EQ(::read(notifier, &notifications, sizeof(notifications)), -1);
  EXPECT_EQ(errno, EAGAIN);
  EXPECT_FALSE(rejected_wave->debug_halted());

  enable.enable.exception_mask = KFD_EC_MASK(EC_QUEUE_WAVE_ABORT);
  ASSERT_EQ(driver_->ioctl(AMDKFD_IOC_DBG_TRAP, &enable), 0);

  std::array<kfd_queue_snapshot_entry, 3> rejected_entries{};
  runtime_snapshot.queue_snapshot.snapshot_buf_ptr =
      reinterpret_cast<uint64_t>(rejected_entries.data());
  runtime_snapshot.queue_snapshot.num_queues = rejected_entries.size();
  ASSERT_EQ(driver_->ioctl(AMDKFD_IOC_DBG_TRAP, &runtime_snapshot), 0);
  auto rejected_entry =
      std::find_if(rejected_entries.begin(), rejected_entries.end(),
                   [&](const auto &entry) { return entry.queue_id == rejected_queue.queue_id; });
  ASSERT_NE(rejected_entry, rejected_entries.end());
  EXPECT_EQ(rejected_entry->exception_status & kReportedExceptions, 0u);
  driver_->set_interrupt_callback_for_testing(nullptr);
}

TEST_F(KfdIoctlCdna5Test, FailedRuntimeDeliveryDoesNotSuppressLaterDebuggerOwner) {
  constexpr uint64_t kKernelAddress = 0x600000000ULL;
  constexpr uint64_t kTrapHandlerAddress = 0x600080000ULL;
  constexpr uint64_t kCwsrAddress = 0x600100000ULL;
  constexpr uint32_t kCwsrSize = 0x40000;
  constexpr uint32_t kSTrapBreakpoint = 0xBF900001u;
  constexpr uint64_t kWaveAbort = KFD_EC_MASK(EC_QUEUE_WAVE_ABORT);

  std::vector<uint8_t> code_page(4096);
  std::vector<uint8_t> trap_handler_page(4096);
  std::vector<uint8_t> cwsr(static_cast<size_t>(kCwsrSize) * soc_->num_xcds());
  auto process = driver_->find_process(driver_->local_process_id());
  ASSERT_NE(process, nullptr);
  process->map_pages(kKernelAddress, code_page.data(), code_page.size());
  process->map_pages(kTrapHandlerAddress, trap_handler_page.data(), trap_handler_page.size());
  process->map_pages(kCwsrAddress, cwsr.data(), cwsr.size());

  kfd_ioctl_runtime_enable_args runtime{};
  runtime.mode_mask = KFD_RUNTIME_ENABLE_MODE_ENABLE_MASK;
  ASSERT_EQ(driver_->ioctl(AMDKFD_IOC_RUNTIME_ENABLE, &runtime), 0);

  const int notifier = eventfd(0, EFD_CLOEXEC | EFD_NONBLOCK);
  ASSERT_GE(notifier, 0);
  debug_fds_.push_back(notifier);
  kfd_ioctl_dbg_trap_args enable{};
  enable.pid = static_cast<uint32_t>(getpid());
  enable.op = KFD_IOC_DBG_TRAP_ENABLE;
  enable.enable.dbg_fd = notifier;
  enable.enable.exception_mask = 0;
  ASSERT_EQ(driver_->ioctl(AMDKFD_IOC_DBG_TRAP, &enable), 0);

  kfd_ioctl_set_trap_handler_args set_handler{};
  set_handler.gpu_id = kCdna5GpuId;
  set_handler.tba_addr = kTrapHandlerAddress;
  ASSERT_EQ(driver_->ioctl(AMDKFD_IOC_SET_TRAP_HANDLER, &set_handler), 0);

  alignas(rocjitsu::amdgpu::kAqlPacketBytes) std::array<uint8_t, 4096> ring{};
  alignas(4096) amd_queue_v2_t queue_descriptor{};
  driver_->find_process(driver_->local_process_id())
      ->map_pages(reinterpret_cast<uint64_t>(&queue_descriptor), &queue_descriptor,
                  sizeof(queue_descriptor));
  volatile uint64_t &read_pointer = queue_descriptor.read_dispatch_id;
  volatile uint64_t &write_pointer = queue_descriptor.write_dispatch_id;
  kfd_ioctl_create_queue_args create{};
  create.gpu_id = kCdna5GpuId;
  create.queue_type = KFD_IOC_QUEUE_TYPE_COMPUTE_AQL;
  create.ring_base_address = reinterpret_cast<uint64_t>(ring.data());
  create.ring_size = static_cast<uint32_t>(ring.size());
  create.read_pointer_address = reinterpret_cast<uint64_t>(&read_pointer);
  create.write_pointer_address = reinterpret_cast<uint64_t>(&write_pointer);
  create.ctx_save_restore_address = kCwsrAddress;
  create.ctx_save_restore_size = kCwsrSize;
  // Leave the ROCr exception-status header zero: the deferred handler must
  // report rejection instead of creating a false runtime-ownership marker.
  ASSERT_EQ(driver_->ioctl(AMDKFD_IOC_CREATE_QUEUE, &create), 0);

  kfd_queue_snapshot_entry snapshot_entry{};
  kfd_ioctl_dbg_trap_args snapshot{};
  snapshot.pid = static_cast<uint32_t>(getpid());
  snapshot.op = KFD_IOC_DBG_TRAP_GET_QUEUE_SNAPSHOT;
  snapshot.queue_snapshot.exception_mask = KFD_EC_MASK(EC_QUEUE_NEW);
  snapshot.queue_snapshot.snapshot_buf_ptr = reinterpret_cast<uint64_t>(&snapshot_entry);
  snapshot.queue_snapshot.num_queues = 1;
  snapshot.queue_snapshot.entry_size = sizeof(snapshot_entry);
  ASSERT_EQ(driver_->ioctl(AMDKFD_IOC_DBG_TRAP, &snapshot), 0);

  rocjitsu::amdgpu::ComputeUnitCore *cu = nullptr;
  soc_->for_each_cp([&](rocjitsu::amdgpu::CommandProcessor *cp) {
    if (cu == nullptr && !cp->compute_units().empty()) {
      cu = cp->compute_units().front();
    }
  });
  ASSERT_NE(cu, nullptr);
  (void)vm_write32(kKernelAddress, kSTrapBreakpoint, driver_->local_process_id());
  const uint32_t trap_handler[] = {
      0x806C846Cu,              // s_add_u32 ttmp0, ttmp0, 4
      0x826D806Du,              // s_addc_u32 ttmp1, ttmp1, 0
      0xB9800384u, 0x00000001u, // s_setreg_imm32_b32 WAVE_STATE_PRIV.HALT, 1
      0xBFB60001u,              // s_sendmsg sendmsg(MSG_INTERRUPT)
      0xBE804A6Cu,              // s_rfe_i64 ttmp[0:1]
  };
  for (uint32_t index = 0; index < std::size(trap_handler); ++index) {
    (void)vm_write32(kTrapHandlerAddress + index * sizeof(uint32_t), trap_handler[index],
                     driver_->local_process_id());
  }

  auto *wave = cu->dispatch_wf(/*wg_id=*/0, kKernelAddress, /*sgprs=*/16, /*vgprs=*/4);
  ASSERT_NE(wave, nullptr);
  wave->set_process_id(driver_->local_process_id());
  wave->set_queue_id(create.queue_id);
  wave->set_dispatch_id(7);
  for (uint32_t step = 0; step < 8 && wave->pc != kTrapHandlerAddress + 5 * sizeof(uint32_t);
       ++step) {
    if (wave->pc == kTrapHandlerAddress + 4 * sizeof(uint32_t)) {
      wave->set_m0((kWaveAbort << 10) | create.queue_id);
    }
    cu->step();
  }
  ASSERT_EQ(wave->pc, kTrapHandlerAddress + 5 * sizeof(uint32_t));
  EXPECT_EQ(wave->trap_runtime_exception_status() & kWaveAbort, 0u);
  soc_->for_each_cp([&](rocjitsu::amdgpu::CommandProcessor *cp) {
    EXPECT_FALSE(
        cp->queue_exception_suspended_for_test(create.queue_id, driver_->local_process_id()));
  });

  kfd_ioctl_dbg_trap_args exceptions{};
  exceptions.pid = static_cast<uint32_t>(getpid());
  exceptions.op = KFD_IOC_DBG_TRAP_SET_EXCEPTIONS_ENABLED;
  exceptions.set_exceptions_enabled.exception_mask = kWaveAbort;
  ASSERT_EQ(driver_->ioctl(AMDKFD_IOC_DBG_TRAP, &exceptions), 0);
  uint64_t notifications = 0;
  ASSERT_EQ(::read(notifier, &notifications, sizeof(notifications)),
            static_cast<ssize_t>(sizeof(notifications)))
      << strerror(errno);
  EXPECT_EQ(notifications, 1u);

  cu->step(); // s_rfe: the newly subscribed debugger must retain ownership.
  EXPECT_TRUE(wave->debug_halted());
  EXPECT_EQ(wave->trap_runtime_exception_status() & kWaveAbort, 0u);
  notifications = 0;
  ASSERT_EQ(::read(notifier, &notifications, sizeof(notifications)),
            static_cast<ssize_t>(sizeof(notifications)))
      << strerror(errno);
  EXPECT_EQ(notifications, 1u);
}

} // namespace rocjitsu::kfd_test
