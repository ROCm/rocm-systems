// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#include "kfd_ioctl_test_util.h"

#include "rocjitsu/isa/arch/amdgpu/generated/cdna5/builders.h"
#include "rocjitsu/isa/arch/amdgpu/generated/cdna5/opcodes.h"
#include "rocjitsu/isa/arch/amdgpu/generated/rdna3/builders.h"
#include "rocjitsu/isa/arch/amdgpu/generated/rdna3/opcodes.h"
#include "rocjitsu/isa/isa_family.h"
#include "rocjitsu/kmd/linux/cwsr.h"
#include "rocjitsu/kmd/linux/kfd_topology.h"
#include "rocjitsu/kmd/linux/libc_passthrough.h"
#include "rocjitsu/kmd/linux/memory_backing.h"
#include "rocjitsu/kmd/linux/simulated_kfd.h"
#include "rocjitsu/vm/amdgpu/aql/aql_packet_types.h"
#include "rocjitsu/vm/amdgpu/command_processor.h"
#include "rocjitsu/vm/amdgpu/cu/compute_unit.h"
#include "rocjitsu/vm/amdgpu/cu/hwreg.h"
#include "rocjitsu/vm/amdgpu/xcd.h"
#include "rocjitsu/vm/plugins/execution_plugin_group.h"
#include "util/diagnostic.h"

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
#include <cerrno>
#include <chrono>
#include <condition_variable>
#include <csignal>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <fstream>
#include <functional>
#include <future>
#include <limits>
#include <memory>
#include <mutex>
#include <optional>
#include <poll.h>
#include <span>
#include <string>
#include <sys/eventfd.h>
#include <sys/mman.h>
#include <sys/prctl.h>
#include <sys/ptrace.h>
#include <sys/socket.h>
#include <sys/wait.h>
#include <thread>
#include <unistd.h>
#include <utility>
#include <vector>

namespace rocjitsu::kfd_test {

int daemon_debug_enable(rocjitsu::SimulatedKfd &daemon, uint32_t debugger,
                        kfd_ioctl_dbg_trap_args &args) {
  const std::string proc_path = std::format("/proc/{}", args.pid);
  const int proc_fd = ::open(proc_path.c_str(), O_RDONLY | O_DIRECTORY | O_CLOEXEC);
  if (proc_fd < 0) {
    return -errno;
  }
  int mem_fd = ::openat(proc_fd, "mem", O_RDWR | O_CLOEXEC);
  if (mem_fd < 0) {
    const int open_errno = errno;
    ::close(proc_fd);
    return -open_errno;
  }
  const int result = daemon.ioctl(debugger, AMDKFD_IOC_DBG_TRAP, &args, &mem_fd, proc_fd);
  if (mem_fd >= 0) {
    ::close(mem_fd);
  }
  ::close(proc_fd);
  return result;
}

// An unfetchable PC is the only wave stop that reaches the debug callbacks
// without going through the decoder, which is what makes it usable on a part
// whose instruction encodings this file does not otherwise touch. The cost is
// that a declined fault here halts the wave and frees its slot, so it cannot
// show whether a declined stop was cleanly undone -- the scalar-load fault
// below is used for that. Returns the resident wave, halted or not.
rocjitsu::amdgpu::Wavefront *fault_a_wave_on_an_unmapped_pc(rocjitsu::SoC *soc,
                                                            rocjitsu::SimulatedKfd *driver,
                                                            uint64_t unmapped_pc,
                                                            uint32_t queue_id) {
  rocjitsu::amdgpu::ComputeUnitCore *cu = nullptr;
  soc->for_each_cp([&](rocjitsu::amdgpu::CommandProcessor *cp) {
    if (cu == nullptr && !cp->compute_units().empty()) {
      cu = cp->compute_units().front();
    }
  });
  if (cu == nullptr) {
    return nullptr;
  }
  auto *wave = cu->dispatch_wf(/*wg_id=*/0, unmapped_pc, /*sgprs=*/16, /*vgprs=*/4);
  if (wave == nullptr) {
    return nullptr;
  }
  wave->set_process_id(driver->local_process_id());
  wave->set_queue_id(queue_id);
  wave->set_dispatch_id(7);
  for (uint32_t i = 0; i < 4 && !wave->is_halted() && !wave->debug_halted(); ++i) {
    cu->step();
  }
  return wave;
}

// A data-side fault instead: s_load_dword through the selected sbase. A declined
// fault leaves this wave running -- the access is re-issued at its own PC and
// retires -- which is what makes it able to tell a stop that was rolled back
// from one that was never attempted. gfx9 encodings, so CDNA fixtures only.
// @p single_step steps the load under the debugger's single-step mode.
// @p smem is the first SMEM dword, with s[0:1] as sbase and s0 as sdata.
rocjitsu::amdgpu::Wavefront *fault_a_wave_on_a_scalar_access(
    rocjitsu::SoC *soc, rocjitsu::SimulatedKfd *driver, uint64_t kernel_pc, uint32_t queue_id,
    rocjitsu::amdgpu::ComputeUnitCore *cu, uint64_t data_va, bool single_step, uint32_t smem) {
  const uint32_t pid = driver->local_process_id();
  const std::optional<rocjitsu::amdgpu::GpuVmAccess> memory = soc->gpu_vm().snapshot_vmid(pid);
  if (!memory) {
    return nullptr;
  }
  (void)memory->atomic_store(kernel_pc, sizeof(uint32_t), smem);
  (void)memory->atomic_store(kernel_pc + 4, sizeof(uint32_t), 0u);          // Its immediate offset.
  (void)memory->atomic_store(kernel_pc + 8, sizeof(uint32_t), 0xBF800000u); // s_nop 0

  soc->for_each_cp([&](rocjitsu::amdgpu::CommandProcessor *cp) {
    if (cu == nullptr && !cp->compute_units().empty()) {
      cu = cp->compute_units().front();
    }
  });
  if (cu == nullptr) {
    return nullptr;
  }
  auto *wave = cu->dispatch_wf(/*wg_id=*/0, kernel_pc, /*sgprs=*/16, /*vgprs=*/4);
  if (wave == nullptr) {
    return nullptr;
  }
  wave->set_process_id(pid);
  wave->set_queue_id(queue_id);
  wave->set_dispatch_id(7);
  cu->write_sgpr(wave->sgpr_alloc().base, static_cast<uint32_t>(data_va));
  cu->write_sgpr(wave->sgpr_alloc().base + 1, static_cast<uint32_t>(data_va >> 32));
  wave->set_debug_single_step(single_step);
  cu->step();
  return wave;
}

rocjitsu::amdgpu::Wavefront *
fault_a_wave_on_a_scalar_load(rocjitsu::SoC *soc, rocjitsu::SimulatedKfd *driver,
                              uint64_t kernel_pc, uint32_t queue_id,
                              rocjitsu::amdgpu::ComputeUnitCore *cu = nullptr, uint64_t data_va = 0,
                              bool single_step = false) {
  return fault_a_wave_on_a_scalar_access(soc, driver, kernel_pc, queue_id, cu, data_va, single_step,
                                         0xC0020000u); // s_load_dword s0, s[0:1], 0x0
}

enum class PendingMemorySaveMode { Runtime, AttachedResolved, DebuggerReplay };

class KfdPendingMemorySaveTest : public KfdIoctlTest,
                                 public ::testing::WithParamInterface<PendingMemorySaveMode> {};

TEST_P(KfdPendingMemorySaveTest, SnapshotDrainsRetainedLoadsBeforeCapturingRegisters) {
  const bool replay = GetParam() == PendingMemorySaveMode::DebuggerReplay;
  const bool attached = GetParam() != PendingMemorySaveMode::Runtime;
  constexpr uint64_t kernel = 0x600000000ULL, context = 0x600100000ULL;
  constexpr uint32_t area_size = 0x10000;
  if (attached) {
    kfd_ioctl_runtime_enable_args runtime{};
    runtime.mode_mask = KFD_RUNTIME_ENABLE_MODE_ENABLE_MASK;
    ASSERT_EQ(driver_->ioctl(AMDKFD_IOC_RUNTIME_ENABLE, &runtime), 0);
  }
  auto process = driver_->find_process(driver_->local_process_id());
  std::vector<uint8_t> code(4096), save(area_size * soc_->num_xcds());
  process->map_pages(kernel, code.data(), code.size());
  process->map_pages(context, save.data(), save.size());
  alignas(64) std::array<hsa_kernel_dispatch_packet_t, 64> ring{};
  uint64_t read_pointer = 0, write_pointer = 0;
  kfd_ioctl_create_queue_args create{};
  create.gpu_id = kGpuId;
  create.queue_type = KFD_IOC_QUEUE_TYPE_COMPUTE_AQL;
  create.ring_base_address = reinterpret_cast<uint64_t>(ring.data());
  create.ring_size = sizeof(ring);
  create.read_pointer_address = reinterpret_cast<uint64_t>(&read_pointer);
  create.write_pointer_address = reinterpret_cast<uint64_t>(&write_pointer);
  create.ctx_save_restore_address = context;
  create.ctx_save_restore_size = area_size;
  create.queue_percentage = 100;
  ASSERT_EQ(driver_->ioctl(AMDKFD_IOC_CREATE_QUEUE, &create), 0);
  auto *cu = soc_->xcd(0)->command_processor()->compute_units().front();
  // Disable host passthrough so an unmapped page stays Unavailable until mapped.
  driver_->set_process_passthrough_for_testing(process->process_id(), false);
  auto *wave = fault_a_wave_on_a_scalar_load(soc_, driver_, kernel, create.queue_id, cu);
  ASSERT_NE(wave, nullptr);
  ASSERT_FALSE(wave->wait_counters().empty());
  kfd_ioctl_update_queue_args update{};
  update.queue_id = create.queue_id;
  update.ring_base_address = create.ring_base_address;
  update.ring_size = create.ring_size;
  update.queue_percentage = 0;
  ASSERT_EQ(driver_->ioctl(AMDKFD_IOC_UPDATE_QUEUE, &update), 0);
  kfd_ioctl_get_queue_wave_state_args state{};
  state.queue_id = create.queue_id;
  state.ctl_stack_address = context;
  const auto untouched = save;
  EXPECT_EQ(driver_->ioctl(AMDKFD_IOC_GET_QUEUE_WAVE_STATE, &state), -EIO);
  EXPECT_EQ(save, untouched);
  EXPECT_TRUE(wave->runtime_suspended());
  // Resolve the retained read while every wave on the CU remains paused.
  // Snapshot collection itself must drain it, without a peer or manual step.
  if (attached) {
    kfd_ioctl_dbg_trap_args enable{};
    enable.pid = static_cast<uint32_t>(getpid());
    enable.op = KFD_IOC_DBG_TRAP_ENABLE;
    enable.enable.dbg_fd = make_debug_fd();
    ASSERT_EQ(driver_->ioctl(AMDKFD_IOC_DBG_TRAP, &enable), 0);
    kfd_queue_snapshot_entry entry{};
    kfd_ioctl_dbg_trap_args snapshot{};
    snapshot.pid = static_cast<uint32_t>(getpid());
    snapshot.op = KFD_IOC_DBG_TRAP_GET_QUEUE_SNAPSHOT;
    snapshot.queue_snapshot.exception_mask = KFD_EC_MASK(EC_QUEUE_NEW);
    snapshot.queue_snapshot.snapshot_buf_ptr = reinterpret_cast<uint64_t>(&entry);
    snapshot.queue_snapshot.num_queues = 1;
    snapshot.queue_snapshot.entry_size = sizeof(entry);
    ASSERT_EQ(driver_->ioctl(AMDKFD_IOC_DBG_TRAP, &snapshot), 0);
  }
  std::array<uint32_t, 1024> data{};
  data[0] = 0x12345678;
  if (!replay) {
    process->map_pages(0, data.data(), sizeof(data));
  }
  ASSERT_FALSE(wave->wait_counters().empty());
  if (attached) {
    uint32_t queue_id = create.queue_id;
    kfd_ioctl_dbg_trap_args suspend{};
    suspend.pid = static_cast<uint32_t>(getpid());
    suspend.op = KFD_IOC_DBG_TRAP_SUSPEND_QUEUES;
    suspend.suspend_queues.queue_array_ptr = reinterpret_cast<uint64_t>(&queue_id);
    suspend.suspend_queues.num_queues = 1;
    ASSERT_EQ(driver_->ioctl(AMDKFD_IOC_DBG_TRAP, &suspend), 1);
    EXPECT_EQ(queue_id, create.queue_id);
  }
  ASSERT_EQ(driver_->ioctl(AMDKFD_IOC_GET_QUEUE_WAVE_STATE, &state), 0);
  ASSERT_TRUE(wave->wait_counters().empty());
  EXPECT_EQ(wave->debug_read_sgpr(0), replay ? 0u : data[0]);
  EXPECT_EQ(wave->pc, replay ? kernel : kernel + 8);
  EXPECT_TRUE(wave->runtime_suspended());
  const uint32_t end = vm_read32(context + 8, driver_->local_process_id());
  ASSERT_GT(end, 64u + 128u + 16u * sizeof(uint32_t));
  const uint64_t sgpr0 =
      context + end - 64 - 128 - rocjitsu::kmd::kCwsrSavedSgprSlots * sizeof(uint32_t);
  EXPECT_EQ(vm_read32(sgpr0, driver_->local_process_id()), replay ? 0u : data[0]);
  if (replay) {
    // Resume the saved issuing PC after backing appears. The retained operation
    // was cancelled, so execution re-issues the load exactly once.
    process->map_pages(0, data.data(), sizeof(data));
    uint32_t queue_id = create.queue_id;
    kfd_ioctl_dbg_trap_args resume{};
    resume.pid = static_cast<uint32_t>(getpid());
    resume.op = KFD_IOC_DBG_TRAP_RESUME_QUEUES;
    resume.resume_queues.queue_array_ptr = reinterpret_cast<uint64_t>(&queue_id);
    resume.resume_queues.num_queues = 1;
    ASSERT_EQ(driver_->ioctl(AMDKFD_IOC_DBG_TRAP, &resume), 1);
    EXPECT_EQ(wave->pc, kernel);
    update.queue_percentage = 100;
    ASSERT_EQ(driver_->ioctl(AMDKFD_IOC_UPDATE_QUEUE, &update), 0);
    const auto diagnostic_count = cu->memory_wait_diagnostic_count();
    testing::internal::CaptureStderr();
    cu->step();
    const auto diagnostics = testing::internal::GetCapturedStderr();
    EXPECT_EQ(cu->memory_wait_diagnostic_count(), diagnostic_count);
    EXPECT_EQ(diagnostics.find("memory-wait:"), std::string::npos) << diagnostics;
    EXPECT_EQ(diagnostics.find("xcnt-wait:"), std::string::npos) << diagnostics;
    EXPECT_EQ(wave->debug_read_sgpr(0), data[0]);
    EXPECT_EQ(wave->pc, kernel + 8);
    EXPECT_TRUE(wave->wait_counters().empty());
  }
}

#if !defined(RJ_DISABLE_HOST_FAULT_RECOVERY)
TEST_F(KfdIoctlTest, RuntimeSnapshotSettlesTheWaveAfterARetainedFault) {
  constexpr uint64_t kernel = 0x600000000ULL, context = 0x600100000ULL;
  constexpr uint32_t area_size = 0x10000, expected = 0x12345678;
  auto process = driver_->find_process(driver_->local_process_id());
  std::vector<uint8_t> code(4096), save(area_size * soc_->num_xcds());
  process->map_pages(kernel, code.data(), code.size());
  process->map_pages(context, save.data(), save.size());
  alignas(64) std::array<hsa_kernel_dispatch_packet_t, 64> ring{};
  uint64_t read_pointer = 0, write_pointer = 0;
  kfd_ioctl_create_queue_args create{};
  create.gpu_id = kGpuId;
  create.queue_type = KFD_IOC_QUEUE_TYPE_COMPUTE_AQL;
  create.queue_percentage = 100;
  create.ring_base_address = reinterpret_cast<uint64_t>(ring.data());
  create.ring_size = sizeof(ring);
  create.read_pointer_address = reinterpret_cast<uint64_t>(&read_pointer);
  create.write_pointer_address = reinterpret_cast<uint64_t>(&write_pointer);
  create.ctx_save_restore_address = context;
  create.ctx_save_restore_size = area_size;
  ASSERT_EQ(driver_->ioctl(AMDKFD_IOC_CREATE_QUEUE, &create), 0);
  auto *cu = soc_->xcd(0)->command_processor()->compute_units().front();
  // Disable host passthrough so an unmapped page stays Unavailable until mapped.
  driver_->set_process_passthrough_for_testing(process->process_id(), false);
  auto *first = fault_a_wave_on_a_scalar_load(soc_, driver_, kernel, create.queue_id, cu);
  ASSERT_NE(first, nullptr);
  auto *second = cu->dispatch_wf(1, kernel, 16, 4);
  ASSERT_NE(second, nullptr);
  second->set_process_id(process->process_id());
  second->set_queue_id(create.queue_id);
  second->set_dispatch_id(8);
  second->debug_write_sgpr(0, 0);
  second->debug_write_sgpr(1, 0);
  cu->step();
  ASSERT_FALSE(first->wait_counters().empty());
  ASSERT_FALSE(second->wait_counters().empty());
  kfd_ioctl_update_queue_args update{};
  update.queue_id = create.queue_id;
  update.ring_base_address = create.ring_base_address;
  update.ring_size = create.ring_size;
  update.queue_percentage = 0;
  ASSERT_EQ(driver_->ioctl(AMDKFD_IOC_UPDATE_QUEUE, &update), 0);
  // Both reads are retained at the same unavailable address. A frontend
  // retains the first terminal fault and makes backing available for the next
  // wave, without issuing any more instructions on this runtime-paused CU.
  process->map_pages(0, reinterpret_cast<void *>(4096), 4096);
  std::array<uint32_t, 1024> data{};
  data[0] = expected;
  uint32_t faults = 0;
  cu->set_memory_violation_handler([&](auto &wave, uint64_t, bool, uint64_t) {
    EXPECT_EQ(&wave, first);
    ++faults;
    wave.set_fatal_exception_pending(true);
    wave.set_debug_suspended(true);
    process->map_pages(0, data.data(), sizeof(data));
    return true;
  });
  struct Guard {
    rocjitsu::amdgpu::ComputeUnitCore *cu;
    ~Guard() { cu->set_memory_violation_handler(nullptr); }
  } guard{cu};
  kfd_ioctl_get_queue_wave_state_args state{};
  state.queue_id = create.queue_id;
  state.ctl_stack_address = context;
  ASSERT_EQ(driver_->ioctl(AMDKFD_IOC_GET_QUEUE_WAVE_STATE, &state), 0);
  EXPECT_EQ(faults, 1u);
  EXPECT_TRUE(first->fatal_exception_pending());
  EXPECT_TRUE(first->wait_counters().empty());
  EXPECT_TRUE(second->wait_counters().empty());
  EXPECT_EQ(second->debug_read_sgpr(0), expected);
  std::vector<rocjitsu::kmd::CwsrWaveState> waves(2);
  for (size_t i = 0; i < waves.size(); ++i) {
    waves[i].num_sgprs = second->num_sgprs();
    waves[i].num_vgprs = second->num_vgprs();
    waves[i].is_first_in_group = i == 0;
    waves[i].is_last_in_group = i == 1;
  }
  ASSERT_TRUE(rocjitsu::kmd::deserialize_queue_cwsr(
      context, area_size, waves,
      [&](uint64_t address) { return vm_read32(address, process->process_id()); },
      rocjitsu::IsaFamily::Cdna4));
  ASSERT_EQ(waves.size(), 2u);
  EXPECT_TRUE(std::ranges::any_of(
      waves, [&](const auto &wave) { return !wave.sgprs.empty() && wave.sgprs[0] == expected; }));
}
#endif

INSTANTIATE_TEST_SUITE_P(QueueOwners, KfdPendingMemorySaveTest,
                         ::testing::Values(PendingMemorySaveMode::Runtime,
                                           PendingMemorySaveMode::AttachedResolved,
                                           PendingMemorySaveMode::DebuggerReplay));

// The CWSR codec reproduces the gfx9.4 record only, so on any other part a
// published record is one rocm-dbgapi would decode against a layout that does
// not match. Declining the stop has to happen before the wave is touched: a
// wave stopped for a record that never appears parks forever, because the only
// thing that could resume it is a debugger reading that record. The fault
// therefore takes its ordinary undebugged path instead.
TEST_F(KfdIoctlRdna3Test, DbgTrapDeclinesWaveStopsOnAPartWithNoModelledCwsrLayout) {
  constexpr uint64_t kUnmappedAddress = 0x600200000ULL;
  constexpr uint64_t kCwsrAddress = 0x600100000ULL;
  constexpr uint32_t kCwsrSize = 0x40000;

  std::vector<uint8_t> cwsr(static_cast<size_t>(kCwsrSize) * soc_->num_xcds());
  auto process = driver_->find_process(driver_->local_process_id());
  ASSERT_NE(process, nullptr);
  ASSERT_NE(driver_->local_process_id(), 0u);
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
  enable.enable.exception_mask = KFD_EC_MASK(EC_QUEUE_WAVE_MEMORY_VIOLATION);
  ASSERT_EQ(driver_->ioctl(AMDKFD_IOC_DBG_TRAP, &enable), 0);

  alignas(rocjitsu::amdgpu::kAqlPacketBytes) std::array<uint8_t, 4096> ring{};
  uint64_t read_pointer = 0;
  uint64_t write_pointer = 0;
  kfd_ioctl_create_queue_args create{};
  create.gpu_id = kRdna3GpuId;
  create.queue_type = KFD_IOC_QUEUE_TYPE_COMPUTE_AQL;
  create.ring_base_address = reinterpret_cast<uint64_t>(ring.data());
  create.ring_size = static_cast<uint32_t>(ring.size());
  create.read_pointer_address = reinterpret_cast<uint64_t>(&read_pointer);
  create.write_pointer_address = reinterpret_cast<uint64_t>(&write_pointer);
  create.ctx_save_restore_address = kCwsrAddress;
  create.ctx_save_restore_size = kCwsrSize;
  ASSERT_EQ(driver_->ioctl(AMDKFD_IOC_CREATE_QUEUE, &create), 0);

  auto *wave = fault_a_wave_on_an_unmapped_pc(soc_, driver_, kUnmappedAddress, create.queue_id);
  ASSERT_NE(wave, nullptr);

  // Declined, not deferred: the wave halts the way it would with no debugger
  // attached, and the callback leaves no half-applied stop behind it.
  EXPECT_FALSE(wave->debug_halted());
  EXPECT_TRUE(wave->is_halted());
  EXPECT_EQ(wave->trapsts(), 0u);

  EXPECT_EQ(vm_read32(kCwsrAddress, driver_->local_process_id()), 0u);

  uint64_t notifications = 0;
  EXPECT_EQ(::read(notifier, &notifications, sizeof(notifications)), -1);
  EXPECT_EQ(errno, EAGAIN);
}

// The stop gate above is the last line of defence, not the first: rocdbgapi asks
// the device snapshot whether an agent is debuggable before it attaches to one.
// Withholding the support bit there declines at the capability boundary, with
// every other agent in the process still usable, rather than letting an attach
// succeed and then declining each individual wave stop behind it.
TEST_F(KfdIoctlRdna3Test, DbgTrapDeviceSnapshotWithholdsTrapDebugOnUnmodelledArch) {
  kfd_ioctl_dbg_trap_args en{};
  en.pid = static_cast<uint32_t>(getpid());
  en.op = KFD_IOC_DBG_TRAP_ENABLE;
  en.enable.dbg_fd = make_debug_fd();
  ASSERT_EQ(driver_->ioctl(AMDKFD_IOC_DBG_TRAP, &en), 0);

  kfd_dbg_device_info_entry entry{};
  kfd_ioctl_dbg_trap_args snap{};
  snap.pid = static_cast<uint32_t>(getpid());
  snap.op = KFD_IOC_DBG_TRAP_GET_DEVICE_SNAPSHOT;
  snap.device_snapshot.entry_size = sizeof(entry);
  snap.device_snapshot.num_devices = 1;
  snap.device_snapshot.snapshot_buf_ptr = reinterpret_cast<uint64_t>(&entry);
  ASSERT_EQ(driver_->ioctl(AMDKFD_IOC_DBG_TRAP, &snap), 0);
  ASSERT_EQ(snap.device_snapshot.num_devices, 1u);

  ASSERT_FALSE(rocjitsu::kmd::cwsr_layout_modelled_for_gc_ip_version(
      rocjitsu::kmd::gc_ip_version_for_gfx_target_version(entry.gfx_target_version)))
      << "this fixture is supposed to be a part the CWSR codec does not model";
  EXPECT_EQ(entry.capability & HSA_CAP_TRAP_DEBUG_SUPPORT, 0u)
      << "an agent whose CWSR record the simulator cannot produce advertised trap debugging";

  // Only that claim is withheld. The agent is still enumerated, still carries
  // its address-watch description, and is still usable for everything a
  // non-debugging client does with it.
  EXPECT_EQ(entry.gpu_id, kRdna3GpuId);
  EXPECT_NE(entry.capability & HSA_CAP_WATCH_POINTS_SUPPORTED, 0u);
  EXPECT_NE(entry.debug_prop, 0u);
  EXPECT_NE(entry.simd_count, 0u);
}

// rocm-dbgapi reaches the same publication through its own request rather than
// through a wave stop, and that route stops the waves first. Without the same
// gate it would strand every resident wave behind the queue error it reports.
void KfdIoctlTest::check_unmodelled_cwsr_queue(uint32_t gpu_id) {
  constexpr uint64_t kUnmappedAddress = 0x600200000ULL;
  constexpr uint64_t kCwsrAddress = 0x600100000ULL;
  constexpr uint32_t kCwsrSize = 0x40000;

  std::vector<uint8_t> cwsr(static_cast<size_t>(kCwsrSize) * soc_->num_xcds());
  auto process = driver_->find_process(driver_->local_process_id());
  ASSERT_NE(process, nullptr);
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
  enable.enable.exception_mask = KFD_EC_MASK(EC_QUEUE_WAVE_TRAP);
  ASSERT_EQ(driver_->ioctl(AMDKFD_IOC_DBG_TRAP, &enable), 0);

  alignas(rocjitsu::amdgpu::kAqlPacketBytes) std::array<uint8_t, 4096> ring{};
  uint64_t read_pointer = 0;
  uint64_t write_pointer = 0;
  kfd_ioctl_create_queue_args create{};
  create.gpu_id = gpu_id;
  create.queue_type = KFD_IOC_QUEUE_TYPE_COMPUTE_AQL;
  create.ring_base_address = reinterpret_cast<uint64_t>(ring.data());
  create.ring_size = static_cast<uint32_t>(ring.size());
  create.read_pointer_address = reinterpret_cast<uint64_t>(&read_pointer);
  create.write_pointer_address = reinterpret_cast<uint64_t>(&write_pointer);
  create.ctx_save_restore_address = kCwsrAddress;
  create.ctx_save_restore_size = kCwsrSize;
  ASSERT_EQ(driver_->ioctl(AMDKFD_IOC_CREATE_QUEUE, &create), 0);

  rocjitsu::amdgpu::ComputeUnitCore *cu = nullptr;
  soc_->for_each_cp([&](rocjitsu::amdgpu::CommandProcessor *cp) {
    if (cu == nullptr && !cp->compute_units().empty()) {
      cu = cp->compute_units().front();
    }
  });
  ASSERT_NE(cu, nullptr);
  auto *wave = cu->dispatch_wf(/*wg_id=*/0, kUnmappedAddress, /*sgprs=*/16, /*vgprs=*/4);
  ASSERT_NE(wave, nullptr);
  wave->set_process_id(driver_->local_process_id());
  wave->set_queue_id(create.queue_id);
  const bool has_credit = wave->supports_sleep_wakeup_credit();
  wave->set_sleep_wakeup(has_credit);

  // SUSPEND_QUEUES rejects a queue still carrying EC_QUEUE_NEW as invalid, so
  // acknowledge it the way a debugger does before the request under test.
  kfd_queue_snapshot_entry snapshot_entry{};
  kfd_ioctl_dbg_trap_args snapshot{};
  snapshot.pid = static_cast<uint32_t>(getpid());
  snapshot.op = KFD_IOC_DBG_TRAP_GET_QUEUE_SNAPSHOT;
  snapshot.queue_snapshot.exception_mask = KFD_EC_MASK(EC_QUEUE_NEW);
  snapshot.queue_snapshot.snapshot_buf_ptr = reinterpret_cast<uint64_t>(&snapshot_entry);
  snapshot.queue_snapshot.num_queues = 1;
  snapshot.queue_snapshot.entry_size = sizeof(snapshot_entry);
  ASSERT_EQ(driver_->ioctl(AMDKFD_IOC_DBG_TRAP, &snapshot), 0);

  uint32_t queue_id = create.queue_id;
  kfd_ioctl_dbg_trap_args control{};
  control.pid = static_cast<uint32_t>(getpid());
  control.op = KFD_IOC_DBG_TRAP_SUSPEND_QUEUES;
  control.suspend_queues.queue_array_ptr = reinterpret_cast<uint64_t>(&queue_id);
  control.suspend_queues.num_queues = 1;
  control.suspend_queues.exception_mask = KFD_EC_MASK(EC_QUEUE_WAVE_TRAP);
  EXPECT_EQ(driver_->ioctl(AMDKFD_IOC_DBG_TRAP, &control), 0);
  EXPECT_NE(queue_id & KFD_DBG_QUEUE_ERROR_MASK, 0u);

  // Reporting the error and stranding the waves would be strictly worse than
  // reporting it alone: the queue would never run again and never be resumable.
  EXPECT_FALSE(wave->debug_suspended());
  EXPECT_EQ(vm_read32(kCwsrAddress, driver_->local_process_id()), 0u);
  EXPECT_EQ(wave->sleep_wakeup(), has_credit);
  queue_id = create.queue_id;
  control.op = KFD_IOC_DBG_TRAP_RESUME_QUEUES;
  control.resume_queues.queue_array_ptr = reinterpret_cast<uint64_t>(&queue_id);
  control.resume_queues.num_queues = 1;
  EXPECT_EQ(driver_->ioctl(AMDKFD_IOC_DBG_TRAP, &control), 1);
  EXPECT_EQ(wave->sleep_wakeup(), has_credit);
}

TEST_F(KfdIoctlRdna3Test, DbgTrapSuspendQueuesOnUnmodelledArchErrsWithoutStrandingWaves) {
  check_unmodelled_cwsr_queue(kRdna3GpuId);
}

class KfdIoctlRdna4Test : public KfdIoctlTest {
protected:
  void SetUp() override { SetUpWithConfig(std::string(CONFIG_DIR) + "/gfx1201_r9700.json"); }
};

TEST_F(KfdIoctlRdna4Test, UnmodelledCwsrPreservesPendingSleepCredit) {
  check_unmodelled_cwsr_queue(8716);
}

// The positive control for the two cases below: on a modelled part with an area
// the queue's waves fit in, the same fault stops the wave, publishes a record
// and wakes the debugger. Without this the rollback cases could pass by never
// reaching the callback at all.
class KfdMemoryFaultPcTest : public KfdIoctlTest, public ::testing::WithParamInterface<bool> {};

TEST_P(KfdMemoryFaultPcTest, PublishesThePcRequiredByXnackMode) {
  constexpr uint64_t kKernelAddress = 0x600000000ULL;
  constexpr uint64_t kCwsrAddress = 0x600100000ULL;
  constexpr uint32_t kCwsrSize = 0x40000;

  kfd_ioctl_set_xnack_mode_args mode{};
  mode.xnack_enabled = GetParam();
  ASSERT_EQ(driver_->ioctl(AMDKFD_IOC_SET_XNACK_MODE, &mode), 0);
  std::vector<uint8_t> code_page(4096);
  std::vector<uint8_t> cwsr(static_cast<size_t>(kCwsrSize) * soc_->num_xcds());
  auto process = driver_->find_process(driver_->local_process_id());
  ASSERT_NE(process, nullptr);
  process->map_pages(kKernelAddress, code_page.data(), code_page.size());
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
  enable.enable.exception_mask = KFD_EC_MASK(EC_QUEUE_WAVE_MEMORY_VIOLATION);
  ASSERT_EQ(driver_->ioctl(AMDKFD_IOC_DBG_TRAP, &enable), 0);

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
  create.ctx_save_restore_address = kCwsrAddress;
  create.ctx_save_restore_size = kCwsrSize;
  ASSERT_EQ(driver_->ioctl(AMDKFD_IOC_CREATE_QUEUE, &create), 0);

  auto *wave = fault_a_wave_on_a_scalar_load(soc_, driver_, kKernelAddress, create.queue_id);
  ASSERT_NE(wave, nullptr);

  constexpr uint32_t kTrapstsXnackError = 1u << 28;
  EXPECT_TRUE(wave->debug_halted());
  EXPECT_NE(wave->trapsts() & kTrapstsXnackError, 0u);
  const uint64_t expected_pc = GetParam() ? kKernelAddress : kKernelAddress + 8;
  EXPECT_EQ(wave->pc, expected_pc);
  const uint32_t end = vm_read32(kCwsrAddress + 8, driver_->local_process_id());
  ASSERT_GT(end, 64u + 128u);
  EXPECT_EQ(vm_read_unaligned64(kCwsrAddress + end - 64 - 128 + 4, driver_->local_process_id()),
            expected_pc);

  EXPECT_EQ(vm_read32(kCwsrAddress, driver_->local_process_id()), 0x100u);

  uint64_t notifications = 0;
  ASSERT_EQ(::read(notifier, &notifications, sizeof(notifications)),
            static_cast<ssize_t>(sizeof(notifications)))
      << strerror(errno);
  EXPECT_EQ(notifications, 1u);
}

class KfdUnpublishedTopologyTest : public KfdIoctlTest {
  void SetUp() override { SetUpWithConfig(CONFIG_PATH, false); }
};

TEST_F(KfdUnpublishedTopologyTest, UnidentifiedBackingKeepsHostDumpPolicyAcrossAliases) {
  kfd_ioctl_alloc_memory_of_gpu_args allocation{};
  allocation.size = 4096;
  allocation.flags = KFD_IOC_ALLOC_MEM_FLAGS_VRAM | KFD_IOC_ALLOC_MEM_FLAGS_WRITABLE;
  ASSERT_EQ(driver_->ioctl(AMDKFD_IOC_ALLOC_MEMORY_OF_GPU, &allocation), 0);
  auto process = driver_->find_process(driver_->local_process_id());
  ASSERT_NE(process, nullptr);
  const int fd = process->allocations_.at(allocation.handle).backing_fd;
  ASSERT_GE(fd, 0);
  EXPECT_FALSE(rocjitsu::kmd::is_device_memory_backing(fd));
  void *mapped = driver_->mmap(nullptr, 4096, PROT_READ | PROT_WRITE, MAP_SHARED,
                               static_cast<off_t>(allocation.mmap_offset));
  ASSERT_NE(mapped, MAP_FAILED);
  void *alias =
      rocjitsu::map_memory_backing(nullptr, 4096, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
  ASSERT_NE(alias, MAP_FAILED);
  for (void *address : {mapped, alias}) {
    std::ifstream smaps("/proc/self/smaps");
    std::string line;
    bool selected = false, found = false;
    while (std::getline(smaps, line)) {
      unsigned long begin = 0, end = 0;
      if (std::sscanf(line.c_str(), "%lx-%lx", &begin, &end) == 2) {
        selected = reinterpret_cast<uintptr_t>(address) >= begin &&
                   reinterpret_cast<uintptr_t>(address) < end;
      }
      if (selected && line.starts_with("VmFlags:")) {
        EXPECT_EQ((line + " ").find(" dd "), std::string::npos);
        found = true;
        break;
      }
    }
    EXPECT_TRUE(found);
  }
  EXPECT_EQ(::munmap(alias, 4096), 0);
}

TEST_F(KfdIoctlTest, OtherProcessDebuggerDoesNotClaimARevokedRuntimeProbe) {
  constexpr uint64_t kCode = 0x600000000ULL, kContext = 0x600100000ULL;
  constexpr uint64_t kStatus = 0x600900000ULL, kData = 0x600A00000ULL;
  constexpr uint32_t kAreaSize = 0x40000, kEvent = 83, kValue = 0x12345678;
  // Process A is debugged. The distinct runtime process B has no debugger,
  // but enabling A's session turns on the CU-wide memory probe for B as well.
  kfd_ioctl_runtime_enable_args runtime{};
  runtime.mode_mask = KFD_RUNTIME_ENABLE_MODE_ENABLE_MASK;
  ASSERT_EQ(driver_->ioctl(AMDKFD_IOC_RUNTIME_ENABLE, &runtime), 0);
  kfd_ioctl_dbg_trap_args enable{};
  enable.pid = static_cast<uint32_t>(getpid());
  enable.op = KFD_IOC_DBG_TRAP_ENABLE;
  enable.enable.dbg_fd = make_debug_fd();
  ASSERT_EQ(driver_->ioctl(AMDKFD_IOC_DBG_TRAP, &enable), 0);
  const uint32_t pid = driver_->open_process();
  ASSERT_NE(pid, 0u);
  auto process = driver_->find_process(pid);
  ASSERT_NE(process, nullptr);
  ASSERT_NE(process->client_pid(), getpid());
  std::array<uint32_t, 1024> code{}, data{}, status{};
  code[0] = 0xC0020000u; // s_load_dword s0, s[0:1], 0
  code[2] = 0xBF800000u; // s_nop 0
  data[0] = kValue;
  std::vector<uint8_t> context(kAreaSize * soc_->num_xcds());
  std::memcpy(context.data() + 24, &kStatus, sizeof(kStatus));
  std::memcpy(context.data() + 32, &kEvent, sizeof(kEvent));
  process->map_pages(kCode, code.data(), sizeof(code));
  process->map_pages(kData, data.data(), sizeof(data));
  process->map_pages(kContext, context.data(), context.size());
  process->map_pages(kStatus, status.data(), sizeof(status));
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
  create.ctx_save_restore_address = kContext;
  create.ctx_save_restore_size = kAreaSize;
  ASSERT_EQ(driver_->ioctl(pid, AMDKFD_IOC_CREATE_QUEUE, &create), 0);
  ASSERT_TRUE(process->queue_snapshot_map_.at(create.queue_id).has_runtime_exception_signal);
  class RevokeBeforeLoad final : public rocjitsu::ExecutionPlugin {
  public:
    RevokeBeforeLoad(rocjitsu::amdgpu::GpuVm &vm, rocjitsu::amdgpu::AddressSpaceHandle handle)
        : ExecutionPlugin("revoke-runtime-load"), vm_(vm), handle_(handle) {}
    void onAmdgpuBeforeExecuteInstruction(uint64_t, const rocjitsu::Instruction &,
                                          rocjitsu::amdgpu::Wavefront &) override {
      if (!revoked) {
        revoked = true;
        EXPECT_TRUE(vm_.invalidate(handle_));
      }
    }
    bool revoked = false;

  private:
    rocjitsu::amdgpu::GpuVm &vm_;
    rocjitsu::amdgpu::AddressSpaceHandle handle_;
  };
  auto group = std::make_shared<rocjitsu::ExecutionPluginGroup>(rocjitsu::PluginSinkConfig{});
  auto plugin = std::make_unique<RevokeBeforeLoad>(soc_->gpu_vm(), process->gpu(0).address_space);
  auto *revoke = plugin.get();
  ASSERT_TRUE(group->add(std::move(plugin)));
  soc_->set_plugin_group(group);
  uint32_t publications = 0;
  driver_->set_interrupt_callback_for_testing([&](uint32_t event_pid, uint32_t event) {
    if (event_pid == pid && event == kEvent) {
      ++publications;
    }
  });
  struct Guard {
    rocjitsu::SimulatedKfd *driver;
    uint32_t pid;
    ~Guard() {
      driver->set_interrupt_callback_for_testing(nullptr);
      driver->close(pid);
    }
  } guard{driver_, pid};
  auto *cu = soc_->xcd(0)->command_processor()->compute_units().front();
  ASSERT_TRUE(cu->debug_active());
  auto *wave = cu->dispatch_wf(0, kCode, 16, 4);
  ASSERT_NE(wave, nullptr);
  wave->set_process_id(pid);
  wave->set_address_space(process->gpu(0).address_space);
  wave->set_queue_id(create.queue_id);
  wave->set_dispatch_id(7);
  wave->debug_write_sgpr(0, static_cast<uint32_t>(kData));
  wave->debug_write_sgpr(1, kData >> 32);
  cu->step();
  EXPECT_TRUE(revoke->revoked);
  EXPECT_FALSE(wave->fatal_exception_pending());
  EXPECT_FALSE(wave->debug_stopped());
  EXPECT_EQ(publications, 0u);
  EXPECT_EQ(status[0], 0u);
}

namespace {

/// What ROCr observes when one wave runs on a runtime-owned queue.
struct RuntimeQueueObservation {
  std::vector<uint64_t> published; ///< Queue error statuses, in publication order.
  bool vm_fault_event = false;     ///< Whether a KFD memory event fired.
  uint32_t trapsts = 0;            ///< The wave's TRAPSTS before the queue is destroyed.
  bool sample_lds = false;         ///< Set by the caller to fill lds_dword1.
  uint32_t lds_dword1 = 0;         ///< The wave's LDS bytes 4-7 before the queue is destroyed.
  std::string warnings;
};

/// Run @p access on a runtime queue without a debugger, then report what reached
/// ROCr. ROCr defers EC_QUEUE_WAVE_MEMORY_VIOLATION to its VM fault handler,
/// which only the VM fault event wakes, so that status without the event is a
/// hang in hipDeviceSynchronize(). The caller checks the rest.
void run_on_runtime_queue(rocjitsu::SimulatedKfd &driver, rocjitsu::SoC &soc, uint32_t gpu_id,
                          uint64_t code_va, std::span<const uint32_t> access,
                          const std::function<void(rocjitsu::amdgpu::ComputeUnitCore &,
                                                   rocjitsu::amdgpu::Wavefront &)> &setup,
                          RuntimeQueueObservation &observed, unsigned max_steps = 4,
                          const std::function<void(rocjitsu::amdgpu::Wavefront &)> &inspect = {}) {
  constexpr uint32_t kEvent = 83, kEndpgm = 0xBFB00000u;
  auto process = driver.find_process(driver.local_process_id());
  ASSERT_NE(process, nullptr);
  std::array<uint32_t, 1024> code{};
  std::copy(access.begin(), access.end(), code.begin());
  code[access.size()] = kEndpgm;
  process->map_pages(code_va, code.data(), sizeof(code));
  alignas(4096) std::array<uint8_t, 4096> cwsr{};
  alignas(4096) std::array<uint64_t, 512> status{};
  const uint64_t status_va = reinterpret_cast<uint64_t>(status.data());
  process->map_pages(status_va, status.data(), sizeof(status));
  std::memcpy(cwsr.data() + 6 * sizeof(uint32_t), &status_va, sizeof(status_va));
  std::memcpy(cwsr.data() + 6 * sizeof(uint32_t) + sizeof(uint64_t), &kEvent, sizeof(kEvent));
  alignas(rocjitsu::amdgpu::kAqlPacketBytes) std::array<uint8_t, 4096> ring{};
  alignas(4096) amd_queue_v2_t queue_descriptor{};
  process->map_pages(reinterpret_cast<uint64_t>(&queue_descriptor), &queue_descriptor,
                     sizeof(queue_descriptor));
  kfd_ioctl_create_queue_args create{};
  create.gpu_id = gpu_id;
  create.queue_type = KFD_IOC_QUEUE_TYPE_COMPUTE_AQL;
  create.queue_percentage = 100;
  create.ring_base_address = reinterpret_cast<uint64_t>(ring.data());
  create.ring_size = static_cast<uint32_t>(ring.size());
  create.read_pointer_address = reinterpret_cast<uint64_t>(&queue_descriptor.read_dispatch_id);
  create.write_pointer_address = reinterpret_cast<uint64_t>(&queue_descriptor.write_dispatch_id);
  create.ctx_save_restore_address = reinterpret_cast<uint64_t>(cwsr.data());
  create.ctx_save_restore_size = static_cast<uint32_t>(cwsr.size());
  ASSERT_EQ(driver.ioctl(AMDKFD_IOC_CREATE_QUEUE, &create), 0);
  ASSERT_TRUE(process->queue_snapshot_map_.at(create.queue_id).has_runtime_exception_signal);
  kfd_ioctl_create_event_args memory_event{};
  memory_event.event_type = KFD_IOC_EVENT_MEMORY;
  ASSERT_EQ(driver.ioctl(AMDKFD_IOC_CREATE_EVENT, &memory_event), 0);
  driver.set_interrupt_callback_for_testing([&](uint32_t, uint32_t event) {
    if (event != kEvent) {
      return;
    }
    observed.published.push_back(status[0]);
    // ROCr consumes and clears the queue error signal to acknowledge it.
    status[0] = 0;
  });
  struct Guard {
    rocjitsu::SimulatedKfd &driver;
    uint32_t queue, event;
    ~Guard() {
      driver.set_interrupt_callback_for_testing(nullptr);
      kfd_ioctl_destroy_queue_args destroy{};
      destroy.queue_id = queue;
      driver.ioctl(AMDKFD_IOC_DESTROY_QUEUE, &destroy);
      kfd_ioctl_destroy_event_args destroy_event{};
      destroy_event.event_id = event;
      driver.ioctl(AMDKFD_IOC_DESTROY_EVENT, &destroy_event);
    }
  } guard{driver, create.queue_id, memory_event.event_id};
  auto *cu = soc.xcd(0)->command_processor()->compute_units().front();
  auto *wave = cu->dispatch_wf(/*wg_id=*/0, code_va, /*sgprs=*/16, /*vgprs=*/4);
  ASSERT_NE(wave, nullptr);
  wave->set_process_id(driver.local_process_id());
  wave->set_address_space(process->gpu(0).address_space);
  wave->set_queue_id(create.queue_id);
  wave->set_dispatch_id(7);
  wave->set_exec(1);
  setup(*cu, *wave);
  testing::internal::CaptureStderr();
  // MEMVIOL is delivered before the next instruction issues.
  for (unsigned step = 0; step < max_steps && observed.published.empty() && !wave->is_halted();
       ++step) {
    cu->step();
  }
  observed.warnings = testing::internal::GetCapturedStderr();
  observed.trapsts = wave->trapsts();
  if (inspect) {
    inspect(*wave);
  }
  if (observed.sample_lds) {
    observed.lds_dword1 = wave->lds().read32(4);
  }
  kfd_event_data event{};
  event.event_id = memory_event.event_id;
  kfd_ioctl_wait_events_args wait{};
  wait.events_ptr = reinterpret_cast<uint64_t>(&event);
  wait.num_events = 1;
  wait.wait_for_all = 1;
  wait.timeout = 0;
  ASSERT_EQ(driver.ioctl(AMDKFD_IOC_WAIT_EVENTS, &wait), 0);
  observed.vm_fault_event = wait.wait_result == KFD_IOC_WAIT_RESULT_COMPLETE;
  for (const uint64_t published : observed.published) {
    if (published & KFD_EC_MASK(EC_QUEUE_WAVE_MEMORY_VIOLATION)) {
      EXPECT_TRUE(observed.vm_fault_event) << "memory violation without a VM fault event";
    }
  }
}

/// An ALU cause that bit_exact_strict_with_fp_status reports on each RDNA target.
/// rocjitsu has no mode-3 V_MUL_F32 status model before gfx12, so gfx10 uses the
/// CLAMP-signaling V_CMP_F_F32 INVALID rule, gfx1100 V_RCP_IFLAG_F32(0) INT_DIV0, and
/// gfx1151/gfx1201 square 0x7f61b1e6 with S_MUL_F32 (OVERFLOW | INEXACT).
struct Mode3AluCause {
  std::vector<uint32_t> code; ///< Raises the cause from v1, or s0 when scalar.
  bool scalar;
  uint32_t source; ///< Initial v1 or s0.
  uint32_t cause;  ///< TRAPSTS / EXCP_FLAG_USER bits.
  uint32_t result; ///< v1, or s1 when scalar, after the instruction.
};

Mode3AluCause mode3_alu_cause(uint32_t gpu_id) {
  if (gpu_id == 10649 || gpu_id == 14637) {
    // v_cmp_f_f32_e64 s[4:5], v1, v1 clamp
    return {{0xd4008004u, 0x00020301u}, false, 0x7fc00000u, 0x1u, 0x7fc00000u};
  }
  if (gpu_id == kRdna3GpuId) {
    // v_rcp_iflag_f32 v1, v1
    return {{0x7e025701u}, false, 0u, 0x40u, 0x7f800000u};
  }
  // s_mul_f32 s1, s0, s0
  return {{0xa2010000u}, true, 0x7f61b1e6u, 0x28u, 0x7f800000u};
}

/// Restore mode 3 before dispatch: the default Loose policy reports no ALU causes.
void select_fp_status_semantics(rocjitsu::SoC &soc) {
  soc.xcd(0)->command_processor()->compute_units().front()->restore_arithmetic_policy(
      {rocjitsu::amdgpu::ArithmeticSemantics::BitExactStrictWithFpStatus});
}

} // namespace

struct RdnaAluTrapTarget {
  const char *name;
  const char *config;
  uint32_t gpu_id;
  bool runtime_traps;
};

class KfdRdnaAluTrapTest : public KfdIoctlTest,
                           public ::testing::WithParamInterface<RdnaAluTrapTarget> {
protected:
  void SetUp() override { SetUpWithConfig(std::string(CONFIG_DIR) + "/" + GetParam().config); }
};

TEST_P(KfdRdnaAluTrapTest, UnboundRocrQueueUsesVisibleTrapEnable) {
  const auto &target = GetParam();
  select_fp_status_semantics(*soc_);
  const auto trigger = mode3_alu_cause(target.gpu_id);
  std::vector<uint32_t> code;
  for (int i = 0; i < 4; ++i) {
    code.insert(code.end(), trigger.code.begin(), trigger.code.end());
  }
  const uint32_t cause = trigger.cause;
  RuntimeQueueObservation observed;
  run_on_runtime_queue(
      *driver_, *soc_, target.gpu_id, 0x600000000ull, code,
      [&](auto &cu, auto &wave) {
        uint32_t enabled = 0;
        EXPECT_EQ(rocjitsu::amdgpu::read_hwreg_field(wave, 2u | (6u << 6), enabled),
                  rocjitsu::amdgpu::HwregAccessResult::Success);
        EXPECT_EQ(enabled, target.runtime_traps);
        if (wave.uses_separate_trap_ctrl()) {
          wave.set_gfx12_trap_ctrl_raw(cause);
        } else {
          wave.set_mode_raw(cause << 12);
        }
        wave.set_trapsts(cause); // TRAP_EN gates delivery of a newly raised, already sticky cause.
        if (trigger.scalar) {
          cu.write_sgpr(wave.sgpr_alloc().base, trigger.source);
        } else {
          cu.write_vgpr(wave.vgpr_alloc().base + 1, 0, trigger.source);
        }
      },
      observed);
  const std::vector<uint64_t> expected =
      target.runtime_traps ? std::vector<uint64_t>{KFD_EC_MASK(EC_QUEUE_WAVE_MATH_ERROR)}
                           : std::vector<uint64_t>{};
  EXPECT_EQ(observed.published, expected);
  EXPECT_EQ(observed.trapsts & 0x7fu, cause);
  EXPECT_FALSE(observed.vm_fault_event);
}

INSTANTIATE_TEST_SUITE_P(
    Rdna, KfdRdnaAluTrapTest,
    ::testing::Values(RdnaAluTrapTarget{"Gfx1010", "gfx1010_rx5700xt.json", 10649, true},
                      RdnaAluTrapTarget{"Gfx1030", "gfx1030_rx6800xt.json", 14637, true},
                      RdnaAluTrapTarget{"Gfx1100", "gfx1100_w7900.json", kRdna3GpuId, false},
                      RdnaAluTrapTarget{"Gfx1201", "gfx1201_r9700.json", 8716, true}),
    [](const auto &info) { return info.param.name; });

struct RocrBoundAluTrapTarget {
  const char *name;
  const char *config;
  uint32_t gpu_id;
  bool debugger;
  bool trap_en; ///< Expected STATUS.TRAP_EN.
  bool delivered;
};

class KfdRocrBoundAluTrapTest : public KfdIoctlTest,
                                public ::testing::WithParamInterface<RocrBoundAluTrapTarget> {
protected:
  void SetUp() override { SetUpWithConfig(std::string(CONFIG_DIR) + "/" + GetParam().config); }
};

// The k_trap probe captured 2026-12-07 without a debugger, ROCr having bound its
// trap handler. gfx10/11 clear MODE.DX10_CLAMP and set MODE.EXCP_EN=0x7f; gfx12
// writes TRAP_CTRL[6:0]=0x7f instead. Each squares 0x7f61b1e6 with v_mul_f32:
// - gfx1010 (RX 5700 XT, shark-mkm-4): the queue aborts (EC 0x1016) from the handler.
// - gfx1100 (W7900, shark-mkm-2): completes, 0x7f800000, TRAPSTS 0x28, STATUS
//   0x00018020 (TRAP_EN=0). KFD clears MES trap_en on GC 11.0.0-11.0.3 until a
//   debugger activates traps (kfd_dbg_has_cwsr_workaround); GC 11.5 keeps it set.
// - gfx1201 (R9700, shark-mkm-2; RX 9070 XT, shark-mkm-4): completes, 0x7f800000,
//   EXCP_FLAG_USER 0x28, STATUS 0x00010040 (TRAP_EN=1), TRAP_CTRL reads 0: the
//   user write of the privileged register is dropped.
// The replay keeps those enables and trap owners in mode 3, raising the cause with
// mode3_alu_cause(): gfx1151/gfx1201 square the same value with S_MUL_F32.
TEST_P(KfdRocrBoundAluTrapTest, AluTrapFollowsTheQueueTrapEnable) {
  const auto &target = GetParam();
  select_fp_status_semantics(*soc_);
  const auto trigger = mode3_alu_cause(target.gpu_id);
  constexpr uint64_t kCode = 0x600000000ull, kHandler = 0x600010000ull;
  const bool gfx10 = target.gpu_id == 10649 || target.gpu_id == 14637;
  const bool gfx12 = target.gpu_id == 8716;
  const uint32_t setreg = gfx10 ? 0xba800000u : 0xb9800000u;
  const uint32_t getreg = gfx10 ? 0xb9000000u : 0xb8800000u;
  const uint32_t spin = gfx10 ? 0xbf82ffffu : 0xbfa0ffffu; // s_branch -1
  std::vector<uint32_t> code;
  if (gfx12) {
    // s_setreg_imm32_b32 hwreg(EXCP_FLAG_USER, 0, 7), 0
    // s_setreg_imm32_b32 hwreg(TRAP_CTRL, 0, 7), 0x7f
    code = {setreg | 0x3012u, 0, setreg | 0x3013u, 0x7f};
  } else {
    // s_setreg_imm32_b32 hwreg(MODE, 8, 1), 0
    // s_setreg_imm32_b32 hwreg(TRAPSTS, 0, 7), 0
    // s_setreg_imm32_b32 hwreg(MODE, 12, 7), 0x7f
    code = {setreg | 0x0201u, 0, setreg | 0x3003u, 0, setreg | 0x3301u, 0x7f};
  }
  // s_mov_b32 s0, source or v_mov_b32 v1, source; then the mode-3 cause instruction.
  code.insert(code.end(), {trigger.scalar ? 0xbe8000ffu : 0x7e0202ffu, trigger.source});
  code.insert(code.end(), trigger.code.begin(), trigger.code.end());
  // s_getreg_b32 s8, the sticky flags; s_getreg_b32 s9, hwreg(STATUS)
  code.insert(code.end(), {getreg | (gfx12 ? 0x083012u : 0x083003u), getreg | 0x09f802u});
  if (gfx12) {
    code.push_back(getreg | 0x0af813u); // s_getreg_b32 s10, hwreg(TRAP_CTRL)
  }
  code.push_back(spin);
  auto process = driver_->find_process(driver_->local_process_id());
  ASSERT_NE(process, nullptr);
  alignas(4096) std::array<uint32_t, 1024> handler{};
  handler[0] = spin;
  process->map_pages(kHandler, handler.data(), sizeof(handler));
  kfd_ioctl_set_trap_handler_args trap{};
  trap.gpu_id = target.gpu_id;
  trap.tba_addr = kHandler;
  trap.tma_addr = kHandler + 0x800;
  ASSERT_EQ(driver_->ioctl(AMDKFD_IOC_SET_TRAP_HANDLER, &trap), 0);
  // ROCr enables the runtime with or without a debugger, so on gfx1100 only the
  // debugger may set the queue's TRAP_EN.
  kfd_ioctl_runtime_enable_args runtime{};
  runtime.mode_mask = KFD_RUNTIME_ENABLE_MODE_ENABLE_MASK;
  ASSERT_EQ(driver_->ioctl(AMDKFD_IOC_RUNTIME_ENABLE, &runtime), 0);
  if (target.debugger) {
    kfd_ioctl_dbg_trap_args enable{};
    enable.pid = static_cast<uint32_t>(getpid());
    enable.op = KFD_IOC_DBG_TRAP_ENABLE;
    enable.enable.dbg_fd = make_debug_fd();
    ASSERT_EQ(driver_->ioctl(AMDKFD_IOC_DBG_TRAP, &enable), 0);
  }
  RuntimeQueueObservation observed;
  bool in_handler = false;
  uint64_t pc = 0;
  uint32_t sticky = 0, status = 0, trap_ctrl = ~0u, result = 0, saved_status = 0;
  rocjitsu::amdgpu::ComputeUnitCore *core = nullptr;
  run_on_runtime_queue(
      *driver_, *soc_, target.gpu_id, kCode, code, [&](auto &cu, auto &) { core = &cu; }, observed,
      16,
      [&](rocjitsu::amdgpu::Wavefront &wave) {
        in_handler = wave.in_trap_handler();
        pc = wave.pc;
        saved_status = wave.ttmp(12);
        sticky = wave.debug_read_sgpr(8);
        status = wave.debug_read_sgpr(9);
        trap_ctrl = wave.debug_read_sgpr(10);
        result = trigger.scalar ? wave.debug_read_sgpr(1)
                                : core->read_vgpr(wave.vgpr_alloc().base + 1, 0);
      });
  EXPECT_TRUE(observed.published.empty());
  EXPECT_EQ(result, trigger.result);
  EXPECT_EQ(observed.trapsts & 0x7fu, trigger.cause);
  EXPECT_EQ(in_handler, target.delivered);
  if (target.delivered) {
    EXPECT_EQ(pc, kHandler);
    EXPECT_EQ((saved_status >> 6) & 1u, 1u); // The handler's interrupted STATUS.TRAP_EN.
    return;
  }
  EXPECT_EQ(pc, kCode + 4 * (code.size() - 1));
  EXPECT_EQ(sticky, trigger.cause);
  EXPECT_EQ((status >> 6) & 1u, uint32_t{target.trap_en});
  if (gfx12) {
    EXPECT_EQ(trap_ctrl, 0u);
  }
}

INSTANTIATE_TEST_SUITE_P(
    Rdna, KfdRocrBoundAluTrapTest,
    ::testing::Values(
        RocrBoundAluTrapTarget{"Gfx1010", "gfx1010_rx5700xt.json", 10649, false, true, true},
        RocrBoundAluTrapTarget{"Gfx1030", "gfx1030_rx6800xt.json", 14637, false, true, true},
        RocrBoundAluTrapTarget{"Gfx1100", "gfx1100_w7900.json", kRdna3GpuId, false, false, false},
        RocrBoundAluTrapTarget{"Gfx1100Debugger", "gfx1100_w7900.json", kRdna3GpuId, true, true,
                               true},
        RocrBoundAluTrapTarget{"Gfx1151", "gfx1151_8060s.json", 36524, false, true, true},
        RocrBoundAluTrapTarget{"Gfx1201", "gfx1201_r9700.json", 8716, false, true, false}),
    [](const auto &info) { return info.param.name; });

// A memory instruction rejected before translation raises no VM fault event, so
// it must reach the runtime as a status ROCr handles directly: a wave abort for
// an access the emulator cannot perform, and the aperture violation hardware
// reports for MEMVIOL.
TEST_F(KfdIoctlCdna5Test, MemoryFailuresWithoutAVmFaultEventReachTheRuntimeDirectly) {
  constexpr uint64_t kSharedBase = uint64_t{1} << 48;
  constexpr uint32_t kTrapstsMemViol = 1u << 8, kTrapstsXnackError = 1u << 28;
  constexpr uint64_t kWaveAbort = KFD_EC_MASK(EC_QUEUE_WAVE_ABORT);
  constexpr uint64_t kAperture = KFD_EC_MASK(EC_QUEUE_WAVE_APERTURE_VIOLATION);
  const auto flat = [](uint16_t op, rocjitsu::cdna5::VflatBuilderFields fields) {
    const auto words = rocjitsu::cdna5::build_vflat(op, fields);
    return std::vector<uint32_t>(words.begin(), words.end());
  };
  const auto ds_add =
      rocjitsu::cdna5::build_vds(rocjitsu::cdna5::kDsAddU32Vds, {.addr = 0, .data0 = 2});
  const auto scratch = rocjitsu::cdna5::build_vscratch(rocjitsu::cdna5::kScratchLoadB32Vscratch,
                                                       {.saddr = 124, .vdst = 2});
  struct Case {
    const char *name;
    std::vector<uint32_t> access;
    uint64_t address;            // v[0:1]
    uint64_t exception;          // 0: the access completes
    const char *cause = nullptr; // Diagnostic of an aborted access.
  };
  const Case cases[] = {
      {"DDS", flat(rocjitsu::cdna5::kFlatLoadB32Vflat, {.saddr = 124, .vdst = 2, .vaddr = 0}),
       kSharedBase + 0xffffffc0, kWaveAbort, "CDNA5 FLAT DDS backing is not implemented"},
      {"unbacked SCRATCH",
       {scratch.begin(), scratch.end()},
       0,
       kWaveAbort,
       "private access without scratch backing"},
      {"misaligned DS atomic", {ds_add.begin(), ds_add.end()}, 5, kAperture},
      {"aligned DS atomic", {ds_add.begin(), ds_add.end()}, 4, 0},
      {"misaligned FLAT LDS atomic",
       flat(rocjitsu::cdna5::kFlatAtomicAddU32Vflat, {.saddr = 124, .vsrc = 2, .vaddr = 0}),
       kSharedBase + 5, kAperture},
  };
  for (size_t index = 0; index < std::size(cases); ++index) {
    const Case &c = cases[index];
    SCOPED_TRACE(c.name);
    RuntimeQueueObservation observed;
    observed.sample_lds = true;
    // Separate code addresses keep the decoded-instruction cache apart.
    const uint64_t code_va = 0x600000000ULL + index * 0x100000;
    run_on_runtime_queue(
        *driver_, *soc_, kCdna5GpuId, code_va, c.access,
        [&](rocjitsu::amdgpu::ComputeUnitCore &cu, rocjitsu::amdgpu::Wavefront &wf) {
          cu.set_apertures(kSharedBase, kSharedBase + UINT32_MAX, 0, 0);
          wf.set_lds_size(1024);
          wf.lds().write32(4, 41);
          ASSERT_EQ(wf.scratch_base(), 0u);
          const uint32_t base = wf.vgpr_alloc().base;
          cu.write_vgpr(base, 0, static_cast<uint32_t>(c.address));
          cu.write_vgpr(base + 1, 0, static_cast<uint32_t>(c.address >> 32));
          cu.write_vgpr(base + 2, 0, 1);
        },
        observed);
    EXPECT_EQ(observed.published,
              c.exception ? std::vector<uint64_t>{c.exception} : std::vector<uint64_t>{});
    if (c.exception == kAperture) {
      EXPECT_EQ(observed.trapsts & (kTrapstsMemViol | kTrapstsXnackError), kTrapstsMemViol);
      EXPECT_EQ(observed.lds_dword1, 41u);
    } else if (c.exception == 0) {
      EXPECT_EQ(observed.lds_dword1, 42u);
    }
    if (c.cause) {
      const auto reported = observed.warnings.find(std::string("memory access failed: ") + c.cause);
      ASSERT_NE(reported, std::string::npos) << observed.warnings;
      // Name the failing instruction, not the advanced resume PC.
      EXPECT_NE(observed.warnings.find(std::format("pc={:#x}", code_va), reported),
                std::string::npos)
          << observed.warnings;
    }
  }
}

// RDNA3 S_BUFFER checks the immediate offset separately (ISA 8.1.2): a negative
// one raises MEMVIOL before any translation, which reaches the runtime as an
// aperture violation rather than a memory violation awaiting a VM fault event.
TEST_F(KfdIoctlRdna3Test, NegativeScalarBufferImmediateReachesTheRuntimeDirectly) {
  constexpr uint32_t kTrapstsMemViol = 1u << 8, kTrapstsXnackError = 1u << 28;
  const auto load =
      rocjitsu::rdna3::build_smem(rocjitsu::rdna3::kSBufferLoadB32Smem,
                                  {.sbase = 0, .sdata = 8, .offset = 0x1ffffc, .soffset = 124});
  RuntimeQueueObservation observed;
  run_on_runtime_queue(
      *driver_, *soc_, kRdna3GpuId, 0x600000000ULL, load,
      [&](rocjitsu::amdgpu::ComputeUnitCore &, rocjitsu::amdgpu::Wavefront &wf) {
        // A 4 KiB buffer at address 0: the -4 immediate is the only violation.
        for (uint32_t sgpr = 0; sgpr < 4; ++sgpr) {
          wf.debug_write_sgpr(sgpr, sgpr == 2 ? 0x1000u : 0u);
        }
      },
      observed);
  EXPECT_EQ(observed.published,
            std::vector<uint64_t>{KFD_EC_MASK(EC_QUEUE_WAVE_APERTURE_VIOLATION)});
  EXPECT_EQ(observed.trapsts & (kTrapstsMemViol | kTrapstsXnackError), kTrapstsMemViol);
}

TEST_P(KfdMemoryFaultPcTest, RuntimeReceivesEveryFaultWithoutRepeatedAcknowledgments) {
  constexpr uint64_t kKernel = 0x600000000ULL;
  constexpr uint64_t kContext = 0x600100000ULL;
  constexpr uint64_t kStatus = 0x600900000ULL;
  constexpr uint32_t kAreaSize = 0x40000, kEvent = 83;
  constexpr uint32_t kTrapstsXnackError = 1u << 28;
  constexpr uint64_t kException = KFD_EC_MASK(EC_QUEUE_WAVE_MEMORY_VIOLATION);
  kfd_ioctl_set_xnack_mode_args mode{};
  mode.xnack_enabled = GetParam();
  ASSERT_EQ(driver_->ioctl(AMDKFD_IOC_SET_XNACK_MODE, &mode), 0);
  for (bool attached : {false, true}) {
    SCOPED_TRACE(attached);
    auto process = driver_->find_process(driver_->local_process_id());
    std::vector<uint8_t> code(4096), context(kAreaSize * soc_->num_xcds()), status(4096);
    process->map_pages(kKernel, code.data(), code.size());
    process->map_pages(kContext, context.data(), context.size());
    process->map_pages(kStatus, status.data(), status.size());
    std::memcpy(context.data() + 24, &kStatus, sizeof(kStatus));
    std::memcpy(context.data() + 32, &kEvent, sizeof(kEvent));
    if (attached) {
      kfd_ioctl_dbg_trap_args enable{};
      enable.pid = static_cast<uint32_t>(getpid());
      enable.op = KFD_IOC_DBG_TRAP_ENABLE;
      enable.enable.dbg_fd = make_debug_fd();
      enable.enable.exception_mask = kException;
      ASSERT_EQ(driver_->ioctl(AMDKFD_IOC_DBG_TRAP, &enable), 0);
    }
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
    create.ctx_save_restore_address = kContext;
    // An attached debugger without enough save space must use the runtime fallback.
    create.ctx_save_restore_size = attached ? 64 : kAreaSize;
    ASSERT_EQ(driver_->ioctl(AMDKFD_IOC_CREATE_QUEUE, &create), 0);
    std::atomic<uint32_t> publications{0}, deliveries{0};
    struct Guard {
      rocjitsu::SimulatedKfd *driver;
      uint32_t queue;
      ~Guard() {
        driver->set_interrupt_callback_for_testing(nullptr);
        driver->set_runtime_exception_result_hook_for_testing(nullptr);
        kfd_ioctl_destroy_queue_args destroy{};
        destroy.queue_id = queue;
        driver->ioctl(AMDKFD_IOC_DESTROY_QUEUE, &destroy);
      }
    } guard{driver_, create.queue_id};
    driver_->set_interrupt_callback_for_testing([&](uint32_t pid, uint32_t event) {
      if (event != kEvent) {
        return;
      }
      EXPECT_EQ(vm_read64(kStatus, pid), kException);
      // ROCr removes its async handler after this one acknowledgment.
      if (publications.fetch_add(1) == 0) {
        (void)vm_write64(kStatus, 0, pid);
      }
    });
    driver_->set_runtime_exception_result_hook_for_testing([&](bool delivered) {
      EXPECT_TRUE(delivered);
      deliveries += delivered;
    });
    soc_->for_each_cp([](rocjitsu::amdgpu::CommandProcessor *cp) {
      cp->set_runtime_exception_ack_timeout_for_testing(std::chrono::milliseconds(0));
    });
    const auto &cus = soc_->xcd(0)->command_processor()->compute_units();
    ASSERT_FALSE(cus.empty());
    // Access checks can be active without this process owning a debug session.
    cus[0]->set_debug_active(true);
    std::array<rocjitsu::amdgpu::Wavefront *, 2> waves{};
    cus[0]->set_notification_flush_hook_for_testing([&] {
      EXPECT_EQ(publications.load(), 0u);
      // Keep both faults pending before either runtime publication. Inject the
      // second wave under the same CU guard so its nested dispatch/step cannot
      // flush the first notification prematurely.
      cus[0]->with_wave_state_locked([&] {
        waves[1] = fault_a_wave_on_a_scalar_load(soc_, driver_, kKernel, create.queue_id, cus[0]);
        EXPECT_EQ(publications.load(), 0u);
      });
    });
    waves[0] = fault_a_wave_on_a_scalar_load(soc_, driver_, kKernel, create.queue_id, cus[0]);
    EXPECT_EQ(publications.load(), 2u);
    EXPECT_EQ(deliveries.load(), 2u);
    for (auto *wave : waves) {
      ASSERT_NE(wave, nullptr);
      EXPECT_TRUE(wave->fatal_exception_pending());
      EXPECT_TRUE(wave->debug_suspended());
      EXPECT_EQ(wave->trapsts() & kTrapstsXnackError, kTrapstsXnackError);
      EXPECT_EQ(wave->pc, GetParam() ? kKernel : kKernel + 8);
    }
    std::lock_guard lock(process->alloc_mutex_);
    const auto &snapshot = process->queue_snapshot_map_.at(create.queue_id);
    EXPECT_EQ(snapshot.runtime_exception_pending_status, 0u);
    EXPECT_EQ(snapshot.runtime_exception_retained_status, 0u);
  }
}

INSTANTIATE_TEST_SUITE_P(XnackModes, KfdMemoryFaultPcTest, ::testing::Bool());

TEST_F(KfdIoctlTest, RevokedGpuGrantFaultsResidentCuScalarHit) {
  constexpr uint64_t kKernelAddress = 0x610000000ULL;
  constexpr uint64_t kCwsrAddress = 0x610100000ULL;
  constexpr uint32_t kCwsrSize = 0x40000;
  alignas(4096) std::array<std::byte, 4096> data{};
  data.fill(std::byte{0x3a});
  std::array<uint8_t, 4096> code_page{};
  std::vector<uint8_t> cwsr(static_cast<size_t>(kCwsrSize) * soc_->num_xcds());
  auto process = driver_->find_process(driver_->local_process_id());
  ASSERT_NE(process, nullptr);
  process->map_pages(kKernelAddress, code_page.data(), code_page.size());
  process->map_pages(kCwsrAddress, cwsr.data(), cwsr.size());

  kfd_ioctl_alloc_memory_of_gpu_args allocation{};
  allocation.va_addr = reinterpret_cast<uint64_t>(data.data());
  allocation.mmap_offset = allocation.va_addr;
  allocation.size = data.size();
  allocation.gpu_id = kGpuId;
  allocation.flags = KFD_IOC_ALLOC_MEM_FLAGS_USERPTR | KFD_IOC_ALLOC_MEM_FLAGS_WRITABLE;
  ASSERT_EQ(driver_->ioctl(AMDKFD_IOC_ALLOC_MEMORY_OF_GPU, &allocation), 0);
  uint32_t gpu_id = 0;
  kfd_ioctl_map_memory_to_gpu_args map{};
  map.handle = allocation.handle;
  map.n_devices = 1;
  map.device_ids_array_ptr = reinterpret_cast<uint64_t>(&gpu_id);
  ASSERT_EQ(driver_->ioctl(AMDKFD_IOC_MAP_MEMORY_TO_GPU, &map), 0);
  gpu_id = kGpuId;
  map.n_success = 0;
  ASSERT_EQ(driver_->ioctl(AMDKFD_IOC_MAP_MEMORY_TO_GPU, &map), 0);

  kfd_ioctl_runtime_enable_args runtime{};
  runtime.mode_mask = KFD_RUNTIME_ENABLE_MODE_ENABLE_MASK;
  ASSERT_EQ(driver_->ioctl(AMDKFD_IOC_RUNTIME_ENABLE, &runtime), 0);
  const int notifier = make_debug_fd();
  ASSERT_GE(notifier, 0);
  kfd_ioctl_dbg_trap_args enable{};
  enable.pid = static_cast<uint32_t>(getpid());
  enable.op = KFD_IOC_DBG_TRAP_ENABLE;
  enable.enable.dbg_fd = notifier;
  enable.enable.exception_mask = KFD_EC_MASK(EC_QUEUE_WAVE_MEMORY_VIOLATION);
  ASSERT_EQ(driver_->ioctl(AMDKFD_IOC_DBG_TRAP, &enable), 0);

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
  create.ctx_save_restore_address = kCwsrAddress;
  create.ctx_save_restore_size = kCwsrSize;
  ASSERT_EQ(driver_->ioctl(AMDKFD_IOC_CREATE_QUEUE, &create), 0);

  auto *cp = soc_->xcd(0)->command_processor();
  ASSERT_NE(cp, nullptr);
  ASSERT_FALSE(cp->compute_units().empty());
  auto *cu = cp->compute_units().front();
  uint32_t warmed = 0;
  ASSERT_EQ(cu->l1_scalar().load(allocation.va_addr, 1, &warmed, driver_->local_process_id()),
            rocjitsu::amdgpu::VmAccessOutcome::Complete);
  EXPECT_EQ(warmed, 0x3a3a3a3au);

  kfd_ioctl_unmap_memory_from_gpu_args unmap{};
  unmap.handle = allocation.handle;
  unmap.n_devices = 1;
  unmap.device_ids_array_ptr = reinterpret_cast<uint64_t>(&gpu_id);
  ASSERT_EQ(driver_->ioctl(AMDKFD_IOC_UNMAP_MEMORY_FROM_GPU, &unmap), 0);

  auto *wave = fault_a_wave_on_a_scalar_load(soc_, driver_, kKernelAddress, create.queue_id,
                                             nullptr, allocation.va_addr);
  ASSERT_NE(wave, nullptr);
  EXPECT_TRUE(wave->debug_halted());
  EXPECT_NE(wave->trapsts() & (1u << 28), 0u);
  EXPECT_EQ(wave->pc, kKernelAddress + 8);
  EXPECT_EQ(vm_read32(kCwsrAddress, driver_->local_process_id()), 0x100u);
  uint64_t notifications = 0;
  ASSERT_EQ(::read(notifier, &notifications, sizeof(notifications)),
            static_cast<ssize_t>(sizeof(notifications)));
  EXPECT_EQ(notifications, 1u);

  kfd_ioctl_free_memory_of_gpu_args free{};
  free.handle = allocation.handle;
  EXPECT_EQ(driver_->ioctl(AMDKFD_IOC_FREE_MEMORY_OF_GPU, &free), 0);
}

void KfdIoctlTest::check_rejected_memory_violation(bool private_atomic) {
  constexpr uint64_t kKernelAddress = 0x600000000ULL;
  constexpr uint64_t kCwsrAddress = 0x600100000ULL;
  constexpr uint64_t kExceptionStatusAddress = 0x600900000ULL;
  constexpr uint32_t kCwsrSize = 0x40000;
  constexpr uint32_t kTrapstsXnackError = 1u << 28;
  constexpr uint32_t kExceptionEventId = 83;
  const uint64_t exception = private_atomic ? KFD_EC_MASK(EC_QUEUE_WAVE_APERTURE_VIOLATION)
                                            : KFD_EC_MASK(EC_QUEUE_WAVE_MEMORY_VIOLATION);
  const uint32_t expected_cause = private_atomic ? (1u << 8) : kTrapstsXnackError;
  constexpr uint32_t cause_mask = (1u << 8) | kTrapstsXnackError;
  const auto arch = private_atomic ? rocjitsu::IsaFamily::Cdna5 : rocjitsu::IsaFamily::Cdna4;
  const uint32_t vgprs = private_atomic ? 16u : 4u;

  std::vector<uint8_t> code_page(4096);
  std::vector<uint8_t> cwsr(static_cast<size_t>(kCwsrSize) * soc_->num_xcds());
  std::array<uint8_t, 4096> exception_page{};
  auto process = driver_->find_process(driver_->local_process_id());
  ASSERT_NE(process, nullptr);
  process->map_pages(kKernelAddress, code_page.data(), code_page.size());
  process->map_pages(kCwsrAddress, cwsr.data(), cwsr.size());
  process->map_pages(kExceptionStatusAddress, exception_page.data(), exception_page.size());
  std::memcpy(cwsr.data() + 6 * sizeof(uint32_t), &kExceptionStatusAddress,
              sizeof(kExceptionStatusAddress));
  std::memcpy(cwsr.data() + 6 * sizeof(uint32_t) + sizeof(uint64_t), &kExceptionEventId,
              sizeof(kExceptionEventId));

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
  enable.enable.exception_mask = exception;
  ASSERT_EQ(driver_->ioctl(AMDKFD_IOC_DBG_TRAP, &enable), 0);

  alignas(rocjitsu::amdgpu::kAqlPacketBytes) std::array<uint8_t, 4096> ring{};
  uint64_t read_pointer = 0;
  uint64_t write_pointer = 0;
  kfd_ioctl_create_queue_args create{};
  create.gpu_id = private_atomic ? kCdna5GpuId : kGpuId;
  create.queue_type = KFD_IOC_QUEUE_TYPE_COMPUTE_AQL;
  create.ring_base_address = reinterpret_cast<uint64_t>(ring.data());
  create.ring_size = static_cast<uint32_t>(ring.size());
  create.read_pointer_address = reinterpret_cast<uint64_t>(&read_pointer);
  create.write_pointer_address = reinterpret_cast<uint64_t>(&write_pointer);
  alignas(4096) amd_queue_v2_t descriptor{};
  if (private_atomic) {
    const auto address = reinterpret_cast<uint64_t>(&descriptor);
    process->map_pages(address, &descriptor, sizeof(descriptor));
    create.read_pointer_address = address + offsetof(amd_queue_v2_t, read_dispatch_id);
    create.write_pointer_address = address + offsetof(amd_queue_v2_t, write_dispatch_id);
  }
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

  std::atomic<uint64_t> runtime_status = 0;
  driver_->set_interrupt_callback_for_testing([&](uint32_t process_id, uint32_t event_id) {
    if (event_id != kExceptionEventId) {
      return;
    }
    runtime_status.store(vm_read64(kExceptionStatusAddress, process_id), std::memory_order_release);
    (void)vm_write64(kExceptionStatusAddress, 0, process_id);
  });

  // The callback claims the stop while subscribed, then loses that claim only
  // after CWSR serialization. It must roll the debugger stop back and hand the
  // fatal exception to ROCr instead of continuing the faulting queue.
  driver_->set_debug_event_claim_mask_for_testing(0);
  rocjitsu::amdgpu::Wavefront *wave = nullptr;
  std::array<uint8_t, 4096> scratch_page{};
  if (private_atomic) {
    constexpr uint64_t scratch = 0x10000;
    process->map_pages(scratch, scratch_page.data(), scratch_page.size());
    constexpr std::array code{0xec10c07cu, 0x02100000u, 2u}; // flat_atomic_add_u64
    std::memcpy(code_page.data(), code.data(), sizeof(code));
    rocjitsu::amdgpu::ComputeUnitCore *cu = nullptr;
    soc_->for_each_cp([&](auto *cp) {
      if (!cu && !cp->compute_units().empty()) {
        cu = cp->compute_units().front();
      }
    });
    ASSERT_NE(cu, nullptr);
    wave = cu->dispatch_wf(0, kKernelAddress, 16, vgprs, 32);
    ASSERT_NE(wave, nullptr);
    wave->set_process_id(driver_->local_process_id());
    wave->set_queue_id(create.queue_id);
    wave->set_dispatch_id(7);
    wave->set_scratch_base(scratch);
    wave->set_scratch_lane_size(64);
    wave->set_exec(1);
    const auto base = wave->vgpr_alloc().base;
    cu->write_vgpr(base + 2, 0, scratch);
    cu->write_vgpr(base + 3, 0, 1u << 20); // The gfx1250 scratch aperture begins at 1 << 52.
    cu->step();
    ASSERT_TRUE(wave->memory_trap_pending());
    cu->step();
  } else {
    wave = fault_a_wave_on_a_scalar_load(soc_, driver_, kKernelAddress, create.queue_id);
  }
  ASSERT_NE(wave, nullptr);
  EXPECT_EQ(runtime_status.load(std::memory_order_acquire), exception);
  EXPECT_TRUE(wave->debug_suspended());
  EXPECT_TRUE(wave->fatal_exception_pending());
  EXPECT_EQ(wave->trapsts() & cause_mask, expected_cause);
  EXPECT_FALSE(wave->fatal_exception_cwsr_valid());
  soc_->for_each_cp([&](rocjitsu::amdgpu::CommandProcessor *cp) {
    EXPECT_TRUE(
        cp->queue_exception_suspended_for_test(create.queue_id, driver_->local_process_id()));
  });
  uint64_t notifications = 0;
  EXPECT_EQ(::read(notifier, &notifications, sizeof(notifications)), -1);
  EXPECT_EQ(errno, EAGAIN);

  kfd_ioctl_dbg_trap_args exceptions{};
  exceptions.pid = static_cast<uint32_t>(getpid());
  exceptions.op = KFD_IOC_DBG_TRAP_SET_EXCEPTIONS_ENABLED;
  exceptions.set_exceptions_enabled.exception_mask = exception;
  ASSERT_EQ(driver_->ioctl(AMDKFD_IOC_DBG_TRAP, &exceptions), 0);
  ASSERT_EQ(::read(notifier, &notifications, sizeof(notifications)),
            static_cast<ssize_t>(sizeof(notifications)))
      << strerror(errno);
  EXPECT_EQ(notifications, 1u);

  kfd_ioctl_dbg_trap_args query{};
  query.pid = static_cast<uint32_t>(getpid());
  query.op = KFD_IOC_DBG_TRAP_QUERY_DEBUG_EVENT;
  query.query_debug_event.exception_mask = exception;
  ASSERT_EQ(driver_->ioctl(AMDKFD_IOC_DBG_TRAP, &query), 0);
  EXPECT_EQ(query.query_debug_event.queue_id, create.queue_id);
  EXPECT_EQ(query.query_debug_event.exception_mask, exception);

  uint32_t queue_id = create.queue_id;
  kfd_ioctl_dbg_trap_args control{};
  control.pid = static_cast<uint32_t>(getpid());
  control.op = KFD_IOC_DBG_TRAP_SUSPEND_QUEUES;
  control.suspend_queues.queue_array_ptr = reinterpret_cast<uint64_t>(&queue_id);
  control.suspend_queues.num_queues = 1;
  control.suspend_queues.exception_mask = exception;
  ASSERT_EQ(driver_->ioctl(AMDKFD_IOC_DBG_TRAP, &control), 1);
  EXPECT_TRUE(wave->fatal_exception_cwsr_valid());
  std::vector<rocjitsu::kmd::CwsrWaveState> states(1);
  states.front().num_sgprs = 16;
  states.front().num_vgprs = vgprs;
  ASSERT_TRUE(rocjitsu::kmd::deserialize_queue_cwsr(
      kCwsrAddress, kCwsrSize, states,
      [&](uint64_t address) { return vm_read32(address, driver_->local_process_id()); }, arch));
  EXPECT_EQ(states.front().pc, wave->pc);
  if (private_atomic) {
    EXPECT_EQ(states.front().excp_flag_priv & ((1u << 4) | (1u << 12)), 1u << 4);
  } else {
    EXPECT_EQ(states.front().trapsts & cause_mask, expected_cause);
  }
  EXPECT_FALSE(states.front().wave_stopped);

  // A saved runtime-fatal image belongs to one debugger session. Teardown
  // invalidates it so a newly attached debugger republishes the live wave
  // rather than inheriting edits left in the previous session's buffer.
  const uint64_t stale_session_pc = states.front().pc + 8 * sizeof(uint32_t);
  states.front().pc = stale_session_pc;
  ASSERT_TRUE(rocjitsu::kmd::serialize_queue_cwsr(
                  kCwsrAddress, kCwsrSize, states,
                  [&](uint64_t address, uint32_t value) {
                    (void)vm_write32(address, value, driver_->local_process_id());
                  },
                  arch)
                  .ok);
  kfd_ioctl_dbg_trap_args disable{};
  disable.pid = static_cast<uint32_t>(getpid());
  disable.op = KFD_IOC_DBG_TRAP_DISABLE;
  ASSERT_EQ(driver_->ioctl(AMDKFD_IOC_DBG_TRAP, &disable), 0);
  EXPECT_FALSE(wave->fatal_exception_cwsr_valid());

  kfd_ioctl_dbg_trap_args reenable{};
  reenable.pid = static_cast<uint32_t>(getpid());
  reenable.op = KFD_IOC_DBG_TRAP_ENABLE;
  reenable.enable.dbg_fd = notifier;
  reenable.enable.exception_mask = exception;
  ASSERT_EQ(driver_->ioctl(AMDKFD_IOC_DBG_TRAP, &reenable), 0);
  queue_id = create.queue_id;
  control.op = KFD_IOC_DBG_TRAP_SUSPEND_QUEUES;
  control.suspend_queues.queue_array_ptr = reinterpret_cast<uint64_t>(&queue_id);
  control.suspend_queues.num_queues = 1;
  control.suspend_queues.exception_mask = 0;
  ASSERT_EQ(driver_->ioctl(AMDKFD_IOC_DBG_TRAP, &control), 1);
  EXPECT_TRUE(wave->fatal_exception_cwsr_valid());
  std::vector<rocjitsu::kmd::CwsrWaveState> reattached_states(1);
  reattached_states.front().num_sgprs = 16;
  reattached_states.front().num_vgprs = vgprs;
  ASSERT_TRUE(rocjitsu::kmd::deserialize_queue_cwsr(
      kCwsrAddress, kCwsrSize, reattached_states,
      [&](uint64_t address) { return vm_read32(address, driver_->local_process_id()); }, arch));
  EXPECT_EQ(reattached_states.front().pc, wave->pc);
  EXPECT_NE(reattached_states.front().pc, stale_session_pc);
}

TEST_F(KfdIoctlTest, DbgTrapRejectedMemoryViolationFallsBackToRuntime) {
  check_rejected_memory_violation(false);
}

// An atomic rejected by its pre-RMW check must still raise the memory-exception
// event a load raises. Halting the queue without it leaves the runtime waiting
// on a dispatch that never completes.
TEST_F(KfdIoctlTest, UnmappedGlobalAtomicRaisesMemoryExceptionEvent) {
  constexpr uint64_t kKernelAddress = 0x600000000ULL;
  constexpr uint64_t kUnmapped = 0x700000040ULL;
  constexpr std::array<uint32_t, 3> kCode{0xdd098000u,
                                          0x007f0102u,  // global_atomic_add v0, v[2:3], v1, off sc0
                                          0xbf810000u}; // s_endpgm
  std::vector<uint8_t> code_page(4096);
  std::memcpy(code_page.data(), kCode.data(), sizeof(kCode));
  auto process = driver_->find_process(driver_->local_process_id());
  ASSERT_NE(process, nullptr);
  process->map_pages(kKernelAddress, code_page.data(), code_page.size());

  kfd_ioctl_create_event_args event{};
  event.event_type = KFD_IOC_EVENT_MEMORY;
  ASSERT_EQ(driver_->ioctl(AMDKFD_IOC_CREATE_EVENT, &event), 0);

  rocjitsu::amdgpu::ComputeUnitCore *cu = nullptr;
  soc_->for_each_cp([&](rocjitsu::amdgpu::CommandProcessor *cp) {
    if (cu == nullptr && !cp->compute_units().empty())
      cu = cp->compute_units().front();
  });
  ASSERT_NE(cu, nullptr);
  auto *wave = cu->dispatch_wf(/*wg_id=*/0, kKernelAddress, /*sgprs=*/16, /*vgprs=*/4);
  ASSERT_NE(wave, nullptr);
  wave->set_process_id(driver_->local_process_id());
  wave->set_dispatch_id(7);
  wave->set_exec(1);
  const auto base = wave->vgpr_alloc().base;
  cu->write_vgpr(base + 1, 0, 1u);
  cu->write_vgpr(base + 2, 0, static_cast<uint32_t>(kUnmapped));
  cu->write_vgpr(base + 3, 0, static_cast<uint32_t>(kUnmapped >> 32));
  cu->step();

  kfd_event_data fault{};
  fault.event_id = event.event_id;
  kfd_ioctl_wait_events_args wait{};
  wait.events_ptr = reinterpret_cast<uint64_t>(&fault);
  wait.num_events = 1;
  wait.wait_for_all = 1;
  wait.timeout = 0;
  ASSERT_EQ(driver_->ioctl(AMDKFD_IOC_WAIT_EVENTS, &wait), 0);
  EXPECT_EQ(wait.wait_result, KFD_IOC_WAIT_RESULT_COMPLETE);
  EXPECT_EQ(fault.memory_exception_data.va, kUnmapped);
}

TEST_F(KfdIoctlCdna5Test, RejectedPrivateAtomicApertureViolationPreservesCwsrCause) {
  check_rejected_memory_violation(true);
}

TEST_F(KfdIoctlTest, FailedDirectFatalDeliveryRemainsStoppedAcrossDetach) {
  constexpr uint64_t kKernelAddress = 0x600000000ULL;
  constexpr uint64_t kCwsrAddress = 0x600100000ULL;
  constexpr uint32_t kCwsrSize = 0x40000;
  constexpr uint64_t kMemoryViolation = KFD_EC_MASK(EC_QUEUE_WAVE_MEMORY_VIOLATION);

  std::vector<uint8_t> code_page(4096);
  std::vector<uint8_t> cwsr(static_cast<size_t>(kCwsrSize) * soc_->num_xcds());
  auto process = driver_->find_process(driver_->local_process_id());
  ASSERT_NE(process, nullptr);
  process->map_pages(kKernelAddress, code_page.data(), code_page.size());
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
  create.ctx_save_restore_address = kCwsrAddress;
  create.ctx_save_restore_size = kCwsrSize;
  // Keep the ROCr exception-status target zero so deferred delivery fails.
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

  std::promise<void> runtime_failure_pending;
  auto runtime_failure_pending_future = runtime_failure_pending.get_future();
  std::promise<void> release_runtime_failure;
  auto release_runtime_failure_future = release_runtime_failure.get_future().share();
  std::atomic<bool> result_announced = false;
  std::atomic<bool> result_timed_out = false;
  driver_->set_runtime_exception_result_hook_for_testing([&](bool delivered) {
    if (delivered || result_announced.exchange(true, std::memory_order_acq_rel)) {
      return;
    }
    runtime_failure_pending.set_value();
    if (release_runtime_failure_future.wait_for(std::chrono::seconds(1)) !=
        std::future_status::ready) {
      result_timed_out.store(true, std::memory_order_release);
    }
  });
  auto fault = std::async(std::launch::async, [&] {
    return fault_a_wave_on_a_scalar_load(soc_, driver_, kKernelAddress, create.queue_id);
  });
  if (runtime_failure_pending_future.wait_for(std::chrono::seconds(1)) !=
      std::future_status::ready) {
    release_runtime_failure.set_value();
    fault.wait();
    driver_->set_runtime_exception_result_hook_for_testing({});
    FAIL() << "failed runtime delivery did not reach ownership resolution";
  }

  // The mask transition cannot consume the event while ROCr owns its pending
  // decision, but rejection must hand it to the now-subscribed debugger.
  kfd_ioctl_dbg_trap_args exceptions{};
  exceptions.pid = static_cast<uint32_t>(getpid());
  exceptions.op = KFD_IOC_DBG_TRAP_SET_EXCEPTIONS_ENABLED;
  exceptions.set_exceptions_enabled.exception_mask = kMemoryViolation;
  ASSERT_EQ(driver_->ioctl(AMDKFD_IOC_DBG_TRAP, &exceptions), 0);
  uint64_t notifications = 0;
  EXPECT_EQ(::read(notifier, &notifications, sizeof(notifications)), -1);
  EXPECT_EQ(errno, EAGAIN);
  kfd_ioctl_dbg_trap_args query{};
  query.pid = static_cast<uint32_t>(getpid());
  query.op = KFD_IOC_DBG_TRAP_QUERY_DEBUG_EVENT;
  query.query_debug_event.exception_mask = kMemoryViolation;
  EXPECT_EQ(driver_->ioctl(AMDKFD_IOC_DBG_TRAP, &query), -EAGAIN);

  driver_->set_debug_notifier_dup_error_for_testing(EMFILE);
  release_runtime_failure.set_value();
  ASSERT_EQ(fault.wait_for(std::chrono::seconds(2)), std::future_status::ready);
  auto *wave = fault.get();
  driver_->set_runtime_exception_result_hook_for_testing({});
  ASSERT_NE(wave, nullptr);
  EXPECT_FALSE(result_timed_out.load(std::memory_order_acquire));
  EXPECT_EQ(::read(notifier, &notifications, sizeof(notifications)), -1);
  EXPECT_EQ(errno, EAGAIN);

  // A failed duplicate has no ioctl caller to receive its errno. The reaper
  // keeps the wakeup obligation live and retries as soon as the descriptor is
  // available again.
  driver_->set_debug_notifier_dup_error_for_testing(std::nullopt);
  pollfd retry_poll{notifier, POLLIN, 0};
  ASSERT_EQ(::poll(&retry_poll, 1, 1000), 1);
  ASSERT_EQ(::read(notifier, &notifications, sizeof(notifications)),
            static_cast<ssize_t>(sizeof(notifications)));
  EXPECT_EQ(notifications, 1u);
  EXPECT_EQ(wave->pc, kKernelAddress + 2 * sizeof(uint32_t));
  EXPECT_TRUE(wave->debug_suspended());
  EXPECT_TRUE(wave->fatal_exception_pending());
  EXPECT_EQ(wave->trap_runtime_exception_status() & kMemoryViolation, 0u);

  // The first wake established the asynchronous retry. Disable and re-enable
  // the mask without querying so the same retained fatal event drives a
  // session-generation race below.
  exceptions.set_exceptions_enabled.exception_mask = 0;
  ASSERT_EQ(driver_->ioctl(AMDKFD_IOC_DBG_TRAP, &exceptions), 0);

  std::promise<void> notification_in_flight;
  auto notification_in_flight_future = notification_in_flight.get_future();
  std::promise<void> release_notification;
  auto release_notification_future = release_notification.get_future().share();
  std::promise<void> notification_released;
  auto notification_released_future = notification_released.get_future();
  std::atomic<bool> notification_announced = false;
  std::atomic<bool> notification_timed_out = false;
  driver_->set_debug_notification_result_hook_for_testing([&](bool delivered) {
    if (!delivered || notification_announced.exchange(true, std::memory_order_acq_rel)) {
      return;
    }
    notification_in_flight.set_value();
    if (release_notification_future.wait_for(std::chrono::seconds(1)) !=
        std::future_status::ready) {
      notification_timed_out.store(true, std::memory_order_release);
    }
    notification_released.set_value();
  });

  exceptions.set_exceptions_enabled.exception_mask = kMemoryViolation;
  auto notification_commit = std::async(
      std::launch::async, [&] { return driver_->ioctl(AMDKFD_IOC_DBG_TRAP, &exceptions); });
  ASSERT_EQ(notification_in_flight_future.wait_for(std::chrono::seconds(1)),
            std::future_status::ready);
  ASSERT_EQ(::read(notifier, &notifications, sizeof(notifications)),
            static_cast<ssize_t>(sizeof(notifications)));
  EXPECT_EQ(notifications, 1u);

  // Replace session A's generation while its successful notification is still
  // committing. Session B must be woken before QUERY; A's stale completion
  // must not consume B's notification obligation. The test seam bypasses the
  // self-debug ioctl mutex so it can exercise the asynchronous KFD handoff.
  const int replacement_notifier = eventfd(0, EFD_CLOEXEC | EFD_NONBLOCK);
  ASSERT_GE(replacement_notifier, 0);
  debug_fds_.push_back(replacement_notifier);
  ASSERT_EQ(
      driver_->replace_debug_session_for_testing(getpid(), replacement_notifier, kMemoryViolation),
      0);
  ASSERT_EQ(::read(replacement_notifier, &notifications, sizeof(notifications)),
            static_cast<ssize_t>(sizeof(notifications)));
  EXPECT_EQ(notifications, 1u);

  release_notification.set_value();
  ASSERT_EQ(notification_released_future.wait_for(std::chrono::seconds(1)),
            std::future_status::ready);
  EXPECT_EQ(notification_commit.get(), 0);
  driver_->set_debug_notification_result_hook_for_testing({});
  EXPECT_FALSE(notification_timed_out.load(std::memory_order_acquire));

  query.query_debug_event.exception_mask = kMemoryViolation;
  ASSERT_EQ(driver_->ioctl(AMDKFD_IOC_DBG_TRAP, &query), 0);
  EXPECT_EQ(query.query_debug_event.queue_id, create.queue_id);
  EXPECT_EQ(query.query_debug_event.exception_mask, kMemoryViolation);

  // Query acknowledges this session's notification but does not resolve the
  // fatal stop. Detach and attach once more: the next session must rediscover
  // the retained runtime ownership and can then suspend/resume it cleanly.
  kfd_ioctl_dbg_trap_args disable{};
  disable.pid = static_cast<uint32_t>(getpid());
  disable.op = KFD_IOC_DBG_TRAP_DISABLE;
  ASSERT_EQ(driver_->ioctl(AMDKFD_IOC_DBG_TRAP, &disable), 0);
  const int final_notifier = eventfd(0, EFD_CLOEXEC | EFD_NONBLOCK);
  ASSERT_GE(final_notifier, 0);
  debug_fds_.push_back(final_notifier);
  enable.enable.dbg_fd = final_notifier;
  enable.enable.exception_mask = kMemoryViolation;
  ASSERT_EQ(driver_->ioctl(AMDKFD_IOC_DBG_TRAP, &enable), 0);
  ASSERT_EQ(::read(final_notifier, &notifications, sizeof(notifications)),
            static_cast<ssize_t>(sizeof(notifications)));
  query.query_debug_event.exception_mask = kMemoryViolation;
  ASSERT_EQ(driver_->ioctl(AMDKFD_IOC_DBG_TRAP, &query), 0);

  const uint64_t stopped_pc = wave->pc;
  rocjitsu::amdgpu::ComputeUnitCore *owner = nullptr;
  soc_->for_each_cp([&](rocjitsu::amdgpu::CommandProcessor *cp) {
    for (auto *cu : cp->compute_units()) {
      if (owner == nullptr) {
        for (uint32_t slot = 0; slot < cu->num_wf_slots(); ++slot) {
          if (cu->wf(slot) == wave) {
            owner = cu;
          }
        }
      }
    }
  });
  ASSERT_NE(owner, nullptr);
  owner->step();
  EXPECT_EQ(wave->pc, stopped_pc);

  uint32_t queue_id = create.queue_id;
  kfd_ioctl_dbg_trap_args control{};
  control.pid = static_cast<uint32_t>(getpid());
  control.op = KFD_IOC_DBG_TRAP_SUSPEND_QUEUES;
  control.suspend_queues.queue_array_ptr = reinterpret_cast<uint64_t>(&queue_id);
  control.suspend_queues.num_queues = 1;
  control.suspend_queues.exception_mask = kMemoryViolation;
  ASSERT_EQ(driver_->ioctl(AMDKFD_IOC_DBG_TRAP, &control), 1);
  EXPECT_TRUE(wave->fatal_exception_cwsr_valid());

  queue_id = create.queue_id;
  control.op = KFD_IOC_DBG_TRAP_RESUME_QUEUES;
  control.resume_queues.queue_array_ptr = reinterpret_cast<uint64_t>(&queue_id);
  control.resume_queues.num_queues = 1;
  ASSERT_EQ(driver_->ioctl(AMDKFD_IOC_DBG_TRAP, &control), 1);
  EXPECT_FALSE(wave->fatal_exception_pending());
  EXPECT_FALSE(wave->debug_suspended());
}

// The arch gate cannot be the only check: on a modelled part serialization can
// still fail, and the wave is already stopped by then because the serializer
// selects waves by debug_stopped(). An area too small for the queue's waves is
// the reachable case -- ROCr sizes it from the largest dispatch it expects, and
// nothing validates it at CREATE_QUEUE. The stop has to come back off the wave.
TEST_F(KfdIoctlTest, DbgTrapUnpublishableStopRollsBackInsteadOfStrandingTheWave) {
  constexpr uint64_t kKernelAddress = 0x600000000ULL;
  constexpr uint64_t kCwsrAddress = 0x600100000ULL;
  // Enough to map, nowhere near enough for a 16-SGPR, 4-VGPR wave plus header,
  // control stack and LDS.
  constexpr uint32_t kCwsrSize = 0x100;
  constexpr uint32_t kTrapstsXnackError = 1u << 28;

  std::vector<uint8_t> code_page(4096);
  std::vector<uint8_t> cwsr(4096);
  auto process = driver_->find_process(driver_->local_process_id());
  ASSERT_NE(process, nullptr);
  process->map_pages(kKernelAddress, code_page.data(), code_page.size());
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
  enable.enable.exception_mask = KFD_EC_MASK(EC_QUEUE_WAVE_MEMORY_VIOLATION);
  ASSERT_EQ(driver_->ioctl(AMDKFD_IOC_DBG_TRAP, &enable), 0);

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
  create.ctx_save_restore_address = kCwsrAddress;
  create.ctx_save_restore_size = kCwsrSize;
  ASSERT_EQ(driver_->ioctl(AMDKFD_IOC_CREATE_QUEUE, &create), 0);

  auto *wave = fault_a_wave_on_a_scalar_load(soc_, driver_, kKernelAddress, create.queue_id);
  ASSERT_NE(wave, nullptr);

  // Every field the callback set on the way to the failed publication is back
  // where it was, so the wave keeps running exactly as it would with nobody
  // debugging it. Leaving debug_halted set would park it with no record for a
  // debugger to resume from; leaving TRAPSTS.XNACK_ERROR behind would make the
  // next stop report a memory violation that never happened.
  EXPECT_FALSE(wave->debug_halted());
  EXPECT_FALSE(wave->is_halted());
  EXPECT_EQ(wave->trapsts() & kTrapstsXnackError, 0u);
  EXPECT_EQ(wave->pc, kKernelAddress + 8);

  uint64_t notifications = 0;
  EXPECT_EQ(::read(notifier, &notifications, sizeof(notifications)), -1);
  EXPECT_EQ(errno, EAGAIN);
}

// A debugged gfx950 queue whose waves stop on a fault or watchpoint, for tests
// of when and under which locks those stops reach the debugger.
class KfdDebugStopTest : public KfdIoctlTest {
protected:
  static constexpr uint64_t kKernel = 0x600000000ULL;
  static constexpr uint64_t kCwsr = 0x600100000ULL;
  static constexpr uint64_t kData = 0x600900000ULL;
  static constexpr uint32_t kCwsrSize = 0x40000;
  static constexpr uint64_t kQueueMemViol = KFD_EC_MASK(EC_QUEUE_WAVE_MEMORY_VIOLATION);
  static constexpr uint64_t kQueueTrap = KFD_EC_MASK(EC_QUEUE_WAVE_TRAP);

  void SetUp() override {
    KfdIoctlTest::SetUp();
    if (HasFatalFailure()) {
      return;
    }
    process_ = driver_->find_process(driver_->local_process_id());
    ASSERT_NE(process_, nullptr);
    cwsr_.resize(static_cast<size_t>(kCwsrSize) * soc_->num_xcds());
    process_->map_pages(kKernel, code_.data(), code_.size());
    process_->map_pages(kCwsr, cwsr_.data(), cwsr_.size());
    process_->map_pages(kData, data_.data(), data_.size());
    kfd_ioctl_runtime_enable_args runtime{};
    runtime.mode_mask = KFD_RUNTIME_ENABLE_MODE_ENABLE_MASK;
    ASSERT_EQ(driver_->ioctl(AMDKFD_IOC_RUNTIME_ENABLE, &runtime), 0);
  }

  void TearDown() override {
    if (driver_) {
      driver_->set_debug_notification_result_hook_for_testing({});
      driver_->set_debug_stop_publication_hook_for_testing({});
      driver_->set_cwsr_publication_wait_hook_for_testing({});
      driver_->set_debug_notification_write_hook_for_testing({});
      driver_->set_runtime_exception_result_hook_for_testing({});
      driver_->set_interrupt_callback_for_testing(nullptr);
    }
    KfdIoctlTest::TearDown();
  }

  void enable_debugger(uint64_t exception_mask) {
    notifier_ = make_debug_fd();
    ASSERT_GE(notifier_, 0);
    kfd_ioctl_dbg_trap_args enable{};
    enable.pid = static_cast<uint32_t>(getpid());
    enable.op = KFD_IOC_DBG_TRAP_ENABLE;
    enable.enable.dbg_fd = notifier_;
    enable.enable.exception_mask = exception_mask;
    ASSERT_EQ(driver_->ioctl(AMDKFD_IOC_DBG_TRAP, &enable), 0);
  }

  void create_queue() {
    create_.gpu_id = kGpuId;
    create_.queue_type = KFD_IOC_QUEUE_TYPE_COMPUTE_AQL;
    create_.queue_percentage = 100;
    create_.ring_base_address = reinterpret_cast<uint64_t>(ring_.data());
    create_.ring_size = static_cast<uint32_t>(ring_.size());
    create_.read_pointer_address = reinterpret_cast<uint64_t>(&read_pointer_);
    create_.write_pointer_address = reinterpret_cast<uint64_t>(&write_pointer_);
    create_.ctx_save_restore_address = kCwsr;
    create_.ctx_save_restore_size = kCwsrSize;
    ASSERT_EQ(driver_->ioctl(AMDKFD_IOC_CREATE_QUEUE, &create_), 0);
  }

  void watch(uint64_t address) {
    kfd_ioctl_dbg_trap_args watch{};
    watch.pid = static_cast<uint32_t>(getpid());
    watch.op = KFD_IOC_DBG_TRAP_SET_NODE_ADDRESS_WATCH;
    watch.set_node_address_watch.gpu_id = kGpuId;
    watch.set_node_address_watch.address = address;
    watch.set_node_address_watch.mask = ~0xFFu;
    watch.set_node_address_watch.mode = KFD_DBG_TRAP_ADDRESS_WATCH_MODE_ALL;
    ASSERT_EQ(driver_->ioctl(AMDKFD_IOC_DBG_TRAP, &watch), 0);
  }

  uint64_t read_notifications() {
    pollfd ready{notifier_, POLLIN, 0};
    if (::poll(&ready, 1, 1000) != 1) {
      return 0;
    }
    uint64_t count = 0;
    EXPECT_EQ(::read(notifier_, &count, sizeof(count)), static_cast<ssize_t>(sizeof(count)));
    return count;
  }

  /// Take the queue's EC_QUEUE_NEW, as a debugger does on its queue-new event.
  /// Until then SUSPEND_QUEUES reports the queue invalid and skips it.
  void acknowledge_new_queue() {
    kfd_queue_snapshot_entry entry{};
    kfd_ioctl_dbg_trap_args snapshot{};
    snapshot.pid = static_cast<uint32_t>(getpid());
    snapshot.op = KFD_IOC_DBG_TRAP_GET_QUEUE_SNAPSHOT;
    snapshot.queue_snapshot.exception_mask = KFD_EC_MASK(EC_QUEUE_NEW);
    snapshot.queue_snapshot.snapshot_buf_ptr = reinterpret_cast<uint64_t>(&entry);
    snapshot.queue_snapshot.num_queues = 1;
    snapshot.queue_snapshot.entry_size = sizeof(entry);
    ASSERT_EQ(driver_->ioctl(AMDKFD_IOC_DBG_TRAP, &snapshot), 0);
  }

  /// SUSPEND_QUEUES or RESUME_QUEUES on the fixture's queue, as the debugger.
  int control_queue(uint32_t op) {
    uint32_t queue_id = create_.queue_id;
    kfd_ioctl_dbg_trap_args control{};
    control.pid = static_cast<uint32_t>(getpid());
    control.op = op;
    if (op == KFD_IOC_DBG_TRAP_SUSPEND_QUEUES) {
      control.suspend_queues.queue_array_ptr = reinterpret_cast<uint64_t>(&queue_id);
      control.suspend_queues.num_queues = 1;
    } else {
      control.resume_queues.queue_array_ptr = reinterpret_cast<uint64_t>(&queue_id);
      control.resume_queues.num_queues = 1;
    }
    const int result = driver_->ioctl(AMDKFD_IOC_DBG_TRAP, &control);
    constexpr uint32_t kQueueStatus =
        (uint32_t{1} << KFD_DBG_QUEUE_ERROR_BIT) | (uint32_t{1} << KFD_DBG_QUEUE_INVALID_BIT);
    EXPECT_EQ(queue_id & kQueueStatus, 0u) << "the queue was refused, op " << op;
    return result;
  }

  /// The waves of @p cu a debugger holds stopped, in slot order.
  std::vector<rocjitsu::amdgpu::Wavefront *>
  debug_stopped_waves(rocjitsu::amdgpu::ComputeUnitCore *cu) const {
    std::vector<rocjitsu::amdgpu::Wavefront *> waves;
    cu->with_wave_state_locked([&] {
      for (uint32_t slot = 0; slot < cu->num_wf_slots(); ++slot) {
        if (auto *wave = cu->wf(slot); wave && wave->debug_stopped()) {
          waves.push_back(wave);
        }
      }
    });
    return waves;
  }

  /// Edit the saved state of @p waves in the first CWSR area, as a debugger
  /// does through the inferior's memory. The fault helper puts them in one
  /// workgroup with one register geometry, so record order does not matter.
  void edit_saved_waves(const std::vector<rocjitsu::amdgpu::Wavefront *> &waves,
                        const std::function<void(rocjitsu::kmd::CwsrWaveState &)> &edit) {
    const uint32_t pid = driver_->local_process_id();
    std::vector<rocjitsu::kmd::CwsrWaveState> states(waves.size());
    for (size_t i = 0; i < states.size(); ++i) {
      states[i].num_sgprs = waves[i]->num_sgprs();
      states[i].num_vgprs = waves[i]->num_vgprs();
      states[i].is_first_in_group = i == 0;
      states[i].is_last_in_group = i + 1 == states.size();
    }
    const auto read32 = [&](uint64_t address) { return vm_read32(address, pid); };
    const auto write32 = [&](uint64_t address, uint32_t value) {
      (void)vm_write32(address, value, pid);
    };
    ASSERT_TRUE(
        rocjitsu::kmd::deserialize_queue_cwsr(kCwsr, kCwsrSize, states, read32, soc_->arch()));
    for (auto &state : states) {
      edit(state);
    }
    // The runtime-owned debug fields follow the four wave-state header words.
    const rocjitsu::kmd::CwsrDebugRegion debug_region{read32(kCwsr + 16), read32(kCwsr + 20)};
    ASSERT_TRUE(rocjitsu::kmd::serialize_queue_cwsr(kCwsr, kCwsrSize, states, write32, soc_->arch(),
                                                    /*control_stack_capacity=*/0, debug_region)
                    .ok);
  }

  std::vector<rocjitsu::amdgpu::ComputeUnitCore *> all_cus() const {
    std::vector<rocjitsu::amdgpu::ComputeUnitCore *> cus;
    soc_->for_each_cp([&](rocjitsu::amdgpu::CommandProcessor *cp) {
      cus.insert(cus.end(), cp->compute_units().begin(), cp->compute_units().end());
    });
    return cus;
  }

  /// Step a wave to its stop on @p cu while checking, from inside the stop's
  /// publication, that a peer thread can take every CU's wave-state lock.
  /// Publication serializes the queue through all of them, so a CU still
  /// holding its own lock there deadlocks against a peer CU doing the same.
  /// The probe outlives the hook: a regression fails after the timeout instead
  /// of hanging, because the step returns and drops the lock it leaked.
  void expect_published_without_wave_state_locks(
      const std::function<rocjitsu::amdgpu::Wavefront *()> &stop_a_wave) {
    const auto cus = all_cus();
    const uint32_t pid = driver_->local_process_id();
    const auto stepping_thread = std::this_thread::get_id();
    std::future<void> probe;
    std::atomic<bool> published = false;
    std::atomic<bool> unlocked = false;
    // The session reaper also retries notifications through this hook; only
    // the publication on the stepping thread is under test.
    driver_->set_debug_notification_result_hook_for_testing([&](bool delivered) {
      if (!delivered || std::this_thread::get_id() != stepping_thread || published.exchange(true)) {
        return;
      }
      probe = std::async(std::launch::async, [&] {
        for (auto *cu : cus) {
          (void)cu->has_active_wfs_for_process(pid);
        }
      });
      unlocked = probe.wait_for(std::chrono::seconds(5)) == std::future_status::ready;
    });
    auto *wave = stop_a_wave();
    driver_->set_debug_notification_result_hook_for_testing({});
    ASSERT_NE(wave, nullptr);
    ASSERT_TRUE(published.load()) << "the stop never reached the debugger";
    probe.wait();
    EXPECT_TRUE(unlocked.load()) << "debugger publication ran under a CU wave-state lock";
    EXPECT_TRUE(wave->debug_stopped());
    EXPECT_GE(read_notifications(), 1u);
  }

  std::shared_ptr<rocjitsu::KfdProcess> process_;
  alignas(4096) std::array<uint8_t, 4096> code_{};
  alignas(4096) std::array<uint8_t, 4096> data_{};
  std::vector<uint8_t> cwsr_;
  alignas(rocjitsu::amdgpu::kAqlPacketBytes) std::array<uint8_t, 4096> ring_{};
  uint64_t read_pointer_ = 0;
  uint64_t write_pointer_ = 0;
  kfd_ioctl_create_queue_args create_{};
  int notifier_ = -1;
};

TEST_F(KfdDebugStopTest, MemoryViolationStopIsPublishedAfterTheWaveStateLockDrops) {
  ASSERT_NO_FATAL_FAILURE(enable_debugger(kQueueMemViol));
  ASSERT_NO_FATAL_FAILURE(create_queue());
  expect_published_without_wave_state_locks([&] {
    return fault_a_wave_on_a_scalar_load(soc_, driver_, kKernel, create_.queue_id,
                                         all_cus().front());
  });
}

TEST_F(KfdDebugStopTest, WatchpointStopIsPublishedAfterTheWaveStateLockDrops) {
  ASSERT_NO_FATAL_FAILURE(enable_debugger(kQueueTrap));
  ASSERT_NO_FATAL_FAILURE(create_queue());
  ASSERT_NO_FATAL_FAILURE(watch(kData));
  expect_published_without_wave_state_locks([&] {
    // A mapped load, so the access completes and only the watchpoint stops it.
    return fault_a_wave_on_a_scalar_load(soc_, driver_, kKernel, create_.queue_id,
                                         all_cus().front(), kData);
  });
}

// A stop is claimed under the wave-state lock and published after it drops.
// If no debugger takes it, the rollback must touch only the wave that claimed
// it: queue teardown can hand the slot to another wave in between.
TEST_F(KfdDebugStopTest, RejectedStopDoesNotRollBackAReclaimedSlot) {
  ASSERT_NO_FATAL_FAILURE(enable_debugger(kQueueMemViol));
  ASSERT_NO_FATAL_FAILURE(create_queue());
  auto *cu = all_cus().front();
  rocjitsu::amdgpu::Wavefront *claimed = nullptr;
  constexpr uint32_t kOtherQueue = 77;
  // Runs after the claim drops the lock and before the stop is published.
  cu->set_notification_flush_hook_for_testing([&] {
    cu->with_wave_state_locked([&] {
      for (uint32_t slot = 0; slot < cu->num_wf_slots(); ++slot) {
        if (auto *wave = cu->wf(slot); wave && wave->debug_stopped()) {
          claimed = wave;
          wave->set_queue_id(kOtherQueue);
        }
      }
    });
    driver_->set_debug_event_claim_mask_for_testing(0);
  });
  auto *wave = fault_a_wave_on_a_scalar_load(soc_, driver_, kKernel, create_.queue_id, cu);
  ASSERT_NE(wave, nullptr);
  ASSERT_EQ(claimed, wave);
  EXPECT_EQ(read_notifications(), 0u) << "the stop was published, so nothing was rolled back";
  // The rejection found another queue in the slot and left that wave alone.
  EXPECT_TRUE(wave->debug_stopped());
  EXPECT_FALSE(wave->fatal_exception_pending());
  std::lock_guard lock(process_->alloc_mutex_);
  EXPECT_EQ(process_->queue_snapshot_map_.at(create_.queue_id).runtime_exception_pending_status,
            0u);
}

// The deadlock rocr-debug-agent hit: waves on two CUs of one debugged queue
// stop at once. The main thread holds CU1's lock, as CU1's worker does while
// stepping, and stops its own wave there only once CU0's worker has claimed
// its stop. Publishing while still holding the claiming CU's lock made each
// CU wait for the other's. The alarm turns a regression into a failure.
TEST_F(KfdDebugStopTest, ConcurrentMemoryViolationStopsOnTwoCusDoNotDeadlock) {
  GTEST_FLAG_SET(death_test_style, "threadsafe");
  ASSERT_EXIT(
      {
        alarm(10);
        enable_debugger(kQueueMemViol);
        create_queue();
        if (HasFatalFailure()) {
          _exit(1);
        }
        const auto &cus = soc_->xcd(0)->command_processor()->compute_units();
        if (cus.size() < 2) {
          _exit(2);
        }
        // Only the stop is read here: the fault helper sets the wave's identity
        // without the wave-state lock, while this probe runs concurrently.
        const auto stopped_on = [&](rocjitsu::amdgpu::ComputeUnitCore *cu) {
          return cu->with_wave_state_locked([&] {
            for (uint32_t slot = 0; slot < cu->num_wf_slots(); ++slot) {
              const auto *wave = cu->wf(slot);
              if (wave && wave->debug_stopped()) {
                return true;
              }
            }
            return false;
          });
        };
        std::future<rocjitsu::amdgpu::Wavefront *> first;
        rocjitsu::amdgpu::Wavefront *second = nullptr;
        cus[1]->with_wave_state_locked([&] {
          first = std::async(std::launch::async, [&] {
            return fault_a_wave_on_a_scalar_load(soc_, driver_, kKernel, create_.queue_id, cus[0]);
          });
          // CU0's claim is observable only once it has dropped its lock.
          auto claimed = std::async(std::launch::async, [&] {
            while (!stopped_on(cus[0])) {
              std::this_thread::yield();
            }
          });
          (void)claimed.wait_for(std::chrono::seconds(2));
          second = fault_a_wave_on_a_scalar_load(soc_, driver_, kKernel, create_.queue_id, cus[1]);
        });
        if (first.wait_for(std::chrono::seconds(5)) != std::future_status::ready) {
          _exit(3);
        }
        auto *wave = first.get();
        if (wave == nullptr || second == nullptr) {
          _exit(4);
        }
        _exit(wave->debug_stopped() && second->debug_stopped() ? 0 : 5);
      },
      ::testing::ExitedWithCode(0), "");
}

// A claimed stop keeps a single-stepped wave from reporting its step, because
// the claim halts it. If the stop is then rejected, the rollback reports the
// step on the instruction that completed it, as the inline rejection did,
// instead of leaving it armed for the next one. With traps masked that step
// report is rejected too and consumes the step, as a failed notification does.
TEST_F(KfdDebugStopTest, RejectedWatchpointStopStillCompletesTheSingleStep) {
  ASSERT_NO_FATAL_FAILURE(enable_debugger(kQueueTrap));
  ASSERT_NO_FATAL_FAILURE(create_queue());
  ASSERT_NO_FATAL_FAILURE(watch(kData));
  driver_->set_debug_event_claim_mask_for_testing(0);
  auto *wave = fault_a_wave_on_a_scalar_load(soc_, driver_, kKernel, create_.queue_id,
                                             all_cus().front(), kData, /*single_step=*/true);
  ASSERT_NE(wave, nullptr);
  EXPECT_EQ(wave->pc, kKernel + 8);
  EXPECT_FALSE(wave->debug_halted());
  EXPECT_FALSE(wave->debug_single_step())
      << "the rejected watchpoint left the step armed for the next instruction";
}

// As above, but only the watchpoint's notification fails, as with a debugger
// whose notifier is full while the watched load runs and drained before the
// step is reported. The step stops the wave after the watched load.
TEST_F(KfdDebugStopTest, RejectedWatchpointStopReportsTheStepOnTheWatchedInstruction) {
  constexpr uint32_t kTrapAfterInst = 1u << 25;
  ASSERT_NO_FATAL_FAILURE(enable_debugger(kQueueTrap));
  ASSERT_NO_FATAL_FAILURE(create_queue());
  ASSERT_NO_FATAL_FAILURE(watch(kData));
  // An eventfd one short of its limit refuses the next eight-byte write.
  constexpr uint64_t kFull = 0xFFFFFFFFFFFFFFFEull;
  ASSERT_EQ(::write(notifier_, &kFull, sizeof(kFull)), static_cast<ssize_t>(sizeof(kFull)));
  const auto stepping_thread = std::this_thread::get_id();
  uint32_t writes = 0;
  driver_->set_debug_notification_write_hook_for_testing([&] {
    // The session reaper may retry notifications; only this thread's count.
    if (std::this_thread::get_id() != stepping_thread || ++writes != 2) {
      return;
    }
    uint64_t drained = 0;
    EXPECT_EQ(::read(notifier_, &drained, sizeof(drained)), static_cast<ssize_t>(sizeof(drained)));
  });
  auto *wave = fault_a_wave_on_a_scalar_load(soc_, driver_, kKernel, create_.queue_id,
                                             all_cus().front(), kData, /*single_step=*/true);
  driver_->set_debug_notification_write_hook_for_testing({});
  ASSERT_NE(wave, nullptr);
  EXPECT_EQ(writes, 2u) << "the step was not reported after the rejected watchpoint";
  EXPECT_EQ(wave->pc, kKernel + 8);
  EXPECT_TRUE(wave->debug_halted());
  EXPECT_FALSE(wave->debug_single_step());
  EXPECT_NE(wave->trapsts() & kTrapAfterInst, 0u);
  EXPECT_EQ(read_notifications(), 1u);
}

// A debugger that detaches while a memory fault is being published never
// accepts it. The detach waits for the publication, which then fails, and the
// fault must reach the runtime, as it does when the debugger never subscribed
// to it, rather than the detach releasing the wave past the faulting load.
TEST_F(KfdDebugStopTest, DetachDuringMemoryViolationPublicationHandsTheFaultToTheRuntime) {
  constexpr uint64_t kStatusAddress = kData + 0x800;
  constexpr uint32_t kEventId = 73;
  const uint32_t pid = driver_->local_process_id();
  // The runtime's exception status word and event, as libhsakmt records them
  // in the CWSR header before creating the queue.
  ASSERT_EQ(vm_write64(kCwsr + 6 * sizeof(uint32_t), kStatusAddress, pid),
            rocjitsu::amdgpu::VmAccessOutcome::Complete);
  ASSERT_EQ(vm_write64(kCwsr + 6 * sizeof(uint32_t) + sizeof(uint64_t), kEventId, pid),
            rocjitsu::amdgpu::VmAccessOutcome::Complete);
  ASSERT_NO_FATAL_FAILURE(enable_debugger(kQueueMemViol));
  ASSERT_NO_FATAL_FAILURE(create_queue());
  auto *cu = all_cus().front();
  std::atomic<uint64_t> runtime_status = 0;
  driver_->set_interrupt_callback_for_testing([&](uint32_t, uint32_t event_id) {
    if (event_id != kEventId) {
      return;
    }
    runtime_status = vm_read64(kStatusAddress, pid);
    // ROCr's acknowledgement.
    (void)vm_write64(kStatusAddress, 0, pid);
  });
  std::atomic<uint32_t> delivered = 0;
  std::atomic<uint32_t> failed = 0;
  driver_->set_runtime_exception_result_hook_for_testing(
      [&](bool ok) { ++(ok ? delivered : failed); });
  // From inside the notification write: the detach erases the session, then
  // waits for this publication before it releases any wave.
  const auto stepping_thread = std::this_thread::get_id();
  std::promise<void> detach_waiting;
  std::atomic<bool> detach_waiting_set = false;
  driver_->set_cwsr_publication_wait_hook_for_testing([&] {
    if (!detach_waiting_set.exchange(true)) {
      detach_waiting.set_value();
    }
  });
  std::future<int> detach;
  driver_->set_debug_notification_write_hook_for_testing([&] {
    if (std::this_thread::get_id() != stepping_thread || detach.valid()) {
      return;
    }
    detach = std::async(std::launch::async, [&] {
      kfd_ioctl_dbg_trap_args disable{};
      disable.pid = static_cast<uint32_t>(getpid());
      disable.op = KFD_IOC_DBG_TRAP_DISABLE;
      return driver_->ioctl(AMDKFD_IOC_DBG_TRAP, &disable);
    });
    EXPECT_EQ(detach_waiting.get_future().wait_for(std::chrono::seconds(5)),
              std::future_status::ready)
        << "the detach did not reach the publication lock";
  });
  auto *wave = fault_a_wave_on_a_scalar_load(soc_, driver_, kKernel, create_.queue_id, cu);
  driver_->set_debug_notification_write_hook_for_testing({});
  ASSERT_NE(wave, nullptr);
  ASSERT_TRUE(detach.valid()) << "the stop never reached the debugger";
  EXPECT_EQ(detach.get(), 0);
  driver_->set_cwsr_publication_wait_hook_for_testing({});
  EXPECT_GE(delivered.load(), 1u) << "the fault never reached the runtime";
  EXPECT_EQ(failed.load(), 0u);
  EXPECT_NE(runtime_status.load() & kQueueMemViol, 0u);
  EXPECT_TRUE(wave->debug_stopped()) << "the detach released the faulting wave";
  EXPECT_TRUE(wave->fatal_exception_pending());
  const uint64_t fault_pc = wave->pc;
  cu->step();
  EXPECT_EQ(wave->pc, fault_pc) << "the wave ran past the fault";
}

// Once the debugger has the stop, a detach releases the wave as before.
TEST_F(KfdDebugStopTest, DetachAfterTheDebuggerTookAStopReleasesTheWave) {
  ASSERT_NO_FATAL_FAILURE(enable_debugger(kQueueMemViol));
  ASSERT_NO_FATAL_FAILURE(create_queue());
  auto *wave =
      fault_a_wave_on_a_scalar_load(soc_, driver_, kKernel, create_.queue_id, all_cus().front());
  ASSERT_NE(wave, nullptr);
  ASSERT_TRUE(wave->debug_stopped());
  EXPECT_GE(read_notifications(), 1u);
  kfd_ioctl_dbg_trap_args disable{};
  disable.pid = static_cast<uint32_t>(getpid());
  disable.op = KFD_IOC_DBG_TRAP_DISABLE;
  ASSERT_EQ(driver_->ioctl(AMDKFD_IOC_DBG_TRAP, &disable), 0);
  EXPECT_FALSE(wave->debug_stopped());
}

// The debugger suspends the queue, and edits the image it got, while a stop
// that was claimed earlier is still being published. That image already holds
// the stopped wave, so publication must keep it rather than write it again.
TEST_F(KfdDebugStopTest, LateStopPublicationKeepsTheDebuggersCwsrEdits) {
  ASSERT_NO_FATAL_FAILURE(enable_debugger(kQueueTrap));
  ASSERT_NO_FATAL_FAILURE(create_queue());
  ASSERT_NO_FATAL_FAILURE(watch(kData));
  ASSERT_NO_FATAL_FAILURE(acknowledge_new_queue());
  auto *cu = all_cus().front();
  driver_->set_debug_stop_publication_hook_for_testing([&] {
    ASSERT_EQ(control_queue(KFD_IOC_DBG_TRAP_SUSPEND_QUEUES), 1);
    edit_saved_waves(debug_stopped_waves(cu), [](rocjitsu::kmd::CwsrWaveState &state) {
      state.pc = kKernel + 64;
      state.wave_stopped = false;
    });
  });
  auto *wave = fault_a_wave_on_a_scalar_load(soc_, driver_, kKernel, create_.queue_id, cu, kData);
  ASSERT_NE(wave, nullptr);
  EXPECT_GE(read_notifications(), 1u);
  ASSERT_EQ(control_queue(KFD_IOC_DBG_TRAP_RESUME_QUEUES), 1);
  EXPECT_EQ(wave->pc, kKernel + 64);
  EXPECT_FALSE(wave->debug_halted());
}

// Two stops claimed on one CU are published one after the other. Between
// them, the debugger suspends the queue and edits the image. The second
// publication must not write the image again, or resume restores the waves
// halted at the PCs the debugger moved them from.
TEST_F(KfdDebugStopTest, SecondStopReportKeepsTheDebuggersCwsrEdits) {
  ASSERT_NO_FATAL_FAILURE(enable_debugger(kQueueTrap));
  ASSERT_NO_FATAL_FAILURE(create_queue());
  ASSERT_NO_FATAL_FAILURE(watch(kData));
  ASSERT_NO_FATAL_FAILURE(acknowledge_new_queue());
  auto *cu = all_cus().front();
  driver_->set_debug_stop_publication_hook_for_testing([&] {
    // Runs before the first publication; arm the second.
    driver_->set_debug_stop_publication_hook_for_testing([&] {
      ASSERT_EQ(control_queue(KFD_IOC_DBG_TRAP_SUSPEND_QUEUES), 1);
      edit_saved_waves(debug_stopped_waves(cu), [](rocjitsu::kmd::CwsrWaveState &state) {
        state.pc = kKernel + 64;
        state.wave_stopped = false;
      });
    });
  });
  std::vector<rocjitsu::amdgpu::Wavefront *> waves;
  // Both stops are claimed under one outer guard and published when it drops.
  cu->with_wave_state_locked([&] {
    waves.push_back(
        fault_a_wave_on_a_scalar_load(soc_, driver_, kKernel, create_.queue_id, cu, kData));
    waves.push_back(
        fault_a_wave_on_a_scalar_load(soc_, driver_, kKernel, create_.queue_id, cu, kData));
  });
  ASSERT_NE(waves[0], nullptr);
  ASSERT_NE(waves[1], nullptr);
  ASSERT_NE(waves[0], waves[1]);
  EXPECT_GE(read_notifications(), 1u);
  ASSERT_EQ(control_queue(KFD_IOC_DBG_TRAP_RESUME_QUEUES), 1);
  for (auto *wave : waves) {
    EXPECT_EQ(wave->pc, kKernel + 64);
    EXPECT_FALSE(wave->debug_halted());
  }
}

// SUSPEND_QUEUES hands the image to the debugger. It has to wait for a stop
// publication already in flight, or that publication's write lands after the
// handoff and overwrites what the debugger edits next.
TEST_F(KfdDebugStopTest, SuspendWaitsForAnInFlightStopPublication) {
  ASSERT_NO_FATAL_FAILURE(enable_debugger(kQueueTrap));
  ASSERT_NO_FATAL_FAILURE(create_queue());
  ASSERT_NO_FATAL_FAILURE(watch(kData));
  ASSERT_NO_FATAL_FAILURE(acknowledge_new_queue());
  std::promise<void> suspension_waiting;
  std::atomic<bool> suspension_waiting_set = false;
  driver_->set_cwsr_publication_wait_hook_for_testing([&] {
    if (!suspension_waiting_set.exchange(true)) {
      suspension_waiting.set_value();
    }
  });
  const auto stepping_thread = std::this_thread::get_id();
  std::future<int> suspension;
  bool reached_lock = false;
  bool held_off = false;
  // The session reaper also retries notifications through this hook; only
  // the publication on the stepping thread is under test.
  driver_->set_debug_notification_result_hook_for_testing([&](bool delivered) {
    if (!delivered || std::this_thread::get_id() != stepping_thread || suspension.valid()) {
      return;
    }
    suspension = std::async(std::launch::async,
                            [&] { return control_queue(KFD_IOC_DBG_TRAP_SUSPEND_QUEUES); });
    // Once the suspension is at the lock, it can only complete by taking it.
    reached_lock = suspension_waiting.get_future().wait_for(std::chrono::seconds(5)) ==
                   std::future_status::ready;
    held_off = suspension.wait_for(std::chrono::milliseconds(50)) == std::future_status::timeout;
  });
  auto *wave = fault_a_wave_on_a_scalar_load(soc_, driver_, kKernel, create_.queue_id,
                                             all_cus().front(), kData);
  driver_->set_debug_notification_result_hook_for_testing({});
  ASSERT_NE(wave, nullptr);
  ASSERT_TRUE(suspension.valid()) << "the stop never reached the debugger";
  EXPECT_TRUE(reached_lock) << "SUSPEND_QUEUES never reached the publication lock";
  EXPECT_TRUE(held_off) << "SUSPEND_QUEUES ran while the stop was being published";
  ASSERT_EQ(suspension.get(), 1);
  driver_->set_cwsr_publication_wait_hook_for_testing({});
  edit_saved_waves({wave}, [](rocjitsu::kmd::CwsrWaveState &state) {
    state.pc = kKernel + 64;
    state.wave_stopped = false;
  });
  ASSERT_EQ(control_queue(KFD_IOC_DBG_TRAP_RESUME_QUEUES), 1);
  EXPECT_EQ(wave->pc, kKernel + 64);
}

// The debugged queue of KfdDebugStopTest, plus an address the GPU VM cannot
// translate and the KFD memory event ROCr parks its VM fault handler on.
class KfdDebugFaultTest : public KfdDebugStopTest {
protected:
  static constexpr uint64_t kStatus = 0x600a00000ULL;
  static constexpr uint32_t kStatusEventId = 83;
  static constexpr uint64_t kDeviceMemViol = KFD_EC_MASK(EC_DEVICE_MEMORY_VIOLATION);
  // Page zero, which passthrough rejects without touching host memory, so the
  // fault never reaches the host fault guard. 0x40 and 0x140 are distinct faults.
  static constexpr uint64_t kFaultVa = 0x40;
  static constexpr uint32_t kScalarStore = 0xC0420000u;  // s_store_dword s0, s[0:1], 0x0
  static constexpr uint32_t kScalarAtomic = 0xC20A0000u; // s_atomic_add s0, s[0:1], 0x0
  static constexpr auto kDeliveryTimeout = std::chrono::seconds(5);

  void SetUp() override {
    KfdDebugStopTest::SetUp();
    if (HasFatalFailure()) {
      return;
    }
    process_->map_pages(kStatus, status_.data(), status_.size());
    // ROCr's exception-status VA and event id, so queue faults have a runtime owner.
    std::memcpy(cwsr_.data() + 24, &kStatus, sizeof(kStatus));
    std::memcpy(cwsr_.data() + 32, &kStatusEventId, sizeof(kStatusEventId));
    // End the program after the fault helpers' s_nop, so a wave a detach lets
    // go retires instead of running off the code page into a fault of its own.
    constexpr uint32_t kEndProgram = 0xBF810000u; // s_endpgm
    std::memcpy(code_.data() + 12, &kEndProgram, sizeof(kEndProgram));
  }

  void TearDown() override {
    if (driver_) {
      driver_->set_device_fault_delivery_hook_for_testing({});
    }
    if (read_only_protected_) {
      ::mprotect(read_only_.data(), read_only_.size(), PROT_READ | PROT_WRITE);
    }
    KfdDebugStopTest::TearDown();
  }

  /// A readable page the GPU may not write, at its host address under passthrough.
  uint64_t read_only_va() {
    if (!read_only_protected_) {
      EXPECT_EQ(::mprotect(read_only_.data(), read_only_.size(), PROT_READ), 0) << strerror(errno);
      read_only_protected_ = true;
    }
    return reinterpret_cast<uint64_t>(read_only_.data());
  }

  void disable_debugger() {
    kfd_ioctl_dbg_trap_args disable{};
    disable.pid = static_cast<uint32_t>(getpid());
    disable.op = KFD_IOC_DBG_TRAP_DISABLE;
    ASSERT_EQ(driver_->ioctl(AMDKFD_IOC_DBG_TRAP, &disable), 0);
  }

  /// Waits for the session reaper to release a session counted from @p before.
  void wait_for_reaper(uint64_t before) {
    for (int attempt = 0;
         attempt < 500 && driver_->debugger_sessions_reaped_for_testing() == before; ++attempt) {
      std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }
    ASSERT_GT(driver_->debugger_sessions_reaped_for_testing(), before)
        << "the reaper never released the session";
  }

  /// Detach as the debugger does, or as its death does through the reaper.
  void detach(bool debugger_dies) {
    if (!debugger_dies) {
      ASSERT_NO_FATAL_FAILURE(disable_debugger());
      return;
    }
    const uint64_t before = driver_->debugger_sessions_reaped_for_testing();
    driver_->expire_debugger_for_testing(getpid());
    ASSERT_NO_FATAL_FAILURE(wait_for_reaper(before));
  }

  /// Waits for every VM fault queued so far to be routed, without routing any.
  void settle_device_faults() {
    ASSERT_TRUE(driver_->wait_for_device_faults_delivered_for_testing(kDeliveryTimeout))
        << "a queued VM fault was never delivered";
  }

  /// Auto-reset, so each wait consumes one signal and a second one is told apart.
  uint32_t create_memory_event() {
    kfd_ioctl_create_event_args event{};
    event.event_type = KFD_IOC_EVENT_MEMORY;
    event.auto_reset = 1;
    EXPECT_EQ(driver_->ioctl(AMDKFD_IOC_CREATE_EVENT, &event), 0);
    return event.event_id;
  }

  /// WAIT_EVENTS that consumes the memory event if it fires within @p timeout_ms.
  std::optional<kfd_hsa_memory_exception_data> wait_memory_event(uint32_t event_id,
                                                                 uint32_t timeout_ms = 5000) {
    kfd_event_data data{};
    data.event_id = event_id;
    kfd_ioctl_wait_events_args wait{};
    wait.events_ptr = reinterpret_cast<uint64_t>(&data);
    wait.num_events = 1;
    wait.wait_for_all = 1;
    wait.timeout = timeout_ms;
    EXPECT_EQ(driver_->ioctl(AMDKFD_IOC_WAIT_EVENTS, &wait), 0);
    if (wait.wait_result != KFD_IOC_WAIT_RESULT_COMPLETE) {
      return std::nullopt;
    }
    return data.memory_exception_data;
  }

  /// Non-blocking WAIT_EVENTS that consumes the memory event if it fired.
  std::optional<kfd_hsa_memory_exception_data> take_memory_event(uint32_t event_id) {
    return wait_memory_event(event_id, /*timeout_ms=*/0);
  }

  /// What a GPU access to an untranslatable address reports through the VM.
  /// Once a debug session has existed, the device-fault worker routes it.
  void raise_vm_fault(uint64_t va) {
    const auto access = soc_->gpu_vm().snapshot_vmid(driver_->local_process_id());
    ASSERT_TRUE(access);
    uint32_t ignored = 0;
    ASSERT_EQ(access->read(va, std::as_writable_bytes(std::span(&ignored, 1))),
              rocjitsu::amdgpu::VmAccessOutcome::Faulted);
  }

  int query_debug_event(kfd_ioctl_dbg_trap_query_debug_event_args &out, uint64_t clear_mask) {
    kfd_ioctl_dbg_trap_args query{};
    query.pid = static_cast<uint32_t>(getpid());
    query.op = KFD_IOC_DBG_TRAP_QUERY_DEBUG_EVENT;
    query.query_debug_event.exception_mask = clear_mask;
    const int rc = driver_->ioctl(AMDKFD_IOC_DBG_TRAP, &query);
    out = query.query_debug_event;
    return rc;
  }

  int query_device_fault(kfd_hsa_memory_exception_data *data, uint32_t &size, bool clear,
                         uint32_t gpu_id = kGpuId) {
    kfd_ioctl_dbg_trap_args query{};
    query.pid = static_cast<uint32_t>(getpid());
    query.op = KFD_IOC_DBG_TRAP_QUERY_EXCEPTION_INFO;
    query.query_exception_info.exception_code = EC_DEVICE_MEMORY_VIOLATION;
    query.query_exception_info.source_id = gpu_id;
    query.query_exception_info.clear_exception = clear ? 1 : 0;
    query.query_exception_info.info_ptr = reinterpret_cast<uint64_t>(data);
    query.query_exception_info.info_size = size;
    const int rc = driver_->ioctl(AMDKFD_IOC_DBG_TRAP, &query);
    size = query.query_exception_info.info_size;
    return rc;
  }

  int send_runtime_event(uint64_t exception_mask, uint32_t queue_id = 0, uint32_t gpu_id = kGpuId) {
    kfd_ioctl_dbg_trap_args forward{};
    forward.pid = static_cast<uint32_t>(getpid());
    forward.op = KFD_IOC_DBG_TRAP_SEND_RUNTIME_EVENT;
    forward.send_runtime_event.gpu_id = gpu_id;
    forward.send_runtime_event.queue_id = queue_id;
    forward.send_runtime_event.exception_mask = exception_mask;
    return driver_->ioctl(AMDKFD_IOC_DBG_TRAP, &forward);
  }

  /// ROCr's view of the queue's exception status word.
  uint64_t runtime_status() const {
    uint64_t status = 0;
    std::memcpy(&status, status_.data(), sizeof(status));
    return status;
  }

  /// Faults a wave at kFaultVa, subscribed to both memory violations, and
  /// detaches from inside the queue stop's notification write, which runs under
  /// the publication lock. The device fault was routed, and its notification
  /// written, before that lock was taken; that write never runs the write hook,
  /// which only stop publication and the notification retries driven by a
  /// debugger or the reaper install. The detach erases the session and then
  /// waits for the publication, which fails, so the stop rolls back to the
  /// runtime. Returns the wave, or null after a failure.
  rocjitsu::amdgpu::Wavefront *fault_a_wave_while_detaching(bool debugger_dies) {
    const uint32_t pid = driver_->local_process_id();
    driver_->set_interrupt_callback_for_testing([this, pid](uint32_t, uint32_t event_id) {
      if (event_id != kStatusEventId) {
        return;
      }
      runtime_status_seen_ |= vm_read64(kStatus, pid);
      // ROCr's acknowledgement.
      (void)vm_write64(kStatus, 0, pid);
    });
    const auto stepping_thread = std::this_thread::get_id();
    std::promise<void> detach_waiting;
    std::atomic<bool> detach_waiting_set = false;
    driver_->set_cwsr_publication_wait_hook_for_testing([&] {
      if (!detach_waiting_set.exchange(true)) {
        detach_waiting.set_value();
      }
    });
    const uint64_t reaped = driver_->debugger_sessions_reaped_for_testing();
    bool started = false;
    int stepping_writes = 0;
    std::future<int> disable;
    driver_->set_debug_notification_write_hook_for_testing([&] {
      if (std::this_thread::get_id() != stepping_thread) {
        return;
      }
      if (++stepping_writes != 1) {
        return;
      }
      started = true;
      if (debugger_dies) {
        driver_->expire_debugger_for_testing(getpid());
      } else {
        disable = std::async(std::launch::async, [&] {
          kfd_ioctl_dbg_trap_args args{};
          args.pid = static_cast<uint32_t>(getpid());
          args.op = KFD_IOC_DBG_TRAP_DISABLE;
          return driver_->ioctl(AMDKFD_IOC_DBG_TRAP, &args);
        });
      }
      EXPECT_EQ(detach_waiting.get_future().wait_for(kDeliveryTimeout), std::future_status::ready)
          << "the detach did not reach the publication lock";
    });
    auto *wave = fault_a_wave_on_a_scalar_load(soc_, driver_, kKernel, create_.queue_id,
                                               all_cus().front(), kFaultVa);
    driver_->set_debug_notification_write_hook_for_testing({});
    EXPECT_TRUE(started) << "the stop never reached the debugger";
    // Only the queue stop's write ran the hook on this thread, so the detach
    // started inside the publication.
    EXPECT_EQ(stepping_writes, 1);
    if (debugger_dies) {
      EXPECT_NO_FATAL_FAILURE(wait_for_reaper(reaped));
    } else if (disable.valid()) {
      EXPECT_EQ(disable.get(), 0);
    }
    // The DISABLE has returned, or the reaper has counted the release, so
    // neither detach path can still run the wait hook.
    driver_->set_cwsr_publication_wait_hook_for_testing({});
    return started ? wave : nullptr;
  }

  alignas(4096) std::array<uint8_t, 4096> status_{};
  alignas(4096) std::array<uint8_t, 4096> read_only_{};
  bool read_only_protected_ = false;
  std::atomic<uint64_t> runtime_status_seen_ = 0;
};

// Like kfd_set_dbg_ev_from_interrupt(): a subscribed debugger owns the VM fault
// until it forwards it. The memory event wakes ROCr's VM fault handler, which
// ends the process, so it must not fire while the debugger inspects waves.
TEST_F(KfdDebugFaultTest, DeviceMemoryViolationIsHeldForASubscribedDebugger) {
  ASSERT_NO_FATAL_FAILURE(enable_debugger(kDeviceMemViol));
  ASSERT_NO_FATAL_FAILURE(create_queue());
  const uint32_t event = create_memory_event();
  ASSERT_NO_FATAL_FAILURE(raise_vm_fault(kFaultVa));
  EXPECT_GE(read_notifications(), 1u);
  ASSERT_NO_FATAL_FAILURE(settle_device_faults());
  EXPECT_FALSE(take_memory_event(event));

  kfd_ioctl_dbg_trap_query_debug_event_args raised{};
  ASSERT_EQ(query_debug_event(raised, /*clear_mask=*/0), 0);
  EXPECT_EQ(raised.queue_id, 0u);
  EXPECT_EQ(raised.gpu_id, kGpuId);
  EXPECT_EQ(raised.exception_mask & kDeviceMemViol, kDeviceMemViol);

  kfd_hsa_memory_exception_data data{};
  uint32_t size = sizeof(data);
  ASSERT_EQ(query_device_fault(&data, size, /*clear=*/false), 0);
  EXPECT_EQ(size, sizeof(data));
  EXPECT_EQ(data.va, kFaultVa);
  EXPECT_EQ(data.gpu_id, kGpuId);
  EXPECT_EQ(data.failure.NotPresent, 1u);
  EXPECT_FALSE(take_memory_event(event));

  ASSERT_EQ(send_runtime_event(kDeviceMemViol), 0);
  const auto forwarded = take_memory_event(event);
  ASSERT_TRUE(forwarded);
  EXPECT_EQ(forwarded->va, kFaultVa);
  EXPECT_EQ(forwarded->gpu_id, kGpuId);
}

// Debugging is on but not subscribed: kfd_dbg_ev_raise() still latches the
// status and data, and the runtime is signalled at once.
TEST_F(KfdDebugFaultTest, UnsubscribedDeviceMemoryViolationSignalsTheRuntimeAtOnce) {
  ASSERT_NO_FATAL_FAILURE(enable_debugger(kQueueMemViol));
  ASSERT_NO_FATAL_FAILURE(create_queue());
  const uint32_t event = create_memory_event();
  ASSERT_NO_FATAL_FAILURE(raise_vm_fault(kFaultVa));
  const auto signalled = wait_memory_event(event);
  ASSERT_TRUE(signalled);
  EXPECT_EQ(signalled->va, kFaultVa);
  kfd_ioctl_dbg_trap_query_debug_event_args raised{};
  EXPECT_EQ(query_debug_event(raised, 0), -EAGAIN);
  kfd_hsa_memory_exception_data data{};
  uint32_t size = sizeof(data);
  EXPECT_EQ(query_device_fault(&data, size, false), 0);
  EXPECT_EQ(data.va, kFaultVa);
}

// Before any session the runtime is signalled synchronously. After the last
// detach the worker routes the fault, and nothing on this thread helps it, so
// a lost wakeup shows up as a missing event.
TEST_F(KfdDebugFaultTest, DeviceMemoryViolationReachesTheRuntimeBeforeAndAfterADebugger) {
  ASSERT_NO_FATAL_FAILURE(create_queue());
  const uint32_t event = create_memory_event();
  ASSERT_NO_FATAL_FAILURE(raise_vm_fault(kFaultVa));
  auto signalled = take_memory_event(event);
  ASSERT_TRUE(signalled);
  EXPECT_EQ(signalled->va, kFaultVa);

  ASSERT_NO_FATAL_FAILURE(enable_debugger(kDeviceMemViol));
  ASSERT_NO_FATAL_FAILURE(disable_debugger());
  ASSERT_NO_FATAL_FAILURE(raise_vm_fault(kFaultVa + 0x100));
  signalled = wait_memory_event(event);
  ASSERT_TRUE(signalled) << "the fault after the last detach never reached the runtime";
  EXPECT_EQ(signalled->va, kFaultVa + 0x100);
}

// The worker waits on the lock the fault is queued under, so no wakeup is lost
// between its check of the queue and its wait. Each fault must arrive on its own.
TEST_F(KfdDebugFaultTest, FaultsAfterTheLastDetachAlwaysReachTheRuntime) {
  ASSERT_NO_FATAL_FAILURE(enable_debugger(kDeviceMemViol));
  ASSERT_NO_FATAL_FAILURE(disable_debugger());
  const uint32_t event = create_memory_event();
  for (uint64_t i = 0; i < 200; ++i) {
    const uint64_t va = kFaultVa + i * 8;
    ASSERT_NO_FATAL_FAILURE(raise_vm_fault(va));
    const auto signalled = wait_memory_event(event);
    ASSERT_TRUE(signalled) << "fault " << i << " never reached the runtime";
    ASSERT_EQ(signalled->va, va);
  }
}

// A QUERY_DEBUG_EVENT clear removes only the status bit; the held data is
// still what SEND_RUNTIME_EVENT forwards, as with KFD's vm_fault_exc_data.
TEST_F(KfdDebugFaultTest, ClearedDeviceEventStillForwardsTheFaultData) {
  ASSERT_NO_FATAL_FAILURE(enable_debugger(kDeviceMemViol));
  ASSERT_NO_FATAL_FAILURE(create_queue());
  const uint32_t event = create_memory_event();
  ASSERT_NO_FATAL_FAILURE(raise_vm_fault(kFaultVa));
  EXPECT_GE(read_notifications(), 1u);
  kfd_ioctl_dbg_trap_query_debug_event_args raised{};
  ASSERT_EQ(query_debug_event(raised, kDeviceMemViol), 0);
  EXPECT_EQ(query_debug_event(raised, kDeviceMemViol), -EAGAIN);
  kfd_hsa_memory_exception_data data{};
  uint32_t size = sizeof(data);
  EXPECT_EQ(query_device_fault(&data, size, false), -ENODATA);
  ASSERT_EQ(send_runtime_event(kDeviceMemViol), 0);
  const auto forwarded = take_memory_event(event);
  ASSERT_TRUE(forwarded);
  EXPECT_EQ(forwarded->va, kFaultVa);
  EXPECT_EQ(forwarded->failure.NotPresent, 1u);
  EXPECT_EQ(forwarded->failure.imprecise, 0u);
}

// A QUERY_EXCEPTION_INFO clear acknowledges the GPU's notification, not the
// process's, so the next fault on the same GPU wakes the debugger again.
TEST_F(KfdDebugFaultTest, ClearedDeviceFaultLetsTheNextFaultOnThatGpuWakeTheDebugger) {
  ASSERT_NO_FATAL_FAILURE(enable_debugger(kDeviceMemViol));
  ASSERT_NO_FATAL_FAILURE(create_queue());
  const uint32_t event = create_memory_event();
  ASSERT_NO_FATAL_FAILURE(raise_vm_fault(kFaultVa));
  EXPECT_GE(read_notifications(), 1u);
  kfd_hsa_memory_exception_data data{};
  uint32_t size = sizeof(data);
  ASSERT_EQ(query_device_fault(&data, size, /*clear=*/true), 0);
  EXPECT_EQ(data.va, kFaultVa);
  ASSERT_EQ(send_runtime_event(kDeviceMemViol), 0);
  ASSERT_TRUE(take_memory_event(event));

  ASSERT_NO_FATAL_FAILURE(raise_vm_fault(kFaultVa + 0x100));
  ASSERT_NO_FATAL_FAILURE(settle_device_faults());
  EXPECT_GE(read_notifications(), 1u) << "the second fault on the GPU did not wake the debugger";
  kfd_ioctl_dbg_trap_query_debug_event_args raised{};
  ASSERT_EQ(query_debug_event(raised, kDeviceMemViol), 0);
  EXPECT_EQ(raised.gpu_id, kGpuId);
  EXPECT_EQ(raised.exception_mask & kDeviceMemViol, kDeviceMemViol);
}

// QUERY_EXCEPTION_INFO follows kfd_dbg_trap_query_exception_info(): the first
// fault is kept, a clear frees it, and a forward without it is imprecise.
TEST_F(KfdDebugFaultTest, QueryExceptionInfoClearConsumesTheFirstFault) {
  ASSERT_NO_FATAL_FAILURE(enable_debugger(kDeviceMemViol));
  ASSERT_NO_FATAL_FAILURE(create_queue());
  const uint32_t event = create_memory_event();
  ASSERT_NO_FATAL_FAILURE(raise_vm_fault(kFaultVa));
  ASSERT_NO_FATAL_FAILURE(raise_vm_fault(kFaultVa + 0x100));
  ASSERT_NO_FATAL_FAILURE(settle_device_faults());
  kfd_hsa_memory_exception_data data{};
  uint32_t size = 0;
  ASSERT_EQ(query_device_fault(&data, size, false), 0);
  EXPECT_EQ(size, sizeof(data));
  size = sizeof(data);
  EXPECT_EQ(query_device_fault(nullptr, size, true), -EINVAL);
  EXPECT_EQ(query_device_fault(&data, size, false, /*gpu_id=*/0xdead), -EINVAL);
  ASSERT_EQ(query_device_fault(&data, size, /*clear=*/true), 0);
  EXPECT_EQ(data.va, kFaultVa);
  size = sizeof(data);
  EXPECT_EQ(query_device_fault(&data, size, true), -ENODATA);
  ASSERT_EQ(send_runtime_event(kDeviceMemViol), 0);
  const auto forwarded = take_memory_event(event);
  ASSERT_TRUE(forwarded);
  EXPECT_EQ(forwarded->gpu_id, kGpuId);
  EXPECT_EQ(forwarded->va, 0u);
  EXPECT_EQ(forwarded->failure.imprecise, 1u);
  EXPECT_EQ(forwarded->failure.NotPresent, 0u);
}

// kfd_dbg_send_exception_to_runtime() fails with -ENODEV only for a GPU the
// target has no device for. rocdbgapi treats any error but -ESRCH as fatal.
TEST_F(KfdDebugFaultTest, ForwardingADeviceFaultForAnUnknownGpuReturnsENODEV) {
  ASSERT_NO_FATAL_FAILURE(enable_debugger(kDeviceMemViol));
  ASSERT_NO_FATAL_FAILURE(create_queue());
  EXPECT_EQ(send_runtime_event(kDeviceMemViol, /*queue_id=*/0, /*gpu_id=*/0xdead), -ENODEV);
}

// With a debugger attached the CU checks an access before issuing it and the
// claim replaces it, so nothing used to report the VM fault and ROCr waited
// for it forever. The claim must report the fault the access would have.
TEST_F(KfdDebugFaultTest, DebuggerClaimedWaveFaultReportsTheVmFault) {
  ASSERT_NO_FATAL_FAILURE(enable_debugger(kQueueMemViol | kDeviceMemViol));
  ASSERT_NO_FATAL_FAILURE(create_queue());
  const uint32_t event = create_memory_event();
  auto *wave = fault_a_wave_on_a_scalar_load(soc_, driver_, kKernel, create_.queue_id,
                                             all_cus().front(), kFaultVa);
  ASSERT_NE(wave, nullptr);
  EXPECT_TRUE(wave->debug_stopped());
  ASSERT_NO_FATAL_FAILURE(settle_device_faults());
  EXPECT_FALSE(take_memory_event(event));
  kfd_hsa_memory_exception_data data{};
  uint32_t size = sizeof(data);
  ASSERT_EQ(query_device_fault(&data, size, false), 0);
  EXPECT_EQ(data.va, kFaultVa);
  ASSERT_EQ(send_runtime_event(kDeviceMemViol), 0);
  const auto forwarded = take_memory_event(event);
  ASSERT_TRUE(forwarded);
  EXPECT_EQ(forwarded->va, kFaultVa);
}

// The access check is CU-wide, so a process with no debug session can have its
// fault claimed for the runtime on a CU another process is debugged on. That
// claim also replaces the access and must still raise the memory event.
TEST_F(KfdDebugFaultTest, RuntimeClaimedWaveFaultOnADebugActiveCuReportsTheVmFault) {
  ASSERT_NO_FATAL_FAILURE(create_queue());
  const uint32_t event = create_memory_event();
  auto *cu = all_cus().front();
  cu->set_debug_active(true);
  auto *wave =
      fault_a_wave_on_a_scalar_load(soc_, driver_, kKernel, create_.queue_id, cu, kFaultVa);
  cu->set_debug_active(false);
  ASSERT_NE(wave, nullptr);
  const auto signalled = wait_memory_event(event);
  ASSERT_TRUE(signalled);
  EXPECT_EQ(signalled->va, kFaultVa);
}

// The claim reports the VM fault before the stop is published, so a debugger
// that takes the stop already has the device fault rocdbgapi pairs with it,
// and the two belong to the same session.
TEST_F(KfdDebugFaultTest, DebuggerThatTookTheStopSeesTheDeviceFaultFirst) {
  ASSERT_NO_FATAL_FAILURE(enable_debugger(kQueueMemViol | kDeviceMemViol));
  ASSERT_NO_FATAL_FAILURE(create_queue());
  auto *wave = fault_a_wave_on_a_scalar_load(soc_, driver_, kKernel, create_.queue_id,
                                             all_cus().front(), kFaultVa);
  ASSERT_NE(wave, nullptr);
  ASSERT_TRUE(wave->debug_stopped());
  // No wait for the worker: the device fault was routed before the stop.
  kfd_hsa_memory_exception_data data{};
  uint32_t size = sizeof(data);
  ASSERT_EQ(query_device_fault(&data, size, false), 0);
  EXPECT_EQ(data.va, kFaultVa);
  EXPECT_GE(read_notifications(), 1u);
  bool saw_device = false;
  bool saw_queue = false;
  kfd_ioctl_dbg_trap_query_debug_event_args raised{};
  for (int i = 0; i < 8 && query_debug_event(raised, kQueueMemViol | kDeviceMemViol) == 0; ++i) {
    if ((raised.exception_mask & kDeviceMemViol) != 0) {
      EXPECT_EQ(raised.queue_id, 0u);
      EXPECT_EQ(raised.gpu_id, kGpuId);
      saw_device = true;
    }
    saw_queue |= (raised.exception_mask & kQueueMemViol) != 0;
  }
  EXPECT_TRUE(saw_device) << "the debugger drained its events without the device fault";
  EXPECT_TRUE(saw_queue);
}

// Each detach rule, through DBG_TRAP_DISABLE and through the session reaper
// after the debugger dies. Both run release_debuggee_state().
class KfdDebugFaultDetachTest : public KfdDebugFaultTest,
                                public ::testing::WithParamInterface<bool> {
protected:
  bool debugger_dies() const { return GetParam(); }
};

// The debugger took the stop and the device fault with it, then let the
// process go without forwarding either. KFD drops both on disable. A memory
// event now would make ROCr end a process the debugger released.
TEST_P(KfdDebugFaultDetachTest, DetachAfterTakingAWaveFaultDropsTheDeviceFault) {
  ASSERT_NO_FATAL_FAILURE(enable_debugger(kQueueMemViol | kDeviceMemViol));
  ASSERT_NO_FATAL_FAILURE(create_queue());
  const uint32_t event = create_memory_event();
  auto *wave = fault_a_wave_on_a_scalar_load(soc_, driver_, kKernel, create_.queue_id,
                                             all_cus().front(), kFaultVa);
  ASSERT_NE(wave, nullptr);
  ASSERT_TRUE(wave->debug_stopped());
  EXPECT_GE(read_notifications(), 1u);
  // Drain the events, as rocdbgapi does once it sees the stop.
  kfd_ioctl_dbg_trap_query_debug_event_args raised{};
  int drained = 0;
  while (drained < 8 && query_debug_event(raised, kQueueMemViol | kDeviceMemViol) == 0) {
    ++drained;
  }
  EXPECT_GE(drained, 2) << "the stop and the device fault were not both reported";
  ASSERT_NO_FATAL_FAILURE(detach(debugger_dies()));
  ASSERT_NO_FATAL_FAILURE(settle_device_faults());
  EXPECT_FALSE(take_memory_event(event)) << "the runtime got a fault the debugger had taken";
  EXPECT_EQ(runtime_status() & kQueueMemViol, 0u);
}

// The debugger took the stop and the device fault, and the wave went on
// without either being forwarded. A later exception of the same wave that the
// runtime owns is not the memory violation's rollback, so a detach must still
// drop the held fault. Marking the wave's later fatal exception directly stands
// in for resuming it and raising one.
TEST_P(KfdDebugFaultDetachTest, DetachAfterALaterExceptionStillDropsATakenDeviceFault) {
  ASSERT_NO_FATAL_FAILURE(enable_debugger(kQueueMemViol | kDeviceMemViol));
  ASSERT_NO_FATAL_FAILURE(create_queue());
  const uint32_t event = create_memory_event();
  auto *cu = all_cus().front();
  auto *wave =
      fault_a_wave_on_a_scalar_load(soc_, driver_, kKernel, create_.queue_id, cu, kFaultVa);
  ASSERT_NE(wave, nullptr);
  ASSERT_TRUE(wave->debug_stopped());
  EXPECT_GE(read_notifications(), 1u);
  kfd_hsa_memory_exception_data data{};
  uint32_t size = sizeof(data);
  ASSERT_EQ(query_device_fault(&data, size, /*clear=*/false), 0);
  cu->with_wave_state_locked([&] { wave->set_fatal_exception_pending(true); });
  ASSERT_NO_FATAL_FAILURE(detach(debugger_dies()));
  ASSERT_NO_FATAL_FAILURE(settle_device_faults());
  EXPECT_FALSE(take_memory_event(event))
      << "a later exception handed the runtime a fault the debugger had taken";
}

// The stop is rolled back to the runtime because the debugger left while it
// was being published, so ROCr gets the queue's memory violation. Its queue
// handler leaves memory faults to the VM fault handler, which only the memory
// event wakes, so the device fault the debugger held must go to the runtime
// too, with its address, or the process hangs.
TEST_P(KfdDebugFaultDetachTest,
       DetachDuringMemoryViolationPublicationHandsTheDeviceFaultToTheRuntime) {
  ASSERT_NO_FATAL_FAILURE(enable_debugger(kQueueMemViol | kDeviceMemViol));
  ASSERT_NO_FATAL_FAILURE(create_queue());
  const uint32_t event = create_memory_event();
  auto *wave = fault_a_wave_while_detaching(debugger_dies());
  ASSERT_NE(wave, nullptr);
  const auto signalled = wait_memory_event(event);
  ASSERT_TRUE(signalled) << "the runtime got the queue fault without its memory event";
  EXPECT_EQ(signalled->va, kFaultVa);
  EXPECT_EQ(signalled->failure.imprecise, 0u);
  EXPECT_NE(runtime_status_seen_.load() & kQueueMemViol, 0u);
  EXPECT_TRUE(wave->debug_stopped()) << "the detach released the faulting wave";
  EXPECT_TRUE(wave->fatal_exception_pending());
  EXPECT_FALSE(take_memory_event(event)) << "the memory event fired twice";
}

// A debugger subscribed to the device fault but not to the wave's memory
// violation: the wave's stop goes to the runtime, which owns the queue's 0x10,
// while the device fault is held for the debugger. ROCr's queue handler leaves
// that fault to the VM fault handler, so the detach must hand the held device
// fault over, or the runtime waits for a memory event that never comes.
TEST_P(KfdDebugFaultDetachTest, DetachHandsOverADeviceFaultWhoseWaveTheRuntimeOwns) {
  ASSERT_NO_FATAL_FAILURE(enable_debugger(kDeviceMemViol));
  ASSERT_NO_FATAL_FAILURE(create_queue());
  const uint32_t event = create_memory_event();
  const uint32_t pid = driver_->local_process_id();
  driver_->set_interrupt_callback_for_testing([this, pid](uint32_t, uint32_t event_id) {
    if (event_id != kStatusEventId) {
      return;
    }
    runtime_status_seen_ |= vm_read64(kStatus, pid);
    // ROCr's acknowledgement.
    (void)vm_write64(kStatus, 0, pid);
  });
  auto *wave = fault_a_wave_on_a_scalar_load(soc_, driver_, kKernel, create_.queue_id,
                                             all_cus().front(), kFaultVa);
  ASSERT_NE(wave, nullptr);
  EXPECT_GE(read_notifications(), 1u);
  kfd_hsa_memory_exception_data data{};
  uint32_t size = sizeof(data);
  ASSERT_EQ(query_device_fault(&data, size, /*clear=*/false), 0);
  ASSERT_NO_FATAL_FAILURE(settle_device_faults());
  EXPECT_FALSE(take_memory_event(event)) << "the device fault was not held for the debugger";
  EXPECT_NE(runtime_status_seen_.load() & kQueueMemViol, 0u)
      << "the wave's memory violation did not reach the runtime";
  ASSERT_NO_FATAL_FAILURE(detach(debugger_dies()));
  const auto signalled = wait_memory_event(event);
  ASSERT_TRUE(signalled) << "the runtime owns the wave's fault but never got its memory event";
  EXPECT_EQ(signalled->va, kFaultVa);
  EXPECT_EQ(signalled->failure.imprecise, 0u);
  EXPECT_FALSE(take_memory_event(event)) << "the memory event fired twice";
}

// A forwarded fault is the runtime's. A detach has nothing more to signal.
TEST_P(KfdDebugFaultDetachTest, DetachAfterForwardingADeviceFaultDoesNotSignalTwice) {
  ASSERT_NO_FATAL_FAILURE(enable_debugger(kDeviceMemViol));
  ASSERT_NO_FATAL_FAILURE(create_queue());
  const uint32_t event = create_memory_event();
  ASSERT_NO_FATAL_FAILURE(raise_vm_fault(kFaultVa));
  EXPECT_GE(read_notifications(), 1u);
  ASSERT_EQ(send_runtime_event(kDeviceMemViol), 0);
  const auto forwarded = take_memory_event(event);
  ASSERT_TRUE(forwarded);
  EXPECT_EQ(forwarded->va, kFaultVa);
  ASSERT_NO_FATAL_FAILURE(detach(debugger_dies()));
  ASSERT_NO_FATAL_FAILURE(settle_device_faults());
  EXPECT_FALSE(take_memory_event(event));
}

// A fault from no wave (CP, DMA, or here a direct VM access) that the debugger
// held is dropped on detach, as KFD drops it. rocdbgapi forwards such a fault
// as soon as it sees one, since no wave stop is there to pair it with.
TEST_P(KfdDebugFaultDetachTest, DetachDropsANonWaveDeviceFaultTheDebuggerHeld) {
  ASSERT_NO_FATAL_FAILURE(enable_debugger(kDeviceMemViol));
  ASSERT_NO_FATAL_FAILURE(create_queue());
  const uint32_t event = create_memory_event();
  ASSERT_NO_FATAL_FAILURE(raise_vm_fault(kFaultVa));
  EXPECT_GE(read_notifications(), 1u);
  ASSERT_NO_FATAL_FAILURE(detach(debugger_dies()));
  ASSERT_NO_FATAL_FAILURE(settle_device_faults());
  EXPECT_FALSE(take_memory_event(event));
}

// The wave's memory violation and its device fault belong to the session the
// wave faulted under. Here that session ends as the stop starts publication,
// which sends the device fault to the runtime, and a new debugger attaches
// before the stop reaches it. The new debugger never saw the fault, so it must
// not get the stop either: the runtime gets both, and the wave stays stopped
// through the next detach rather than running on past the load it never made.
TEST_P(KfdDebugFaultDetachTest, ReattachDuringMemoryViolationPublicationLeavesBothWithTheRuntime) {
  constexpr uint64_t kBothViolations = kQueueMemViol | kDeviceMemViol;
  ASSERT_NO_FATAL_FAILURE(enable_debugger(kBothViolations));
  ASSERT_NO_FATAL_FAILURE(create_queue());
  const uint32_t event = create_memory_event();
  const uint32_t pid = driver_->local_process_id();
  driver_->set_interrupt_callback_for_testing([this, pid](uint32_t, uint32_t event_id) {
    if (event_id != kStatusEventId) {
      return;
    }
    runtime_status_seen_ |= vm_read64(kStatus, pid);
    // ROCr's acknowledgement.
    (void)vm_write64(kStatus, 0, pid);
  });
  // On the stepping thread, after the claim and before the device fault is
  // routed or the stop is reported.
  bool reattached = false;
  driver_->set_debug_stop_publication_hook_for_testing([&] {
    ASSERT_NO_FATAL_FAILURE(detach(debugger_dies()));
    ASSERT_NO_FATAL_FAILURE(enable_debugger(kBothViolations));
    reattached = true;
  });
  auto *cu = all_cus().front();
  auto *wave =
      fault_a_wave_on_a_scalar_load(soc_, driver_, kKernel, create_.queue_id, cu, kFaultVa);
  ASSERT_NE(wave, nullptr);
  ASSERT_TRUE(reattached) << "the stop never reached publication";
  const auto signalled = wait_memory_event(event);
  ASSERT_TRUE(signalled) << "the device fault reached neither the runtime nor a debugger";
  EXPECT_EQ(signalled->va, kFaultVa);
  EXPECT_EQ(signalled->failure.imprecise, 0u);
  EXPECT_NE(runtime_status_seen_.load() & kQueueMemViol, 0u)
      << "the runtime got the device fault without the wave's memory violation";
  kfd_ioctl_dbg_trap_query_debug_event_args raised{};
  for (int i = 0;
       i < 8 && query_debug_event(raised, kBothViolations | KFD_EC_MASK(EC_QUEUE_NEW)) == 0; ++i) {
    EXPECT_EQ(raised.exception_mask & kBothViolations, 0u)
        << "the new debugger got a violation raised before it attached";
  }
  EXPECT_TRUE(wave->debug_stopped()) << "the faulting wave was released";
  EXPECT_TRUE(wave->fatal_exception_pending());
  ASSERT_NO_FATAL_FAILURE(disable_debugger());
  const uint64_t fault_pc = wave->pc;
  cu->step();
  cu->step();
  EXPECT_EQ(wave->pc, fault_pc) << "the second detach let the wave run past the fault";
  EXPECT_FALSE(take_memory_event(event)) << "the memory event fired twice";
}

INSTANTIATE_TEST_SUITE_P(DisableAndDebuggerDeath, KfdDebugFaultDetachTest, ::testing::Bool(),
                         [](const ::testing::TestParamInfo<bool> &info) {
                           return info.param ? std::string("DebuggerDeath")
                                             : std::string("Disable");
                         });

// A fault belongs to the session current when it was raised. Here a new
// session replaces the old one while the worker holds the fault, standing in
// for DISABLE and ENABLE: in this single-process fixture a DISABLE drains the
// queue under the delivery lock, and the ENABLE waits behind it on the
// process's ioctl lock, so the window only opens from inside the delivery.
TEST_F(KfdDebugFaultTest, ReattachDoesNotInheritAPendingDeviceFault) {
  ASSERT_NO_FATAL_FAILURE(enable_debugger(kDeviceMemViol));
  ASSERT_NO_FATAL_FAILURE(create_queue());
  const uint32_t event = create_memory_event();
  const int replacement = make_debug_fd();
  ASSERT_GE(replacement, 0);
  std::atomic<int> replaced = -1;
  driver_->set_device_fault_delivery_hook_for_testing([&] {
    replaced = driver_->replace_debug_session_for_testing(getpid(), replacement, kDeviceMemViol);
  });
  ASSERT_NO_FATAL_FAILURE(raise_vm_fault(kFaultVa));
  const auto signalled = wait_memory_event(event);
  ASSERT_TRUE(signalled) << "a fault raised before the new session reached nobody";
  EXPECT_EQ(signalled->va, kFaultVa);
  EXPECT_EQ(replaced.load(), 0);
  kfd_ioctl_dbg_trap_query_debug_event_args raised{};
  EXPECT_EQ(query_debug_event(raised, 0), -EAGAIN) << "the new session inherited the fault";
  kfd_hsa_memory_exception_data data{};
  uint32_t size = sizeof(data);
  EXPECT_EQ(query_device_fault(&data, size, false), -ENODATA);
}

// A dead debugger's session is erased before its release runs. A new debugger
// that attached in between could accept a stop that the old release then
// cleared and let go, so the load never ran and the next store wrote stale s0.
// KFD runs ENABLE behind the disable on the target's mutex, so here the new
// ENABLE waits for the release, and the stop it later accepts stays.
TEST_F(KfdDebugFaultTest, ReattachWaitsForTheDeadDebuggersReleaseBeforeTakingAStop) {
  constexpr uint64_t kBothViolations = kQueueMemViol | kDeviceMemViol;
  // After the s_nop: s_store_dword s0, s[2:3], 0x0, then s_endpgm.
  constexpr std::array<uint32_t, 3> kStoreThenEnd{0xC0420001u, 0u, 0xBF810000u};
  std::memcpy(code_.data() + 12, kStoreThenEnd.data(), sizeof(kStoreThenEnd));
  ASSERT_NO_FATAL_FAILURE(enable_debugger(kBothViolations));
  ASSERT_NO_FATAL_FAILURE(create_queue());
  const uint32_t event = create_memory_event();
  const int replacement = make_debug_fd();
  ASSERT_GE(replacement, 0);

  // Hold the reaper's release after it erased the session and purged its
  // events, before it clears the queues' exception state and resumes waves.
  const auto test_thread = std::this_thread::get_id();
  std::promise<void> release_paused;
  std::promise<void> resume_release;
  std::shared_future<void> resumed = resume_release.get_future().share();
  std::atomic<bool> paused = false;
  driver_->set_cwsr_publication_wait_hook_for_testing([&] {
    if (std::this_thread::get_id() == test_thread || paused.exchange(true)) {
      return;
    }
    release_paused.set_value();
    resumed.wait();
  });
  const uint64_t reaped = driver_->debugger_sessions_reaped_for_testing();
  driver_->expire_debugger_for_testing(getpid());
  ASSERT_EQ(release_paused.get_future().wait_for(kDeliveryTimeout), std::future_status::ready)
      << "the reaper never reached the release";

  // The new debugger attaches and its wave faults, as soon as ENABLE returns.
  auto *cu = all_cus().front();
  std::future<rocjitsu::amdgpu::Wavefront *> attach = std::async(std::launch::async, [&] {
    kfd_ioctl_dbg_trap_args enable{};
    enable.pid = static_cast<uint32_t>(getpid());
    enable.op = KFD_IOC_DBG_TRAP_ENABLE;
    enable.enable.dbg_fd = replacement;
    enable.enable.exception_mask = kBothViolations;
    EXPECT_EQ(driver_->ioctl(AMDKFD_IOC_DBG_TRAP, &enable), 0);
    return fault_a_wave_on_a_scalar_load(soc_, driver_, kKernel, create_.queue_id, cu, kFaultVa);
  });
  EXPECT_EQ(attach.wait_for(std::chrono::milliseconds(200)), std::future_status::timeout)
      << "ENABLE returned while the previous session was still being released";
  resume_release.set_value();
  ASSERT_NO_FATAL_FAILURE(wait_for_reaper(reaped));
  auto *wave = attach.get();
  driver_->set_cwsr_publication_wait_hook_for_testing({});
  ASSERT_NE(wave, nullptr);
  notifier_ = replacement;
  EXPECT_GE(read_notifications(), 1u);

  EXPECT_TRUE(wave->debug_stopped()) << "the old release let the new debugger's wave go";
  kfd_ioctl_dbg_trap_query_debug_event_args raised{};
  uint64_t reported = 0;
  for (int i = 0; i < 8 && query_debug_event(raised, 0) == 0 &&
                  (reported & raised.exception_mask) != raised.exception_mask;
       ++i) {
    reported |= raised.exception_mask;
  }
  EXPECT_NE(reported & kQueueMemViol, 0u) << "the queue's memory violation was cleared";
  EXPECT_FALSE(take_memory_event(event)) << "the runtime got a fault the debugger holds";
  cu->with_wave_state_locked([&] {
    cu->write_sgpr(wave->sgpr_alloc().base + 2, static_cast<uint32_t>(kData));
    cu->write_sgpr(wave->sgpr_alloc().base + 3, static_cast<uint32_t>(kData >> 32));
  });
  const uint64_t fault_pc = wave->pc;
  cu->step();
  cu->step();
  cu->step();
  EXPECT_EQ(wave->pc, fault_pc) << "the wave ran past the load it never made";
  uint32_t stored = 0;
  std::memcpy(&stored, data_.data(), sizeof(stored));
  EXPECT_EQ(stored, 0u) << "the wave stored a stale s0";
}

// rocdbgapi subscribes to device faults for the whole process but drops device
// events from a GPU that does not advertise trap debugging, and the simulator
// withholds that bit from GPUs whose CWSR layout it does not model (gfx90a).
// A fault there must reach the runtime at once, or ROCr waits for a memory
// event the debugger never forwards. A fault on the debugged GPU is still held.
TEST_F(KfdDebugFaultTest, DeviceFaultOnAGpuWithoutTrapDebugSupportGoesToTheRuntime) {
  constexpr uint32_t kUnsupportedGpuId = kGpuId + 1;
  rocjitsu::config::LoadedConfig cdna2;
  ASSERT_TRUE(rocjitsu::test::load_valid_config(CDNA2_CONFIG_PATH, cdna2));
  auto cdna2_root = cdna2.take_root();
  auto *unsupported_soc = dynamic_cast<rocjitsu::SoC *>(cdna2_root.get());
  ASSERT_NE(unsupported_soc, nullptr);
  auto supported_soc = load_standalone_soc(CONFIG_PATH);
  ASSERT_NE(supported_soc, nullptr);
  rocjitsu::SimulatedKfd driver({supported_soc.get(), unsupported_soc},
                                {kGpuId, kUnsupportedGpuId});
  std::vector<rocjitsu::config::KfdDeviceConfig> devices{loaded_.device, cdna2.device};
  devices[1].gpu_id = kUnsupportedGpuId;
  devices[1].location_id = devices[0].location_id + 1;
  devices[1].drm_render_minor = devices[0].drm_render_minor + 1;
  ASSERT_TRUE(driver.setup_topology(devices, soc_->num_xcds()));
  ASSERT_GE(driver.open(), 0);
  const uint32_t pid = driver.local_process_id();

  const int notifier = make_debug_fd();
  ASSERT_GE(notifier, 0);
  kfd_ioctl_dbg_trap_args enable{};
  enable.pid = static_cast<uint32_t>(getpid());
  enable.op = KFD_IOC_DBG_TRAP_ENABLE;
  enable.enable.dbg_fd = notifier;
  enable.enable.exception_mask = kDeviceMemViol;
  ASSERT_EQ(driver.ioctl(AMDKFD_IOC_DBG_TRAP, &enable), 0);

  // What rocdbgapi keys supports_debugging() on.
  std::array<kfd_dbg_device_info_entry, 2> entries{};
  kfd_ioctl_dbg_trap_args snapshot{};
  snapshot.pid = static_cast<uint32_t>(getpid());
  snapshot.op = KFD_IOC_DBG_TRAP_GET_DEVICE_SNAPSHOT;
  snapshot.device_snapshot.num_devices = entries.size();
  snapshot.device_snapshot.entry_size = sizeof(kfd_dbg_device_info_entry);
  snapshot.device_snapshot.snapshot_buf_ptr = reinterpret_cast<uint64_t>(entries.data());
  ASSERT_EQ(driver.ioctl(AMDKFD_IOC_DBG_TRAP, &snapshot), 0);
  ASSERT_EQ(snapshot.device_snapshot.num_devices, entries.size());
  EXPECT_NE(entries[0].capability & HSA_CAP_TRAP_DEBUG_SUPPORT, 0u);
  EXPECT_EQ(entries[1].capability & HSA_CAP_TRAP_DEBUG_SUPPORT, 0u);

  kfd_ioctl_create_event_args create_event{};
  create_event.event_type = KFD_IOC_EVENT_MEMORY;
  create_event.auto_reset = 1;
  ASSERT_EQ(driver.ioctl(AMDKFD_IOC_CREATE_EVENT, &create_event), 0);
  const auto wait_for_memory_event =
      [&](uint32_t timeout_ms) -> std::optional<kfd_hsa_memory_exception_data> {
    kfd_event_data data{};
    data.event_id = create_event.event_id;
    kfd_ioctl_wait_events_args wait{};
    wait.events_ptr = reinterpret_cast<uint64_t>(&data);
    wait.num_events = 1;
    wait.wait_for_all = 1;
    wait.timeout = timeout_ms;
    EXPECT_EQ(driver.ioctl(AMDKFD_IOC_WAIT_EVENTS, &wait), 0);
    if (wait.wait_result != KFD_IOC_WAIT_RESULT_COMPLETE) {
      return std::nullopt;
    }
    return data.memory_exception_data;
  };
  const auto query_device_event = [&](kfd_ioctl_dbg_trap_query_debug_event_args &out) {
    kfd_ioctl_dbg_trap_args query{};
    query.pid = static_cast<uint32_t>(getpid());
    query.op = KFD_IOC_DBG_TRAP_QUERY_DEBUG_EVENT;
    query.query_debug_event.exception_mask = kDeviceMemViol;
    const int rc = driver.ioctl(AMDKFD_IOC_DBG_TRAP, &query);
    out = query.query_debug_event;
    return rc;
  };
  const auto fault_on = [pid](rocjitsu::SoC &soc, uint64_t va) {
    const auto access = soc.gpu_vm().snapshot_vmid(pid);
    ASSERT_TRUE(access);
    uint32_t ignored = 0;
    ASSERT_EQ(access->read(va, std::as_writable_bytes(std::span(&ignored, 1))),
              rocjitsu::amdgpu::VmAccessOutcome::Faulted);
  };

  ASSERT_NO_FATAL_FAILURE(fault_on(*unsupported_soc, kFaultVa));
  const auto signalled = wait_for_memory_event(/*timeout_ms=*/5000);
  ASSERT_TRUE(signalled) << "the runtime never got a fault the debugger cannot forward";
  EXPECT_EQ(signalled->va, kFaultVa);
  EXPECT_EQ(signalled->gpu_id, kUnsupportedGpuId);
  kfd_ioctl_dbg_trap_query_debug_event_args raised{};
  EXPECT_EQ(query_device_event(raised), -EAGAIN) << "the debugger was told of a fault it drops";

  ASSERT_NO_FATAL_FAILURE(fault_on(*supported_soc, kFaultVa + 0x100));
  ASSERT_TRUE(driver.wait_for_device_faults_delivered_for_testing(kDeliveryTimeout));
  EXPECT_FALSE(wait_for_memory_event(/*timeout_ms=*/0)) << "the debugged GPU's fault was not held";
  ASSERT_EQ(query_device_event(raised), 0);
  EXPECT_EQ(raised.gpu_id, kGpuId);
  EXPECT_EQ(raised.exception_mask & kDeviceMemViol, kDeviceMemViol);
  driver.close();
}

// rocdbgapi's supports_debugging() also needs HSA_CAP_TRAP_DEBUG_FIRMWARE_SUPPORTED,
// so it drops every event from a GPU whose capability omits only that bit.
// Both of a faulting wave's violations must then go to ROCr, or the debugger
// discards them and the application hangs.
TEST_F(KfdDebugFaultTest, GpuWithoutTrapDebugFirmwareSendsBothViolationsToTheRuntime) {
  constexpr uint64_t kBothViolations = kQueueMemViol | kDeviceMemViol;
  constexpr uint32_t kFirmwarelessGpuId = kGpuId + 1;
  auto debugged_soc = load_standalone_soc(CONFIG_PATH);
  ASSERT_NE(debugged_soc, nullptr);
  auto firmwareless_soc = load_standalone_soc(CONFIG_PATH);
  ASSERT_NE(firmwareless_soc, nullptr);
  rocjitsu::SimulatedKfd driver({debugged_soc.get(), firmwareless_soc.get()},
                                {kGpuId, kFirmwarelessGpuId});
  std::vector<rocjitsu::config::KfdDeviceConfig> devices{loaded_.device, loaded_.device};
  auto &firmwareless = devices[1];
  firmwareless.gpu_id = kFirmwarelessGpuId;
  firmwareless.location_id = devices[0].location_id + 1;
  firmwareless.drm_render_minor = devices[0].drm_render_minor + 1;
  firmwareless.capability =
      rocjitsu::kmd::effective_topology_for(firmwareless.gfx_target_version,
                                            firmwareless.capability, firmwareless.capability2,
                                            firmwareless.debug_prop, firmwareless.revision_id)
          .capability &
      ~static_cast<uint32_t>(HSA_CAP_TRAP_DEBUG_FIRMWARE_SUPPORTED);
  ASSERT_TRUE(driver.setup_topology(devices, soc_->num_xcds()));
  ASSERT_GE(driver.open(), 0);
  const uint32_t pid = driver.local_process_id();
  auto process = driver.find_process(pid);
  ASSERT_NE(process, nullptr);
  process->map_pages(kKernel, code_.data(), code_.size());
  process->map_pages(kCwsr, cwsr_.data(), cwsr_.size());
  process->map_pages(kStatus, status_.data(), status_.size());
  kfd_ioctl_runtime_enable_args runtime{};
  runtime.mode_mask = KFD_RUNTIME_ENABLE_MODE_ENABLE_MASK;
  ASSERT_EQ(driver.ioctl(AMDKFD_IOC_RUNTIME_ENABLE, &runtime), 0);
  driver.set_interrupt_callback_for_testing([this](uint32_t, uint32_t event_id) {
    if (event_id != kStatusEventId) {
      return;
    }
    runtime_status_seen_ |= runtime_status();
    // ROCr's acknowledgement.
    std::memset(status_.data(), 0, sizeof(uint64_t));
  });

  const int notifier = make_debug_fd();
  ASSERT_GE(notifier, 0);
  kfd_ioctl_dbg_trap_args enable{};
  enable.pid = static_cast<uint32_t>(getpid());
  enable.op = KFD_IOC_DBG_TRAP_ENABLE;
  enable.enable.dbg_fd = notifier;
  enable.enable.exception_mask = kBothViolations;
  ASSERT_EQ(driver.ioctl(AMDKFD_IOC_DBG_TRAP, &enable), 0);

  // What rocdbgapi keys supports_debugging() on.
  std::array<kfd_dbg_device_info_entry, 2> entries{};
  kfd_ioctl_dbg_trap_args snapshot{};
  snapshot.pid = static_cast<uint32_t>(getpid());
  snapshot.op = KFD_IOC_DBG_TRAP_GET_DEVICE_SNAPSHOT;
  snapshot.device_snapshot.num_devices = entries.size();
  snapshot.device_snapshot.entry_size = sizeof(kfd_dbg_device_info_entry);
  snapshot.device_snapshot.snapshot_buf_ptr = reinterpret_cast<uint64_t>(entries.data());
  ASSERT_EQ(driver.ioctl(AMDKFD_IOC_DBG_TRAP, &snapshot), 0);
  ASSERT_EQ(snapshot.device_snapshot.num_devices, entries.size());
  EXPECT_NE(entries[0].capability & HSA_CAP_TRAP_DEBUG_FIRMWARE_SUPPORTED, 0u);
  EXPECT_NE(entries[1].capability & HSA_CAP_TRAP_DEBUG_SUPPORT, 0u);
  EXPECT_EQ(entries[1].capability & HSA_CAP_TRAP_DEBUG_FIRMWARE_SUPPORTED, 0u);

  kfd_ioctl_create_queue_args create{};
  create.gpu_id = kFirmwarelessGpuId;
  create.queue_type = KFD_IOC_QUEUE_TYPE_COMPUTE_AQL;
  create.queue_percentage = 100;
  create.ring_base_address = reinterpret_cast<uint64_t>(ring_.data());
  create.ring_size = static_cast<uint32_t>(ring_.size());
  create.read_pointer_address = reinterpret_cast<uint64_t>(&read_pointer_);
  create.write_pointer_address = reinterpret_cast<uint64_t>(&write_pointer_);
  create.ctx_save_restore_address = kCwsr;
  create.ctx_save_restore_size = kCwsrSize;
  ASSERT_EQ(driver.ioctl(AMDKFD_IOC_CREATE_QUEUE, &create), 0);
  kfd_ioctl_create_event_args memory_event{};
  memory_event.event_type = KFD_IOC_EVENT_MEMORY;
  memory_event.auto_reset = 1;
  ASSERT_EQ(driver.ioctl(AMDKFD_IOC_CREATE_EVENT, &memory_event), 0);

  auto *wave = fault_a_wave_on_a_scalar_load(firmwareless_soc.get(), &driver, kKernel,
                                             create.queue_id, nullptr, kFaultVa);
  ASSERT_NE(wave, nullptr);
  kfd_event_data data{};
  data.event_id = memory_event.event_id;
  kfd_ioctl_wait_events_args wait{};
  wait.events_ptr = reinterpret_cast<uint64_t>(&data);
  wait.num_events = 1;
  wait.wait_for_all = 1;
  wait.timeout = 5000;
  ASSERT_EQ(driver.ioctl(AMDKFD_IOC_WAIT_EVENTS, &wait), 0);
  ASSERT_EQ(wait.wait_result, KFD_IOC_WAIT_RESULT_COMPLETE)
      << "the runtime never got a device fault the debugger drops";
  EXPECT_EQ(data.memory_exception_data.va, kFaultVa);
  EXPECT_EQ(data.memory_exception_data.gpu_id, kFirmwarelessGpuId);
  EXPECT_NE(runtime_status_seen_.load() & kQueueMemViol, 0u)
      << "the runtime never got the wave's memory violation";
  kfd_ioctl_dbg_trap_args query{};
  query.pid = static_cast<uint32_t>(getpid());
  query.op = KFD_IOC_DBG_TRAP_QUERY_DEBUG_EVENT;
  query.query_debug_event.exception_mask = 0;
  for (int i = 0; i < 8 && driver.ioctl(AMDKFD_IOC_DBG_TRAP, &query) == 0; ++i) {
    EXPECT_EQ(query.query_debug_event.exception_mask & kBothViolations, 0u)
        << "the debugger was told of a violation it drops";
    query.query_debug_event.exception_mask = KFD_EC_MASK(EC_QUEUE_NEW);
  }
  driver.set_interrupt_callback_for_testing(nullptr);
  driver.close();
}

// A claimed store or atomic to a readable page the GPU may not write is
// refused on protection. It must report ReadOnly, as the issued store does
// without a debugger, or ROCr reports a missing page instead.
TEST_F(KfdDebugFaultTest, ClaimedStoreToAReadOnlyPageReportsReadOnlyAndForwardsBothExceptions) {
  ASSERT_NO_FATAL_FAILURE(enable_debugger(kQueueMemViol | kDeviceMemViol));
  ASSERT_NO_FATAL_FAILURE(create_queue());
  const uint32_t event = create_memory_event();
  const uint64_t va = read_only_va();
  auto *wave =
      fault_a_wave_on_a_scalar_access(soc_, driver_, kKernel, create_.queue_id, all_cus().front(),
                                      va, /*single_step=*/false, kScalarStore);
  ASSERT_NE(wave, nullptr);
  ASSERT_TRUE(wave->debug_stopped());
  kfd_hsa_memory_exception_data data{};
  uint32_t size = sizeof(data);
  ASSERT_EQ(query_device_fault(&data, size, false), 0);
  EXPECT_EQ(data.va, va);
  EXPECT_EQ(data.failure.ReadOnly, 1u);
  EXPECT_EQ(data.failure.NotPresent, 0u);

  // rocdbgapi resumes a wave stopped on a memory violation with both bits.
  // The device bit signals the memory event; only the queue bit reaches the
  // queue's status word.
  ASSERT_EQ(send_runtime_event(kDeviceMemViol | kQueueMemViol, create_.queue_id), 0);
  const auto forwarded = take_memory_event(event);
  ASSERT_TRUE(forwarded);
  EXPECT_EQ(forwarded->va, va);
  EXPECT_EQ(forwarded->failure.ReadOnly, 1u);
  EXPECT_EQ(forwarded->failure.NotPresent, 0u);
  EXPECT_EQ(runtime_status(), kQueueMemViol);
}

TEST_F(KfdDebugFaultTest, ClaimedAtomicToAReadOnlyPageReportsReadOnly) {
  ASSERT_NO_FATAL_FAILURE(enable_debugger(kQueueMemViol | kDeviceMemViol));
  ASSERT_NO_FATAL_FAILURE(create_queue());
  const uint64_t va = read_only_va();
  auto *wave =
      fault_a_wave_on_a_scalar_access(soc_, driver_, kKernel, create_.queue_id, all_cus().front(),
                                      va, /*single_step=*/false, kScalarAtomic);
  ASSERT_NE(wave, nullptr);
  ASSERT_TRUE(wave->debug_stopped());
  kfd_hsa_memory_exception_data data{};
  uint32_t size = sizeof(data);
  ASSERT_EQ(query_device_fault(&data, size, false), 0);
  EXPECT_EQ(data.va, va);
  EXPECT_EQ(data.failure.ReadOnly, 1u);
  EXPECT_EQ(data.failure.NotPresent, 0u);
}

// The VM's fault report keeps the access kind: a write or atomic refused on a
// readable page is ReadOnly, and anything else is NotPresent.
TEST_F(KfdDebugFaultTest, ProbedWriteToAReadOnlyPageReportsReadOnly) {
  ASSERT_NO_FATAL_FAILURE(create_queue());
  const uint32_t event = create_memory_event();
  const uint64_t va = read_only_va();
  const auto access = soc_->gpu_vm().snapshot_vmid(driver_->local_process_id());
  ASSERT_TRUE(access);
  using rocjitsu::amdgpu::VmAccessKind;
  using rocjitsu::amdgpu::VmAccessOutcome;
  for (const VmAccessKind kind : {VmAccessKind::Write, VmAccessKind::Atomic}) {
    ASSERT_EQ(access->probe(va, sizeof(uint32_t), kind), VmAccessOutcome::Faulted);
    const auto signalled = wait_memory_event(event);
    ASSERT_TRUE(signalled);
    EXPECT_EQ(signalled->va, va);
    EXPECT_EQ(signalled->failure.ReadOnly, 1u);
    EXPECT_EQ(signalled->failure.NotPresent, 0u);
  }
  ASSERT_EQ(access->probe(kFaultVa, sizeof(uint32_t), VmAccessKind::Write),
            VmAccessOutcome::Faulted);
  const auto unmapped = wait_memory_event(event);
  ASSERT_TRUE(unmapped);
  EXPECT_EQ(unmapped->va, kFaultVa);
  EXPECT_EQ(unmapped->failure.ReadOnly, 0u);
  EXPECT_EQ(unmapped->failure.NotPresent, 1u);
}

// Between MSG_INTERRUPT and s_rfe, ROCr runs with the handler's EXEC while
// the debugger inspects the interrupted EXEC through CWSR. A debugger edit
// takes effect when the handler returns. An unchanged CWSR preserves its live EXEC.
void KfdIoctlTest::check_cwsr_handler_exec(bool edit) {
  constexpr uint64_t kKernelAddress = 0x600400000ULL;
  constexpr uint64_t kTrapHandlerAddress = 0x600480000ULL;
  constexpr uint64_t kCwsrAddress = 0x600500000ULL;
  constexpr uint32_t kCwsrSize = 0x40000;
  constexpr uint32_t kSTrapBreakpoint = 0xBF920001u;
  constexpr uint32_t kSEndpgm = 0xBF810000u;
  // Lanes 0, 2 and 4 of a five-lane wave: the shape gdb.rocm/lane-info.exp
  // produces, where half the lanes have converged out of the divergent branch.
  constexpr uint64_t kInterruptedExec = 0x15ULL;
  constexpr uint64_t kHandlerExec = 0xFFFFFFFFULL;
  constexpr uint64_t kDebuggerExec = 0x1FULL;
  const auto pid = static_cast<uint32_t>(getpid());

  std::vector<uint8_t> code_page(4096);
  std::vector<uint8_t> trap_handler_page(4096);
  // CREATE_QUEUE supplies this size per XCC, including empty XCC headers.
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
  enable.pid = pid;
  enable.op = KFD_IOC_DBG_TRAP_ENABLE;
  enable.enable.dbg_fd = notifier;
  enable.enable.exception_mask = KFD_EC_MASK(EC_QUEUE_WAVE_TRAP);
  ASSERT_EQ(driver_->ioctl(AMDKFD_IOC_DBG_TRAP, &enable), 0);

  kfd_ioctl_set_trap_handler_args set_handler{};
  set_handler.gpu_id = kGpuId;
  set_handler.tba_addr = kTrapHandlerAddress;
  ASSERT_EQ(driver_->ioctl(AMDKFD_IOC_SET_TRAP_HANDLER, &set_handler), 0);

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
  create.ctx_save_restore_address = kCwsrAddress;
  create.ctx_save_restore_size = kCwsrSize;
  ASSERT_EQ(driver_->ioctl(AMDKFD_IOC_CREATE_QUEUE, &create), 0);

  rocjitsu::amdgpu::ComputeUnitCore *cu = nullptr;
  soc_->for_each_cp([&](rocjitsu::amdgpu::CommandProcessor *cp) {
    if (cu == nullptr && !cp->compute_units().empty()) {
      cu = cp->compute_units().front();
    }
  });
  ASSERT_NE(cu, nullptr);
  (void)vm_write32(kKernelAddress, kSTrapBreakpoint, driver_->local_process_id());
  (void)vm_write32(kKernelAddress + 4, kSEndpgm, driver_->local_process_id());
  // The clobber stands in for the doorbell exchange the real ROCr handler runs
  // through EXEC_LO, and lands before the halt so the snapshot is taken with
  // the handler's mask live.
  const uint32_t trap_handler[] = {
      0x806C846Cu,              // s_add_u32 ttmp0, ttmp0, 4
      0x826D806Du,              // s_addc_u32 ttmp1, ttmp1, 0
      0xBEFE00FFu, 0xFFFFFFFFu, // s_mov_b32 exec_lo, 0xffffffff
      0xBEF800FFu, 0x00002000u, // s_mov_b32 ttmp12, STATUS.HALT
      0xBF900001u,              // s_sendmsg sendmsg(MSG_INTERRUPT)
      0xB978F802u,              // s_setreg_b32 hwreg(HW_REG_STATUS), ttmp12
      0xBE801F6Cu,              // s_rfe_b64 ttmp[0:1]
  };
  for (uint32_t i = 0; i < std::size(trap_handler); ++i) {
    (void)vm_write32(kTrapHandlerAddress + i * 4, trap_handler[i], driver_->local_process_id());
  }

  auto *wave = cu->dispatch_wf(/*wg_id=*/0, kKernelAddress, /*sgprs=*/16, /*vgprs=*/4);
  ASSERT_NE(wave, nullptr);
  wave->set_process_id(driver_->local_process_id());
  wave->set_queue_id(create.queue_id);
  wave->set_dispatch_id(7);
  wave->set_exec(kInterruptedExec);

  // Consume EC_QUEUE_NEW the way rocdbgapi does at attach; until it is cleared
  // the queue reads as invalid and cannot be suspended.
  kfd_queue_snapshot_entry snapshot_entry{};
  kfd_ioctl_dbg_trap_args snapshot{};
  snapshot.pid = pid;
  snapshot.op = KFD_IOC_DBG_TRAP_GET_QUEUE_SNAPSHOT;
  snapshot.queue_snapshot.exception_mask = KFD_EC_MASK(EC_QUEUE_NEW);
  snapshot.queue_snapshot.snapshot_buf_ptr = reinterpret_cast<uint64_t>(&snapshot_entry);
  snapshot.queue_snapshot.num_queues = 1;
  snapshot.queue_snapshot.entry_size = sizeof(snapshot_entry);
  ASSERT_EQ(driver_->ioctl(AMDKFD_IOC_DBG_TRAP, &snapshot), 0);

  // Suspend after MSG_INTERRUPT, while the handler still owns the live mask.
  // At s_rfe a pending debugger edit takes effect and the wave leaves the handler.
  for (uint32_t i = 0; i < 10 && !wave->trap_interrupt_sent(); ++i) {
    cu->step();
  }
  ASSERT_TRUE(wave->trap_interrupt_sent());
  ASSERT_TRUE(wave->in_trap_handler());
  ASSERT_EQ(wave->exec(), kHandlerExec);

  uint32_t queue_id = create.queue_id;
  kfd_ioctl_dbg_trap_args control{};
  control.pid = pid;
  control.op = KFD_IOC_DBG_TRAP_SUSPEND_QUEUES;
  control.suspend_queues.queue_array_ptr = reinterpret_cast<uint64_t>(&queue_id);
  control.suspend_queues.num_queues = 1;
  control.suspend_queues.exception_mask = KFD_EC_MASK(EC_QUEUE_WAVE_TRAP);
  ASSERT_EQ(driver_->ioctl(AMDKFD_IOC_DBG_TRAP, &control), 1);

  std::vector<rocjitsu::kmd::CwsrWaveState> states(1);
  states[0].num_sgprs = 16;
  states[0].num_vgprs = 4;
  ASSERT_TRUE(rocjitsu::kmd::deserialize_queue_cwsr(
      kCwsrAddress, kCwsrSize, states,
      [&](uint64_t address) { return vm_read32(address, driver_->local_process_id()); },
      rocjitsu::IsaFamily::Cdna4));
  // The debugger sees the application's lanes, and the live register is
  // untouched by having published them.
  EXPECT_EQ(states[0].exec, kInterruptedExec);
  EXPECT_EQ(wave->exec(), kHandlerExec);

  if (edit) {
    states[0].exec = kDebuggerExec;
  }
  ASSERT_TRUE(rocjitsu::kmd::serialize_queue_cwsr(
                  kCwsrAddress, kCwsrSize, states,
                  [&](uint64_t address, uint32_t value) {
                    (void)vm_write32(address, value, driver_->local_process_id());
                  },
                  rocjitsu::IsaFamily::Cdna4)
                  .ok);
  control.op = KFD_IOC_DBG_TRAP_RESUME_QUEUES;
  control.resume_queues.queue_array_ptr = reinterpret_cast<uint64_t>(&queue_id);
  control.resume_queues.num_queues = 1;
  ASSERT_EQ(driver_->ioctl(AMDKFD_IOC_DBG_TRAP, &control), 1);

  // The edit went to the shadow, so the handler is still running under its own
  // mask and only installs the debugger's on s_rfe.
  EXPECT_EQ(wave->exec(), kHandlerExec);

  // STATUS is the same contract and the costlier half. Step the s_setreg that
  // raises STATUS.HALT -- the handler announcing it wants the wave kept stopped
  // -- and take another snapshot before s_rfe consumes it.
  constexpr uint32_t kStatusHalt = 1u << 13;
  cu->step();
  ASSERT_TRUE(wave->in_trap_handler());
  ASSERT_NE(wave->status_raw() & kStatusHalt, 0u);

  control.op = KFD_IOC_DBG_TRAP_SUSPEND_QUEUES;
  control.suspend_queues.queue_array_ptr = reinterpret_cast<uint64_t>(&queue_id);
  control.suspend_queues.num_queues = 1;
  control.suspend_queues.exception_mask = 0;
  ASSERT_EQ(driver_->ioctl(AMDKFD_IOC_DBG_TRAP, &control), 1);
  ASSERT_TRUE(rocjitsu::kmd::deserialize_queue_cwsr(
      kCwsrAddress, kCwsrSize, states,
      [&](uint64_t address) { return vm_read32(address, driver_->local_process_id()); },
      rocjitsu::IsaFamily::Cdna4));
  // The wave has not stopped for the debugger yet -- the handler has only asked
  // -- so the record describes it as running, exactly as it did before.
  EXPECT_FALSE(states[0].wave_stopped);
  ASSERT_TRUE(rocjitsu::kmd::serialize_queue_cwsr(
                  kCwsrAddress, kCwsrSize, states,
                  [&](uint64_t address, uint32_t value) {
                    (void)vm_write32(address, value, driver_->local_process_id());
                  },
                  rocjitsu::IsaFamily::Cdna4)
                  .ok);
  control.op = KFD_IOC_DBG_TRAP_RESUME_QUEUES;
  control.resume_queues.queue_array_ptr = reinterpret_cast<uint64_t>(&queue_id);
  control.resume_queues.num_queues = 1;
  ASSERT_EQ(driver_->ioctl(AMDKFD_IOC_DBG_TRAP, &control), 1);
  // Applying that record must not take the handler's HALT away. It used to, and
  // s_rfe then resumed a wave the debugger was expecting to catch.
  EXPECT_NE(wave->status_raw() & kStatusHalt, 0u);

  for (uint32_t i = 0; i < 4 && wave->in_trap_handler(); ++i) {
    cu->step();
  }
  EXPECT_FALSE(wave->in_trap_handler());
  EXPECT_TRUE(wave->debug_halted());
  EXPECT_EQ(wave->exec(), edit ? kDebuggerExec : kHandlerExec);
}

TEST_F(KfdIoctlTest, DbgTrapCwsrShadowsTrapHandlerRegistersAndRoutesDebuggerEdits) {
  check_cwsr_handler_exec(true);
}

TEST_F(KfdIoctlTest, DbgTrapUneditedCwsrLeavesTheHandlersExecAtReturn) {
  check_cwsr_handler_exec(false);
}

TEST_F(KfdIoctlTest, DbgTrapRejectedBreakpointDoesNotRetainAStaleEvent) {
  constexpr uint64_t kKernelAddress = 0x600000000ULL;
  constexpr uint64_t kTrapHandlerAddress = 0x600080000ULL;
  constexpr uint64_t kCwsrAddress = 0x600100000ULL;
  constexpr uint32_t kCwsrSize = 0x40000;
  constexpr uint32_t kSTrapBreakpoint = 0xBF920001u;
  constexpr uint32_t kSNop = 0xBF800000u;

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
  enable.enable.exception_mask = KFD_EC_MASK(EC_QUEUE_WAVE_TRAP);
  ASSERT_EQ(driver_->ioctl(AMDKFD_IOC_DBG_TRAP, &enable), 0);

  kfd_ioctl_set_trap_handler_args set_handler{};
  set_handler.gpu_id = kGpuId;
  set_handler.tba_addr = kTrapHandlerAddress;
  ASSERT_EQ(driver_->ioctl(AMDKFD_IOC_SET_TRAP_HANDLER, &set_handler), 0);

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
  (void)vm_write32(kKernelAddress, kSTrapBreakpoint, driver_->local_process_id());
  for (uint32_t offset = sizeof(uint32_t); offset < 16 * sizeof(uint32_t);
       offset += sizeof(uint32_t)) {
    (void)vm_write32(kKernelAddress + offset, kSNop, driver_->local_process_id());
  }
  const uint32_t trap_handler[] = {
      0x806C846Cu,              // s_add_u32 ttmp0, ttmp0, 4
      0x826D806Du,              // s_addc_u32 ttmp1, ttmp1, 0
      0xBEF800FFu, 0x00002000u, // s_mov_b32 ttmp12, STATUS.HALT
      0xBF900001u,              // s_sendmsg sendmsg(MSG_INTERRUPT)
      0xB978F802u,              // s_setreg_b32 hwreg(HW_REG_STATUS), ttmp12
      0xBE801F6Cu,              // s_rfe_b64 ttmp[0:1]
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

  // Lose the subscription after the trap was claimed. An ordinary breakpoint
  // has no ROCr exception to route, so rolling its HALT back must also discard
  // its debugger-only status rather than expose a trap after the wave advances.
  driver_->set_debug_event_claim_mask_for_testing(0);
  for (uint32_t step = 0; step < 16 && (wave->in_trap_handler() || wave->pc <= kKernelAddress + 4);
       ++step) {
    cu->step();
  }
  EXPECT_FALSE(wave->in_trap_handler());
  EXPECT_FALSE(wave->debug_halted());
  EXPECT_FALSE(wave->is_halted());
  EXPECT_GT(wave->pc, kKernelAddress + 4);

  uint64_t notifications = 0;
  EXPECT_EQ(::read(notifier, &notifications, sizeof(notifications)), -1);
  EXPECT_EQ(errno, EAGAIN);
  kfd_ioctl_dbg_trap_args exceptions{};
  exceptions.pid = static_cast<uint32_t>(getpid());
  exceptions.op = KFD_IOC_DBG_TRAP_SET_EXCEPTIONS_ENABLED;
  exceptions.set_exceptions_enabled.exception_mask = KFD_EC_MASK(EC_QUEUE_WAVE_TRAP);
  ASSERT_EQ(driver_->ioctl(AMDKFD_IOC_DBG_TRAP, &exceptions), 0);
  EXPECT_EQ(::read(notifier, &notifications, sizeof(notifications)), -1);
  EXPECT_EQ(errno, EAGAIN);

  kfd_ioctl_dbg_trap_args query{};
  query.pid = static_cast<uint32_t>(getpid());
  query.op = KFD_IOC_DBG_TRAP_QUERY_DEBUG_EVENT;
  query.query_debug_event.exception_mask = KFD_EC_MASK(EC_QUEUE_WAVE_TRAP);
  EXPECT_EQ(driver_->ioctl(AMDKFD_IOC_DBG_TRAP, &query), -EAGAIN);
}

TEST_F(KfdIoctlTest, DbgTrapFailedNotifierWriteRollsBackSingleStep) {
  constexpr uint64_t kKernelAddress = 0x600000000ULL;
  constexpr uint64_t kCwsrAddress = 0x600100000ULL;
  constexpr uint32_t kCwsrSize = 0x40000;
  constexpr uint32_t kSNop = 0xBF800000u;
  constexpr uint32_t kTrapAfterInst = 1u << 25;

  std::vector<uint8_t> code_page(4096);
  std::vector<uint8_t> cwsr(static_cast<size_t>(kCwsrSize) * soc_->num_xcds());
  auto process = driver_->find_process(driver_->local_process_id());
  ASSERT_NE(process, nullptr);
  process->map_pages(kKernelAddress, code_page.data(), code_page.size());
  process->map_pages(kCwsrAddress, cwsr.data(), cwsr.size());

  kfd_ioctl_runtime_enable_args runtime{};
  runtime.mode_mask = KFD_RUNTIME_ENABLE_MODE_ENABLE_MASK;
  ASSERT_EQ(driver_->ioctl(AMDKFD_IOC_RUNTIME_ENABLE, &runtime), 0);

  // ENABLE accepts a live writable descriptor. /dev/full satisfies that
  // contract but deterministically refuses the later notification write.
  const int failing_notifier = ::open("/dev/full", O_WRONLY | O_CLOEXEC | O_NONBLOCK);
  ASSERT_GE(failing_notifier, 0);
  debug_fds_.push_back(failing_notifier);
  kfd_ioctl_dbg_trap_args enable{};
  enable.pid = static_cast<uint32_t>(getpid());
  enable.op = KFD_IOC_DBG_TRAP_ENABLE;
  enable.enable.dbg_fd = failing_notifier;
  enable.enable.exception_mask = KFD_EC_MASK(EC_QUEUE_WAVE_TRAP);
  ASSERT_EQ(driver_->ioctl(AMDKFD_IOC_DBG_TRAP, &enable), 0);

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
  (void)vm_write32(kKernelAddress, kSNop, driver_->local_process_id());
  (void)vm_write32(kKernelAddress + sizeof(uint32_t), kSNop, driver_->local_process_id());
  auto *wave = cu->dispatch_wf(/*wg_id=*/0, kKernelAddress, /*sgprs=*/16, /*vgprs=*/4);
  ASSERT_NE(wave, nullptr);
  wave->set_process_id(driver_->local_process_id());
  wave->set_queue_id(create.queue_id);
  wave->set_dispatch_id(7);
  wave->set_debug_single_step(true);

  cu->step();
  EXPECT_EQ(wave->pc, kKernelAddress + sizeof(uint32_t));
  EXPECT_FALSE(wave->debug_halted());
  EXPECT_FALSE(wave->debug_single_step());
  EXPECT_EQ(wave->trapsts() & kTrapAfterInst, 0u);

  kfd_ioctl_dbg_trap_args query{};
  query.pid = static_cast<uint32_t>(getpid());
  query.op = KFD_IOC_DBG_TRAP_QUERY_DEBUG_EVENT;
  query.query_debug_event.exception_mask = KFD_EC_MASK(EC_QUEUE_WAVE_TRAP);
  EXPECT_EQ(driver_->ioctl(AMDKFD_IOC_DBG_TRAP, &query), -EAGAIN);

  // Retained events are not rolled back when their wakeup fails, but the mask
  // transition that attempted the wakeup must report the descriptor error.
  kfd_ioctl_dbg_trap_args exceptions{};
  exceptions.pid = static_cast<uint32_t>(getpid());
  exceptions.op = KFD_IOC_DBG_TRAP_SET_EXCEPTIONS_ENABLED;
  exceptions.set_exceptions_enabled.exception_mask = 0;
  ASSERT_EQ(driver_->ioctl(AMDKFD_IOC_DBG_TRAP, &exceptions), 0);
  constexpr uint64_t kRetainedException = KFD_EC_MASK(EC_QUEUE_WAVE_MEMORY_VIOLATION);
  EXPECT_FALSE(driver_->notify_debug_event_for_testing(create.queue_id, kRetainedException,
                                                       /*retain_on_rejection=*/true));
  exceptions.set_exceptions_enabled.exception_mask = kRetainedException;
  // Stop retries before this failed write commits so QUERY cannot race a new
  // pending notification claim that temporarily hides the retained event.
  driver_->set_debug_notification_result_hook_for_testing([this](bool delivered) {
    EXPECT_FALSE(delivered);
    driver_->set_debug_notifier_dup_error_for_testing(EMFILE);
  });
  EXPECT_EQ(driver_->ioctl(AMDKFD_IOC_DBG_TRAP, &exceptions), -ENOSPC);
  driver_->set_debug_notification_result_hook_for_testing({});

  query.query_debug_event.exception_mask = kRetainedException;
  ASSERT_EQ(driver_->ioctl(AMDKFD_IOC_DBG_TRAP, &query), 0);
  EXPECT_EQ(query.query_debug_event.queue_id, create.queue_id);
  EXPECT_EQ(query.query_debug_event.exception_mask, kRetainedException);
  driver_->set_debug_notifier_dup_error_for_testing(std::nullopt);

  // A failed notifier duplicate is just as observable as a failed write.
  exceptions.set_exceptions_enabled.exception_mask = 0;
  ASSERT_EQ(driver_->ioctl(AMDKFD_IOC_DBG_TRAP, &exceptions), 0);
  EXPECT_FALSE(driver_->notify_debug_event_for_testing(create.queue_id, kRetainedException,
                                                       /*retain_on_rejection=*/true));
  driver_->set_debug_notifier_dup_error_for_testing(EMFILE);
  exceptions.set_exceptions_enabled.exception_mask = kRetainedException;
  EXPECT_EQ(driver_->ioctl(AMDKFD_IOC_DBG_TRAP, &exceptions), -EMFILE);
  query.query_debug_event.exception_mask = kRetainedException;
  ASSERT_EQ(driver_->ioctl(AMDKFD_IOC_DBG_TRAP, &query), 0);
  EXPECT_EQ(query.query_debug_event.queue_id, create.queue_id);
  EXPECT_EQ(query.query_debug_event.exception_mask, kRetainedException);
  driver_->set_debug_notifier_dup_error_for_testing(std::nullopt);
}

TEST_F(KfdIoctlTest, ConcurrentNotifierFailureCannotEraseSuccessfulPublication) {
  constexpr uint64_t kCwsrAddress = 0x600100000ULL;
  constexpr uint32_t kCwsrSize = 0x40000;
  constexpr uint64_t kWaveTrap = KFD_EC_MASK(EC_QUEUE_WAVE_TRAP);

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
  const uint64_t saturated = std::numeric_limits<uint64_t>::max() - 1;
  ASSERT_EQ(::write(notifier, &saturated, sizeof(saturated)),
            static_cast<ssize_t>(sizeof(saturated)));

  kfd_ioctl_dbg_trap_args enable{};
  enable.pid = static_cast<uint32_t>(getpid());
  enable.op = KFD_IOC_DBG_TRAP_ENABLE;
  enable.enable.dbg_fd = notifier;
  enable.enable.exception_mask = kWaveTrap;
  ASSERT_EQ(driver_->ioctl(AMDKFD_IOC_DBG_TRAP, &enable), 0);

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

  std::mutex hook_mutex;
  std::condition_variable hook_cv;
  bool failed_write_paused = false;
  bool release_failed_write = false;
  bool hook_timed_out = false;
  driver_->set_debug_notification_result_hook_for_testing([&](bool delivered) {
    if (delivered) {
      return;
    }
    std::unique_lock<std::mutex> lock(hook_mutex);
    failed_write_paused = true;
    hook_cv.notify_all();
    if (!hook_cv.wait_for(lock, std::chrono::seconds(1), [&] { return release_failed_write; })) {
      hook_timed_out = true;
    }
  });

  auto failed = std::async(std::launch::async, [&] {
    return driver_->notify_debug_event_for_testing(create.queue_id, kWaveTrap,
                                                   /*retain_on_rejection=*/false);
  });
  {
    std::unique_lock<std::mutex> lock(hook_mutex);
    if (!hook_cv.wait_for(lock, std::chrono::seconds(1), [&] { return failed_write_paused; })) {
      release_failed_write = true;
      hook_cv.notify_all();
      lock.unlock();
      failed.wait();
      driver_->set_debug_notification_result_hook_for_testing({});
      FAIL() << "failed notifier write did not reach its pre-rollback hook";
    }
  }

  uint64_t drained = 0;
  ASSERT_EQ(::read(notifier, &drained, sizeof(drained)), static_cast<ssize_t>(sizeof(drained)));
  EXPECT_EQ(drained, saturated);
  EXPECT_TRUE(driver_->notify_debug_event_for_testing(create.queue_id, kWaveTrap,
                                                      /*retain_on_rejection=*/false));
  uint64_t notifications = 0;
  ASSERT_EQ(::read(notifier, &notifications, sizeof(notifications)),
            static_cast<ssize_t>(sizeof(notifications)));
  EXPECT_EQ(notifications, 1u);

  {
    std::lock_guard<std::mutex> lock(hook_mutex);
    release_failed_write = true;
    hook_cv.notify_all();
  }
  EXPECT_FALSE(failed.get());
  EXPECT_FALSE(hook_timed_out);
  driver_->set_debug_notification_result_hook_for_testing({});

  kfd_ioctl_dbg_trap_args query{};
  query.pid = static_cast<uint32_t>(getpid());
  query.op = KFD_IOC_DBG_TRAP_QUERY_DEBUG_EVENT;
  query.query_debug_event.exception_mask = kWaveTrap;
  ASSERT_EQ(driver_->ioctl(AMDKFD_IOC_DBG_TRAP, &query), 0);
  EXPECT_EQ(query.query_debug_event.queue_id, create.queue_id);
  EXPECT_EQ(query.query_debug_event.exception_mask, kWaveTrap);
}

TEST_F(KfdIoctlTest, DbgTrapSingleStepReportsWhilePeerWaveRuns) {
  constexpr uint64_t kSteppingAddress = 0x600200000ULL;
  constexpr uint64_t kPeerAddress = 0x600201000ULL;
  constexpr uint64_t kCwsrAddress = 0x600300000ULL;
  constexpr uint32_t kCwsrSize = 0x40000;
  constexpr uint32_t kSNop = 0xBF800000u;
  constexpr uint32_t kModeDebugEn = 1u << 11;
  constexpr uint32_t kTrapAfterInst = 1u << 25;
  constexpr uint32_t kStepCount = 5;
  constexpr uint64_t kSteppingWaveId = 0x123456789ABCDEF0ULL;

  std::vector<uint8_t> stepping_code(4096);
  std::vector<uint8_t> peer_code(4096);
  std::vector<uint8_t> cwsr(static_cast<size_t>(kCwsrSize) * soc_->num_xcds());
  auto process = driver_->find_process(driver_->local_process_id());
  ASSERT_NE(process, nullptr);
  process->map_pages(kSteppingAddress, stepping_code.data(), stepping_code.size());
  process->map_pages(kPeerAddress, peer_code.data(), peer_code.size());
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
  uint64_t read_pointer = 0;
  uint64_t write_pointer = 0;
  kfd_ioctl_create_queue_args create{};
  create.gpu_id = kGpuId;
  create.queue_type = KFD_IOC_QUEUE_TYPE_COMPUTE_AQL;
  create.queue_percentage = 100;
  create.ring_base_address = reinterpret_cast<uint64_t>(ring.data());
  create.ring_size = static_cast<uint32_t>(ring.size());
  create.read_pointer_address = reinterpret_cast<uint64_t>(&read_pointer);
  create.write_pointer_address = reinterpret_cast<uint64_t>(&write_pointer);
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

  for (uint32_t step = 0; step <= kStepCount; ++step) {
    (void)vm_write32(kSteppingAddress + step * sizeof(uint32_t), kSNop,
                     driver_->local_process_id());
    (void)vm_write32(kPeerAddress + step * sizeof(uint32_t), kSNop, driver_->local_process_id());
  }

  auto *stepping = cu->dispatch_wf(/*wg_id=*/0, kSteppingAddress, /*sgprs=*/16, /*vgprs=*/4);
  auto *peer = cu->dispatch_wf(/*wg_id=*/1, kPeerAddress, /*sgprs=*/16, /*vgprs=*/4);
  ASSERT_NE(stepping, nullptr);
  ASSERT_NE(peer, nullptr);
  for (auto *wave : {stepping, peer}) {
    wave->set_process_id(driver_->local_process_id());
    wave->set_queue_id(create.queue_id);
    wave->set_dispatch_id(7);
  }
  stepping->set_debug_single_step(true);

  // Lose the debugger subscription at the exact claim-to-publication
  // boundary. The completed step is still consumed, but its unpublished stop
  // must be rolled back so the wave remains runnable and invisible to the
  // debugger.
  kfd_ioctl_dbg_trap_args exceptions{};
  exceptions.pid = static_cast<uint32_t>(getpid());
  exceptions.op = KFD_IOC_DBG_TRAP_SET_EXCEPTIONS_ENABLED;
  driver_->set_debug_event_claim_mask_for_testing(0);
  cu->step();
  EXPECT_EQ(stepping->pc, kSteppingAddress + sizeof(uint32_t));
  EXPECT_FALSE(stepping->debug_halted());
  EXPECT_FALSE(stepping->debug_single_step());
  EXPECT_EQ(stepping->trapsts() & kTrapAfterInst, 0u);
  EXPECT_EQ(peer->pc, kPeerAddress + sizeof(uint32_t));
  uint64_t rejected_notifications = 0;
  EXPECT_EQ(::read(notifier, &rejected_notifications, sizeof(rejected_notifications)), -1);
  EXPECT_EQ(errno, EAGAIN);
  kfd_ioctl_dbg_trap_args rejected_query{};
  rejected_query.pid = static_cast<uint32_t>(getpid());
  rejected_query.op = KFD_IOC_DBG_TRAP_QUERY_DEBUG_EVENT;
  EXPECT_EQ(driver_->ioctl(AMDKFD_IOC_DBG_TRAP, &rejected_query), -EAGAIN);

  exceptions.set_exceptions_enabled.exception_mask = KFD_EC_MASK(EC_QUEUE_WAVE_TRAP);
  ASSERT_EQ(driver_->ioctl(AMDKFD_IOC_DBG_TRAP, &exceptions), 0);

  // Single-step is a synthetic debugger-only stop. Losing the subscription
  // rolls it back, so re-enabling the mask must not surface a stale event for
  // a wave that has continued past the reported PC.
  uint64_t retained_notifications = 0;
  EXPECT_EQ(::read(notifier, &retained_notifications, sizeof(retained_notifications)), -1);
  EXPECT_EQ(errno, EAGAIN);
  rejected_query.query_debug_event.exception_mask = KFD_EC_MASK(EC_QUEUE_WAVE_TRAP);
  EXPECT_EQ(driver_->ioctl(AMDKFD_IOC_DBG_TRAP, &rejected_query), -EAGAIN);

  stepping->set_debug_single_step(true);

  for (uint32_t step = 0; step < kStepCount; ++step) {
    cu->step();

    EXPECT_TRUE(stepping->debug_halted());
    EXPECT_EQ(stepping->pc, kSteppingAddress + (step + 2) * sizeof(uint32_t));
    EXPECT_FALSE(peer->debug_halted());
    EXPECT_EQ(peer->pc, kPeerAddress + (step + 2) * sizeof(uint32_t));

    uint64_t notifications = 0;
    ASSERT_EQ(::read(notifier, &notifications, sizeof(notifications)),
              static_cast<ssize_t>(sizeof(notifications)))
        << strerror(errno);
    EXPECT_EQ(notifications, 1u);

    kfd_ioctl_dbg_trap_args query{};
    query.pid = static_cast<uint32_t>(getpid());
    query.op = KFD_IOC_DBG_TRAP_QUERY_DEBUG_EVENT;
    query.query_debug_event.exception_mask = 0;
    ASSERT_EQ(driver_->ioctl(AMDKFD_IOC_DBG_TRAP, &query), 0);
    EXPECT_EQ(query.query_debug_event.queue_id, create.queue_id);
    EXPECT_NE(query.query_debug_event.exception_mask & KFD_EC_MASK(EC_QUEUE_WAVE_TRAP), 0u);

    // A single-step trap signals an interrupt; it does not implicitly save the
    // queue. The debugger's explicit suspension below is the publication point.
    EXPECT_EQ(vm_read32(kCwsrAddress, driver_->local_process_id()), 0u);

    uint32_t queue_id = create.queue_id;
    kfd_ioctl_dbg_trap_args control{};
    control.pid = static_cast<uint32_t>(getpid());
    control.op = KFD_IOC_DBG_TRAP_SUSPEND_QUEUES;
    control.suspend_queues.queue_array_ptr = reinterpret_cast<uint64_t>(&queue_id);
    control.suspend_queues.num_queues = 1;
    control.suspend_queues.exception_mask = KFD_EC_MASK(EC_QUEUE_WAVE_TRAP);
    ASSERT_EQ(driver_->ioctl(AMDKFD_IOC_DBG_TRAP, &control), 1);
    EXPECT_EQ(vm_read32(kCwsrAddress, driver_->local_process_id()), 0x100u);

    // Model rocdbgapi selecting this wave for another scheduler-locked step.
    // Its CWSR writes are consumed by RESUME_QUEUES each cycle.
    std::vector<rocjitsu::kmd::CwsrWaveState> states(2);
    for (auto &state : states) {
      state.num_sgprs = 16;
      state.num_vgprs = 4;
    }
    ASSERT_TRUE(rocjitsu::kmd::deserialize_queue_cwsr(
        kCwsrAddress, kCwsrSize, states,
        [&](uint64_t address) { return vm_read32(address, driver_->local_process_id()); },
        rocjitsu::IsaFamily::Cdna4));
    auto selected = std::ranges::find_if(states, [&](const auto &state) {
      return step == 0 ? state.group_ids[0] == 0 && state.wave_in_group == 0
                       : state.wave_id == kSteppingWaveId;
    });
    ASSERT_NE(selected, states.end());
    EXPECT_EQ(selected->pc, kSteppingAddress + (step + 2) * sizeof(uint32_t));
    selected->wave_id = kSteppingWaveId;
    if (step != 0) {
      selected->queue_packet_id = 100 + step;
      selected->group_ids = {200 + step, 300 + step, 400 + step};
      selected->wave_in_group = 10 + step;
    }
    selected->wave_stopped = false;
    selected->mode |= kModeDebugEn;
    selected->trapsts &= ~kTrapAfterInst;
    ASSERT_TRUE(rocjitsu::kmd::serialize_queue_cwsr(
                    kCwsrAddress, kCwsrSize, states,
                    [&](uint64_t address, uint32_t value) {
                      (void)vm_write32(address, value, driver_->local_process_id());
                    },
                    rocjitsu::IsaFamily::Cdna4)
                    .ok);
    control.op = KFD_IOC_DBG_TRAP_RESUME_QUEUES;
    control.resume_queues.queue_array_ptr = reinterpret_cast<uint64_t>(&queue_id);
    control.resume_queues.num_queues = 1;
    ASSERT_EQ(driver_->ioctl(AMDKFD_IOC_DBG_TRAP, &control), 1);
    EXPECT_EQ(stepping->debug_wave_id(), kSteppingWaveId);
    if (step != 0) {
      EXPECT_EQ(stepping->queue_packet_id(), 100 + step);
    }
    EXPECT_TRUE(stepping->debug_single_step());
    EXPECT_FALSE(stepping->debug_halted());
    EXPECT_FALSE(peer->debug_halted());

    if (step + 1 == kStepCount) {
      control = {};
      control.pid = static_cast<uint32_t>(getpid());
      control.op = KFD_IOC_DBG_TRAP_SUSPEND_QUEUES;
      control.suspend_queues.queue_array_ptr = reinterpret_cast<uint64_t>(&queue_id);
      control.suspend_queues.num_queues = 1;
      ASSERT_EQ(driver_->ioctl(AMDKFD_IOC_DBG_TRAP, &control), 1);
      ASSERT_TRUE(rocjitsu::kmd::deserialize_queue_cwsr(
          kCwsrAddress, kCwsrSize, states,
          [&](uint64_t address) { return vm_read32(address, driver_->local_process_id()); },
          rocjitsu::IsaFamily::Cdna4));
      auto stopped_peer = std::ranges::find_if(
          states, [&](const auto &state) { return state.wave_id != kSteppingWaveId; });
      ASSERT_NE(stopped_peer, states.end());
      stopped_peer->wave_stopped = true;
      stopped_peer->mode |= kModeDebugEn;
      peer->set_fatal_exception_pending(true);
      ASSERT_TRUE(rocjitsu::kmd::serialize_queue_cwsr(
                      kCwsrAddress, kCwsrSize, states,
                      [&](uint64_t address, uint32_t value) {
                        (void)vm_write32(address, value, driver_->local_process_id());
                      },
                      rocjitsu::IsaFamily::Cdna4)
                      .ok);
      control.op = KFD_IOC_DBG_TRAP_RESUME_QUEUES;
      control.resume_queues.queue_array_ptr = reinterpret_cast<uint64_t>(&queue_id);
      control.resume_queues.num_queues = 1;
      ASSERT_EQ(driver_->ioctl(AMDKFD_IOC_DBG_TRAP, &control), 1);
      EXPECT_TRUE(peer->debug_halted());
      EXPECT_TRUE(peer->debug_suspended());
      EXPECT_FALSE(peer->debug_single_step());
      bool queue_suspended = false;
      soc_->for_each_cp([&](rocjitsu::amdgpu::CommandProcessor *cp) {
        queue_suspended |=
            cp->queue_debug_suspended_for_test(create.queue_id, driver_->local_process_id());
      });
      EXPECT_TRUE(queue_suspended);
      // RESUME ends the full queue suspension even though a halted peer keeps
      // the launch gate closed. The other wave runs, so a runtime capture must
      // first explicitly pause it rather than return a partial image.
      kfd_ioctl_get_queue_wave_state_args state{};
      state.queue_id = create.queue_id;
      state.ctl_stack_address = kCwsrAddress;
      EXPECT_EQ(driver_->ioctl(AMDKFD_IOC_GET_QUEUE_WAVE_STATE, &state), -EINVAL);
    }

    // Clear the header sentinel only, so the next completion proves that
    // notification remains independent from CWSR serialization.
    (void)vm_write32(kCwsrAddress, 0, driver_->local_process_id());
  }
}

TEST_F(KfdIoctlTest, RuntimeQueryCoordinatesWithExternalDebuggerContextEdits) {
  constexpr uint32_t area_size = 0x10000;
  const size_t save_bytes = area_size * soc_->num_xcds();
  void *save = mmap(nullptr, save_bytes, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_ANONYMOUS, -1, 0);
  ASSERT_NE(save, MAP_FAILED);
  struct MappingGuard {
    void *address;
    size_t size;
    ~MappingGuard() { munmap(address, size); }
  } mapping{save, save_bytes};
  pid_t child = fork();
  ASSERT_GE(child, 0);
  if (child == 0) {
    for (;;) {
      pause();
    }
  }
  ChildProcessGuard child_guard(child);
  ASSERT_EQ(ptrace(PTRACE_ATTACH, child, nullptr, nullptr), 0);
  int child_status = 0;
  ASSERT_EQ(waitpid(child, &child_status, 0), child);
  ASSERT_TRUE(WIFSTOPPED(child_status));
  rocjitsu::SimulatedKfd daemon(*soc_, /*daemon_mode=*/true);
  const uint32_t debugger = daemon.open_process(getpid());
  const uint32_t inferior = daemon.open_process(child);
  ASSERT_NE(debugger, 0u);
  ASSERT_NE(inferior, 0u);
  auto process = daemon.find_process(inferior);
  const uint64_t context = reinterpret_cast<uint64_t>(save);
  process->map_pages(context, save, save_bytes);
  kfd_ioctl_runtime_enable_args runtime{};
  runtime.mode_mask = KFD_RUNTIME_ENABLE_MODE_ENABLE_MASK;
  ASSERT_EQ(daemon.ioctl(inferior, AMDKFD_IOC_RUNTIME_ENABLE, &runtime), 0);
  kfd_ioctl_dbg_trap_args enable{};
  enable.pid = static_cast<uint32_t>(child);
  enable.op = KFD_IOC_DBG_TRAP_ENABLE;
  enable.enable.dbg_fd = make_debug_fd();
  ASSERT_EQ(daemon_debug_enable(daemon, debugger, enable), 0);
  alignas(64) std::array<hsa_kernel_dispatch_packet_t, 64> ring{};
  uint64_t read_pointer = 0, write_pointer = 0;
  kfd_ioctl_create_queue_args create{};
  create.gpu_id = 0;
  create.queue_type = KFD_IOC_QUEUE_TYPE_COMPUTE_AQL;
  create.queue_percentage = 100;
  create.ring_base_address = reinterpret_cast<uint64_t>(ring.data());
  create.ring_size = sizeof(ring);
  create.read_pointer_address = reinterpret_cast<uint64_t>(&read_pointer);
  create.write_pointer_address = reinterpret_cast<uint64_t>(&write_pointer);
  create.ctx_save_restore_address = context;
  create.ctx_save_restore_size = area_size;
  create.ctl_stack_size = 4096;
  ASSERT_EQ(daemon.ioctl(inferior, AMDKFD_IOC_CREATE_QUEUE, &create), 0);
  kfd_queue_snapshot_entry entry{};
  kfd_ioctl_dbg_trap_args snapshot{};
  snapshot.pid = static_cast<uint32_t>(child);
  snapshot.op = KFD_IOC_DBG_TRAP_GET_QUEUE_SNAPSHOT;
  snapshot.queue_snapshot.exception_mask = KFD_EC_MASK(EC_QUEUE_NEW);
  snapshot.queue_snapshot.snapshot_buf_ptr = reinterpret_cast<uint64_t>(&entry);
  snapshot.queue_snapshot.num_queues = 1;
  snapshot.queue_snapshot.entry_size = sizeof(entry);
  ASSERT_EQ(daemon.ioctl(debugger, AMDKFD_IOC_DBG_TRAP, &snapshot), 0);
  auto *cu = soc_->xcd(0)->command_processor()->compute_units().front();
  auto *wave = cu->dispatch_wf(0, 0x12340000, 16, 4);
  ASSERT_NE(wave, nullptr);
  wave->set_process_id(inferior);
  wave->set_queue_id(create.queue_id);
  kfd_ioctl_update_queue_args update{};
  update.queue_id = create.queue_id;
  update.ring_base_address = create.ring_base_address;
  update.ring_size = create.ring_size;
  update.queue_percentage = 0;
  ASSERT_EQ(daemon.ioctl(inferior, AMDKFD_IOC_UPDATE_QUEUE, &update), 0);
  std::promise<void> query_entered, query_continue, debugger_entered;
  auto proceed = query_continue.get_future().share();
  daemon.set_queue_wave_state_hook_for_testing([&] {
    query_entered.set_value();
    proceed.wait();
  });
  kfd_ioctl_get_queue_wave_state_args state{};
  state.queue_id = create.queue_id;
  state.ctl_stack_address = context;
  auto query = std::async(std::launch::async, [&] {
    return daemon.ioctl(inferior, AMDKFD_IOC_GET_QUEUE_WAVE_STATE, &state);
  });
  const auto entered = query_entered.get_future().wait_for(std::chrono::seconds(5));
  if (entered != std::future_status::ready) {
    query_continue.set_value();
    EXPECT_EQ(query.get(), 0);
    FAIL() << "Runtime query never reached its ownership check";
    return;
  }
  uint32_t queue_id = create.queue_id;
  kfd_ioctl_dbg_trap_args control{};
  control.pid = static_cast<uint32_t>(child);
  control.op = KFD_IOC_DBG_TRAP_SUSPEND_QUEUES;
  control.suspend_queues.queue_array_ptr = reinterpret_cast<uint64_t>(&queue_id);
  control.suspend_queues.num_queues = 1;
  auto suspension = std::async(std::launch::async, [&] {
    debugger_entered.set_value();
    return daemon.ioctl(debugger, AMDKFD_IOC_DBG_TRAP, &control);
  });
  debugger_entered.get_future().wait();
  const auto suspension_status = suspension.wait_for(std::chrono::milliseconds(100));
  EXPECT_EQ(suspension_status, std::future_status::timeout);
  auto edit_pc = [&] {
    auto *bytes = static_cast<uint8_t *>(save);
    uint32_t end = 0;
    std::memcpy(&end, bytes + 8, sizeof(end));
    EXPECT_GT(end, 64u + 128u);
    if (end > 64u + 128u) {
      constexpr uint32_t edited_pc = 0x12348000;
      std::memcpy(bytes + end - 64 - 128 + 4, &edited_pc, sizeof(edited_pc));
    }
  };
  if (suspension_status == std::future_status::ready) {
    // Reproduce the old interleaving: debugger edits after the runtime checked
    // ownership, then that pending runtime publication overwrites the edit.
    EXPECT_EQ(suspension.get(), 1);
    edit_pc();
    query_continue.set_value();
    EXPECT_EQ(query.get(), 0);
  } else {
    query_continue.set_value();
    EXPECT_EQ(query.get(), 0);
    EXPECT_EQ(suspension.get(), 1);
    edit_pc();
  }
  daemon.set_queue_wave_state_hook_for_testing(nullptr);
  control.op = KFD_IOC_DBG_TRAP_RESUME_QUEUES;
  control.resume_queues.queue_array_ptr = reinterpret_cast<uint64_t>(&queue_id);
  control.resume_queues.num_queues = 1;
  EXPECT_EQ(daemon.ioctl(debugger, AMDKFD_IOC_DBG_TRAP, &control), 1);
  EXPECT_EQ(wave->pc, 0x12348000u);
  EXPECT_EQ(daemon.close(debugger), 0);
  EXPECT_EQ(daemon.close(inferior), 0);
}

TEST_F(KfdIoctlTest, DbgTrapCrossProcessEnableAuthorizedByPtrace) {
  pid_t child = fork();
  ASSERT_GE(child, 0);
  if (child == 0) {
    for (;;) {
      pause();
    }
    _exit(0);
  }
  ChildProcessGuard child_guard(child);

  rocjitsu::SimulatedKfd daemon(*soc_, /*daemon_mode=*/true);
  uint32_t debugger = daemon.open_process(getpid());
  uint32_t inferior = daemon.open_process(child);
  ASSERT_NE(debugger, 0u);
  ASSERT_NE(inferior, 0u);

  auto enable_from_debugger = [&]() {
    kfd_ioctl_dbg_trap_args en{};
    en.pid = static_cast<uint32_t>(child);
    en.op = KFD_IOC_DBG_TRAP_ENABLE;
    en.enable.dbg_fd = KFD_INVALID_FD;
    return daemon.ioctl(debugger, AMDKFD_IOC_DBG_TRAP, &en);
  };

  EXPECT_EQ(enable_from_debugger(), -EPERM);

  ASSERT_EQ(ptrace(PTRACE_ATTACH, child, nullptr, nullptr), 0) << strerror(errno);
  int status = 0;
  ASSERT_EQ(waitpid(child, &status, 0), child);
  ASSERT_TRUE(WIFSTOPPED(status));

  int dbg_fd = eventfd(0, EFD_CLOEXEC | EFD_NONBLOCK);
  ASSERT_GE(dbg_fd, 0);
  kfd_ioctl_dbg_trap_args en{};
  en.pid = static_cast<uint32_t>(child);
  en.op = KFD_IOC_DBG_TRAP_ENABLE;
  en.enable.dbg_fd = static_cast<uint32_t>(dbg_fd);
  const int enable_result = daemon_debug_enable(daemon, debugger, en);
  if (enable_result != 0) {
    close(dbg_fd);
  }
  ASSERT_EQ(enable_result, 0);

  kfd_ioctl_dbg_trap_args exceptions{};
  exceptions.pid = static_cast<uint32_t>(child);
  exceptions.op = KFD_IOC_DBG_TRAP_SET_EXCEPTIONS_ENABLED;
  exceptions.set_exceptions_enabled.exception_mask = 0x1234;
  EXPECT_EQ(daemon.ioctl(debugger, AMDKFD_IOC_DBG_TRAP, &exceptions), 0);

  EXPECT_EQ(ptrace(PTRACE_DETACH, child, nullptr, nullptr), 0);

  daemon.close(debugger);
  daemon.close(inferior);
}

// A session can be enabled before the inferior opens /dev/kfd. Once that
// inferior exits, DISABLE must release the stale session/notifier but still
// return ESRCH, matching the kernel's target-liveness check.
TEST_F(KfdIoctlTest, DbgTrapExitedTargetDisableReturnsESRCHAndReleasesSession) {
  pid_t child = fork();
  ASSERT_GE(child, 0);
  if (child == 0) {
    for (;;) {
      pause();
    }
    _exit(0);
  }
  ChildProcessGuard child_guard(child);

  rocjitsu::SimulatedKfd daemon(*soc_, /*daemon_mode=*/true);
  uint32_t debugger = daemon.open_process(getpid());
  ASSERT_NE(debugger, 0u);
  // Deliberately do NOT open_process(child): the inferior has not connected to
  // /dev/kfd, so it has no KfdProcess.

  ASSERT_EQ(ptrace(PTRACE_ATTACH, child, nullptr, nullptr), 0) << strerror(errno);
  int status = 0;
  ASSERT_EQ(waitpid(child, &status, 0), child);
  ASSERT_TRUE(WIFSTOPPED(status));

  int dbg_fd = eventfd(0, EFD_CLOEXEC | EFD_NONBLOCK);
  ASSERT_GE(dbg_fd, 0);
  kfd_ioctl_dbg_trap_args en{};
  en.pid = static_cast<uint32_t>(child);
  en.op = KFD_IOC_DBG_TRAP_ENABLE;
  en.enable.dbg_fd = static_cast<uint32_t>(dbg_fd);
  ASSERT_EQ(daemon_debug_enable(daemon, debugger, en), 0);

  ASSERT_EQ(kill(child, SIGKILL), 0);
  ASSERT_EQ(waitpid(child, &status, 0), child);

  // A pidfd distinguishes this exited target from a future process that reuses
  // its numeric pid. DISABLE reaps the stale session and owned notifier.
  kfd_ioctl_dbg_trap_args dis{};
  dis.pid = static_cast<uint32_t>(child);
  dis.op = KFD_IOC_DBG_TRAP_DISABLE;
  EXPECT_EQ(daemon.ioctl(debugger, AMDKFD_IOC_DBG_TRAP, &dis), -ESRCH);
  EXPECT_EQ(fcntl(dbg_fd, F_GETFD), -1);
  EXPECT_EQ(errno, EBADF);

  daemon.close(debugger);
}

TEST_F(KfdIoctlTest, DbgTrapIdentityChangeDuringAuthorizationReturnsESRCH) {
  pid_t child = fork();
  ASSERT_GE(child, 0);
  if (child == 0) {
    for (;;) {
      pause();
    }
  }
  ChildProcessGuard child_guard(child);

  ASSERT_EQ(ptrace(PTRACE_ATTACH, child, nullptr, nullptr), 0) << strerror(errno);
  int status = 0;
  ASSERT_EQ(waitpid(child, &status, 0), child);
  ASSERT_TRUE(WIFSTOPPED(status));

  bool hook_ran = false;
  rocjitsu::SimulatedKfd daemon(*soc_, /*daemon_mode=*/true, [&] {
    hook_ran = true;
    ASSERT_EQ(kill(child, SIGKILL), 0);
    ASSERT_EQ(waitpid(child, &status, 0), child);
  });
  uint32_t debugger = daemon.open_process(getpid());
  ASSERT_NE(debugger, 0u);

  int dbg_fd = eventfd(0, EFD_CLOEXEC | EFD_NONBLOCK);
  ASSERT_GE(dbg_fd, 0);
  kfd_ioctl_dbg_trap_args en{};
  en.pid = static_cast<uint32_t>(child);
  en.op = KFD_IOC_DBG_TRAP_ENABLE;
  en.enable.dbg_fd = static_cast<uint32_t>(dbg_fd);

  EXPECT_EQ(daemon.ioctl(debugger, AMDKFD_IOC_DBG_TRAP, &en), -ESRCH);
  EXPECT_TRUE(hook_ran);
  EXPECT_NE(fcntl(dbg_fd, F_GETFD), -1) << "failed ENABLE must not adopt the notifier";
  ::close(dbg_fd);
  daemon.close(debugger);
}

TEST_F(KfdIoctlTest, DbgTrapExitedTargetReturnsESRCHBeforePtraceAuthorization) {
  pid_t child = fork();
  ASSERT_GE(child, 0);
  if (child == 0) {
    for (;;) {
      pause();
    }
  }
  ChildProcessGuard child_guard(child);

  rocjitsu::SimulatedKfd daemon(*soc_, /*daemon_mode=*/true);
  uint32_t debugger = daemon.open_process(getpid());
  ASSERT_NE(debugger, 0u);

  ASSERT_EQ(ptrace(PTRACE_ATTACH, child, nullptr, nullptr), 0) << strerror(errno);
  int status = 0;
  ASSERT_EQ(waitpid(child, &status, 0), child);
  ASSERT_TRUE(WIFSTOPPED(status));

  int dbg_fd = eventfd(0, EFD_CLOEXEC | EFD_NONBLOCK);
  ASSERT_GE(dbg_fd, 0);
  kfd_ioctl_dbg_trap_args en{};
  en.pid = static_cast<uint32_t>(child);
  en.op = KFD_IOC_DBG_TRAP_ENABLE;
  en.enable.dbg_fd = static_cast<uint32_t>(dbg_fd);
  ASSERT_EQ(daemon_debug_enable(daemon, debugger, en), 0);

  ASSERT_EQ(kill(child, SIGKILL), 0);
  ASSERT_EQ(waitpid(child, &status, 0), child);

  for (int attempt = 0; attempt < 100 && fcntl(dbg_fd, F_GETFD) != -1; ++attempt) {
    std::this_thread::sleep_for(std::chrono::milliseconds(10));
  }
  EXPECT_EQ(fcntl(dbg_fd, F_GETFD), -1) << "target-exit reaper did not release notifier";
  EXPECT_EQ(errno, EBADF);

  kfd_ioctl_dbg_trap_args op{};
  op.pid = static_cast<uint32_t>(child);
  op.op = KFD_IOC_DBG_TRAP_SET_EXCEPTIONS_ENABLED;
  EXPECT_EQ(daemon.ioctl(debugger, AMDKFD_IOC_DBG_TRAP, &op), -ESRCH);
  daemon.close(debugger);
}

TEST_F(KfdIoctlTest, DbgTrapSessionSurvivesTargetKfdConnectionClose) {
  pid_t child = fork();
  ASSERT_GE(child, 0);
  if (child == 0) {
    for (;;) {
      pause();
    }
  }
  ChildProcessGuard child_guard(child);

  rocjitsu::SimulatedKfd daemon(*soc_, /*daemon_mode=*/true);
  uint32_t debugger = daemon.open_process(getpid());
  uint32_t inferior = daemon.open_process(child);
  ASSERT_NE(debugger, 0u);
  ASSERT_NE(inferior, 0u);

  ASSERT_EQ(ptrace(PTRACE_ATTACH, child, nullptr, nullptr), 0) << strerror(errno);
  int status = 0;
  ASSERT_EQ(waitpid(child, &status, 0), child);

  int dbg_fd = eventfd(0, EFD_CLOEXEC | EFD_NONBLOCK);
  ASSERT_GE(dbg_fd, 0);
  kfd_ioctl_dbg_trap_args en{};
  en.pid = static_cast<uint32_t>(child);
  en.op = KFD_IOC_DBG_TRAP_ENABLE;
  en.enable.dbg_fd = static_cast<uint32_t>(dbg_fd);
  ASSERT_EQ(daemon_debug_enable(daemon, debugger, en), 0);

  ASSERT_EQ(daemon.close(inferior), 0);
  kfd_ioctl_dbg_trap_args op{};
  op.pid = static_cast<uint32_t>(child);
  op.op = KFD_IOC_DBG_TRAP_SET_EXCEPTIONS_ENABLED;
  EXPECT_EQ(daemon.ioctl(debugger, AMDKFD_IOC_DBG_TRAP, &op), 0);

  kfd_ioctl_dbg_trap_args dis{};
  dis.pid = static_cast<uint32_t>(child);
  dis.op = KFD_IOC_DBG_TRAP_DISABLE;
  EXPECT_EQ(daemon.ioctl(debugger, AMDKFD_IOC_DBG_TRAP, &dis), 0);
  EXPECT_EQ(ptrace(PTRACE_DETACH, child, nullptr, nullptr), 0);
  daemon.close(debugger);
}

// A daemon session can outlive the inferior's KFD connection. Forwarding a
// device fault then fails like forwarding a queue exception: rocdbgapi reads
// -ESRCH as an exited process, but any other error as a fatal one.
TEST_F(KfdIoctlTest, DbgTrapSendRuntimeEventAfterTargetKfdCloseReturnsESRCH) {
  pid_t child = fork();
  ASSERT_GE(child, 0);
  if (child == 0) {
    for (;;) {
      pause();
    }
  }
  ChildProcessGuard child_guard(child);

  rocjitsu::SimulatedKfd daemon(*soc_, /*daemon_mode=*/true);
  uint32_t debugger = daemon.open_process(getpid());
  uint32_t inferior = daemon.open_process(child);
  ASSERT_NE(debugger, 0u);
  ASSERT_NE(inferior, 0u);

  ASSERT_EQ(ptrace(PTRACE_ATTACH, child, nullptr, nullptr), 0) << strerror(errno);
  int status = 0;
  ASSERT_EQ(waitpid(child, &status, 0), child);

  int dbg_fd = eventfd(0, EFD_CLOEXEC | EFD_NONBLOCK);
  ASSERT_GE(dbg_fd, 0);
  kfd_ioctl_dbg_trap_args en{};
  en.pid = static_cast<uint32_t>(child);
  en.op = KFD_IOC_DBG_TRAP_ENABLE;
  en.enable.dbg_fd = static_cast<uint32_t>(dbg_fd);
  ASSERT_EQ(daemon_debug_enable(daemon, debugger, en), 0);

  ASSERT_EQ(daemon.close(inferior), 0);
  constexpr uint64_t kDeviceMemViol = KFD_EC_MASK(EC_DEVICE_MEMORY_VIOLATION);
  constexpr uint64_t kQueueMemViol = KFD_EC_MASK(EC_QUEUE_WAVE_MEMORY_VIOLATION);
  for (const uint64_t mask : {kQueueMemViol, kDeviceMemViol, kDeviceMemViol | kQueueMemViol}) {
    kfd_ioctl_dbg_trap_args forward{};
    forward.pid = static_cast<uint32_t>(child);
    forward.op = KFD_IOC_DBG_TRAP_SEND_RUNTIME_EVENT;
    // This bare daemon keeps the constructor's default gpu_id.
    forward.send_runtime_event.gpu_id = 0;
    forward.send_runtime_event.queue_id = 1;
    forward.send_runtime_event.exception_mask = mask;
    EXPECT_EQ(daemon.ioctl(debugger, AMDKFD_IOC_DBG_TRAP, &forward), -ESRCH) << "mask " << mask;
  }

  kfd_ioctl_dbg_trap_args dis{};
  dis.pid = static_cast<uint32_t>(child);
  dis.op = KFD_IOC_DBG_TRAP_DISABLE;
  EXPECT_EQ(daemon.ioctl(debugger, AMDKFD_IOC_DBG_TRAP, &dis), 0);
  EXPECT_EQ(ptrace(PTRACE_DETACH, child, nullptr, nullptr), 0);
  daemon.close(debugger);
}

TEST_F(KfdIoctlTest, DbgTrapDisableAfterTargetKfdCloseAndExitReturnsESRCH) {
  pid_t child = fork();
  ASSERT_GE(child, 0);
  if (child == 0) {
    for (;;) {
      pause();
    }
  }
  ChildProcessGuard child_guard(child);

  rocjitsu::SimulatedKfd daemon(*soc_, /*daemon_mode=*/true);
  uint32_t debugger = daemon.open_process(getpid());
  uint32_t inferior = daemon.open_process(child);
  ASSERT_NE(debugger, 0u);
  ASSERT_NE(inferior, 0u);

  ASSERT_EQ(ptrace(PTRACE_ATTACH, child, nullptr, nullptr), 0) << strerror(errno);
  int status = 0;
  ASSERT_EQ(waitpid(child, &status, 0), child);

  int dbg_fd = eventfd(0, EFD_CLOEXEC | EFD_NONBLOCK);
  ASSERT_GE(dbg_fd, 0);
  kfd_ioctl_dbg_trap_args en{};
  en.pid = static_cast<uint32_t>(child);
  en.op = KFD_IOC_DBG_TRAP_ENABLE;
  en.enable.dbg_fd = static_cast<uint32_t>(dbg_fd);
  ASSERT_EQ(daemon_debug_enable(daemon, debugger, en), 0);

  ASSERT_EQ(daemon.close(inferior), 0);
  ASSERT_EQ(kill(child, SIGKILL), 0);
  ASSERT_EQ(waitpid(child, &status, 0), child);

  kfd_ioctl_dbg_trap_args dis{};
  dis.pid = static_cast<uint32_t>(child);
  dis.op = KFD_IOC_DBG_TRAP_DISABLE;
  EXPECT_EQ(daemon.ioctl(debugger, AMDKFD_IOC_DBG_TRAP, &dis), -ESRCH);
  EXPECT_EQ(daemon.ioctl(debugger, AMDKFD_IOC_DBG_TRAP, &dis), -ESRCH);
  daemon.close(debugger);
}

TEST_F(KfdIoctlTest, DbgTrapDisableWithoutSessionReportsZombieAsExited) {
  pid_t child = fork();
  ASSERT_GE(child, 0);
  if (child == 0) {
    _exit(0);
  }

  siginfo_t info{};
  ASSERT_EQ(waitid(P_PID, child, &info, WEXITED | WNOWAIT), 0);

  rocjitsu::SimulatedKfd daemon(*soc_, /*daemon_mode=*/true);
  uint32_t debugger = daemon.open_process(getpid());
  ASSERT_NE(debugger, 0u);

  kfd_ioctl_dbg_trap_args dis{};
  dis.pid = static_cast<uint32_t>(child);
  dis.op = KFD_IOC_DBG_TRAP_DISABLE;
  EXPECT_EQ(daemon.ioctl(debugger, AMDKFD_IOC_DBG_TRAP, &dis), -ESRCH);

  int status = 0;
  ASSERT_EQ(waitpid(child, &status, 0), child);
  daemon.close(debugger);
}

TEST_F(KfdIoctlTest, DbgTrapSessionSurvivesDebuggerKfdConnectionClose) {
  pid_t child = fork();
  ASSERT_GE(child, 0);
  if (child == 0) {
    for (;;) {
      pause();
    }
  }
  ChildProcessGuard child_guard(child);

  rocjitsu::SimulatedKfd daemon(*soc_, /*daemon_mode=*/true);
  uint32_t debugger = daemon.open_process(getpid());
  ASSERT_NE(debugger, 0u);

  ASSERT_EQ(ptrace(PTRACE_ATTACH, child, nullptr, nullptr), 0) << strerror(errno);
  int status = 0;
  ASSERT_EQ(waitpid(child, &status, 0), child);

  int dbg_fd = eventfd(0, EFD_CLOEXEC | EFD_NONBLOCK);
  ASSERT_GE(dbg_fd, 0);
  kfd_ioctl_dbg_trap_args en{};
  en.pid = static_cast<uint32_t>(child);
  en.op = KFD_IOC_DBG_TRAP_ENABLE;
  en.enable.dbg_fd = static_cast<uint32_t>(dbg_fd);
  ASSERT_EQ(daemon_debug_enable(daemon, debugger, en), 0);

  ASSERT_EQ(daemon.close(debugger), 0);
  debugger = daemon.open_process(getpid());
  ASSERT_NE(debugger, 0u);
  kfd_ioctl_dbg_trap_args op{};
  op.pid = static_cast<uint32_t>(child);
  op.op = KFD_IOC_DBG_TRAP_SET_EXCEPTIONS_ENABLED;
  EXPECT_EQ(daemon.ioctl(debugger, AMDKFD_IOC_DBG_TRAP, &op), 0);

  kfd_ioctl_dbg_trap_args dis{};
  dis.pid = static_cast<uint32_t>(child);
  dis.op = KFD_IOC_DBG_TRAP_DISABLE;
  EXPECT_EQ(daemon.ioctl(debugger, AMDKFD_IOC_DBG_TRAP, &dis), 0);
  EXPECT_EQ(ptrace(PTRACE_DETACH, child, nullptr, nullptr), 0);
  daemon.close(debugger);
}

TEST_F(KfdIoctlTest, DbgTrapDebuggerExitReapsSessionAndAllowsReenable) {
  int debugger_ready[2];
  ASSERT_EQ(pipe2(debugger_ready, O_CLOEXEC), 0);

  pid_t debugger_pid = fork();
  ASSERT_GE(debugger_pid, 0);
  if (debugger_pid == 0) {
    ::close(debugger_ready[0]);
    int target_ready[2];
    if (pipe2(target_ready, O_CLOEXEC) != 0) {
      _exit(2);
    }

    pid_t target_pid = fork();
    if (target_pid < 0) {
      _exit(3);
    }
    if (target_pid == 0) {
      ::close(target_ready[0]);
      ::close(debugger_ready[1]);
      if (prctl(PR_SET_PTRACER, PR_SET_PTRACER_ANY) != 0) {
        _exit(4);
      }
      const char ready = 1;
      if (::write(target_ready[1], &ready, sizeof(ready)) != sizeof(ready)) {
        _exit(5);
      }
      for (;;) {
        pause();
      }
    }

    auto fail = [&](int code) {
      kill(target_pid, SIGKILL);
      while (waitpid(target_pid, nullptr, 0) == -1 && errno == EINTR) {
      }
      _exit(code);
    };
    ::close(target_ready[1]);
    char ready = 0;
    if (::read(target_ready[0], &ready, sizeof(ready)) != sizeof(ready)) {
      fail(6);
    }
    if (ptrace(PTRACE_ATTACH, target_pid, nullptr, nullptr) != 0) {
      fail(7);
    }
    int status = 0;
    if (waitpid(target_pid, &status, 0) != target_pid || !WIFSTOPPED(status)) {
      fail(8);
    }
    if (::write(debugger_ready[1], &target_pid, sizeof(target_pid)) != sizeof(target_pid)) {
      fail(9);
    }
    for (;;) {
      pause();
    }
  }
  ChildProcessGuard debugger_guard(debugger_pid);
  ::close(debugger_ready[1]);

  pid_t target_pid = 0;
  ASSERT_EQ(::read(debugger_ready[0], &target_pid, sizeof(target_pid)),
            static_cast<ssize_t>(sizeof(target_pid)));
  ASSERT_GT(target_pid, 0);
  ChildProcessGuard target_guard(target_pid);
  ::close(debugger_ready[0]);

  rocjitsu::SimulatedKfd daemon(*soc_, /*daemon_mode=*/true);
  uint32_t debugger = daemon.open_process(debugger_pid);
  ASSERT_NE(debugger, 0u);

  int first_notifier = eventfd(0, EFD_CLOEXEC | EFD_NONBLOCK);
  ASSERT_GE(first_notifier, 0);
  kfd_ioctl_dbg_trap_args first_enable{};
  first_enable.pid = static_cast<uint32_t>(target_pid);
  first_enable.op = KFD_IOC_DBG_TRAP_ENABLE;
  first_enable.enable.dbg_fd = static_cast<uint32_t>(first_notifier);
  ASSERT_EQ(daemon_debug_enable(daemon, debugger, first_enable), 0);

  // A wave stopped for this debugger. Erasing the session is only half of the
  // release: a wave left halted with its queue gate shut outlives the debugger
  // that stopped it, and nothing else will ever resume it, so the inferior is
  // stranded for good. Set both halves of the stop -- the scheduler's flag and
  // the architectural STATUS.HALT that s_rfe consults -- because clearing only
  // the former re-halts the wave at the handler return.
  const uint32_t target_process = daemon.open_process(target_pid);
  ASSERT_NE(target_process, 0u);
  alignas(rocjitsu::amdgpu::kAqlPacketBytes) std::array<uint8_t, 4096> ring{};
  uint64_t read_pointer = 0;
  uint64_t write_pointer = 0;
  kfd_ioctl_create_queue_args create{};
  // Not kGpuId: this daemon is a bare SimulatedKfd over soc_, with no
  // setup_topology() call to rename its single device, so it keeps the
  // constructor's default id. Only self-consistency matters here -- the release
  // path finds the queue's GPU by the same number this creates it under.
  create.gpu_id = 0;
  create.queue_type = KFD_IOC_QUEUE_TYPE_COMPUTE_AQL;
  create.ring_base_address = reinterpret_cast<uint64_t>(ring.data());
  create.ring_size = static_cast<uint32_t>(ring.size());
  create.read_pointer_address = reinterpret_cast<uint64_t>(&read_pointer);
  create.write_pointer_address = reinterpret_cast<uint64_t>(&write_pointer);
  ASSERT_EQ(daemon.ioctl(target_process, AMDKFD_IOC_CREATE_QUEUE, &create), 0);

  rocjitsu::amdgpu::Wavefront *wave = nullptr;
  rocjitsu::amdgpu::CommandProcessor *wave_cp = nullptr;
  rocjitsu::amdgpu::ComputeUnitCore *wave_cu = nullptr;
  soc_->for_each_cp([&](rocjitsu::amdgpu::CommandProcessor *cp) {
    if (wave != nullptr || cp->compute_units().empty()) {
      return;
    }
    wave_cp = cp;
    wave_cu = cp->compute_units().front();
    wave = wave_cu->dispatch_wf(/*wg_id=*/0, /*pc=*/0x600000000ULL,
                                /*sgprs=*/16, /*vgprs=*/4);
  });
  ASSERT_NE(wave, nullptr);
  ASSERT_NE(wave_cp, nullptr);
  ASSERT_NE(wave_cu, nullptr);
  // Under the CU's wave-state lock, the same one release_debuggee_state takes:
  // the reaper thread is already running, so every access to a wave's debug
  // state from here on shares its mutex or races it.
  wave_cu->with_wave_state_locked([&] {
    wave->set_process_id(target_process);
    wave->set_queue_id(create.queue_id);
    wave->set_debug_halted(true);
    wave->set_debug_suspended(true);
    wave->set_debug_single_step(true);
    wave->set_status_halt(true);
    wave->set_self_halted(true);
  });
  wave_cp->set_queue_debug_suspended(create.queue_id, target_process, true);

  ASSERT_EQ(kill(debugger_pid, SIGKILL), 0);
  int status = 0;
  ASSERT_EQ(waitpid(debugger_pid, &status, 0), debugger_pid);
  ASSERT_TRUE(WIFSIGNALED(status));
  debugger_guard.release();

  for (int attempt = 0; attempt < 100 && fcntl(first_notifier, F_GETFD) != -1; ++attempt) {
    std::this_thread::sleep_for(std::chrono::milliseconds(10));
  }
  EXPECT_EQ(fcntl(first_notifier, F_GETFD), -1) << "debugger-exit reaper did not release notifier";
  EXPECT_EQ(errno, EBADF);
  ASSERT_EQ(kill(target_pid, 0), 0) << "target exited with its debugger";

  // The reaper runs the same release path an explicit DISABLE does, so the
  // stopped wave is running again and its queue can launch.
  //
  // Poll for the wave rather than reading it once: the closed notifier above is
  // not a happens-before for this. The reaper drops the session -- and with it
  // the fd -- while still holding debug_sessions_mutex_, then releases the
  // debuggee only after unlocking, so the fd can already be gone while the wave
  // is still stopped. Sample under the CU's wave-state lock, which is what the
  // release itself holds while it writes these fields.
  struct WaveStop {
    bool debug_halted = true;
    bool debug_suspended = true;
    bool debug_single_step = true;
    bool status_halt = true;
    bool self_halted = true;
  };
  auto sample = [&] {
    return wave_cu->with_wave_state_locked([&] {
      return WaveStop{wave->debug_halted(), wave->debug_suspended(), wave->debug_single_step(),
                      wave->status_halt(), wave->self_halted()};
    });
  };
  WaveStop stop = sample();
  for (int attempt = 0; attempt < 100 && stop.debug_halted; ++attempt) {
    std::this_thread::sleep_for(std::chrono::milliseconds(10));
    stop = sample();
  }
  EXPECT_FALSE(stop.debug_halted) << "debugger-exit reaper stranded a stopped wave";
  EXPECT_FALSE(stop.debug_suspended);
  EXPECT_FALSE(stop.debug_single_step);
  EXPECT_FALSE(stop.status_halt)
      << "the architectural halt outlived the session, so the wave re-halts at the handler return";
  EXPECT_FALSE(stop.self_halted);
  EXPECT_FALSE(wave_cp->queue_debug_suspended_for_test(create.queue_id, target_process))
      << "the queue launch gate stayed shut after the debugger died";

  ASSERT_EQ(ptrace(PTRACE_ATTACH, target_pid, nullptr, nullptr), 0) << strerror(errno);
  ASSERT_EQ(waitpid(target_pid, &status, 0), target_pid);
  ASSERT_TRUE(WIFSTOPPED(status));

  uint32_t replacement_debugger = daemon.open_process(getpid());
  ASSERT_NE(replacement_debugger, 0u);
  int replacement_notifier = eventfd(0, EFD_CLOEXEC | EFD_NONBLOCK);
  ASSERT_GE(replacement_notifier, 0);
  kfd_ioctl_dbg_trap_args replacement_enable{};
  replacement_enable.pid = static_cast<uint32_t>(target_pid);
  replacement_enable.op = KFD_IOC_DBG_TRAP_ENABLE;
  replacement_enable.enable.dbg_fd = static_cast<uint32_t>(replacement_notifier);
  EXPECT_EQ(daemon_debug_enable(daemon, replacement_debugger, replacement_enable), 0);

  kfd_ioctl_dbg_trap_args dis{};
  dis.pid = static_cast<uint32_t>(target_pid);
  dis.op = KFD_IOC_DBG_TRAP_DISABLE;
  EXPECT_EQ(daemon.ioctl(replacement_debugger, AMDKFD_IOC_DBG_TRAP, &dis), 0);
  ASSERT_EQ(ptrace(PTRACE_KILL, target_pid, nullptr, nullptr), 0);
  ASSERT_EQ(waitpid(target_pid, &status, 0), target_pid);
  target_guard.release();
  daemon.close(debugger);
  daemon.close(replacement_debugger);
  daemon.close(target_process);
}

#if defined(__SANITIZE_THREAD__)
#define RJ_TEST_THREAD_SANITIZER 1
#elif defined(__has_feature)
#if __has_feature(thread_sanitizer)
#define RJ_TEST_THREAD_SANITIZER 1
#endif
#endif

TEST_F(KfdIoctlTest, DebugSessionReaperShutdownDoesNotHang) {
#ifdef RJ_TEST_THREAD_SANITIZER
  // The child below starts the reaper thread after forking from this
  // multi-threaded parent, which ThreadSanitizer refuses outright ("starting new
  // threads after multi-threaded fork is not supported") and kills the child
  // for. The shutdown this test exists to measure never runs, so the result
  // would say nothing about it either way.
  GTEST_SKIP() << "starting threads after fork is unsupported under ThreadSanitizer";
#else
  pid_t worker = fork();
  ASSERT_GE(worker, 0);
  if (worker == 0) {
    alarm(5);
    for (int iteration = 0; iteration < 250; ++iteration) {
      rocjitsu::SimulatedKfd daemon(*soc_, /*daemon_mode=*/true);
    }
    _exit(0);
  }

  int status = 0;
  ASSERT_EQ(waitpid(worker, &status, 0), worker);
  ASSERT_TRUE(WIFEXITED(status));
  EXPECT_EQ(WEXITSTATUS(status), 0);
#endif
}

} // namespace rocjitsu::kfd_test
