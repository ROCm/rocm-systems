// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

/// @file simulated_kfd_test.cpp
/// @brief SimulatedKfd lifecycle, allocation, sharing, and topology tests.

#include "legacy_gpu_memory_fixture.h"
#include "rocjitsu/config/config_loader.h"
#include "rocjitsu/kmd/kmd_device_ops.h"
#include "rocjitsu/kmd/linux/guest_kfd.h"
#include "rocjitsu/kmd/linux/kfd_ioctl_utils.h"
#include "rocjitsu/kmd/linux/memory_backing.h"
#include "rocjitsu/kmd/linux/memory_keeper.h"
#include "rocjitsu/kmd/linux/simulated_kfd.h"
#include "rocjitsu/vm/rj_vm.h"
#include "rocjitsu/vm/rj_vm_impl.h"
#include "rocjitsu/vm/virtual_machine.h"
#include "scoped_temp.h"
#include "syscall_error_filter.h"
#include "util/diagnostic.h"
#include "util/unique_handle.h"

#include "rocjitsu/base/rj_compiler.h"
RJ_DIAGNOSTIC_PUSH
RJ_DIAGNOSTIC_IGNORE_PEDANTIC
#include "uapi/linux/kfd_ioctl.h"
RJ_DIAGNOSTIC_POP

#include "embedded_schema.h"
#include "rocjitsu/kmd/linux/host_mapping_lock.h"
#include "simdojo/sim/simulation.h"

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <barrier>
#include <cerrno>
#include <chrono>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iterator>
#include <memory>
#include <semaphore>
#include <shared_mutex>
#include <span>
#include <thread>
#include <utility>
#include <vector>

#include <linux/filter.h>
#include <linux/futex.h>
#include <linux/seccomp.h>
#include <sched.h>
#include <sys/eventfd.h>
#include <sys/mman.h>
#include <sys/prctl.h>
#include <sys/resource.h>
#include <sys/stat.h>
#include <sys/syscall.h>
#include <sys/wait.h>
#include <sys/xattr.h>
#include <unistd.h>

namespace {

const std::string CONFIG_PATH = std::string(CONFIG_DIR) + "/gfx950_mi350x.json";

struct TestVM {
  rocjitsu::config::LoadedConfig loaded;
  std::unique_ptr<simdojo::SimulationEngine> engine;

  rocjitsu::SimulatedKfd *driver() {
    auto *vm = dynamic_cast<rocjitsu::VirtualMachine *>(engine->topology().root());
    return vm ? vm->driver() : nullptr;
  }

  rocjitsu::amdgpu::GpuMemory *memory(uint32_t index = 0) {
    auto *vm = dynamic_cast<rocjitsu::VirtualMachine *>(engine->topology().root());
    auto *soc = vm ? vm->soc(index) : nullptr;
    return soc ? soc->memory() : nullptr;
  }

  rocjitsu::SoC *soc(uint32_t index = 0) {
    auto *vm = dynamic_cast<rocjitsu::VirtualMachine *>(engine->topology().root());
    return vm ? vm->soc(index) : nullptr;
  }

  uint32_t num_socs() {
    auto *vm = dynamic_cast<rocjitsu::VirtualMachine *>(engine->topology().root());
    return vm ? vm->num_socs() : 0;
  }
};

util::FailureOr<TestVM> create_test_vm(util::DiagnosticEmitter emit_error,
                                       const std::string &config_path = CONFIG_PATH,
                                       uint32_t gfx_target = 0,
                                       std::shared_ptr<rocjitsu::kmd::KmdDeviceOps> ops = {}) {
  TestVM t;
  auto loaded_result =
      rocjitsu::config::load_config(config_path.c_str(), rocjitsu::kEmbeddedSchema, emit_error);
  if (loaded_result.failed()) {
    return util::Result::failure();
  }
  t.loaded = std::move(loaded_result).value();
  auto *soc = t.loaded.soc();

  // These tests drive the engine directly and inspect single-partition state, so
  // pin one worker instead of taking the config's default of one partition per
  // XCD.
  t.loaded.engine_config.num_threads = 1;
  t.loaded.engine_config.max_ticks = 0;
  t.loaded.engine_config.await_primaries = true;
  t.engine = std::make_unique<simdojo::SimulationEngine>(t.loaded.engine_config);

  auto root = t.loaded.take_root();
  root.release();
  auto vm = std::make_unique<rocjitsu::VirtualMachine>(std::unique_ptr<rocjitsu::SoC>(soc));
  if (gfx_target != 0) {
    t.loaded.device.gfx_target_version = gfx_target;
  }
  if (ops) {
    soc->set_kmd_device_ops(std::move(ops));
  }
  vm->driver()->setup_topology(t.loaded.device, soc->num_xcds());

  t.engine->topology().set_root(std::move(vm));
  if (t.loaded.wire_links(t.engine->topology(), emit_error).failed()) {
    return util::Result::failure();
  }
  soc->wire_backing(t.engine->topology());
  if (t.engine->create(emit_error).failed()) {
    return util::Result::failure();
  }
  t.engine->register_as_primary();

  return t;
}

class SimulatedKfdTest : public ::testing::Test {
protected:
  void SetUp() override { setenv("RJ_CONFIG", CONFIG_PATH.c_str(), 1); }
};

int grant_allocation_to_gpu(rocjitsu::SimulatedKfd &driver, uint64_t handle, uint32_t gpu_id) {
  kfd_ioctl_map_memory_to_gpu_args map{};
  map.handle = handle;
  map.n_devices = 1;
  map.device_ids_array_ptr = reinterpret_cast<uint64_t>(&gpu_id);
  return driver.ioctl(AMDKFD_IOC_MAP_MEMORY_TO_GPU, &map);
}

TEST_F(SimulatedKfdTest, MissingConfigReturnsFailureWithoutThrowing) {
  rocjitsu::test::ScopedTempDirectory directory;
  ASSERT_TRUE(directory.initialize("rocjitsu-test-vm-missing-config-"));
  const std::string path = directory.path() + "/missing.json";
  util::StringDiagnostic diagnostic;
  auto result = create_test_vm(diagnostic.emitter(), path);
  EXPECT_TRUE(result.failed());
  EXPECT_EQ(diagnostic.message(), "Cannot open file: " + path);
}

TEST_F(SimulatedKfdTest, CreateDefault) {
  util::StringDiagnostic t_diagnostic;
  auto t_result = create_test_vm(t_diagnostic.emitter());
  ASSERT_TRUE(t_result.succeeded()) << t_diagnostic.message();
  auto t = std::move(t_result).value();
  ASSERT_NE(t.driver(), nullptr);
}

TEST_F(SimulatedKfdTest, OpenAndClose) {
  util::StringDiagnostic t_diagnostic;
  auto t_result = create_test_vm(t_diagnostic.emitter());
  ASSERT_TRUE(t_result.succeeded()) << t_diagnostic.message();
  auto t = std::move(t_result).value();
  ASSERT_NE(t.driver(), nullptr);

  int fd = t.driver()->open();
  EXPECT_GE(fd, 0);

  int ret = t.driver()->close();
  EXPECT_EQ(ret, 0);
}

TEST_F(SimulatedKfdTest, Gfx11BufferTfeObservesPublishedSparsePageAndResidentReplacement) {
  util::StringDiagnostic diagnostic;
  auto result =
      create_test_vm(diagnostic.emitter(), std::string(CONFIG_DIR) + "/gfx1100_w7900.json");
  ASSERT_TRUE(result.succeeded()) << diagnostic.message();
  auto vm = std::move(result).value();
  auto *driver = vm.driver();
  ASSERT_GE(driver->open(), 0);
  constexpr size_t page = rocjitsu::KfdProcess::kPageSize;
  constexpr uint64_t base = 0x65000000;
  constexpr uint32_t flags = KFD_IOC_ALLOC_MEM_FLAGS_GTT | KFD_IOC_ALLOC_MEM_FLAGS_WRITABLE;
  alignas(page) std::array<uint32_t, 2 * page / sizeof(uint32_t)> backing{};
  backing[0] = 0xe0540000; // buffer_load_b64 v[0:2],v4,s[0:3],0 offen tfe
  backing[1] = 0x80600004;
  backing[page / sizeof(uint32_t) - 1] = 13;
  backing[page / sizeof(uint32_t)] = 17;
  ASSERT_EQ(driver->begin_gem_va_transaction()->map(base, backing.data(), page, flags, false, 1),
            0);
  driver->publish_prt_ranges({{base + page, base + 2 * page}});

  const auto handle = vm.soc()->gpu_vm().find_vmid(driver->local_process_id());
  ASSERT_TRUE(handle);
  auto *cu = vm.soc()->xcd(0)->command_processor()->compute_units().front();
  auto *wf = cu->dispatch_wf(0, base, 32, 32, 32);
  ASSERT_NE(wf, nullptr);
  wf->set_process_id(driver->local_process_id());
  wf->set_address_space(*handle);
  wf->set_exec(1);
  const auto sgpr_base = wf->sgpr_alloc().base;
  const auto vgpr_base = wf->vgpr_alloc().base;
  cu->write_sgpr(sgpr_base, base + page - sizeof(uint32_t));
  cu->write_sgpr(sgpr_base + 1, 0);
  cu->write_sgpr(sgpr_base + 2, 8);
  cu->write_sgpr(sgpr_base + 3, (2u << 28) | (20u << 12));
  cu->write_vgpr(vgpr_base + 4, 0, 0);
  for (bool sparse : {true, false}) {
    if (!sparse) {
      driver->publish_prt_ranges({});
      ASSERT_EQ(driver->begin_gem_va_transaction()->map(
                    base + page, &backing[page / sizeof(uint32_t)], page, flags, false, 1),
                0);
    }
    wf->pc = base;
    cu->write_vgpr(vgpr_base + 2, 0, 0xdeadbeef);
    ASSERT_TRUE(cu->step());
    EXPECT_EQ(cu->read_vgpr(vgpr_base, 0), 13u);
    EXPECT_EQ(cu->read_vgpr(vgpr_base + 1, 0), sparse ? 0u : 17u);
    EXPECT_EQ(cu->read_vgpr(vgpr_base + 2, 0), sparse ? 1u : 0xdeadbeefu);
  }
  wf->halt();
  EXPECT_TRUE(driver->begin_gem_va_transaction()->unmap(base, 2 * page, 1));
  EXPECT_EQ(driver->close(), 0);
}

TEST_F(SimulatedKfdTest, DaemonGemBackingSurvivesRetryableProcessClose) {
  util::StringDiagnostic diagnostic;
  auto result = create_test_vm(diagnostic.emitter());
  ASSERT_TRUE(result.succeeded()) << diagnostic.message();
  auto vm = std::move(result).value();
  auto *driver = vm.driver();
  const uint32_t process_id = driver->open_process();
  ASSERT_NE(process_id, 0u);

  auto transaction = driver->begin_gem_va_transaction(process_id);
  ASSERT_TRUE(transaction);
  std::shared_ptr<void> backing = std::make_shared<std::array<uint8_t, 4096>>();
  std::weak_ptr<void> retained = backing;
  void *host = backing.get();
  ASSERT_EQ(transaction->map_backing(0x2000000000ULL, backing, 4096, 0, 1), 0);
  backing.reset();
  EXPECT_FALSE(retained.expired());
  EXPECT_TRUE(transaction->unmap(0x2000000000ULL, 4096, 1));
  transaction->release_backing(host);
  EXPECT_TRUE(retained.expired());

  backing = std::make_shared<std::array<uint8_t, 4096>>();
  retained = backing;
  ASSERT_EQ(transaction->map_backing(0x2000000000ULL, backing, 4096, 0, 1), 0);
  backing.reset();
  transaction.reset();

  driver->fail_next_alias_close_prepare_for_testing();
  EXPECT_EQ(driver->close(process_id), -ENOMEM);
  EXPECT_FALSE(retained.expired());
  EXPECT_EQ(driver->close(process_id), 0);
  EXPECT_TRUE(retained.expired());
}

TEST_F(SimulatedKfdTest, PrivateVramKeepsFullGpuBackingAcrossProtectedPartialView) {
  util::StringDiagnostic diagnostic;
  auto result = create_test_vm(diagnostic.emitter());
  ASSERT_TRUE(result.succeeded()) << diagnostic.message();
  auto vm = std::move(result).value();
  auto *driver = vm.driver();
  ASSERT_GE(driver->open(), 0);

  constexpr size_t kPage = rocjitsu::KfdProcess::kPageSize;
  kfd_ioctl_alloc_memory_of_gpu_args alloc{};
  alloc.size = 2 * kPage;
  alloc.gpu_id = driver->gpu_id();
  alloc.flags = KFD_IOC_ALLOC_MEM_FLAGS_VRAM | KFD_IOC_ALLOC_MEM_FLAGS_WRITABLE;
  ASSERT_EQ(driver->ioctl(AMDKFD_IOC_ALLOC_MEMORY_OF_GPU, &alloc), 0);
  auto process = driver->find_process(driver->local_process_id());
  ASSERT_NE(process, nullptr);
  const auto &backing = process->allocations_.at(alloc.handle);
  using MappingKind = rocjitsu::KfdProcess::GpuAllocation::HostMappingKind;
  ASSERT_EQ(backing.host_mapping_kind, MappingKind::InternalBacking);
  void *initial = backing.host_ptr;

  ASSERT_EQ(grant_allocation_to_gpu(*driver, alloc.handle, driver->gpu_id()), 0);
  const auto access = vm.soc()->gpu_vm().snapshot_vmid(driver->local_process_id());
  ASSERT_TRUE(access);
  uint32_t head = 0x12345678, tail = 0x87654321;
  ASSERT_EQ(access->write(alloc.va_addr, std::as_bytes(std::span(&head, 1))),
            rocjitsu::amdgpu::VmAccessOutcome::Complete);
  ASSERT_EQ(access->write(alloc.va_addr + kPage, std::as_bytes(std::span(&tail, 1))),
            rocjitsu::amdgpu::VmAccessOutcome::Complete);

  void *view =
      driver->mmap(nullptr, kPage, PROT_NONE, MAP_SHARED, static_cast<off_t>(alloc.mmap_offset));
  ASSERT_NE(view, MAP_FAILED);
  EXPECT_EQ(process->allocations_.at(alloc.handle).host_ptr, initial);
  head = tail = 0;
  EXPECT_EQ(access->read(alloc.va_addr, std::as_writable_bytes(std::span(&head, 1))),
            rocjitsu::amdgpu::VmAccessOutcome::Complete);
  EXPECT_EQ(access->read(alloc.va_addr + kPage, std::as_writable_bytes(std::span(&tail, 1))),
            rocjitsu::amdgpu::VmAccessOutcome::Complete);
  EXPECT_EQ(head, 0x12345678u);
  EXPECT_EQ(tail, 0x87654321u);
  ASSERT_EQ(driver->munmap(view, kPage), 0);
  std::array<uint8_t, 2> resident{};
  EXPECT_EQ(::mincore(initial, 2 * kPage, resident.data()), 0);

  kfd_ioctl_free_memory_of_gpu_args freed{};
  freed.handle = alloc.handle;
  EXPECT_EQ(driver->ioctl(AMDKFD_IOC_FREE_MEMORY_OF_GPU, &freed), 0);
  errno = 0;
  EXPECT_EQ(::mincore(initial, kPage, resident.data()), -1);
  EXPECT_EQ(errno, ENOMEM);
  EXPECT_EQ(driver->close(), 0);
}

TEST_F(SimulatedKfdTest, PartialPrivateVramViewUnmapKeepsOnlyLiveFragments) {
  constexpr size_t kPage = rocjitsu::KfdProcess::kPageSize;
  for (const auto &[first_page, length] :
       {std::pair{0u, kPage + 1}, std::pair{1u, kPage}, std::pair{2u, kPage}}) {
    SCOPED_TRACE(first_page);
    util::StringDiagnostic diagnostic;
    auto result = create_test_vm(diagnostic.emitter());
    ASSERT_TRUE(result.succeeded()) << diagnostic.message();
    auto vm = std::move(result).value();
    auto *driver = vm.driver();
    ASSERT_GE(driver->open(), 0);

    kfd_ioctl_alloc_memory_of_gpu_args alloc{};
    alloc.size = 3 * kPage;
    alloc.gpu_id = driver->gpu_id();
    alloc.flags = KFD_IOC_ALLOC_MEM_FLAGS_VRAM | KFD_IOC_ALLOC_MEM_FLAGS_WRITABLE;
    ASSERT_EQ(driver->ioctl(AMDKFD_IOC_ALLOC_MEMORY_OF_GPU, &alloc), 0);
    auto process = driver->find_process(driver->local_process_id());
    ASSERT_NE(process, nullptr);
    auto *backing = static_cast<uint8_t *>(process->allocations_.at(alloc.handle).host_ptr);
    ASSERT_NE(backing, nullptr);
    errno = 0;
    EXPECT_EQ(driver->munmap(backing + kPage, kPage), -1);
    EXPECT_EQ(errno, EPERM);
    auto *view =
        static_cast<uint8_t *>(driver->mmap(nullptr, 3 * kPage, PROT_READ | PROT_WRITE, MAP_SHARED,
                                            static_cast<off_t>(alloc.mmap_offset)));
    ASSERT_NE(view, MAP_FAILED);

    ASSERT_EQ(grant_allocation_to_gpu(*driver, alloc.handle, driver->gpu_id()), 0);
    const auto access = vm.soc()->gpu_vm().snapshot_vmid(driver->local_process_id());
    ASSERT_TRUE(access);
    uint32_t sentinel = 0x12345678;
    ASSERT_EQ(access->write(alloc.va_addr + kPage, std::as_bytes(std::span(&sentinel, 1))),
              rocjitsu::amdgpu::VmAccessOutcome::Complete);

    auto *hole = view + first_page * kPage;
    errno = 0;
    EXPECT_EQ(driver->munmap(view + 1, kPage), -EINVAL);
    EXPECT_EQ(errno, EINVAL);
    ASSERT_EQ(driver->munmap(hole, length), 0);
    const size_t hole_bytes = (length + kPage - 1) & ~(kPage - 1);
    const auto &fragments = process->allocations_.at(alloc.handle).client_views;
    EXPECT_EQ(fragments.size(), first_page == 1 ? 2u : 1u);
    sentinel = 0;
    EXPECT_EQ(access->read(alloc.va_addr + kPage, std::as_writable_bytes(std::span(&sentinel, 1))),
              rocjitsu::amdgpu::VmAccessOutcome::Complete);
    EXPECT_EQ(sentinel, 0x12345678u);

    ASSERT_EQ(::mmap(hole, hole_bytes, PROT_READ | PROT_WRITE,
                     MAP_PRIVATE | MAP_ANONYMOUS | MAP_FIXED, -1, 0),
              hole);
    *hole = 0x5a;
    ASSERT_EQ(driver->close(), 0);
    unsigned char residency = 0;
    EXPECT_EQ(::mincore(hole, kPage, &residency), 0);
    EXPECT_EQ(*hole, 0x5a);
    for (size_t page = 0; page < 3; ++page) {
      if (page >= first_page && page * kPage < first_page * kPage + hole_bytes) {
        continue;
      }
      errno = 0;
      EXPECT_EQ(::mincore(view + page * kPage, kPage, &residency), -1);
      EXPECT_EQ(errno, ENOMEM);
    }
    EXPECT_EQ(::munmap(hole, hole_bytes), 0);
  }
}

TEST_F(SimulatedKfdTest, FixedReplacementRetiresPrivateVramClientView) {
  util::StringDiagnostic diagnostic;
  auto result = create_test_vm(diagnostic.emitter());
  ASSERT_TRUE(result.succeeded()) << diagnostic.message();
  auto vm = std::move(result).value();
  auto *driver = vm.driver();
  ASSERT_GE(driver->open(), 0);
  constexpr size_t kPage = rocjitsu::KfdProcess::kPageSize;

  kfd_ioctl_alloc_memory_of_gpu_args first{};
  first.size = 3 * kPage;
  first.gpu_id = driver->gpu_id();
  first.flags = KFD_IOC_ALLOC_MEM_FLAGS_VRAM | KFD_IOC_ALLOC_MEM_FLAGS_WRITABLE;
  ASSERT_EQ(driver->ioctl(AMDKFD_IOC_ALLOC_MEMORY_OF_GPU, &first), 0);
  auto *view =
      static_cast<uint8_t *>(driver->mmap(nullptr, first.size, PROT_READ | PROT_WRITE, MAP_SHARED,
                                          static_cast<off_t>(first.mmap_offset)));
  ASSERT_NE(view, MAP_FAILED);

  kfd_ioctl_alloc_memory_of_gpu_args second = first;
  second.handle = 0;
  second.va_addr = 0;
  second.mmap_offset = 0;
  ASSERT_EQ(driver->ioctl(AMDKFD_IOC_ALLOC_MEMORY_OF_GPU, &second), 0);
  errno = 0;
  EXPECT_EQ(driver->mmap(view, second.size, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_FIXED,
                         static_cast<off_t>(second.mmap_offset)),
            MAP_FAILED);
  EXPECT_EQ(errno, EINVAL);

  EXPECT_EQ(
      driver->mmap_replacing_client_doorbell_views(view + kPage, kPage, PROT_READ | PROT_WRITE,
                                                   MAP_PRIVATE | MAP_ANONYMOUS | MAP_FIXED, -1, 0),
      view + kPage);
  auto process = driver->find_process(driver->local_process_id());
  ASSERT_NE(process, nullptr);
  const auto &fragments = process->allocations_.at(first.handle).client_views;
  ASSERT_EQ(fragments.size(), 2u);
  EXPECT_EQ(fragments[0].ptr, view);
  EXPECT_EQ(fragments[0].size, kPage);
  EXPECT_EQ(fragments[1].ptr, view + 2 * kPage);
  EXPECT_EQ(fragments[1].size, kPage);
  view[kPage] = 0x5a;
  EXPECT_EQ(driver->close(), 0);
  unsigned char residency = 0;
  EXPECT_EQ(::mincore(view + kPage, kPage, &residency), 0);
  EXPECT_EQ(view[kPage], 0x5a);
  for (size_t page : {0u, 2u}) {
    errno = 0;
    EXPECT_EQ(::mincore(view + page * kPage, kPage, &residency), -1);
    EXPECT_EQ(errno, ENOMEM);
  }
  EXPECT_EQ(::munmap(view + kPage, kPage), 0);
}

TEST_F(SimulatedKfdTest, FixedPrivateVramViewCannotSeedOverGpuWrittenData) {
  util::StringDiagnostic diagnostic;
  auto result = create_test_vm(diagnostic.emitter());
  ASSERT_TRUE(result.succeeded()) << diagnostic.message();
  auto vm = std::move(result).value();
  auto *driver = vm.driver();
  ASSERT_GE(driver->open(), 0);

  constexpr size_t kPage = rocjitsu::KfdProcess::kPageSize;
  void *reserved =
      ::mmap(nullptr, kPage, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
  ASSERT_NE(reserved, MAP_FAILED);
  *static_cast<uint32_t *>(reserved) = 0xbad0bad0;
  kfd_ioctl_alloc_memory_of_gpu_args alloc{};
  alloc.va_addr = reinterpret_cast<uint64_t>(reserved);
  alloc.size = kPage;
  alloc.gpu_id = driver->gpu_id();
  alloc.flags = KFD_IOC_ALLOC_MEM_FLAGS_VRAM | KFD_IOC_ALLOC_MEM_FLAGS_WRITABLE;
  ASSERT_EQ(driver->ioctl(AMDKFD_IOC_ALLOC_MEMORY_OF_GPU, &alloc), 0);
  ASSERT_EQ(grant_allocation_to_gpu(*driver, alloc.handle, driver->gpu_id()), 0);
  const auto access = vm.soc()->gpu_vm().snapshot_vmid(driver->local_process_id());
  ASSERT_TRUE(access);
  uint32_t value = 0x13572468;
  ASSERT_EQ(access->write(alloc.va_addr, std::as_bytes(std::span(&value, 1))),
            rocjitsu::amdgpu::VmAccessOutcome::Complete);
  ASSERT_EQ(driver->mmap(reserved, kPage, PROT_NONE, MAP_SHARED | MAP_FIXED,
                         static_cast<off_t>(alloc.mmap_offset)),
            reserved);
  value = 0;
  EXPECT_EQ(access->read(alloc.va_addr, std::as_writable_bytes(std::span(&value, 1))),
            rocjitsu::amdgpu::VmAccessOutcome::Complete);
  EXPECT_EQ(value, 0x13572468u);
  EXPECT_EQ(*static_cast<uint32_t *>(reserved), 0x13572468u);
  *static_cast<uint32_t *>(reserved) = 0x24681357;
  value = 0;
  EXPECT_EQ(access->read(alloc.va_addr, std::as_writable_bytes(std::span(&value, 1))),
            rocjitsu::amdgpu::VmAccessOutcome::Complete);
  EXPECT_EQ(value, 0x24681357u);

  kfd_ioctl_free_memory_of_gpu_args freed{};
  freed.handle = alloc.handle;
  EXPECT_EQ(driver->ioctl(AMDKFD_IOC_FREE_MEMORY_OF_GPU, &freed), 0);
  uint8_t resident = 0;
  EXPECT_EQ(::mincore(reserved, kPage, &resident), 0);
  EXPECT_EQ(::munmap(reserved, kPage), 0);
  EXPECT_EQ(driver->close(), 0);
}

TEST_F(SimulatedKfdTest, UserptrUsesCpuAddressIndependentOfGpuVa) {
  util::StringDiagnostic diagnostic;
  auto result = create_test_vm(diagnostic.emitter());
  ASSERT_TRUE(result.succeeded()) << diagnostic.message();
  auto vm = std::move(result).value();
  auto *driver = vm.driver();
  ASSERT_GE(driver->open(), 0);
  auto process = driver->find_process(driver->local_process_id());
  ASSERT_NE(process, nullptr);
  const size_t original_count = process->allocations_.size();

  kfd_ioctl_alloc_memory_of_gpu_args missing{};
  missing.va_addr = 0x500000000ULL;
  missing.size = 4096;
  missing.gpu_id = driver->gpu_id();
  missing.flags = KFD_IOC_ALLOC_MEM_FLAGS_USERPTR | KFD_IOC_ALLOC_MEM_FLAGS_WRITABLE;
  EXPECT_EQ(driver->ioctl(AMDKFD_IOC_ALLOC_MEMORY_OF_GPU, &missing), -EINVAL);
  EXPECT_EQ(process->allocations_.size(), original_count);

  alignas(4096) std::array<uint32_t, 1024> cpu{};
  cpu[0] = 0x12345678;
  auto alloc = missing;
  alloc.mmap_offset = reinterpret_cast<uint64_t>(cpu.data());
  ASSERT_NE(alloc.va_addr, alloc.mmap_offset);
  ASSERT_EQ(driver->ioctl(AMDKFD_IOC_ALLOC_MEMORY_OF_GPU, &alloc), 0);
  ASSERT_EQ(grant_allocation_to_gpu(*driver, alloc.handle, driver->gpu_id()), 0);
  const auto access = vm.soc()->gpu_vm().snapshot_vmid(driver->local_process_id());
  ASSERT_TRUE(access);
  uint32_t value = 0;
  EXPECT_EQ(access->read(alloc.va_addr, std::as_writable_bytes(std::span(&value, 1))),
            rocjitsu::amdgpu::VmAccessOutcome::Complete);
  EXPECT_EQ(value, cpu[0]);
  kfd_ioctl_free_memory_of_gpu_args freed{};
  freed.handle = alloc.handle;
  EXPECT_EQ(driver->ioctl(AMDKFD_IOC_FREE_MEMORY_OF_GPU, &freed), 0);
  EXPECT_FALSE(process->gpu_access_grant(driver->gpu_id(), alloc.va_addr, 1).allowed);
  EXPECT_EQ(driver->close(), 0);
}

#if !defined(RJ_DISABLE_HOST_FAULT_RECOVERY)
TEST_F(SimulatedKfdTest, PartialUserptrUnmapAndFixedReuseRetireOnlyAffectedGpuPages) {
  util::StringDiagnostic diagnostic;
  auto result = create_test_vm(diagnostic.emitter());
  ASSERT_TRUE(result.succeeded()) << diagnostic.message();
  auto vm = std::move(result).value();
  auto *driver = vm.driver();
  ASSERT_GE(driver->open(), 0);
  constexpr size_t kPage = rocjitsu::KfdProcess::kPageSize;
  auto *cpu = static_cast<uint8_t *>(
      ::mmap(nullptr, 3 * kPage, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0));
  ASSERT_NE(cpu, MAP_FAILED);
  *reinterpret_cast<uint32_t *>(cpu) = 0x11111111;
  *reinterpret_cast<uint32_t *>(cpu + kPage) = 0x22222222;
  *reinterpret_cast<uint32_t *>(cpu + 2 * kPage) = 0x33333333;

  kfd_ioctl_alloc_memory_of_gpu_args alloc{};
  alloc.va_addr = 0x500000000ULL;
  alloc.mmap_offset = reinterpret_cast<uint64_t>(cpu);
  alloc.size = 3 * kPage;
  alloc.gpu_id = driver->gpu_id();
  alloc.flags = KFD_IOC_ALLOC_MEM_FLAGS_USERPTR | KFD_IOC_ALLOC_MEM_FLAGS_WRITABLE;
  ASSERT_EQ(driver->ioctl(AMDKFD_IOC_ALLOC_MEMORY_OF_GPU, &alloc), 0);
  auto process = driver->find_process(driver->local_process_id());
  ASSERT_NE(process, nullptr);
  ASSERT_EQ(grant_allocation_to_gpu(*driver, alloc.handle, driver->gpu_id()), 0);
  const auto access = vm.soc()->gpu_vm().snapshot_vmid(driver->local_process_id());
  ASSERT_TRUE(access);

  errno = 0;
  EXPECT_EQ(driver->mmap_replacing_client_doorbell_views(cpu + kPage, kPage, PROT_READ | PROT_WRITE,
                                                         MAP_SHARED | MAP_FIXED, -1, 0),
            MAP_FAILED);
  EXPECT_EQ(errno, EBADF);
  uint32_t value = 0;
  EXPECT_EQ(access->read(alloc.va_addr + kPage, std::as_writable_bytes(std::span(&value, 1))),
            rocjitsu::amdgpu::VmAccessOutcome::Complete);
  EXPECT_EQ(value, 0x22222222u);

  ASSERT_EQ(driver->munmap(cpu + kPage, kPage), 0);
  const auto &fragments = process->allocations_.at(alloc.handle).client_views;
  ASSERT_EQ(fragments.size(), 2u);
  EXPECT_EQ(fragments[0].ptr, cpu);
  EXPECT_EQ(fragments[1].ptr, cpu + 2 * kPage);
  value = 0;
  EXPECT_EQ(access->read(alloc.va_addr + 2 * kPage, std::as_writable_bytes(std::span(&value, 1))),
            rocjitsu::amdgpu::VmAccessOutcome::Complete);
  EXPECT_EQ(value, 0x33333333u);
  EXPECT_NE(access->read(alloc.va_addr + kPage, std::as_writable_bytes(std::span(&value, 1))),
            rocjitsu::amdgpu::VmAccessOutcome::Complete);

  ASSERT_EQ(driver->mmap_replacing_client_doorbell_views(
                cpu, kPage, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_FIXED, -1, 0),
            cpu);
  *reinterpret_cast<uint32_t *>(cpu) = 0x55555555;
  EXPECT_NE(access->read(alloc.va_addr, std::as_writable_bytes(std::span(&value, 1))),
            rocjitsu::amdgpu::VmAccessOutcome::Complete);
  kfd_ioctl_map_memory_to_gpu_args map{};
  map.handle = alloc.handle;
  map.n_devices = 1;
  const uint32_t gpu_id = driver->gpu_id();
  map.device_ids_array_ptr = reinterpret_cast<uint64_t>(&gpu_id);
  EXPECT_EQ(driver->ioctl(AMDKFD_IOC_MAP_MEMORY_TO_GPU, &map), 0);
  EXPECT_NE(access->read(alloc.va_addr, std::as_writable_bytes(std::span(&value, 1))),
            rocjitsu::amdgpu::VmAccessOutcome::Complete);
  EXPECT_EQ(access->read(alloc.va_addr + 2 * kPage, std::as_writable_bytes(std::span(&value, 1))),
            rocjitsu::amdgpu::VmAccessOutcome::Complete);
  EXPECT_EQ(value, 0x33333333u);

  // A failed fixed replacement must not recreate a translation previously
  // withdrawn by KFD while its CPU view and allocation record remain live.
  kfd_ioctl_unmap_memory_from_gpu_args unmap{};
  unmap.handle = alloc.handle;
  unmap.n_devices = 1;
  unmap.device_ids_array_ptr = reinterpret_cast<uint64_t>(&gpu_id);
  ASSERT_EQ(driver->ioctl(AMDKFD_IOC_UNMAP_MEMORY_FROM_GPU, &unmap), 0);
  errno = 0;
  EXPECT_EQ(driver->mmap_replacing_client_doorbell_views(
                cpu + 2 * kPage, kPage, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_FIXED, -1, 0),
            MAP_FAILED);
  EXPECT_EQ(errno, EBADF);
  EXPECT_NE(access->read(alloc.va_addr + 2 * kPage, std::as_writable_bytes(std::span(&value, 1))),
            rocjitsu::amdgpu::VmAccessOutcome::Complete);

  kfd_ioctl_free_memory_of_gpu_args freed{};
  freed.handle = alloc.handle;
  EXPECT_EQ(driver->ioctl(AMDKFD_IOC_FREE_MEMORY_OF_GPU, &freed), 0);
  EXPECT_EQ(driver->close(), 0);
  unsigned char residency = 0;
  EXPECT_EQ(::mincore(cpu, kPage, &residency), 0);
  EXPECT_EQ(*reinterpret_cast<uint32_t *>(cpu), 0x55555555u);
  EXPECT_EQ(::mincore(cpu + 2 * kPage, kPage, &residency), 0);
  EXPECT_EQ(::munmap(cpu, 3 * kPage), 0);
}
#endif

TEST_F(SimulatedKfdTest, AsanHeaderReplacementAndReturnPreserveSurvivingViews) {
  constexpr size_t kPage = rocjitsu::KfdProcess::kPageSize;
  for (uint32_t flags : {uint32_t{KFD_IOC_ALLOC_MEM_FLAGS_GTT},
                         uint32_t{KFD_IOC_ALLOC_MEM_FLAGS_VRAM | KFD_IOC_ALLOC_MEM_FLAGS_PUBLIC},
                         uint32_t{KFD_IOC_ALLOC_MEM_FLAGS_VRAM}}) {
    SCOPED_TRACE(flags);
    util::StringDiagnostic diagnostic;
    auto result = create_test_vm(diagnostic.emitter());
    ASSERT_TRUE(result.succeeded()) << diagnostic.message();
    auto vm = std::move(result).value();
    auto *driver = vm.driver();
    ASSERT_GE(driver->open(), 0);
    kfd_ioctl_alloc_memory_of_gpu_args alloc{};
    alloc.size = 3 * kPage;
    alloc.gpu_id = driver->gpu_id();
    alloc.flags = flags | KFD_IOC_ALLOC_MEM_FLAGS_WRITABLE;
    ASSERT_EQ(driver->ioctl(AMDKFD_IOC_ALLOC_MEMORY_OF_GPU, &alloc), 0);
    auto *view =
        static_cast<uint8_t *>(driver->mmap(nullptr, alloc.size, PROT_READ | PROT_WRITE, MAP_SHARED,
                                            static_cast<off_t>(alloc.mmap_offset)));
    ASSERT_NE(view, MAP_FAILED);
    auto process = driver->find_process(driver->local_process_id());
    ASSERT_NE(process, nullptr);
    const int backing_fd = process->allocations_.at(alloc.handle).backing_fd;
    ASSERT_GE(backing_fd, 0);

    // libhsakmt replaces the header with anonymous system memory, then
    // restores a shared view of the BO at the same address.
    ASSERT_EQ(driver->mmap_replacing_client_doorbell_views(view, kPage, PROT_READ | PROT_WRITE,
                                                           MAP_PRIVATE | MAP_ANONYMOUS | MAP_FIXED,
                                                           -1, 0),
              view);
    ASSERT_EQ(driver->mmap_replacing_client_doorbell_views(view, kPage, PROT_READ | PROT_WRITE,
                                                           MAP_SHARED | MAP_FIXED, backing_fd, 0),
              view);
    const auto &fragments = process->allocations_.at(alloc.handle).client_views;
    ASSERT_EQ(fragments.size(), 1u);
    EXPECT_EQ(fragments.front().ptr, view + kPage);
    EXPECT_EQ(fragments.front().size, 2 * kPage);

    view[0] = 0x5a;
    EXPECT_EQ(driver->close(), 0);
    unsigned char residency = 0;
    EXPECT_EQ(::mincore(view, kPage, &residency), 0);
    EXPECT_EQ(view[0], 0x5a);
    errno = 0;
    EXPECT_EQ(::mincore(view + kPage, kPage, &residency), -1);
    EXPECT_EQ(errno, ENOMEM);
    EXPECT_EQ(::munmap(view, kPage), 0);
  }
}

#if !defined(RJ_DISABLE_HOST_FAULT_RECOVERY)
TEST_F(SimulatedKfdTest, ShortHeaderReturnRetiresTailGpuBackingAfterAddressReuse) {
  constexpr size_t kPage = rocjitsu::KfdProcess::kPageSize;
  for (uint32_t flags : {uint32_t{KFD_IOC_ALLOC_MEM_FLAGS_GTT},
                         uint32_t{KFD_IOC_ALLOC_MEM_FLAGS_VRAM | KFD_IOC_ALLOC_MEM_FLAGS_PUBLIC},
                         uint32_t{KFD_IOC_ALLOC_MEM_FLAGS_VRAM}}) {
    SCOPED_TRACE(flags);
    util::StringDiagnostic diagnostic;
    auto result = create_test_vm(diagnostic.emitter());
    ASSERT_TRUE(result.succeeded()) << diagnostic.message();
    auto vm = std::move(result).value();
    auto *driver = vm.driver();
    ASSERT_GE(driver->open(), 0);

    kfd_ioctl_alloc_memory_of_gpu_args alloc{};
    alloc.va_addr = 0x500000000ULL;
    alloc.size = 3 * kPage;
    alloc.gpu_id = driver->gpu_id();
    alloc.flags = flags | KFD_IOC_ALLOC_MEM_FLAGS_WRITABLE;
    ASSERT_EQ(driver->ioctl(AMDKFD_IOC_ALLOC_MEMORY_OF_GPU, &alloc), 0);
    auto *view =
        static_cast<uint8_t *>(driver->mmap(nullptr, alloc.size, PROT_READ | PROT_WRITE, MAP_SHARED,
                                            static_cast<off_t>(alloc.mmap_offset)));
    ASSERT_NE(view, MAP_FAILED);
    ASSERT_EQ(grant_allocation_to_gpu(*driver, alloc.handle, driver->gpu_id()), 0);
    const auto access = vm.soc()->gpu_vm().snapshot_vmid(driver->local_process_id());
    ASSERT_TRUE(access);
    uint32_t tail = 0x12345678;
    ASSERT_EQ(access->write(alloc.va_addr + kPage, std::as_bytes(std::span(&tail, 1))),
              rocjitsu::amdgpu::VmAccessOutcome::Complete);

    // Return the anonymous replacement through the KFD mmap path. The tail
    // still has its original CPU mapping and, for direct backing, GPU record.
    ASSERT_EQ(driver->mmap_replacing_client_doorbell_views(view, kPage, PROT_READ | PROT_WRITE,
                                                           MAP_PRIVATE | MAP_ANONYMOUS | MAP_FIXED,
                                                           -1, 0),
              view);
    ASSERT_EQ(driver->mmap(view, kPage, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_FIXED,
                           static_cast<off_t>(alloc.mmap_offset)),
              view)
        << "errno=" << errno;
    uint32_t value = 0;
    EXPECT_EQ(access->read(alloc.va_addr + kPage, std::as_writable_bytes(std::span(&value, 1))),
              rocjitsu::amdgpu::VmAccessOutcome::Complete);
    EXPECT_EQ(value, tail);

    ASSERT_EQ(driver->munmap(view, alloc.size), 0);
    ASSERT_EQ(driver->mmap_replacing_client_doorbell_views(view, alloc.size, PROT_READ | PROT_WRITE,
                                                           MAP_PRIVATE | MAP_ANONYMOUS | MAP_FIXED,
                                                           -1, 0),
              view);
    *reinterpret_cast<uint32_t *>(view + kPage) = 0xDEADBEEF;
    value = 0;
    const auto after_unmap =
        access->read(alloc.va_addr + kPage, std::as_writable_bytes(std::span(&value, 1)));
    if (flags == KFD_IOC_ALLOC_MEM_FLAGS_VRAM) {
      EXPECT_EQ(after_unmap, rocjitsu::amdgpu::VmAccessOutcome::Complete);
      EXPECT_EQ(value, tail);
    } else {
      EXPECT_NE(after_unmap, rocjitsu::amdgpu::VmAccessOutcome::Complete);
    }

    kfd_ioctl_free_memory_of_gpu_args freed{};
    freed.handle = alloc.handle;
    ASSERT_EQ(driver->ioctl(AMDKFD_IOC_FREE_MEMORY_OF_GPU, &freed), 0);
    value = 0;
    EXPECT_NE(access->read(alloc.va_addr + kPage, std::as_writable_bytes(std::span(&value, 1))),
              rocjitsu::amdgpu::VmAccessOutcome::Complete);
    EXPECT_EQ(driver->close(), 0);
    EXPECT_EQ(::munmap(view, alloc.size), 0);
  }
}

TEST_F(SimulatedKfdTest, FixedRemapOverTailRetiresItsPreviousGpuTranslation) {
  constexpr size_t kPage = rocjitsu::KfdProcess::kPageSize;
  for (uint32_t flags : {uint32_t{KFD_IOC_ALLOC_MEM_FLAGS_GTT},
                         uint32_t{KFD_IOC_ALLOC_MEM_FLAGS_VRAM | KFD_IOC_ALLOC_MEM_FLAGS_PUBLIC}}) {
    SCOPED_TRACE(flags);
    util::StringDiagnostic diagnostic;
    auto result = create_test_vm(diagnostic.emitter());
    ASSERT_TRUE(result.succeeded()) << diagnostic.message();
    auto vm = std::move(result).value();
    auto *driver = vm.driver();
    ASSERT_GE(driver->open(), 0);

    kfd_ioctl_alloc_memory_of_gpu_args alloc{};
    alloc.va_addr = 0x500000000ULL;
    alloc.size = 2 * kPage;
    alloc.gpu_id = driver->gpu_id();
    alloc.flags = flags | KFD_IOC_ALLOC_MEM_FLAGS_WRITABLE;
    ASSERT_EQ(driver->ioctl(AMDKFD_IOC_ALLOC_MEMORY_OF_GPU, &alloc), 0);
    auto *original =
        static_cast<uint8_t *>(driver->mmap(nullptr, alloc.size, PROT_READ | PROT_WRITE, MAP_SHARED,
                                            static_cast<off_t>(alloc.mmap_offset)));
    ASSERT_NE(original, MAP_FAILED);
    ASSERT_EQ(grant_allocation_to_gpu(*driver, alloc.handle, driver->gpu_id()), 0);
    const auto access = vm.soc()->gpu_vm().snapshot_vmid(driver->local_process_id());
    ASSERT_TRUE(access);
    uint32_t tail = 0x12345678;
    ASSERT_EQ(access->write(alloc.va_addr + kPage, std::as_bytes(std::span(&tail, 1))),
              rocjitsu::amdgpu::VmAccessOutcome::Complete);

    // A new short view makes the original tail a separate backing record.
    void *prefix = driver->mmap(nullptr, kPage, PROT_READ | PROT_WRITE, MAP_SHARED,
                                static_cast<off_t>(alloc.mmap_offset));
    ASSERT_NE(prefix, MAP_FAILED);
    ASSERT_EQ(driver->mmap(original + kPage, kPage, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_FIXED,
                           static_cast<off_t>(alloc.mmap_offset)),
              original + kPage)
        << "errno=" << errno;
    uint32_t value = 0;
    EXPECT_NE(access->read(alloc.va_addr + kPage, std::as_writable_bytes(std::span(&value, 1))),
              rocjitsu::amdgpu::VmAccessOutcome::Complete);

    ASSERT_EQ(driver->munmap(original + kPage, kPage), 0);
    ASSERT_EQ(driver->mmap_replacing_client_doorbell_views(
                  original + kPage, kPage, PROT_READ | PROT_WRITE,
                  MAP_PRIVATE | MAP_ANONYMOUS | MAP_FIXED, -1, 0),
              original + kPage);
    *reinterpret_cast<uint32_t *>(original + kPage) = 0xDEADBEEF;
    EXPECT_NE(access->read(alloc.va_addr + kPage, std::as_writable_bytes(std::span(&value, 1))),
              rocjitsu::amdgpu::VmAccessOutcome::Complete);

    kfd_ioctl_free_memory_of_gpu_args freed{};
    freed.handle = alloc.handle;
    ASSERT_EQ(driver->ioctl(AMDKFD_IOC_FREE_MEMORY_OF_GPU, &freed), 0);
    EXPECT_NE(access->read(alloc.va_addr + kPage, std::as_writable_bytes(std::span(&value, 1))),
              rocjitsu::amdgpu::VmAccessOutcome::Complete);
    EXPECT_EQ(driver->close(), 0);
    EXPECT_EQ(::munmap(original + kPage, kPage), 0);
  }
}

void check_caller_fixed_replacement(bool exits) {
  constexpr size_t kPage = rocjitsu::KfdProcess::kPageSize;
  for (uint32_t flags : {uint32_t{KFD_IOC_ALLOC_MEM_FLAGS_GTT},
                         uint32_t{KFD_IOC_ALLOC_MEM_FLAGS_VRAM | KFD_IOC_ALLOC_MEM_FLAGS_PUBLIC}}) {
    SCOPED_TRACE(flags);
    util::StringDiagnostic diagnostic;
    auto result = create_test_vm(diagnostic.emitter());
    ASSERT_TRUE(result.succeeded()) << diagnostic.message();
    auto vm = std::move(result).value();
    auto *driver = vm.driver();
    ASSERT_GE(driver->open(), 0);
    auto *cpu = static_cast<uint8_t *>(
        ::mmap(nullptr, 3 * kPage, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0));
    ASSERT_NE(cpu, MAP_FAILED);
    *reinterpret_cast<uint32_t *>(cpu) = 0x12345678;
    *reinterpret_cast<uint32_t *>(cpu + 2 * kPage) = 0x87654321;

    kfd_ioctl_alloc_memory_of_gpu_args alloc{};
    alloc.va_addr = 0x500000000ULL;
    alloc.size = 3 * kPage;
    alloc.gpu_id = driver->gpu_id();
    alloc.flags = flags | KFD_IOC_ALLOC_MEM_FLAGS_WRITABLE;
    ASSERT_EQ(driver->ioctl(AMDKFD_IOC_ALLOC_MEMORY_OF_GPU, &alloc), 0);
    ASSERT_EQ(driver->mmap(cpu, alloc.size, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_FIXED,
                           static_cast<off_t>(alloc.mmap_offset)),
              cpu);
    ASSERT_EQ(grant_allocation_to_gpu(*driver, alloc.handle, driver->gpu_id()), 0);
    const auto access = vm.soc()->gpu_vm().snapshot_vmid(driver->local_process_id());
    ASSERT_TRUE(access);
    uint32_t value = 0;
    ASSERT_EQ(access->read(alloc.va_addr, std::as_writable_bytes(std::span(&value, 1))),
              rocjitsu::amdgpu::VmAccessOutcome::Complete);
    EXPECT_EQ(value, 0x12345678u);

    auto process = driver->find_process(driver->local_process_id());
    ASSERT_NE(process, nullptr);
    const int backing = process->allocations_.at(alloc.handle).backing_fd;
    struct stat file {};
    // Opaque keeper tokens cannot establish which file bytes survived.
    if (exits) {
      ASSERT_GE(backing, 0);
      ASSERT_EQ(::fstat(backing, &file), 0);
      if (!S_ISREG(file.st_mode)) {
        GTEST_SKIP() << "Requires a regular shared backing";
      }
    }
    auto interrupted = [&](size_t page, bool install) {
      auto *target = cpu + page * kPage;
      std::jthread([&] {
        // Borrow the callback as in the interposer. Thread exit can
        // bypass destruction of a heap-allocated std::function target.
        auto replace = [&]() -> void * {
          if (install) {
            EXPECT_EQ(
                ::mmap(target, kPage, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_FIXED, backing, 0),
                target);
          }
          pthread_exit(nullptr);
        };
        driver->replace_client_views(target, {kPage, false}, std::ref(replace));
        FAIL() << "Expected exit during the kernel operation";
      }).join();
      // Check withdrawal directly. A GPU read with no PTE can fall
      // through to a faulting host read at the numerical GPU address.
      std::shared_lock lock(process->page_table_mutex_);
      return process->page_table_.contains((alloc.va_addr >> rocjitsu::KfdProcess::kPageShift) +
                                           page);
    };
    if (exits) {
      *reinterpret_cast<uint32_t *>(cpu + kPage) = 0x87651234;
      const uint32_t gpu = driver->gpu_id();
      kfd_ioctl_unmap_memory_from_gpu_args unmap{};
      unmap.handle = alloc.handle;
      unmap.n_devices = 1;
      unmap.device_ids_array_ptr = reinterpret_cast<uint64_t>(&gpu);
      ASSERT_EQ(driver->ioctl(AMDKFD_IOC_UNMAP_MEMORY_FROM_GPU, &unmap), 0);
      EXPECT_FALSE(interrupted(1, false));
      ASSERT_EQ(grant_allocation_to_gpu(*driver, alloc.handle, gpu), 0);
      ASSERT_EQ(access->read(alloc.va_addr + kPage, std::as_writable_bytes(std::span(&value, 1))),
                rocjitsu::amdgpu::VmAccessOutcome::Complete);
      EXPECT_EQ(value, 0x87651234u);
      ASSERT_TRUE(interrupted(1, false));
      ASSERT_EQ(access->read(alloc.va_addr + kPage, std::as_writable_bytes(std::span(&value, 1))),
                rocjitsu::amdgpu::VmAccessOutcome::Complete);
      EXPECT_EQ(value, 0x87651234u);
    }
    ASSERT_EQ(driver->mmap_replacing_client_doorbell_views(
                  cpu + kPage, kPage, PROT_READ | PROT_WRITE,
                  MAP_PRIVATE | MAP_ANONYMOUS | MAP_FIXED, -1, 0),
              cpu + kPage);
    const auto &fragments = process->allocations_.at(alloc.handle).client_views;
    ASSERT_EQ(fragments.size(), 2u);
    EXPECT_EQ(fragments[0].ptr, cpu);
    EXPECT_EQ(fragments[1].ptr, cpu + 2 * kPage);
    if (!exits) {
      EXPECT_NE(access->read(alloc.va_addr + kPage, std::as_writable_bytes(std::span(&value, 1))),
                rocjitsu::amdgpu::VmAccessOutcome::Complete);
    }
    EXPECT_EQ(access->read(alloc.va_addr + 2 * kPage, std::as_writable_bytes(std::span(&value, 1))),
              rocjitsu::amdgpu::VmAccessOutcome::Complete);
    EXPECT_EQ(value, 0x87654321u);

    if (exits) {
      // The split tail starts at a nonzero file offset. Restoring
      // it after the same inode is remapped at offset zero is unsafe.
      ASSERT_TRUE(interrupted(2, false));
      ASSERT_EQ(
          access->read(alloc.va_addr + 2 * kPage, std::as_writable_bytes(std::span(&value, 1))),
          rocjitsu::amdgpu::VmAccessOutcome::Complete);
      EXPECT_EQ(value, 0x87654321u);
      EXPECT_FALSE(interrupted(2, true));
      EXPECT_EQ(*reinterpret_cast<uint32_t *>(cpu + 2 * kPage), 0x12345678u);
    }
    EXPECT_EQ(driver->close(), 0);
    unsigned char residency = 0;
    EXPECT_EQ(::mincore(cpu + kPage, kPage, &residency), 0);
    EXPECT_EQ(::munmap(cpu, 3 * kPage), 0);
  }
}

TEST_F(SimulatedKfdTest, PartialFixedReplacementOfCallerVramAndGttRetiresGpuPages) {
  check_caller_fixed_replacement(false);
}

TEST_F(SimulatedKfdTest, InterruptedFixedMapChecksCallerBacking) {
  check_caller_fixed_replacement(true);
}
#endif

TEST_F(SimulatedKfdTest, IpcImportRetainsBackingAcrossViewAndReleasesItOnFree) {
  util::StringDiagnostic diagnostic;
  auto result = create_test_vm(diagnostic.emitter());
  ASSERT_TRUE(result.succeeded()) << diagnostic.message();
  auto vm = std::move(result).value();
  auto *driver = vm.driver();
  ASSERT_GE(driver->open(), 0);
  constexpr size_t kPage = rocjitsu::KfdProcess::kPageSize;
  kfd_ioctl_alloc_memory_of_gpu_args source{};
  source.size = 2 * kPage;
  source.gpu_id = driver->gpu_id();
  source.flags = KFD_IOC_ALLOC_MEM_FLAGS_VRAM | KFD_IOC_ALLOC_MEM_FLAGS_WRITABLE;
  ASSERT_EQ(driver->ioctl(AMDKFD_IOC_ALLOC_MEMORY_OF_GPU, &source), 0);
  kfd_ioctl_ipc_export_handle_args exported{};
  exported.handle = source.handle;
  exported.gpu_id = driver->gpu_id();
  ASSERT_EQ(driver->ioctl(AMDKFD_IOC_IPC_EXPORT_HANDLE, &exported), 0);
  kfd_ioctl_ipc_import_handle_args imported{};
  std::memcpy(imported.share_handle, exported.share_handle, sizeof(exported.share_handle));
  imported.gpu_id = driver->gpu_id();
  ASSERT_EQ(driver->ioctl(AMDKFD_IOC_IPC_IMPORT_HANDLE, &imported), 0);
  auto process = driver->find_process(driver->local_process_id());
  ASSERT_NE(process, nullptr);
  const auto &backing = process->allocations_.at(imported.handle);
  const uint64_t imported_va = backing.gpu_va;
  void *internal = backing.host_ptr;
  ASSERT_EQ(grant_allocation_to_gpu(*driver, imported.handle, driver->gpu_id()), 0);
  const auto access = vm.soc()->gpu_vm().snapshot_vmid(driver->local_process_id());
  ASSERT_TRUE(access);
  uint32_t value = 0x12345678;
  ASSERT_EQ(access->write(imported_va + kPage, std::as_bytes(std::span(&value, 1))),
            rocjitsu::amdgpu::VmAccessOutcome::Complete);
  void *view =
      driver->mmap(nullptr, kPage, PROT_NONE, MAP_SHARED, static_cast<off_t>(imported.mmap_offset));
  ASSERT_NE(view, MAP_FAILED);
  value = 0;
  EXPECT_EQ(access->read(imported_va + kPage, std::as_writable_bytes(std::span(&value, 1))),
            rocjitsu::amdgpu::VmAccessOutcome::Complete);
  EXPECT_EQ(value, 0x12345678u);
  uint8_t resident = 0;
  EXPECT_EQ(::mincore(internal, kPage, &resident), 0);

  kfd_ioctl_free_memory_of_gpu_args freed{};
  freed.handle = imported.handle;
  EXPECT_EQ(driver->ioctl(AMDKFD_IOC_FREE_MEMORY_OF_GPU, &freed), 0);
  errno = 0;
  EXPECT_EQ(::mincore(internal, kPage, &resident), -1);
  EXPECT_EQ(errno, ENOMEM);
  // The imported backing and its driver-created client view are released at
  // BO free; caller-owned fixed views remain the caller's responsibility.
  errno = 0;
  EXPECT_EQ(::mincore(view, kPage, &resident), -1);
  EXPECT_EQ(errno, ENOMEM);
  freed.handle = source.handle;
  EXPECT_EQ(driver->ioctl(AMDKFD_IOC_FREE_MEMORY_OF_GPU, &freed), 0);
  EXPECT_EQ(driver->close(), 0);
}

TEST_F(SimulatedKfdTest, DaemonBackingIsReleasedOnFree) {
  util::StringDiagnostic diagnostic;
  auto result = create_test_vm(diagnostic.emitter());
  ASSERT_TRUE(result.succeeded()) << diagnostic.message();
  auto vm = std::move(result).value();
  rocjitsu::SimulatedKfd daemon(*vm.soc(), true);
  daemon.setup_topology(vm.loaded.device, vm.soc()->num_xcds(), vm.loaded.pci);
  const uint32_t process_id = daemon.open_process();
  ASSERT_NE(process_id, 0u);
  kfd_ioctl_alloc_memory_of_gpu_args alloc{};
  alloc.size = 4096;
  alloc.gpu_id = daemon.gpu_id();
  alloc.flags = KFD_IOC_ALLOC_MEM_FLAGS_GTT | KFD_IOC_ALLOC_MEM_FLAGS_WRITABLE;
  ASSERT_EQ(daemon.ioctl(process_id, AMDKFD_IOC_ALLOC_MEMORY_OF_GPU, &alloc), 0);
  auto process = daemon.find_process(process_id);
  ASSERT_NE(process, nullptr);
  void *backing = process->allocations_.at(alloc.handle).host_ptr;
  uint8_t resident = 0;
  ASSERT_EQ(::mincore(backing, alloc.size, &resident), 0);
  kfd_ioctl_free_memory_of_gpu_args freed{};
  freed.handle = alloc.handle;
  EXPECT_EQ(daemon.ioctl(process_id, AMDKFD_IOC_FREE_MEMORY_OF_GPU, &freed), 0);
  errno = 0;
  EXPECT_EQ(::mincore(backing, alloc.size, &resident), -1);
  EXPECT_EQ(errno, ENOMEM);
  EXPECT_EQ(daemon.close(process_id), 0);
}

TEST_F(SimulatedKfdTest, ExportedVramKeepsCoherenceAcrossMappings) {
  util::StringDiagnostic t_diagnostic;
  auto t_result = create_test_vm(t_diagnostic.emitter());
  ASSERT_TRUE(t_result.succeeded()) << t_diagnostic.message();
  auto t = std::move(t_result).value();
  auto *driver = t.driver();
  ASSERT_GE(driver->open(), 0);
  constexpr size_t kBytes = 4096;
  void *reserved = ::mmap(nullptr, kBytes, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
  ASSERT_NE(reserved, MAP_FAILED);
  kfd_ioctl_alloc_memory_of_gpu_args alloc{};
  alloc.va_addr = reinterpret_cast<uint64_t>(reserved);
  alloc.size = kBytes;
  alloc.gpu_id = driver->gpu_id();
  alloc.flags = KFD_IOC_ALLOC_MEM_FLAGS_VRAM | KFD_IOC_ALLOC_MEM_FLAGS_WRITABLE;
  ASSERT_EQ(driver->ioctl(AMDKFD_IOC_ALLOC_MEMORY_OF_GPU, &alloc), 0);
  // The runtime reserves an inaccessible CPU VA; GPU accesses must still work.
  void *remapped = driver->mmap(reserved, kBytes, PROT_NONE, MAP_SHARED | MAP_FIXED,
                                static_cast<off_t>(alloc.mmap_offset));
  ASSERT_EQ(remapped, reserved) << "errno=" << errno;
  const uint32_t gpu_id = driver->gpu_id();
  kfd_ioctl_map_memory_to_gpu_args initial_map{};
  initial_map.handle = alloc.handle;
  initial_map.device_ids_array_ptr = reinterpret_cast<uint64_t>(&gpu_id);
  initial_map.n_devices = 1;
  ASSERT_EQ(driver->ioctl(AMDKFD_IOC_MAP_MEMORY_TO_GPU, &initial_map), 0);
  const auto access = t.soc()->gpu_vm().snapshot_vmid(driver->local_process_id());
  ASSERT_TRUE(access);
  uint32_t value = 0x13572468;
  EXPECT_EQ(access->write(alloc.va_addr, std::as_bytes(std::span(&value, 1))),
            rocjitsu::amdgpu::VmAccessOutcome::Complete);
  value = 0;
  EXPECT_EQ(access->read(alloc.va_addr, std::as_writable_bytes(std::span(&value, 1))),
            rocjitsu::amdgpu::VmAccessOutcome::Complete);
  EXPECT_EQ(value, 0x13572468u);
  EXPECT_EQ(access->query_mtype(alloc.va_addr), rocjitsu::amdgpu::Mtype::RW);
  kfd_ioctl_export_dmabuf_args exported{};
  exported.handle = alloc.handle;
  struct rlimit original_limit {};
  ASSERT_EQ(::getrlimit(RLIMIT_NOFILE, &original_limit), 0);
  struct rlimit exhausted = original_limit;
  exhausted.rlim_cur = 0;
  ASSERT_EQ(::setrlimit(RLIMIT_NOFILE, &exhausted), 0);
  const int failed_export = driver->ioctl(AMDKFD_IOC_EXPORT_DMABUF, &exported);
  const int restored = ::setrlimit(RLIMIT_NOFILE, &original_limit);
  ASSERT_EQ(restored, 0);
  EXPECT_LT(failed_export, 0);
  EXPECT_EQ(access->query_mtype(alloc.va_addr), rocjitsu::amdgpu::Mtype::RW);
  EXPECT_EQ(driver->mapping_flags_for_handle(alloc.handle), alloc.flags);
  ASSERT_EQ(driver->ioctl(AMDKFD_IOC_EXPORT_DMABUF, &exported), 0);
  auto process = driver->find_process(driver->local_process_id());
  ASSERT_NE(process, nullptr);
  EXPECT_EQ(process->allocations_.at(alloc.handle).flags, alloc.flags);
  EXPECT_EQ(access->query_mtype(alloc.va_addr), rocjitsu::amdgpu::Mtype::CC);
  kfd_ioctl_map_memory_to_gpu_args map{};
  map.handle = alloc.handle;
  ASSERT_EQ(driver->ioctl(AMDKFD_IOC_MAP_MEMORY_TO_GPU, &map), 0);
  EXPECT_EQ(access->query_mtype(alloc.va_addr), rocjitsu::amdgpu::Mtype::CC);
  remapped = driver->mmap(reserved, kBytes, PROT_NONE, MAP_SHARED | MAP_FIXED,
                          static_cast<off_t>(alloc.mmap_offset));
  ASSERT_EQ(remapped, reserved) << "errno=" << errno;
  EXPECT_EQ(access->query_mtype(alloc.va_addr), rocjitsu::amdgpu::Mtype::CC);
  // PRIME imports receive these flags and pass them to GEM_VA mapping.
  const uint32_t exported_flags = driver->mapping_flags_for_handle(alloc.handle);
  EXPECT_NE(exported_flags & KFD_IOC_ALLOC_MEM_FLAGS_COHERENT, 0u);
  constexpr uint64_t kImportVa = 0x600000000ull;
  auto gem = driver->begin_gem_va_transaction();
  ASSERT_NE(gem, nullptr);
  constexpr uint64_t kDrmFileId = 1;
  ASSERT_EQ(gem->map(kImportVa, reserved, kBytes, exported_flags, false, kDrmFileId), 0);
  EXPECT_EQ(access->query_mtype(kImportVa), rocjitsu::amdgpu::Mtype::CC);
  EXPECT_TRUE(gem->unmap(kImportVa, kBytes, kDrmFileId));
  gem.reset();
  EXPECT_EQ(::close(exported.dmabuf_fd), 0);
  kfd_ioctl_free_memory_of_gpu_args free_args{};
  free_args.handle = alloc.handle;
  EXPECT_EQ(driver->ioctl(AMDKFD_IOC_FREE_MEMORY_OF_GPU, &free_args), 0);
  EXPECT_EQ(driver->close(), 0);
  EXPECT_EQ(::munmap(reserved, kBytes), 0);
}

TEST_F(SimulatedKfdTest, DoorbellExportIsRejected) {
  util::StringDiagnostic t_diagnostic;
  auto t_result = create_test_vm(t_diagnostic.emitter());
  ASSERT_TRUE(t_result.succeeded()) << t_diagnostic.message();
  auto t = std::move(t_result).value();
  auto *driver = t.driver();
  ASSERT_GE(driver->open(), 0);
  kfd_ioctl_alloc_memory_of_gpu_args doorbell{};
  doorbell.size = 4096;
  doorbell.gpu_id = driver->gpu_id();
  doorbell.flags = KFD_IOC_ALLOC_MEM_FLAGS_DOORBELL | KFD_IOC_ALLOC_MEM_FLAGS_WRITABLE;
  ASSERT_EQ(driver->ioctl(AMDKFD_IOC_ALLOC_MEMORY_OF_GPU, &doorbell), 0);
  kfd_ioctl_export_dmabuf_args exported{};
  exported.handle = doorbell.handle;
  EXPECT_EQ(driver->ioctl(AMDKFD_IOC_EXPORT_DMABUF, &exported), -EINVAL);
  kfd_ioctl_ipc_export_handle_args ipc{};
  ipc.handle = doorbell.handle;
  ipc.gpu_id = driver->gpu_id();
  EXPECT_EQ(driver->ioctl(AMDKFD_IOC_IPC_EXPORT_HANDLE, &ipc), -EINVAL);

  kfd_ioctl_free_memory_of_gpu_args free_args{};
  free_args.handle = doorbell.handle;
  EXPECT_EQ(driver->ioctl(AMDKFD_IOC_FREE_MEMORY_OF_GPU, &free_args), 0);
  EXPECT_EQ(driver->close(), 0);
}

void check_daemon_export_lifecycle(bool fallback) {
  if (fallback) {
    const rlimit limit{2 * 1024 * 1024, 2 * 1024 * 1024};
    ASSERT_EQ(setrlimit(RLIMIT_FSIZE, &limit), 0);
  }
  ASSERT_EQ(setenv("RJ_CONFIG", CONFIG_PATH.c_str(), 1), 0);
  util::StringDiagnostic diagnostic;
  auto result = create_test_vm(diagnostic.emitter());
  ASSERT_TRUE(result.succeeded()) << diagnostic.message();
  auto vm = std::move(result).value();
  rocjitsu::SimulatedKfd daemon(*vm.soc(), /*daemon_mode=*/true);
  const auto process_id = daemon.open_process();
  ASSERT_NE(process_id, 0u);
  const auto count_fds = [] {
    return std::distance(std::filesystem::directory_iterator("/proc/self/fd"),
                         std::filesystem::directory_iterator{});
  };
  const auto before_allocation = count_fds();
  kfd_ioctl_alloc_memory_of_gpu_args allocation{};
  allocation.size = 4 * 1024 * 1024;
  allocation.gpu_id = daemon.gpu_id();
  allocation.flags = KFD_IOC_ALLOC_MEM_FLAGS_VRAM | KFD_IOC_ALLOC_MEM_FLAGS_WRITABLE;
  ASSERT_EQ(daemon.ioctl(process_id, AMDKFD_IOC_ALLOC_MEMORY_OF_GPU, &allocation), 0);
  const auto process = daemon.find_process(process_id);
  ASSERT_NE(process, nullptr);
  const auto &stored = process->allocations_.at(allocation.handle);
  const bool token = rocjitsu::is_memory_backing_token(stored.backing_fd);
  const bool export_needs_file_token =
      !token &&
      fgetxattr(stored.backing_fd, rocjitsu::kmd::kAllocationFlagsXattr, nullptr, 0) < 0 &&
      errno == EOPNOTSUPP;
  if (fallback) {
    ASSERT_TRUE(token);
  }
  const auto access = vm.soc()->gpu_vm().snapshot_vmid(process_id);
  ASSERT_TRUE(access);
  ASSERT_EQ(access->query_mtype(allocation.va_addr), rocjitsu::amdgpu::Mtype::RW);
  ASSERT_FALSE(stored.shared);
  const auto before_export = count_fds();
  for (unsigned attempt = 0; attempt < 3; ++attempt) {
    kfd_ioctl_export_dmabuf_args exported{};
    exported.handle = allocation.handle;
    exported.dmabuf_fd = static_cast<uint32_t>(-1);
    ASSERT_EQ(daemon.ioctl(process_id, AMDKFD_IOC_EXPORT_DMABUF, &exported), 0);
    const int export_fd = static_cast<int>(exported.dmabuf_fd);
    ASSERT_GE(export_fd, 0);
    EXPECT_EQ(rocjitsu::is_memory_backing_token(export_fd), token || export_needs_file_token);
    struct stat exported_backing {};
    ASSERT_EQ(rocjitsu::stat_memory_backing(export_fd, &exported_backing), 0);
    EXPECT_EQ(exported_backing.st_size, static_cast<off_t>(allocation.size));
    void *view = rocjitsu::map_memory_backing(nullptr, 4096, PROT_READ | PROT_WRITE, MAP_SHARED,
                                              export_fd, 0);
    ASSERT_NE(view, MAP_FAILED);
    auto *bytes = static_cast<uint8_t *>(view);
    if (attempt != 0) {
      EXPECT_EQ(bytes[17], static_cast<uint8_t>(attempt));
    }
    bytes[17] = static_cast<uint8_t>(attempt + 1);
    EXPECT_EQ(::munmap(view, 4096), 0);
    EXPECT_EQ(::close(export_fd), 0);
    EXPECT_EQ(count_fds(), before_export);
    EXPECT_TRUE(stored.shared);
    EXPECT_EQ(stored.flags, allocation.flags);
    EXPECT_EQ(access->query_mtype(allocation.va_addr), rocjitsu::amdgpu::Mtype::CC);
  }
  kfd_ioctl_free_memory_of_gpu_args release{};
  release.handle = allocation.handle;
  EXPECT_EQ(daemon.ioctl(process_id, AMDKFD_IOC_FREE_MEMORY_OF_GPU, &release), 0);
  EXPECT_EQ(count_fds(), before_allocation);
  EXPECT_EQ(daemon.close(process_id), 0);
}

TEST(SimulatedKfdDeathTest, DaemonExportPreservesUnforcedBacking) {
  ASSERT_EXIT(
      {
        check_daemon_export_lifecycle(false);
        _exit(::testing::Test::HasFailure() ? 1 : 0);
      },
      ::testing::ExitedWithCode(0), "");
}

TEST(SimulatedKfdDeathTest, DaemonExportPreservesFallbackBacking) {
  ASSERT_EXIT(
      {
        check_daemon_export_lifecycle(true);
        _exit(::testing::Test::HasFailure() ? 1 : 0);
      },
      ::testing::ExitedWithCode(0), "");
}

void block_kfd_memfd_xattrs() {
  sock_filter filter[] = {
      BPF_STMT(BPF_LD | BPF_W | BPF_ABS, offsetof(seccomp_data, nr)),
      BPF_JUMP(BPF_JMP | BPF_JEQ | BPF_K, SYS_fgetxattr, 0, 1),
      BPF_STMT(BPF_RET | BPF_K, SECCOMP_RET_ERRNO | EOPNOTSUPP),
      BPF_JUMP(BPF_JMP | BPF_JEQ | BPF_K, SYS_fsetxattr, 0, 1),
      BPF_STMT(BPF_RET | BPF_K, SECCOMP_RET_ERRNO | EOPNOTSUPP),
      BPF_STMT(BPF_RET | BPF_K, SECCOMP_RET_ALLOW),
  };
  sock_fprog program{static_cast<unsigned short>(std::size(filter)), filter};
  ASSERT_EQ(prctl(PR_SET_NO_NEW_PRIVS, 1, 0, 0, 0), 0);
  ASSERT_EQ(prctl(PR_SET_SECCOMP, SECCOMP_MODE_FILTER, &program), 0);
}

TEST(SimulatedKfdDeathTest, DaemonExportRetainsPolicyWithoutMemfdXattrs) {
  ASSERT_EXIT(
      {
        block_kfd_memfd_xattrs();
        check_daemon_export_lifecycle(false);
        _exit(::testing::Test::HasFailure() ? 1 : 0);
      },
      ::testing::ExitedWithCode(0), "");
}

void check_ipc_reexport_retains_policy_without_memfd_xattrs(bool daemon_mode) {
  block_kfd_memfd_xattrs();
  util::StringDiagnostic diagnostic;
  auto result = create_test_vm(diagnostic.emitter());
  ASSERT_TRUE(result.succeeded()) << diagnostic.message();
  auto vm = std::move(result).value();
  auto *local = vm.driver();
  std::unique_ptr<rocjitsu::SimulatedKfd> daemon;
  uint32_t process_id = 0;
  if (daemon_mode) {
    daemon = std::make_unique<rocjitsu::SimulatedKfd>(*vm.soc(), true);
    process_id = daemon->open_process();
    ASSERT_NE(process_id, 0u);
  } else {
    ASSERT_GE(local->open(), 0);
  }
  const auto send = [&](unsigned long request, void *arg) {
    return daemon_mode ? daemon->ioctl(process_id, request, arg) : local->ioctl(request, arg);
  };
  const uint32_t gpu_id = daemon_mode ? daemon->gpu_id() : local->gpu_id();
  kfd_ioctl_alloc_memory_of_gpu_args allocation{};
  allocation.size = 4096;
  allocation.gpu_id = gpu_id;
  allocation.flags = KFD_IOC_ALLOC_MEM_FLAGS_VRAM | KFD_IOC_ALLOC_MEM_FLAGS_WRITABLE |
                     KFD_IOC_ALLOC_MEM_FLAGS_UNCACHED;
  ASSERT_EQ(send(AMDKFD_IOC_ALLOC_MEMORY_OF_GPU, &allocation), 0);
  kfd_ioctl_map_memory_to_gpu_args map{};
  map.handle = allocation.handle;
  map.n_devices = 1;
  map.device_ids_array_ptr = reinterpret_cast<uint64_t>(&gpu_id);
  ASSERT_EQ(send(AMDKFD_IOC_MAP_MEMORY_TO_GPU, &map), 0);

  kfd_ioctl_export_dmabuf_args first{};
  first.handle = allocation.handle;
  ASSERT_EQ(send(AMDKFD_IOC_EXPORT_DMABUF, &first), 0);
  ASSERT_TRUE(rocjitsu::is_memory_backing_token(first.dmabuf_fd));
  uint32_t first_flags = 0;
  ASSERT_EQ(rocjitsu::get_memory_backing_alloc_flags(first.dmabuf_fd, &first_flags), 1);
  EXPECT_NE(first_flags & KFD_IOC_ALLOC_MEM_FLAGS_COHERENT, 0u);

  kfd_ioctl_ipc_export_handle_args ipc{};
  ipc.handle = allocation.handle;
  ipc.gpu_id = gpu_id;
  ASSERT_EQ(send(AMDKFD_IOC_IPC_EXPORT_HANDLE, &ipc), 0);
  kfd_ioctl_ipc_import_handle_args imported{};
  std::memcpy(imported.share_handle, ipc.share_handle, sizeof(ipc.share_handle));
  imported.gpu_id = gpu_id;
  ASSERT_EQ(send(AMDKFD_IOC_IPC_IMPORT_HANDLE, &imported), 0);
  const auto process = daemon_mode ? daemon->find_process(process_id)
                                   : local->find_process(local->local_process_id());
  ASSERT_NE(process, nullptr);
  ASSERT_TRUE(process->allocations_.at(imported.handle).backing_owner);

  kfd_ioctl_export_dmabuf_args second{};
  second.handle = imported.handle;
  ASSERT_EQ(send(AMDKFD_IOC_EXPORT_DMABUF, &second), 0);
  uint32_t second_flags = 0;
  ASSERT_EQ(rocjitsu::get_memory_backing_alloc_flags(second.dmabuf_fd, &second_flags), 1);
  EXPECT_EQ(second_flags, first_flags);
  EXPECT_EQ(::close(second.dmabuf_fd), 0);
  EXPECT_EQ(::close(first.dmabuf_fd), 0);
  for (uint64_t handle : {imported.handle, allocation.handle}) {
    kfd_ioctl_free_memory_of_gpu_args free_args{};
    free_args.handle = handle;
    EXPECT_EQ(send(AMDKFD_IOC_FREE_MEMORY_OF_GPU, &free_args), 0);
  }
  EXPECT_EQ(daemon_mode ? daemon->close(process_id) : local->close(), 0);
}

TEST(SimulatedKfdDeathTest, LocalIpcReexportRetainsPolicyWithoutMemfdXattrs) {
  ASSERT_EXIT(
      {
        check_ipc_reexport_retains_policy_without_memfd_xattrs(false);
        _exit(::testing::Test::HasFailure() ? 1 : 0);
      },
      ::testing::ExitedWithCode(0), "");
}

TEST(SimulatedKfdDeathTest, DaemonIpcReexportRetainsPolicyWithoutMemfdXattrs) {
  ASSERT_EXIT(
      {
        check_ipc_reexport_retains_policy_without_memfd_xattrs(true);
        _exit(::testing::Test::HasFailure() ? 1 : 0);
      },
      ::testing::ExitedWithCode(0), "");
}

TEST_F(SimulatedKfdTest, ImportedDmabufAliasesPreserveWholeTransactions) {
  rocjitsu::test::ScopedHostMappingObservation observation(true);
  cpu_set_t original_affinity;
  ASSERT_EQ(sched_getaffinity(0, sizeof(original_affinity), &original_affinity), 0);
  const std::string config = std::string(CONFIG_DIR) + "/gfx1250_mi455x.json";
  ASSERT_EQ(setenv("RJ_CONFIG", config.c_str(), 1), 0);
  util::StringDiagnostic diagnostic;
  auto result = create_test_vm(diagnostic.emitter(), config);
  ASSERT_TRUE(result.succeeded()) << diagnostic.message();
  auto vm = std::move(result).value();
  auto *driver = vm.driver();
  ASSERT_GE(driver->open(), 0);
  ASSERT_EQ(sched_setaffinity(0, sizeof(original_affinity), &original_affinity), 0);

  using Transaction = std::array<uint32_t, 32>;
  ASSERT_EQ(vm.memory()->transaction_policy().bytes(), sizeof(Transaction));
  const size_t page = static_cast<size_t>(sysconf(_SC_PAGESIZE));
  const size_t size = 2 * page;
  util::UniqueHandle fd(
      static_cast<int>(syscall(SYS_memfd_create, "rj-import-alias", MFD_CLOEXEC)));
  ASSERT_GE(fd.get(), 0);
  ASSERT_EQ(ftruncate(fd.get(), size), 0);
  auto unmap = [size](void *ptr) {
    auto lock = rocjitsu::host_mapping_lock().lock_exclusive();
    munmap(ptr, size);
  };

  const auto import = [&](void *ptr, uint64_t &handle) {
    kfd_ioctl_import_dmabuf_args args{};
    args.dmabuf_fd = fd.get();
    args.gpu_id = driver->gpu_id();
    args.va_addr = reinterpret_cast<uint64_t>(ptr);
    ASSERT_EQ(driver->ioctl(AMDKFD_IOC_IMPORT_DMABUF, &args), 0);
    ASSERT_EQ(grant_allocation_to_gpu(*driver, args.handle, args.gpu_id), 0);
    handle = args.handle;
  };
  std::array<std::unique_ptr<void, decltype(unmap)>, 2> views{
      std::unique_ptr<void, decltype(unmap)>(nullptr, unmap),
      std::unique_ptr<void, decltype(unmap)>(nullptr, unmap)};
  std::array<uint64_t, 2> handles{};
  for (size_t i = 0; i < views.size(); ++i) {
    auto lock = rocjitsu::host_mapping_lock().lock_exclusive();
    void *ptr = mmap(nullptr, size, PROT_READ | PROT_WRITE, MAP_SHARED, fd.get(), 0);
    lock.unlock();
    ASSERT_NE(ptr, MAP_FAILED);
    views[i].reset(ptr);
    ASSERT_NO_FATAL_FAILURE(import(ptr, handles[i]));
  }
  auto access = vm.soc()->gpu_vm().snapshot_vmid(driver->local_process_id());
  ASSERT_TRUE(access);
  const auto writer_address = reinterpret_cast<uint64_t>(views[0].get()) + page;
  const auto reader_address = reinterpret_cast<uint64_t>(views[1].get());
  Transaction initial{}, observed{};
  initial.fill(0xa5);
  ASSERT_TRUE(access->try_write_contiguous(writer_address, std::as_bytes(std::span(initial))));
  ASSERT_TRUE(
      access->try_read_contiguous(reader_address, std::as_writable_bytes(std::span(observed))));
  EXPECT_NE(observed, initial);
  // Keep the GPU VA and change just the host file offset. The first read
  // warmed the backing identity for the old view.
  {
    auto lock = rocjitsu::host_mapping_lock().lock_exclusive();
    ASSERT_EQ(
        mmap(views[1].get(), page, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_FIXED, fd.get(), page),
        views[1].get());
  }
  ASSERT_TRUE(
      access->try_read_contiguous(reader_address, std::as_writable_bytes(std::span(observed))));
  ASSERT_EQ(observed, initial);

  std::barrier start(2);
  bool wrote = false;
  bool write_failed = false;
  std::jthread writer([&](std::stop_token stop) {
    Transaction value{};
    start.arrive_and_wait();
    for (uint32_t epoch = 1; !stop.stop_requested(); ++epoch) {
      value.fill(epoch);
      if (!access->try_write_contiguous(writer_address, std::as_bytes(std::span(value)))) {
        write_failed = true;
        break;
      }
      wrote = true;
    }
  });
  start.arrive_and_wait();
  for (int i = 0; i < 100000; ++i) {
    ASSERT_TRUE(
        access->try_read_contiguous(reader_address, std::as_writable_bytes(std::span(observed))));
    ASSERT_TRUE(std::ranges::all_of(observed, [&](uint32_t value) { return value == observed[0]; }))
        << "Torn 128-byte transaction at iteration " << i;
  }
  writer.request_stop();
  writer.join();
  EXPECT_TRUE(wrote);
  EXPECT_FALSE(write_failed);
  for (auto handle : handles) {
    kfd_ioctl_free_memory_of_gpu_args args{};
    args.handle = handle;
    EXPECT_EQ(driver->ioctl(AMDKFD_IOC_FREE_MEMORY_OF_GPU, &args), 0);
  }
  EXPECT_EQ(driver->close(), 0);
}

TEST_F(SimulatedKfdTest, ImportedDmabufReexportKeepsTheOriginalBacking) {
  util::StringDiagnostic t_diagnostic;
  auto t_result = create_test_vm(t_diagnostic.emitter());
  ASSERT_TRUE(t_result.succeeded()) << t_diagnostic.message();
  auto t = std::move(t_result).value();
  auto *driver = t.driver();
  ASSERT_GE(driver->open(), 0);
  kfd_ioctl_export_dmabuf_args exported{};
  kfd_ioctl_ipc_export_handle_args ipc{};
  ipc.gpu_id = driver->gpu_id();
  kfd_ioctl_alloc_memory_of_gpu_args alloc{};
  alloc.size = 4096;
  alloc.gpu_id = driver->gpu_id();
  alloc.flags = KFD_IOC_ALLOC_MEM_FLAGS_VRAM | KFD_IOC_ALLOC_MEM_FLAGS_WRITABLE;
  ASSERT_EQ(driver->ioctl(AMDKFD_IOC_ALLOC_MEMORY_OF_GPU, &alloc), 0);
  exported.handle = alloc.handle;
  ASSERT_EQ(driver->ioctl(AMDKFD_IOC_EXPORT_DMABUF, &exported), 0);
  kfd_ioctl_import_dmabuf_args imported{};
  imported.dmabuf_fd = exported.dmabuf_fd;
  imported.gpu_id = driver->gpu_id();
  ASSERT_EQ(driver->ioctl(AMDKFD_IOC_IMPORT_DMABUF, &imported), 0);
  kfd_ioctl_export_dmabuf_args reexported{};
  reexported.handle = imported.handle;
  ASSERT_EQ(driver->ioctl(AMDKFD_IOC_EXPORT_DMABUF, &reexported), 0);
  struct stat original {
  }, again{};
  ASSERT_EQ(rocjitsu::stat_memory_backing(exported.dmabuf_fd, &original), 0);
  ASSERT_EQ(rocjitsu::stat_memory_backing(reexported.dmabuf_fd, &again), 0);
  EXPECT_EQ(again.st_dev, original.st_dev);
  EXPECT_EQ(again.st_ino, original.st_ino);
  void *source = rocjitsu::map_memory_backing(nullptr, 4096, PROT_READ | PROT_WRITE, MAP_SHARED,
                                              exported.dmabuf_fd, 0);
  void *view = rocjitsu::map_memory_backing(nullptr, 4096, PROT_READ | PROT_WRITE, MAP_SHARED,
                                            reexported.dmabuf_fd, 0);
  ASSERT_NE(source, MAP_FAILED);
  ASSERT_NE(view, MAP_FAILED);
  *static_cast<uint32_t *>(source) = 0xaaaa;
  EXPECT_EQ(*static_cast<uint32_t *>(view), 0xaaaau);
  *static_cast<uint32_t *>(view) = 0xbbbb;
  EXPECT_EQ(*static_cast<uint32_t *>(source), 0xbbbbu);
  EXPECT_EQ(::munmap(source, 4096), 0);
  EXPECT_EQ(::munmap(view, 4096), 0);
  EXPECT_EQ(::close(reexported.dmabuf_fd), 0);
  ipc.handle = imported.handle;
  ASSERT_EQ(driver->ioctl(AMDKFD_IOC_IPC_EXPORT_HANDLE, &ipc), 0);
  kfd_ioctl_ipc_import_handle_args ipc_import{};
  std::memcpy(ipc_import.share_handle, ipc.share_handle, sizeof(ipc.share_handle));
  ipc_import.gpu_id = driver->gpu_id();
  ASSERT_EQ(driver->ioctl(AMDKFD_IOC_IPC_IMPORT_HANDLE, &ipc_import), 0);
  EXPECT_EQ(::close(exported.dmabuf_fd), 0);
  for (uint64_t handle : {ipc_import.handle, imported.handle, alloc.handle}) {
    kfd_ioctl_free_memory_of_gpu_args free_args{};
    free_args.handle = handle;
    EXPECT_EQ(driver->ioctl(AMDKFD_IOC_FREE_MEMORY_OF_GPU, &free_args), 0);
  }
  EXPECT_EQ(driver->close(), 0);
}

TEST_F(SimulatedKfdTest, GwsAndDebuggerAdmissionAreMutuallyExclusiveOnGfx1100) {
  const auto config_path =
      (std::filesystem::path(CONFIG_PATH).parent_path() / "gfx1100_w7900.json").string();
  util::StringDiagnostic t_diagnostic;
  auto t_result = create_test_vm(t_diagnostic.emitter(), config_path);
  ASSERT_TRUE(t_result.succeeded()) << t_diagnostic.message();
  auto t = std::move(t_result).value();
  auto *driver = t.driver();
  ASSERT_GE(driver->open(), 0);
  alignas(4096) std::array<uint8_t, 4096> ring{};
  uint64_t read_pointer = 0, write_pointer = 0;
  kfd_ioctl_create_queue_args queue{};
  queue.ring_base_address = reinterpret_cast<uint64_t>(ring.data());
  queue.ring_size = ring.size();
  queue.read_pointer_address = reinterpret_cast<uint64_t>(&read_pointer);
  queue.write_pointer_address = reinterpret_cast<uint64_t>(&write_pointer);
  queue.gpu_id = driver->gpu_id();
  queue.queue_type = KFD_IOC_QUEUE_TYPE_COMPUTE_AQL;
  ASSERT_EQ(driver->ioctl(AMDKFD_IOC_CREATE_QUEUE, &queue), 0);
  const int notifier = eventfd(0, EFD_CLOEXEC | EFD_NONBLOCK);
  ASSERT_GE(notifier, 0);
  kfd_ioctl_alloc_queue_gws_args grant{};
  grant.queue_id = queue.queue_id;
  grant.num_gws = 1;
  ASSERT_EQ(driver->ioctl(AMDKFD_IOC_ALLOC_QUEUE_GWS, &grant), 0);
  kfd_ioctl_dbg_trap_args debug{};
  debug.pid = static_cast<uint32_t>(getpid());
  debug.op = KFD_IOC_DBG_TRAP_ENABLE;
  debug.enable.dbg_fd = notifier;
  EXPECT_EQ(driver->ioctl(AMDKFD_IOC_DBG_TRAP, &debug), -EBUSY);
  grant.num_gws = 0;
  ASSERT_EQ(driver->ioctl(AMDKFD_IOC_ALLOC_QUEUE_GWS, &grant), 0);
  ASSERT_EQ(driver->ioctl(AMDKFD_IOC_DBG_TRAP, &debug), 0);
  grant.num_gws = 1;
  grant.first_gws = 123;
  EXPECT_EQ(driver->ioctl(AMDKFD_IOC_ALLOC_QUEUE_GWS, &grant), -EBUSY);
  EXPECT_EQ(grant.first_gws, 123u);
  debug.op = KFD_IOC_DBG_TRAP_DISABLE;
  ASSERT_EQ(driver->ioctl(AMDKFD_IOC_DBG_TRAP, &debug), 0);
  EXPECT_EQ(driver->ioctl(AMDKFD_IOC_ALLOC_QUEUE_GWS, &grant), 0);
  kfd_ioctl_destroy_queue_args destroy{};
  destroy.queue_id = queue.queue_id;
  EXPECT_EQ(driver->ioctl(AMDKFD_IOC_DESTROY_QUEUE, &destroy), 0);
  EXPECT_EQ(driver->close(), 0);
  ::close(notifier);
}

TEST_F(SimulatedKfdTest, GwsAndDebuggerCoexistOnGfx908) {
  const auto config_path =
      (std::filesystem::path(CONFIG_PATH).parent_path() / "gfx942_cdna3.json").string();
  util::StringDiagnostic t_diagnostic;
  auto t_result = create_test_vm(t_diagnostic.emitter(), config_path, 90008);
  ASSERT_TRUE(t_result.succeeded()) << t_diagnostic.message();
  auto t = std::move(t_result).value();
  auto *driver = t.driver();
  ASSERT_GE(driver->open(), 0);
  alignas(4096) std::array<uint8_t, 4096> ring{};
  uint64_t read_pointer = 0, write_pointer = 0;
  kfd_ioctl_create_queue_args queue{};
  queue.ring_base_address = reinterpret_cast<uint64_t>(ring.data());
  queue.ring_size = ring.size();
  queue.read_pointer_address = reinterpret_cast<uint64_t>(&read_pointer);
  queue.write_pointer_address = reinterpret_cast<uint64_t>(&write_pointer);
  queue.gpu_id = driver->gpu_id();
  queue.queue_type = KFD_IOC_QUEUE_TYPE_COMPUTE_AQL;
  ASSERT_EQ(driver->ioctl(AMDKFD_IOC_CREATE_QUEUE, &queue), 0);
  const int notifier = eventfd(0, EFD_CLOEXEC | EFD_NONBLOCK);
  ASSERT_GE(notifier, 0);
  kfd_ioctl_alloc_queue_gws_args grant{};
  grant.queue_id = queue.queue_id;
  grant.num_gws = 1;
  ASSERT_EQ(driver->ioctl(AMDKFD_IOC_ALLOC_QUEUE_GWS, &grant), 0);
  kfd_ioctl_dbg_trap_args debug{};
  debug.pid = static_cast<uint32_t>(getpid());
  debug.op = KFD_IOC_DBG_TRAP_ENABLE;
  debug.enable.dbg_fd = notifier;
  ASSERT_EQ(driver->ioctl(AMDKFD_IOC_DBG_TRAP, &debug), 0);
  debug.op = KFD_IOC_DBG_TRAP_DISABLE;
  ASSERT_EQ(driver->ioctl(AMDKFD_IOC_DBG_TRAP, &debug), 0);
  debug.op = KFD_IOC_DBG_TRAP_ENABLE;
  grant.num_gws = 0;
  ASSERT_EQ(driver->ioctl(AMDKFD_IOC_ALLOC_QUEUE_GWS, &grant), 0);
  ASSERT_EQ(driver->ioctl(AMDKFD_IOC_DBG_TRAP, &debug), 0);
  grant.num_gws = 1;
  grant.first_gws = 123;
  EXPECT_EQ(driver->ioctl(AMDKFD_IOC_ALLOC_QUEUE_GWS, &grant), 0);
  EXPECT_EQ(grant.first_gws, 0u);
  debug.op = KFD_IOC_DBG_TRAP_DISABLE;
  ASSERT_EQ(driver->ioctl(AMDKFD_IOC_DBG_TRAP, &debug), 0);
  kfd_ioctl_destroy_queue_args destroy{};
  destroy.queue_id = queue.queue_id;
  EXPECT_EQ(driver->ioctl(AMDKFD_IOC_DESTROY_QUEUE, &destroy), 0);
  EXPECT_EQ(driver->close(), 0);
  ::close(notifier);
}

TEST_F(SimulatedKfdTest, GwsAllocationValidatesAndReleasesQueueOwnership) {
  util::StringDiagnostic t_diagnostic;
  auto t_result = create_test_vm(t_diagnostic.emitter());
  ASSERT_TRUE(t_result.succeeded()) << t_diagnostic.message();
  auto t = std::move(t_result).value();
  auto *driver = t.driver();
  ASSERT_NE(driver, nullptr);
  ASSERT_GE(driver->open(), 0);
  alignas(4096) std::array<uint8_t, 4096> ring{};
  uint64_t read_pointer = 0;
  uint64_t write_pointer = 0;
  auto create = [&](uint32_t type) {
    kfd_ioctl_create_queue_args args{};
    args.ring_base_address = reinterpret_cast<uint64_t>(ring.data());
    args.ring_size = ring.size();
    args.read_pointer_address = reinterpret_cast<uint64_t>(&read_pointer);
    args.write_pointer_address = reinterpret_cast<uint64_t>(&write_pointer);
    args.gpu_id = driver->gpu_id();
    args.queue_type = type;
    EXPECT_EQ(driver->ioctl(AMDKFD_IOC_CREATE_QUEUE, &args), 0);
    return args.queue_id;
  };
  const auto first = create(KFD_IOC_QUEUE_TYPE_COMPUTE_AQL);
  const auto second = create(KFD_IOC_QUEUE_TYPE_COMPUTE);
  const auto sdma = create(KFD_IOC_QUEUE_TYPE_SDMA);
  auto grant = [&](uint32_t queue, uint32_t count, int expected) {
    kfd_ioctl_alloc_queue_gws_args args{};
    args.queue_id = queue;
    args.num_gws = count;
    args.first_gws = 123;
    EXPECT_EQ(driver->ioctl(AMDKFD_IOC_ALLOC_QUEUE_GWS, &args), expected);
    EXPECT_EQ(args.first_gws, queue == ~uint32_t{0} || queue == sdma ||
                                      (queue == second && count == 1 && expected == -EINVAL)
                                  ? 123u
                                  : 0u);
  };
  grant(~uint32_t{0}, 1, -EINVAL);
  grant(sdma, 1, -EINVAL);
  grant(first, 65, 0);
  grant(first, 0, 0);
  grant(first, 0, -EINVAL);
  grant(first, 1, 0);
  grant(first, 64, -EBUSY);
  grant(second, 1, -EBUSY);
  grant(second, 0, -EINVAL);
  grant(first, 0, 0);
  grant(second, 64, 0);
  kfd_ioctl_destroy_queue_args destroy{};
  destroy.queue_id = second;
  ASSERT_EQ(driver->ioctl(AMDKFD_IOC_DESTROY_QUEUE, &destroy), 0);
  grant(second, 1, -EINVAL);
  grant(first, 64, 0);
  grant(first, 0, 0);
  for (auto queue : {first, sdma}) {
    destroy.queue_id = queue;
    EXPECT_EQ(driver->ioctl(AMDKFD_IOC_DESTROY_QUEUE, &destroy), 0);
  }
  EXPECT_EQ(driver->close(), 0);
}

TEST_F(SimulatedKfdTest, DoorbellClientRemapKeepsDriverAliasStableWhenOffsetRecycles) {
  util::StringDiagnostic t_diagnostic;
  auto t_result = create_test_vm(t_diagnostic.emitter());
  ASSERT_TRUE(t_result.succeeded()) << t_diagnostic.message();
  auto t = std::move(t_result).value();
  auto *driver = t.driver();
  ASSERT_NE(driver, nullptr);
  ASSERT_GE(driver->open(), 0);

  const long host_page_size = ::sysconf(_SC_PAGESIZE);
  ASSERT_GT(host_page_size, 0);
  const size_t doorbell_page_size = static_cast<size_t>(host_page_size);
  const off_t doorbell_mmap_offset = static_cast<off_t>(
      rocjitsu::KFD_MMAP_TYPE_DOORBELL | rocjitsu::kfd_mmap_gpu_id(driver->gpu_id()));

  void *client_page = driver->mmap(nullptr, doorbell_page_size, PROT_READ | PROT_WRITE, MAP_SHARED,
                                   doorbell_mmap_offset);
  ASSERT_NE(client_page, MAP_FAILED);

  auto &fresh_slot = *static_cast<uint64_t *>(client_page);
  std::atomic_ref<uint64_t>(fresh_slot).store(0, std::memory_order_release);

  alignas(4096) std::array<uint8_t, 4096> ring{};
  alignas(uint64_t) uint64_t read_pointer = 0;
  alignas(uint64_t) uint64_t write_pointer = 0;

  kfd_ioctl_create_queue_args first_queue{};
  first_queue.ring_base_address = reinterpret_cast<uint64_t>(ring.data());
  first_queue.ring_size = ring.size();
  first_queue.read_pointer_address = reinterpret_cast<uint64_t>(&read_pointer);
  first_queue.write_pointer_address = reinterpret_cast<uint64_t>(&write_pointer);
  first_queue.gpu_id = driver->gpu_id();
  first_queue.queue_type = KFD_IOC_QUEUE_TYPE_COMPUTE_AQL;
  ASSERT_EQ(driver->ioctl(AMDKFD_IOC_CREATE_QUEUE, &first_queue), 0);

  EXPECT_EQ(first_queue.doorbell_offset % doorbell_page_size, 0u);
  EXPECT_EQ(std::atomic_ref<uint64_t>(fresh_slot).load(std::memory_order_acquire), UINT64_MAX);

  kfd_ioctl_destroy_queue_args destroy_first{};
  destroy_first.queue_id = first_queue.queue_id;
  ASSERT_EQ(driver->ioctl(AMDKFD_IOC_DESTROY_QUEUE, &destroy_first), 0);

  // Leave a non-sentinel value in the freed slot, then exercise the driver's
  // re-mmap path. The backing and monitor alias must survive this client-view
  // replacement rather than being recreated or orphaned.
  auto *doorbell_slot = reinterpret_cast<uint64_t *>(
      static_cast<char *>(client_page) + (first_queue.doorbell_offset % doorbell_page_size));
  std::atomic_ref<uint64_t>(*doorbell_slot).store(0, std::memory_order_release);
  ASSERT_EQ(driver->mmap(client_page, doorbell_page_size, PROT_READ | PROT_WRITE,
                         MAP_SHARED | MAP_FIXED, doorbell_mmap_offset),
            client_page);

  // Replace the client address with an inaccessible anonymous mapping, exactly
  // as a runtime remap can replace the view returned by KFD. Driver-side queue
  // initialization must never dereference this address.
  ASSERT_EQ(::mmap(client_page, doorbell_page_size, PROT_NONE,
                   MAP_PRIVATE | MAP_ANONYMOUS | MAP_FIXED, -1, 0),
            client_page);

  kfd_ioctl_create_queue_args second_queue{};
  second_queue.ring_base_address = reinterpret_cast<uint64_t>(ring.data());
  second_queue.ring_size = ring.size();
  second_queue.read_pointer_address = reinterpret_cast<uint64_t>(&read_pointer);
  second_queue.write_pointer_address = reinterpret_cast<uint64_t>(&write_pointer);
  second_queue.gpu_id = driver->gpu_id();
  second_queue.queue_type = KFD_IOC_QUEUE_TYPE_COMPUTE_AQL;
  ASSERT_EQ(driver->ioctl(AMDKFD_IOC_CREATE_QUEUE, &second_queue), 0);
  EXPECT_EQ(second_queue.doorbell_offset, first_queue.doorbell_offset);

  // Restore the client view and verify that recycled-slot initialization went
  // through the stable alias into the same canonical backing.
  ASSERT_EQ(driver->mmap(client_page, doorbell_page_size, PROT_READ | PROT_WRITE,
                         MAP_SHARED | MAP_FIXED, doorbell_mmap_offset),
            client_page);
  doorbell_slot = reinterpret_cast<uint64_t *>(static_cast<char *>(client_page) +
                                               (second_queue.doorbell_offset % doorbell_page_size));
  EXPECT_EQ(std::atomic_ref<uint64_t>(*doorbell_slot).load(std::memory_order_acquire),
            ~uint64_t(0));

  kfd_ioctl_destroy_queue_args destroy_second{};
  destroy_second.queue_id = second_queue.queue_id;
  EXPECT_EQ(driver->ioctl(AMDKFD_IOC_DESTROY_QUEUE, &destroy_second), 0);
  EXPECT_EQ(driver->close(), 0);
}

TEST_F(SimulatedKfdTest, AdditionalDoorbellMmapKeepsEarlierClientViewLive) {
  util::StringDiagnostic t_diagnostic;
  auto t_result = create_test_vm(t_diagnostic.emitter());
  ASSERT_TRUE(t_result.succeeded()) << t_diagnostic.message();
  auto t = std::move(t_result).value();
  auto *driver = t.driver();
  ASSERT_NE(driver, nullptr);
  ASSERT_GE(driver->open(), 0);

  const long host_page_size = ::sysconf(_SC_PAGESIZE);
  ASSERT_GT(host_page_size, 0);
  const size_t doorbell_page_size = static_cast<size_t>(host_page_size);
  const off_t doorbell_mmap_offset = static_cast<off_t>(
      rocjitsu::KFD_MMAP_TYPE_DOORBELL | rocjitsu::kfd_mmap_gpu_id(driver->gpu_id()));

  void *first = driver->mmap(nullptr, doorbell_page_size, PROT_READ | PROT_WRITE, MAP_SHARED,
                             doorbell_mmap_offset);
  ASSERT_NE(first, MAP_FAILED);
  void *second = driver->mmap(nullptr, doorbell_page_size, PROT_READ | PROT_WRITE, MAP_SHARED,
                              doorbell_mmap_offset);
  ASSERT_NE(second, MAP_FAILED);
  ASSERT_NE(second, first);

  auto *first_slot = static_cast<uint64_t *>(first);
  auto *second_slot = static_cast<uint64_t *>(second);
  std::atomic_ref<uint64_t>(*first_slot).store(0x123456789abcdef0ULL, std::memory_order_release);
  EXPECT_EQ(std::atomic_ref<uint64_t>(*second_slot).load(std::memory_order_acquire),
            0x123456789abcdef0ULL);
  EXPECT_EQ(driver->close(), 0);
}

/// @brief Block until a mapping change is genuinely stuck behind the lock.
/// @details Sleeping and observing that nothing happened proves nothing: an
/// implementation that takes no lock passes that check whenever the machine is
/// busy enough to leave the worker unscheduled. Waiting for the blocked-writer
/// count instead makes the block a fact, and an implementation that never
/// takes the lock fails here rather than passing by accident.
[[nodiscard]] bool wait_for_blocked_mapping_change() {
  const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(10);
  while (rocjitsu::host_mapping_lock().blocked_writers() == 0) {
    if (std::chrono::steady_clock::now() > deadline) {
      return false;
    }
    std::this_thread::yield();
  }
  return true;
}

/// @brief Backing an allocation must not replace a page an access is holding.
/// @details A MAP_FIXED replacement over a client range is the same hazard as
/// the application's own mmap: an emulated atomic establishes that a page is
/// writable and then stores through it, so a mapping change in between stores
/// into whatever replaced the page. The interposer takes this lock around the
/// application's mapping calls; the driver's own MAP_FIXED paths are reached
/// without passing through it, so they have to take it themselves. Standing in
/// for an in-flight atomic by holding the lock shared here.
TEST_F(SimulatedKfdTest, FixedAllocationMmapWaitsForInFlightHostAccesses) {
  util::StringDiagnostic t_diagnostic;
  auto t_result = create_test_vm(t_diagnostic.emitter());
  ASSERT_TRUE(t_result.succeeded()) << t_diagnostic.message();
  auto t = std::move(t_result).value();
  auto *driver = t.driver();
  ASSERT_NE(driver, nullptr);
  ASSERT_GE(driver->open(), 0);

  const long host_page_size = ::sysconf(_SC_PAGESIZE);
  ASSERT_GT(host_page_size, 0);
  const size_t page_size = static_cast<size_t>(host_page_size);

  void *target =
      ::mmap(nullptr, page_size, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
  ASSERT_NE(target, MAP_FAILED);

  kfd_ioctl_alloc_memory_of_gpu_args alloc{};
  alloc.va_addr = reinterpret_cast<uint64_t>(target);
  alloc.mmap_offset = reinterpret_cast<uint64_t>(target);
  alloc.size = page_size;
  alloc.gpu_id = driver->gpu_id();
  alloc.flags = KFD_IOC_ALLOC_MEM_FLAGS_USERPTR | KFD_IOC_ALLOC_MEM_FLAGS_WRITABLE;
  ASSERT_EQ(driver->ioctl(driver->local_process_id(), AMDKFD_IOC_ALLOC_MEMORY_OF_GPU, &alloc), 0);

  std::atomic<bool> completed{false};
  auto held = rocjitsu::host_mapping_lock().lock_shared();
  std::thread mapper([&] {
    driver->mmap(target, page_size, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_FIXED,
                 static_cast<off_t>(alloc.mmap_offset));
    completed.store(true, std::memory_order_release);
  });

  const bool blocked = wait_for_blocked_mapping_change();
  EXPECT_TRUE(blocked) << "the driver never took the mapping lock for this operation";
  EXPECT_FALSE(!blocked || completed.load(std::memory_order_acquire))
      << "the driver replaced a mapping while an access held a pointer into it";

  held.unlock();
  mapper.join();
  EXPECT_TRUE(completed.load(std::memory_order_acquire));

  EXPECT_EQ(driver->close(), 0);
  ::munmap(target, page_size);
}

/// @brief Tearing an allocation down must not pull a page out from under one.
/// @details Sharper than the replacement case: teardown drops the GPU page-table
/// entry first, so a concurrent access misses the page table, falls through to
/// the identity path, and validates the very host page this is about to remove.
/// Routed through the driver rather than the interposer, so the interposer's own
/// lock never sees it.
TEST_F(SimulatedKfdTest, AllocationMunmapWaitsForInFlightHostAccesses) {
  util::StringDiagnostic t_diagnostic;
  auto t_result = create_test_vm(t_diagnostic.emitter());
  ASSERT_TRUE(t_result.succeeded()) << t_diagnostic.message();
  auto t = std::move(t_result).value();
  auto *driver = t.driver();
  ASSERT_NE(driver, nullptr);
  ASSERT_GE(driver->open(), 0);

  const long host_page_size = ::sysconf(_SC_PAGESIZE);
  ASSERT_GT(host_page_size, 0);
  const size_t page_size = static_cast<size_t>(host_page_size);

  void *target =
      ::mmap(nullptr, page_size, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
  ASSERT_NE(target, MAP_FAILED);

  kfd_ioctl_alloc_memory_of_gpu_args alloc{};
  alloc.va_addr = reinterpret_cast<uint64_t>(target);
  alloc.mmap_offset = reinterpret_cast<uint64_t>(target);
  alloc.size = page_size;
  alloc.gpu_id = driver->gpu_id();
  alloc.flags = KFD_IOC_ALLOC_MEM_FLAGS_USERPTR | KFD_IOC_ALLOC_MEM_FLAGS_WRITABLE;
  ASSERT_EQ(driver->ioctl(driver->local_process_id(), AMDKFD_IOC_ALLOC_MEMORY_OF_GPU, &alloc), 0);
  ASSERT_EQ(driver->mmap(target, page_size, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_FIXED,
                         static_cast<off_t>(alloc.mmap_offset)),
            target);

  std::atomic<bool> completed{false};
  auto held = rocjitsu::host_mapping_lock().lock_shared();
  std::thread unmapper([&] {
    driver->munmap(target, page_size);
    completed.store(true, std::memory_order_release);
  });

  const bool blocked = wait_for_blocked_mapping_change();
  EXPECT_TRUE(blocked) << "the driver never took the mapping lock for this operation";
  EXPECT_FALSE(!blocked || completed.load(std::memory_order_acquire))
      << "the driver withdrew a mapping while an access held a pointer into it";

  held.unlock();
  unmapper.join();
  EXPECT_TRUE(completed.load(std::memory_order_acquire));

  EXPECT_EQ(driver->close(), 0);
}

/// @brief Final close must not unmap a caller-reserved range the caller still holds.
/// @details A local allocation at a caller-provided VA is memfd-backed, and the
/// MAP_FIXED mmap that follows installs the memfd view over the caller's own
/// mapping. That range remains the caller's, so teardown must leave it mapped.
TEST_F(SimulatedKfdTest, FinalCloseLeavesCallerReservedMappingMapped) {
  util::StringDiagnostic t_diagnostic;
  auto t_result = create_test_vm(t_diagnostic.emitter());
  ASSERT_TRUE(t_result.succeeded()) << t_diagnostic.message();
  auto t = std::move(t_result).value();
  auto *driver = t.driver();
  ASSERT_NE(driver, nullptr);
  ASSERT_GE(driver->open(), 0);

  const size_t page_size = static_cast<size_t>(::sysconf(_SC_PAGESIZE));
  void *target =
      ::mmap(nullptr, page_size, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
  ASSERT_NE(target, MAP_FAILED);

  kfd_ioctl_alloc_memory_of_gpu_args alloc{};
  alloc.va_addr = reinterpret_cast<uint64_t>(target);
  alloc.size = page_size;
  alloc.gpu_id = driver->gpu_id();
  alloc.flags = KFD_IOC_ALLOC_MEM_FLAGS_GTT | KFD_IOC_ALLOC_MEM_FLAGS_WRITABLE;
  ASSERT_EQ(driver->ioctl(driver->local_process_id(), AMDKFD_IOC_ALLOC_MEMORY_OF_GPU, &alloc), 0);
  ASSERT_EQ(driver->mmap(target, page_size, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_FIXED,
                         static_cast<off_t>(alloc.mmap_offset)),
            target);

  EXPECT_EQ(driver->close(), 0);

  unsigned char resident = 0;
  EXPECT_EQ(::mincore(target, page_size, &resident), 0)
      << "final close unmapped a range the caller still owns";
  ::munmap(target, page_size);
}

/// @brief A doorbell MAP_FIXED must not replace a page an access is holding.
/// @details The interposer hands a MAP_FIXED mmap straight to the driver, so
/// this replacement never passes through the interposer's lock either.
TEST_F(SimulatedKfdTest, FixedDoorbellMmapWaitsForInFlightHostAccesses) {
  util::StringDiagnostic t_diagnostic;
  auto t_result = create_test_vm(t_diagnostic.emitter());
  ASSERT_TRUE(t_result.succeeded()) << t_diagnostic.message();
  auto t = std::move(t_result).value();
  auto *driver = t.driver();
  ASSERT_NE(driver, nullptr);
  ASSERT_GE(driver->open(), 0);

  const long host_page_size = ::sysconf(_SC_PAGESIZE);
  ASSERT_GT(host_page_size, 0);
  const size_t doorbell_page_size = static_cast<size_t>(host_page_size);
  const off_t doorbell_mmap_offset = static_cast<off_t>(
      rocjitsu::KFD_MMAP_TYPE_DOORBELL | rocjitsu::kfd_mmap_gpu_id(driver->gpu_id()));

  void *target = ::mmap(nullptr, doorbell_page_size, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
  ASSERT_NE(target, MAP_FAILED);
  ASSERT_EQ(::munmap(target, doorbell_page_size), 0);

  std::atomic<bool> completed{false};
  auto held = rocjitsu::host_mapping_lock().lock_shared();
  std::thread mapper([&] {
    driver->force_next_doorbell_monitor_mmap_at_for_testing(target);
    driver->mmap(target, doorbell_page_size, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_FIXED,
                 doorbell_mmap_offset);
    completed.store(true, std::memory_order_release);
  });

  const bool blocked = wait_for_blocked_mapping_change();
  EXPECT_TRUE(blocked) << "the driver never took the mapping lock for this operation";
  EXPECT_FALSE(!blocked || completed.load(std::memory_order_acquire))
      << "the driver replaced a doorbell page while an access held a pointer into it";

  held.unlock();
  mapper.join();
  EXPECT_TRUE(completed.load(std::memory_order_acquire));

  EXPECT_EQ(driver->close(), 0);
}

TEST_F(SimulatedKfdTest, FirstFixedDoorbellMmapKeepsMonitorAliasPrivate) {
  util::StringDiagnostic t_diagnostic;
  auto t_result = create_test_vm(t_diagnostic.emitter());
  ASSERT_TRUE(t_result.succeeded()) << t_diagnostic.message();
  auto t = std::move(t_result).value();
  auto *driver = t.driver();
  ASSERT_NE(driver, nullptr);
  ASSERT_GE(driver->open(), 0);

  const long host_page_size = ::sysconf(_SC_PAGESIZE);
  ASSERT_GT(host_page_size, 0);
  const size_t doorbell_page_size = static_cast<size_t>(host_page_size);
  const off_t doorbell_mmap_offset = static_cast<off_t>(
      rocjitsu::KFD_MMAP_TYPE_DOORBELL | rocjitsu::kfd_mmap_gpu_id(driver->gpu_id()));

  void *target = ::mmap(nullptr, doorbell_page_size, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
  ASSERT_NE(target, MAP_FAILED);
  ASSERT_EQ(::munmap(target, doorbell_page_size), 0);

  driver->force_next_doorbell_monitor_mmap_at_for_testing(target);
  ASSERT_EQ(driver->mmap(target, doorbell_page_size, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_FIXED,
                         doorbell_mmap_offset),
            target);
  auto process = driver->find_process(driver->local_process_id());
  ASSERT_NE(process, nullptr);
  void *monitor = process->gpu(0).doorbell_monitor_page;
  ASSERT_NE(monitor, nullptr);
  EXPECT_NE(monitor, target);

  EXPECT_EQ(driver->mmap(target, doorbell_page_size, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_FIXED,
                         doorbell_mmap_offset),
            target);
  EXPECT_EQ(process->gpu(0).doorbell_monitor_page, monitor);
  EXPECT_EQ(driver->close(), 0);
}

TEST_F(SimulatedKfdTest, FailedMonitorMmapPreservesFixedTarget) {
  util::StringDiagnostic t_diagnostic;
  auto t_result = create_test_vm(t_diagnostic.emitter());
  ASSERT_TRUE(t_result.succeeded()) << t_diagnostic.message();
  auto t = std::move(t_result).value();
  auto *driver = t.driver();
  ASSERT_NE(driver, nullptr);
  ASSERT_GE(driver->open(), 0);

  const long host_page_size = ::sysconf(_SC_PAGESIZE);
  ASSERT_GT(host_page_size, 0);
  const size_t doorbell_page_size = static_cast<size_t>(host_page_size);
  const off_t doorbell_mmap_offset = static_cast<off_t>(
      rocjitsu::KFD_MMAP_TYPE_DOORBELL | rocjitsu::kfd_mmap_gpu_id(driver->gpu_id()));

  void *target = ::mmap(nullptr, doorbell_page_size, PROT_READ | PROT_WRITE,
                        MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
  ASSERT_NE(target, MAP_FAILED);
  auto *bytes = static_cast<uint8_t *>(target);
  bytes[0] = 0x5a;
  bytes[doorbell_page_size - 1] = 0xa5;

  driver->fail_next_doorbell_monitor_mmap_for_testing();
  errno = 0;
  EXPECT_EQ(driver->mmap(target, doorbell_page_size, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_FIXED,
                         doorbell_mmap_offset),
            MAP_FAILED);
  EXPECT_EQ(errno, ENOMEM);

  unsigned char residency = 0;
  EXPECT_EQ(::mincore(target, doorbell_page_size, &residency), 0);
  EXPECT_EQ(bytes[0], 0x5a);
  EXPECT_EQ(bytes[doorbell_page_size - 1], 0xa5);
  bytes[0] = 0x3c;

  auto process = driver->find_process(driver->local_process_id());
  ASSERT_NE(process, nullptr);
  EXPECT_EQ(process->gpu(0).doorbell_monitor_page, nullptr);
  EXPECT_EQ(process->gpu(0).doorbell_backing_fd, -1);
  EXPECT_TRUE(process->gpu(0).doorbell_views.empty());

  EXPECT_EQ(driver->close(), 0);
  EXPECT_EQ(bytes[0], 0x3c);
  EXPECT_EQ(::munmap(target, doorbell_page_size), 0);
}

TEST_F(SimulatedKfdTest, ClientDoorbellUnmapPreservesMonitorAndRemapContents) {
  util::StringDiagnostic fixture_diagnostic;
  auto fixture_result = create_test_vm(fixture_diagnostic.emitter());
  ASSERT_TRUE(fixture_result.succeeded()) << fixture_diagnostic.message();
  auto fixture = std::move(fixture_result.value());
  auto *driver = fixture.driver();
  ASSERT_NE(driver, nullptr);
  ASSERT_GE(driver->open(), 0);
  constexpr size_t bytes = 8192;
  const off_t offset = static_cast<off_t>(rocjitsu::KFD_MMAP_TYPE_DOORBELL |
                                          rocjitsu::kfd_mmap_gpu_id(driver->gpu_id()));
  void *client = driver->mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_SHARED, offset);
  ASSERT_NE(client, MAP_FAILED);
  auto process = driver->find_process(driver->local_process_id());
  ASSERT_NE(process, nullptr);
  auto *monitor = static_cast<uint64_t *>(process->gpu(0).doorbell_monitor_page);
  ASSERT_NE(monitor, nullptr);
  static_cast<uint64_t *>(client)[0] = 123;
  ASSERT_EQ(driver->munmap(client, bytes), 0);
  EXPECT_EQ(process->gpu(0).doorbell_monitor_page, monitor);
  EXPECT_EQ(monitor[0], 123u);
  EXPECT_TRUE(process->gpu(0).doorbell_views.empty());
  client = driver->mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_SHARED, offset);
  ASSERT_NE(client, MAP_FAILED);
  EXPECT_EQ(static_cast<uint64_t *>(client)[0], 123u);
  static_cast<uint64_t *>(client)[0] = 456;
  EXPECT_EQ(monitor[0], 456u);
  EXPECT_EQ(driver->munmap(client, bytes), 0);
  EXPECT_EQ(driver->close(), 0);
}

TEST_F(SimulatedKfdTest, ContainingUnmapRetiresEveryClientDoorbellView) {
  util::StringDiagnostic t_diagnostic;
  auto t_result = create_test_vm(t_diagnostic.emitter());
  ASSERT_TRUE(t_result.succeeded()) << t_diagnostic.message();
  auto t = std::move(t_result.value());
  auto *driver = t.driver();
  ASSERT_GE(driver->open(), 0);
  const size_t page_size = static_cast<size_t>(::sysconf(_SC_PAGESIZE));
  const off_t offset = static_cast<off_t>(rocjitsu::KFD_MMAP_TYPE_DOORBELL |
                                          rocjitsu::kfd_mmap_gpu_id(driver->gpu_id()));
  void *region = ::mmap(nullptr, 4 * page_size, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
  ASSERT_NE(region, MAP_FAILED);
  for (unsigned i : {1u, 2u}) {
    void *address = static_cast<char *>(region) + i * page_size;
    ASSERT_EQ(
        driver->mmap(address, page_size, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_FIXED, offset),
        address);
  }
  auto process = driver->find_process(driver->local_process_id());
  ASSERT_NE(process, nullptr);
  ASSERT_EQ(process->gpu(0).doorbell_views.size(), 2u);
  void *monitor = process->gpu(0).doorbell_monitor_page;
  *reinterpret_cast<uint64_t *>(static_cast<char *>(region) + page_size) = 37;
  ASSERT_EQ(driver->munmap(region, 4 * page_size), 0);
  EXPECT_TRUE(process->gpu(0).doorbell_views.empty());
  EXPECT_EQ(*static_cast<uint64_t *>(monitor), 37u);
  void *replacement = driver->mmap(nullptr, page_size, PROT_READ | PROT_WRITE, MAP_SHARED, offset);
  ASSERT_NE(replacement, MAP_FAILED);
  EXPECT_EQ(*static_cast<uint64_t *>(replacement), 37u);
  EXPECT_EQ(driver->munmap(replacement, page_size), 0);
  EXPECT_EQ(driver->close(), 0);
}

TEST_F(SimulatedKfdTest, ContainingDoorbellUnmapRejectsAdjacentEventPage) {
  for (bool doorbell_first : {false, true}) {
    SCOPED_TRACE(doorbell_first);
    util::StringDiagnostic t_diagnostic;
    auto t_result = create_test_vm(t_diagnostic.emitter());
    ASSERT_TRUE(t_result.succeeded()) << t_diagnostic.message();
    auto t = std::move(t_result.value());
    auto *driver = t.driver();
    ASSERT_GE(driver->open(), 0);
    const size_t page_size = static_cast<size_t>(::sysconf(_SC_PAGESIZE));
    void *region = ::mmap(nullptr, 2 * page_size, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    ASSERT_NE(region, MAP_FAILED);
    void *doorbell = static_cast<char *>(region) + (doorbell_first ? 0 : page_size);
    void *events = static_cast<char *>(region) + (doorbell_first ? page_size : 0);
    const off_t doorbell_offset = static_cast<off_t>(rocjitsu::KFD_MMAP_TYPE_DOORBELL |
                                                     rocjitsu::kfd_mmap_gpu_id(driver->gpu_id()));
    ASSERT_EQ(driver->mmap(doorbell, page_size, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_FIXED,
                           doorbell_offset),
              doorbell);
    ASSERT_EQ(driver->mmap(events, page_size, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_FIXED,
                           static_cast<off_t>(rocjitsu::KFD_MMAP_TYPE_EVENTS)),
              events);
    auto process = driver->find_process(driver->local_process_id());
    ASSERT_NE(process, nullptr);
    *static_cast<uint64_t *>(doorbell) = 37;

    errno = 0;
    const int result = driver->munmap(region, 2 * page_size);
    EXPECT_EQ(result, -EINVAL);
    EXPECT_EQ(errno, EINVAL);
    if (result == 0) {
      // Keep the failing implementation's stale event pointer out of teardown.
      EXPECT_TRUE(process->event_state_.release_page(events));
      EXPECT_EQ(driver->close(), 0);
      continue;
    }
    ASSERT_EQ(process->gpu(0).doorbell_views.size(), 1u);
    EXPECT_EQ(*static_cast<uint64_t *>(doorbell), 37u);
    EXPECT_TRUE(process->event_state_.has_page());
    kfd_ioctl_create_event_args event{};
    event.event_type = KFD_IOC_EVENT_SIGNAL;
    ASSERT_EQ(driver->ioctl(AMDKFD_IOC_CREATE_EVENT, &event), 0);
    kfd_ioctl_set_event_args signal{};
    signal.event_id = event.event_id;
    ASSERT_EQ(driver->ioctl(AMDKFD_IOC_SET_EVENT, &signal), 0);
    EXPECT_EQ(static_cast<uint64_t *>(events)[event.event_id], UINT64_MAX);
    kfd_event_data observed{};
    observed.event_id = event.event_id;
    observed.signal_event_data.last_event_age = 1;
    kfd_ioctl_wait_events_args wait{};
    wait.events_ptr = reinterpret_cast<uint64_t>(&observed);
    wait.num_events = 1;
    ASSERT_EQ(driver->ioctl(AMDKFD_IOC_WAIT_EVENTS, &wait), 0);
    EXPECT_EQ(wait.wait_result, KFD_IOC_WAIT_RESULT_COMPLETE);
    EXPECT_EQ(observed.signal_event_data.last_event_age, 2u);
    EXPECT_EQ(driver->close(), 0);
    EXPECT_EQ(static_cast<uint64_t *>(events)[event.event_id], KFD_SIGNAL_EVENT_LIMIT);
    EXPECT_EQ(::munmap(region, 2 * page_size), 0);
  }
}

TEST_F(SimulatedKfdTest, RejectedEventUnmapKeepsSignalPageRegistered) {
  util::StringDiagnostic diagnostic;
  auto result = create_test_vm(diagnostic.emitter());
  ASSERT_TRUE(result.succeeded()) << diagnostic.message();
  auto vm = std::move(result).value();
  auto *driver = vm.driver();
  ASSERT_NE(driver, nullptr);
  ASSERT_GE(driver->open(), 0);
  constexpr size_t kPage = 4096;
  void *page = driver->mmap(nullptr, kPage, PROT_READ | PROT_WRITE, MAP_SHARED,
                            static_cast<off_t>(rocjitsu::KFD_MMAP_TYPE_EVENTS));
  ASSERT_NE(page, MAP_FAILED);
  auto process = driver->find_process(driver->local_process_id());
  ASSERT_NE(process, nullptr);
  ASSERT_EQ(process->event_state_.page_size_if_base(page), kPage);

  EXPECT_EQ(driver->munmap(page, 0), -EINVAL);
  EXPECT_EQ(errno, EINVAL);
  EXPECT_EQ(process->event_state_.page_size_if_base(page), kPage);
  EXPECT_EQ(driver->munmap(page, kPage), 0);
  EXPECT_FALSE(process->event_state_.has_page());
  EXPECT_EQ(driver->close(), 0);
}

TEST_F(SimulatedKfdTest, ContainingDoorbellUnmapRejectsAdjacentAllocation) {
  for (bool userptr : {false, true}) {
    SCOPED_TRACE(userptr);
    util::StringDiagnostic t_diagnostic;
    auto t_result = create_test_vm(t_diagnostic.emitter());
    ASSERT_TRUE(t_result.succeeded()) << t_diagnostic.message();
    auto t = std::move(t_result.value());
    auto *driver = t.driver();
    ASSERT_GE(driver->open(), 0);
    const size_t page_size = static_cast<size_t>(::sysconf(_SC_PAGESIZE));
    void *region =
        ::mmap(nullptr, 3 * page_size, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    ASSERT_NE(region, MAP_FAILED);
    const off_t offset = static_cast<off_t>(rocjitsu::KFD_MMAP_TYPE_DOORBELL |
                                            rocjitsu::kfd_mmap_gpu_id(driver->gpu_id()));
    ASSERT_EQ(
        driver->mmap(region, page_size, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_FIXED, offset),
        region);
    void *allocation = static_cast<char *>(region) + page_size + (userptr ? 64 : 0);
    kfd_ioctl_alloc_memory_of_gpu_args alloc{};
    alloc.va_addr = userptr ? reinterpret_cast<uint64_t>(allocation) : 0;
    alloc.mmap_offset = userptr ? reinterpret_cast<uint64_t>(allocation) : 0;
    alloc.size = page_size;
    alloc.gpu_id = driver->gpu_id();
    alloc.flags = (userptr ? KFD_IOC_ALLOC_MEM_FLAGS_USERPTR : KFD_IOC_ALLOC_MEM_FLAGS_GTT) |
                  KFD_IOC_ALLOC_MEM_FLAGS_WRITABLE;
    ASSERT_EQ(driver->ioctl(AMDKFD_IOC_ALLOC_MEMORY_OF_GPU, &alloc), 0);
    if (!userptr) {
      ASSERT_EQ(driver->mmap(allocation, page_size, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_FIXED,
                             static_cast<off_t>(alloc.mmap_offset)),
                allocation);
    }
    const uint32_t gpu_id = driver->gpu_id();
    kfd_ioctl_map_memory_to_gpu_args map{};
    map.handle = alloc.handle;
    map.device_ids_array_ptr = reinterpret_cast<uint64_t>(&gpu_id);
    map.n_devices = 1;
    ASSERT_EQ(driver->ioctl(AMDKFD_IOC_MAP_MEMORY_TO_GPU, &map), 0);
    auto process = driver->find_process(driver->local_process_id());
    ASSERT_NE(process, nullptr);
    *static_cast<uint64_t *>(region) = 37;
    *static_cast<uint64_t *>(allocation) = 41;

    errno = 0;
    // The host rounds the short range up to a page, including the userptr
    // allocation even though its first byte is beyond the supplied length.
    const int result = driver->munmap(region, userptr ? page_size + 1 : 2 * page_size);
    EXPECT_EQ(result, -EINVAL);
    EXPECT_EQ(errno, EINVAL);
    if (result == 0) {
      EXPECT_EQ(driver->close(), 0);
      EXPECT_EQ(::munmap(region, 3 * page_size), 0);
      continue;
    }
    EXPECT_EQ(process->gpu(0).doorbell_views.size(), 1u);
    EXPECT_EQ(process->allocations_.at(alloc.handle).host_ptr, allocation);
    EXPECT_EQ(*static_cast<uint64_t *>(region), 37u);
    EXPECT_EQ(*static_cast<uint64_t *>(allocation), 41u);
    const auto access = t.soc()->gpu_vm().snapshot_vmid(driver->local_process_id());
    ASSERT_TRUE(access);
    uint64_t value = 0;
    EXPECT_EQ(access->read(alloc.va_addr, std::as_writable_bytes(std::span(&value, 1))),
              rocjitsu::amdgpu::VmAccessOutcome::Complete);
    EXPECT_EQ(value, 41u);
    EXPECT_EQ(driver->close(), 0);
    EXPECT_EQ(::munmap(region, 3 * page_size), 0);
  }
  // Backing cannot grow to accommodate an oversized view. A valid view may
  // still end in a partial page, which must remain protected from an unmap
  // that also contains the adjacent doorbell.
  for (bool caller_owned : {false, true}) {
    SCOPED_TRACE(caller_owned);
    util::StringDiagnostic diagnostic;
    auto result = create_test_vm(diagnostic.emitter());
    ASSERT_TRUE(result.succeeded()) << diagnostic.message();
    auto vm = std::move(result).value();
    auto *driver = vm.driver();
    ASSERT_GE(driver->open(), 0);
    constexpr size_t kPage = rocjitsu::KfdProcess::kPageSize;
    void *region =
        ::mmap(nullptr, 4 * kPage, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    ASSERT_NE(region, MAP_FAILED);
    kfd_ioctl_alloc_memory_of_gpu_args alloc{};
    alloc.va_addr = caller_owned ? reinterpret_cast<uint64_t>(region) : 0;
    alloc.size = kPage + 1;
    alloc.gpu_id = driver->gpu_id();
    alloc.flags = KFD_IOC_ALLOC_MEM_FLAGS_GTT | KFD_IOC_ALLOC_MEM_FLAGS_WRITABLE;
    ASSERT_EQ(driver->ioctl(AMDKFD_IOC_ALLOC_MEMORY_OF_GPU, &alloc), 0);
    auto *bytes = static_cast<uint8_t *>(region);
    bytes[0] = 37;
    bytes[2 * kPage] = 41;
    errno = 0;
    EXPECT_EQ(driver->mmap(region, 3 * kPage, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_FIXED,
                           static_cast<off_t>(alloc.mmap_offset)),
              MAP_FAILED);
    EXPECT_EQ(errno, ENOMEM);
    EXPECT_EQ(bytes[0], 37);
    EXPECT_EQ(bytes[2 * kPage], 41);
    ASSERT_EQ(driver->mmap(region, alloc.size, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_FIXED,
                           static_cast<off_t>(alloc.mmap_offset)),
              region);
    void *doorbell = static_cast<char *>(region) + 2 * kPage;
    const off_t offset = static_cast<off_t>(rocjitsu::KFD_MMAP_TYPE_DOORBELL |
                                            rocjitsu::kfd_mmap_gpu_id(driver->gpu_id()));
    ASSERT_EQ(driver->mmap(doorbell, kPage, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_FIXED, offset),
              doorbell);
    errno = 0;
    EXPECT_EQ(driver->munmap(static_cast<char *>(region) + kPage, 2 * kPage), -EINVAL);
    EXPECT_EQ(errno, EINVAL);
    EXPECT_EQ(driver->close(), 0);
    EXPECT_EQ(::munmap(region, 4 * kPage), 0);
  }
}

TEST_F(SimulatedKfdTest, DoorbellMonitorRejectsOverlappingMunmapWhileQueueIsLive) {
  util::StringDiagnostic t_diagnostic;
  auto t_result = create_test_vm(t_diagnostic.emitter());
  ASSERT_TRUE(t_result.succeeded()) << t_diagnostic.message();
  auto t = std::move(t_result).value();
  auto *driver = t.driver();
  ASSERT_NE(driver, nullptr);
  ASSERT_GE(driver->open(), 0);

  const long host_page_size = ::sysconf(_SC_PAGESIZE);
  ASSERT_GT(host_page_size, 0);
  const size_t doorbell_page_size = 2 * static_cast<size_t>(host_page_size);
  const off_t doorbell_mmap_offset = static_cast<off_t>(
      rocjitsu::KFD_MMAP_TYPE_DOORBELL | rocjitsu::kfd_mmap_gpu_id(driver->gpu_id()));
  ASSERT_NE(driver->mmap(nullptr, doorbell_page_size, PROT_READ | PROT_WRITE, MAP_SHARED,
                         doorbell_mmap_offset),
            MAP_FAILED);

  alignas(4096) std::array<uint8_t, 4096> ring{};
  alignas(uint64_t) uint64_t read_pointer = 0;
  alignas(uint64_t) uint64_t write_pointer = 0;
  kfd_ioctl_create_queue_args queue{};
  queue.ring_base_address = reinterpret_cast<uint64_t>(ring.data());
  queue.ring_size = ring.size();
  queue.read_pointer_address = reinterpret_cast<uint64_t>(&read_pointer);
  queue.write_pointer_address = reinterpret_cast<uint64_t>(&write_pointer);
  queue.gpu_id = driver->gpu_id();
  queue.queue_type = KFD_IOC_QUEUE_TYPE_COMPUTE_AQL;
  ASSERT_EQ(driver->ioctl(AMDKFD_IOC_CREATE_QUEUE, &queue), 0);

  auto process = driver->find_process(driver->local_process_id());
  ASSERT_NE(process, nullptr);
  void *monitor = process->gpu(0).doorbell_monitor_page;
  ASSERT_NE(monitor, nullptr);

  errno = 0;
  EXPECT_EQ(driver->munmap(monitor, doorbell_page_size), -1);
  EXPECT_EQ(errno, EPERM);

  errno = 0;
  EXPECT_EQ(driver->munmap(static_cast<char *>(monitor) + host_page_size,
                           static_cast<size_t>(host_page_size)),
            -1);
  EXPECT_EQ(errno, EPERM);

  const auto containing_base = reinterpret_cast<void *>(reinterpret_cast<uintptr_t>(monitor) -
                                                        static_cast<size_t>(host_page_size));
  errno = 0;
  EXPECT_EQ(
      driver->munmap(containing_base, doorbell_page_size + 2 * static_cast<size_t>(host_page_size)),
      -1);
  EXPECT_EQ(errno, EPERM);
  EXPECT_EQ(process->gpu(0).doorbell_monitor_page, monitor);
  EXPECT_TRUE(driver->is_doorbell_range(monitor, doorbell_page_size));

  kfd_ioctl_destroy_queue_args destroy{};
  destroy.queue_id = queue.queue_id;
  EXPECT_EQ(driver->ioctl(AMDKFD_IOC_DESTROY_QUEUE, &destroy), 0);
  EXPECT_EQ(driver->close(), 0);
}

TEST_F(SimulatedKfdTest, FixedAnonymousMmapRetiresOnlyReplacedDoorbellView) {
  util::StringDiagnostic t_diagnostic;
  auto t_result = create_test_vm(t_diagnostic.emitter());
  ASSERT_TRUE(t_result.succeeded()) << t_diagnostic.message();
  auto t = std::move(t_result).value();
  auto *driver = t.driver();
  ASSERT_NE(driver, nullptr);
  ASSERT_GE(driver->open(), 0);

  const long host_page_size = ::sysconf(_SC_PAGESIZE);
  ASSERT_GT(host_page_size, 0);
  const size_t doorbell_page_size = static_cast<size_t>(host_page_size);
  const off_t doorbell_mmap_offset = static_cast<off_t>(
      rocjitsu::KFD_MMAP_TYPE_DOORBELL | rocjitsu::kfd_mmap_gpu_id(driver->gpu_id()));

  void *first = driver->mmap(nullptr, doorbell_page_size, PROT_READ | PROT_WRITE, MAP_SHARED,
                             doorbell_mmap_offset);
  ASSERT_NE(first, MAP_FAILED);
  void *second = driver->mmap(nullptr, doorbell_page_size, PROT_READ | PROT_WRITE, MAP_SHARED,
                              doorbell_mmap_offset);
  ASSERT_NE(second, MAP_FAILED);
  ASSERT_NE(second, first);

  errno = 0;
  EXPECT_EQ(driver->mmap_replacing_client_doorbell_views(
                first, doorbell_page_size, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_FIXED, -1, 0),
            MAP_FAILED);
  EXPECT_EQ(errno, EBADF);
  EXPECT_TRUE(driver->is_doorbell_range(first, doorbell_page_size));
  EXPECT_TRUE(driver->is_doorbell_range(second, doorbell_page_size));

  ASSERT_EQ(driver->mmap_replacing_client_doorbell_views(
                first, doorbell_page_size, PROT_READ | PROT_WRITE,
                MAP_PRIVATE | MAP_ANONYMOUS | MAP_FIXED, -1, 0),
            first);
  EXPECT_FALSE(driver->is_doorbell_range(first, doorbell_page_size));
  EXPECT_TRUE(driver->is_doorbell_range(second, doorbell_page_size));
  EXPECT_EQ(::mprotect(first, doorbell_page_size, PROT_READ), 0);
  EXPECT_EQ(::mprotect(first, doorbell_page_size, PROT_READ | PROT_WRITE), 0);
  EXPECT_EQ(driver->munmap(first, doorbell_page_size), -ENOENT);
  EXPECT_EQ(::munmap(first, doorbell_page_size), 0);

  ASSERT_EQ(driver->mmap_replacing_client_doorbell_views(
                first, doorbell_page_size, PROT_READ | PROT_WRITE,
                MAP_PRIVATE | MAP_ANONYMOUS | MAP_FIXED, -1, 0),
            first);
  *static_cast<uint8_t *>(first) = 0x5a;
  EXPECT_EQ(driver->close(), 0);

  unsigned char residency = 0;
  ASSERT_EQ(::mincore(first, doorbell_page_size, &residency), 0)
      << "closing KFD must not unmap the anonymous replacement";
  EXPECT_EQ(*static_cast<uint8_t *>(first), 0x5a);
  EXPECT_EQ(::munmap(first, doorbell_page_size), 0);
}

TEST_F(SimulatedKfdTest, PartialFixedMmapKeepsMultiPageDoorbellView) {
  util::StringDiagnostic t_diagnostic;
  auto t_result = create_test_vm(t_diagnostic.emitter());
  ASSERT_TRUE(t_result.succeeded()) << t_diagnostic.message();
  auto t = std::move(t_result).value();
  auto *driver = t.driver();
  ASSERT_NE(driver, nullptr);
  ASSERT_GE(driver->open(), 0);

  const long host_page_size = ::sysconf(_SC_PAGESIZE);
  ASSERT_GT(host_page_size, 0);
  const size_t doorbell_page_size = 2 * static_cast<size_t>(host_page_size);
  const off_t doorbell_mmap_offset = static_cast<off_t>(
      rocjitsu::KFD_MMAP_TYPE_DOORBELL | rocjitsu::kfd_mmap_gpu_id(driver->gpu_id()));
  void *client = driver->mmap(nullptr, doorbell_page_size, PROT_READ | PROT_WRITE, MAP_SHARED,
                              doorbell_mmap_offset);
  ASSERT_NE(client, MAP_FAILED);

  auto *first_page = static_cast<uint8_t *>(client);
  auto *second_page = first_page + host_page_size;
  *first_page = 0x5a;
  *second_page = 0xa5;

  errno = 0;
  EXPECT_EQ(driver->mmap_replacing_client_doorbell_views(
                second_page, static_cast<size_t>(host_page_size), PROT_READ | PROT_WRITE,
                MAP_PRIVATE | MAP_ANONYMOUS | MAP_FIXED, -1, 0),
            MAP_FAILED);
  EXPECT_EQ(errno, EINVAL);
  EXPECT_TRUE(driver->is_doorbell_range(client, doorbell_page_size));
  EXPECT_EQ(*first_page, 0x5a);
  EXPECT_EQ(*second_page, 0xa5);
  EXPECT_EQ(driver->close(), 0);
}

TEST_F(SimulatedKfdTest, GuestFixedMmapRetiresSimulatedDoorbellView) {
  rj_vm_t *raw_vm = nullptr;
  ASSERT_EQ(rj_vm_create(CONFIG_PATH.c_str(), RJ_VM_MODE_LOCAL, &raw_vm), ROCJITSU_STATUS_SUCCESS);
  std::unique_ptr<rj_vm_t, decltype(&rj_vm_destroy)> vm(raw_vm, &rj_vm_destroy);
  ASSERT_NE(vm, nullptr);
  ASSERT_NE(vm->vm, nullptr);
  auto *execution_driver = vm->vm->driver();
  ASSERT_NE(execution_driver, nullptr);

  rocjitsu::config::DbtGuestConfig config;
  config.enabled = true;
  config.guest_isa = "gfx950";
  config.host.isa = "gfx950";
  config.host.gpu_id = execution_driver->gpu_id();
  config.host.backend = rocjitsu::config::DbtExecutionBackend::Simulator;
  config.guest_device = vm->loaded.device;
  config.guest_device.gpu_id += 1;
  config.guest_device.drm_render_minor += 1;

  rocjitsu::GuestKfd guest(std::move(config), execution_driver);
  ASSERT_TRUE(guest.prepare_for_discovery());
  const int app_fd = guest.open();
  ASSERT_GE(app_fd, 0);

  const long host_page_size = ::sysconf(_SC_PAGESIZE);
  ASSERT_GT(host_page_size, 0);
  const size_t doorbell_page_size = static_cast<size_t>(host_page_size);
  const off_t doorbell_mmap_offset = static_cast<off_t>(
      rocjitsu::KFD_MMAP_TYPE_DOORBELL | rocjitsu::kfd_mmap_gpu_id(execution_driver->gpu_id()));
  void *client = guest.mmap(nullptr, doorbell_page_size, PROT_READ | PROT_WRITE, MAP_SHARED,
                            doorbell_mmap_offset);
  ASSERT_NE(client, MAP_FAILED);

  ASSERT_EQ(
      guest.mmap_replacing_client_doorbell_views(client, doorbell_page_size, PROT_READ | PROT_WRITE,
                                                 MAP_PRIVATE | MAP_ANONYMOUS | MAP_FIXED, -1, 0),
      client);
  EXPECT_FALSE(guest.is_doorbell_range(client, doorbell_page_size));
  EXPECT_EQ(::mprotect(client, doorbell_page_size, PROT_READ), 0);
  EXPECT_EQ(::mprotect(client, doorbell_page_size, PROT_READ | PROT_WRITE), 0);
  *static_cast<uint8_t *>(client) = 0x5a;

  EXPECT_EQ(::close(app_fd), 0);
  EXPECT_EQ(guest.close(), 0);
  unsigned char residency = 0;
  ASSERT_EQ(::mincore(client, doorbell_page_size, &residency), 0)
      << "guest close must not unmap the anonymous replacement";
  EXPECT_EQ(*static_cast<uint8_t *>(client), 0x5a);
  EXPECT_EQ(::munmap(client, doorbell_page_size), 0);
}

TEST_F(SimulatedKfdTest, GuestHostVmaReplacementClearsExecutionSvmDenial) {
  util::StringDiagnostic diagnostic;
  auto result = create_test_vm(diagnostic.emitter());
  ASSERT_TRUE(result.succeeded()) << diagnostic.message();
  auto vm = std::move(result).value();
  auto *execution_driver = vm.driver();
  ASSERT_NE(execution_driver, nullptr);

  rocjitsu::config::DbtGuestConfig config;
  config.enabled = true;
  config.guest_isa = "gfx950";
  config.host.isa = "gfx950";
  config.host.gpu_id = execution_driver->gpu_id();
  config.host.backend = rocjitsu::config::DbtExecutionBackend::Simulator;
  config.guest_device = vm.loaded.device;
  config.guest_device.gpu_id += 1;
  config.guest_device.drm_render_minor += 1;
  rocjitsu::GuestKfd guest(std::move(config), execution_driver);
  ASSERT_TRUE(guest.prepare_for_discovery());
  const int app_fd = guest.open();
  ASSERT_GE(app_fd, 0);
  const auto process = execution_driver->find_process(execution_driver->local_process_id());
  ASSERT_NE(process, nullptr);

  constexpr size_t kPage = 4096;
  void *page = ::mmap(nullptr, kPage, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
  ASSERT_NE(page, MAP_FAILED);
  alignas(kfd_ioctl_svm_args)
      std::array<std::byte, sizeof(kfd_ioctl_svm_args) + sizeof(kfd_ioctl_svm_attribute)>
          buffer{};
  auto *svm = reinterpret_cast<kfd_ioctl_svm_args *>(buffer.data());
  auto *attr = reinterpret_cast<kfd_ioctl_svm_attribute *>(svm + 1);
  svm->start_addr = reinterpret_cast<uint64_t>(page);
  svm->size = kPage;
  svm->op = KFD_IOCTL_SVM_OP_SET_ATTR;
  svm->nattr = 1;
  attr->type = KFD_IOCTL_SVM_ATTR_NO_ACCESS;
  attr->value = execution_driver->gpu_id();
  ASSERT_EQ(guest.ioctl(rocjitsu::ioctl_with_size(AMDKFD_IOC_SVM, buffer.size()), svm), 0);
  EXPECT_FALSE(process->gpu_access_grant(execution_driver->gpu_id(), svm->start_addr, 1).allowed);

  const std::array replaced{
      std::pair<uint64_t, uint64_t>{svm->start_addr, static_cast<uint64_t>(kPage)}};
  int changes = 0;
  guest.run_host_vma_replacement(replaced, [&] {
    ++changes;
    return ::munmap(page, kPage) == 0;
  });
  EXPECT_EQ(changes, 1);
  EXPECT_TRUE(process->gpu_access_grant(execution_driver->gpu_id(), svm->start_addr, 1).allowed);

  EXPECT_EQ(::close(app_fd), 0);
  EXPECT_EQ(guest.close(), 0);
}

TEST_F(SimulatedKfdTest, GuestMapProgressPreservesRetryAndAliasOrder) {
  util::StringDiagnostic t_diagnostic;
  auto t_result = create_test_vm(t_diagnostic.emitter());
  ASSERT_TRUE(t_result.succeeded()) << t_diagnostic.message();
  auto t = std::move(t_result).value();
  auto *execution_driver = t.driver();
  ASSERT_NE(execution_driver, nullptr);

  rocjitsu::config::DbtGuestConfig config;
  config.enabled = true;
  config.guest_isa = "gfx950";
  config.host.isa = "gfx950";
  config.host.gpu_id = execution_driver->gpu_id();
  config.host.backend = rocjitsu::config::DbtExecutionBackend::Simulator;
  config.guest_device = t.loaded.device;
  config.guest_device.gpu_id += 1;
  config.guest_device.drm_render_minor += 1;
  const uint32_t guest_gpu_id = config.guest_device.gpu_id;

  rocjitsu::GuestKfd guest(std::move(config), execution_driver);
  ASSERT_TRUE(guest.prepare_for_discovery());
  const int app_fd = guest.open();
  ASSERT_GE(app_fd, 0);

  kfd_ioctl_alloc_memory_of_gpu_args allocation{};
  allocation.size = 4096;
  allocation.gpu_id = execution_driver->gpu_id();
  allocation.flags = KFD_IOC_ALLOC_MEM_FLAGS_GTT | KFD_IOC_ALLOC_MEM_FLAGS_WRITABLE;
  ASSERT_EQ(guest.ioctl(AMDKFD_IOC_ALLOC_MEMORY_OF_GPU, &allocation), 0);

  std::array<uint32_t, 2> ids{guest_gpu_id, UINT32_MAX};
  kfd_ioctl_map_memory_to_gpu_args map{};
  map.handle = allocation.handle;
  map.device_ids_array_ptr = reinterpret_cast<uint64_t>(ids.data());
  map.n_devices = ids.size();
  EXPECT_EQ(guest.ioctl(AMDKFD_IOC_MAP_MEMORY_TO_GPU, &map), -EINVAL);
  EXPECT_EQ(map.n_success, 1u);
  ids[1] = 0; // The GTT sentinel is a distinct host grant.
  ASSERT_EQ(guest.ioctl(AMDKFD_IOC_MAP_MEMORY_TO_GPU, &map), 0);
  EXPECT_EQ(map.n_success, ids.size());

  kfd_ioctl_unmap_memory_from_gpu_args unmap{};
  unmap.handle = allocation.handle;
  unmap.device_ids_array_ptr = map.device_ids_array_ptr;
  unmap.n_devices = ids.size();
  ids[1] = UINT32_MAX;
  EXPECT_EQ(guest.ioctl(AMDKFD_IOC_UNMAP_MEMORY_FROM_GPU, &unmap), -EINVAL);
  EXPECT_EQ(unmap.n_success, 1u);
  ids[1] = 0;
  EXPECT_EQ(guest.ioctl(AMDKFD_IOC_UNMAP_MEMORY_FROM_GPU, &unmap), 0);
  EXPECT_EQ(unmap.n_success, ids.size());

  ids = {guest_gpu_id, execution_driver->gpu_id()};
  map.n_success = 0;
  ASSERT_EQ(guest.ioctl(AMDKFD_IOC_MAP_MEMORY_TO_GPU, &map), 0);
  EXPECT_EQ(map.n_success, ids.size());
  unmap.n_success = 0;
  EXPECT_EQ(guest.ioctl(AMDKFD_IOC_UNMAP_MEMORY_FROM_GPU, &unmap), 0)
      << "guest and host identities refer to one physical mapping";
  EXPECT_EQ(unmap.n_success, ids.size());

  kfd_ioctl_free_memory_of_gpu_args free{};
  free.handle = allocation.handle;
  EXPECT_EQ(guest.ioctl(AMDKFD_IOC_FREE_MEMORY_OF_GPU, &free), 0);
  EXPECT_EQ(::close(app_fd), 0);
  EXPECT_EQ(guest.close(), 0);
}

class RetryingGuestMapDriver : public rocjitsu::SimulatedKfd {
public:
  explicit RetryingGuestMapDriver(rocjitsu::SoC &soc) : SimulatedKfd(soc) {}

  void expect_retry(unsigned long request, std::array<uint32_t, 2> ids, uint32_t first_progress) {
    request_ = request;
    ids_ = ids;
    first_progress_ = first_progress;
    calls_ = 0;
  }

  [[nodiscard]] uint32_t calls() const { return calls_; }

  int ioctl(unsigned long request, void *arg) override {
    if (request != request_) {
      return SimulatedKfd::ioctl(request, arg);
    }
    if (request == AMDKFD_IOC_MAP_MEMORY_TO_GPU) {
      return retry(static_cast<kfd_ioctl_map_memory_to_gpu_args *>(arg));
    }
    return retry(static_cast<kfd_ioctl_unmap_memory_from_gpu_args *>(arg));
  }

private:
  template <typename Args> int retry(Args *args) {
    if (args->n_devices != ids_.size() || args->device_ids_array_ptr == 0) {
      ADD_FAILURE() << "GuestKfd forwarded an invalid device ID array";
      return -EINVAL;
    }
    EXPECT_EQ(args->n_success, calls_ == 0 ? 0u : first_progress_);
    const auto *ids =
        reinterpret_cast<const uint32_t *>(static_cast<uintptr_t>(args->device_ids_array_ptr));
    EXPECT_EQ(ids[0], ids_[0]);
    EXPECT_EQ(ids[1], ids_[1]);
    ++calls_;
    args->n_success = calls_ == 1 ? first_progress_ : ids_.size();
    return calls_ == 1 ? -EAGAIN : 0;
  }

  unsigned long request_ = 0;
  std::array<uint32_t, 2> ids_{};
  uint32_t first_progress_ = 0;
  uint32_t calls_ = 0;
};

TEST_F(SimulatedKfdTest, GuestMapRetryTranslatesCompletedIdsForMapAndUnmap) {
  util::StringDiagnostic t_diagnostic;
  auto t_result = create_test_vm(t_diagnostic.emitter());
  ASSERT_TRUE(t_result.succeeded()) << t_diagnostic.message();
  auto t = std::move(t_result).value();
  ASSERT_NE(t.soc(), nullptr);
  RetryingGuestMapDriver execution_driver(*t.soc());
  execution_driver.setup_topology(t.loaded.device, 1);

  rocjitsu::config::DbtGuestConfig config;
  config.enabled = true;
  config.guest_isa = "gfx950";
  config.host.isa = "gfx950";
  config.host.gpu_id = execution_driver.gpu_id();
  config.host.backend = rocjitsu::config::DbtExecutionBackend::Simulator;
  config.guest_device = t.loaded.device;
  config.guest_device.gpu_id += 1;
  config.guest_device.drm_render_minor += 1;
  const uint32_t guest_gpu_id = config.guest_device.gpu_id;

  rocjitsu::GuestKfd guest(std::move(config), &execution_driver);
  ASSERT_TRUE(guest.prepare_for_discovery());
  const int app_fd = guest.open();
  ASSERT_GE(app_fd, 0);

  std::array<uint32_t, 2> ids{guest_gpu_id, 0};
  const auto check_retry = [&](auto &args, unsigned long request, uint32_t first_progress) {
    args.handle = 1;
    args.device_ids_array_ptr = reinterpret_cast<uint64_t>(ids.data());
    args.n_devices = ids.size();
    execution_driver.expect_retry(request, {execution_driver.gpu_id(), 0}, first_progress);
    EXPECT_EQ(guest.ioctl(request, &args), -EAGAIN);
    EXPECT_EQ(args.n_success, first_progress);
    EXPECT_EQ(guest.ioctl(request, &args), 0);
    EXPECT_EQ(args.n_success, ids.size());
    EXPECT_EQ(execution_driver.calls(), 2u);
  };

  for (uint32_t first_progress : {1u, 2u}) {
    kfd_ioctl_map_memory_to_gpu_args map{};
    check_retry(map, AMDKFD_IOC_MAP_MEMORY_TO_GPU, first_progress);
    kfd_ioctl_unmap_memory_from_gpu_args unmap{};
    check_retry(unmap, AMDKFD_IOC_UNMAP_MEMORY_FROM_GPU, first_progress);
  }

  EXPECT_EQ(::close(app_fd), 0);
  EXPECT_EQ(guest.close(), 0);
}

TEST_F(SimulatedKfdTest, ProcessAddressedDoorbellMmapPublishesCanonicalMemfd) {
  util::StringDiagnostic t_diagnostic;
  auto t_result = create_test_vm(t_diagnostic.emitter());
  ASSERT_TRUE(t_result.succeeded()) << t_diagnostic.message();
  auto t = std::move(t_result).value();
  auto *driver = t.driver();
  ASSERT_NE(driver, nullptr);
  const uint32_t process_id = driver->open_process();
  ASSERT_NE(process_id, 0u);

  const long host_page_size = ::sysconf(_SC_PAGESIZE);
  ASSERT_GT(host_page_size, 0);
  const size_t doorbell_page_size = static_cast<size_t>(host_page_size);
  const off_t doorbell_mmap_offset = static_cast<off_t>(
      rocjitsu::KFD_MMAP_TYPE_DOORBELL | rocjitsu::kfd_mmap_gpu_id(driver->gpu_id()));

  ASSERT_NE(driver->mmap(process_id, nullptr, doorbell_page_size, PROT_READ | PROT_WRITE,
                         MAP_SHARED, doorbell_mmap_offset),
            MAP_FAILED);
  EXPECT_GE(driver->get_mmap_backing(process_id, doorbell_mmap_offset), 0)
      << "daemon fd passing must use the canonical backing created by mmap";
  EXPECT_EQ(driver->close(process_id), 0);
}

void create_daemon_sdma_queue(rocjitsu::SimulatedKfd &daemon, uint32_t process_id,
                              kfd_ioctl_create_queue_args &create, bool reject_doorbell = false) {
  kfd_ioctl_alloc_memory_of_gpu_args allocation{};
  allocation.gpu_id = daemon.gpu_id();
  allocation.size = 4096;
  allocation.flags = KFD_IOC_ALLOC_MEM_FLAGS_GTT | KFD_IOC_ALLOC_MEM_FLAGS_WRITABLE;
  ASSERT_EQ(daemon.ioctl(process_id, AMDKFD_IOC_ALLOC_MEMORY_OF_GPU, &allocation), 0);
  // Queue creation initializes SDMA pointers through the GPU access grant.
  uint32_t gpu_id = daemon.gpu_id();
  kfd_ioctl_map_memory_to_gpu_args map{};
  map.handle = allocation.handle;
  map.n_devices = 1;
  map.device_ids_array_ptr = reinterpret_cast<uint64_t>(&gpu_id);
  ASSERT_EQ(daemon.ioctl(process_id, AMDKFD_IOC_MAP_MEMORY_TO_GPU, &map), 0);
  ASSERT_EQ(map.n_success, 1u);

  create.gpu_id = daemon.gpu_id();
  create.queue_type = KFD_IOC_QUEUE_TYPE_SDMA;
  create.ring_base_address = allocation.va_addr;
  create.ring_size = 1024;
  create.read_pointer_address = allocation.va_addr + 2048;
  create.write_pointer_address = allocation.va_addr + 2056;
  create.queue_percentage = 100;
  if (reject_doorbell) {
    daemon.stage_daemon_allocations();
    kfd_ioctl_alloc_memory_of_gpu_args first{};
    first.gpu_id = gpu_id;
    first.size = 4096;
    first.flags = KFD_IOC_ALLOC_MEM_FLAGS_DOORBELL | KFD_IOC_ALLOC_MEM_FLAGS_WRITABLE;
    auto second = first;
    second.size = 8192;
    ASSERT_EQ(daemon.ioctl(process_id, AMDKFD_IOC_ALLOC_MEMORY_OF_GPU, &first), 0);
    EXPECT_FALSE(daemon.dup_mmap_memfd(process_id, first.mmap_offset));
    EXPECT_EQ(daemon.ioctl(process_id, AMDKFD_IOC_ALLOC_MEMORY_OF_GPU, &second), -EAGAIN);
    EXPECT_EQ(daemon.ioctl(process_id, AMDKFD_IOC_CREATE_QUEUE, &create), -EAGAIN);
    EXPECT_EQ(daemon.find_process(process_id)->gpu(0).doorbell_monitor_page, nullptr);
    ASSERT_EQ(daemon.finish_allocation_delivery(process_id, first.handle, true), 0);
  }
  ASSERT_EQ(daemon.ioctl(process_id, AMDKFD_IOC_CREATE_QUEUE, &create), 0);
}

void check_daemon_gpu_doorbell(bool queue_first, bool reject_doorbell = false) {
  util::StringDiagnostic diagnostic;
  auto result = create_test_vm(diagnostic.emitter());
  ASSERT_TRUE(result.succeeded()) << diagnostic.message();
  auto vm = std::move(result).value();
  rocjitsu::SimulatedKfd daemon(*vm.soc(), /*daemon_mode=*/true);
  const uint32_t process_id = daemon.open_process();
  ASSERT_NE(process_id, 0u);
  uint32_t gpu_id = daemon.gpu_id();

  const auto process = daemon.find_process(process_id);
  ASSERT_NE(process, nullptr);
  kfd_ioctl_create_queue_args queue{};
  void *queue_monitor = nullptr;
  if (queue_first) {
    // ROCr's first queue creates the polling page before it requests GPUVM
    // access to the same doorbell slice.
    ASSERT_NO_FATAL_FAILURE(create_daemon_sdma_queue(daemon, process_id, queue, reject_doorbell));
    queue_monitor = process->gpu(0).doorbell_monitor_page;
    ASSERT_NE(queue_monitor, nullptr);
  }

  kfd_ioctl_alloc_memory_of_gpu_args doorbell{};
  doorbell.va_addr = 0x300000000ULL;
  doorbell.size = 8192;
  doorbell.gpu_id = gpu_id;
  doorbell.flags = KFD_IOC_ALLOC_MEM_FLAGS_DOORBELL | KFD_IOC_ALLOC_MEM_FLAGS_WRITABLE |
                   KFD_IOC_ALLOC_MEM_FLAGS_COHERENT;
  ASSERT_EQ(daemon.ioctl(process_id, AMDKFD_IOC_ALLOC_MEMORY_OF_GPU, &doorbell), 0);
  if (reject_doorbell) {
    ASSERT_EQ(daemon.finish_allocation_delivery(process_id, doorbell.handle, false), 0);
  }
  void *view = daemon.mmap(process_id, reinterpret_cast<void *>(doorbell.va_addr), doorbell.size,
                           PROT_READ | PROT_WRITE, MAP_SHARED | MAP_FIXED,
                           static_cast<off_t>(doorbell.mmap_offset));
  ASSERT_NE(view, MAP_FAILED);
  ASSERT_NE(reinterpret_cast<uint64_t>(view), doorbell.va_addr);
  kfd_ioctl_map_memory_to_gpu_args map{};
  map.handle = doorbell.handle;
  map.n_devices = 1;
  map.device_ids_array_ptr = reinterpret_cast<uint64_t>(&gpu_id);
  ASSERT_EQ(daemon.ioctl(process_id, AMDKFD_IOC_MAP_MEMORY_TO_GPU, &map), 0);
  ASSERT_EQ(map.n_success, 1u);

  const auto access = vm.soc()->gpu_vm().snapshot_vmid(process_id);
  ASSERT_TRUE(access);
  EXPECT_EQ(access->query_mtype(doorbell.va_addr), rocjitsu::amdgpu::Mtype::UC);
  auto *monitor = static_cast<uint64_t *>(process->gpu(0).doorbell_monitor_page);
  ASSERT_NE(monitor, nullptr);
  uint64_t offset = sizeof(uint64_t);
  if (queue_first) {
    ASSERT_EQ(monitor, queue_monitor);
    ASSERT_GE(queue.doorbell_offset, doorbell.mmap_offset);
    offset = queue.doorbell_offset - doorbell.mmap_offset;
    ASSERT_LT(offset, doorbell.size);
    ASSERT_EQ(offset % sizeof(uint64_t), 0u);
  }
  const auto index = offset / sizeof(uint64_t);
  constexpr uint64_t kCursor = 80;
  const uint64_t slot = doorbell.va_addr + offset;
  ASSERT_EQ(access->write(slot, std::as_bytes(std::span(&kCursor, 1))),
            rocjitsu::amdgpu::VmAccessOutcome::Complete);
  EXPECT_EQ(std::atomic_ref<uint64_t>(monitor[index]).load(std::memory_order_acquire), kCursor);
  EXPECT_EQ(static_cast<uint64_t *>(view)[index], kCursor);

  kfd_ioctl_unmap_memory_from_gpu_args unmap{};
  unmap.handle = doorbell.handle;
  unmap.n_devices = 1;
  unmap.device_ids_array_ptr = map.device_ids_array_ptr;
  ASSERT_EQ(daemon.ioctl(process_id, AMDKFD_IOC_UNMAP_MEMORY_FROM_GPU, &unmap), 0);
  EXPECT_EQ(unmap.n_success, 1u);
  EXPECT_NE(access->write(slot, std::as_bytes(std::span(&kCursor, 1))),
            rocjitsu::amdgpu::VmAccessOutcome::Complete);
  kfd_ioctl_free_memory_of_gpu_args free_args{};
  free_args.handle = doorbell.handle;
  EXPECT_EQ(daemon.ioctl(process_id, AMDKFD_IOC_FREE_MEMORY_OF_GPU, &free_args), 0);
  EXPECT_EQ(std::atomic_ref<uint64_t>(monitor[index]).load(std::memory_order_acquire), kCursor);
  if (queue_first) {
    kfd_ioctl_destroy_queue_args destroy{};
    destroy.queue_id = queue.queue_id;
    EXPECT_EQ(daemon.ioctl(process_id, AMDKFD_IOC_DESTROY_QUEUE, &destroy), 0);
  }
  EXPECT_EQ(daemon.close(process_id), 0);
}

TEST_F(SimulatedKfdTest, DaemonGpuDoorbellUsesClientAllocationAddressUntilUnmapped) {
  check_daemon_gpu_doorbell(/*queue_first=*/false);
}

TEST_F(SimulatedKfdTest, DaemonGpuDoorbellReusesFirstSdmaQueueMonitorAndSlot) {
  check_daemon_gpu_doorbell(/*queue_first=*/true);
}

TEST_F(SimulatedKfdTest, PendingDoorbellCannotBecomeQueueMonitor) {
  check_daemon_gpu_doorbell(/*queue_first=*/true, /*reject_doorbell=*/true);
}

TEST_F(SimulatedKfdTest, FailedDaemonSdmaPointerInitializationRecyclesDoorbell) {
  util::StringDiagnostic test_vm_diagnostic;
  auto test_vm_result = create_test_vm(test_vm_diagnostic.emitter());
  ASSERT_TRUE(test_vm_result.succeeded()) << test_vm_diagnostic.message();
  auto test_vm = std::move(test_vm_result).value();
  rocjitsu::SimulatedKfd daemon(*test_vm.soc(), /*daemon_mode=*/true);
  const uint32_t process_id = daemon.open_process();
  ASSERT_NE(process_id, 0u);

  const long host_page_size = ::sysconf(_SC_PAGESIZE);
  ASSERT_GT(host_page_size, 0);
  const size_t doorbell_page_size = static_cast<size_t>(host_page_size);
  const off_t doorbell_mmap_offset = static_cast<off_t>(rocjitsu::KFD_MMAP_TYPE_DOORBELL |
                                                        rocjitsu::kfd_mmap_gpu_id(daemon.gpu_id()));
  for (uint32_t attempt = 0; attempt < 3; ++attempt) {
    kfd_ioctl_create_queue_args failing{};
    failing.gpu_id = daemon.gpu_id();
    failing.queue_type = KFD_IOC_QUEUE_TYPE_SDMA;
    failing.ring_base_address = 0x200000000ULL;
    failing.ring_size = 4096;
    failing.read_pointer_address = 0x300000000ULL;
    failing.write_pointer_address = 0x300000008ULL;
    failing.queue_percentage = 100;
    EXPECT_EQ(daemon.ioctl(process_id, AMDKFD_IOC_CREATE_QUEUE, &failing), -EFAULT);
  }

  kfd_ioctl_create_queue_args create{};
  ASSERT_NO_FATAL_FAILURE(create_daemon_sdma_queue(daemon, process_id, create));
  EXPECT_EQ(create.doorbell_offset % doorbell_page_size, 0u)
      << "failed creates must return their uncommitted doorbell reservation";

  auto process = daemon.find_process(process_id);
  ASSERT_NE(process, nullptr);
  auto *monitor = static_cast<uint64_t *>(process->gpu(0).doorbell_monitor_page);
  ASSERT_NE(monitor, nullptr);
  EXPECT_TRUE(process->gpu(0).doorbell_views.empty());
  EXPECT_EQ(std::atomic_ref<uint64_t>(*monitor).load(std::memory_order_acquire), UINT64_MAX);

  kfd_ioctl_alloc_memory_of_gpu_args doorbell{};
  doorbell.gpu_id = daemon.gpu_id();
  doorbell.size = doorbell_page_size;
  doorbell.flags = KFD_IOC_ALLOC_MEM_FLAGS_DOORBELL | KFD_IOC_ALLOC_MEM_FLAGS_WRITABLE;
  ASSERT_EQ(daemon.ioctl(process_id, AMDKFD_IOC_ALLOC_MEMORY_OF_GPU, &doorbell), 0);
  EXPECT_EQ(doorbell.mmap_offset, static_cast<uint64_t>(doorbell_mmap_offset));
  const int allocation_fd = process->allocations_.at(doorbell.handle).backing_fd;
  ASSERT_GE(allocation_fd, 0);
  void *allocation_view = rocjitsu::map_memory_backing(
      nullptr, doorbell_page_size, PROT_READ | PROT_WRITE, MAP_SHARED, allocation_fd, 0);
  ASSERT_NE(allocation_view, MAP_FAILED);

  void *client = daemon.mmap(process_id, nullptr, doorbell_page_size, PROT_READ | PROT_WRITE,
                             MAP_SHARED, doorbell_mmap_offset);
  ASSERT_NE(client, MAP_FAILED);
  EXPECT_EQ(process->gpu(0).doorbell_monitor_page, monitor);
  EXPECT_GE(daemon.get_mmap_backing(process_id, doorbell_mmap_offset), 0);
  // Use an unallocated slot to observe writes without ringing the live queue.
  auto *client_slots = static_cast<uint64_t *>(client);
  client_slots[1] = 42;
  EXPECT_EQ(monitor[1], 42u);
  EXPECT_EQ(static_cast<uint64_t *>(allocation_view)[1], 42u);
  EXPECT_EQ(::munmap(allocation_view, doorbell_page_size), 0);

  EXPECT_EQ(daemon.close(process_id), 0);
  unsigned char residency = 0;
  errno = 0;
  EXPECT_EQ(::mincore(monitor, doorbell_page_size, &residency), -1);
  EXPECT_EQ(errno, ENOMEM);
}

TEST_F(SimulatedKfdTest, UnknownDoorbellGpuDoesNotUseCanonicalBacking) {
  util::StringDiagnostic t_diagnostic;
  auto t_result = create_test_vm(t_diagnostic.emitter());
  ASSERT_TRUE(t_result.succeeded()) << t_diagnostic.message();
  auto t = std::move(t_result).value();
  auto *driver = t.driver();
  ASSERT_NE(driver, nullptr);
  ASSERT_GE(driver->open(), 0);

  const long host_page_size = ::sysconf(_SC_PAGESIZE);
  ASSERT_GT(host_page_size, 0);
  const size_t doorbell_page_size = static_cast<size_t>(host_page_size);
  const off_t valid_offset = static_cast<off_t>(rocjitsu::KFD_MMAP_TYPE_DOORBELL |
                                                rocjitsu::kfd_mmap_gpu_id(driver->gpu_id()));
  ASSERT_NE(
      driver->mmap(nullptr, doorbell_page_size, PROT_READ | PROT_WRITE, MAP_SHARED, valid_offset),
      MAP_FAILED);
  ASSERT_GE(driver->get_mmap_backing(valid_offset), 0);

  const uint32_t unknown_gpu_id = driver->gpu_id() + 1;
  const off_t unknown_offset = static_cast<off_t>(rocjitsu::KFD_MMAP_TYPE_DOORBELL |
                                                  rocjitsu::kfd_mmap_gpu_id(unknown_gpu_id));
  EXPECT_EQ(driver->get_mmap_backing(unknown_offset), -1);
  errno = 0;
  EXPECT_EQ(
      driver->mmap(nullptr, doorbell_page_size, PROT_READ | PROT_WRITE, MAP_SHARED, unknown_offset),
      MAP_FAILED);
  EXPECT_EQ(errno, EINVAL);
  EXPECT_EQ(driver->close(), 0);
}

TEST_F(SimulatedKfdTest, FixedDoorbellMmapCannotReplaceMonitorAlias) {
  util::StringDiagnostic t_diagnostic;
  auto t_result = create_test_vm(t_diagnostic.emitter());
  ASSERT_TRUE(t_result.succeeded()) << t_diagnostic.message();
  auto t = std::move(t_result).value();
  auto *driver = t.driver();
  ASSERT_NE(driver, nullptr);
  ASSERT_GE(driver->open(), 0);

  const long host_page_size = ::sysconf(_SC_PAGESIZE);
  ASSERT_GT(host_page_size, 0);
  const size_t doorbell_page_size = static_cast<size_t>(host_page_size);
  const off_t doorbell_mmap_offset = static_cast<off_t>(
      rocjitsu::KFD_MMAP_TYPE_DOORBELL | rocjitsu::kfd_mmap_gpu_id(driver->gpu_id()));
  ASSERT_NE(driver->mmap(nullptr, doorbell_page_size, PROT_READ | PROT_WRITE, MAP_SHARED,
                         doorbell_mmap_offset),
            MAP_FAILED);

  auto process = driver->find_process(driver->local_process_id());
  ASSERT_NE(process, nullptr);
  void *monitor = process->gpu(0).doorbell_monitor_page;
  ASSERT_NE(monitor, nullptr);
  EXPECT_TRUE(driver->is_doorbell_range(monitor, doorbell_page_size));

  const std::array replaced{std::pair{reinterpret_cast<uint64_t>(monitor), uint64_t{1}}};
  errno = 0;
  driver->run_host_vma_replacement(replaced, [] {
    ADD_FAILURE() << "bare replacement reached the private monitor";
    return false;
  });
  EXPECT_EQ(errno, EPERM);

  errno = 0;
  EXPECT_EQ(driver->mmap(monitor, doorbell_page_size, PROT_READ | PROT_WRITE,
                         MAP_SHARED | MAP_FIXED, doorbell_mmap_offset),
            MAP_FAILED);
  EXPECT_EQ(errno, EINVAL);
  EXPECT_EQ(process->gpu(0).doorbell_monitor_page, monitor);
  EXPECT_EQ(driver->close(), 0);
}

TEST_F(SimulatedKfdTest, GuestDiscoveryOpenIsReleasedOnLastClose) {
  rj_vm_t *raw_vm = nullptr;
  ASSERT_EQ(rj_vm_create(CONFIG_PATH.c_str(), RJ_VM_MODE_LOCAL, &raw_vm), ROCJITSU_STATUS_SUCCESS);
  std::unique_ptr<rj_vm_t, decltype(&rj_vm_destroy)> vm(raw_vm, &rj_vm_destroy);
  ASSERT_NE(vm, nullptr);
  ASSERT_NE(vm->vm, nullptr);
  auto *execution_driver = vm->vm->driver();
  ASSERT_NE(execution_driver, nullptr);
  ASSERT_EQ(execution_driver->local_open_ref_count(), 1u)
      << "RJ_VM_MODE_LOCAL must provide the bootstrap open adopted by GuestKfd";

  rocjitsu::config::DbtGuestConfig config;
  config.enabled = true;
  config.guest_isa = "gfx950";
  config.host.isa = "gfx950";
  config.host.gpu_id = execution_driver->gpu_id();
  config.host.backend = rocjitsu::config::DbtExecutionBackend::Simulator;
  config.guest_device = vm->loaded.device;
  config.guest_device.gpu_id += 1;
  config.guest_device.drm_render_minor += 1;

  rocjitsu::GuestKfd guest(std::move(config), execution_driver);
  for (int cycle = 0; cycle < 2; ++cycle) {
    ASSERT_TRUE(guest.prepare_for_discovery());

    const auto path = guest.topology_path();
    ASSERT_FALSE(path.empty());
    std::thread exhausted([&] {
      rocjitsu::test::set_syscall_error(SYS_fcntl, EMFILE);
      EXPECT_EQ(guest.open(), -1);
      EXPECT_EQ(errno, EMFILE);
    });
    exhausted.join();
    EXPECT_EQ(guest.local_open_ref_count(), 0u);
    EXPECT_EQ(guest.topology_path(), path);
    EXPECT_EQ(execution_driver->local_open_ref_count(), 1u);

    const int app_fd = guest.open();
    ASSERT_GE(app_fd, 0);
    EXPECT_EQ(execution_driver->local_open_ref_count(), 1u)
        << "application open must reuse the discovery-owned reference";

    EXPECT_EQ(::close(app_fd), 0);
    EXPECT_EQ(guest.close(), 0);
    EXPECT_EQ(execution_driver->local_open_ref_count(), 0u)
        << "last guest close must release the simulated process";
  }
}

// TSan starts a background thread at the first pthread creation and
// retains storage for native cleanup handlers on the caller. Initialize
// both before freeing a range. Leave the isolated worker itself cold.
static int prepare_sparse_reader() {
  rocjitsu::test::close_inherited_test_log();
  std::jthread([] {}).join();
  return rocjitsu::read_proc_file("/proc/self/maps", [](rocjitsu::ProcReader) { return 0; });
}

TEST(PrivateKfdFdTest, ProcReaderAllocatesOnCallerInSparseReservation) {
  ASSERT_EQ(prepare_sparse_reader(), 0);
  constexpr size_t span = 160U << 20;
  const auto page = static_cast<size_t>(getpagesize());
  auto *range =
      static_cast<char *>(mmap(nullptr, span, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0));
  ASSERT_NE(range, MAP_FAILED);
  ASSERT_EQ(munmap(range + page, span - 2 * page), 0);
  // A glibc malloc arena also fits in this hole. Keep allocations
  // on the caller even when procfs itself needs a private file table.
  const auto caller = syscall(SYS_gettid);
  rlimit saved{};
  ASSERT_EQ(getrlimit(RLIMIT_NOFILE, &saved), 0);
  const rlimit limit{3, saved.rlim_max};
  ASSERT_EQ(setrlimit(RLIMIT_NOFILE, &limit), 0);
  const int status = rocjitsu::read_proc_file("/proc/self/maps", [&](rocjitsu::ProcReader f) {
    if (syscall(SYS_gettid) != caller) {
      return EINVAL;
    }
    std::string text(16384, ' ');
    return f.invoke(SYS_read, text.data(), text.size()) > 0 ? 0 : EIO;
  });
  ASSERT_EQ(setrlimit(RLIMIT_NOFILE, &saved), 0);
  ASSERT_EQ(status, 0);
  // A retained arena must fail the test without destroying a live
  // mapping. Only the two guard pages still belong to this thread.
  ASSERT_EQ(mmap(range + page, span - 2 * page, PROT_NONE,
                 MAP_PRIVATE | MAP_ANONYMOUS | MAP_FIXED_NOREPLACE, -1, 0),
            range + page);
  EXPECT_EQ(munmap(range, span), 0);
  std::jthread([] {
    std::string text(16384, 'x');
    EXPECT_EQ(text[8192], 'x');
  }).join();
}

// Isolate all inherited files, including terminal stdio and devices that
// cannot safely be copied by the procfs worker.
template <typename Test> static void with_private_test_files(Test test) {
  std::jthread runner([&] {
    ASSERT_EQ(syscall(SYS_close_range, 0U, ~0U, 1U << 1), 0);
    for (int fd = 0; fd < 3; ++fd) {
      ASSERT_EQ(syscall(SYS_openat, AT_FDCWD, "/dev/null", O_RDWR | O_CLOEXEC, 0), fd);
    }
    test();
  });
}

static void check_fork_interrupts_reader() {
  using Files = rocjitsu::PrivateKfdFd;
  for (bool delivery : {false, true}) {
    SCOPED_TRACE(delivery);
    std::barrier ready(2);
    std::binary_semaphore done(0);
    int error = 0;
    std::jthread reader([&] {
      Files::ForkPin pin(true);
      {
        rocjitsu::IsolatedFileTable worker;
        char path[64]{};
        if (delivery) {
          error = worker.start(-1);
          if (!error) {
            error = worker.call([&] {
              const int fd = static_cast<int>(syscall(SYS_memfd_create, "maps", MFD_CLOEXEC));
              if (fd < 0 || syscall(SYS_write, fd, "test", 4) != 4) {
                return EIO;
              }
              std::snprintf(path, sizeof(path), "/proc/self/task/%ld/fd/%d", syscall(SYS_gettid),
                            fd);
              return 0;
            });
          }
        }
        ready.arrive_and_wait();
        ready.arrive_and_wait();
        if (!delivery) {
          error = worker.start(-1);
        } else if (!error) {
          Files output;
          error = worker.deliver_snapshot(output, path) < 0 ? errno : 0;
        }
      }
      done.release();
    });
    ready.arrive_and_wait();
    EXPECT_EQ(error, 0);
    // Model a FIFO opener holding the registry until a child runs.
    // Both capture and delivery must give up and join the worker even
    // if the registry wait started before fork preparation.
    Files::allocate([&] {
      ready.arrive_and_wait();
      EXPECT_FALSE(done.try_acquire_for(std::chrono::milliseconds(20)));
      Files::prepare_fork();
      EXPECT_TRUE(done.try_acquire_for(std::chrono::seconds(2)));
      Files::parent_after_fork();
      return -1;
    });
    reader.join();
    EXPECT_EQ(error, EAGAIN);
  }
}

TEST(PrivateKfdFdTest, ForkInterruptsBlockedIsolatedReader) {
  with_private_test_files(check_fork_interrupts_reader);
}

// A prepare callback registered before the interposer runs after
// our prepare handler, on the same thread. The opener needs a child.
TEST(PrivateKfdFdTest, PreparedForkReaderRejectsBusyRegistry) {
  using Files = rocjitsu::PrivateKfdFd;
  std::binary_semaphore entered(0), leave(0);
  std::jthread opener([&] {
    Files::allocate([&] {
      entered.release();
      EXPECT_TRUE(leave.try_acquire_for(std::chrono::seconds(2)));
      return -1;
    });
  });
  entered.acquire();
  Files::prepare_fork();
  const int result =
      rocjitsu::read_proc_file("/proc/self/maps", [](rocjitsu::ProcReader) { return 0; });
  Files::parent_after_fork();
  leave.release();
  opener.join();
  EXPECT_EQ(result, EAGAIN);
}

static void check_mapping_reservation(bool interrupt) {
  using Files = rocjitsu::PrivateKfdFd;
  using Replacement = Files::Replacement;
  const int source = open("/dev/zero", O_RDONLY);
  ASSERT_GE(source, 0);
  Replacement mapping(Replacement::Source::Stable);
  auto closing = [&] {
    EXPECT_FALSE(mapping.reserve(source, -1));
    EXPECT_EQ(errno, EAGAIN);
    return 0;
  };
  EXPECT_EQ(Files::close_stream(source, closing, true), 0);
  ASSERT_TRUE(mapping.reserve(source, -1));
  auto detach = [&] { return close(source); };
  EXPECT_EQ(Files::close_stream(source, detach, true), -1);
  EXPECT_EQ(errno, EBUSY);
  std::ifstream state;
  std::binary_semaphore started(0);
  std::jthread closer([&] {
    state.open("/proc/thread-self/syscall");
    started.release();
    EXPECT_EQ(Files::close_stream(source, detach, true), 0);
  });
  started.acquire();
  // Confirm that the closer has reached the wait before releasing the file.
  bool waiting = false;
  const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
  while (!waiting && std::chrono::steady_clock::now() < deadline) {
    state.clear();
    state.seekg(0);
    long nr;
    waiting = (state >> nr) && nr == SYS_futex;
    std::this_thread::yield();
  }
  EXPECT_TRUE(waiting);
  EXPECT_GE(fcntl(source, F_GETFD), 0);
  if (interrupt && waiting) {
    EXPECT_EQ(pthread_kill(closer.native_handle(), SIGSYS), 0);
    closer.join();
    EXPECT_GE(fcntl(source, F_GETFD), 0);
  }
  EXPECT_TRUE(mapping.finish());
  if (closer.joinable()) {
    closer.join();
  } else {
    EXPECT_EQ(Files::close_stream(source, detach, true), 0);
  }
  EXPECT_EQ(fcntl(source, F_GETFD), -1);
  EXPECT_EQ(errno, EBADF);
}

static void check_thread_exit_joins_reader() {
  using Files = rocjitsu::PrivateKfdFd;
  struct sigaction action {
  }, previous{};
  action.sa_handler = +[](int) { pthread_exit(nullptr); };
  sigemptyset(&action.sa_mask);
  ASSERT_EQ(sigaction(SIGSYS, &action, &previous), 0);
  check_mapping_reservation(/*interrupt=*/true);
  for (bool delivery : {false, true}) {
    SCOPED_TRACE(delivery);
    // Keep the record alive even on a regression. The worker's
    // state would otherwise be on the exited reader's stack.
    rocjitsu::IsolatedFileTable worker;
    std::barrier ready(2);
    std::ifstream state;
    std::atomic<bool> waiting{false};
    bool returned = false;
    std::jthread reader([&] {
      if (delivery) {
        EXPECT_EQ(worker.start(-1), 0);
      }
      state.open("/proc/thread-self/syscall");
      ready.arrive_and_wait();
      ready.arrive_and_wait();
      waiting.store(true);
      if (delivery) {
        Files output;
        (void)worker.deliver_snapshot(output, "/dev/null");
      } else {
        (void)worker.start(-1);
      }
      returned = true;
    });
    ready.arrive_and_wait();
    Files::allocate([&] {
      ready.arrive_and_wait();
      const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
      while (std::chrono::steady_clock::now() < deadline) {
        if (waiting.load()) {
          state.clear();
          state.seekg(0);
          long nr;
          unsigned long addr, op, value, timeout;
          // Wait for the timed mutex, past thread creation and the gate.
          if ((state >> std::dec >> nr >> std::hex >> addr >> op >> value >> timeout) &&
              nr == SYS_futex && timeout &&
              ((op & FUTEX_CMD_MASK) == FUTEX_WAIT_BITSET || (op & FUTEX_CMD_MASK) == FUTEX_WAIT)) {
            EXPECT_EQ(pthread_kill(reader.native_handle(), SIGSYS), 0);
            reader.join();
            return -1;
          }
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
      }
      ADD_FAILURE() << "reader did not reach the timed registry wait";
      return -1;
    });
    if (reader.joinable()) {
      reader.join();
    }
    EXPECT_FALSE(returned);
    EXPECT_FALSE(worker.active());
  }
  // Hold a request in flight when the caller exits. The request
  // must finish before either the borrowed callable or its stack dies.
  rocjitsu::IsolatedFileTable worker;
  std::binary_semaphore entered(0), leave(0), exiting(0);
  bool returned = false;
  auto request = [&] {
    entered.release();
    leave.acquire();
    return 0;
  };
  std::jthread reader([&] {
    auto finished = [&] { exiting.release(); };
    rocjitsu::with_exit_cleanup(finished, [&] {
      if (worker.start(-1) == 0) {
        worker.call(request);
      }
      returned = true;
    });
  });
  if (entered.try_acquire_for(std::chrono::seconds(5))) {
    EXPECT_EQ(pthread_kill(reader.native_handle(), SIGSYS), 0);
    EXPECT_FALSE(exiting.try_acquire_for(std::chrono::milliseconds(20)));
  } else {
    ADD_FAILURE() << "worker did not start";
  }
  leave.release();
  reader.join();
  EXPECT_FALSE(returned);
  EXPECT_FALSE(worker.active());

  // An exit after the last reply must also retire the idle worker.
  std::jthread last_reply([&] {
    worker.run([&] {
      int error = worker.start(-1);
      if (!error) {
        error = worker.call([] { return 0; });
      }
      EXPECT_EQ(error, 0);
      EXPECT_EQ(pthread_kill(pthread_self(), SIGSYS), 0);
      return error;
    });
  });
  last_reply.join();
  EXPECT_FALSE(worker.active());

  // Waiting for the dedicated VM slot must remain interruptible.
  // Keep its owner alive through the other caller's exit.
  using Table = rocjitsu::IsolatedFileTable;
  Table owner(Table::Purpose::VmQuery);
  ASSERT_EQ(owner.start(-1), 0);
  std::binary_semaphore waiting(0), ended(0);
  std::jthread query([&] {
    Table next(Table::Purpose::VmQuery);
    auto finished = [&] { ended.release(); };
    rocjitsu::with_native_cleanup(finished, [&] {
      waiting.release();
      next.start(-1);
      ADD_FAILURE() << "Competing VM query returned";
    });
  });
  waiting.acquire();
  EXPECT_FALSE(ended.try_acquire_for(std::chrono::milliseconds(20)));
  EXPECT_EQ(pthread_kill(query.native_handle(), SIGSYS), 0);
  EXPECT_TRUE(ended.try_acquire_for(std::chrono::seconds(2)));
  owner.reset();
  query.join();

  // The preparing thread owns the fork count until the callback
  // returns. Force exit in its bounded wait for this live pin.
  Files::ForkPin pin(true);
  std::atomic<bool> prepared{false};
  std::jthread parent([&] {
    Files::prepare_fork();
    Files::parent_after_fork();
    prepared = true;
  });
  while (!Files::fork_pending() && !prepared.load()) {
    std::this_thread::yield();
  }
  EXPECT_EQ(pthread_kill(parent.native_handle(), SIGSYS), 0);
  parent.join();
  EXPECT_FALSE(prepared.load());
  EXPECT_FALSE(Files::fork_pending());
  pin.reset();
  // A different atfork callback can exit the thread before our
  // parent callback. A normal parent must consume the count just once.
  for (bool finish : {false, true}) {
    std::jthread([finish] {
      Files::prepare_fork();
      if (finish) {
        Files::parent_after_fork();
      }
      raise(SIGSYS);
      ADD_FAILURE() << "forking thread did not exit";
    }).join();
    EXPECT_FALSE(Files::fork_pending());
    EXPECT_FALSE(Files::fork_in_runtime());
  }
  EXPECT_EQ(sigaction(SIGSYS, &previous, nullptr), 0);
}

TEST(PrivateKfdFdTest, ThreadExitJoinsIsolatedReader) {
  with_private_test_files(check_thread_exit_joins_reader);
}

TEST(PrivateKfdFdTest, RetiringVmWorkerWakesAllQueries) {
  with_private_test_files([] {
    using Files = rocjitsu::PrivateKfdFd;
    using Table = rocjitsu::IsolatedFileTable;
    Table worker(Table::Purpose::VmQuery);
    ASSERT_EQ(worker.start(-1), 0);
    std::barrier ready(3);
    std::counting_semaphore<2> returned(0);
    auto query = [&] {
      Table next(Table::Purpose::VmQuery);
      ready.arrive_and_wait();
      EXPECT_EQ(next.start(-1), EAGAIN);
      returned.release();
    };
    std::jthread first(query), second(query);
    ready.arrive_and_wait();
    EXPECT_FALSE(returned.try_acquire_for(std::chrono::milliseconds(20)));
    Files::prepare_fork();
    worker.reset();
    EXPECT_TRUE(returned.try_acquire_for(std::chrono::seconds(2)));
    EXPECT_TRUE(returned.try_acquire_for(std::chrono::seconds(2)));
    Files::parent_after_fork();

    // Reuse is safe once the detached thread has left the kernel.
    int result;
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(2);
    while ((result = worker.start(-1)) == EAGAIN && std::chrono::steady_clock::now() < deadline) {
      std::this_thread::yield();
    }
    EXPECT_EQ(result, 0);
  });
}

TEST(PrivateKfdFdTest, WorkerPreservesCallerMaskAndRejectsUnknownDevices) {
  with_private_test_files([] {
    const int path = open("/dev/random", O_PATH | O_CLOEXEC);
    ASSERT_GE(path, 0);
    sigset_t before, after;
    ASSERT_EQ(pthread_sigmask(SIG_SETMASK, nullptr, &before), 0);
    {
      rocjitsu::IsolatedFileTable observer;
      ASSERT_EQ(observer.start(-1), 0);
      EXPECT_EQ(observer.call([] {
        sigset_t mask;
        return pthread_sigmask(SIG_SETMASK, nullptr, &mask) == 0 && sigismember(&mask, SIGUSR1) == 1
                   ? 0
                   : EINVAL;
      }),
                0);
    }
    EXPECT_EQ(close(path), 0);
    // The same tmpfs carries /dev/null and devices with driver-specific
    // close behavior. Use a real non-allowlisted node without any I/O.
    const int device = open("/dev/random", O_RDONLY | O_CLOEXEC);
    ASSERT_GE(device, 0);
    rocjitsu::IsolatedFileTable observer;
    EXPECT_EQ(observer.start(device), EMFILE);
    EXPECT_EQ(close(device), 0);
    ASSERT_EQ(pthread_sigmask(SIG_SETMASK, nullptr, &after), 0);
    for (int signal = 1; signal < NSIG; ++signal) {
      EXPECT_EQ(sigismember(&before, signal), sigismember(&after, signal));
    }
  });
}

static void check_unix98_pair() {
  const int master = posix_openpt(O_RDWR | O_NOCTTY | O_CLOEXEC);
  if (master < 0) {
    GTEST_SKIP() << "Unix98 PTYs unavailable";
  }
  ASSERT_EQ(grantpt(master), 0);
  ASSERT_EQ(unlockpt(master), 0);
  char path[128];
  ASSERT_EQ(ptsname_r(master, path, sizeof(path)), 0);
  const int slave = open(path, O_RDWR | O_NOCTTY | O_CLOEXEC);
  ASSERT_GE(slave, 0);
  struct {
    uint32_t size, fd;
    uint64_t id, mask, ns;
  } req{32, static_cast<unsigned>(master), 0, 1, 0};
  uint64_t mount[64]{};
  const bool verified = syscall(SYS_statmount, &req, mount, sizeof(mount), 1U) == 0 &&
                        (mount[1] & 1) && static_cast<unsigned>(mount[3]) == DEVPTS_SUPER_MAGIC;
  // The worker copies both entries before closing the lower one.
  const int result = rocjitsu::isolated_file_table(slave, [] { return 0; });
  EXPECT_EQ(close(slave), 0);
  EXPECT_EQ(close(master), 0);
  EXPECT_EQ(result, verified ? 0 : EMFILE);
}

TEST(PrivateKfdFdTest, InvalidTargetCannotHideAnotherPendingRedirect) {
  using Files = rocjitsu::PrivateKfdFd;
  const int source = eventfd(11, EFD_CLOEXEC);
  const int target = dup(source);
  const int backing = eventfd(17, EFD_CLOEXEC);
  ASSERT_GE(source, 0);
  ASSERT_GE(target, 0);
  ASSERT_GE(backing, 0);
  Files::Replacement invalid, redirect;
  ASSERT_TRUE(invalid.reserve(source, INT_MAX));
  ASSERT_TRUE(redirect.reserve(source, target));
  EXPECT_EQ(Files::close_stream(target, [&] { return close(target); }, true), 0);
  Files alias(Files::Mode::Busy);
  const int pin = alias.pin(backing);
  EXPECT_GE(pin, 0);
  EXPECT_NE(pin, target);
  EXPECT_EQ(dup2(source, target), target);
  redirect.returned();
  EXPECT_TRUE(redirect.finish(true));
  eventfd_t value{};
  EXPECT_EQ(eventfd_read(pin, &value), 0);
  EXPECT_EQ(value, 17u);
  alias.reset();
  invalid.returned();
  EXPECT_TRUE(invalid.finish());
  EXPECT_EQ(close(target), 0);
  EXPECT_EQ(close(source), 0);
  EXPECT_EQ(close(backing), 0);
}

TEST(PrivateKfdFdTest, WorkerAcceptsUnix98PtyPairOnDevpts) {
  with_private_test_files(check_unix98_pair);
}

TEST(PrivateKfdFdTest, RedirectRetiresTheOldIndexAndPreservesCollidingOwners) {
  using Files = rocjitsu::PrivateKfdFd;
  Files source;
  ASSERT_GE(source.ensure([] { return eventfd(0, EFD_CLOEXEC); }), 0);
  Files owner(Files::Mode::Relocate);
  const int target = owner.pin(source);
  ASSERT_GE(target, 0);
  rlimit saved{};
  ASSERT_EQ(getrlimit(RLIMIT_NOFILE, &saved), 0);
  // Pick the slot independently of pin(), even when the first bucket
  // collision is already occupied or above the current soft limit.
  rlim_t slot = static_cast<rlim_t>(target) + 1024;
  for (; slot < saved.rlim_max && slot < INT_MAX; slot += 1024) {
    if (fcntl(static_cast<int>(slot), F_GETFD) < 0) {
      ASSERT_EQ(errno, EBADF);
      break;
    }
  }
  if (slot >= saved.rlim_max || slot >= INT_MAX) {
    GTEST_SKIP() << "No colliding descriptor within the hard limit";
  }
  const rlimit limit{std::max(saved.rlim_cur, slot + 1), saved.rlim_max};
  ASSERT_EQ(setrlimit(RLIMIT_NOFILE, &limit), 0);
  Files other;
  const int pinned = other.pin(source, static_cast<int>(slot));
  EXPECT_EQ(setrlimit(RLIMIT_NOFILE, &saved), 0);
  ASSERT_EQ(pinned, static_cast<int>(slot));
  int reference = -1;
  EXPECT_EQ(Files::replace(target,
                           [&](int moved) {
                             reference = moved;
                             EXPECT_NE(moved, target);
                             EXPECT_GE(moved, 0);
                             return static_cast<int>(
                                 syscall(SYS_dup3, source.get(), target, O_CLOEXEC));
                           }),
            target);
  EXPECT_EQ(owner.get(), reference);
  EXPECT_FALSE(Files::owns(target));
  EXPECT_EQ(Files::mode_of(owner.get()), Files::Mode::Relocate);
  EXPECT_EQ(Files::mode_of(other.get()), Files::Mode::Disarm);
  EXPECT_EQ(close(target), 0);
}

// Reproduce the ordering of earlier child callbacks and interposer cleanup
// with live aliases. The child must preserve both new files and POSIX locks.
TEST(PrivateKfdFdTest, ForkPreservesEarlierChildPipesAndRecordLocks) {
  using Files = rocjitsu::PrivateKfdFd;
  const int file = static_cast<int>(syscall(SYS_memfd_create, "child-lock", MFD_CLOEXEC));
  ASSERT_GE(file, 0);
  Files alias, slot;
  ASSERT_GE(alias.pin(file), 0);
  const int target = slot.pin(file);
  ASSERT_GE(target, 0);
  Files::prepare_fork();
  const pid_t child = fork();
  if (!child) {
    // A bulk close bypasses individual descriptor notifications.
    if (syscall(SYS_close_range, target, target, 0) < 0 && syscall(SYS_close, target) < 0) {
      _exit(1);
    }
    int ends[2];
    if (pipe2(ends, O_CLOEXEC) || (ends[0] != target && ends[1] != target)) {
      _exit(2);
    }
    struct flock lock {};
    lock.l_type = F_WRLCK;
    if (fcntl(file, F_SETLK, &lock) < 0) {
      _exit(3);
    }
    if (Files::stable_after_fork()) {
      _exit(6); // Both private owners crossed the fork.
    }
    if (fcntl(ends[0], F_GETFD) < 0 || fcntl(ends[1], F_GETFD) < 0) {
      _exit(4);
    }
    // An open-file-description query sees even our own process lock.
    if (fcntl(file, F_OFD_GETLK, &lock) || lock.l_type != F_WRLCK || lock.l_pid != getpid()) {
      _exit(5);
    }
    _exit(0);
  }
  Files::parent_after_fork();
  EXPECT_EQ(close(file), 0);
  ASSERT_GT(child, 0);
  int status = 0;
  ASSERT_EQ(waitpid(child, &status, 0), child);
  ASSERT_TRUE(WIFEXITED(status));
  EXPECT_EQ(WEXITSTATUS(status), 0);
}

// Take both kernel snapshots after a concurrent file acquisition has
// finished. Only a failure that installed nothing may undo its stamp.
static void check_fork_snapshot(bool stable) {
  using Files = rocjitsu::PrivateKfdFd;
  const pid_t child = fork();
  if (!child) {
    _exit(Files::stable_after_fork() == stable ? 0 : 1);
  }
  Files::parent_after_fork();
  ASSERT_GT(child, 0);
  int status = 0;
  ASSERT_EQ(waitpid(child, &status, 0), child);
  ASSERT_TRUE(WIFEXITED(status));
  EXPECT_EQ(WEXITSTATUS(status), 0);
}

TEST(PrivateKfdFdTest, FailedGuardedPinPreservesForkSnapshot) {
  using Files = rocjitsu::PrivateKfdFd;
  const int source = open("/dev/null", O_RDONLY | O_CLOEXEC);
  const int target = dup(source);
  ASSERT_GE(source, 3);
  ASSERT_GE(target, 3);
  Files::Replacement swap;
  ASSERT_TRUE(swap.reserve(source, target));
  Files::prepare_fork();
  std::jthread probe([&] {
    // Force the minimum above the pending target to fail. A distinct
    // error identifies the scratch allocation on the low-slot retry.
    rocjitsu::test::set_syscall_error(SYS_fcntl, EINVAL, F_DUPFD_CLOEXEC);
    rocjitsu::test::set_syscall_error(SYS_memfd_create, ENOSPC);
    Files alias;
    EXPECT_EQ(alias.pin(source), -1);
    EXPECT_EQ(errno, ENOSPC);
  });
  probe.join();
  check_fork_snapshot(true);
  swap.finish(false);
  EXPECT_EQ(close(target), 0);
  EXPECT_EQ(close(source), 0);
}

TEST(PrivateKfdFdTest, FailedSnapshotCreationAccountsForDiscardedFiles) {
  using Files = rocjitsu::PrivateKfdFd;
  for (bool discarded : {false, true}) {
    Files::prepare_fork();
    std::jthread writer([&] {
      rocjitsu::test::set_syscall_error(SYS_memfd_create, discarded ? ENOSYS : EMFILE);
      if (discarded) {
        rocjitsu::test::set_syscall_error(SYS_fchmod, EACCES);
      }
      Files output;
      EXPECT_EQ(output.create_snapshot(), -1);
      EXPECT_EQ(errno, discarded ? EACCES : EMFILE);
    });
    writer.join();
    check_fork_snapshot(!discarded);
  }
}

TEST(PrivateKfdFdTest, AConcurrentObserverStaysOutsideSparseReservations) {
  ASSERT_EQ(prepare_sparse_reader(), 0);
  constexpr size_t span = 10U << 20;
  const auto page = static_cast<size_t>(getpagesize());
  auto *range =
      static_cast<char *>(mmap(nullptr, span, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0));
  ASSERT_NE(range, MAP_FAILED);
  ASSERT_EQ(munmap(range + page, span - 2 * page), 0);
  // An unrelated diagnostic cannot know another thread's future destination.
  rocjitsu::IsolatedFileTable observer;
  ASSERT_EQ(observer.start(-1), 0);
  ASSERT_FALSE(observer.overlaps(reinterpret_cast<uintptr_t>(range), span));
  ASSERT_EQ(mmap(range + page, span - 2 * page, PROT_READ | PROT_WRITE,
                 MAP_PRIVATE | MAP_ANONYMOUS | MAP_FIXED_NOREPLACE, -1, 0),
            range + page);
  range[page] = 'x';
  EXPECT_EQ(observer.call([&] { return static_cast<int>(range[page]); }), 'x');
  EXPECT_EQ(munmap(range, span), 0);
}

// Linux may still be flushing a displaced file after installing
// the new target. A FILE close can then free the source. No private
// family of aliases may escape there, but VM queries must progress.
TEST(PrivateKfdFdTest, QueryDuringInstalledSwapAfterSourceClose) {
  rocjitsu::test::close_inherited_test_log();
  using Files = rocjitsu::PrivateKfdFd;
  const int source = open("/dev/null", O_RDONLY);
  const int target = open("/dev/zero", O_RDONLY);
  ASSERT_GE(source, 3);
  ASSERT_GE(target, 3);
  Files::Replacement swap;
  ASSERT_TRUE(swap.reserve(source, target));
  EXPECT_EQ(dup2(source, target), target);
  EXPECT_EQ(close(source), 0);
  EXPECT_EQ(rocjitsu::read_vm_maps([](rocjitsu::ProcReader fd) {
              char first;
              return fd.invoke(SYS_read, &first, 1) == 1 ? 0 : EIO;
            }),
            0);
  Files owned;
  EXPECT_GE(owned.ensure([] { return eventfd(0, EFD_CLOEXEC); }), 3);
  swap.returned();
  EXPECT_TRUE(swap.finish(true));
  EXPECT_FALSE(swap.finish());
  EXPECT_EQ(close(target), 0);
}

TEST(PrivateKfdFdTest, MappingReservationExcludesStreamDetachment) {
  check_mapping_reservation(/*interrupt=*/false);
}

TEST(PrivateKfdFdTest, SwapDuringAllocationCannotClaimTheApplicationFile) {
  const int source = eventfd(9, EFD_CLOEXEC | EFD_NONBLOCK);
  ASSERT_GE(source, 0);
  const int target = dup(source);
  ASSERT_GE(target, 0);
  rocjitsu::PrivateKfdFd::Replacement pending;
  ASSERT_TRUE(pending.reserve(source, target));
  EXPECT_EQ(close(target), 0);
  rocjitsu::PrivateKfdFd owner;
  bool installed = false;
  const int fd = owner.ensure([&] {
    const int candidate = eventfd(0, EFD_CLOEXEC | EFD_NONBLOCK);
    if (!installed) {
      installed = true;
      // Swap before the allocator returns, but delay the notification
      // until after capture, as if dup3 were paused at syscall exit.
      EXPECT_EQ(dup3(source, target, O_CLOEXEC), target);
      EXPECT_EQ(close(source), 0);
      EXPECT_EQ(open("/dev/null", O_RDONLY | O_CLOEXEC), source);
    }
    return candidate;
  });
  EXPECT_GE(fd, 0);
  EXPECT_NE(fd, target);
  EXPECT_FALSE(pending.complete());
  EXPECT_TRUE(pending.finish());
  eventfd_t count = 0;
  EXPECT_EQ(eventfd_read(target, &count), 0);
  EXPECT_EQ(count, 9u);
  EXPECT_EQ(close(target), 0);
  EXPECT_EQ(close(source), 0);
}

TEST(PrivateKfdFdTest, StreamCannotFreeTargetDuringAnUntaggedAllocation) {
  const int source = open("/dev/null", O_RDONLY);
  ASSERT_GE(source, 0);
  const int target = dup(source);
  ASSERT_GE(target, 0);
  rocjitsu::PrivateKfdFd::Replacement pending;
  ASSERT_TRUE(pending.reserve(source, target));
  ASSERT_EQ(dup3(source, target, O_CLOEXEC), target);
  std::atomic<bool> attempted{false};
  std::jthread closer;
  rocjitsu::PrivateKfdFd owner;
  int created = owner.ensure([&] {
    if (closer.joinable()) {
      return -1;
    }
    closer = std::jthread([&] {
      attempted.store(true);
      attempted.notify_one();
      EXPECT_EQ(rocjitsu::PrivateKfdFd::close_stream(target, [&] { return close(target); }), 0);
    });
    attempted.wait(false);
    return eventfd(0, EFD_CLOEXEC);
  });
  ASSERT_TRUE(closer.joinable());
  closer.join();
  EXPECT_GE(created, 0);
  EXPECT_NE(created, target);
  pending.returned();
  EXPECT_FALSE(pending.complete());
  EXPECT_TRUE(pending.finish());
  EXPECT_EQ(fcntl(target, F_GETFD), -1);
  EXPECT_EQ(close(source), 0);
}

TEST(PrivateKfdFdTest, LateCollisionCannotRepeatAWriter) {
  const int wake = eventfd(0, EFD_CLOEXEC | EFD_NONBLOCK);
  ASSERT_GE(wake, 0);
  const int target = dup(wake);
  ASSERT_GE(target, 0);
  rocjitsu::PrivateKfdFd::Replacement pending;
  ASSERT_TRUE(pending.reserve(wake, target));
  pending.returned();
  rocjitsu::PrivateKfdFd owner;
  int calls = 0;
  EXPECT_EQ(owner.ensure_once([&] {
    ++calls;
    EXPECT_EQ(eventfd_write(wake, 1), 0);
    EXPECT_EQ(close(target), 0);
    return dup(wake);
  }),
            -1);
  EXPECT_FALSE(owner);
  EXPECT_EQ(calls, 1);
  pending.complete();
  EXPECT_TRUE(pending.finish());
  eventfd_t count = 0;
  EXPECT_EQ(eventfd_read(wake, &count), 0);
  EXPECT_EQ(count, 1u);
  EXPECT_EQ(dup(wake), target);
  EXPECT_EQ(close(target), 0);
  EXPECT_EQ(close(wake), 0);
}

TEST(PrivateKfdFdTest, CloseAfterVacancyCheckLeavesTheLastSlotFree) {
  const int source = open("/dev/null", O_RDONLY);
  ASSERT_GE(source, 0);
  const int target = dup(source);
  ASSERT_GE(target, 0);
  rocjitsu::PrivateKfdFd::Replacement pending;
  ASSERT_TRUE(pending.reserve(source, target));
  ASSERT_EQ(dup3(source, target, O_CLOEXEC), target);
  // Before userspace observes the swap, a full table must not reach
  // a factory that could take a newly freed slot without identifying it.
  rlimit saved{};
  ASSERT_EQ(getrlimit(RLIMIT_NOFILE, &saved), 0);
  auto limited = saved;
  limited.rlim_cur = target + 1;
  ASSERT_EQ(setrlimit(RLIMIT_NOFILE, &limited), 0);
  bool called = false;
  const int unswapped = rocjitsu::PrivateKfdFd::allocate([&] {
    called = true;
    return -1;
  });
  const int error = errno;
  ASSERT_EQ(setrlimit(RLIMIT_NOFILE, &saved), 0);
  EXPECT_FALSE(called);
  EXPECT_EQ(unswapped, -1);
  EXPECT_EQ(error, EMFILE);
  pending.returned();
  bool first = true;
  rocjitsu::PrivateKfdFd owner;
  EXPECT_EQ(owner.ensure([&] {
    if (!first) {
      errno = EMFILE;
      return -1;
    }
    first = false;
    EXPECT_EQ(close(target), 0);
    const int fd = eventfd(0, EFD_CLOEXEC);
    EXPECT_EQ(fd, target);
    return fd;
  }),
            -1);
  EXPECT_EQ(errno, EMFILE);
  pending.complete();
  EXPECT_TRUE(pending.finish());
  EXPECT_EQ(dup(source), target);
  EXPECT_EQ(close(target), 0);
  EXPECT_EQ(close(source), 0);
}

// Exercise the hardware guest's deferred-close handoff without a device.
TEST(PrivateKfdFdTest, ReplacementDisarmsDetachedOwnerOnlyOnSuccess) {
  int ends[2];
  ASSERT_EQ(pipe(ends), 0);
  int target;
  {
    rocjitsu::PrivateKfdFd owner;
    target = owner.ensure([&] { return dup(ends[0]); });
    ASSERT_GE(target, 0);
    rocjitsu::PrivateKfdFd detached = std::move(owner);
    ASSERT_EQ(owner.get(), -1);
    const int fresh = owner.ensure([&] { return dup(ends[0]); });
    ASSERT_GE(fresh, 0);
    ASSERT_EQ(rocjitsu::PrivateKfdFd::replace(target, [&](int) { return dup2(-1, target); }), -1);
    EXPECT_EQ(detached.get(), target);
    ASSERT_EQ(rocjitsu::PrivateKfdFd::replace(target, [&](int) { return dup2(ends[1], target); }),
              target);
    EXPECT_EQ(detached.get(), -1);
    EXPECT_EQ(owner.get(), fresh);
  }
  ASSERT_EQ(write(target, "x", 1), 1);
  char value;
  ASSERT_EQ(read(ends[0], &value, 1), 1);
  EXPECT_EQ(value, 'x');
  EXPECT_EQ(close(target), 0);
  EXPECT_EQ(close(ends[0]), 0);
  EXPECT_EQ(close(ends[1]), 0);
}

TEST_F(SimulatedKfdTest, GuestOpenSurvivesExecutionPrimaryOverwrite) {
  rj_vm_t *raw_vm = nullptr;
  ASSERT_EQ(rj_vm_create(CONFIG_PATH.c_str(), RJ_VM_MODE_LOCAL, &raw_vm), ROCJITSU_STATUS_SUCCESS);
  std::unique_ptr<rj_vm_t, decltype(&rj_vm_destroy)> vm(raw_vm, &rj_vm_destroy);
  ASSERT_NE(vm, nullptr);
  ASSERT_NE(vm->vm, nullptr);
  auto *execution_driver = vm->vm->driver();
  ASSERT_NE(execution_driver, nullptr);
  ASSERT_EQ(execution_driver->local_open_ref_count(), 1u);

  rocjitsu::config::DbtGuestConfig config;
  config.enabled = true;
  config.guest_isa = "gfx950";
  config.host.isa = "gfx950";
  config.host.gpu_id = execution_driver->gpu_id();
  config.host.backend = rocjitsu::config::DbtExecutionBackend::Simulator;
  config.guest_device = vm->loaded.device;
  config.guest_device.gpu_id += 1;
  config.guest_device.drm_render_minor += 1;

  rocjitsu::GuestKfd guest(std::move(config), execution_driver);
  ASSERT_TRUE(guest.prepare_for_discovery());
  const int app_fd = guest.open();
  ASSERT_GE(app_fd, 0);
  ASSERT_EQ(execution_driver->local_open_ref_count(), 1u);
  const uint32_t process_id = execution_driver->local_process_id();

  const int hidden_fd = execution_driver->fd();
  ASSERT_GE(hidden_fd, 0);
  int pipefd[2];
  ASSERT_EQ(::pipe(pipefd), 0);
  ASSERT_EQ(
      rocjitsu::PrivateKfdFd::replace(hidden_fd, [&](int) { return ::dup2(pipefd[0], hidden_fd); }),
      hidden_fd);
  ASSERT_EQ(::close(pipefd[0]), 0);

  EXPECT_EQ(guest.fd(), -1);
  const auto guest_minor = rocjitsu::GuestKfdTestAccess::render_minor(guest);
  EXPECT_FALSE(guest.handles_drm_render_minor(guest_minor));
  EXPECT_EQ(guest.gpu_info_for_render_minor(guest_minor), nullptr);
  EXPECT_TRUE(guest.redirect_sysfs_path("/sys/class/kfd/kfd/topology").empty());
  EXPECT_TRUE(guest.topology_path().empty());
  // A dup can arrive before any ioctl has restored guest readiness.
  ASSERT_TRUE(guest.retain_local_open());
  EXPECT_EQ(guest.local_open_ref_count(), 2u);
  EXPECT_EQ(guest.close(), 0);
  EXPECT_EQ(execution_driver->fd(), -1);
  EXPECT_EQ(execution_driver->local_open_ref_count(), 1u)
      << "hidden-fd overwrite must not release GuestKfd's backend open";
  EXPECT_EQ(execution_driver->local_process_id(), process_id);

  // Recovery can restore the host fd and still fail to rebuild the overlay.
  // Neither a subsequent open nor discovery may accept that partial state.
  {
    rocjitsu::test::ScopedEnvironmentVariable invalid_root("ROCJITSU_RUNTIME_DIR", "/dev/null");
    EXPECT_FALSE(guest.prepare_for_discovery());
    EXPECT_GE(guest.fd(), 0);
    EXPECT_EQ(guest.open(), -1);
    EXPECT_EQ(guest.local_open_ref_count(), 1u);
  }
  // A pending cancellation must survive the native I/O during recovery
  // without abandoning any private file or the guest mutex.
  struct Recovery {
    rocjitsu::GuestKfd &guest;
    int result = -1;
  } recovery{guest};
  pthread_t thread{};
  ASSERT_EQ(pthread_create(
                &thread, nullptr,
                [](void *arg) -> void * {
                  auto &r = *static_cast<Recovery *>(arg);
                  kfd_ioctl_get_version_args version{};
                  pthread_cancel(pthread_self());
                  r.result = r.guest.ioctl(AMDKFD_IOC_GET_VERSION, &version);
                  pthread_testcancel();
                  return nullptr;
                },
                &recovery),
            0);
  void *result = nullptr;
  ASSERT_EQ(pthread_join(thread, &result), 0);
  EXPECT_EQ(result, PTHREAD_CANCELED);
  EXPECT_EQ(recovery.result, 0);
  kfd_ioctl_get_version_args version{};
  EXPECT_EQ(guest.ioctl(AMDKFD_IOC_GET_VERSION, &version), 0)
      << "the surviving app open must keep the simulated process usable";
  EXPECT_FALSE(guest.topology_path().empty());

  const int reopened_fd = guest.open();
  ASSERT_GE(reopened_fd, 0);
  // Each open() yields a DISTINCT descriptor, as real KFD does -- duplicated from
  // the synthetic backing, never from a real device.
  EXPECT_NE(reopened_fd, app_fd);
  EXPECT_EQ(execution_driver->local_open_ref_count(), 1u)
      << "re-minting the simulator primary must not leak another backend open";
  EXPECT_EQ(execution_driver->local_process_id(), process_id);

  EXPECT_EQ(::close(reopened_fd), 0);
  EXPECT_EQ(guest.close(), 0);
  EXPECT_EQ(execution_driver->local_open_ref_count(), 1u);
  EXPECT_EQ(::close(app_fd), 0);
  EXPECT_EQ(guest.close(), 0);
  EXPECT_EQ(execution_driver->local_open_ref_count(), 0u);

  // The simulator retains its private descriptor between guest opens.
  const int idle_fd = execution_driver->fd();
  ASSERT_GE(idle_fd, 0);
  EXPECT_TRUE(guest.owns_fd(idle_fd));
  ASSERT_EQ(
      rocjitsu::PrivateKfdFd::replace(idle_fd, [&](int) { return ::dup2(pipefd[1], idle_fd); }),
      idle_fd);
  EXPECT_FALSE(guest.owns_fd(idle_fd));
  const int next = guest.open();
  ASSERT_GE(next, 0);
  EXPECT_NE(execution_driver->fd(), idle_fd);
  EXPECT_EQ(::close(next), 0);
  EXPECT_EQ(guest.close(), 0);
  EXPECT_EQ(::close(idle_fd), 0);

  EXPECT_EQ(::close(hidden_fd), 0);
  EXPECT_EQ(::close(pipefd[1]), 0);
}

// A caller-visible WAIT_EVENTS on the hardware path is served as MANY bounded ioctls.
// That is invisible to the caller until a final close lands between two slices: the
// connection the wait had already started on would be gone, and the next slice would
// fail ENODEV -- an operation revoked partway, which a native blocking ioctl is never
// subject to, since the kernel holds a file reference for the whole syscall. A lease
// held for the caller-visible duration makes that close DEFER instead.
//
// Driving the lease directly rather than through a real sliced wait is deliberate: what
// it guards is backend-independent, so the contract is provable here with no device and
// no timing race. The observable is the simulator backend's open reference, which the
// final close is what normally releases.
TEST_F(SimulatedKfdTest, FinalCloseUnderAWaitLeaseDefersUntilTheLeaseDrains) {
  rj_vm_t *raw_vm = nullptr;
  ASSERT_EQ(rj_vm_create(CONFIG_PATH.c_str(), RJ_VM_MODE_LOCAL, &raw_vm), ROCJITSU_STATUS_SUCCESS);
  std::unique_ptr<rj_vm_t, decltype(&rj_vm_destroy)> vm(raw_vm, &rj_vm_destroy);
  ASSERT_NE(vm->vm, nullptr);
  auto *execution_driver = vm->vm->driver();
  ASSERT_NE(execution_driver, nullptr);

  rocjitsu::config::DbtGuestConfig config;
  config.enabled = true;
  config.guest_isa = "gfx950";
  config.host.isa = "gfx950";
  config.host.gpu_id = execution_driver->gpu_id();
  config.host.backend = rocjitsu::config::DbtExecutionBackend::Simulator;
  config.guest_device = vm->loaded.device;
  config.guest_device.gpu_id += 1;
  config.guest_device.drm_render_minor += 1;

  rocjitsu::GuestKfd guest(std::move(config), execution_driver);
  ASSERT_TRUE(guest.prepare_for_discovery());
  const int app_fd = guest.open();
  ASSERT_GE(app_fd, 0);
  ASSERT_EQ(execution_driver->local_open_ref_count(), 1u);

  ASSERT_TRUE(rocjitsu::GuestKfdTestAccess::acquire_wait_lease(guest));

  EXPECT_EQ(::close(app_fd), 0);
  EXPECT_EQ(guest.close(), 0);
  EXPECT_EQ(execution_driver->local_open_ref_count(), 1u)
      << "the final close must not tear the connection out from under a live wait";

  // Still usable, which is the point: the wait would have issued its next slice here.
  kfd_ioctl_get_version_args version{};
  EXPECT_EQ(guest.ioctl(AMDKFD_IOC_GET_VERSION, &version), 0);

  rocjitsu::GuestKfdTestAccess::release_wait_lease(guest);
  EXPECT_EQ(execution_driver->local_open_ref_count(), 0u)
      << "the draining lease must perform the close that close() handed off";

  // The ioctl above republished readiness against the connection the lease was holding
  // open, at zero open references. A drain that closed the descriptor but left that flag
  // set would wedge the driver: ensure_ready() short-circuits on it, so nothing would
  // ever reopen and every later call would find no host fd. This is what proves the
  // drain runs the WHOLE close transition rather than only the descriptor close, and it
  // has to hold for a hardware guest, which -- unlike the simulator backend -- has no
  // second open() path that would repair the state by accident.
  EXPECT_EQ(guest.fd(), -1) << "the drain must have retired the connection";
  EXPECT_TRUE(guest.prepare_for_discovery());
  EXPECT_GE(guest.fd(), 0)
      << "the drain left stale readiness behind: discovery short-circuits on the flag, "
         "so the connection is never reacquired and every later call fails ENODEV";
}

// The production path: a real guest.ioctl(WAIT_EVENTS) racing a real final close. The
// tests above drive the lease directly, so they prove what the lease does but not that
// dispatch actually takes one -- and the simulator backend used to reach the wait through
// a route that took no lease at all, so a final close released the backend, marked its
// event state closing, and the already-running wait came back EBADF.
TEST_F(SimulatedKfdTest, DispatchedWaitSurvivesAConcurrentFinalClose) {
  rj_vm_t *raw_vm = nullptr;
  ASSERT_EQ(rj_vm_create(CONFIG_PATH.c_str(), RJ_VM_MODE_LOCAL, &raw_vm), ROCJITSU_STATUS_SUCCESS);
  std::unique_ptr<rj_vm_t, decltype(&rj_vm_destroy)> vm(raw_vm, &rj_vm_destroy);
  ASSERT_NE(vm->vm, nullptr);
  auto *execution_driver = vm->vm->driver();
  ASSERT_NE(execution_driver, nullptr);

  rocjitsu::config::DbtGuestConfig config;
  config.enabled = true;
  config.guest_isa = "gfx950";
  config.host.isa = "gfx950";
  config.host.gpu_id = execution_driver->gpu_id();
  config.host.backend = rocjitsu::config::DbtExecutionBackend::Simulator;
  config.guest_device = vm->loaded.device;
  config.guest_device.gpu_id += 1;
  config.guest_device.drm_render_minor += 1;

  rocjitsu::GuestKfd guest(std::move(config), execution_driver);
  ASSERT_TRUE(guest.prepare_for_discovery());
  const int app_fd = guest.open();
  ASSERT_GE(app_fd, 0);

  auto proc = execution_driver->find_process(execution_driver->local_process_id());
  ASSERT_NE(proc, nullptr);
  constexpr size_t kSlots = 64;
  std::vector<uint64_t> page(kSlots, 0);
  proc->event_state_.adopt_page(page.data(), page.size() * sizeof(uint64_t));

  kfd_ioctl_create_event_args create{};
  ASSERT_EQ(guest.ioctl(AMDKFD_IOC_CREATE_EVENT, &create), 0);

  // INDEFINITE, so the waiter's registration cannot lapse under a descheduled test thread
  // and the wait cannot quietly expire before the close -- either of which would let this
  // pass without the deferral ever being exercised. It also sharpens the close assertion:
  // a close that waited for this wait would never return at all.
  kfd_event_data event{};
  event.event_id = create.event_id;
  kfd_ioctl_wait_events_args wait_args{};
  wait_args.events_ptr = reinterpret_cast<uint64_t>(&event);
  wait_args.num_events = 1;
  wait_args.wait_for_all = 1;
  wait_args.timeout = 0xFFFFFFFFu;

  int wait_rc = 0;
  std::thread waiter([&] { wait_rc = guest.ioctl(AMDKFD_IOC_WAIT_EVENTS, &wait_args); });

  // Synchronize on the waiter being REGISTERED, not on a flag it sets before entering the
  // ioctl: a descheduled waiter would let the close land first, the wait would then be
  // correctly refused, and the race under test would never run.
  bool registered = false;
  const auto registered_by = std::chrono::steady_clock::now() + std::chrono::seconds(5);
  while (std::chrono::steady_clock::now() < registered_by) {
    if (proc->event_state_.waiter_count(create.event_id) != 0) {
      registered = true;
      break;
    }
    std::this_thread::yield();
  }

  // Close on its OWN thread, with a bounded wait for it to finish. The defect this test
  // exists to catch is a close that waits for the lease instead of handing off, and the
  // wait it would be waiting on is indefinite -- so doing the close inline would never
  // reach the wake below and would hang the whole suite rather than fail one test. The
  // controlling thread keeps an independent recovery wake in hand instead.
  std::atomic<bool> close_done{false};
  uint32_t refs_during_wait = 0;
  int app_close_rc = -1;
  int guest_close_rc = -1;
  std::thread closer;
  bool closed_before_wake = false;
  if (registered) {
    closer = std::thread([&] {
      app_close_rc = ::close(app_fd);
      guest_close_rc = guest.close();
      refs_during_wait = execution_driver->local_open_ref_count();
      close_done.store(true, std::memory_order_release);
    });
    const auto close_by = std::chrono::steady_clock::now() + std::chrono::seconds(5);
    while (!close_done.load(std::memory_order_acquire) &&
           std::chrono::steady_clock::now() < close_by) {
      std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    closed_before_wake = close_done.load(std::memory_order_acquire);
  }

  // Wake and join BEFORE any fatal assertion: a joinable std::thread destroyed on the way
  // out of a failing test terminates the binary, hiding the failure it should report.
  // This is also the recovery wake that bounds a close which blocked -- but only one that
  // blocked with the driver mutex RELEASED. A close that blocked while holding it stalls
  // this wake too, and releasing the wait's lease needs that same mutex, so nothing
  // in-process can recover. CMakeLists registers this test with its own CTest timeout for
  // exactly that case.
  guest.begin_local_shutdown();
  if (closer.joinable()) {
    closer.join();
  }
  waiter.join();

  ASSERT_TRUE(registered) << "the waiter never registered";
  EXPECT_TRUE(closed_before_wake)
      << "close() blocked behind the running wait; it must hand its close off, not wait";
  EXPECT_EQ(app_close_rc, 0);
  EXPECT_EQ(guest_close_rc, 0);
  EXPECT_EQ(refs_during_wait, 1u)
      << "the final close must not release the backend under a running wait";
  EXPECT_EQ(wait_rc, 0) << "the dispatched wait was revoked mid-flight: " << wait_rc;
  EXPECT_EQ(wait_args.wait_result, static_cast<uint32_t>(KFD_IOC_WAIT_RESULT_TIMEOUT));
  EXPECT_EQ(execution_driver->local_open_ref_count(), 0u)
      << "the draining wait must perform the close that close() handed off";

  // A Driver returns the KERNEL convention, -errno; the interposer performs the single
  // conversion to libc's -1/errno. Returning a bare -1 from here would be read as -EPERM,
  // which is how an interrupted hardware wait reached the runtime as EPERM and defeated
  // its EINTR retry. Reached here with no reference left, which is the one wait failure
  // that needs no device to provoke.
  kfd_ioctl_wait_events_args orphaned = wait_args;
  EXPECT_EQ(guest.ioctl(AMDKFD_IOC_WAIT_EVENTS, &orphaned), -ENODEV)
      << "a failed wait must report -errno, not libc's -1";
}

// A reopen that lands while a deferred close is still pending ADOPTS the connection.
// Without cancelling the deferral the draining wait would then close a connection the
// new epoch had already started using -- the deferral turning into the very revocation
// it exists to prevent.
TEST_F(SimulatedKfdTest, ReopenDuringADeferredCloseCancelsTheDeferral) {
  rj_vm_t *raw_vm = nullptr;
  ASSERT_EQ(rj_vm_create(CONFIG_PATH.c_str(), RJ_VM_MODE_LOCAL, &raw_vm), ROCJITSU_STATUS_SUCCESS);
  std::unique_ptr<rj_vm_t, decltype(&rj_vm_destroy)> vm(raw_vm, &rj_vm_destroy);
  ASSERT_NE(vm->vm, nullptr);
  auto *execution_driver = vm->vm->driver();
  ASSERT_NE(execution_driver, nullptr);

  rocjitsu::config::DbtGuestConfig config;
  config.enabled = true;
  config.guest_isa = "gfx950";
  config.host.isa = "gfx950";
  config.host.gpu_id = execution_driver->gpu_id();
  config.host.backend = rocjitsu::config::DbtExecutionBackend::Simulator;
  config.guest_device = vm->loaded.device;
  config.guest_device.gpu_id += 1;
  config.guest_device.drm_render_minor += 1;

  rocjitsu::GuestKfd guest(std::move(config), execution_driver);
  ASSERT_TRUE(guest.prepare_for_discovery());
  const int app_fd = guest.open();
  ASSERT_GE(app_fd, 0);

  ASSERT_TRUE(rocjitsu::GuestKfdTestAccess::acquire_wait_lease(guest));
  EXPECT_EQ(::close(app_fd), 0);
  EXPECT_EQ(guest.close(), 0);

  const int reopened_fd = guest.open();
  ASSERT_GE(reopened_fd, 0);
  EXPECT_EQ(execution_driver->local_open_ref_count(), 1u);

  rocjitsu::GuestKfdTestAccess::release_wait_lease(guest);
  EXPECT_EQ(execution_driver->local_open_ref_count(), 1u)
      << "a drained lease must not close a connection the reopen adopted";

  kfd_ioctl_get_version_args version{};
  EXPECT_EQ(guest.ioctl(AMDKFD_IOC_GET_VERSION, &version), 0)
      << "the adopted connection must still serve the new epoch";

  EXPECT_EQ(::close(reopened_fd), 0);
  EXPECT_EQ(guest.close(), 0);
  EXPECT_EQ(execution_driver->local_open_ref_count(), 0u);
}

TEST_F(SimulatedKfdTest, TopologyDirectoryExists) {
  util::StringDiagnostic t_diagnostic;
  auto t_result = create_test_vm(t_diagnostic.emitter());
  ASSERT_TRUE(t_result.succeeded()) << t_diagnostic.message();
  auto t = std::move(t_result).value();
  ASSERT_NE(t.driver(), nullptr);

  const auto &path = t.driver()->topology().path();
  EXPECT_FALSE(path.empty());
  EXPECT_TRUE(std::filesystem::exists(path));
  EXPECT_TRUE(std::filesystem::exists(path + "/generation_id"));
  EXPECT_TRUE(std::filesystem::exists(path + "/nodes/0/properties"));
  EXPECT_TRUE(std::filesystem::exists(path + "/nodes/1/properties"));
}

#if !defined(RJ_DISABLE_HOST_FAULT_RECOVERY)
// begin_local_shutdown() releases parked waiters so their callers drop the driver
// snapshot that keeps the object alive. It must do ONLY that: an earlier version
// also marked the driver closing and poisoned every event-page slot with
// KFD_SIGNAL_EVENT_LIMIT, which turned a live consumer's ioctls into -EBADF and
// destroyed the ages it was polling. This asserts the wake disturbs neither the
// page nor the closing flag, so a driver that survives it keeps serving.
// A GPU access that cannot be translated must reach the runtime as a memory
// violation. Hardware raises a VM fault and KFD reports it on the process's
// KFD_IOC_EVENT_MEMORY event; without that report the simulator either
// dereferences the address -- corrupting the host -- or swallows it, and the
// failure resurfaces somewhere unrelated with nothing tying it to its cause.
TEST_F(SimulatedKfdTest, UnresolvedGpuAddressRaisesMemoryExceptionEvent) {
  util::StringDiagnostic t_diagnostic;
  auto t_result = create_test_vm(t_diagnostic.emitter());
  ASSERT_TRUE(t_result.succeeded()) << t_diagnostic.message();
  auto t = std::move(t_result).value();
  ASSERT_NE(t.driver(), nullptr);
  auto *drv = t.driver();
  auto *soc = t.soc();
  ASSERT_NE(soc, nullptr);

  ASSERT_GE(drv->open(), 0);
  const uint32_t process_id = drv->local_process_id();
  auto proc = drv->find_process(process_id);
  ASSERT_NE(proc, nullptr);

  constexpr size_t kSlots = 64;
  std::vector<uint64_t> page(kSlots, 0);
  proc->event_state_.adopt_page(page.data(), page.size() * sizeof(uint64_t));

  kfd_ioctl_create_event_args create{};
  create.event_type = KFD_IOC_EVENT_MEMORY;
  ASSERT_EQ(drv->ioctl(AMDKFD_IOC_CREATE_EVENT, &create), 0);

  // A page reserved but never made accessible: what a runtime VA aperture looks
  // like, and where an address invented upstream most often lands.
  void *raw =
      mmap(nullptr, rocjitsu::KfdProcess::kPageSize, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
  ASSERT_NE(raw, MAP_FAILED);
  const uint64_t faulting_va = reinterpret_cast<uint64_t>(raw) + 0x40;

  const auto access = soc->gpu_vm().snapshot_vmid(process_id);
  ASSERT_TRUE(access);
  uint32_t ignored = 0;
  EXPECT_EQ(access->read(faulting_va, std::as_writable_bytes(std::span(&ignored, 1))),
            rocjitsu::amdgpu::VmAccessOutcome::Faulted);

  kfd_event_data ev{};
  ev.event_id = create.event_id;
  kfd_ioctl_wait_events_args wait{};
  wait.events_ptr = reinterpret_cast<uint64_t>(&ev);
  wait.num_events = 1;
  wait.wait_for_all = 1;
  wait.timeout = 0;
  ASSERT_EQ(drv->ioctl(AMDKFD_IOC_WAIT_EVENTS, &wait), 0);

  EXPECT_EQ(wait.wait_result, KFD_IOC_WAIT_RESULT_COMPLETE)
      << "the memory-exception event must be signaled by the rejected access";
  EXPECT_EQ(ev.memory_exception_data.va, faulting_va)
      << "the report must name the address that faulted";
  EXPECT_EQ(ev.memory_exception_data.failure.NotPresent, 1u);
  EXPECT_EQ(ev.memory_exception_data.failure.ReadOnly, 0u);

  munmap(raw, rocjitsu::KfdProcess::kPageSize);
  EXPECT_EQ(drv->close(), 0);
}

// A fault has to name the device it happened on. The runtime maps gpu_id to a
// node and surfaces it as the faulting node, so reporting every device's
// violation as the first one is misattribution the caller can see, not just
// untidy metadata.
TEST_F(SimulatedKfdTest, MemoryExceptionNamesTheFaultingGpu) {
  const std::string config = std::string(CONFIG_DIR) + "/gfx950_mi350x_kmd_2gpu.json";
  rj_vm_t *vm = nullptr;
  ASSERT_EQ(rj_vm_create(config.c_str(), RJ_VM_MODE_LOCAL, &vm), ROCJITSU_STATUS_SUCCESS);
  ASSERT_NE(vm, nullptr);
  ASSERT_GE(vm->vm->num_socs(), 2u) << "this regression needs a second device to misattribute";

  auto *drv = dynamic_cast<rocjitsu::SimulatedKfd *>(vm->vm->driver());
  ASSERT_NE(drv, nullptr);
  auto *second_soc = vm->vm->soc(1);
  ASSERT_NE(second_soc, nullptr);

  const uint32_t process_id = drv->local_process_id();
  auto proc = drv->find_process(process_id);
  ASSERT_NE(proc, nullptr);

  constexpr size_t kSlots = 64;
  std::vector<uint64_t> page(kSlots, 0);
  proc->event_state_.adopt_page(page.data(), page.size() * sizeof(uint64_t));

  kfd_ioctl_create_event_args create{};
  create.event_type = KFD_IOC_EVENT_MEMORY;
  ASSERT_EQ(drv->ioctl(AMDKFD_IOC_CREATE_EVENT, &create), 0);

  void *raw =
      mmap(nullptr, rocjitsu::KfdProcess::kPageSize, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
  ASSERT_NE(raw, MAP_FAILED);

  // Fault the SECOND device only.
  const auto access = second_soc->gpu_vm().snapshot_vmid(process_id);
  ASSERT_TRUE(access);
  uint32_t ignored = 0;
  EXPECT_EQ(
      access->read(reinterpret_cast<uint64_t>(raw), std::as_writable_bytes(std::span(&ignored, 1))),
      rocjitsu::amdgpu::VmAccessOutcome::Faulted);

  kfd_event_data ev{};
  ev.event_id = create.event_id;
  kfd_ioctl_wait_events_args wait{};
  wait.events_ptr = reinterpret_cast<uint64_t>(&ev);
  wait.num_events = 1;
  wait.wait_for_all = 1;
  wait.timeout = 0;
  ASSERT_EQ(drv->ioctl(AMDKFD_IOC_WAIT_EVENTS, &wait), 0);
  ASSERT_EQ(wait.wait_result, KFD_IOC_WAIT_RESULT_COMPLETE);
  EXPECT_EQ(ev.memory_exception_data.gpu_id, drv->gpu_id_at(1))
      << "a fault on the second device must not be reported against the first";
  EXPECT_NE(drv->gpu_id_at(1), drv->gpu_id_at(0))
      << "the devices must differ or this asserts nothing";

  munmap(raw, rocjitsu::KfdProcess::kPageSize);
  rj_vm_destroy(vm);
}

#endif

// A page that is readable but refuses the write is a protection fault, and the
// KFD ABI reports it in a different field than a missing page. The runtime
// reads the two separately, so collapsing them misstates the cause.
TEST_F(SimulatedKfdTest, ReadOnlyPageReportsReadOnlyRatherThanNotPresent) {
  util::StringDiagnostic t_diagnostic;
  auto t_result = create_test_vm(t_diagnostic.emitter());
  ASSERT_TRUE(t_result.succeeded()) << t_diagnostic.message();
  auto t = std::move(t_result).value();
  ASSERT_NE(t.driver(), nullptr);
  auto *drv = t.driver();
  auto *soc = t.soc();
  ASSERT_NE(soc, nullptr);

  ASSERT_GE(drv->open(), 0);
  const uint32_t process_id = drv->local_process_id();
  auto proc = drv->find_process(process_id);
  ASSERT_NE(proc, nullptr);

  constexpr size_t kSlots = 64;
  std::vector<uint64_t> page(kSlots, 0);
  proc->event_state_.adopt_page(page.data(), page.size() * sizeof(uint64_t));

  kfd_ioctl_create_event_args create{};
  create.event_type = KFD_IOC_EVENT_MEMORY;
  ASSERT_EQ(drv->ioctl(AMDKFD_IOC_CREATE_EVENT, &create), 0);

  void *raw =
      mmap(nullptr, rocjitsu::KfdProcess::kPageSize, PROT_READ, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
  ASSERT_NE(raw, MAP_FAILED);
  const uint64_t addr = reinterpret_cast<uint64_t>(raw);

  // Reading is fine; only the write violates the protection.
  const auto access = soc->gpu_vm().snapshot_vmid(process_id);
  ASSERT_TRUE(access);
  uint32_t value = 0;
  EXPECT_EQ(access->read(addr, std::as_writable_bytes(std::span(&value, 1))),
            rocjitsu::amdgpu::VmAccessOutcome::Complete);
  constexpr uint32_t kWriteValue = 0x1234u;
  EXPECT_EQ(access->write(addr, std::as_bytes(std::span(&kWriteValue, 1))),
            rocjitsu::amdgpu::VmAccessOutcome::Faulted);

  kfd_event_data ev{};
  ev.event_id = create.event_id;
  kfd_ioctl_wait_events_args wait{};
  wait.events_ptr = reinterpret_cast<uint64_t>(&ev);
  wait.num_events = 1;
  wait.wait_for_all = 1;
  wait.timeout = 0;
  ASSERT_EQ(drv->ioctl(AMDKFD_IOC_WAIT_EVENTS, &wait), 0);
  ASSERT_EQ(wait.wait_result, KFD_IOC_WAIT_RESULT_COMPLETE);
  EXPECT_EQ(ev.memory_exception_data.failure.ReadOnly, 1u);
  EXPECT_EQ(ev.memory_exception_data.failure.NotPresent, 0u);

  munmap(raw, rocjitsu::KfdProcess::kPageSize);
  EXPECT_EQ(drv->close(), 0);
}

#if !defined(RJ_DISABLE_HOST_FAULT_RECOVERY)
// An atomic against a mapped page that is not writable must name the cause the
// mapping actually has. A PROT_NONE reservation -- the shape the runtime leaves
// around an aperture -- is absent to the GPU, so reporting it as a protection
// violation would send the runtime looking for a permission problem on memory
// that is not mapped at all.
TEST_F(SimulatedKfdTest, MappedReservationReportsNotPresentRatherThanReadOnly) {
  util::StringDiagnostic t_diagnostic;
  auto t_result = create_test_vm(t_diagnostic.emitter());
  ASSERT_TRUE(t_result.succeeded()) << t_diagnostic.message();
  auto t = std::move(t_result).value();
  ASSERT_NE(t.driver(), nullptr);
  auto *drv = t.driver();
  auto *soc = t.soc();
  ASSERT_NE(soc, nullptr);

  ASSERT_GE(drv->open(), 0);
  const uint32_t process_id = drv->local_process_id();
  auto proc = drv->find_process(process_id);
  ASSERT_NE(proc, nullptr);

  constexpr size_t kSlots = 64;
  std::vector<uint64_t> page(kSlots, 0);
  proc->event_state_.adopt_page(page.data(), page.size() * sizeof(uint64_t));

  kfd_ioctl_create_event_args create{};
  create.event_type = KFD_IOC_EVENT_MEMORY;
  ASSERT_EQ(drv->ioctl(AMDKFD_IOC_CREATE_EVENT, &create), 0);

  void *raw =
      mmap(nullptr, rocjitsu::KfdProcess::kPageSize, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
  ASSERT_NE(raw, MAP_FAILED);

  // Reached through a page-table entry at a GPU address that is nothing like a
  // host pointer, so the mapped path is the only one that can service it: an
  // identity fallback would answer a different question and let the mapped
  // classification regress unnoticed.
  constexpr uint64_t kGpuVa = 0x8000'0000'0000ULL;
  proc->map_pages(kGpuVa, raw, rocjitsu::KfdProcess::kPageSize);
  const auto access = soc->gpu_vm().snapshot_vmid(process_id);
  ASSERT_TRUE(access);
  ASSERT_EQ(
      access->translate(kGpuVa, sizeof(uint64_t), rocjitsu::amdgpu::VmAccessKind::Atomic).outcome,
      rocjitsu::amdgpu::VmAccessOutcome::Complete)
      << "the atomic must resolve through the page table, not by identity";

  EXPECT_EQ(access->atomic_store(kGpuVa, sizeof(uint64_t), 1),
            rocjitsu::amdgpu::VmAccessOutcome::Faulted);

  kfd_event_data ev{};
  ev.event_id = create.event_id;
  kfd_ioctl_wait_events_args wait{};
  wait.events_ptr = reinterpret_cast<uint64_t>(&ev);
  wait.num_events = 1;
  wait.wait_for_all = 1;
  wait.timeout = 0;
  ASSERT_EQ(drv->ioctl(AMDKFD_IOC_WAIT_EVENTS, &wait), 0);
  ASSERT_EQ(wait.wait_result, KFD_IOC_WAIT_RESULT_COMPLETE);
  EXPECT_EQ(ev.memory_exception_data.va, kGpuVa);
  EXPECT_EQ(ev.memory_exception_data.failure.NotPresent, 1u);
  EXPECT_EQ(ev.memory_exception_data.failure.ReadOnly, 0u);

  munmap(raw, rocjitsu::KfdProcess::kPageSize);
  EXPECT_EQ(drv->close(), 0);
}

#endif

// The reporting path must stay quiet for addresses that do resolve, or every
// local-mode workload would raise faults for its ordinary pageable pointers.
TEST_F(SimulatedKfdTest, ResolvableAddressRaisesNoMemoryException) {
  util::StringDiagnostic t_diagnostic;
  auto t_result = create_test_vm(t_diagnostic.emitter());
  ASSERT_TRUE(t_result.succeeded()) << t_diagnostic.message();
  auto t = std::move(t_result).value();
  ASSERT_NE(t.driver(), nullptr);
  auto *drv = t.driver();
  auto *soc = t.soc();
  ASSERT_NE(soc, nullptr);

  ASSERT_GE(drv->open(), 0);
  const uint32_t process_id = drv->local_process_id();
  auto proc = drv->find_process(process_id);
  ASSERT_NE(proc, nullptr);

  constexpr size_t kSlots = 64;
  std::vector<uint64_t> page(kSlots, 0);
  proc->event_state_.adopt_page(page.data(), page.size() * sizeof(uint64_t));

  kfd_ioctl_create_event_args create{};
  create.event_type = KFD_IOC_EVENT_MEMORY;
  ASSERT_EQ(drv->ioctl(AMDKFD_IOC_CREATE_EVENT, &create), 0);

  void *raw = mmap(nullptr, rocjitsu::KfdProcess::kPageSize, PROT_READ | PROT_WRITE,
                   MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
  ASSERT_NE(raw, MAP_FAILED);
  const uint64_t addr = reinterpret_cast<uint64_t>(raw) + 0x40;

  constexpr uint32_t kValue = 0x5eeded;
  const auto access = soc->gpu_vm().snapshot_vmid(process_id);
  ASSERT_TRUE(access);
  ASSERT_EQ(access->write(addr, std::as_bytes(std::span(&kValue, 1))),
            rocjitsu::amdgpu::VmAccessOutcome::Complete);
  uint32_t observed = 0;
  ASSERT_EQ(access->read(addr, std::as_writable_bytes(std::span(&observed, 1))),
            rocjitsu::amdgpu::VmAccessOutcome::Complete);
  EXPECT_EQ(observed, kValue);

  kfd_event_data ev{};
  ev.event_id = create.event_id;
  kfd_ioctl_wait_events_args wait{};
  wait.events_ptr = reinterpret_cast<uint64_t>(&ev);
  wait.num_events = 1;
  wait.wait_for_all = 1;
  wait.timeout = 0;
  ASSERT_EQ(drv->ioctl(AMDKFD_IOC_WAIT_EVENTS, &wait), 0);
  EXPECT_EQ(wait.wait_result, KFD_IOC_WAIT_RESULT_TIMEOUT)
      << "a translation that succeeded must not report a violation";

  munmap(raw, rocjitsu::KfdProcess::kPageSize);
  EXPECT_EQ(drv->close(), 0);
}

TEST_F(SimulatedKfdTest, BeginLocalShutdownLeavesSignaledEventPageIntact) {
  util::StringDiagnostic t_diagnostic;
  auto t_result = create_test_vm(t_diagnostic.emitter());
  ASSERT_TRUE(t_result.succeeded()) << t_diagnostic.message();
  auto t = std::move(t_result).value();
  ASSERT_NE(t.driver(), nullptr);
  auto *drv = t.driver();

  ASSERT_GE(drv->open(), 0);
  auto proc = drv->find_process(drv->local_process_id());
  ASSERT_NE(proc, nullptr);

  // Provide a real event page and adopt it, mirroring the CREATE_EVENT mmap path.
  constexpr size_t kSlots = 64;
  std::vector<uint64_t> page(kSlots, 0);
  proc->event_state_.adopt_page(page.data(), page.size() * sizeof(uint64_t));

  // Create a signal event and signal it, so its page slot holds a real (non-zero,
  // non-sentinel) age.
  kfd_ioctl_create_event_args create{};
  create.event_type = 0; // signal event
  ASSERT_EQ(drv->ioctl(AMDKFD_IOC_CREATE_EVENT, &create), 0);

  kfd_ioctl_set_event_args set{};
  set.event_id = create.event_id;
  ASSERT_EQ(drv->ioctl(AMDKFD_IOC_SET_EVENT, &set), 0);

  const uint64_t signaled_age = page[create.event_id];
  ASSERT_NE(signaled_age, 0u);
  ASSERT_NE(signaled_age, static_cast<uint64_t>(KFD_SIGNAL_EVENT_LIMIT));

  drv->begin_local_shutdown();
  EXPECT_EQ(page[create.event_id], signaled_age)
      << "begin_local_shutdown must not disturb the event page";
  EXPECT_FALSE(proc->event_state_.is_closing())
      << "begin_local_shutdown must not mark the driver closing: that turns a live "
         "consumer's ioctls into -EBADF/-ESRCH and cannot be undone faithfully";

  // A wait issued after the wake is released rather than failed: it reports a
  // benign timeout (rc 0), never -EBADF. That distinction is why the wake must not
  // set closing_ — an in-flight caller must be able to unwind normally while
  // teardown drains, and -EBADF is not a legal answer from a still-published driver.
  kfd_event_data ev{};
  ev.event_id = create.event_id;
  kfd_ioctl_wait_events_args wait{};
  wait.events_ptr = reinterpret_cast<uint64_t>(&ev);
  wait.num_events = 1;
  wait.wait_for_all = 1;
  wait.timeout = 0;
  EXPECT_EQ(drv->ioctl(AMDKFD_IOC_WAIT_EVENTS, &wait), 0)
      << "a wait after the wake must not fail the caller";

  EXPECT_EQ(drv->close(), 0);
}

// An AUTO-RESET event that was signaled while a waiter was parked is the state the
// old speculative-shutdown design lost: signaling advances and publishes the age but
// deliberately leaves signaled == false, so a rollback that rebuilt the page from
// `signaled` events alone replaced a real pending completion with the unsignaled
// sentinel. The wake must therefore leave the page alone even in this state. There is
// no rollback any more, but the property is what makes that safe, so pin it.
TEST_F(SimulatedKfdTest, WakeDoesNotDisturbPendingAutoResetEventPage) {
  util::StringDiagnostic t_diagnostic;
  auto t_result = create_test_vm(t_diagnostic.emitter());
  ASSERT_TRUE(t_result.succeeded()) << t_diagnostic.message();
  auto t = std::move(t_result).value();
  ASSERT_NE(t.driver(), nullptr);
  auto *drv = t.driver();
  ASSERT_GE(drv->open(), 0);
  auto proc = drv->find_process(drv->local_process_id());
  ASSERT_NE(proc, nullptr);

  constexpr size_t kSlots = 64;
  std::vector<uint64_t> page(kSlots, 0);
  proc->event_state_.adopt_page(page.data(), page.size() * sizeof(uint64_t));

  kfd_ioctl_create_event_args create{};
  create.event_type = 0;
  create.auto_reset = 1;
  ASSERT_EQ(drv->ioctl(AMDKFD_IOC_CREATE_EVENT, &create), 0);
  kfd_ioctl_create_event_args unsignaled{};
  ASSERT_EQ(drv->ioctl(AMDKFD_IOC_CREATE_EVENT, &unsignaled), 0);

  // Register a waiter deterministically: poll the event's waiter count rather than
  // sleeping, so the SET_EVENT below is guaranteed to take the "waiters present"
  // auto-reset path (which advances and publishes the age while deliberately
  // leaving signaled == false).
  std::atomic<int> wait_rc{-1};
  std::atomic<uint32_t> wait_result{0};
  std::thread waiter([&] {
    // Keep wait-all parked after the first event signals. A legacy single-event
    // wait now correctly completes, which would race the cancellation below.
    std::array<kfd_event_data, 2> ev{};
    ev[0].event_id = create.event_id;
    ev[1].event_id = unsignaled.event_id;
    kfd_ioctl_wait_events_args wait{};
    wait.events_ptr = reinterpret_cast<uint64_t>(ev.data());
    wait.num_events = ev.size();
    wait.wait_for_all = 1;
    wait.timeout = 0xFFFFFFFFu;
    wait_rc.store(drv->ioctl(AMDKFD_IOC_WAIT_EVENTS, &wait), std::memory_order_release);
    wait_result.store(wait.wait_result, std::memory_order_release);
  });
  while (proc->event_state_.waiter_count(create.event_id) == 0) {
    std::this_thread::yield();
  }

  kfd_ioctl_set_event_args set{};
  set.event_id = create.event_id;
  ASSERT_EQ(drv->ioctl(AMDKFD_IOC_SET_EVENT, &set), 0);
  const uint64_t pending_age =
      std::atomic_ref<uint64_t>(page[create.event_id]).load(std::memory_order_acquire);
  ASSERT_NE(pending_age, 0u);
  ASSERT_NE(pending_age, static_cast<uint64_t>(KFD_SIGNAL_EVENT_LIMIT));

  drv->begin_local_shutdown();
  waiter.join();

  // The slot is written with atomic_ref by the driver, so read it the same way.
  EXPECT_EQ(std::atomic_ref<uint64_t>(page[create.event_id]).load(std::memory_order_acquire),
            pending_age)
      << "the wake must not overwrite a pending auto-reset completion whose event is "
         "not flagged signaled; that is the lost signal the old page rollback caused";
  EXPECT_EQ(wait_rc.load(std::memory_order_acquire), 0)
      << "the released waiter must not fail its caller";

  EXPECT_EQ(drv->close(), 0);
}

// The wake exists to release an INDEFINITE WAIT_EVENTS so its caller drops the
// driver snapshot that would otherwise keep the object alive forever. Assert that
// directly: a thread parked with an infinite timeout must be released, and it must
// come back as a benign timeout (rc 0) rather than -EBADF, which is not a legal
// answer for a driver that is still serving.
TEST_F(SimulatedKfdTest, BeginLocalShutdownReleasesIndefiniteWaitAsTimeout) {
  util::StringDiagnostic t_diagnostic;
  auto t_result = create_test_vm(t_diagnostic.emitter());
  ASSERT_TRUE(t_result.succeeded()) << t_diagnostic.message();
  auto t = std::move(t_result).value();
  ASSERT_NE(t.driver(), nullptr);
  auto *drv = t.driver();

  ASSERT_GE(drv->open(), 0);
  auto proc = drv->find_process(drv->local_process_id());
  ASSERT_NE(proc, nullptr);

  constexpr size_t kSlots = 64;
  std::vector<uint64_t> page(kSlots, 0);
  proc->event_state_.adopt_page(page.data(), page.size() * sizeof(uint64_t));

  kfd_ioctl_create_event_args create{};
  create.event_type = 0;
  ASSERT_EQ(drv->ioctl(AMDKFD_IOC_CREATE_EVENT, &create), 0);

  std::atomic<bool> parked{false};
  int wait_rc = -1;
  uint32_t wait_result = 0;
  std::thread waiter([&] {
    kfd_event_data ev{};
    ev.event_id = create.event_id;
    kfd_ioctl_wait_events_args wait{};
    wait.events_ptr = reinterpret_cast<uint64_t>(&ev);
    wait.num_events = 1;
    wait.wait_for_all = 1;
    wait.timeout = 0xFFFFFFFFu; // indefinite
    parked.store(true, std::memory_order_release);
    wait_rc = drv->ioctl(AMDKFD_IOC_WAIT_EVENTS, &wait);
    wait_result = wait.wait_result;
  });

  while (!parked.load(std::memory_order_acquire)) {
    std::this_thread::yield();
  }
  // Give the waiter a moment to actually park inside the condition variable.
  std::this_thread::sleep_for(std::chrono::milliseconds(50));

  drv->begin_local_shutdown();
  waiter.join();

  EXPECT_EQ(wait_rc, 0) << "a cancelled wait must not fail the caller's ioctl";
  EXPECT_EQ(wait_result, static_cast<uint32_t>(KFD_IOC_WAIT_RESULT_TIMEOUT))
      << "a cancelled wait must report a benign timeout, not a completion";

  EXPECT_EQ(drv->close(), 0);
}

// Regression test for the close()-vs-in-flight-ioctl teardown race. ioctl()
// snapshots the KfdProcess shared_ptr WITHOUT retaining an open reference, so a
// concurrent close() can erase and tear down the process while other threads are
// dispatching ioctls against the same process id. The hardening (op_mutex_ held
// across all teardown + an is_closing() guard taken right after op_mutex_ in
// dispatch_ioctl) must ensure: (a) no crash / use-after-free, and (b) an ioctl
// that loses the race returns a clean error (-ESRCH) instead of operating on a
// dismantled process. This drives that race in-process, many times, under TSan/
// ASan in the sanitizer CI job.
TEST_F(SimulatedKfdTest, ConcurrentIoctlAndCloseIsRaceFree) {
  util::StringDiagnostic t_diagnostic;
  auto t_result = create_test_vm(t_diagnostic.emitter());
  ASSERT_TRUE(t_result.succeeded()) << t_diagnostic.message();
  auto t = std::move(t_result).value();
  ASSERT_NE(t.driver(), nullptr);
  auto *drv = t.driver();

  constexpr int kRounds = 200;
  constexpr int kIoctlThreads = 4;

  for (int round = 0; round < kRounds; ++round) {
    uint32_t pid = drv->open_process(/*client_pid=*/0);
    ASSERT_NE(pid, 0u);

    const uint32_t gpu_id = drv->gpu_id();
    std::atomic<bool> go{false};
    std::atomic<bool> close_started{false};
    std::atomic<bool> close_done{false};
    std::atomic<int> bad{0};
    std::vector<std::thread> workers;
    workers.reserve(kIoctlThreads);
    for (int i = 0; i < kIoctlThreads; ++i) {
      workers.emplace_back([&, pid] {
        while (!go.load(std::memory_order_acquire)) {
        }
        // The canonical publication writer can refuse an overlapping ioctl
        // with EAGAIN before close publishes its terminal closing flag. Once
        // close has finished, only a terminal result may remain.
        auto ok = [&](int rc, bool done_before) {
          return rc == 0 || rc == -ESRCH || rc == -EINVAL ||
                 (rc == -EAGAIN && close_started.load(std::memory_order_acquire) && !done_before);
        };
        for (int k = 0; k < 50; ++k) {
          // Stateless routing probe.
          kfd_ioctl_get_version_args ver{};
          bool done_before = close_done.load(std::memory_order_acquire);
          if (!ok(drv->ioctl(pid, AMDKFD_IOC_GET_VERSION, &ver), done_before)) {
            bad.fetch_add(1, std::memory_order_relaxed);
          }

          // State-touching ioctls that read/write alloc_mutex_-guarded
          // allocations_, so close()'s teardown can actually overlap a handler
          // dereferencing per-process state (not just the op_mutex_/is_closing
          // gate). alloc then free the returned handle.
          kfd_ioctl_alloc_memory_of_gpu_args alloc{};
          alloc.va_addr = 0x100000000ULL + static_cast<uint64_t>(k) * 0x1000ULL;
          alloc.size = 0x1000;
          alloc.gpu_id = gpu_id;
          alloc.flags = KFD_IOC_ALLOC_MEM_FLAGS_VRAM | KFD_IOC_ALLOC_MEM_FLAGS_WRITABLE;
          done_before = close_done.load(std::memory_order_acquire);
          int arc = drv->ioctl(pid, AMDKFD_IOC_ALLOC_MEMORY_OF_GPU, &alloc);
          if (!ok(arc, done_before)) {
            bad.fetch_add(1, std::memory_order_relaxed);
          }
          if (arc == 0) {
            kfd_ioctl_free_memory_of_gpu_args freed{};
            freed.handle = alloc.handle;
            done_before = close_done.load(std::memory_order_acquire);
            if (!ok(drv->ioctl(pid, AMDKFD_IOC_FREE_MEMORY_OF_GPU, &freed), done_before)) {
              bad.fetch_add(1, std::memory_order_relaxed);
            }
          }
        }
      });
    }

    go.store(true, std::memory_order_release);
    // Race close() against the in-flight ioctls.
    close_started.store(true, std::memory_order_release);
    int cret = drv->close(pid);
    close_done.store(true, std::memory_order_release);
    EXPECT_EQ(cret, 0);
    for (auto &w : workers) {
      w.join();
    }
    EXPECT_EQ(bad.load(), 0) << "round " << round << ": ioctl saw invalid state during close";
    kfd_ioctl_get_version_args after_close{};
    EXPECT_EQ(drv->ioctl(pid, AMDKFD_IOC_GET_VERSION, &after_close), -ESRCH);
  }
}

// GuestKfd's hardware path cannot wake a blocking kernel WAIT_EVENTS, so it forwards
// the wait as short, cancellable polls instead. That loop is the contract the
// interposer's phase-2 teardown wake depends on for a hardware-backed guest, but
// reaching it through GuestKfd::ioctl() needs a real /dev/kfd. These drive the
// algorithm directly with an injected poll, covering all five of its outcomes.

// A zero-timeout poll is already prompt, so it must be forwarded verbatim: exactly
// one poll, with the caller's timeout untouched (no kPollMs slice substituted).
TEST(GuestKfdWaitPollLoopTest, ZeroTimeoutForwardsUnchanged) {
  std::atomic<bool> cancelled{false};
  kfd_ioctl_wait_events_args args{};
  args.timeout = 0;

  int polls = 0;
  uint32_t observed_timeout = 0xDEADBEEF;
  int rc = rocjitsu::GuestKfdTestAccess::wait_events_poll_loop(args, cancelled, [&] {
    ++polls;
    observed_timeout = args.timeout;
    args.wait_result = KFD_IOC_WAIT_RESULT_TIMEOUT;
    return 0;
  });

  EXPECT_EQ(rc, 0);
  EXPECT_EQ(polls, 1) << "a zero-timeout poll must not be split into slices";
  EXPECT_EQ(observed_timeout, 0u) << "a zero-timeout poll must be forwarded verbatim";
  EXPECT_EQ(args.timeout, 0u);
}

// Cancellation (begin_local_shutdown) must end the loop with a benign timeout and
// leave the caller's timeout field as they passed it. The caller is unwinding
// through the re-poll path it already has for a timeout -- teardown is committed by
// the time this fires, so the re-poll finds the driver gone rather than resuming.
TEST(GuestKfdWaitPollLoopTest, CancellationReportsTimeoutAndRestoresTheTimeout) {
  std::atomic<bool> cancelled{false};
  kfd_ioctl_wait_events_args args{};
  args.timeout = 0xFFFFFFFFu; // indefinite
  args.wait_result = KFD_IOC_WAIT_RESULT_COMPLETE;

  int polls = 0;
  int rc = rocjitsu::GuestKfdTestAccess::wait_events_poll_loop(args, cancelled, [&] {
    ++polls;
    EXPECT_NE(args.timeout, 0xFFFFFFFFu) << "each kernel poll must use the short slice";
    cancelled.store(true, std::memory_order_release);
    args.wait_result = KFD_IOC_WAIT_RESULT_TIMEOUT;
    return 0;
  });

  EXPECT_EQ(rc, 0) << "cancellation must not fail the caller's ioctl";
  EXPECT_EQ(args.wait_result, static_cast<uint32_t>(KFD_IOC_WAIT_RESULT_TIMEOUT));
  EXPECT_EQ(args.timeout, 0xFFFFFFFFu) << "the caller's timeout must be restored";
  EXPECT_EQ(polls, 1);
}

// An indefinite wait must keep polling across timeouts and return as soon as an
// event completes, never expiring on its own.
TEST(GuestKfdWaitPollLoopTest, IndefiniteWaitPollsUntilCompletion) {
  std::atomic<bool> cancelled{false};
  kfd_ioctl_wait_events_args args{};
  args.timeout = 0xFFFFFFFFu;

  int polls = 0;
  int rc = rocjitsu::GuestKfdTestAccess::wait_events_poll_loop(args, cancelled, [&] {
    ++polls;
    args.wait_result = (polls < 4) ? KFD_IOC_WAIT_RESULT_TIMEOUT : KFD_IOC_WAIT_RESULT_COMPLETE;
    return 0;
  });

  EXPECT_EQ(rc, 0);
  EXPECT_EQ(polls, 4) << "an indefinite wait must re-poll until an event completes";
  EXPECT_EQ(args.wait_result, static_cast<uint32_t>(KFD_IOC_WAIT_RESULT_COMPLETE));
  EXPECT_EQ(args.timeout, 0xFFFFFFFFu);
}

// A finite wait whose events never fire must expire on its own deadline (not spin
// forever), reporting the caller-visible timeout and restoring the timeout field.
TEST(GuestKfdWaitPollLoopTest, FiniteDeadlineExpiresWithTimeout) {
  std::atomic<bool> cancelled{false};
  kfd_ioctl_wait_events_args args{};
  args.timeout = 20; // ms

  int polls = 0;
  const auto started = std::chrono::steady_clock::now();
  int rc = rocjitsu::GuestKfdTestAccess::wait_events_poll_loop(args, cancelled, [&] {
    ++polls;
    std::this_thread::sleep_for(std::chrono::milliseconds(5));
    args.wait_result = KFD_IOC_WAIT_RESULT_TIMEOUT;
    return 0;
  });
  const auto elapsed = std::chrono::steady_clock::now() - started;

  EXPECT_EQ(rc, 0);
  EXPECT_EQ(args.wait_result, static_cast<uint32_t>(KFD_IOC_WAIT_RESULT_TIMEOUT));
  EXPECT_EQ(args.timeout, 20u) << "the caller's timeout must be restored";
  EXPECT_GE(polls, 1);
  EXPECT_GE(elapsed, std::chrono::milliseconds(20)) << "must not return before its deadline";
}

// A failing kernel poll must propagate immediately and must never leave the internal
// slice value in the returned args. This covers the indefinite case, which reports the
// caller's original timeout back; a finite wait instead reports what is LEFT of the
// budget, so an EINTR retry continues it rather than restarting it.
TEST(GuestKfdWaitPollLoopTest, PollFailurePropagatesWithTheTimeoutRestored) {
  std::atomic<bool> cancelled{false};
  kfd_ioctl_wait_events_args args{};
  args.timeout = 0xFFFFFFFFu;

  int polls = 0;
  int rc = rocjitsu::GuestKfdTestAccess::wait_events_poll_loop(args, cancelled, [&] {
    ++polls;
    return -1;
  });

  EXPECT_EQ(rc, -1);
  EXPECT_EQ(polls, 1);
  EXPECT_EQ(args.timeout, 0xFFFFFFFFu);
}

// The restart convention for a FINITE wait: a failed poll reports what is left of the
// caller's budget, never the original. Restoring the original would let a caller that
// retries on EINTR restart the wait each time and never reach its deadline.
TEST(GuestKfdWaitPollLoopTest, PollFailureOnAFiniteWaitReportsTheRemainingBudget) {
  std::atomic<bool> cancelled{false};
  constexpr uint32_t kBudgetMs = 500;
  kfd_ioctl_wait_events_args args{};
  args.timeout = kBudgetMs;

  int polls = 0;
  int rc = rocjitsu::GuestKfdTestAccess::wait_events_poll_loop(args, cancelled, [&] {
    ++polls;
    // Burn a little of the budget so the remainder is strictly smaller, without
    // getting anywhere near the deadline.
    std::this_thread::sleep_for(std::chrono::milliseconds(5));
    return -1;
  });

  EXPECT_EQ(rc, -1);
  EXPECT_EQ(polls, 1);
  EXPECT_LT(args.timeout, kBudgetMs) << "a failed finite poll must not restart the budget";
  EXPECT_GT(args.timeout, 0u) << "most of the budget was still left";
}

} // namespace

namespace {
namespace gpu = rocjitsu::amdgpu;
struct QueueObservation {
  gpu::QueuePrepareCloseStatus close = gpu::QueuePrepareCloseStatus::Ready;
  unsigned preemptions = 0;
  unsigned stopped = 0;
  std::vector<uint32_t> mask;
  std::optional<uint32_t> priority;
  uint32_t engine = UINT32_MAX;
  uint32_t offset = UINT32_MAX;
};

class ObservedBinding final : public gpu::QueueBinding {
public:
  explicit ObservedBinding(std::shared_ptr<QueueObservation> state) : state_(std::move(state)) {}
  ~ObservedBinding() override { ++state_->stopped; }
  gpu::QueuePrepareCloseStatus
  prepare_preempt_close(gpu::QueuePreemptionState &) noexcept override {
    ++state_->preemptions;
    return state_->close;
  }
  gpu::QueueReconfigureStatus reconfigure(const gpu::QueueReconfigureRequest &request) override {
    state_->priority = request.priority;
    return gpu::QueueReconfigureStatus::Applied;
  }
  gpu::QueueCuSelectionStatus set_cu_mask(const gpu::QueueCuMask &mask) override {
    state_->mask.assign(mask.words.begin(), mask.words.end());
    return gpu::QueueCuSelectionStatus::Applied;
  }
  gpu::QueueSubmissionStatus submit_producer(uint64_t) override {
    return gpu::QueueSubmissionStatus::Accepted;
  }

private:
  std::shared_ptr<QueueObservation> state_;
};

class TestQueueFactory final : public gpu::QueueBindingFactory {
public:
  unsigned attempts = 0;
  bool reject = false;
  std::shared_ptr<QueueObservation> last;
  gpu::QueueBindingCreateResult
  create_binding(const gpu::QueueRegistrationRequest &request) override {
    ++attempts;
    last = std::make_shared<QueueObservation>();
    last->engine = request.engine_id;
    last->offset = request.doorbell.offset;
    auto *slots = static_cast<uint64_t *>(request.doorbell.host_base);
    EXPECT_EQ(slots[last->offset / sizeof(uint64_t)], UINT64_MAX);
    if (reject) {
      return {};
    }
    return {gpu::QueueBindingCreateStatus::Bound, std::make_unique<ObservedBinding>(last)};
  }
};

class TestDeviceOps final : public rocjitsu::kmd::KmdDeviceOps {
public:
  rocjitsu::kmd::KmdQueueProperties properties;
  rocjitsu::kmd::KmdQueuePlan choices;
  uint32_t attempts = 0;
  rocjitsu::kmd::KmdQueuePrepareStatus status = rocjitsu::kmd::KmdQueuePrepareStatus::Ready;
  gpu::QueuePacketFormat format = gpu::QueuePacketFormat::Aql;
  std::shared_ptr<gpu::QueueBindingFactory> default_sdma;
  std::shared_ptr<TestQueueFactory> replacement = std::make_shared<TestQueueFactory>();

  rocjitsu::kmd::KmdQueuePrepareStatus
  prepare_queue(const gpu::QueueRegistrationRequest &request,
                const rocjitsu::kmd::KmdQueueProperties &incoming, uint32_t,
                rocjitsu::kmd::KmdQueuePlan &plan) override {
    properties = incoming;
    format = request.packet_format;
    EXPECT_EQ(request.doorbell.host_base, nullptr);
    ++attempts;
    if (request.type == gpu::QueueType::Sdma) {
      EXPECT_TRUE(request.binding_factory);
      if (default_sdma) {
        EXPECT_EQ(default_sdma, request.binding_factory);
      }
      default_sdma = request.binding_factory;
    } else {
      EXPECT_FALSE(request.binding_factory);
    }
    plan = choices;
    plan.binding_factory = replacement;
    return status;
  }
};

TEST_F(SimulatedKfdTest, InstalledBackendDeterminesDebugCapability) {
  util::StringDiagnostic diagnostic;
  auto result =
      create_test_vm(diagnostic.emitter(), CONFIG_PATH, 0, std::make_shared<TestDeviceOps>());
  ASSERT_TRUE(result.succeeded()) << diagnostic.message();
  auto test = std::move(result).value();
  ASSERT_GE(test.driver()->open(), 0);
  kfd_ioctl_dbg_trap_args args{};
  args.op = KFD_IOC_DBG_TRAP_ENABLE;
  args.pid = static_cast<uint32_t>(getpid());
  EXPECT_EQ(test.driver()->ioctl(AMDKFD_IOC_DBG_TRAP, &args), -EOPNOTSUPP);
  std::ifstream properties(test.driver()->topology().path() + "/nodes/1/properties");
  ASSERT_TRUE(properties);
  std::string line;
  while (std::getline(properties, line)) {
    if (line.starts_with("capability ")) {
      EXPECT_EQ(std::stoull(line.substr(11)) & HSA_CAP_TRAP_DEBUG_SUPPORT, 0u);
      return;
    }
  }
  FAIL() << "Missing GPU capability";
}

TEST_F(SimulatedKfdTest, UnsupportedBackendLeavesOtherGpusDebuggable) {
  util::StringDiagnostic diag;
  auto load = [&] {
    return rocjitsu::config::load_config(CONFIG_PATH.c_str(), rocjitsu::kEmbeddedSchema,
                                         diag.emitter());
  };
  auto first = load();
  auto second = load();
  ASSERT_TRUE(first.succeeded()) << diag.message();
  ASSERT_TRUE(second.succeeded()) << diag.message();
  auto *a = first.value().soc();
  auto *b = second.value().soc();
  b->set_kmd_device_ops(std::make_shared<TestDeviceOps>());
  std::vector<rocjitsu::config::KfdDeviceConfig> devices(2, first.value().device);
  ++devices[1].gpu_id;
  ++devices[1].location_id;
  ++devices[1].drm_render_minor;
  devices[1].capability = HSA_CAP_TRAP_DEBUG_SUPPORT; // Even an explicit override is masked.
  rocjitsu::SimulatedKfd driver({a, b}, {devices[0].gpu_id, devices[1].gpu_id});
  ASSERT_TRUE(driver.setup_topology(devices, a->num_xcds()));
  ASSERT_GE(driver.open(), 0);
  kfd_ioctl_dbg_trap_args enable{};
  enable.pid = static_cast<uint32_t>(getpid());
  enable.op = KFD_IOC_DBG_TRAP_ENABLE;
  const int notifier = eventfd(0, EFD_CLOEXEC | EFD_NONBLOCK);
  ASSERT_GE(notifier, 0);
  enable.enable.dbg_fd = notifier;
  EXPECT_EQ(driver.ioctl(AMDKFD_IOC_DBG_TRAP, &enable), 0);
  std::array<kfd_dbg_device_info_entry, 2> entries{};
  kfd_ioctl_dbg_trap_args snapshot{};
  snapshot.pid = enable.pid;
  snapshot.op = KFD_IOC_DBG_TRAP_GET_DEVICE_SNAPSHOT;
  snapshot.device_snapshot.snapshot_buf_ptr = reinterpret_cast<uint64_t>(entries.data());
  snapshot.device_snapshot.num_devices = entries.size();
  snapshot.device_snapshot.entry_size = sizeof(entries[0]);
  EXPECT_EQ(driver.ioctl(AMDKFD_IOC_DBG_TRAP, &snapshot), 0);
  EXPECT_NE(entries[0].capability & HSA_CAP_TRAP_DEBUG_SUPPORT, 0u);
  EXPECT_EQ(entries[1].capability & HSA_CAP_TRAP_DEBUG_SUPPORT, 0u);
  EXPECT_TRUE(driver.debug_stop_publishable_for_testing(devices[0].gpu_id));
  EXPECT_FALSE(driver.debug_stop_publishable_for_testing(devices[1].gpu_id));
  enable.op = KFD_IOC_DBG_TRAP_DISABLE;
  EXPECT_EQ(driver.ioctl(AMDKFD_IOC_DBG_TRAP, &enable), 0);
  EXPECT_EQ(::close(notifier), 0);
  EXPECT_EQ(driver.close(), 0);
}

TEST_F(SimulatedKfdTest, DeviceAdmissionReceivesQueuePropertiesAndRollsBackReservation) {
  util::StringDiagnostic diagnostic;
  auto ops = std::make_shared<TestDeviceOps>();
  ops->status = rocjitsu::kmd::KmdQueuePrepareStatus::NoSpace;
  auto test_result = create_test_vm(diagnostic.emitter(), CONFIG_PATH, 0, ops);
  ASSERT_TRUE(test_result.succeeded()) << diagnostic.message();
  auto test = std::move(test_result).value();
  ASSERT_GE(test.driver()->open(), 0);
  alignas(4096) std::array<uint8_t, 8192> storage{};
  kfd_ioctl_alloc_memory_of_gpu_args allocation{};
  allocation.va_addr = reinterpret_cast<uint64_t>(storage.data());
  allocation.mmap_offset = reinterpret_cast<uint64_t>(storage.data());
  allocation.size = storage.size();
  allocation.gpu_id = test.driver()->gpu_id();
  allocation.flags = KFD_IOC_ALLOC_MEM_FLAGS_USERPTR | KFD_IOC_ALLOC_MEM_FLAGS_WRITABLE;
  ASSERT_EQ(test.driver()->ioctl(AMDKFD_IOC_ALLOC_MEMORY_OF_GPU, &allocation), 0);
  ASSERT_EQ(grant_allocation_to_gpu(*test.driver(), allocation.handle, allocation.gpu_id), 0);
  kfd_ioctl_create_queue_args request{};
  request.gpu_id = test.driver()->gpu_id();
  request.queue_type = KFD_IOC_QUEUE_TYPE_COMPUTE_AQL;
  request.ring_base_address = reinterpret_cast<uint64_t>(storage.data());
  request.ring_size = 4096;
  request.read_pointer_address = request.ring_base_address + 4096;
  request.write_pointer_address = request.read_pointer_address + 8;
  request.queue_priority = 7;
  request.queue_percentage = 75;
  request.eop_buffer_address = request.ring_base_address + 6144;
  request.eop_buffer_size = 512;
  request.ctx_save_restore_address = request.ring_base_address + 7168;
  request.ctx_save_restore_size = 512;
  request.ctl_stack_size = 128;
  for (unsigned attempt = 0; attempt != 3; ++attempt) {
    EXPECT_EQ(test.driver()->ioctl(AMDKFD_IOC_CREATE_QUEUE, &request), -ENOSPC);
    EXPECT_EQ(request.queue_id, 0u);
  }
  EXPECT_EQ(ops->attempts, 3u);
  EXPECT_EQ(ops->properties.priority, 7u);
  EXPECT_EQ(ops->properties.percentage, 75u);
  EXPECT_EQ(ops->properties.eop_buffer_address, request.eop_buffer_address);
  EXPECT_EQ(ops->properties.context_save_address, request.ctx_save_restore_address);
  EXPECT_EQ(ops->properties.control_stack_size, 128u);

  request.queue_type = KFD_IOC_QUEUE_TYPE_SDMA;
  request.queue_percentage = 100;
  ops->status = rocjitsu::kmd::KmdQueuePrepareStatus::Ready;
  ops->replacement->reject = true;
  // Each request starts with the same default. Replacing it affects only
  // this queue, and registration must honor the replacement's rejection.
  for (unsigned attempt = 1; attempt <= 2; ++attempt) {
    EXPECT_EQ(test.driver()->ioctl(AMDKFD_IOC_CREATE_QUEUE, &request), -EINVAL);
    EXPECT_EQ(ops->replacement->attempts, attempt);
    EXPECT_EQ(ops->replacement->last->offset, 0u);
    EXPECT_EQ(test.soc()->queue_registry().active_queues(), 0u);
  }
}

class KfdBackendTest : public SimulatedKfdTest {
protected:
  alignas(4096) std::array<uint64_t, 1024> storage_{};
  std::shared_ptr<TestDeviceOps> ops_ = std::make_shared<TestDeviceOps>();
  std::optional<TestVM> vm_;
  kfd_ioctl_create_queue_args args_{};

  void SetUp() override {
    SimulatedKfdTest::SetUp();
    util::StringDiagnostic diag;
    auto result = create_test_vm(diag.emitter(), CONFIG_PATH, 0, ops_);
    ASSERT_TRUE(result.succeeded()) << diag.message();
    vm_.emplace(std::move(result).value());
    ASSERT_GE(vm_->driver()->open(), 0);
    args_.gpu_id = vm_->driver()->gpu_id();
    args_.queue_type = KFD_IOC_QUEUE_TYPE_COMPUTE_AQL;
    args_.ring_base_address = reinterpret_cast<uint64_t>(storage_.data());
    args_.ring_size = 4096;
    args_.read_pointer_address = reinterpret_cast<uint64_t>(&storage_[512]);
    args_.write_pointer_address = reinterpret_cast<uint64_t>(&storage_[513]);
  }

  int create() { return vm_->driver()->ioctl(AMDKFD_IOC_CREATE_QUEUE, &args_); }
  int destroy(uint32_t id) {
    kfd_ioctl_destroy_queue_args destroy_args{};
    destroy_args.queue_id = id;
    return vm_->driver()->ioctl(AMDKFD_IOC_DESTROY_QUEUE, &destroy_args);
  }
  int update(uint32_t priority) {
    kfd_ioctl_update_queue_args update_args{};
    update_args.queue_id = args_.queue_id;
    update_args.ring_base_address = args_.ring_base_address;
    update_args.ring_size = args_.ring_size;
    update_args.queue_priority = priority;
    return vm_->driver()->ioctl(AMDKFD_IOC_UPDATE_QUEUE, &update_args);
  }
};

TEST_F(KfdBackendTest, TranslatesPlanningFailuresBeforeQueueAdmission) {
  using Status = rocjitsu::kmd::KmdQueuePrepareStatus;
  args_.queue_type = KFD_IOC_QUEUE_TYPE_SDMA;
  storage_[512] = 11;
  storage_[513] = 12;
  for (const auto &[status, expected] :
       {std::pair{Status::Invalid, -EINVAL}, std::pair{Status::Unsupported, -EOPNOTSUPP},
        std::pair{Status::NoDevice, -ENODEV}, std::pair{Status::NoSpace, -ENOSPC},
        std::pair{Status::OutOfMemory, -ENOMEM}, std::pair{Status::Busy, -EBUSY},
        std::pair{Status::Failed, -EIO}}) {
    ops_->status = status;
    EXPECT_EQ(create(), expected);
  }
  EXPECT_EQ(ops_->replacement->attempts, 0u);
  EXPECT_EQ(storage_[512], 11u);
  EXPECT_EQ(storage_[513], 12u);
  ops_->status = Status::Ready;
  ASSERT_EQ(create(), 0);
  EXPECT_EQ(args_.queue_id, 1u);
  EXPECT_EQ(ops_->replacement->last->offset, 0u);
  EXPECT_EQ(destroy(args_.queue_id), 0);
}

TEST_F(KfdBackendTest, RequestedDoorbellsAreExclusiveAndRecycledOnlyAfterClose) {
  auto &offset = ops_->choices.doorbell_offset;
  offset = 1;
  EXPECT_EQ(create(), -EINVAL);
  offset = 8192;
  EXPECT_EQ(create(), -EINVAL);
  offset = 8;
  ops_->replacement->reject = true;
  EXPECT_EQ(create(), -EINVAL);
  ops_->replacement->reject = false;
  ASSERT_EQ(create(), 0);
  const auto first = args_;
  auto owner = ops_->replacement->last;
  EXPECT_EQ(owner->offset, 8u);
  EXPECT_EQ(first.doorbell_offset % 8192, 8u);
  auto proc = vm_->driver()->find_process(vm_->driver()->local_process_id());
  auto *slots = static_cast<uint64_t *>(proc->gpu(0).doorbell_monitor_page);
  slots[1] = 17;
  owner->close = gpu::QueuePrepareCloseStatus::Busy;
  EXPECT_EQ(destroy(first.queue_id), -EAGAIN);
  EXPECT_EQ(owner->stopped, 0u);
  EXPECT_EQ(update(7), 0);
  EXPECT_EQ(create(), -EBUSY);
  EXPECT_EQ(slots[1], 17u);
  offset.reset();
  ASSERT_EQ(create(), 0);
  EXPECT_EQ(ops_->replacement->last->offset, 0u);
  ASSERT_EQ(create(), 0);
  EXPECT_EQ(ops_->replacement->last->offset, 16u);
  owner->close = gpu::QueuePrepareCloseStatus::Ready;
  ASSERT_EQ(destroy(first.queue_id), 0);
  EXPECT_EQ(owner->preemptions, 2u);
  EXPECT_EQ(owner->stopped, 1u);
  ASSERT_EQ(create(), 0);
  EXPECT_EQ(args_.doorbell_offset, first.doorbell_offset);
  EXPECT_EQ(slots[1], UINT64_MAX);
}

TEST_F(KfdBackendTest, ValidatesPlacementAndPriorityAndDeliversLogicalMask) {
  args_.queue_priority = KFD_MAX_QUEUE_PRIORITY + 1;
  EXPECT_EQ(create(), -EINVAL);
  EXPECT_EQ(ops_->attempts, 0u);
  args_.queue_priority = KFD_MAX_QUEUE_PRIORITY;
  ops_->choices.xcc_id = vm_->soc()->num_xcds();
  EXPECT_EQ(create(), -EINVAL);
  ops_->choices.xcc_id = 1;
  args_.queue_type = KFD_IOC_QUEUE_TYPE_COMPUTE;
  EXPECT_EQ(create(), -EINVAL); // Explicit PM4 target remains XCC 0.
  EXPECT_EQ(ops_->format, gpu::QueuePacketFormat::Pm4);
  EXPECT_FALSE(ops_->properties.sdma_engine_selection);
  args_.queue_type = KFD_IOC_QUEUE_TYPE_COMPUTE_AQL;
  ASSERT_EQ(create(), 0);
  auto proc = vm_->driver()->find_process(vm_->driver()->local_process_id());
  EXPECT_EQ(ops_->format, gpu::QueuePacketFormat::Aql);
  EXPECT_FALSE(ops_->properties.sdma_engine_selection);
  EXPECT_EQ(proc->queue_snapshot_map_.at(args_.queue_id).xcc_id, 1u);
  const auto bound = ops_->replacement->last;
  EXPECT_EQ(update(KFD_MAX_QUEUE_PRIORITY + 1), -EINVAL);
  EXPECT_FALSE(bound->priority);
  EXPECT_EQ(update(KFD_MAX_QUEUE_PRIORITY), 0);
  EXPECT_EQ(bound->priority, KFD_MAX_QUEUE_PRIORITY);

  std::vector<uint32_t> mask(33, 0);
  mask[1] = 0xabc;
  mask[31] = 0x80000000;
  kfd_ioctl_set_cu_mask_args selection{};
  selection.queue_id = args_.queue_id;
  selection.num_cu_mask = mask.size() * 32;
  selection.cu_mask_ptr = reinterpret_cast<uint64_t>(mask.data());
  ASSERT_EQ(vm_->driver()->ioctl(AMDKFD_IOC_SET_CU_MASK, &selection), 0);
  mask.pop_back(); // KFD clips to 1024 bits.
  EXPECT_EQ(bound->mask, mask);
}

TEST_F(KfdBackendTest, PreservesSdmaSubtypeAndChecksExplicitEngineBeforeResettingPointers) {
  args_.queue_type = KFD_IOC_QUEUE_TYPE_SDMA_BY_ENG_ID;
  args_.sdma_engine_id = UINT32_MAX;
  EXPECT_EQ(create(), -EINVAL);
  EXPECT_EQ(ops_->attempts, 0u);
  args_.sdma_engine_id = 0;
  args_.queue_type = KFD_IOC_QUEUE_TYPE_SDMA_XGMI;
  EXPECT_EQ(create(), -EINVAL); // Engine 0 is outside this GPU's XGMI pool.
  using Selection = rocjitsu::kmd::SdmaEngineSelection;
  for (const auto &[subtype, selection] :
       {std::pair{KFD_IOC_QUEUE_TYPE_SDMA, Selection::DefaultPool},
        std::pair{KFD_IOC_QUEUE_TYPE_SDMA_XGMI, Selection::XgmiPool},
        std::pair{KFD_IOC_QUEUE_TYPE_SDMA_BY_ENG_ID, Selection::Explicit}}) {
    args_.queue_type = subtype;
    const uint32_t engine = subtype == KFD_IOC_QUEUE_TYPE_SDMA_XGMI ? 2u : 1u;
    ops_->choices.sdma_engine_id = engine;
    if (subtype == KFD_IOC_QUEUE_TYPE_SDMA_BY_ENG_ID) {
      storage_[512] = 11;
      storage_[513] = 12;
      EXPECT_EQ(create(), -EINVAL);
      EXPECT_EQ(storage_[512], 11u);
      EXPECT_EQ(storage_[513], 12u);
      args_.sdma_engine_id = engine;
    }
    ASSERT_EQ(create(), 0);
    EXPECT_EQ(ops_->format, gpu::QueuePacketFormat::Sdma);
    EXPECT_EQ(ops_->properties.sdma_engine_selection, selection);
    EXPECT_EQ(ops_->replacement->last->engine, engine);
    EXPECT_EQ(destroy(args_.queue_id), 0);
  }
}

TEST_F(KfdBackendTest, TerminalErrorRetiresQueueAndProcessCloseForcesBusyBinding) {
  ASSERT_EQ(create(), 0);
  auto first = ops_->replacement->last;
  first->close = gpu::QueuePrepareCloseStatus::Faulted;
  EXPECT_EQ(destroy(args_.queue_id), -EIO);
  EXPECT_EQ(first->stopped, 1u);
  EXPECT_EQ(destroy(args_.queue_id), -EINVAL);
  ASSERT_EQ(create(), 0);
  auto second = ops_->replacement->last;
  EXPECT_EQ(second->offset, first->offset);
  second->close = gpu::QueuePrepareCloseStatus::Busy;
  EXPECT_EQ(vm_->driver()->close(), 0);
  EXPECT_EQ(second->preemptions, 0u);
  EXPECT_EQ(second->stopped, 1u);
}

} // namespace
