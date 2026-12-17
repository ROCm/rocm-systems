// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#include "kfd_ioctl_test_util.h"

#include "compute_unit_test_util.h"
#include "embedded_schema.h"
#include "legacy_gpu_memory_fixture.h"
#include "rocjitsu/code/builders/instruction_builder.h"
#include "rocjitsu/code/kernel_descriptor_abi.h"
#include "rocjitsu/config/config_loader.h"
#include "rocjitsu/isa/arch/amdgpu/generated/rdna4/builders.h"
#include "rocjitsu/isa/arch/amdgpu/generated/rdna4/opcodes.h"
#include "rocjitsu/isa/arch/amdgpu/shared/scalar_operand_selectors.h"
#include "rocjitsu/isa/isa_family.h"
#include "rocjitsu/kmd/linux/amdgpu_properties.h"
#include "rocjitsu/kmd/linux/cwsr.h"
#include "rocjitsu/kmd/linux/kfd_ioctl_utils.h"
#include "rocjitsu/kmd/linux/kfd_topology.h"
#include "rocjitsu/kmd/linux/libc_passthrough.h"
#include "rocjitsu/kmd/linux/memory_backing.h"
#include "rocjitsu/kmd/linux/simulated_kfd.h"
#include "rocjitsu/vm/amdgpu/command_processor.h"
#include "rocjitsu/vm/amdgpu/cu/compute_unit.h"
#include "rocjitsu/vm/amdgpu/cu/hwreg.h"
#include "rocjitsu/vm/amdgpu/interrupt_sink.h"
#include "rocjitsu/vm/amdgpu/iod.h"
#include "rocjitsu/vm/amdgpu/l2_cache.h"
#include "rocjitsu/vm/amdgpu/memory_side_cache.h"
#include "rocjitsu/vm/amdgpu/xcd.h"
#include "rocjitsu/vm/virtual_machine.h"
#include "scoped_temp.h"
#include "simdojo/sim/simulation.h"
#include "util/diagnostic.h"
#include "util/unique_handle.h"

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
#include <barrier>
#include <cerrno>
#include <chrono>
#include <csignal>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <filesystem>
#include <fstream>
#include <functional>
#include <future>
#include <iterator>
#include <limits>
#include <memory>
#include <mutex>
#include <optional>
#include <ostream>
#include <poll.h>
#include <shared_mutex>
#include <span>
#include <string>
#include <string_view>
#include <sys/mman.h>
#include <sys/resource.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/syscall.h>
#include <sys/wait.h>
#include <thread>
#include <tuple>
#include <unistd.h>
#include <utility>
#include <vector>

namespace rocjitsu::kfd_test {

// Token backings are socket descriptors, so pread cannot inspect their RAM.
// Read through an independent shared mapping in the token CTest variant.
ssize_t read_backing_bytes(int fd, void *buffer, size_t size, off_t offset) {
  if (!rocjitsu::is_memory_backing_token(fd)) {
    return ::pread(fd, buffer, size, offset);
  }
  if (size == 0) {
    return 0;
  }
  const long page_size = sysconf(_SC_PAGESIZE);
  if (page_size <= 0 || offset < 0 ||
      size > static_cast<size_t>(std::numeric_limits<ssize_t>::max())) {
    errno = EINVAL;
    return -1;
  }
  const off_t page_offset = offset / page_size * page_size;
  const size_t within_page = static_cast<size_t>(offset - page_offset);
  if (size > std::numeric_limits<size_t>::max() - within_page) {
    errno = EINVAL;
    return -1;
  }
  const size_t mapping_size = within_page + size;
  void *mapping =
      rocjitsu::map_memory_backing(nullptr, mapping_size, PROT_READ, MAP_SHARED, fd, page_offset);
  if (mapping == MAP_FAILED) {
    return -1;
  }
  std::memcpy(buffer, static_cast<const uint8_t *>(mapping) + within_page, size);
  if (::munmap(mapping, mapping_size) != 0) {
    return -1;
  }
  return static_cast<ssize_t>(size);
}

int wait_for_child_with_timeout(pid_t child, std::chrono::milliseconds timeout) {
  int status = 0;
  const auto deadline = std::chrono::steady_clock::now() + timeout;
  while (std::chrono::steady_clock::now() < deadline) {
    pid_t waited = -1;
    do {
      waited = ::waitpid(child, &status, WNOHANG);
    } while (waited < 0 && errno == EINTR);
    if (waited == child) {
      if (WIFEXITED(status)) {
        return WEXITSTATUS(status);
      }
      return WIFSIGNALED(status) ? 128 + WTERMSIG(status) : -EIO;
    }
    if (waited < 0) {
      return -errno;
    }
    static_cast<void>(::poll(nullptr, 0, 10));
  }

  static_cast<void>(::kill(child, SIGKILL));
  pid_t waited = -1;
  do {
    waited = ::waitpid(child, &status, WNOHANG);
  } while (waited < 0 && errno == EINTR);
  return -ETIMEDOUT;
}

uint32_t query_gb_addr_config(const std::string &config_path, uint32_t gpu_id) {
  util::StringDiagnostic loaded_diagnostic;
  auto loaded_result = rocjitsu::config::load_config(config_path.c_str(), rocjitsu::kEmbeddedSchema,
                                                     loaded_diagnostic.emitter());
  if (loaded_result.failed()) {
    ADD_FAILURE() << loaded_diagnostic.message();
    return 0;
  }
  auto loaded = std::move(loaded_result).value();
  auto root = loaded.take_root();
  auto *soc = dynamic_cast<rocjitsu::SoC *>(root.get());
  if (!soc) {
    return 0;
  }
  auto num_xcds = soc->num_xcds();

  // These tests drive the engine directly and inspect single-partition state, so
  // pin one worker instead of taking the config's default of one partition per
  // XCD.
  loaded.engine_config.num_threads = 1;
  loaded.engine_config.max_ticks = 0;
  loaded.engine_config.await_primaries = true;
  simdojo::SimulationEngine engine(loaded.engine_config);

  auto soc_root = std::unique_ptr<rocjitsu::SoC>(static_cast<rocjitsu::SoC *>(root.release()));
  auto vm = std::make_unique<rocjitsu::VirtualMachine>(std::move(soc_root));
  auto *driver = vm->driver();

  engine.topology().set_root(std::move(vm));
  if (loaded.wire_links(engine.topology(), loaded_diagnostic.emitter()).failed()) {
    ADD_FAILURE() << loaded_diagnostic.message();
    return 0;
  }
  soc->wire_backing(engine.topology());
  if (engine.create(loaded_diagnostic.emitter()).failed()) {
    ADD_FAILURE() << loaded_diagnostic.message();
    return 0;
  }
  engine.register_as_primary();

  driver->setup_topology(loaded.device, num_xcds);
  int fd = driver->open();
  if (fd < 0) {
    return 0;
  }

  kfd_ioctl_get_tile_config_args args{};
  args.gpu_id = gpu_id;
  int rc = driver->ioctl(AMDKFD_IOC_GET_TILE_CONFIG, &args);
  driver->close();
  return rc == 0 ? args.gb_addr_config : 0;
}

std::unique_ptr<rocjitsu::SoC> load_standalone_soc(const std::string &config_path) {
  util::StringDiagnostic loaded_diagnostic;
  auto loaded_result = rocjitsu::config::load_config(config_path.c_str(), rocjitsu::kEmbeddedSchema,
                                                     loaded_diagnostic.emitter());
  if (loaded_result.failed()) {
    ADD_FAILURE() << loaded_diagnostic.message();
    return nullptr;
  }
  auto loaded = std::move(loaded_result).value();
  auto root = loaded.take_root();
  auto *soc = dynamic_cast<rocjitsu::SoC *>(root.get());
  if (!soc) {
    return nullptr;
  }
  root.release();
  return std::unique_ptr<rocjitsu::SoC>(soc);
}

TEST(CommandProcessorTest, QueueExceptionWithoutVmFails) {
  rocjitsu::amdgpu::CommandProcessor cp("cp");
  const uint64_t status = KFD_EC_MASK(EC_QUEUE_WAVE_ABORT);
  EXPECT_FALSE(cp.publish_queue_exception(1, 2, status));
  EXPECT_FALSE(cp.signal_queue_exception(1, 2, status));
}

TEST(CommandProcessorTest, ConcurrentFanoutUpdatesAcrossOppositeQueueOwnersComplete) {
  const pid_t child = fork();
  ASSERT_GE(child, 0);
  if (child == 0) {
    alarm(10);
    using namespace rocjitsu::amdgpu;
    rocjitsu::test::LegacyGpuMemoryFixture memory("memory");
    LegacyPageTable first_table, second_table;
    util::DistributedSharedMutex first_mutex, second_mutex;
    memory.register_process(1, &first_table, &first_mutex);
    memory.register_process(2, &second_table, &second_mutex);
    CommandProcessor first("first"), second("second");
    first.set_gpu_vm(&memory.gpu_vm());
    second.set_gpu_vm(&memory.gpu_vm());
    first.set_xcd_topology(0, {&first, &second});
    second.set_xcd_topology(1, {&first, &second});
    ComputeQueueConfig config{};
    config.address_space = *memory.gpu_vm().find_vmid(1);
    config.read_ptr_va = 0x3000;
    config.write_ptr_va = 0x3008;
    config.doorbell_mode = QueueDoorbellMode::VmPolled;
    config.doorbell_va = 0x3010;
    config.process_id = 1;
    config.queue_id = 1;
    config.ring_base_va = 0x1000;
    config.ring_size = 4096;
    config.xcd_fanout = true;
    const auto first_id = first.register_queue(config);
    config.address_space = *memory.gpu_vm().find_vmid(2);
    config.process_id = 2;
    config.queue_id = 2;
    config.ring_base_va = 0x2000;
    const auto second_id = second.register_queue(config);
    if (!first_id || !second_id) {
      _exit(2);
    }
    std::barrier gate(2);
    std::atomic<bool> failed{false};
    auto update = [&](CommandProcessor &cp, uint64_t id, uint64_t ring) {
      for (unsigned i = 0; i < 10000; ++i) {
        gate.arrive_and_wait();
        const auto status =
            cp.reconfigure_queue_registration(id, {.ring_base_address = ring,
                                                   .ring_size_bytes = 4096,
                                                   .scheduling_percentage = (i & 1) ? 100u : 0u});
        if (status != QueueReconfigureStatus::Applied &&
            status != QueueReconfigureStatus::Disabled) {
          failed = true;
        }
      }
    };
    std::thread a(update, std::ref(first), first_id, 0x1000);
    std::thread b(update, std::ref(second), second_id, 0x2000);
    a.join();
    b.join();
    _exit(failed ? 1 : 0);
  }
  int status = 0;
  ASSERT_EQ(waitpid(child, &status, 0), child);
  ASSERT_TRUE(WIFEXITED(status)) << "fanout updates timed out or terminated: " << status;
  EXPECT_EQ(WEXITSTATUS(status), 0);
}

TEST(InterruptSinkTest, RoutesAndRevokesFrontendsIndependently) {
  std::vector<std::pair<uint32_t, uint32_t>> first_calls;
  std::vector<std::pair<uint32_t, uint32_t>> second_calls;

  rocjitsu::amdgpu::InterruptSubscription first([&](uint32_t process_id, uint32_t event_id) {
    first_calls.emplace_back(process_id, event_id);
  });
  rocjitsu::amdgpu::InterruptSubscription second([&](uint32_t process_id, uint32_t event_id) {
    second_calls.emplace_back(process_id, event_id);
  });
  const auto first_sink = first.sink();
  const auto second_sink = second.sink();

  first_sink.deliver(17, 23);
  EXPECT_EQ(first_calls, (std::vector<std::pair<uint32_t, uint32_t>>{{17, 23}}));
  EXPECT_TRUE(second_calls.empty());

  second_sink.deliver(17, 23);
  EXPECT_EQ(second_calls, first_calls);

  first.reset();
  first_sink.deliver(31, 47);
  second_sink.deliver(31, 47);
  EXPECT_EQ(first_calls.size(), 1u);
  EXPECT_EQ(second_calls, (std::vector<std::pair<uint32_t, uint32_t>>{{17, 23}, {31, 47}}));
}

TEST(InterruptSinkTest, ResetDrainsAnInFlightCallback) {
  std::promise<void> callback_entered;
  std::promise<void> release_callback;
  std::shared_future<void> release = release_callback.get_future().share();
  rocjitsu::amdgpu::InterruptSubscription subscription([&](uint32_t, uint32_t) {
    callback_entered.set_value();
    release.wait();
  });
  const auto sink = subscription.sink();

  std::jthread delivery([&] { sink.deliver(1, 2); });
  ASSERT_EQ(callback_entered.get_future().wait_for(std::chrono::seconds(1)),
            std::future_status::ready);

  std::future<void> reset = std::async(std::launch::async, [&] { subscription.reset(); });
  EXPECT_EQ(reset.wait_for(std::chrono::milliseconds(10)), std::future_status::timeout);
  release_callback.set_value();
  EXPECT_EQ(reset.wait_for(std::chrono::seconds(1)), std::future_status::ready);
  delivery.join();
}

TEST(InterruptSinkTest, IdleNotificationsAreSeparateAndRevocable) {
  uint32_t event_calls = 0;
  uint32_t idle_calls = 0;
  rocjitsu::amdgpu::InterruptSubscription subscription;
  subscription = rocjitsu::amdgpu::InterruptSubscription(
      [&](uint32_t process_id, uint32_t event_id) {
        EXPECT_EQ(process_id, 7u);
        EXPECT_EQ(event_id, 0u);
        ++event_calls;
      },
      {},
      [&](uint32_t process_id) {
        EXPECT_EQ(process_id, 7u);
        ++idle_calls;
        subscription.reset();
      });
  const auto sink = subscription.sink();
  sink.deliver(7, 0);
  EXPECT_EQ(event_calls, 1u);
  EXPECT_EQ(idle_calls, 0u);
  sink.notify_idle(7);
  EXPECT_EQ(idle_calls, 1u);
  EXPECT_FALSE(subscription);
  sink.deliver(7, 0);
  sink.notify_idle(7);
  EXPECT_EQ(event_calls, 1u);
  EXPECT_EQ(idle_calls, 1u);
}

TEST(InterruptSinkTest, SelfResetDoesNotDeadlockAndRevokesHeldSink) {
  rocjitsu::amdgpu::InterruptSubscription subscription;
  std::atomic<uint32_t> calls{0};
  subscription = rocjitsu::amdgpu::InterruptSubscription([&](uint32_t, uint32_t) {
    calls.fetch_add(1, std::memory_order_relaxed);
    subscription.reset();
  });
  const auto sink = subscription.sink();

  sink.deliver(1, 2);
  EXPECT_EQ(calls.load(std::memory_order_relaxed), 1u);
  EXPECT_FALSE(subscription);
  sink.deliver(1, 2);
  EXPECT_EQ(calls.load(std::memory_order_relaxed), 1u);
}

TEST(InterruptSinkTest, QueueHeldSinkIsSafeAfterOwnerReset) {
  uint32_t calls = 0;
  rocjitsu::amdgpu::InterruptSubscription subscription([&](uint32_t, uint32_t) { ++calls; });
  const auto queue_sink = subscription.sink();
  subscription.reset();
  EXPECT_FALSE(subscription);
  queue_sink.deliver(1, 2);
  EXPECT_EQ(calls, 0u);
}

TEST(InterruptSinkTest, FrontendResetRevokesAProcessFaultRoute) {
  uint32_t calls = 0;
  rocjitsu::amdgpu::InterruptSubscription frontend(
      {}, [&](uint32_t, uint64_t, rocjitsu::amdgpu::VmAccessKind) { ++calls; });
  const auto frontend_sink = frontend.sink();
  rocjitsu::amdgpu::InterruptSubscription process(
      {}, [frontend_sink](uint32_t process_id, uint64_t address,
                          rocjitsu::amdgpu::VmAccessKind access) {
        frontend_sink.report_vm_fault(process_id, address, access);
      });
  const auto process_sink = process.sink();

  process_sink.report_vm_fault(7, 0x4000, rocjitsu::amdgpu::VmAccessKind::Write);
  EXPECT_EQ(calls, 1u);
  frontend.reset();
  process_sink.report_vm_fault(7, 0x4000, rocjitsu::amdgpu::VmAccessKind::Write);
  EXPECT_EQ(calls, 1u);
}

TEST(KfdProcessGrantIndexTest, LooksUpDisjointRetiredRanges) {
  rocjitsu::KfdProcess process(123);
  constexpr uint64_t kRetiredBase = 0x10000000;
  constexpr uint64_t kRetiredStride = 0x2000;
  constexpr uint64_t kRetiredCount = 4096;
  for (uint64_t index = 0; index < kRetiredCount; ++index) {
    process.retire_gpu_range_locked(kRetiredBase + index * kRetiredStride, 0x1000);
  }
  process.publish_gpu_grants_locked();

  uint64_t permitted = 0;
  for (uint32_t attempt = 0; attempt < 10000; ++attempt) {
    permitted += process.gpu_access_grant(42, 0x30000000, sizeof(uint32_t)).allowed;
  }
  EXPECT_EQ(permitted, 10000u);
  EXPECT_FALSE(process.gpu_access_grant(42, kRetiredBase + 0x4000, sizeof(uint32_t)).allowed);
}

TEST(KfdProcessGrantIndexTest, FindsLongOverlapsAndCoalescesOnlyRetiredRanges) {
  rocjitsu::KfdProcess process(123);
  rocjitsu::KfdProcess::GpuAllocation long_range{};
  long_range.gpu_va = 0x10000;
  long_range.size = 0x10000;
  long_range.admission_generations[42] = 7;
  process.allocations_[1] = long_range;

  rocjitsu::KfdProcess::GpuAllocation short_range{};
  short_range.gpu_va = 0x14000;
  short_range.size = 0x1000;
  short_range.admission_generations[42] = 8;
  process.allocations_[2] = short_range;

  process.retire_gpu_range_locked(0x30000, 0x1000);
  process.retire_gpu_range_locked(0x31000, 0x1000);
  process.retire_gpu_range_locked(0x30800, 0x1000);
  ASSERT_EQ(process.retired_gpu_ranges_.size(), 1u);
  EXPECT_EQ(process.retired_gpu_ranges_[0].size, 0x2000u);
  process.publish_gpu_grants_locked();

  const auto long_tail = process.gpu_access_grant(42, 0x19000, sizeof(uint32_t));
  EXPECT_TRUE(long_tail.allowed);
  EXPECT_EQ(long_tail.generation, 7u);
  EXPECT_FALSE(process.gpu_access_grant(42, 0x14800, sizeof(uint32_t)).allowed);
  EXPECT_FALSE(process.gpu_access_grant(42, 0x30000, sizeof(uint32_t)).allowed);

  process.claim_gpu_range_locked(0x30800, 0x800);
  ASSERT_EQ(process.retired_gpu_ranges_.size(), 2u);
  process.publish_gpu_grants_locked();
  EXPECT_TRUE(process.gpu_access_grant(42, 0x30800, sizeof(uint32_t)).allowed);
  EXPECT_FALSE(process.gpu_access_grant(42, 0x31000, sizeof(uint32_t)).allowed);
}

TEST(KfdProcessGrantIndexTest, PreservesOtherGpuSvmGrantsAcrossRetireAndPartialClaim) {
  rocjitsu::KfdProcess process(123);
  constexpr uint64_t kBase = 0x30000;
  process.retire_gpu_range_locked(kBase, 0x2000);
  process.set_retired_gpu_access_locked(kBase, 0x1000, 42, true);
  process.set_retired_gpu_access_locked(kBase + 0x800, 0x1000, 43, true);
  process.publish_gpu_grants_locked();
  EXPECT_TRUE(process.gpu_access_grant(42, kBase, 1).allowed);
  EXPECT_FALSE(process.gpu_access_grant(43, kBase, 1).allowed);
  EXPECT_TRUE(process.gpu_access_grant(43, kBase + 0x1000, 1).allowed);

  process.retire_gpu_range_locked(kBase + 0x2000, 0x1000);
  process.publish_gpu_grants_locked();
  EXPECT_TRUE(process.gpu_access_grant(42, kBase, 1).allowed);
  EXPECT_TRUE(process.gpu_access_grant(43, kBase + 0x1000, 1).allowed);
  EXPECT_FALSE(process.gpu_access_grant(42, kBase + 0x2000, 1).allowed);

  process.claim_gpu_range_locked(kBase + 0x800, 0x800);
  process.publish_gpu_grants_locked();
  EXPECT_TRUE(process.gpu_access_grant(42, kBase, 1).allowed);
  EXPECT_TRUE(process.gpu_access_grant(43, kBase + 0x1000, 1).allowed);
  EXPECT_FALSE(process.gpu_access_grant(42, kBase + 0x1000, 1).allowed);

  process.retire_gpu_range_locked(kBase + 0x1000, 0x1000);
  process.publish_gpu_grants_locked();
  EXPECT_TRUE(process.gpu_access_grant(42, kBase, 1).allowed);
  EXPECT_FALSE(process.gpu_access_grant(43, kBase + 0x1000, 1).allowed);
}

TEST(KfdProcessGrantIndexTest, ScopesLiveSvmDenialsByGpuAndClearsClaimedBytes) {
  rocjitsu::KfdProcess process(123);
  constexpr uint64_t kBase = 0x30000;
  process.set_svm_gpu_access_locked(kBase, 0x3000, 42,
                                    rocjitsu::KfdProcess::SvmAccessMode::NoAccess);
  process.set_svm_gpu_access_locked(kBase + 0x1000, 0x1000, 43,
                                    rocjitsu::KfdProcess::SvmAccessMode::NoAccess);
  process.publish_gpu_grants_locked();
  EXPECT_FALSE(process.gpu_access_grant(42, kBase, 1).allowed);
  EXPECT_FALSE(process.gpu_access_grant(42, kBase + 0x2fff, 1).allowed);
  EXPECT_FALSE(process.gpu_access_grant(43, kBase + 0x1000, 1).allowed);
  EXPECT_TRUE(process.gpu_access_grant(43, kBase, 1).allowed);
  EXPECT_TRUE(process.gpu_access_grant(44, kBase + 0x1000, 1).allowed);

  process.set_svm_gpu_access_locked(kBase + 0x800, 0x1800, 42,
                                    rocjitsu::KfdProcess::SvmAccessMode::Access);
  process.publish_gpu_grants_locked();
  EXPECT_FALSE(process.gpu_access_grant(42, kBase + 0x7ff, 2).allowed);
  EXPECT_TRUE(process.gpu_access_grant(42, kBase + 0x800, 1).allowed);
  EXPECT_FALSE(process.gpu_access_grant(42, kBase + 0x2000, 1).allowed);
  EXPECT_FALSE(process.gpu_access_grant(43, kBase + 0x1000, 1).allowed);

  process.claim_gpu_range_locked(kBase + 0x1000, 0x2000);
  process.publish_gpu_grants_locked();
  EXPECT_FALSE(process.gpu_access_grant(42, kBase, 1).allowed);
  EXPECT_TRUE(process.gpu_access_grant(42, kBase + 0x2000, 1).allowed);
  EXPECT_TRUE(process.gpu_access_grant(43, kBase + 0x1000, 1).allowed);
}

TEST(KfdProcessGrantIndexTest, RestoredSvmAccessRenewsOnlyTheBypassedSpan) {
  using Mode = rocjitsu::KfdProcess::SvmAccessMode;
  constexpr uint64_t kBase = 0x30000;
  constexpr uint64_t kPage = 4096;
  constexpr uint32_t kGpu = 42;
  rocjitsu::KfdProcess process(123);
  process.set_svm_gpu_access_locked(kBase, 3 * kPage, kGpu, Mode::AccessInPlace);
  process.set_svm_gpu_access_locked(kBase, 3 * kPage, kGpu, Mode::Access);
  process.publish_gpu_grants_locked();
  const auto original = process.gpu_access_grant(kGpu, kBase, 3 * kPage);
  ASSERT_TRUE(original.allowed && original.cacheable);
  ASSERT_NE(original.generation, 0u);

  // Restore the whole buffer after bypassing just the middle page. The
  // outer pages can still have dirty lines under the original generation.
  process.set_svm_gpu_access_locked(kBase + kPage, kPage, kGpu, Mode::AccessInPlace);
  process.set_svm_gpu_access_locked(kBase, 3 * kPage, kGpu, Mode::Access);
  process.publish_gpu_grants_locked();
  for (uint64_t page = 0; page < 3; ++page) {
    const uint64_t start = kBase + page * kPage;
    std::pair<uint64_t, uint64_t> bounds{};
    const auto grant = process.gpu_access_grant_bounds(kGpu, start + 1, 1, bounds);
    ASSERT_TRUE(grant.allowed && grant.cacheable);
    EXPECT_EQ(bounds, std::make_pair(start, start + kPage));
    if (page == 1) {
      EXPECT_NE(grant.generation, 0u);
      EXPECT_NE(grant.generation, original.generation);
    } else {
      EXPECT_EQ(grant.generation, original.generation);
    }
  }
  const auto crossing = process.gpu_access_grant(kGpu, kBase + kPage - 1, 2);
  EXPECT_TRUE(crossing.allowed);
  EXPECT_FALSE(crossing.cacheable);
  const auto other = process.gpu_access_grant(kGpu + 1, kBase, 3 * kPage);
  EXPECT_TRUE(other.allowed && other.cacheable);
  EXPECT_EQ(other.generation, 0u);
}

TEST(KfdProcessGrantIndexTest, CopiesVramOwnershipWithoutRetainingBackingForLocalAccess) {
  constexpr uint32_t kRequester = 101;
  constexpr uint32_t kOwner = 202;
  rocjitsu::KfdProcess process(123);
  rocjitsu::KfdProcess::GpuAllocation vram{};
  vram.gpu_va = 0x20000;
  vram.size = 0x1000;
  vram.flags = KFD_IOC_ALLOC_MEM_FLAGS_VRAM;
  vram.domain = rocjitsu::KfdProcess::GpuGrantDomain::Vram;
  vram.gpu_id = kOwner;
  vram.admission_generations[kRequester] = 7;
  vram.admission_generations[kOwner] = 8;
  process.allocations_[1] = vram;
  process.publish_gpu_grants_locked();

  const auto requester = process.gpu_access_grant(kRequester, vram.gpu_va + 16, 8);
  EXPECT_TRUE(requester.allowed);
  EXPECT_TRUE(requester.peer_candidate);
  EXPECT_TRUE(requester.first_peer_candidate);
  EXPECT_EQ(requester.domain, rocjitsu::KfdProcess::GpuGrantDomain::Vram);
  EXPECT_EQ(requester.owner_gpu_id, kOwner);
  EXPECT_EQ(requester.first_extent_bytes, 8u);
  EXPECT_FALSE(process.gpu_peer_backing_grant(kRequester, vram.gpu_va + 16, 8).backing);

  const auto owner = process.gpu_access_grant(kOwner, vram.gpu_va + 16, 8);
  EXPECT_TRUE(owner.allowed);
  EXPECT_FALSE(owner.peer_candidate);
  EXPECT_EQ(owner.owner_gpu_id, kOwner);

  process.allocations_[1].admission_generations.erase(kRequester);
  process.publish_gpu_grants_locked();
  const auto denied = process.gpu_access_grant(kRequester, vram.gpu_va + 16, 8);
  EXPECT_FALSE(denied.allowed);
  EXPECT_TRUE(denied.first_peer_candidate);
}

TEST(KfdProcessGrantIndexTest, ConcurrentReadersObservePublicationAndRevocation) {
  using rocjitsu::KfdProcess;
  constexpr uint32_t kGpuId = 42;
  constexpr uint64_t kVa = 0x20000;
  constexpr size_t kBytes = 0x1000;
  constexpr size_t kReaderCount = 4;
  constexpr uint64_t kPublications = 200;
  KfdProcess process(123);
  KfdProcess::GpuAllocation allocation{};
  allocation.gpu_va = kVa;
  allocation.size = kBytes;
  allocation.gpu_id = kGpuId;
  allocation.domain = KfdProcess::GpuGrantDomain::Vram;
  allocation.local_backing_owner =
      std::make_shared<KfdProcess::GpuBacking>(allocation.size, kGpuId, false);
  allocation.admission_generations[kGpuId] = 1;
  process.allocations_[1] = std::move(allocation);
  process.publish_gpu_grants_locked();
  const std::shared_ptr<const KfdProcess::GpuAliasSnapshot> retained =
      process.gpu_local_alias_snapshot();
  ASSERT_EQ(retained->size(), 1u);
  const KfdProcess::GpuAliasRecord original_alias = retained->front();

  std::barrier start(static_cast<std::ptrdiff_t>(kReaderCount + 1));
  std::atomic<bool> revoked{false};
  std::vector<std::jthread> readers;
  for (size_t reader = 0; reader < kReaderCount; ++reader) {
    readers.emplace_back([&] {
      start.arrive_and_wait();
      do {
        const KfdProcess::GpuGrantDecision grant = process.gpu_access_grant(kGpuId, kVa, 4);
        if (grant.allowed) {
          EXPECT_EQ(grant.domain, KfdProcess::GpuGrantDomain::Vram);
          EXPECT_EQ(grant.owner_gpu_id, kGpuId);
          EXPECT_GE(grant.generation, 1u);
          EXPECT_LE(grant.generation, kPublications);
        }
        const KfdProcess::GpuAliasSnapshots snapshots = process.gpu_alias_snapshots();
        EXPECT_TRUE(snapshots.canonical->empty());
        for (const KfdProcess::GpuAliasRecord &alias : *snapshots.local) {
          EXPECT_EQ(alias.gpu_va, kVa);
          EXPECT_EQ(alias.backing_id, original_alias.backing_id);
          EXPECT_GE(alias.admission_generation, 1u);
          EXPECT_LE(alias.admission_generation, kPublications);
          // Publication can revoke this alias while its snapshot stays alive.
          (void)process.gpu_alias_grant_current(alias);
        }
      } while (!revoked.load(std::memory_order_acquire));
      EXPECT_FALSE(process.gpu_access_grant(kGpuId, kVa, 4).allowed);
      EXPECT_TRUE(process.gpu_access_grant(kGpuId, kVa + 0x2000, 4).allowed);
      EXPECT_TRUE(process.gpu_local_alias_snapshot()->empty());
      EXPECT_FALSE(process.gpu_alias_grant_current(original_alias));
    });
  }
  start.arrive_and_wait();
  for (uint64_t generation = 2; generation <= kPublications; ++generation) {
    std::lock_guard lock(process.alloc_mutex_);
    process.allocations_[1].admission_generations[kGpuId] = generation;
    process.publish_gpu_grants_locked();
  }
  {
    std::lock_guard lock(process.alloc_mutex_);
    process.allocations_.clear();
    process.retire_gpu_range_locked(kVa, kBytes);
    process.publish_gpu_grants_locked();
  }
  revoked.store(true, std::memory_order_release);
  readers.clear();
  EXPECT_EQ(retained->front().admission_generation, 1u);
  EXPECT_EQ(retained->front().backing_id, original_alias.backing_id);
}

TEST(KfdProcessGrantIndexTest, AliasSnapshotDistinguishesReusedProcessIdentity) {
  constexpr size_t kBytes = 4096;
  constexpr uint32_t kProcessId = 123;
  constexpr uint32_t kOwner = 202;
  constexpr uint64_t kVa = 0x20000;
  rocjitsu::libc_passthrough().resolve();
  int memfd = static_cast<int>(
      syscall(SYS_memfd_create, "kfd_alias_identity", MFD_CLOEXEC | MFD_ALLOW_SEALING));
  ASSERT_GE(memfd, 0);
  ASSERT_EQ(ftruncate(memfd, kBytes), 0);
  ASSERT_EQ(fcntl(memfd, F_ADD_SEALS, F_SEAL_SHRINK), 0);
  const auto backing = rocjitsu::KfdProcess::GpuBacking::create_memfd_alias(memfd, kBytes, kOwner);
  ASSERT_TRUE(backing);
  ASSERT_EQ(rocjitsu::libc_passthrough().close(memfd), 0);

  const auto snapshot_for = [&] {
    rocjitsu::KfdProcess process(kProcessId);
    rocjitsu::KfdProcess::GpuAllocation allocation{};
    allocation.gpu_va = kVa;
    allocation.size = kBytes;
    allocation.domain = rocjitsu::KfdProcess::GpuGrantDomain::Vram;
    allocation.gpu_id = kOwner;
    allocation.backing_owner = backing;
    allocation.admission_generations[kOwner] = 7;
    process.allocations_[1] = std::move(allocation);
    process.publish_gpu_grants_locked();
    return process.gpu_canonical_alias_snapshot();
  };
  const auto first = snapshot_for();
  const auto reused = snapshot_for();
  ASSERT_EQ(first->size(), 1u);
  ASSERT_EQ(reused->size(), 1u);
  EXPECT_EQ(first->front().process_id, kProcessId);
  EXPECT_EQ(reused->front().process_id, kProcessId);
  EXPECT_EQ(first->front().admission_generation, 7u);
  EXPECT_EQ(reused->front().admission_generation, 7u);
  EXPECT_EQ(first->front().backing_id, backing->backing_id());
  EXPECT_EQ(reused->front().backing_id, backing->backing_id());
  EXPECT_NE(first->front().process_incarnation, reused->front().process_incarnation);
}

TEST(GpuAliasIngressGateTest, MultiAliasAdmissionClosesAndDrainsOnOwnerContinuation) {
  auto gate = std::make_shared<rocjitsu::GpuAliasIngressGate>();
  const rocjitsu::GpuAliasIngressGate::Key first{1, 101, 0x1000, 7, 11};
  const rocjitsu::GpuAliasIngressGate::Key second{1, 202, 0x2000, 7, 12};
  const rocjitsu::GpuAliasIngressGate::Key idle{1, 303, 0x3000, 7, 13};
  const std::array keys{first, second};
  auto held = gate->try_acquire(keys);
  ASSERT_TRUE(held);
  ASSERT_TRUE(*held);
  std::vector<std::function<int()>> owner_queue;
  const auto post = [&](std::function<int()> continuation) {
    owner_queue.push_back(std::move(continuation));
    return true;
  };
  uint32_t drained = 0;
  ASSERT_TRUE(gate->close_batch(keys, post, [&] {
    ++drained;
    return 0;
  }));
  EXPECT_TRUE(gate->closed(first));
  EXPECT_FALSE(gate->discard_failed(first));
  EXPECT_FALSE(gate->try_acquire(keys));
  EXPECT_TRUE(owner_queue.empty());
  held->reset();
  ASSERT_EQ(owner_queue.size(), 1u);
  EXPECT_EQ(drained, 0u);
  EXPECT_FALSE(gate->reopen(first));
  EXPECT_FALSE(gate->reopen(second));
  for (auto &continuation : owner_queue) {
    continuation();
  }
  owner_queue.clear();
  EXPECT_EQ(drained, 1u);
  ASSERT_TRUE(gate->reopen_batch(keys));
  EXPECT_FALSE(gate->closed(first));
  EXPECT_TRUE(gate->try_acquire(keys));
  EXPECT_EQ(gate->tracked_generation_count(), 0u);

  for (uint64_t generation = 100; generation < 300; ++generation) {
    auto churn = first;
    churn.admission_generation = generation;
    const std::array one{churn};
    auto permit = gate->try_acquire(one);
    ASSERT_TRUE(permit);
    permit->reset();
  }
  EXPECT_EQ(gate->tracked_generation_count(), 0u);

  ASSERT_TRUE(gate->close(idle, post, [&] {
    ++drained;
    return 0;
  }));
  ASSERT_EQ(owner_queue.size(), 1u);
  EXPECT_FALSE(gate->reopen(idle));
  owner_queue.back()();
  owner_queue.clear();
  EXPECT_EQ(drained, 2u);
  EXPECT_TRUE(gate->reopen(idle));

  const rocjitsu::GpuAliasIngressGate::Key failed{1, 404, 0x4000, 7, 14};
  ASSERT_TRUE(gate->close(failed, post, [] { return -EIO; }));
  ASSERT_EQ(owner_queue.size(), 1u);
  EXPECT_FALSE(gate->retry_closed(failed, post, [&] {
    ++drained;
    return 0;
  }));
  EXPECT_FALSE(gate->discard_failed(failed));
  EXPECT_EQ(owner_queue.back()(), -EIO);
  EXPECT_FALSE(gate->reopen(failed));
  EXPECT_EQ(gate->tracked_generation_count(), 1u);
  owner_queue.clear();
  ASSERT_TRUE(gate->retry_closed(failed, post, [&] {
    ++drained;
    return 0;
  }));
  EXPECT_FALSE(gate->retry_closed(failed, post, [&] {
    ++drained;
    return 0;
  }));
  EXPECT_FALSE(gate->discard_failed(failed));
  ASSERT_EQ(owner_queue.size(), 1u);
  owner_queue.back()();
  owner_queue.clear();
  EXPECT_EQ(drained, 3u);
  EXPECT_TRUE(gate->reopen(failed));
  EXPECT_EQ(gate->tracked_generation_count(), 0u);

  const rocjitsu::GpuAliasIngressGate::Key abandoned{1, 505, 0x5000, 7, 15};
  ASSERT_TRUE(gate->close(abandoned, post, [] { return -EIO; }));
  ASSERT_EQ(owner_queue.size(), 1u);
  EXPECT_EQ(owner_queue.back()(), -EIO);
  owner_queue.clear();
  EXPECT_TRUE(gate->closed(abandoned));
  EXPECT_TRUE(gate->discard_failed(abandoned));
  EXPECT_FALSE(gate->discard_failed(abandoned));
  EXPECT_FALSE(gate->closed(abandoned));
  EXPECT_EQ(gate->tracked_generation_count(), 0u);
}

TEST(GpuAliasIngressGateTest, LocalPermitsJoinExactCloseAndCrossThreadRelease) {
  using Gate = rocjitsu::GpuAliasIngressGate;
  auto gate = std::make_shared<Gate>();
  const Gate::Key first{1, 101, 0x1000, 7, 11};
  const Gate::Key second{1, 202, 0x2000, 8, 12};
  const Gate::Key other{2, 101, 0x1000, 7, 11};
  const std::array keys{first, second};
  Gate::LocalCache cache;
  auto a = gate->try_acquire_local(first, cache);
  auto b = std::async(std::launch::async, [&] {
             Gate::LocalCache worker_cache;
             return gate->try_acquire_local(second, worker_cache);
           }).get();
  ASSERT_TRUE(a);
  ASSERT_TRUE(b);
  EXPECT_EQ(gate->tracked_generation_count(), 2u);
  EXPECT_FALSE(gate->try_freeze_for_effect(keys));
  auto independent = std::async(std::launch::async, [&] {
                       Gate::LocalCache worker_cache;
                       return gate->try_acquire_local(other, worker_cache);
                     }).get();
  ASSERT_TRUE(independent);
  std::function<int()> posted;
  int drained = 0;
  ASSERT_TRUE(gate->close_batch(
      keys,
      [&](auto done) {
        posted = std::move(done);
        return true;
      },
      [&] {
        ++drained;
        return 0;
      }));
  EXPECT_FALSE(gate->try_acquire_local(first, cache));
  EXPECT_TRUE(gate->try_acquire_local(other, cache));
  a.reset();
  EXPECT_FALSE(posted);
  b.reset();
  ASSERT_TRUE(posted);
  posted();
  EXPECT_EQ(drained, 1);
  ASSERT_TRUE(gate->reopen_batch(keys));
  auto freeze = gate->try_freeze_for_effect(keys);
  ASSERT_TRUE(freeze);
  EXPECT_FALSE(gate->try_acquire_local(second, cache));
  freeze.reset();
  EXPECT_TRUE(gate->try_acquire_local(second, cache));
  independent.reset();
  EXPECT_EQ(gate->tracked_generation_count(), 0u);
}

TEST(GpuAliasIngressGateTest, LocalPermitsRetainGatesAfterCacheReplacementAndScopeExit) {
  using Gate = rocjitsu::GpuAliasIngressGate;
  std::array<std::weak_ptr<Gate>, 2> gates;
  std::array<std::optional<rocjitsu::amdgpu::MemoryIngressPermit>, 2> permits;
  {
    Gate::LocalCache cache;
    for (size_t index = 0; index < gates.size(); ++index) {
      auto gate = std::make_shared<Gate>();
      gates[index] = gate;
      permits[index] = gate->try_acquire_local({1, 101, 0x1000, 7, 11}, cache);
      ASSERT_TRUE(permits[index]);
    }
  }
  for (const auto &gate : gates) {
    EXPECT_FALSE(gate.expired());
  }
  std::jthread releaser([permits = std::move(permits)]() mutable {
    for (auto &permit : permits) {
      permit.reset();
    }
  });
  releaser.join();
  for (const auto &gate : gates) {
    EXPECT_TRUE(gate.expired());
  }
}

TEST(GpuAliasIngressGateTest, CopiedDrainAuthorityExpiresAfterOwnerContinuation) {
  using Gate = rocjitsu::GpuAliasIngressGate;
  auto gate = std::make_shared<Gate>();
  const Gate::Key alias{1, 101, 0x1000, 7, 11};
  const std::array keys{alias};
  std::vector<std::function<int()>> owner_queue;
  const auto post = [&](std::function<int()> continuation) {
    owner_queue.push_back(std::move(continuation));
    return true;
  };
  std::optional<Gate::DrainAuthority> retained;
  bool owner_admitted = false;
  ASSERT_TRUE(gate->close_with_drain_authority(alias, post, [&](const auto &authority) {
    retained = authority;
    EXPECT_FALSE(gate->try_acquire(keys));
    auto permit = gate->try_acquire_for_drained_owner(keys, authority);
    EXPECT_TRUE(permit);
    if (!permit) {
      return -EIO;
    }
    owner_admitted = true;
    permit->reset();
    return 0;
  }));
  ASSERT_EQ(owner_queue.size(), 1u);
  EXPECT_TRUE(gate->closed(alias));
  EXPECT_FALSE(gate->try_acquire(keys));
  owner_queue.front()();
  EXPECT_TRUE(owner_admitted);
  ASSERT_TRUE(retained);
  EXPECT_TRUE(gate->closed(alias));
  EXPECT_FALSE(gate->try_acquire_for_drained_owner(keys, *retained));
  EXPECT_FALSE(gate->mark_final_writeback_done(*retained));
  EXPECT_TRUE(gate->reopen(alias));
  EXPECT_EQ(gate->tracked_generation_count(), 0u);
}

TEST(GpuAliasIngressGateTest, ExclusiveCloseClaimBlocksIndependentKeysThroughRetry) {
  auto gate = std::make_shared<rocjitsu::GpuAliasIngressGate>();
  const rocjitsu::GpuAliasIngressGate::Key first{1, 101, 0x1000, 7, 11};
  const rocjitsu::GpuAliasIngressGate::Key other_process{2, 202, 0x2000, 8, 12};
  const std::array first_key{first};
  const std::array other_key{other_process};
  std::vector<std::function<int()>> owner_queue;
  const auto post = [&](std::function<int()> continuation) {
    owner_queue.push_back(std::move(continuation));
    return true;
  };

  ASSERT_TRUE(gate->close(first, post, [] { return -EIO; }));
  ASSERT_EQ(owner_queue.size(), 1u);
  EXPECT_FALSE(gate->close(other_process, post, [] { return 0; }));
  EXPECT_FALSE(gate->closed(other_process));
  EXPECT_EQ(gate->tracked_generation_count(), 1u);
  EXPECT_TRUE(gate->try_acquire(other_key));
  EXPECT_EQ(owner_queue.front()(), -EIO);
  owner_queue.clear();
  EXPECT_TRUE(gate->closed(first));
  EXPECT_FALSE(gate->close(other_process, post, [] { return 0; }));
  EXPECT_FALSE(gate->closed(other_process));

  ASSERT_TRUE(gate->retry_closed(first, post, [] { return 0; }));
  ASSERT_EQ(owner_queue.size(), 1u);
  EXPECT_FALSE(gate->close(other_process, post, [] { return 0; }));
  owner_queue.front()();
  owner_queue.clear();
  EXPECT_FALSE(gate->close(other_process, post, [] { return 0; }));
  ASSERT_TRUE(gate->reopen(first));
  EXPECT_EQ(gate->tracked_generation_count(), 0u);
  ASSERT_TRUE(gate->close(other_process, post, [] { return 0; }));
  ASSERT_EQ(owner_queue.size(), 1u);
  EXPECT_TRUE(gate->closed(other_process));
  owner_queue.front()();
  EXPECT_TRUE(gate->reopen(other_process));
  EXPECT_TRUE(gate->try_acquire(first_key));
}

TEST(GpuAliasIngressGateTest, BatchAdoptsFailedSingleCloseClaim) {
  auto gate = std::make_shared<rocjitsu::GpuAliasIngressGate>();
  const rocjitsu::GpuAliasIngressGate::Key failed{1, 101, 0x1000, 7, 11};
  const rocjitsu::GpuAliasIngressGate::Key sibling{1, 202, 0x2000, 7, 12};
  const rocjitsu::GpuAliasIngressGate::Key unrelated{2, 303, 0x3000, 8, 13};
  const std::array keys{failed, sibling};
  std::vector<std::function<int()>> owner_queue;
  const auto post = [&](std::function<int()> continuation) {
    owner_queue.push_back(std::move(continuation));
    return true;
  };

  ASSERT_TRUE(gate->close(failed, post, [] { return -EIO; }));
  ASSERT_EQ(owner_queue.size(), 1u);
  EXPECT_EQ(owner_queue.front()(), -EIO);
  owner_queue.clear();
  EXPECT_TRUE(gate->closed(failed));
  EXPECT_FALSE(gate->closed(sibling));
  ASSERT_TRUE(gate->close_batch(keys, post, [] { return 0; }));
  ASSERT_EQ(owner_queue.size(), 1u);
  EXPECT_TRUE(gate->closed(failed));
  EXPECT_TRUE(gate->closed(sibling));
  EXPECT_FALSE(gate->close(unrelated, post, [] { return 0; }));
  owner_queue.front()();
  owner_queue.clear();
  EXPECT_FALSE(gate->close(unrelated, post, [] { return 0; }));
  ASSERT_TRUE(gate->reopen_batch(keys));
  ASSERT_TRUE(gate->close(unrelated, post, [] { return 0; }));
  ASSERT_EQ(owner_queue.size(), 1u);
  owner_queue.front()();
  EXPECT_TRUE(gate->reopen(unrelated));
  EXPECT_EQ(gate->tracked_generation_count(), 0u);
}

TEST(GpuAliasIngressGateTest, DiscardFailedCloseReleasesExclusiveClaim) {
  auto gate = std::make_shared<rocjitsu::GpuAliasIngressGate>();
  const rocjitsu::GpuAliasIngressGate::Key failed{1, 101, 0x1000, 7, 11};
  const rocjitsu::GpuAliasIngressGate::Key other_process{2, 202, 0x2000, 8, 12};
  std::vector<std::function<int()>> owner_queue;
  const auto post = [&](std::function<int()> continuation) {
    owner_queue.push_back(std::move(continuation));
    return true;
  };

  ASSERT_TRUE(gate->close(failed, post, [] { return -EIO; }));
  ASSERT_EQ(owner_queue.size(), 1u);
  EXPECT_EQ(owner_queue.front()(), -EIO);
  owner_queue.clear();
  EXPECT_FALSE(gate->close(other_process, post, [] { return 0; }));
  EXPECT_TRUE(gate->discard_failed(failed));
  EXPECT_EQ(gate->tracked_generation_count(), 0u);
  ASSERT_TRUE(gate->close(other_process, post, [] { return 0; }));
  ASSERT_EQ(owner_queue.size(), 1u);
  owner_queue.front()();
  EXPECT_TRUE(gate->reopen(other_process));
}

TEST(GpuAliasIngressGateTest, BatchClosesAtomicallyAndRetriesFailedMaintenance) {
  auto gate = std::make_shared<rocjitsu::GpuAliasIngressGate>();
  const rocjitsu::GpuAliasIngressGate::Key owner{1, 101, 0x1000, 7, 11};
  const rocjitsu::GpuAliasIngressGate::Key requester{1, 202, 0x1000, 7, 12};
  const rocjitsu::GpuAliasIngressGate::Key unrelated{1, 303, 0x3000, 8, 13};
  const std::array keys{requester, owner};
  const std::array owner_key{owner};
  const std::array requester_key{requester};
  const std::array unrelated_key{unrelated};
  auto held_owner = gate->try_acquire(owner_key);
  auto held_requester = gate->try_acquire(requester_key);
  ASSERT_TRUE(held_owner);
  ASSERT_TRUE(held_requester);
  std::vector<std::function<int()>> owner_queue;
  const auto post = [&](std::function<int()> continuation) {
    owner_queue.push_back(std::move(continuation));
    return true;
  };
  uint32_t drained = 0;
  ASSERT_TRUE(gate->close_batch(keys, post, [&] {
    ++drained;
    return 0;
  }));
  EXPECT_TRUE(gate->closed(owner));
  EXPECT_TRUE(gate->closed(requester));
  EXPECT_FALSE(gate->closed(unrelated));
  EXPECT_FALSE(gate->try_acquire(keys));
  EXPECT_TRUE(gate->try_acquire(unrelated_key));
  held_owner->reset();
  EXPECT_TRUE(owner_queue.empty());
  held_requester->reset();
  ASSERT_EQ(owner_queue.size(), 1u);
  EXPECT_FALSE(gate->reopen_batch(keys));
  owner_queue.back()();
  owner_queue.clear();
  EXPECT_EQ(drained, 1u);
  ASSERT_TRUE(gate->reopen_batch(keys));
  EXPECT_EQ(gate->tracked_generation_count(), 0u);

  ASSERT_TRUE(gate->close_batch(keys, post, [] { return -EIO; }));
  ASSERT_EQ(owner_queue.size(), 1u);
  EXPECT_EQ(owner_queue.back()(), -EIO);
  owner_queue.clear();
  EXPECT_FALSE(gate->reopen_batch(keys));
  EXPECT_FALSE(gate->close_batch(keys, post, [&] {
    ++drained;
    return 0;
  }));
  ASSERT_TRUE(gate->retry_closed_batch(keys, post, [&] {
    ++drained;
    return 0;
  }));
  EXPECT_FALSE(gate->retry_closed_batch(keys, post, [&] {
    ++drained;
    return 0;
  }));
  ASSERT_EQ(owner_queue.size(), 1u);
  owner_queue.back()();
  owner_queue.clear();
  EXPECT_EQ(drained, 2u);
  ASSERT_TRUE(gate->reopen_batch(keys));

  const auto failed_post = [](std::function<int()>) { return false; };
  EXPECT_FALSE(gate->close_batch(keys, failed_post, [&] {
    ++drained;
    return 0;
  }));
  EXPECT_TRUE(gate->closed(owner));
  EXPECT_TRUE(gate->closed(requester));
  ASSERT_TRUE(gate->retry_closed_batch(keys, post, [&] {
    ++drained;
    return 0;
  }));
  ASSERT_EQ(owner_queue.size(), 1u);
  owner_queue.back()();
  owner_queue.clear();
  EXPECT_EQ(drained, 3u);
  EXPECT_TRUE(gate->reopen_batch(keys));
  EXPECT_EQ(gate->tracked_generation_count(), 0u);

  ASSERT_TRUE(gate->close(owner, post, [] { return -EIO; }));
  ASSERT_EQ(owner_queue.size(), 1u);
  EXPECT_EQ(owner_queue.back()(), -EIO);
  owner_queue.clear();
  ASSERT_TRUE(gate->close_batch(keys, post, [&] {
    ++drained;
    return 0;
  }));
  ASSERT_EQ(owner_queue.size(), 1u);
  owner_queue.back()();
  owner_queue.clear();
  EXPECT_EQ(drained, 4u);
  EXPECT_TRUE(gate->reopen_batch(keys));

  ASSERT_TRUE(gate->close(owner, post, [] { return 0; }));
  EXPECT_FALSE(gate->close_batch(keys, post, [] { return 0; }));
  ASSERT_EQ(owner_queue.size(), 1u);
  owner_queue.back()();
  owner_queue.clear();
  ASSERT_TRUE(gate->reopen(owner));
  std::weak_ptr<rocjitsu::GpuAliasIngressGate> weak_gate = gate;
  gate.reset();
  EXPECT_TRUE(weak_gate.expired());
}

TEST(GpuAliasIngressGateTest, BatchDrainAuthorityAdmitsItsKeysOnlyDuringOwnerContinuation) {
  using Gate = rocjitsu::GpuAliasIngressGate;
  auto gate = std::make_shared<Gate>();
  const Gate::Key owner{1, 101, 0x1000, 7, 11};
  const Gate::Key requester{1, 202, 0x1000, 7, 12};
  const Gate::Key unrelated{1, 303, 0x3000, 8, 13};
  const std::array keys{owner, requester};
  const std::array owner_key{owner};
  const std::array requester_key{requester};
  const std::array unrelated_key{unrelated};
  const std::array mixed_keys{owner, unrelated};
  std::vector<std::function<int()>> owner_queue;
  const auto post = [&](std::function<int()> continuation) {
    owner_queue.push_back(std::move(continuation));
    return true;
  };
  std::optional<Gate::DrainAuthority> retained;
  bool owner_admitted = false;
  ASSERT_TRUE(gate->close_batch_with_drain_authority(keys, post, [&](const auto &authority) {
    retained = authority;
    EXPECT_FALSE(gate->try_acquire(owner_key));
    EXPECT_FALSE(gate->try_acquire(requester_key));
    EXPECT_TRUE(gate->try_acquire(unrelated_key));
    auto permit = gate->try_acquire_for_drained_owner(keys, authority);
    EXPECT_TRUE(permit);
    if (!permit) {
      return -EIO;
    }
    owner_admitted = true;
    permit->reset();
    auto mixed_permit = gate->try_acquire_for_drained_owner(mixed_keys, authority);
    EXPECT_TRUE(mixed_permit);
    if (!mixed_permit) {
      return -EIO;
    }
    mixed_permit->reset();
    EXPECT_FALSE(gate->final_writeback_done(authority).value_or(true));
    EXPECT_TRUE(gate->mark_final_writeback_done(authority));
    EXPECT_TRUE(gate->final_writeback_done(authority).value_or(false));
    return 0;
  }));
  ASSERT_EQ(owner_queue.size(), 1u);
  EXPECT_TRUE(gate->closed(owner));
  EXPECT_TRUE(gate->closed(requester));
  EXPECT_FALSE(gate->try_acquire(keys));
  owner_queue.front()();
  EXPECT_TRUE(owner_admitted);
  ASSERT_TRUE(retained);
  EXPECT_FALSE(gate->try_acquire_for_drained_owner(keys, *retained));
  EXPECT_FALSE(gate->mark_final_writeback_done(*retained));
  EXPECT_FALSE(gate->final_writeback_done(*retained));
  EXPECT_TRUE(gate->reopen_batch(keys));
  EXPECT_EQ(gate->tracked_generation_count(), 0u);
}

TEST(GpuAliasIngressGateTest, EffectFreezeRejectsBusySelectionAtomically) {
  using Gate = rocjitsu::GpuAliasIngressGate;
  auto gate = std::make_shared<Gate>();
  const Gate::Key owner{1, 101, 0x1000, 7, 11};
  const Gate::Key importer{1, 202, 0x2000, 7, 12};
  const Gate::Key unrelated{2, 303, 0x3000, 8, 13};
  const std::array selected{owner, importer, owner};
  const std::array owner_key{owner};
  const std::array importer_key{importer};
  const std::array unrelated_key{unrelated};

  auto held = gate->try_acquire(importer_key);
  ASSERT_TRUE(held);
  EXPECT_FALSE(gate->try_freeze_for_effect(selected));
  EXPECT_FALSE(gate->closed(owner));
  EXPECT_FALSE(gate->closed(importer));
  EXPECT_TRUE(gate->try_acquire(owner_key));
  EXPECT_EQ(gate->tracked_generation_count(), 1u);
  held->reset();

  auto window = gate->try_freeze_for_effect(selected);
  ASSERT_TRUE(window);
  EXPECT_EQ(gate->tracked_generation_count(), 2u);
  EXPECT_TRUE(gate->closed(owner));
  EXPECT_TRUE(gate->closed(importer));
  EXPECT_FALSE(gate->close_claimed());
  EXPECT_FALSE(gate->close_claimed_by_process(1));
  EXPECT_FALSE(gate->close_claimed_by_process(2));
  EXPECT_FALSE(gate->try_acquire(owner_key));
  EXPECT_FALSE(gate->try_acquire(importer_key));
  EXPECT_TRUE(gate->try_acquire(unrelated_key));
  EXPECT_FALSE(gate->try_freeze_for_effect(unrelated_key));
  window.reset();
  EXPECT_FALSE(gate->closed(owner));
  EXPECT_FALSE(gate->closed(importer));
  EXPECT_FALSE(gate->close_claimed());
  EXPECT_EQ(gate->tracked_generation_count(), 0u);
  EXPECT_TRUE(gate->try_acquire(owner_key));
}

TEST(GpuAliasIngressGateTest, EffectBypassRequiresLiveExactWindow) {
  using Gate = rocjitsu::GpuAliasIngressGate;
  auto gate = std::make_shared<Gate>();
  auto other_gate = std::make_shared<Gate>();
  const Gate::Key owner{1, 101, 0x1000, 7, 11};
  const Gate::Key importer{1, 202, 0x2000, 7, 12};
  const Gate::Key unrelated{2, 303, 0x3000, 8, 13};
  const std::array selected{owner, importer};
  const std::array owner_key{owner};
  const std::array importer_key{importer};
  const std::array unrelated_key{unrelated};
  const std::array mixed{owner, unrelated};

  EXPECT_FALSE(gate->try_freeze_for_effect({}));
  auto window = gate->try_freeze_for_effect(selected);
  ASSERT_TRUE(window);
  Gate::EffectWindow moved = std::move(*window);
  EXPECT_FALSE(*window);
  EXPECT_FALSE(gate->try_acquire_for_effect(owner_key, *window));
  EXPECT_FALSE(other_gate->try_acquire_for_effect(owner_key, moved));
  EXPECT_FALSE(gate->try_acquire_for_effect({}, moved));
  EXPECT_FALSE(gate->try_acquire_for_effect(unrelated_key, moved));
  EXPECT_FALSE(gate->try_acquire_for_effect(mixed, moved));

  auto owner_bypass = gate->try_acquire_for_effect(owner_key, moved);
  auto importer_bypass = gate->try_acquire_for_effect(importer_key, moved);
  ASSERT_TRUE(owner_bypass);
  ASSERT_TRUE(importer_bypass);
  EXPECT_FALSE(gate->try_acquire(selected));
  importer_bypass->reset();
  owner_bypass->reset();
  moved.reset();
  EXPECT_FALSE(gate->try_acquire_for_effect(owner_key, moved));
  EXPECT_FALSE(gate->close_claimed());
  EXPECT_EQ(gate->tracked_generation_count(), 0u);
}

TEST(GpuAliasIngressGateTest, EffectReleaseWaitsForBypassAndExcludesRetirement) {
  using Gate = rocjitsu::GpuAliasIngressGate;
  auto gate = std::make_shared<Gate>();
  const Gate::Key owner{1, 101, 0x1000, 7, 11};
  const Gate::Key importer{1, 202, 0x2000, 7, 12};
  const Gate::Key unrelated{2, 303, 0x3000, 8, 13};
  const std::array selected{owner, importer};
  const std::array owner_key{owner};
  const std::array unrelated_key{unrelated};
  std::function<int()> pending;
  const auto post = [&](std::function<int()> continuation) {
    pending = std::move(continuation);
    return true;
  };

  ASSERT_TRUE(gate->close(owner, post, [] { return 0; }));
  EXPECT_FALSE(gate->try_freeze_for_effect(selected));
  ASSERT_TRUE(pending);
  pending();
  pending = {};
  ASSERT_TRUE(gate->reopen(owner));

  auto window = gate->try_freeze_for_effect(selected);
  ASSERT_TRUE(window);
  auto bypass = gate->try_acquire_for_effect(owner_key, *window);
  ASSERT_TRUE(bypass);
  EXPECT_FALSE(gate->close(unrelated, post, [] { return 0; }));
  EXPECT_FALSE(gate->close_batch(selected, post, [] { return 0; }));
  EXPECT_FALSE(gate->closed(unrelated));
  window->reset();
  EXPECT_FALSE(gate->try_acquire_for_effect(owner_key, *window));
  EXPECT_TRUE(gate->closed(owner));
  EXPECT_TRUE(gate->closed(importer));
  EXPECT_FALSE(gate->close_claimed());
  EXPECT_FALSE(gate->close(unrelated, post, [] { return 0; }));
  EXPECT_FALSE(gate->try_freeze_for_effect(unrelated_key));
  EXPECT_TRUE(gate->try_acquire(unrelated_key));

  bypass->reset();
  EXPECT_FALSE(gate->closed(owner));
  EXPECT_FALSE(gate->closed(importer));
  EXPECT_FALSE(gate->close_claimed());
  EXPECT_EQ(gate->tracked_generation_count(), 0u);
  ASSERT_TRUE(gate->close(unrelated, post, [] { return 0; }));
  ASSERT_TRUE(pending);
  pending();
  EXPECT_TRUE(gate->reopen(unrelated));
}

TEST_F(KfdIoctlTest, ReportsImplementedKfdUapiVersion) {
  kfd_ioctl_get_version_args version{};
  ASSERT_EQ(driver_->ioctl(AMDKFD_IOC_GET_VERSION, &version), 0);
  EXPECT_EQ(version.major_version, 1u);
  EXPECT_EQ(version.minor_version, 18u);
  EXPECT_EQ(KFD_IOCTL_MINOR_VERSION, 19)
      << "Shared KFD header changed; audit new fields and ioctls before updating the simulator's "
         "reported UAPI version";
}

TEST_F(KfdIoctlTest, RejectsUnsupportedMetadataRingQueueCreation) {
  alignas(4096) std::array<std::byte, 8192> ring{};
  alignas(64) std::array<uint64_t, 8> ptrs{};

  kfd_ioctl_create_queue_args args{};
  args.gpu_id = kGpuId;
  args.queue_type = KFD_IOC_QUEUE_TYPE_COMPUTE_AQL;
  args.ring_base_address = reinterpret_cast<uint64_t>(ring.data());
  args.ring_size = static_cast<uint32_t>(ring.size());
  args.read_pointer_address = reinterpret_cast<uint64_t>(&ptrs[0]);
  args.write_pointer_address = reinterpret_cast<uint64_t>(&ptrs[1]);
  args.queue_percentage = 100;
  args.metadata_ring_size = 4096;

  EXPECT_EQ(driver_->ioctl(AMDKFD_IOC_CREATE_QUEUE, &args), -EINVAL);
  args.metadata_ring_size = 0;
  ASSERT_EQ(driver_->ioctl(AMDKFD_IOC_CREATE_QUEUE, &args), 0);
  kfd_ioctl_destroy_queue_args destroy{};
  destroy.queue_id = args.queue_id;
  EXPECT_EQ(driver_->ioctl(AMDKFD_IOC_DESTROY_QUEUE, &destroy), 0);
}

TEST_F(KfdIoctlTest, CloseReleasesProcessAfterCompletedOrAbortedInstructionExecution) {
  for (const bool abort : {false, true}) {
    SCOPED_TRACE(abort ? "aborted dispatch" : "completed quantum");
    if (abort) {
      ASSERT_GE(driver_->open(), 0);
    }

    constexpr uint64_t kKernelAddress = 0x600000000ULL;
    alignas(4096) std::array<uint8_t, 4096> code{};
    const std::array<uint32_t, 3> instructions = {0xBF800000u, 0xBF800000u,
                                                  0xBF810000u}; // s_nop; s_nop; s_endpgm
    std::memcpy(code.data(), instructions.data(), sizeof(instructions));
    const uint32_t pid = driver_->local_process_id();
    auto process = driver_->find_process(pid);
    ASSERT_NE(process, nullptr);
    const std::weak_ptr<rocjitsu::KfdProcess> lifetime = process;
    process->map_pages(kKernelAddress, code.data(), code.size());

    rocjitsu::amdgpu::ComputeUnitCore *cu = nullptr;
    soc_->for_each_cp([&](rocjitsu::amdgpu::CommandProcessor *cp) {
      if (cu == nullptr && !cp->compute_units().empty()) {
        cu = cp->compute_units().front();
      }
    });
    ASSERT_NE(cu, nullptr);
    auto *wave = cu->dispatch_wf(/*wg_id=*/0, kKernelAddress, /*sgprs=*/16, /*vgprs=*/4);
    ASSERT_NE(wave, nullptr);
    wave->set_process_id(pid);
    wave->set_dispatch_id(7);
    if (abort) {
      cu->step();
      ASSERT_EQ(wave->pc, kKernelAddress + sizeof(uint32_t));
      ASSERT_FALSE(wave->is_halted());
      cu->abort_dispatch(7);
    } else {
      cu->set_functional_quantum(4);
      EXPECT_EQ(cu->run_quantum().iterations, 2u);
    }
    ASSERT_TRUE(wave->is_halted());
    process.reset();
    ASSERT_FALSE(lifetime.expired());

    ASSERT_EQ(driver_->close(), 0);
    EXPECT_TRUE(lifetime.expired())
        << "the idle CU retained the closed KFD process while its VM stayed alive";
  }
}

TEST_F(KfdIoctlRdna3Test, ConcurrentUnpublishableStopsAreRaceFree) {
  constexpr uint32_t kThreadCount = 8;
  std::atomic<uint32_t> ready = 0;
  std::atomic<bool> start = false;
  std::atomic<bool> unexpectedly_publishable = false;
  {
    std::vector<std::jthread> callers;
    callers.reserve(kThreadCount);
    for (uint32_t i = 0; i < kThreadCount; ++i) {
      callers.emplace_back([&] {
        ready.fetch_add(1, std::memory_order_release);
        while (!start.load(std::memory_order_acquire)) {
          std::this_thread::yield();
        }
        for (uint32_t call = 0; call < 100; ++call) {
          if (driver_->debug_stop_publishable_for_testing(kRdna3GpuId)) {
            unexpectedly_publishable.store(true, std::memory_order_relaxed);
          }
        }
      });
    }
    while (ready.load(std::memory_order_acquire) != kThreadCount) {
      std::this_thread::yield();
    }
    start.store(true, std::memory_order_release);
  }
  EXPECT_FALSE(unexpectedly_publishable.load(std::memory_order_relaxed));
}

TEST(KfdIoctlHelpersTest, ClassifiesEveryPreGfx12TrapInterruptEncodingFamily) {
  struct EncodingCase {
    rocjitsu::IsaFamily arch;
    uint32_t profiling_move;
    uint32_t exception_move;
  };
  constexpr EncodingCase kCases[] = {
      {rocjitsu::IsaFamily::Cdna1, 0xBEFC0073u, 0xBEFC006Fu},
      {rocjitsu::IsaFamily::Cdna2, 0xBEFC0073u, 0xBEFC006Fu},
      {rocjitsu::IsaFamily::Cdna3, 0xBEFC0073u, 0xBEFC006Fu},
      {rocjitsu::IsaFamily::Cdna4, 0xBEFC0073u, 0xBEFC006Fu},
      {rocjitsu::IsaFamily::Rdna1, 0xBEFC0373u, 0xBEFC036Fu},
      {rocjitsu::IsaFamily::Rdna2, 0xBEFC0373u, 0xBEFC036Fu},
      {rocjitsu::IsaFamily::Rdna3, 0xBEFD0073u, 0xBEFD006Fu},
      {rocjitsu::IsaFamily::Rdna3_5, 0xBEFD0073u, 0xBEFD006Fu},
  };
  constexpr uint32_t kSNop0 = 0xBF800000u;

  for (const auto &test_case : kCases) {
    EXPECT_TRUE(rocjitsu::kmd::detail::uses_pre_gfx12_trap_interrupt_sites(test_case.arch));
    EXPECT_EQ(rocjitsu::kmd::detail::classify_pre_gfx12_trap_interrupt_site(
                  test_case.arch, test_case.profiling_move, kSNop0),
              rocjitsu::kmd::detail::TrapInterruptSite::Profiling);
    EXPECT_EQ(rocjitsu::kmd::detail::classify_pre_gfx12_trap_interrupt_site(
                  test_case.arch, test_case.exception_move, kSNop0),
              rocjitsu::kmd::detail::TrapInterruptSite::QueueException);
    EXPECT_EQ(rocjitsu::kmd::detail::classify_pre_gfx12_trap_interrupt_site(
                  test_case.arch, test_case.profiling_move, 0),
              rocjitsu::kmd::detail::TrapInterruptSite::Unknown);
  }

  EXPECT_FALSE(
      rocjitsu::kmd::detail::uses_pre_gfx12_trap_interrupt_sites(rocjitsu::IsaFamily::Cdna5));
  EXPECT_FALSE(
      rocjitsu::kmd::detail::uses_pre_gfx12_trap_interrupt_sites(rocjitsu::IsaFamily::Rdna4));
  EXPECT_EQ(rocjitsu::kmd::detail::trap_interrupt_abi(rocjitsu::IsaFamily::Cdna5),
            rocjitsu::kmd::detail::TrapInterruptAbi::Gfx12);
  EXPECT_EQ(rocjitsu::kmd::detail::trap_interrupt_abi(rocjitsu::IsaFamily::Rdna4),
            rocjitsu::kmd::detail::TrapInterruptAbi::Gfx12);
  EXPECT_EQ(rocjitsu::kmd::detail::trap_interrupt_abi(rocjitsu::IsaFamily::Rv32i),
            rocjitsu::kmd::detail::TrapInterruptAbi::Unsupported);
  EXPECT_EQ(rocjitsu::kmd::detail::trap_interrupt_abi(rocjitsu::IsaFamily::Rv64i),
            rocjitsu::kmd::detail::TrapInterruptAbi::Unsupported);
  EXPECT_EQ(rocjitsu::kmd::detail::trap_interrupt_abi(rocjitsu::IsaFamily::Invalid),
            rocjitsu::kmd::detail::TrapInterruptAbi::Unsupported);
}

TEST_F(KfdIoctlTest, CreateQueueAcceptsOlderAndNewerPayloadSizes) {
  alignas(4096) std::array<std::byte, 8192> ring{};
  alignas(64) std::array<uint64_t, 8> ptrs{};
  for (size_t bytes : {size_t{88}, sizeof(kfd_ioctl_create_queue_args) + 8}) {
    SCOPED_TRACE(bytes);
    kfd_ioctl_create_queue_args args{};
    args.gpu_id = kGpuId;
    args.queue_type = KFD_IOC_QUEUE_TYPE_COMPUTE_AQL;
    args.ring_base_address = reinterpret_cast<uint64_t>(ring.data());
    args.ring_size = static_cast<uint32_t>(ring.size());
    args.read_pointer_address = reinterpret_cast<uint64_t>(&ptrs[0]);
    args.write_pointer_address = reinterpret_cast<uint64_t>(&ptrs[1]);
    args.queue_percentage = 100;
    std::array<std::byte, sizeof(args) + 16> buffer;
    buffer.fill(std::byte{0xa5});
    const size_t copied = std::min(bytes, sizeof(args));
    std::memcpy(buffer.data(), &args, copied);
    ASSERT_EQ(
        driver_->ioctl(rocjitsu::ioctl_with_size(AMDKFD_IOC_CREATE_QUEUE, bytes), buffer.data()),
        0);
    std::memcpy(&args, buffer.data(), copied);
    EXPECT_NE(args.queue_id, 0u);
    EXPECT_EQ(args.doorbell_offset & rocjitsu::KFD_MMAP_TYPE_MASK,
              rocjitsu::KFD_MMAP_TYPE_DOORBELL);
    for (size_t index = copied; index < buffer.size(); ++index) {
      EXPECT_EQ(buffer[index], std::byte{0xa5}) << index;
    }
    kfd_ioctl_destroy_queue_args destroy{};
    destroy.queue_id = args.queue_id;
    EXPECT_EQ(driver_->ioctl(AMDKFD_IOC_DESTROY_QUEUE, &destroy), 0);
  }
}

// A compute queue created through KFD is replicated onto every XCD so its
// dispatches can be spread across the whole device; the XCD that owns the queue
// still reads the ring alone. An SDMA queue is per-engine and is not replicated.
TEST_F(KfdIoctlTest, CreateQueueReplicatesComputeQueueAcrossXcds) {
  const uint32_t num_xcds = soc_->num_xcds();
  ASSERT_GT(num_xcds, 1u);

  auto total_registered = [&]() {
    size_t total = 0;
    for (uint32_t xi = 0; xi < num_xcds; ++xi) {
      total += soc_->xcd(xi)->command_processor()->registered_queue_count_for_test();
    }
    return total;
  };
  ASSERT_EQ(total_registered(), 0u);

  alignas(4096) std::array<std::byte, 8192> ring{};
  alignas(64) std::array<uint64_t, 8> ptrs{};

  kfd_ioctl_create_queue_args args{};
  args.gpu_id = kGpuId;
  args.queue_type = KFD_IOC_QUEUE_TYPE_COMPUTE_AQL;
  args.ring_base_address = reinterpret_cast<uint64_t>(ring.data());
  args.ring_size = static_cast<uint32_t>(ring.size());
  args.read_pointer_address = reinterpret_cast<uint64_t>(&ptrs[0]);
  args.write_pointer_address = reinterpret_cast<uint64_t>(&ptrs[1]);
  args.queue_percentage = 100;
  ASSERT_EQ(driver_->ioctl(AMDKFD_IOC_CREATE_QUEUE, &args), 0);

  EXPECT_EQ(total_registered(), num_xcds)
      << "compute queue should be registered on every XCD's command processor";
  for (uint32_t xi = 0; xi < num_xcds; ++xi) {
    EXPECT_EQ(soc_->xcd(xi)->command_processor()->registered_queue_count_for_test(), 1u)
        << "xcd" << xi;
  }

  kfd_ioctl_destroy_queue_args destroy{};
  destroy.queue_id = args.queue_id;
  ASSERT_EQ(driver_->ioctl(AMDKFD_IOC_DESTROY_QUEUE, &destroy), 0);
  EXPECT_EQ(total_registered(), 0u) << "destroying the queue should drop every replica";
}

TEST_F(KfdIoctlTest, CuMaskValidatesBitCountAndQueueIdentity) {
  alignas(4096) std::array<std::byte, 8192> ring{};
  alignas(64) std::array<uint64_t, 8> ptrs{};
  kfd_ioctl_create_queue_args queue{};
  queue.gpu_id = kGpuId;
  queue.queue_type = KFD_IOC_QUEUE_TYPE_COMPUTE_AQL;
  queue.ring_base_address = reinterpret_cast<uint64_t>(ring.data());
  queue.ring_size = ring.size();
  queue.read_pointer_address = reinterpret_cast<uint64_t>(&ptrs[0]);
  queue.write_pointer_address = reinterpret_cast<uint64_t>(&ptrs[1]);
  queue.queue_percentage = 100;
  ASSERT_EQ(driver_->ioctl(AMDKFD_IOC_CREATE_QUEUE, &queue), 0);
  std::array<uint32_t, 32> mask{};
  mask[0] = 1;
  kfd_ioctl_set_cu_mask_args args{};
  args.queue_id = queue.queue_id;
  args.cu_mask_ptr = reinterpret_cast<uint64_t>(mask.data());
  EXPECT_EQ(driver_->ioctl(AMDKFD_IOC_SET_CU_MASK, &args), -EINVAL);
  args.num_cu_mask = 31;
  EXPECT_EQ(driver_->ioctl(AMDKFD_IOC_SET_CU_MASK, &args), -EINVAL);
  args.num_cu_mask = 32;
  EXPECT_EQ(driver_->ioctl(AMDKFD_IOC_SET_CU_MASK, &args), 0);
  args.num_cu_mask = 1056;
  EXPECT_EQ(driver_->ioctl(AMDKFD_IOC_SET_CU_MASK, &args), 0);
  args.cu_mask_ptr = 0;
  EXPECT_EQ(driver_->ioctl(AMDKFD_IOC_SET_CU_MASK, &args), -EFAULT);
  args.cu_mask_ptr = 1;
  EXPECT_EQ(driver_->ioctl(AMDKFD_IOC_SET_CU_MASK, &args), -EFAULT);
  args.cu_mask_ptr = reinterpret_cast<uint64_t>(mask.data());
  args.queue_id = queue.queue_id + 1;
  EXPECT_EQ(driver_->ioctl(AMDKFD_IOC_SET_CU_MASK, &args), -EFAULT);
  kfd_ioctl_destroy_queue_args destroy{};
  destroy.queue_id = queue.queue_id;
  ASSERT_EQ(driver_->ioctl(AMDKFD_IOC_DESTROY_QUEUE, &destroy), 0);
}

class KfdSdmaCuMaskTest : public KfdIoctlTest,
                          public ::testing::WithParamInterface<std::tuple<bool, uint32_t>> {
protected:
  bool rdna() const { return std::get<0>(GetParam()); }

  void SetUp() override {
    SetUpWithConfig(rdna() ? std::string(CONFIG_DIR) + "/gfx1201_r9700.json" : CONFIG_PATH);
    ASSERT_FALSE(HasFatalFailure());
    kfd_ioctl_create_queue_args queue{};
    queue.gpu_id = rdna() ? 8716u : kGpuId;
    queue.queue_type = std::get<1>(GetParam());
    queue.ring_base_address = reinterpret_cast<uint64_t>(ring_.data());
    queue.ring_size = sizeof(ring_);
    queue.read_pointer_address = reinterpret_cast<uint64_t>(&pointers_[0]);
    queue.write_pointer_address = reinterpret_cast<uint64_t>(&pointers_[1]);
    queue.queue_percentage = 100;
    ASSERT_EQ(driver_->ioctl(AMDKFD_IOC_CREATE_QUEUE, &queue), 0);
    mask_args_.queue_id = queue.queue_id;
    mask_args_.num_cu_mask = 32;
    mask_args_.cu_mask_ptr = reinterpret_cast<uint64_t>(&mask_);
    doorbell_ = driver_->mmap(nullptr, 4096, PROT_READ | PROT_WRITE, MAP_SHARED,
                              static_cast<off_t>(queue.doorbell_offset));
    ASSERT_NE(doorbell_, MAP_FAILED);
  }

  alignas(4096) std::array<uint32_t, 1024> ring_{};
  alignas(64) std::array<uint64_t, 8> pointers_{};
  uint32_t mask_ = 0;
  kfd_ioctl_set_cu_mask_args mask_args_{};
  void *doorbell_ = nullptr;
};

TEST_P(KfdSdmaCuMaskTest, AcceptsValidMasksAndKeepsSdmaRunningWithEmptyMask) {
  for (uint32_t mask : {UINT32_MAX, 3u, 0u}) {
    mask_ = mask;
    EXPECT_EQ(driver_->ioctl(AMDKFD_IOC_SET_CU_MASK, &mask_args_), 0) << "mask=" << mask;
  }

  // The last mask disables every compute CU, but SDMA must still execute.
  // A 32-bit fence writes a sentinel and advances the ring's read pointer.
  alignas(4096) std::array<uint32_t, 1024> destination{};
  const uint64_t address = reinterpret_cast<uint64_t>(destination.data());
  auto process = driver_->find_process(driver_->local_process_id());
  ASSERT_NE(process, nullptr);
  process->map_pages(address, destination.data(), sizeof(destination));
  constexpr uint32_t kSentinel = 0x12345678;
  ring_[0] = 5; // SDMA_OP_FENCE, 32-bit form.
  ring_[1] = static_cast<uint32_t>(address);
  ring_[2] = static_cast<uint32_t>(address >> 32);
  ring_[3] = kSentinel;
  constexpr uint64_t kPacketBytes = 4 * sizeof(uint32_t);
  std::atomic_ref<uint64_t>(pointers_[1]).store(kPacketBytes, std::memory_order_release);
  std::atomic_ref<uint64_t>(*static_cast<uint64_t *>(doorbell_))
      .store(kPacketBytes, std::memory_order_release);
  ASSERT_TRUE(soc_->sdma_queue_scheduler().synchronize_host_queue_for_test(
      driver_->local_process_id(), mask_args_.queue_id));
  EXPECT_EQ(std::atomic_ref<uint64_t>(pointers_[0]).load(std::memory_order_acquire), kPacketBytes);
  EXPECT_EQ(std::atomic_ref<uint32_t>(destination[0]).load(std::memory_order_acquire), kSentinel);
  process->unmap_pages(address, sizeof(destination));
}

TEST_P(KfdSdmaCuMaskTest, ValidatesMaskArguments) {
  mask_args_.num_cu_mask = 0;
  EXPECT_EQ(driver_->ioctl(AMDKFD_IOC_SET_CU_MASK, &mask_args_), -EINVAL);
  mask_args_.num_cu_mask = 31;
  EXPECT_EQ(driver_->ioctl(AMDKFD_IOC_SET_CU_MASK, &mask_args_), -EINVAL);
  mask_args_.num_cu_mask = 32;
  mask_args_.cu_mask_ptr = 0;
  EXPECT_EQ(driver_->ioctl(AMDKFD_IOC_SET_CU_MASK, &mask_args_), -EFAULT);
  mask_args_.cu_mask_ptr = 1;
  EXPECT_EQ(driver_->ioctl(AMDKFD_IOC_SET_CU_MASK, &mask_args_), -EFAULT);
  mask_args_.cu_mask_ptr = reinterpret_cast<uint64_t>(&mask_);
  for (uint32_t half : {1u, 2u}) {
    mask_ = half;
    EXPECT_EQ(driver_->ioctl(AMDKFD_IOC_SET_CU_MASK, &mask_args_), rdna() ? -EINVAL : 0);
  }
  ++mask_args_.queue_id;
  EXPECT_EQ(driver_->ioctl(AMDKFD_IOC_SET_CU_MASK, &mask_args_), -EFAULT);
}

INSTANTIATE_TEST_SUITE_P(KfdMasks, KfdSdmaCuMaskTest,
                         ::testing::Combine(::testing::Values(false, true),
                                            ::testing::Values(KFD_IOC_QUEUE_TYPE_SDMA,
                                                              KFD_IOC_QUEUE_TYPE_SDMA_XGMI,
                                                              KFD_IOC_QUEUE_TYPE_SDMA_BY_ENG_ID)),
                         [](const ::testing::TestParamInfo<std::tuple<bool, uint32_t>> &info) {
                           const std::string architecture =
                               std::get<0>(info.param) ? "Rdna" : "Cdna";
                           switch (std::get<1>(info.param)) {
                           case KFD_IOC_QUEUE_TYPE_SDMA:
                             return architecture + "Sdma";
                           case KFD_IOC_QUEUE_TYPE_SDMA_XGMI:
                             return architecture + "SdmaXgmi";
                           case KFD_IOC_QUEUE_TYPE_SDMA_BY_ENG_ID:
                             return architecture + "SdmaByEngineId";
                           default:
                             ADD_FAILURE() << "Unexpected SDMA queue type";
                             return architecture + "Unknown";
                           }
                         });

struct CuMaskPlacementCase {
  const char *config;
  int bit; // -1 enables all 256 advertised CUs on CDNA4.
  uint32_t xcd;
  uint32_t se;
  uint32_t cu;
  int wgp = -1;          // First CU of a WGP declared in each shader engine.
  int rejected_bit = -1; // A mask pair that leaves WGP-mode workgroups no CU pair.
  // Declare CUs wgp and wgp + 1 as two WGPs of one CU each instead.
  bool single_cu_wgps = false;
  // Split the device into two XCDs of two shader engines each.
  bool two_xcds = false;
  // A mask pair also enabled whose compute units have no WGP-mode pair, so
  // their XCD must receive no WGP-mode work.
  int unpaired_bit = -1;
};

void PrintTo(const CuMaskPlacementCase &test, std::ostream *out) {
  *out << test.config << "_";
  if (test.bit < 0) {
    *out << "AllAdvertised";
  } else {
    *out << "Bit" << test.bit;
  }
  if (test.wgp >= 0) {
    *out << (test.single_cu_wgps ? "_SingleCuWgps" : "_Wgp") << test.wgp;
  }
  if (test.two_xcds) {
    *out << "_TwoXcds";
  }
  if (test.unpaired_bit >= 0) {
    *out << "_Unpaired" << test.unpaired_bit;
  }
}

class KfdCuMaskPlacementTest : public KfdIoctlTest,
                               public ::testing::WithParamInterface<CuMaskPlacementCase> {
protected:
  void SetUp() override {
    const std::string path = std::string(CONFIG_DIR) + "/" + GetParam().config;
    if (GetParam().wgp < 0) {
      SetUpWithConfig(path);
      return;
    }
    // Declare CUs wgp and wgp + 1 of each shader engine as one WGP, or as two.
    std::ifstream input(path);
    std::string json{std::istreambuf_iterator<char>(input), std::istreambuf_iterator<char>()};
    if (GetParam().two_xcds) {
      const auto replace = [&](std::string_view from, std::string_view to) {
        const size_t at = json.find(from);
        ASSERT_NE(at, std::string::npos) << from;
        json.replace(at, from.size(), to);
      };
      replace(R"("num_shader_engines": 4)", R"("num_shader_engines": 2)");
      replace(R"("xcd[0:1]")", R"("xcd[0:2]")");
      replace(R"("se[0:4]")", R"("se[0:2]")");
      ASSERT_FALSE(HasFatalFailure());
    }
    const size_t name = json.find(R"("cu[0:16]")");
    ASSERT_NE(name, std::string::npos);
    const size_t begin = json.rfind('{', name);
    const size_t end = json.find('}', json.find(']', json.find(R"("config")", name))) + 1;
    const std::string cus = json.substr(begin, end - begin);
    const auto range = [&](int first, int last) {
      std::string declared = cus;
      declared.replace(name - begin, 10,
                       "\"cu[" + std::to_string(first) + ":" + std::to_string(last) + "]\"");
      return declared;
    };
    const auto declare = [&](const char *wgp_name, int first, int last) {
      return std::string(R"({"name": ")") + wgp_name + R"(", "type": "wgp", "children": [)" +
             range(first, last) + "]}";
    };
    const int wgp = GetParam().wgp;
    const std::string wgps = GetParam().single_cu_wgps ? declare("wgp0", wgp, wgp + 1) + ", " +
                                                             declare("wgp1", wgp + 1, wgp + 2)
                                                       : declare("wgp0", wgp, wgp + 2);
    json.replace(begin, end - begin, range(0, wgp) + ", " + wgps + ", " + range(wgp + 2, 16));
    // The shipped links name compute units outside the WGP. Dispatch needs no link.
    const size_t links = json.find(R"("links")");
    ASSERT_NE(links, std::string::npos);
    json.replace(links, json.rfind(']') + 1 - links, R"("links": [])");
    ASSERT_TRUE(config_.initialize("rocjitsu-wgp-config-"));
    ASSERT_TRUE(config_.write(json));
    SetUpWithConfig(config_.path());
  }

  rocjitsu::test::ScopedTempFile config_;
};

TEST_P(KfdCuMaskPlacementTest, CuMaskSelectsOnlyTheRequestedPhysicalUnits) {
  using namespace rocjitsu::amdhsa;
  const CuMaskPlacementCase &test = GetParam();
  const bool rdna = soc_->arch() == rocjitsu::IsaFamily::Rdna4;
  const uint32_t wave_size = rdna ? 32u : 64u;
  const uint32_t workgroups = test.bit < 0 ? 256u : 8u;
  constexpr uint64_t kKernelAddress = 0x10000;
  alignas(4096) std::array<uint8_t, 4096> code{};
  kernel_descriptor_t kd{};
  kd.kernel_code_entry_byte_offset = sizeof(kd);
  // GFX12 limits one workgroup to 64 KiB, including in WGP mode.
  kd.group_segment_fixed_size = (rdna ? 64u : 128u) * 1024;
  RJ_AMDHSA_BITS_SET(kd.kernel_code_properties, KERNEL_CODE_PROPERTY_ENABLE_WAVEFRONT_SIZE32, rdna);
  RJ_AMDHSA_BITS_SET(kd.compute_pgm_rsrc1, COMPUTE_PGM_RSRC1_WGP_MODE, rdna);
  std::memcpy(code.data(), &kd, sizeof(kd));
  util::FailureOr<uint32_t> maybe_s_endpgm = rocjitsu::build_s_endpgm(soc_->arch());
  ASSERT_TRUE(maybe_s_endpgm.succeeded());
  const uint32_t endpgm = maybe_s_endpgm.value();
  std::memcpy(code.data() + sizeof(kd), &endpgm, sizeof(endpgm));
  auto *process = driver_->find_process(driver_->local_process_id()).get();
  ASSERT_NE(process, nullptr);
  process->map_pages(kKernelAddress, code.data(), code.size());

  alignas(4096) std::array<hsa_kernel_dispatch_packet_t, 64> ring{};
  // Idle publication reads queue_inactive_signal relative to write_dispatch_id.
  alignas(4096) amd_queue_t descriptor{};
  process->map_pages(reinterpret_cast<uint64_t>(&descriptor), &descriptor, sizeof(descriptor));
  auto &read_id = const_cast<uint64_t &>(descriptor.read_dispatch_id);
  auto &write_id = const_cast<uint64_t &>(descriptor.write_dispatch_id);
  kfd_ioctl_create_queue_args queue{};
  queue.gpu_id = rdna ? 8716u : kGpuId;
  queue.queue_type = KFD_IOC_QUEUE_TYPE_COMPUTE_AQL;
  queue.ring_base_address = reinterpret_cast<uint64_t>(ring.data());
  queue.ring_size = sizeof(ring);
  queue.read_pointer_address = reinterpret_cast<uint64_t>(&read_id);
  queue.write_pointer_address = reinterpret_cast<uint64_t>(&write_id);
  queue.queue_percentage = 100;
  ASSERT_EQ(driver_->ioctl(AMDKFD_IOC_CREATE_QUEUE, &queue), 0);
  void *doorbell = driver_->mmap(nullptr, 4096, PROT_READ | PROT_WRITE, MAP_SHARED,
                                 static_cast<off_t>(queue.doorbell_offset));
  ASSERT_NE(doorbell, MAP_FAILED);

  // RDNA masks enable adjacent CU pairs across SEs and SHs.
  // CDNA4 bits 0/1 select different XCDs; an all-ones mask must exclude the
  // ninth CU in each SE, beyond the device's advertised 256 active CUs.
  std::array<uint32_t, 8> mask{};
  if (test.bit < 0) {
    mask.fill(UINT32_MAX);
  } else {
    mask[test.bit / 32] = (rdna ? 3u : 1u) << (test.bit % 32);
  }
  if (test.unpaired_bit >= 0) {
    mask[test.unpaired_bit / 32] |= 3u << (test.unpaired_bit % 32);
  }
  kfd_ioctl_set_cu_mask_args args{};
  args.queue_id = queue.queue_id;
  args.num_cu_mask = mask.size() * 32;
  args.cu_mask_ptr = reinterpret_cast<uint64_t>(mask.data());
  ASSERT_EQ(driver_->ioctl(AMDKFD_IOC_SET_CU_MASK, &args), 0);

  if (rdna) {
    // Reject either half of a pair, including bits beyond the active CUs.
    // The dispatch below must still use the last successful mask.
    for (uint32_t bit : {0u, static_cast<uint32_t>(test.bit), 254u}) {
      for (uint32_t half : {1u, 2u}) {
        SCOPED_TRACE(bit);
        SCOPED_TRACE(half);
        mask.fill(0);
        mask[bit / 32] = half << (bit % 32);
        EXPECT_EQ(driver_->ioctl(AMDKFD_IOC_SET_CU_MASK, &args), -EINVAL);
      }
    }
  }
  if (test.rejected_bit >= 0) {
    // Whole mask pairs that split a WGP-mode pair, or select only compute
    // units without one, are rejected too.
    mask.fill(0);
    mask[test.rejected_bit / 32] = 3u << (test.rejected_bit % 32);
    EXPECT_EQ(driver_->ioctl(AMDKFD_IOC_SET_CU_MASK, &args), -EINVAL);
  }

  auto &packet = ring[0];
  packet.setup = 1;
  packet.workgroup_size_x = wave_size;
  packet.workgroup_size_y = packet.workgroup_size_z = 1;
  packet.grid_size_x = workgroups * wave_size;
  packet.grid_size_y = packet.grid_size_z = 1;
  packet.kernel_object = kKernelAddress;
  std::atomic_ref<uint16_t>(packet.header)
      .store(HSA_PACKET_TYPE_KERNEL_DISPATCH, std::memory_order_release);
  std::atomic_ref<uint64_t>(write_id).store(1, std::memory_order_release);
  std::atomic_ref<uint64_t>(*static_cast<uint64_t *>(doorbell)).store(0, std::memory_order_release);

  // Exercise the real host-polled KFD path. A direct event injection can run
  // before the monitor has changed last_doorbell from its UINT64_MAX sentinel,
  // in which case the CP must (correctly) treat the queue as unpublished. Give
  // the monitor wall-clock opportunities to observe the release-store while
  // continuing to drain the simulated work it schedules.
  for (unsigned i = 0;
       i < 2000 && std::atomic_ref<uint64_t>(read_id).load(std::memory_order_acquire) != 1; ++i) {
    (void)engine_->step();
    std::this_thread::sleep_for(std::chrono::microseconds(50));
  }
  EXPECT_EQ(std::atomic_ref<uint64_t>(read_id).load(std::memory_order_acquire), 1u);
  for (unsigned i = 0; i < 200; ++i) {
    (void)engine_->step();
  }
  uint64_t dispatched = 0;
  for (uint32_t xcd = 0; xcd < soc_->num_xcds(); ++xcd) {
    auto *chiplet = soc_->xcd(xcd);
    dispatched += chiplet->command_processor()->dispatched_workgroups();
    for (uint32_t se = 0; se < chiplet->num_shader_engines(); ++se) {
      auto *shader = chiplet->shader_engine(se);
      for (uint32_t cu = 0; cu < shader->num_compute_units(); ++cu) {
        const bool selected = test.bit < 0 ? cu < 8
                                           : xcd == test.xcd && se == test.se &&
                                                 (cu == test.cu || (rdna && cu == test.cu + 1));
        EXPECT_EQ(shader->compute_unit(cu)->cycle_count() > 0, selected)
            << "XCD=" << xcd << " SE=" << se << " CU=" << cu;
      }
    }
  }
  EXPECT_EQ(dispatched, workgroups);
  kfd_ioctl_destroy_queue_args destroy{};
  destroy.queue_id = queue.queue_id;
  ASSERT_EQ(driver_->ioctl(AMDKFD_IOC_DESTROY_QUEUE, &destroy), 0);
  // The driver retains doorbell mappings until process teardown in TearDown().
  process->unmap_pages(kKernelAddress, code.size());
  process->unmap_pages(reinterpret_cast<uint64_t>(&descriptor), sizeof(descriptor));
}

INSTANTIATE_TEST_SUITE_P(
    KfdMasks, KfdCuMaskPlacementTest,
    ::testing::Values(CuMaskPlacementCase{"gfx950_mi350x.json", 0, 0, 0, 0},
                      CuMaskPlacementCase{"gfx950_mi350x.json", 1, 1, 0, 0},
                      CuMaskPlacementCase{"gfx950_mi350x.json", -1, 0, 0, 0},
                      CuMaskPlacementCase{"gfx1201_r9700.json", 8, 0, 0, 8},
                      CuMaskPlacementCase{"gfx1201_r9700.json", 18, 0, 1, 2},
                      CuMaskPlacementCase{"gfx1201_r9700.json", 8, 0, 0, 8, 8},
                      CuMaskPlacementCase{"gfx1201_r9700.json", 0, 0, 0, 0, 9, 8},
                      CuMaskPlacementCase{"gfx1201_r9700.json", 0, 0, 0, 0, 8, 8, true},
                      // Bits 10 and 11 enable CUs 8 and 9 of XCD 1's first
                      // shader engine, which are single-CU WGPs.
                      CuMaskPlacementCase{"gfx1201_r9700.json", 0, 0, 0, 0, 8, -1, true, true,
                                          10}));

/// gfx1201 with two XCDs, each of one shader engine.
class KfdTwoXcdRdna4Test : public KfdIoctlTest {
protected:
  /// A compute unit, or a range of them, each with @p wave_slots wave slots,
  /// VGPR blocks @p vgprs wide and @p lds_kb KiB of LDS.
  static std::string cu(const std::string &name, uint32_t wave_slots = 32, uint32_t vgprs = 256,
                        uint32_t lds_kb = 64) {
    return R"({"name": ")" + name + R"(", "type": "compute_unit", "config": [
        {"key": "num_wf_slots", "value": ")" +
           std::to_string(wave_slots) + R"("},
        {"key": "sgprs_per_wf", "value": "128"}, {"key": "vgprs_per_wf", "value": ")" +
           std::to_string(vgprs) + R"("},
        {"key": "lds_size_kb", "value": ")" +
           std::to_string(lds_kb) + R"("}]})";
  }

  static std::string wgp(const std::string &name, const std::string &cus) {
    return R"({"name": ")" + name + R"(", "type": "wgp", "children": [)" + cus + "]}";
  }

  /// Loads the SoC whose XCDs hold @p xcd0 and @p xcd1 in their shader engine,
  /// split evenly into @p arrays_per_engine shader arrays.
  void SetUpXcds(const std::string &xcd0, const std::string &xcd1, uint32_t cus_per_xcd,
                 uint32_t arrays_per_engine = 1) {
    std::ifstream input(std::string(CONFIG_DIR) + "/gfx1201_r9700.json");
    std::string json{std::istreambuf_iterator<char>(input), std::istreambuf_iterator<char>()};
    const auto xcd = [&](const std::string &name, const std::string &children) {
      return R"({"name": ")" + name + R"(", "type": "xcd", "children": [
          {"name": "l2", "type": "l2_cache"}, {"name": "cp", "type": "command_processor"},
          {"name": "se0", "type": "shader_engine", "children": [)" +
             children + "]}]}";
    };
    const size_t topology = json.find(R"("topology")");
    ASSERT_NE(topology, std::string::npos);
    json = json.substr(0, topology) + R"("topology": {"root": {"name": "soc", "type": "soc",
        "children": [{"name": "vram", "type": "gpu_memory"}, )" +
           xcd("xcd0", xcd0) + ", " + xcd("xcd1", xcd1) + R"(]}, "links": []}})";
    const auto replace = [&](std::string_view from, const std::string &to) {
      const size_t at = json.find(from);
      ASSERT_NE(at, std::string::npos) << from;
      json.replace(at, from.size(), to);
    };
    replace(R"("num_shader_engines": 4)", R"("num_shader_engines": 1)");
    replace(R"("num_shader_arrays_per_engine": 2)",
            std::format(R"("num_shader_arrays_per_engine": {})", arrays_per_engine));
    replace(R"("num_cu_per_sh": 8)",
            std::format(R"("num_cu_per_sh": {})", cus_per_xcd / arrays_per_engine));
    // Two SIMDs in each compute unit of the two XCDs.
    replace(R"("simd_count": 128)", std::format(R"("simd_count": {})", 2 * 2 * cus_per_xcd));
    ASSERT_FALSE(HasFatalFailure());
    ASSERT_TRUE(config_.initialize("rocjitsu-two-xcd-rdna4-config-"));
    ASSERT_TRUE(config_.write(json));
    SetUpWithConfig(config_.path());
  }

  /// A wave32 dispatch, in WGP mode unless @c wgp_mode is false, of a kernel
  /// that only ends, of register_overlap_kernel() or of
  /// scratch_round_trip_kernel().
  struct WgpDispatch {
    uint32_t workgroups = 2;
    uint32_t workgroup_size = 32;
    uint32_t lds_bytes = 0;
    /// Private segment bytes per lane, provisioned in the queue's scratch.
    uint32_t private_bytes = 0;
    /// The queue's COMPUTE_TMPRING_SIZE.WAVES when the kernel uses scratch.
    uint32_t tmpring_waves = 0;
    /// Low word of the queue's CU mask, or 0 to leave the queue unmasked.
    uint32_t cu_mask = 0;
    /// VGPRs each wave requests, a multiple of 8, or 0 for the fewest.
    uint32_t vgprs = 0;
    /// Run register_overlap_kernel(), which needs 184 VGPRs.
    bool overlap_kernel = false;
    /// Run scratch_round_trip_kernel(), which needs 4 private bytes per lane.
    bool scratch_kernel = false;
    bool wgp_mode = true;
    /// Low words of CU masks to set after @c cu_mask, in order, each with the
    /// result its AMDKFD_IOC_SET_CU_MASK call must return.
    std::vector<std::pair<uint32_t, int>> cu_masks = {};
    /// Precede the kernel with an AQL barrier-AND packet, then set these CU
    /// masks, each with the result its call must return, once the barrier
    /// has completed and the queue has had time to dispatch the kernel.
    std::optional<std::vector<std::pair<uint32_t, int>>> cu_masks_after_barrier = {};
  };

  struct OwnerResult {
    uint64_t read_id = 0;
    bool faulted = false;
    /// The workgroups each XCD dispatched.
    std::vector<uint64_t> workgroups_per_xcd;
    /// The completion signal's value, which starts at 1.
    uint64_t signal = 1;
    /// What register_overlap_kernel() or scratch_round_trip_kernel() stored
    /// for each work-item.
    std::vector<uint32_t> output;
    /// With @c cu_masks_after_barrier, the barrier's completion signal, which
    /// starts at 1, and the queue's read ID and the workgroups each XCD
    /// dispatched before those masks were set.
    uint64_t barrier_signal = 1;
    uint64_t read_id_before_masks = 0;
    std::vector<uint64_t> workgroups_before_masks;
  };

  /// A kernel that stores, for each work-item of the grid, its flat ID plus 1
  /// at that index of the array that its first kernel argument points to.
  /// @details Each lane writes the value to v180 and v52, waits at a
  /// workgroup barrier, and stores the value plus v180 minus v52. A wave whose
  /// VGPR block is 128 wide addresses the next wave's v52 as its own v180, so
  /// the result is wrong if a CU with narrower blocks runs the workgroup.
  /// Workgroups have 128 lanes.
  static std::vector<uint32_t> register_overlap_kernel() {
    namespace rdna4 = rocjitsu::rdna4;
    constexpr uint16_t kVgpr = 256;        // Source operand selector of v0.
    constexpr uint8_t kTtmp9 = 117;        // Workgroup ID X on RDNA4.
    constexpr uint16_t kInlineInt = 128;   // Source operand selector of the integer 0.
    constexpr uint8_t kInlineMinus1 = 193; // Source operand selector of the integer -1.
    std::vector<uint32_t> code;
    const auto append = [&](const auto &words) {
      code.insert(code.end(), words.begin(), words.end());
    };
    // s[4:5] = output address.
    append(rdna4::build_smem(
        rdna4::kSLoadB64Smem,
        {.sbase = 0, .sdata = 4, .soffset = rocjitsu::amdgpu::kModernNullSelector}));
    append(rdna4::build_sopp(rdna4::kSWaitKmcntSopp, {.simm16 = 0}));
    // v1 = flat ID = workgroup ID * 128 + v0. v2 = v1 + 1.
    append(rdna4::build_sop2(rdna4::kSLshlB32Sop2,
                             {.ssrc0 = kTtmp9, .ssrc1 = kInlineInt + 7, .sdst = 6}));
    append(rdna4::build_vop2(rdna4::kVAddNcU32Vop2, {.src0 = 6, .vsrc1 = 0, .vdst = 1}));
    append(
        rdna4::build_vop2(rdna4::kVAddNcU32Vop2, {.src0 = kInlineInt + 1, .vsrc1 = 1, .vdst = 2}));
    append(rdna4::build_vop1(rdna4::kVMovB32Vop1, {.src0 = kVgpr + 2, .vdst = 180}));
    append(rdna4::build_vop1(rdna4::kVMovB32Vop1, {.src0 = kVgpr + 2, .vdst = 52}));
    // Every wave of the workgroup has written both registers past this point.
    append(rdna4::build_sop1(rdna4::kSBarrierSignalSop1, {.ssrc0 = kInlineMinus1}));
    append(rdna4::build_sopp(rdna4::kSBarrierWaitSopp, {.simm16 = 0xffff}));
    // v3 = v180 - v52 + v2. v4 = v1 * 4.
    append(rdna4::build_vop2(rdna4::kVSubNcU32Vop2, {.src0 = kVgpr + 180, .vsrc1 = 52, .vdst = 3}));
    append(rdna4::build_vop2(rdna4::kVAddNcU32Vop2, {.src0 = kVgpr + 3, .vsrc1 = 2, .vdst = 3}));
    append(rdna4::build_vop2(rdna4::kVLshlrevB32Vop2,
                             {.src0 = kInlineInt + 2, .vsrc1 = 1, .vdst = 4}));
    append(
        rdna4::build_vglobal(rdna4::kGlobalStoreB32Vglobal, {.saddr = 4, .vsrc = 3, .vaddr = 4}));
    append(rdna4::build_sopp(rdna4::kSEndpgmSopp));
    return code;
  }

  /// A kernel that keeps each work-item's flat ID plus 1 in its private
  /// memory while every lane of the grid stores its own, then stores what it
  /// reloads at that index of the array that its first kernel argument
  /// points to.
  /// @details Each lane stores the value to scratch, writes it back to the
  /// device and adds 1 to the counter at kernel argument byte 16. It waits
  /// until the counter reaches the second kernel argument, the grid's lane
  /// count, then invalidates its caches and reloads the value. Two waves that
  /// share a scratch slot overwrite each other's values before either
  /// reloads. Workgroups have 128 lanes; waves use VGPRs 0 to 7.
  static std::vector<uint32_t> scratch_round_trip_kernel() {
    namespace rdna4 = rocjitsu::rdna4;
    constexpr uint8_t kTtmp9 = 117;      // Workgroup ID X on RDNA4.
    constexpr uint16_t kInlineInt = 128; // Source operand selector of the integer 0.
    constexpr uint8_t kNull = rocjitsu::amdgpu::kModernNullSelector;
    constexpr uint8_t kScopeDevice = 2;
    constexpr uint32_t kCounterOffset = 16;
    std::vector<uint32_t> code;
    const auto append = [&](const auto &words) {
      code.insert(code.end(), words.begin(), words.end());
    };
    // s[4:5] = output address. s6 = lanes in the grid.
    append(rdna4::build_smem(rdna4::kSLoadB128Smem, {.sbase = 0, .sdata = 4, .soffset = kNull}));
    append(rdna4::build_sopp(rdna4::kSWaitKmcntSopp, {.simm16 = 0}));
    // v1 = flat ID = workgroup ID * 128 + v0. v2 = v1 + 1. v6 = 0. v7 = 1.
    append(rdna4::build_sop2(rdna4::kSLshlB32Sop2,
                             {.ssrc0 = kTtmp9, .ssrc1 = kInlineInt + 7, .sdst = 8}));
    append(rdna4::build_vop2(rdna4::kVAddNcU32Vop2, {.src0 = 8, .vsrc1 = 0, .vdst = 1}));
    append(
        rdna4::build_vop2(rdna4::kVAddNcU32Vop2, {.src0 = kInlineInt + 1, .vsrc1 = 1, .vdst = 2}));
    append(rdna4::build_vop1(rdna4::kVMovB32Vop1, {.src0 = kInlineInt, .vdst = 6}));
    append(rdna4::build_vop1(rdna4::kVMovB32Vop1, {.src0 = kInlineInt + 1, .vdst = 7}));
    // Store v2 to private memory and write it back to the device.
    append(rdna4::build_vscratch(rdna4::kScratchStoreB32Vscratch, {.saddr = kNull, .vsrc = 2}));
    append(rdna4::build_sopp(rdna4::kSWaitStorecntSopp, {.simm16 = 0}));
    append(rdna4::build_vglobal(rdna4::kGlobalWbVglobal, {.scope = kScopeDevice}));
    append(rdna4::build_sopp(rdna4::kSWaitStorecntSopp, {.simm16 = 0}));
    // Count this lane, then poll the counter until it reaches s6.
    append(rdna4::build_vglobal(
        rdna4::kGlobalAtomicAddU32Vglobal,
        {.saddr = 0, .scope = kScopeDevice, .vsrc = 7, .vaddr = 6, .ioffset = kCounterOffset}));
    append(rdna4::build_sopp(rdna4::kSWaitStorecntSopp, {.simm16 = 0}));
    const size_t poll = code.size();
    append(rdna4::build_vglobal(rdna4::kGlobalAtomicAddU32Vglobal, {.saddr = 0,
                                                                    .vdst = 5,
                                                                    .scope = kScopeDevice,
                                                                    .th = 1,
                                                                    .vsrc = 6,
                                                                    .vaddr = 6,
                                                                    .ioffset = kCounterOffset}));
    append(rdna4::build_sopp(rdna4::kSWaitLoadcntSopp, {.simm16 = 0}));
    // VCC = lanes that read a count below s6.
    append(rdna4::build_vopc(rdna4::kVCmpGtU32Vopc, {.src0 = 6, .vsrc1 = 5}));
    const auto back =
        static_cast<int16_t>(static_cast<int64_t>(poll) - static_cast<int64_t>(code.size() + 1));
    append(rdna4::build_sopp(rdna4::kSCbranchVccnzSopp, {.simm16 = static_cast<uint16_t>(back)}));
    // Drop cached copies of private memory, then reload v2 into v3.
    append(rdna4::build_vglobal(rdna4::kGlobalInvVglobal, {.scope = kScopeDevice}));
    append(rdna4::build_sopp(rdna4::kSWaitLoadcntSopp, {.simm16 = 0}));
    append(rdna4::build_vscratch(rdna4::kScratchLoadB32Vscratch, {.saddr = kNull, .vdst = 3}));
    append(rdna4::build_sopp(rdna4::kSWaitLoadcntSopp, {.simm16 = 0}));
    // v4 = v1 * 4.
    append(rdna4::build_vop2(rdna4::kVLshlrevB32Vop2,
                             {.src0 = kInlineInt + 2, .vsrc1 = 1, .vdst = 4}));
    append(
        rdna4::build_vglobal(rdna4::kGlobalStoreB32Vglobal, {.saddr = 4, .vsrc = 3, .vaddr = 4}));
    append(rdna4::build_sopp(rdna4::kSEndpgmSopp));
    return code;
  }

  /// Runs @p dispatch once on a queue owned by each XCD in turn.
  void RunOnEachOwner(const WgpDispatch &dispatch, std::vector<OwnerResult> &results) {
    using namespace rocjitsu::amdhsa;
    constexpr uint32_t kWaveSize = 32;
    constexpr uint64_t kKernelAddress = 0x10000;
    // Each wave's private bytes take one 256-byte COMPUTE_TMPRING_SIZE.WAVESIZE unit.
    constexpr uint32_t kWaveScratchBytes = 256;
    alignas(4096) std::array<uint8_t, 4096> code{};
    alignas(4096) std::array<uint8_t, 16 * 4096> scratch{};
    kernel_descriptor_t kd{};
    kd.kernel_code_entry_byte_offset = sizeof(kd);
    kd.group_segment_fixed_size = dispatch.lds_bytes;
    kd.private_segment_fixed_size = dispatch.private_bytes;
    RJ_AMDHSA_BITS_SET(kd.kernel_code_properties, KERNEL_CODE_PROPERTY_ENABLE_WAVEFRONT_SIZE32, 1);
    RJ_AMDHSA_BITS_SET(kd.compute_pgm_rsrc1, COMPUTE_PGM_RSRC1_WGP_MODE, dispatch.wgp_mode);
    if (dispatch.vgprs != 0) {
      ASSERT_EQ(dispatch.vgprs % 8, 0u);
      RJ_AMDHSA_BITS_SET(kd.compute_pgm_rsrc1, COMPUTE_PGM_RSRC1_GRANULATED_WORKITEM_VGPR_COUNT,
                         dispatch.vgprs / 8 - 1);
    }
    std::vector<uint32_t> instructions;
    if (dispatch.overlap_kernel) {
      ASSERT_EQ(dispatch.workgroup_size, 128u);
      ASSERT_GE(dispatch.vgprs, 184u);
      RJ_AMDHSA_BITS_SET(kd.kernel_code_properties,
                         KERNEL_CODE_PROPERTY_ENABLE_SGPR_KERNARG_SEGMENT_PTR, 1);
      RJ_AMDHSA_BITS_SET(kd.compute_pgm_rsrc2, COMPUTE_PGM_RSRC2_USER_SGPR_COUNT, 2);
      RJ_AMDHSA_BITS_SET(kd.compute_pgm_rsrc2, COMPUTE_PGM_RSRC2_ENABLE_SGPR_WORKGROUP_ID_X, 1);
      instructions = register_overlap_kernel();
    } else if (dispatch.scratch_kernel) {
      ASSERT_EQ(dispatch.workgroup_size, 128u);
      ASSERT_EQ(dispatch.private_bytes, 4u);
      RJ_AMDHSA_BITS_SET(kd.kernel_code_properties,
                         KERNEL_CODE_PROPERTY_ENABLE_SGPR_KERNARG_SEGMENT_PTR, 1);
      RJ_AMDHSA_BITS_SET(kd.compute_pgm_rsrc2, COMPUTE_PGM_RSRC2_ENABLE_PRIVATE_SEGMENT, 1);
      RJ_AMDHSA_BITS_SET(kd.compute_pgm_rsrc2, COMPUTE_PGM_RSRC2_USER_SGPR_COUNT, 2);
      RJ_AMDHSA_BITS_SET(kd.compute_pgm_rsrc2, COMPUTE_PGM_RSRC2_ENABLE_SGPR_WORKGROUP_ID_X, 1);
      instructions = scratch_round_trip_kernel();
    } else {
      util::FailureOr<uint32_t> maybe_s_endpgm = rocjitsu::build_s_endpgm(soc_->arch());
      ASSERT_TRUE(maybe_s_endpgm.succeeded());
      instructions.push_back(maybe_s_endpgm.value());
    }
    ASSERT_LE(sizeof(kd) + instructions.size() * sizeof(uint32_t), code.size());
    std::memcpy(code.data(), &kd, sizeof(kd));
    std::memcpy(code.data() + sizeof(kd), instructions.data(),
                instructions.size() * sizeof(uint32_t));
    auto *process = driver_->find_process(driver_->local_process_id()).get();
    ASSERT_NE(process, nullptr);
    process->map_pages(kKernelAddress, code.data(), code.size());
    // The kernel arguments, then the completion signal, which a dispatch
    // decrements from 1 to 0 once its whole grid has completed.
    alignas(4096) std::array<uint64_t, 512> arguments{};
    alignas(4096) std::array<uint32_t, 1024> output{};
    const auto arguments_address = reinterpret_cast<uint64_t>(arguments.data());
    const auto output_address = reinterpret_cast<uint64_t>(output.data());
    const uint64_t signal_address = arguments_address + 64;
    const uint64_t barrier_signal_address = arguments_address + 128;
    const uint32_t lanes = dispatch.workgroups * dispatch.workgroup_size;
    const bool stores_output = dispatch.overlap_kernel || dispatch.scratch_kernel;
    if (stores_output) {
      ASSERT_LE(lanes, output.size());
    }
    process->map_pages(arguments_address, arguments.data(), sizeof(arguments));
    process->map_pages(output_address, output.data(), sizeof(output));
    ASSERT_EQ(soc_->num_xcds(), 2u);
    const auto scratch_address = reinterpret_cast<uint64_t>(scratch.data());
    if (dispatch.private_bytes != 0) {
      // Each XCD's engine has its own tmpring_waves scratch IDs.
      ASSERT_LE(dispatch.private_bytes * kWaveSize, kWaveScratchBytes);
      ASSERT_LE(soc_->num_xcds() * dispatch.tmpring_waves * kWaveScratchBytes, scratch.size());
      process->map_pages(scratch_address, scratch.data(), scratch.size());
    }

    // Successive queues of a process alternate their owning XCD.
    for (uint32_t owner = 0; owner < soc_->num_xcds(); ++owner) {
      SCOPED_TRACE(owner);
      alignas(4096) std::array<hsa_kernel_dispatch_packet_t, 64> ring{};
      alignas(4096) amd_queue_v2_t descriptor{};
      if (dispatch.private_bytes != 0) {
        descriptor.scratch_backing_memory_location = scratch_address;
        descriptor.compute_tmpring_size =
            dispatch.tmpring_waves | ((kWaveScratchBytes / 256) << 12);
      }
      process->map_pages(reinterpret_cast<uint64_t>(&descriptor), &descriptor, sizeof(descriptor));
      auto &read_id = const_cast<uint64_t &>(descriptor.read_dispatch_id);
      auto &write_id = const_cast<uint64_t &>(descriptor.write_dispatch_id);
      kfd_ioctl_create_queue_args queue{};
      queue.gpu_id = 8716u;
      queue.queue_type = KFD_IOC_QUEUE_TYPE_COMPUTE_AQL;
      queue.ring_base_address = reinterpret_cast<uint64_t>(ring.data());
      queue.ring_size = sizeof(ring);
      queue.read_pointer_address = reinterpret_cast<uint64_t>(&read_id);
      queue.write_pointer_address = reinterpret_cast<uint64_t>(&write_id);
      queue.queue_percentage = 100;
      ASSERT_EQ(driver_->ioctl(AMDKFD_IOC_CREATE_QUEUE, &queue), 0);
      void *doorbell = driver_->mmap(nullptr, 4096, PROT_READ | PROT_WRITE, MAP_SHARED,
                                     static_cast<off_t>(queue.doorbell_offset));
      ASSERT_NE(doorbell, MAP_FAILED);
      if (dispatch.cu_mask != 0) {
        std::array<uint32_t, 8> mask{dispatch.cu_mask};
        kfd_ioctl_set_cu_mask_args args{};
        args.queue_id = queue.queue_id;
        args.num_cu_mask = mask.size() * 32;
        args.cu_mask_ptr = reinterpret_cast<uint64_t>(mask.data());
        ASSERT_EQ(driver_->ioctl(AMDKFD_IOC_SET_CU_MASK, &args), 0);
      }
      const auto set_cu_masks = [&](const std::vector<std::pair<uint32_t, int>> &masks) {
        for (const auto &[word, expected] : masks) {
          SCOPED_TRACE(word);
          std::array<uint32_t, 8> mask{word};
          kfd_ioctl_set_cu_mask_args args{};
          args.queue_id = queue.queue_id;
          args.num_cu_mask = mask.size() * 32;
          args.cu_mask_ptr = reinterpret_cast<uint64_t>(mask.data());
          EXPECT_EQ(driver_->ioctl(AMDKFD_IOC_SET_CU_MASK, &args), expected);
        }
      };
      set_cu_masks(dispatch.cu_masks);
      const std::vector<uint64_t> before = soc_->dispatched_workgroups_per_xcd();

      output.fill(0);
      arguments.fill(0);
      arguments[0] = output_address;
      // The lane count scratch_round_trip_kernel() waits for.
      arguments[1] = lanes;
      arguments[(signal_address - arguments_address) / 8 + 1] = 1; // amd_signal_t::value
      arguments[(barrier_signal_address - arguments_address) / 8 + 1] = 1;
      const bool leading_barrier = dispatch.cu_masks_after_barrier.has_value();
      if (leading_barrier) {
        hsa_barrier_and_packet_t barrier{};
        barrier.completion_signal.handle = barrier_signal_address;
        std::memcpy(&ring[0], &barrier, sizeof(barrier));
        std::atomic_ref<uint16_t>(ring[0].header)
            .store(static_cast<uint16_t>(HSA_PACKET_TYPE_BARRIER_AND), std::memory_order_release);
      }
      const uint64_t packets = leading_barrier ? 2 : 1;
      auto &packet = ring[packets - 1];
      packet.setup = 1;
      packet.workgroup_size_x = static_cast<uint16_t>(dispatch.workgroup_size);
      packet.workgroup_size_y = packet.workgroup_size_z = 1;
      packet.grid_size_x = dispatch.workgroups * dispatch.workgroup_size;
      packet.grid_size_y = packet.grid_size_z = 1;
      packet.private_segment_size = dispatch.private_bytes;
      packet.kernel_object = kKernelAddress;
      packet.kernarg_address = reinterpret_cast<void *>(arguments_address);
      packet.completion_signal.handle = signal_address;
      std::atomic_ref<uint16_t>(packet.header)
          .store(static_cast<uint16_t>(
                     HSA_PACKET_TYPE_KERNEL_DISPATCH |
                     (HSA_FENCE_SCOPE_SYSTEM << HSA_PACKET_HEADER_SCACQUIRE_FENCE_SCOPE) |
                     (HSA_FENCE_SCOPE_SYSTEM << HSA_PACKET_HEADER_SCRELEASE_FENCE_SCOPE)),
                 std::memory_order_release);
      std::atomic_ref<uint64_t>(write_id).store(packets, std::memory_order_release);
      std::atomic_ref<uint64_t>(*static_cast<uint64_t *>(doorbell))
          .store(packets - 1, std::memory_order_release);
      const auto faulted = [&] {
        bool found = false;
        soc_->for_each_cp([&](rocjitsu::amdgpu::CommandProcessor *cp) {
          found |= cp->queue_faulted_for_test(queue.queue_id, driver_->local_process_id());
        });
        return found;
      };
      const uint32_t vmid = driver_->local_process_id();
      const auto signal = [&] { return vm_read64(signal_address + 8, vmid); };
      const auto barrier_signal = [&] { return vm_read64(barrier_signal_address + 8, vmid); };
      const auto step = [&] {
        (void)engine_->step();
        std::this_thread::sleep_for(std::chrono::microseconds(50));
      };
      OwnerResult &result = results.emplace_back();
      if (leading_barrier) {
        for (unsigned i = 0; i < 2000 && barrier_signal() != 0 && !faulted(); ++i) {
          step();
        }
        // Give the queue time to dispatch the kernel if its mask allows it.
        for (unsigned i = 0; i < 200 && signal() != 0 && !faulted(); ++i) {
          step();
        }
        result.barrier_signal = barrier_signal();
        result.read_id_before_masks =
            std::atomic_ref<uint64_t>(read_id).load(std::memory_order_acquire);
        const std::vector<uint64_t> now = soc_->dispatched_workgroups_per_xcd();
        for (size_t xcd = 0; xcd < now.size(); ++xcd) {
          result.workgroups_before_masks.push_back(now[xcd] - before[xcd]);
        }
        set_cu_masks(*dispatch.cu_masks_after_barrier);
      }
      for (unsigned i = 0;
           i < 2000 &&
           (std::atomic_ref<uint64_t>(read_id).load(std::memory_order_acquire) != packets ||
            signal() != 0) &&
           !faulted();
           ++i) {
        step();
      }

      result.read_id = std::atomic_ref<uint64_t>(read_id).load(std::memory_order_acquire);
      result.faulted = faulted();
      result.signal = signal();
      if (stores_output) {
        for (uint32_t lane = 0; lane < lanes; ++lane) {
          result.output.push_back(vm_read32(output_address + lane * sizeof(uint32_t), vmid));
        }
      }
      const std::vector<uint64_t> after = soc_->dispatched_workgroups_per_xcd();
      for (size_t xcd = 0; xcd < after.size(); ++xcd) {
        result.workgroups_per_xcd.push_back(after[xcd] - before[xcd]);
      }
      kfd_ioctl_destroy_queue_args destroy{};
      destroy.queue_id = queue.queue_id;
      EXPECT_EQ(driver_->ioctl(AMDKFD_IOC_DESTROY_QUEUE, &destroy), 0);
      process->unmap_pages(reinterpret_cast<uint64_t>(&descriptor), sizeof(descriptor));
    }
    if (dispatch.private_bytes != 0) {
      process->unmap_pages(scratch_address, scratch.size());
    }
    process->unmap_pages(output_address, sizeof(output));
    process->unmap_pages(arguments_address, sizeof(arguments));
    process->unmap_pages(kKernelAddress, code.size());
  }

  rocjitsu::test::ScopedTempFile config_;
};

struct WgpFanOutCase {
  bool xcd1_paired; // Otherwise XCD 1 holds two single-CU WGPs.
  bool masked;      // Enable every compute unit through the queue's CU mask.
  // Without LDS and with more workgroups, the grid resembles a vector add.
  uint32_t workgroups = 2;
  uint32_t lds_kb = 64;
};

void PrintTo(const WgpFanOutCase &test, std::ostream *out) {
  *out << (test.xcd1_paired ? "PairOnEachXcd" : "SingleCuWgpsOnXcd1")
       << (test.masked ? "_Masked" : "_Unmasked");
  if (test.workgroups != 2 || test.lds_kb != 64) {
    *out << "_" << test.workgroups << "Workgroups_" << test.lds_kb << "KiBLds";
  }
}

/// Two XCDs with two compute units each.
class KfdWgpFanOutTest : public KfdTwoXcdRdna4Test,
                         public ::testing::WithParamInterface<WgpFanOutCase> {
protected:
  void SetUp() override {
    SetUpXcds(cu("cu[0:2]"),
              GetParam().xcd1_paired ? cu("cu[0:2]")
                                     : wgp("wgp0", cu("cu0")) + ", " + wgp("wgp1", cu("cu1")),
              2);
  }
};

TEST_P(KfdWgpFanOutTest, WgpModeWorkRunsOnlyOnXcdsWithAPair) {
  const uint32_t workgroups = GetParam().workgroups;
  std::vector<OwnerResult> results;
  // Mask pairs 0-1 and 2-3 hold each XCD's two compute units.
  ASSERT_NO_FATAL_FAILURE(RunOnEachOwner({.workgroups = workgroups,
                                          .lds_bytes = GetParam().lds_kb * 1024,
                                          .cu_mask = GetParam().masked ? 0xfu : 0u},
                                         results));
  ASSERT_EQ(results.size(), 2u);
  for (uint32_t owner = 0; owner < results.size(); ++owner) {
    SCOPED_TRACE(owner);
    EXPECT_EQ(results[owner].read_id, 1u);
    EXPECT_FALSE(results[owner].faulted);
    // The owner fires the signal once the grid completes, even when its own
    // share is empty.
    EXPECT_EQ(results[owner].signal, 0u);
    // An XCD without a pair takes no share of the grid, whichever XCD owns it.
    const std::vector<uint64_t> &shares = results[owner].workgroups_per_xcd;
    ASSERT_EQ(shares.size(), 2u);
    EXPECT_EQ(shares[0], GetParam().xcd1_paired ? workgroups / 2 : workgroups);
    EXPECT_EQ(shares[1], GetParam().xcd1_paired ? workgroups / 2 : 0u);
  }
}

INSTANTIATE_TEST_SUITE_P(KfdMasks, KfdWgpFanOutTest,
                         ::testing::Values(WgpFanOutCase{true, false}, WgpFanOutCase{true, true},
                                           WgpFanOutCase{false, false}, WgpFanOutCase{false, true},
                                           WgpFanOutCase{false, false, 16, 0}));

struct WgpSamePairCase {
  enum class Limit : uint8_t {
    WaveSlots,  ///< XCD 1's paired compute units have 8 wave slots each.
    ScratchIds, ///< XCD 1's paired compute units have no scratch ID below the limit.
  };
  Limit limit;
  bool masked;           // Enable every compute unit through the queue's CU mask.
  bool xcd0_fits = true; // Otherwise XCD 0's compute units have 8 wave slots too.
};

void PrintTo(const WgpSamePairCase &test, std::ostream *out) {
  *out << (test.limit == WgpSamePairCase::Limit::WaveSlots ? "WaveSlots" : "ScratchIds")
       << (test.masked ? "_Masked" : "_Unmasked") << (test.xcd0_fits ? "" : "_NoXcdFits");
}

/// XCD 0 holds four compute units in two pairs. XCD 1 holds two single-CU WGPs
/// with 32 wave slots each, then a pair.
class KfdWgpSamePairTest : public KfdTwoXcdRdna4Test,
                           public ::testing::WithParamInterface<WgpSamePairCase> {
protected:
  void SetUp() override {
    const bool slot_limited = GetParam().limit == WgpSamePairCase::Limit::WaveSlots;
    SetUpXcds(cu("cu[0:4]", GetParam().xcd0_fits ? 32 : 8),
              wgp("wgp0", cu("cu0")) + ", " + wgp("wgp1", cu("cu1")) + ", " +
                  wgp("wgp2", cu("cu[2:4]", slot_limited ? 8 : 32)),
              4);
  }
};

TEST_P(KfdWgpSamePairTest, WgpModeWorkRunsOnlyOnXcdsWhosePairHoldsItsWaves) {
  // Each 512-lane workgroup has 16 waves, which run on one compute unit.
  WgpDispatch dispatch{
      .workgroups = 2, .workgroup_size = 512, .cu_mask = GetParam().masked ? 0xffu : 0u};
  if (GetParam().limit == WgpSamePairCase::Limit::ScratchIds) {
    // An XCD numbers its scratch IDs by compute unit, 32 to each, so the pair's
    // start at 64 and only XCD 0's first compute unit has IDs below 32.
    dispatch.private_bytes = 4;
    dispatch.tmpring_waves = 32;
  }
  std::vector<OwnerResult> results;
  ASSERT_NO_FATAL_FAILURE(RunOnEachOwner(dispatch, results));
  ASSERT_EQ(results.size(), 2u);
  for (uint32_t owner = 0; owner < results.size(); ++owner) {
    SCOPED_TRACE(owner);
    const std::vector<uint64_t> &shares = results[owner].workgroups_per_xcd;
    ASSERT_EQ(shares.size(), 2u);
    if (GetParam().xcd0_fits) {
      // Neither the single-CU WGPs nor XCD 1's pair can hold a workgroup, so
      // XCD 0 runs the grid, whichever XCD owns the queue.
      EXPECT_EQ(results[owner].read_id, 1u);
      EXPECT_FALSE(results[owner].faulted);
      EXPECT_EQ(results[owner].signal, 0u);
      EXPECT_EQ(shares[0], 2u);
      EXPECT_EQ(shares[1], 0u);
    } else {
      // Admission rejects a dispatch that no XCD can place and faults the queue.
      EXPECT_EQ(results[owner].read_id, 0u);
      EXPECT_TRUE(results[owner].faulted);
      EXPECT_EQ(results[owner].signal, 1u);
      EXPECT_EQ(shares[0], 0u);
      EXPECT_EQ(shares[1], 0u);
    }
  }
}

INSTANTIATE_TEST_SUITE_P(
    KfdMasks, KfdWgpSamePairTest,
    ::testing::Values(WgpSamePairCase{WgpSamePairCase::Limit::WaveSlots, false},
                      WgpSamePairCase{WgpSamePairCase::Limit::WaveSlots, true},
                      WgpSamePairCase{WgpSamePairCase::Limit::ScratchIds, false},
                      WgpSamePairCase{WgpSamePairCase::Limit::ScratchIds, true},
                      WgpSamePairCase{WgpSamePairCase::Limit::WaveSlots, false, false}));

struct WgpRegisterCase {
  enum class Layout : uint8_t {
    /// XCD 0 holds two pairs with 256-VGPR blocks. XCD 1 holds two single-CU
    /// WGPs with 256-VGPR blocks, then a pair with 128-VGPR blocks.
    NarrowPairAfterWideSingles,
    /// XCD 0 holds a pair with 256-VGPR blocks. XCD 1 holds a pair with
    /// 128-VGPR blocks, so a queue it owns sees no CU wider than that.
    NarrowXcd,
    /// XCD 0 holds a pair whose first CU has 128-VGPR blocks and whose second
    /// has 256-VGPR blocks. XCD 1 holds a pair with 128-VGPR blocks.
    OneWideHalf,
    /// Each XCD holds a pair with 128-VGPR blocks, so no CU can run the waves.
    NarrowEverywhere,
  };
  Layout layout;
  bool masked; // Enable every compute unit through the queue's CU mask.
};

void PrintTo(const WgpRegisterCase &test, std::ostream *out) {
  switch (test.layout) {
  case WgpRegisterCase::Layout::NarrowPairAfterWideSingles:
    *out << "NarrowPairAfterWideSingles";
    break;
  case WgpRegisterCase::Layout::NarrowXcd:
    *out << "NarrowXcd";
    break;
  case WgpRegisterCase::Layout::OneWideHalf:
    *out << "OneWideHalf";
    break;
  case WgpRegisterCase::Layout::NarrowEverywhere:
    *out << "NarrowEverywhere";
    break;
  }
  *out << (test.masked ? "_Masked" : "_Unmasked");
}

class KfdWgpRegisterTest : public KfdTwoXcdRdna4Test,
                           public ::testing::WithParamInterface<WgpRegisterCase> {
protected:
  void SetUp() override {
    switch (GetParam().layout) {
    case WgpRegisterCase::Layout::NarrowPairAfterWideSingles:
      SetUpXcds(cu("cu[0:4]"),
                wgp("wgp0", cu("cu0")) + ", " + wgp("wgp1", cu("cu1")) + ", " +
                    wgp("wgp2", cu("cu[2:4]", 32, 128)),
                4);
      break;
    case WgpRegisterCase::Layout::NarrowXcd:
      SetUpXcds(cu("cu[0:2]"), cu("cu[0:2]", 32, 128), 2);
      break;
    case WgpRegisterCase::Layout::OneWideHalf:
      SetUpXcds(wgp("wgp0", cu("cu0", 32, 128) + ", " + cu("cu1")), cu("cu[0:2]", 32, 128), 2);
      break;
    case WgpRegisterCase::Layout::NarrowEverywhere:
      SetUpXcds(cu("cu[0:2]", 32, 128), cu("cu[0:2]", 32, 128), 2);
      break;
    }
  }
};

TEST_P(KfdWgpRegisterTest, WgpModeWorkRunsOnlyOnCusWithWideEnoughRegisterBlocks) {
  // Each 128-lane workgroup has four waves, which run on one compute unit and
  // each address 184 VGPRs, more than a 128-VGPR block holds.
  const uint32_t mask =
      GetParam().layout == WgpRegisterCase::Layout::NarrowPairAfterWideSingles ? 0xffu : 0xfu;
  std::vector<OwnerResult> results;
  ASSERT_NO_FATAL_FAILURE(RunOnEachOwner({.workgroups = 2,
                                          .workgroup_size = 128,
                                          .cu_mask = GetParam().masked ? mask : 0u,
                                          .vgprs = 184,
                                          .overlap_kernel = true},
                                         results));
  ASSERT_EQ(results.size(), 2u);
  for (uint32_t owner = 0; owner < results.size(); ++owner) {
    SCOPED_TRACE(owner);
    const std::vector<uint64_t> &shares = results[owner].workgroups_per_xcd;
    ASSERT_EQ(shares.size(), 2u);
    if (GetParam().layout == WgpRegisterCase::Layout::NarrowEverywhere) {
      // Admission rejects a request wider than every CU's blocks and faults
      // the queue.
      EXPECT_EQ(results[owner].read_id, 0u);
      EXPECT_TRUE(results[owner].faulted);
      EXPECT_EQ(results[owner].signal, 1u);
      EXPECT_EQ(shares[0], 0u);
      EXPECT_EQ(shares[1], 0u);
      continue;
    }
    EXPECT_EQ(results[owner].read_id, 1u);
    EXPECT_FALSE(results[owner].faulted);
    EXPECT_EQ(results[owner].signal, 0u);
    // Only XCD 0 has a CU whose blocks are wide enough, whichever XCD owns
    // the queue, and with OneWideHalf its waves run only on the wide half.
    EXPECT_EQ(shares[0], 2u);
    EXPECT_EQ(shares[1], 0u);
    const std::vector<uint32_t> &output = results[owner].output;
    ASSERT_EQ(output.size(), 256u);
    uint32_t wrong = 0;
    for (uint32_t lane = 0; lane < output.size(); ++lane) {
      wrong += output[lane] != lane + 1;
    }
    EXPECT_EQ(wrong, 0u);
  }
}

INSTANTIATE_TEST_SUITE_P(
    KfdMasks, KfdWgpRegisterTest,
    ::testing::Values(WgpRegisterCase{WgpRegisterCase::Layout::NarrowPairAfterWideSingles, false},
                      WgpRegisterCase{WgpRegisterCase::Layout::NarrowPairAfterWideSingles, true},
                      WgpRegisterCase{WgpRegisterCase::Layout::NarrowXcd, false},
                      WgpRegisterCase{WgpRegisterCase::Layout::NarrowXcd, true},
                      WgpRegisterCase{WgpRegisterCase::Layout::OneWideHalf, false},
                      WgpRegisterCase{WgpRegisterCase::Layout::OneWideHalf, true},
                      WgpRegisterCase{WgpRegisterCase::Layout::NarrowEverywhere, false},
                      WgpRegisterCase{WgpRegisterCase::Layout::NarrowEverywhere, true}));

struct WgpOnePairCase {
  enum class Layout : uint8_t {
    /// XCD 0 holds a pair whose first CU has 8 wave slots and whose second has
    /// 32. XCD 1 holds two single-CU WGPs. Each workgroup has 16 waves.
    MixedSlotPair,
    /// Each XCD holds a pair. XCD 0's compute units have 64 KiB of LDS each and
    /// XCD 1's have 16 KiB. Each workgroup requests 64 KiB.
    SmallLdsXcd,
  };
  Layout layout;
  bool masked; // Enable every compute unit through the queue's CU mask.
};

void PrintTo(const WgpOnePairCase &test, std::ostream *out) {
  *out << (test.layout == WgpOnePairCase::Layout::MixedSlotPair ? "MixedSlotPair" : "SmallLdsXcd")
       << (test.masked ? "_Masked" : "_Unmasked");
}

/// Two XCDs with two compute units each, where only XCD 0 has a pair that can
/// hold a workgroup.
class KfdWgpOnePairTest : public KfdTwoXcdRdna4Test,
                          public ::testing::WithParamInterface<WgpOnePairCase> {
protected:
  void SetUp() override {
    if (GetParam().layout == WgpOnePairCase::Layout::MixedSlotPair) {
      SetUpXcds(wgp("wgp0", cu("cu0", 8) + ", " + cu("cu1")),
                wgp("wgp0", cu("cu0")) + ", " + wgp("wgp1", cu("cu1")), 2);
    } else {
      SetUpXcds(cu("cu[0:2]"), cu("cu[0:2]", 32, 256, 16), 2);
    }
  }
};

TEST_P(KfdWgpOnePairTest, OwnerSignalsCompletionWhenAnotherXcdRunsTheGrid) {
  WgpDispatch dispatch{.workgroups = 2, .cu_mask = GetParam().masked ? 0xfu : 0u};
  if (GetParam().layout == WgpOnePairCase::Layout::MixedSlotPair) {
    // Only the pair's second compute unit has slots for all 16 waves.
    dispatch.workgroup_size = 512;
  } else {
    // Only XCD 0's pair has 64 KiB of LDS.
    dispatch.lds_bytes = 64 * 1024;
  }
  std::vector<OwnerResult> results;
  ASSERT_NO_FATAL_FAILURE(RunOnEachOwner(dispatch, results));
  ASSERT_EQ(results.size(), 2u);
  for (uint32_t owner = 0; owner < results.size(); ++owner) {
    SCOPED_TRACE(owner);
    EXPECT_EQ(results[owner].read_id, 1u);
    EXPECT_FALSE(results[owner].faulted);
    // XCD 0 runs the grid, whichever XCD owns the queue. When XCD 1 owns it,
    // its own share is empty and it still fires the signal once XCD 0's
    // share completes.
    const std::vector<uint64_t> &shares = results[owner].workgroups_per_xcd;
    ASSERT_EQ(shares.size(), 2u);
    EXPECT_EQ(shares[0], 2u);
    EXPECT_EQ(shares[1], 0u);
    EXPECT_EQ(results[owner].signal, 0u);
  }
}

INSTANTIATE_TEST_SUITE_P(
    KfdMasks, KfdWgpOnePairTest,
    ::testing::Values(WgpOnePairCase{WgpOnePairCase::Layout::MixedSlotPair, false},
                      WgpOnePairCase{WgpOnePairCase::Layout::MixedSlotPair, true},
                      WgpOnePairCase{WgpOnePairCase::Layout::SmallLdsXcd, false},
                      WgpOnePairCase{WgpOnePairCase::Layout::SmallLdsXcd, true}));

/// XCD 0 holds two single-CU WGPs, then a pair whose compute units have 24
/// and 16 wave slots. XCD 1 holds four single-CU WGPs.
class KfdWgpMixedScratchPairTest : public KfdTwoXcdRdna4Test,
                                   public ::testing::WithParamInterface<bool> {
protected:
  void SetUp() override {
    SetUpXcds(wgp("wgp0", cu("cu0")) + ", " + wgp("wgp1", cu("cu1")) + ", " +
                  wgp("wgp2", cu("cu2", 24) + ", " + cu("cu3", 16)),
              wgp("wgp0", cu("cu0")) + ", " + wgp("wgp1", cu("cu1")) + ", " +
                  wgp("wgp2", cu("cu2")) + ", " + wgp("wgp3", cu("cu3")),
              4);
  }
};

TEST_P(KfdWgpMixedScratchPairTest, PairHalvesWithDifferentSlotCountsKeepTheirOwnScratch) {
  // Every compute unit of a shader engine owns its own range of scratch IDs,
  // whatever its wave slot count.
  soc_->for_each_cp([](rocjitsu::amdgpu::CommandProcessor *cp) {
    const auto &cus = cp->compute_units();
    for (size_t i = 0; i < cus.size(); ++i) {
      for (size_t j = i + 1; j < cus.size(); ++j) {
        if (cus[i]->shader_engine_id() != cus[j]->shader_engine_id()) {
          continue;
        }
        const uint32_t i_end = cus[i]->scratch_scoreboard_base() + cus[i]->scratch_slots_per_cu();
        const uint32_t j_end = cus[j]->scratch_scoreboard_base() + cus[j]->scratch_slots_per_cu();
        EXPECT_TRUE(i_end <= cus[j]->scratch_scoreboard_base() ||
                    j_end <= cus[i]->scratch_scoreboard_base())
            << cus[i]->name() << " and " << cus[j]->name();
      }
    }
  });
  // Each 128-lane workgroup has four waves, which run on one compute unit of
  // the pair, and a single-CU WGP holds none, so only XCD 0's pair runs the
  // grid. Its two workgroups run on different halves at once, and each wave
  // keeps its lanes' values in its own slice of the queue's scratch.
  std::vector<OwnerResult> results;
  ASSERT_NO_FATAL_FAILURE(RunOnEachOwner({.workgroups = 2,
                                          .workgroup_size = 128,
                                          .private_bytes = 4,
                                          .tmpring_waves = 128,
                                          .cu_mask = GetParam() ? 0xffu : 0u,
                                          .vgprs = 8,
                                          .scratch_kernel = true},
                                         results));
  ASSERT_EQ(results.size(), 2u);
  for (uint32_t owner = 0; owner < results.size(); ++owner) {
    SCOPED_TRACE(owner);
    EXPECT_EQ(results[owner].read_id, 1u);
    EXPECT_FALSE(results[owner].faulted);
    EXPECT_EQ(results[owner].signal, 0u);
    const std::vector<uint64_t> &shares = results[owner].workgroups_per_xcd;
    ASSERT_EQ(shares.size(), 2u);
    EXPECT_EQ(shares[0], 2u);
    EXPECT_EQ(shares[1], 0u);
    const std::vector<uint32_t> &output = results[owner].output;
    ASSERT_EQ(output.size(), 256u);
    uint32_t wrong = 0;
    for (uint32_t lane = 0; lane < output.size(); ++lane) {
      wrong += output[lane] != lane + 1;
    }
    EXPECT_EQ(wrong, 0u);
  }
}

INSTANTIATE_TEST_SUITE_P(KfdMasks, KfdWgpMixedScratchPairTest, ::testing::Bool(),
                         [](const ::testing::TestParamInfo<bool> &info) {
                           return info.param ? "Masked" : "Unmasked";
                         });

/// Each XCD holds a pair of compute units with 8 wave slots each, then one
/// with 32: a direct child of the shader engine on XCD 0 and a single-CU WGP on
/// XCD 1. The pairwise KFD mask walk cannot reach the third compute unit.
class KfdWgpTrailingCuTest : public KfdTwoXcdRdna4Test {
protected:
  void SetUp() override {
    const std::string pair = wgp("pair", cu("cu[0:2]", 8)) + ", ";
    SetUpXcds(pair + cu("cu2"), pair + wgp("single", cu("cu2")), 3);
  }
};

TEST_F(KfdWgpTrailingCuTest, UnreachableMaskBitsDoNotPauseTheQueue) {
  // Bits 4 and 5 are within the six advertised compute units, but name the
  // trailing ones. Bits 6 and 7 are past them.
  for (const uint32_t valid : {0x0fu, 0x03u}) {
    SCOPED_TRACE(valid);
    std::vector<OwnerResult> results;
    ASSERT_NO_FATAL_FAILURE(
        RunOnEachOwner({.cu_masks = {{0u, 0}, {0xc0u, 0}, {valid, 0}, {0x30u, -EINVAL}}}, results));
    ASSERT_EQ(results.size(), 2u);
    // The rejected mask leaves the previous one in place.
    const std::vector<uint64_t> expected =
        valid == 0x0f ? std::vector<uint64_t>{1, 1} : std::vector<uint64_t>{2, 0};
    for (uint32_t owner = 0; owner < results.size(); ++owner) {
      SCOPED_TRACE(owner);
      EXPECT_EQ(results[owner].read_id, 1u);
      EXPECT_FALSE(results[owner].faulted);
      EXPECT_EQ(results[owner].signal, 0u);
      EXPECT_EQ(results[owner].workgroups_per_xcd, expected);
    }
  }
}

TEST_F(KfdWgpTrailingCuTest, EmptyMaskDefersKernelDispatchesButNotBarriers) {
  // Bits 6 and 7 are past the six advertised compute units, so 0xc0 selects
  // none of them, as 0 does.
  for (const uint32_t empty : {0u, 0xc0u}) {
    SCOPED_TRACE(empty);
    std::vector<OwnerResult> results;
    ASSERT_NO_FATAL_FAILURE(RunOnEachOwner(
        {.cu_masks = {{empty, 0}}, .cu_masks_after_barrier = {{{0x0fu, 0}}}}, results));
    ASSERT_EQ(results.size(), 2u);
    for (uint32_t owner = 0; owner < results.size(); ++owner) {
      SCOPED_TRACE(owner);
      // The barrier completes while the kernel waits for a usable mask.
      EXPECT_EQ(results[owner].barrier_signal, 0u);
      EXPECT_EQ(results[owner].read_id_before_masks, 1u);
      EXPECT_EQ(results[owner].workgroups_before_masks, (std::vector<uint64_t>{0, 0}));
      EXPECT_EQ(results[owner].read_id, 2u);
      EXPECT_FALSE(results[owner].faulted);
      EXPECT_EQ(results[owner].signal, 0u);
      EXPECT_EQ(results[owner].workgroups_per_xcd, (std::vector<uint64_t>{1, 1}));
    }
  }
}

TEST_F(KfdWgpTrailingCuTest, HalfPairPastTheActiveCusRejectsTheMask) {
  // Bit 6 is past the six advertised compute units, but enables half of the
  // pair with bit 7, so the mask is rejected rather than read as empty.
  for (const uint32_t valid : {0x0fu, 0x03u}) {
    SCOPED_TRACE(valid);
    std::vector<OwnerResult> results;
    ASSERT_NO_FATAL_FAILURE(RunOnEachOwner({.cu_masks = {{valid, 0}, {0x40u, -EINVAL}}}, results));
    ASSERT_EQ(results.size(), 2u);
    // The rejected mask leaves the previous one in place.
    const std::vector<uint64_t> expected =
        valid == 0x0f ? std::vector<uint64_t>{1, 1} : std::vector<uint64_t>{2, 0};
    for (uint32_t owner = 0; owner < results.size(); ++owner) {
      SCOPED_TRACE(owner);
      EXPECT_EQ(results[owner].read_id, 1u);
      EXPECT_FALSE(results[owner].faulted);
      EXPECT_EQ(results[owner].signal, 0u);
      EXPECT_EQ(results[owner].workgroups_per_xcd, expected);
    }
  }
}

TEST_F(KfdWgpTrailingCuTest, MaskSelectingPairsCannotDropTrailingCus) {
  // A CU-mode workgroup of 16 waves fits only the trailing compute units, so
  // rejecting 0x3f must leave the queue unmasked.
  std::vector<OwnerResult> results;
  ASSERT_NO_FATAL_FAILURE(RunOnEachOwner(
      {.workgroup_size = 512, .wgp_mode = false, .cu_masks = {{0x3fu, -EINVAL}}}, results));
  ASSERT_EQ(results.size(), 2u);
  for (uint32_t owner = 0; owner < results.size(); ++owner) {
    SCOPED_TRACE(owner);
    EXPECT_EQ(results[owner].read_id, 1u);
    EXPECT_FALSE(results[owner].faulted);
    EXPECT_EQ(results[owner].signal, 0u);
    EXPECT_EQ(results[owner].workgroups_per_xcd, (std::vector<uint64_t>{1, 1}));
  }
}

/// Two XCDs whose shader engines each test supplies, running a CU-mode
/// dispatch of two workgroups that must place one on each XCD.
class KfdUnmappedCuMaskTest : public KfdTwoXcdRdna4Test {
protected:
  void SetUp() override {}

  void CheckBothOwners(const WgpDispatch &dispatch) {
    std::vector<OwnerResult> results;
    ASSERT_NO_FATAL_FAILURE(RunOnEachOwner(dispatch, results));
    ASSERT_EQ(results.size(), 2u);
    for (uint32_t owner = 0; owner < results.size(); ++owner) {
      SCOPED_TRACE(owner);
      EXPECT_EQ(results[owner].read_id, 1u);
      EXPECT_FALSE(results[owner].faulted);
      EXPECT_EQ(results[owner].signal, 0u);
      EXPECT_EQ(results[owner].workgroups_per_xcd, (std::vector<uint64_t>{1, 1}));
    }
  }
};

TEST_F(KfdUnmappedCuMaskTest, SingleCuPerXcdCannotBeSelectedByPairedMask) {
  const std::string single = wgp("single", cu("cu0"));
  ASSERT_NO_FATAL_FAILURE(SetUpXcds(single, single, 1));
  CheckBothOwners({.wgp_mode = false, .cu_masks = {{0x03u, -EINVAL}}});
}

TEST_F(KfdUnmappedCuMaskTest, MappedSinglesDoNotHideUnmappedTrailingCus) {
  // Bits 0-3 select each XCD's two single-CU WGPs. Bits 4 and 5 name the
  // trailing compute units.
  const std::string children =
      wgp("first", cu("cu0")) + ", " + wgp("second", cu("cu1")) + ", " + cu("cu2");
  ASSERT_NO_FATAL_FAILURE(SetUpXcds(children, children, 3));
  CheckBothOwners(
      {.wgp_mode = false, .cu_masks = {{0x0fu, 0}, {0x30u, -EINVAL}, {0x3fu, -EINVAL}}});
}

TEST_F(KfdUnmappedCuMaskTest, MaskPairsCannotCrossShaderArrayBoundaries) {
  // Each shader array holds a pair, then a compute unit. Only the last
  // compute unit of each XCD has the 16 wave slots this workgroup needs, and
  // no pair of mask bits reaches it.
  const std::string children = wgp("pair0", cu("cu[0:2]", 8)) + ", " + cu("cu2", 8) + ", " +
                               wgp("pair1", cu("cu[3:5]", 8)) + ", " + cu("cu5");
  ASSERT_NO_FATAL_FAILURE(SetUpXcds(children, children, 6, /*arrays_per_engine=*/2));
  CheckBothOwners({.workgroup_size = 512, .wgp_mode = false, .cu_masks = {{0xfffu, -EINVAL}}});
}

/// Two XCDs whose shader engines each test supplies as two shader arrays of
/// three compute units. The SPI pairs the compute units placed directly in an
/// engine within each array, as the KFD CU mask walks them.
class KfdWgpShaderArrayPairTest : public KfdTwoXcdRdna4Test {
protected:
  void SetUp() override {}

  /// Each array of @p xcd0 and @p xcd1 holds three compute units.
  void SetUpArrays(const std::string &xcd0, const std::string &xcd1) {
    SetUpXcds(xcd0, xcd1, 6, /*arrays_per_engine=*/2);
  }

  /// Expects @p dispatch to complete on a queue owned by each XCD in turn, with
  /// @p shares workgroups on each XCD.
  void ExpectCompletes(const WgpDispatch &dispatch, const std::vector<uint64_t> &shares) {
    std::vector<OwnerResult> results;
    ASSERT_NO_FATAL_FAILURE(RunOnEachOwner(dispatch, results));
    ASSERT_EQ(results.size(), 2u);
    for (uint32_t owner = 0; owner < results.size(); ++owner) {
      SCOPED_TRACE(owner);
      EXPECT_EQ(results[owner].read_id, 1u);
      EXPECT_FALSE(results[owner].faulted);
      EXPECT_EQ(results[owner].signal, 0u);
      EXPECT_EQ(results[owner].workgroups_per_xcd, shares);
    }
  }

  /// A declared pair, then a compute unit with 8 wave slots, all in the first
  /// array, then compute units 3 and 4 directly in the engine with 32 wave
  /// slots each and compute unit 5 with @p last_slots.
  static std::string direct_pair_in_second_array(uint32_t last_slots = 32) {
    return wgp("pair", cu("cu[0:2]", 8)) + ", " + cu("cu2", 8) + ", " + cu("cu[3:5]") + ", " +
           cu("cu5", last_slots);
  }
};

TEST_F(KfdWgpShaderArrayPairTest, UnmaskedWgpModeWorkRunsOnThePairInTheSecondArray) {
  // Compute units 2, 3 and 4 sit directly in the engine. Only compute unit 4
  // has the 16 wave slots each workgroup needs, and it pairs with 3 because a
  // pair cannot take 2 from the first array.
  const std::string children = wgp("pair", cu("cu[0:2]", 8)) + ", " + cu("cu[2:4]", 8) + ", " +
                               cu("cu4") + ", " + wgp("single", cu("cu5", 8));
  ASSERT_NO_FATAL_FAILURE(SetUpArrays(children, children));
  ExpectCompletes({.workgroups = 2, .workgroup_size = 512}, {1, 1});
}

TEST_F(KfdWgpShaderArrayPairTest, MaskSelectsADirectPairInTheSecondArray) {
  // Bits 4 and 5 select compute units 3 and 4 of XCD 0, the first pair of its
  // second array.
  ASSERT_NO_FATAL_FAILURE(
      SetUpArrays(direct_pair_in_second_array(), direct_pair_in_second_array()));
  for (const bool wgp_mode : {false, true}) {
    SCOPED_TRACE(wgp_mode);
    ExpectCompletes(
        {.workgroups = 2, .workgroup_size = 512, .wgp_mode = wgp_mode, .cu_masks = {{0x30u, 0}}},
        {2, 0});
  }
}

TEST_F(KfdWgpShaderArrayPairTest, MaskSelectsAPairWithoutLdsForWorkgroupsWithoutLds) {
  // Compute units 0 and 1 of each XCD form a pair without LDS, which holds a
  // workgroup that needs none. Bits 0 and 1 select that pair of XCD 0 and
  // bits 4 and 5 a pair with LDS.
  const std::string children =
      wgp("pair", cu("cu[0:2]", 32, 256, /*lds_kb=*/0)) + ", " + cu("cu[2:6]");
  ASSERT_NO_FATAL_FAILURE(SetUpArrays(children, children));
  for (const uint32_t mask : {0x03u, 0x30u}) {
    SCOPED_TRACE(mask);
    ExpectCompletes({.workgroups = 2, .cu_masks = {{mask, 0}}}, {2, 0});
  }
}

TEST_F(KfdWgpShaderArrayPairTest, ConflictingWgpOnOneXcdKeepsTheArraysOfTheOther) {
  // XCD 1 declares compute units 0 and 1, a hardware WGP, as two single-CU
  // WGPs. That leaves the hardware geometry of every compute unit unknown, but
  // the advertised arrays still bound XCD 0's pairs, so its mask bits 4 and 5
  // still select a pair.
  ASSERT_NO_FATAL_FAILURE(SetUpArrays(direct_pair_in_second_array(),
                                      wgp("single0", cu("cu0", 8)) + ", " +
                                          wgp("single1", cu("cu1", 8)) + ", " + cu("cu[2:6]", 8)));
  soc_->for_each_cp([](rocjitsu::amdgpu::CommandProcessor *cp) {
    for (const auto *compute_unit : cp->compute_units()) {
      EXPECT_EQ(compute_unit->cus_per_shader_array(), 0u) << compute_unit->name();
    }
  });
  ExpectCompletes({.workgroups = 2, .workgroup_size = 512, .cu_masks = {{0x30u, 0}}}, {2, 0});
}

/// Each XCD holds a declared pair and a compute unit in its first array, then
/// compute units 3 and 4, directly in the engine or declared as a pair when
/// the parameter is true, and compute unit 5. Only compute unit 2 of XCD 0,
/// and compute units 3 and 4 of XCD 1, have 32 wave slots; the rest have 8.
class KfdWgpArrayEdgeTest : public KfdWgpShaderArrayPairTest,
                            public ::testing::WithParamInterface<bool> {
protected:
  void SetUp() override {
    const auto second_array = [](uint32_t slots) {
      return GetParam() ? wgp("pair34", cu("cu[3:5]", slots)) : cu("cu[3:5]", slots);
    };
    const std::string pair = wgp("pair", cu("cu[0:2]", 8)) + ", ";
    SetUpArrays(pair + cu("cu2") + ", " + second_array(8) + ", " + cu("cu5", 8),
                pair + cu("cu2", 8) + ", " + second_array(32) + ", " + cu("cu5", 8));
  }
};

TEST_P(KfdWgpArrayEdgeTest, WgpModeWorkCannotPairTheLastCuOfAnArrayWithTheNext) {
  // XCD 0's compute unit 2 holds a 16-wave workgroup, but its neighbor is in
  // the next array, so only XCD 1's pair can run the grid.
  ExpectCompletes({.workgroups = 2, .workgroup_size = 512}, {0, 2});
}

INSTANTIATE_TEST_SUITE_P(KfdMasks, KfdWgpArrayEdgeTest, ::testing::Bool(),
                         [](const ::testing::TestParamInfo<bool> &info) {
                           return info.param ? "DeclaredPair" : "DirectPair";
                         });

/// Two XCDs of one four-CU shader array. XCD 0 declares compute units 1 and 2
/// as its one SPI pair, between single-CU WGPs; XCD 1 declares four single-CU
/// WGPs, so it has no pair.
class KfdCuModeMaskPairTest : public KfdTwoXcdRdna4Test {
protected:
  void SetUp() override {
    const std::string xcd0 = wgp("single0", cu("cu0")) + ", " + wgp("pair", cu("cu[1:3]")) + ", " +
                             wgp("single3", cu("cu3"));
    const std::string xcd1 = wgp("single0", cu("cu0")) + ", " + wgp("single1", cu("cu1")) + ", " +
                             wgp("single2", cu("cu2")) + ", " + wgp("single3", cu("cu3"));
    SetUpXcds(xcd0, xcd1, 4);
  }
};

TEST_F(KfdCuModeMaskPairTest, WholeMaskPairsCannotSplitAPairOrSelectNone) {
  // Bits 0 and 1 select compute units 0 and 1 of XCD 0, splitting its pair.
  // Bits 2 and 3 select compute units 0 and 1 of XCD 1, which hold no pair.
  // Each rejected mask leaves 0x33, all of XCD 0, in place, though the
  // dispatch runs in CU mode.
  std::vector<OwnerResult> results;
  ASSERT_NO_FATAL_FAILURE(RunOnEachOwner(
      {.wgp_mode = false, .cu_masks = {{0x33u, 0}, {0x03u, -EINVAL}, {0x0cu, -EINVAL}}}, results));
  ASSERT_EQ(results.size(), 2u);
  for (uint32_t owner = 0; owner < results.size(); ++owner) {
    SCOPED_TRACE(owner);
    EXPECT_EQ(results[owner].read_id, 1u);
    EXPECT_FALSE(results[owner].faulted);
    EXPECT_EQ(results[owner].signal, 0u);
    EXPECT_EQ(results[owner].workgroups_per_xcd, (std::vector<uint64_t>{2, 0}));
  }
}

TEST_F(KfdIoctlTest, CreateQueueDoesNotReplicateSdmaQueue) {
  const uint32_t num_xcds = soc_->num_xcds();
  ASSERT_GT(num_xcds, 1u);

  alignas(4096) std::array<std::byte, 8192> ring{};
  alignas(64) std::array<uint64_t, 8> ptrs{};

  kfd_ioctl_create_queue_args args{};
  args.gpu_id = kGpuId;
  args.queue_type = KFD_IOC_QUEUE_TYPE_SDMA;
  args.ring_base_address = reinterpret_cast<uint64_t>(ring.data());
  args.ring_size = static_cast<uint32_t>(ring.size());
  args.read_pointer_address = reinterpret_cast<uint64_t>(&ptrs[0]);
  args.write_pointer_address = reinterpret_cast<uint64_t>(&ptrs[1]);
  args.queue_percentage = 100;
  ASSERT_EQ(driver_->ioctl(AMDKFD_IOC_CREATE_QUEUE, &args), 0);
  ASSERT_NE(args.queue_id, 0u) << "queue ids are process-local and start at one";

  const auto registered_on_all_xcds = [&] {
    size_t total = 0;
    for (uint32_t xi = 0; xi < num_xcds; ++xi) {
      total += soc_->xcd(xi)->command_processor()->registered_queue_count_for_test();
    }
    return total;
  };
  EXPECT_EQ(registered_on_all_xcds(), 0u)
      << "an SDMA queue must not be registered with a command processor";
  EXPECT_EQ(soc_->sdma_queue_scheduler().active_queues(), 1u)
      << "the SoC-owned SDMA scheduler must own the queue";

  kfd_ioctl_destroy_queue_args destroy_args{};
  destroy_args.queue_id = args.queue_id;
  EXPECT_EQ(driver_->ioctl(AMDKFD_IOC_DESTROY_QUEUE, &destroy_args), 0);
  EXPECT_EQ(registered_on_all_xcds(), 0u) << "destroying the queue should leave nothing behind";
  EXPECT_EQ(soc_->sdma_queue_scheduler().active_queues(), 0u);
}

TEST_F(KfdIoctlTest, SmallAllocationsMapTheWholeTailPage) {
  using rocjitsu::amdgpu::VmAccessOutcome;
  alignas(4096) std::array<std::byte, 4096> host{};
  for (const uint32_t kind : {KFD_IOC_ALLOC_MEM_FLAGS_USERPTR, KFD_IOC_ALLOC_MEM_FLAGS_GTT}) {
    kfd_ioctl_alloc_memory_of_gpu_args allocation{};
    allocation.size = 12;
    allocation.gpu_id = kGpuId;
    allocation.flags = kind | KFD_IOC_ALLOC_MEM_FLAGS_WRITABLE;
    if (kind == KFD_IOC_ALLOC_MEM_FLAGS_USERPTR) {
      allocation.va_addr = reinterpret_cast<uint64_t>(host.data());
      allocation.mmap_offset = allocation.va_addr;
    }
    ASSERT_EQ(driver_->ioctl(AMDKFD_IOC_ALLOC_MEMORY_OF_GPU, &allocation), 0);
    EXPECT_EQ(allocation.size, 12u) << "Preserve the ioctl's requested size";
    void *mapping = host.data();
    if (kind == KFD_IOC_ALLOC_MEM_FLAGS_GTT) {
      mapping = driver_->mmap(nullptr, 12, PROT_READ | PROT_WRITE, MAP_SHARED,
                              static_cast<off_t>(allocation.mmap_offset));
      ASSERT_NE(mapping, MAP_FAILED);
    }
    uint32_t gpu_id = kGpuId;
    kfd_ioctl_map_memory_to_gpu_args map{};
    map.handle = allocation.handle;
    map.n_devices = 1;
    map.device_ids_array_ptr = reinterpret_cast<uint64_t>(&gpu_id);
    ASSERT_EQ(driver_->ioctl(AMDKFD_IOC_MAP_MEMORY_TO_GPU, &map), 0);
    static_cast<std::byte *>(mapping)[4095] = std::byte{0x5a};
    const auto access = soc_->gpu_vm().snapshot_vmid(driver_->local_process_id());
    ASSERT_TRUE(access);
    std::byte last{};
    EXPECT_EQ(access->read(allocation.va_addr + 4095, std::span(&last, 1)),
              VmAccessOutcome::Complete);
    EXPECT_EQ(last, std::byte{0x5a});
    kfd_ioctl_free_memory_of_gpu_args free{};
    free.handle = allocation.handle;
    ASSERT_EQ(driver_->ioctl(AMDKFD_IOC_FREE_MEMORY_OF_GPU, &free), 0);
  }
  for (uint64_t size : {uint64_t(0), UINT64_MAX}) {
    kfd_ioctl_alloc_memory_of_gpu_args invalid{};
    invalid.gpu_id = kGpuId;
    invalid.flags = KFD_IOC_ALLOC_MEM_FLAGS_GTT;
    invalid.size = size;
    EXPECT_EQ(driver_->ioctl(AMDKFD_IOC_ALLOC_MEMORY_OF_GPU, &invalid), -EINVAL);
  }
}

TEST_F(KfdIoctlTest, MapAndUnmapMemoryReportOrderedProgress) {
  kfd_ioctl_alloc_memory_of_gpu_args allocation{};
  allocation.size = 4096;
  allocation.gpu_id = kGpuId;
  allocation.flags = KFD_IOC_ALLOC_MEM_FLAGS_GTT | KFD_IOC_ALLOC_MEM_FLAGS_WRITABLE;
  ASSERT_EQ(driver_->ioctl(AMDKFD_IOC_ALLOC_MEMORY_OF_GPU, &allocation), 0);

  std::array<uint32_t, 2> ids{kGpuId, kGpuId + 1};
  kfd_ioctl_map_memory_to_gpu_args map{};
  map.handle = allocation.handle;
  map.device_ids_array_ptr = reinterpret_cast<uint64_t>(ids.data());
  map.n_devices = ids.size();
  EXPECT_EQ(driver_->ioctl(AMDKFD_IOC_MAP_MEMORY_TO_GPU, &map), -EINVAL);
  EXPECT_EQ(map.n_success, 1u);
  EXPECT_EQ(driver_->ioctl(AMDKFD_IOC_MAP_MEMORY_TO_GPU, &map), -EINVAL);
  EXPECT_EQ(map.n_success, 1u);

  // The completed prefix is a retry cursor. Repeating the valid ID is also
  // idempotent; neither path adds a second mapping for that GPU.
  ids[1] = kGpuId;
  ASSERT_EQ(driver_->ioctl(AMDKFD_IOC_MAP_MEMORY_TO_GPU, &map), 0);
  EXPECT_EQ(map.n_success, ids.size());
  map.n_success = 0;
  ASSERT_EQ(driver_->ioctl(AMDKFD_IOC_MAP_MEMORY_TO_GPU, &map), 0);
  EXPECT_EQ(map.n_success, ids.size());

  kfd_ioctl_unmap_memory_from_gpu_args unmap{};
  unmap.handle = allocation.handle;
  unmap.device_ids_array_ptr = map.device_ids_array_ptr;
  unmap.n_devices = ids.size();
  EXPECT_EQ(driver_->ioctl(AMDKFD_IOC_UNMAP_MEMORY_FROM_GPU, &unmap), -EINVAL);
  EXPECT_EQ(unmap.n_success, 1u);
  EXPECT_EQ(driver_->ioctl(AMDKFD_IOC_UNMAP_MEMORY_FROM_GPU, &unmap), -EINVAL);
  EXPECT_EQ(unmap.n_success, 1u);

  // A caller-supplied prefix does not grant access to an ID it skipped.
  map.n_devices = 1;
  map.n_success = 1;
  ASSERT_EQ(driver_->ioctl(AMDKFD_IOC_MAP_MEMORY_TO_GPU, &map), 0);
  unmap.n_devices = 1;
  unmap.n_success = 0;
  EXPECT_EQ(driver_->ioctl(AMDKFD_IOC_UNMAP_MEMORY_FROM_GPU, &unmap), -EINVAL);
  EXPECT_EQ(unmap.n_success, 0u);

  kfd_ioctl_free_memory_of_gpu_args free{};
  free.handle = allocation.handle;
  EXPECT_EQ(driver_->ioctl(AMDKFD_IOC_FREE_MEMORY_OF_GPU, &free), 0);
}

TEST_F(KfdIoctlTest, MapMemoryChecksArrayCursorAndUserptrSentinel) {
  alignas(4096) std::array<std::byte, 4096> host{};
  kfd_ioctl_alloc_memory_of_gpu_args allocation{};
  allocation.va_addr = reinterpret_cast<uint64_t>(host.data());
  allocation.mmap_offset = allocation.va_addr;
  allocation.size = host.size();
  allocation.gpu_id = kGpuId;
  allocation.flags = KFD_IOC_ALLOC_MEM_FLAGS_USERPTR | KFD_IOC_ALLOC_MEM_FLAGS_WRITABLE;
  ASSERT_EQ(driver_->ioctl(AMDKFD_IOC_ALLOC_MEMORY_OF_GPU, &allocation), 0);

  kfd_ioctl_map_memory_to_gpu_args map{};
  map.handle = allocation.handle;
  map.n_devices = 1;
  map.device_ids_array_ptr = 1;
  EXPECT_EQ(driver_->ioctl(AMDKFD_IOC_MAP_MEMORY_TO_GPU, &map), -EFAULT);
  EXPECT_EQ(map.n_success, 0u);
  map.n_success = 2;
  EXPECT_EQ(driver_->ioctl(AMDKFD_IOC_MAP_MEMORY_TO_GPU, &map), -EINVAL);
  EXPECT_EQ(map.n_success, 2u);
  map.n_devices = 0;
  map.n_success = 0;
  map.device_ids_array_ptr = 0;
  EXPECT_EQ(driver_->ioctl(AMDKFD_IOC_MAP_MEMORY_TO_GPU, &map), 0);
  EXPECT_EQ(map.n_success, 0u);

  uint32_t sentinel_id = 0;
  map.n_devices = 1;
  map.device_ids_array_ptr = reinterpret_cast<uint64_t>(&sentinel_id);
  ASSERT_EQ(driver_->ioctl(AMDKFD_IOC_MAP_MEMORY_TO_GPU, &map), 0);
  EXPECT_EQ(map.n_success, 1u);
  kfd_ioctl_unmap_memory_from_gpu_args unmap{};
  unmap.handle = allocation.handle;
  unmap.device_ids_array_ptr = map.device_ids_array_ptr;
  unmap.n_devices = 1;
  EXPECT_EQ(driver_->ioctl(AMDKFD_IOC_UNMAP_MEMORY_FROM_GPU, &unmap), 0);
  EXPECT_EQ(unmap.n_success, 1u);

  map.n_success = 0;
  ASSERT_EQ(driver_->ioctl(AMDKFD_IOC_MAP_MEMORY_TO_GPU, &map), 0);

  auto process = driver_->find_process(driver_->local_process_id());
  ASSERT_NE(process, nullptr);
  {
    std::shared_lock lock(process->page_table_mutex_);
    EXPECT_TRUE(
        process->page_table_.contains(allocation.va_addr >> rocjitsu::KfdProcess::kPageShift));
  }
  // ALLOC itself may install a shared process page table entry. FREE must
  // revoke that entry even after the MAP/UNMAP grant cycle has ended.
  kfd_ioctl_free_memory_of_gpu_args free{};
  free.handle = allocation.handle;
  ASSERT_EQ(driver_->ioctl(AMDKFD_IOC_FREE_MEMORY_OF_GPU, &free), 0);
  {
    std::shared_lock lock(process->page_table_mutex_);
    EXPECT_FALSE(
        process->page_table_.contains(allocation.va_addr >> rocjitsu::KfdProcess::kPageShift));
  }
}

TEST_F(KfdIoctlTest, UserptrIpcExportPreservesTheGpuViewOfCallerMemory) {
  using rocjitsu::amdgpu::VmAccessOutcome;
  alignas(4096) std::array<uint32_t, 4096 / sizeof(uint32_t)> host{};
  host[0] = 0x1111u;
  kfd_ioctl_alloc_memory_of_gpu_args allocation{};
  allocation.va_addr = reinterpret_cast<uint64_t>(host.data());
  allocation.mmap_offset = allocation.va_addr;
  allocation.size = 4096;
  allocation.gpu_id = kGpuId;
  allocation.flags = KFD_IOC_ALLOC_MEM_FLAGS_USERPTR | KFD_IOC_ALLOC_MEM_FLAGS_WRITABLE;
  ASSERT_EQ(driver_->ioctl(AMDKFD_IOC_ALLOC_MEMORY_OF_GPU, &allocation), 0);

  uint32_t gpu_id = kGpuId;
  kfd_ioctl_map_memory_to_gpu_args map{};
  map.handle = allocation.handle;
  map.n_devices = 1;
  map.device_ids_array_ptr = reinterpret_cast<uint64_t>(&gpu_id);
  ASSERT_EQ(driver_->ioctl(AMDKFD_IOC_MAP_MEMORY_TO_GPU, &map), 0);
  const auto access = soc_->gpu_vm().snapshot_vmid(driver_->local_process_id());
  ASSERT_TRUE(access);
  uint32_t observed = 0;
  const auto read_gpu = [&] {
    return access->read(allocation.va_addr, std::as_writable_bytes(std::span(&observed, 1)));
  };
  ASSERT_EQ(read_gpu(), VmAccessOutcome::Complete);
  EXPECT_EQ(observed, 0x1111u);

  kfd_ioctl_ipc_export_handle_args exported{};
  exported.handle = allocation.handle;
  exported.gpu_id = gpu_id;
  EXPECT_EQ(driver_->ioctl(AMDKFD_IOC_IPC_EXPORT_HANDLE, &exported), -EPERM);
  host[0] = 0x2222u;
  ASSERT_EQ(read_gpu(), VmAccessOutcome::Complete);
  EXPECT_EQ(observed, 0x2222u);

  kfd_ioctl_free_memory_of_gpu_args free{};
  free.handle = allocation.handle;
  EXPECT_EQ(driver_->ioctl(AMDKFD_IOC_FREE_MEMORY_OF_GPU, &free), 0);
}

TEST_F(KfdIoctlTest, VramMapRejectsPeerAtTheCurrentPrefix) {
  constexpr uint32_t kPeerGpuId = kGpuId + 1;
  auto first_soc = load_standalone_soc(CONFIG_PATH);
  auto second_soc = load_standalone_soc(CONFIG_PATH);
  ASSERT_NE(first_soc, nullptr);
  ASSERT_NE(second_soc, nullptr);
  rocjitsu::SimulatedKfd multi_gpu_driver({first_soc.get(), second_soc.get()},
                                          {kGpuId, kPeerGpuId});
  ASSERT_GE(multi_gpu_driver.open(), 0);

  kfd_ioctl_alloc_memory_of_gpu_args allocation{};
  allocation.size = 4096;
  allocation.gpu_id = kGpuId;
  allocation.flags = KFD_IOC_ALLOC_MEM_FLAGS_VRAM | KFD_IOC_ALLOC_MEM_FLAGS_WRITABLE;
  ASSERT_EQ(multi_gpu_driver.ioctl(AMDKFD_IOC_ALLOC_MEMORY_OF_GPU, &allocation), 0);

  std::array<uint32_t, 2> ids{kPeerGpuId, kGpuId};
  kfd_ioctl_map_memory_to_gpu_args map{};
  map.handle = allocation.handle;
  map.device_ids_array_ptr = reinterpret_cast<uint64_t>(ids.data());
  map.n_devices = ids.size();
  EXPECT_EQ(multi_gpu_driver.ioctl(AMDKFD_IOC_MAP_MEMORY_TO_GPU, &map), -EINVAL);
  EXPECT_EQ(map.n_success, 0u);
  std::swap(ids[0], ids[1]);
  EXPECT_EQ(multi_gpu_driver.ioctl(AMDKFD_IOC_MAP_MEMORY_TO_GPU, &map), -EINVAL);
  EXPECT_EQ(map.n_success, 1u);

  kfd_ioctl_unmap_memory_from_gpu_args unmap{};
  unmap.handle = allocation.handle;
  unmap.device_ids_array_ptr = map.device_ids_array_ptr;
  unmap.n_devices = ids.size();
  EXPECT_EQ(multi_gpu_driver.ioctl(AMDKFD_IOC_UNMAP_MEMORY_FROM_GPU, &unmap), -EINVAL);
  EXPECT_EQ(unmap.n_success, 1u);

  kfd_ioctl_free_memory_of_gpu_args free{};
  free.handle = allocation.handle;
  EXPECT_EQ(multi_gpu_driver.ioctl(AMDKFD_IOC_FREE_MEMORY_OF_GPU, &free), 0);
  EXPECT_EQ(multi_gpu_driver.close(), 0);
}

TEST_F(KfdIoctlTest, SetMemoryPolicy) {
  kfd_ioctl_set_memory_policy_args args{};
  args.gpu_id = kGpuId;
  args.default_policy = KFD_IOC_CACHE_POLICY_COHERENT;
  args.alternate_policy = KFD_IOC_CACHE_POLICY_NONCOHERENT;
  args.alternate_aperture_base = 0x1000;
  args.alternate_aperture_size = 0x2000;

  int rc = driver_->ioctl(AMDKFD_IOC_SET_MEMORY_POLICY, &args);
  EXPECT_EQ(rc, 0);
}

TEST_F(KfdIoctlTest, GetTileConfig) {
  std::array<uint32_t, 40> tile_config;
  std::array<uint32_t, 40> macro_tile_config;
  tile_config.fill(0xdeadbeef);
  macro_tile_config.fill(0xdeadbeef);

  kfd_ioctl_get_tile_config_args args{};
  args.gpu_id = kGpuId;
  args.tile_config_ptr = reinterpret_cast<uint64_t>(tile_config.data());
  args.macro_tile_config_ptr = reinterpret_cast<uint64_t>(macro_tile_config.data());
  args.num_tile_configs = static_cast<uint32_t>(tile_config.size());
  args.num_macro_tile_configs = static_cast<uint32_t>(macro_tile_config.size());

  int rc = driver_->ioctl(AMDKFD_IOC_GET_TILE_CONFIG, &args);
  EXPECT_EQ(rc, 0);
  EXPECT_EQ(args.num_tile_configs, 32u);
  EXPECT_EQ(args.num_macro_tile_configs, 16u);
  EXPECT_EQ(args.gb_addr_config, 0u);
  EXPECT_EQ(args.num_banks, 0u);
  EXPECT_EQ(args.num_ranks, 0u);

  for (uint32_t i = 0; i < args.num_tile_configs; ++i) {
    EXPECT_EQ(tile_config[i], 0u);
  }
  for (uint32_t i = 0; i < args.num_macro_tile_configs; ++i) {
    EXPECT_EQ(macro_tile_config[i], 0u);
  }
  for (uint32_t i = args.num_tile_configs; i < tile_config.size(); ++i) {
    EXPECT_EQ(tile_config[i], 0xdeadbeefu);
  }
  for (uint32_t i = args.num_macro_tile_configs; i < macro_tile_config.size(); ++i) {
    EXPECT_EQ(macro_tile_config[i], 0xdeadbeefu);
  }
}

TEST_F(KfdIoctlTest, GetTileConfigReportsWrittenCounts) {
  std::array<uint32_t, 4> tile_config;
  std::array<uint32_t, 3> macro_tile_config;
  tile_config.fill(0xdeadbeef);
  macro_tile_config.fill(0xdeadbeef);

  kfd_ioctl_get_tile_config_args args{};
  args.gpu_id = kGpuId;
  args.tile_config_ptr = reinterpret_cast<uint64_t>(tile_config.data());
  args.macro_tile_config_ptr = reinterpret_cast<uint64_t>(macro_tile_config.data());
  args.num_tile_configs = static_cast<uint32_t>(tile_config.size());
  args.num_macro_tile_configs = static_cast<uint32_t>(macro_tile_config.size());

  int rc = driver_->ioctl(AMDKFD_IOC_GET_TILE_CONFIG, &args);
  EXPECT_EQ(rc, 0);
  EXPECT_EQ(args.num_tile_configs, static_cast<uint32_t>(tile_config.size()));
  EXPECT_EQ(args.num_macro_tile_configs, static_cast<uint32_t>(macro_tile_config.size()));
  for (auto value : tile_config) {
    EXPECT_EQ(value, 0u);
  }
  for (auto value : macro_tile_config) {
    EXPECT_EQ(value, 0u);
  }
}

TEST_F(KfdIoctlTest, GetTileConfigRejectsUnknownGpuId) {
  std::array<uint32_t, 4> tile_config;
  std::array<uint32_t, 3> macro_tile_config;
  tile_config.fill(0xdeadbeef);
  macro_tile_config.fill(0xdeadbeef);

  kfd_ioctl_get_tile_config_args args{};
  args.gpu_id = 0xdeadbeef;
  args.tile_config_ptr = reinterpret_cast<uint64_t>(tile_config.data());
  args.macro_tile_config_ptr = reinterpret_cast<uint64_t>(macro_tile_config.data());
  args.num_tile_configs = static_cast<uint32_t>(tile_config.size());
  args.num_macro_tile_configs = static_cast<uint32_t>(macro_tile_config.size());

  EXPECT_EQ(driver_->ioctl(AMDKFD_IOC_GET_TILE_CONFIG, &args), -EINVAL);
  EXPECT_EQ(args.num_tile_configs, static_cast<uint32_t>(tile_config.size()));
  EXPECT_EQ(args.num_macro_tile_configs, static_cast<uint32_t>(macro_tile_config.size()));
  for (auto value : tile_config) {
    EXPECT_EQ(value, 0xdeadbeefu);
  }
  for (auto value : macro_tile_config) {
    EXPECT_EQ(value, 0xdeadbeefu);
  }
}

TEST_F(KfdIoctlTest, GetTileConfigReturnsUnsupportedInDaemonMode) {
  ASSERT_NE(soc_, nullptr);
  rocjitsu::SimulatedKfd daemon_driver(*soc_, true);
  uint32_t process_id = daemon_driver.open_process();
  ASSERT_NE(process_id, 0u);

  std::array<uint32_t, 4> tile_config;
  std::array<uint32_t, 3> macro_tile_config;
  tile_config.fill(0xdeadbeef);
  macro_tile_config.fill(0xdeadbeef);

  kfd_ioctl_get_tile_config_args args{};
  args.gpu_id = kGpuId;
  args.tile_config_ptr = reinterpret_cast<uint64_t>(tile_config.data());
  args.macro_tile_config_ptr = reinterpret_cast<uint64_t>(macro_tile_config.data());
  args.num_tile_configs = static_cast<uint32_t>(tile_config.size());
  args.num_macro_tile_configs = static_cast<uint32_t>(macro_tile_config.size());

  EXPECT_EQ(daemon_driver.ioctl(process_id, AMDKFD_IOC_GET_TILE_CONFIG, &args), -ENOTSUP);
  for (auto value : tile_config) {
    EXPECT_EQ(value, 0xdeadbeefu);
  }
  for (auto value : macro_tile_config) {
    EXPECT_EQ(value, 0xdeadbeefu);
  }
  EXPECT_EQ(daemon_driver.close(process_id), 0);
}

// ROCr places its queue object in a USERPTR allocation that KFD must update
// directly. In daemon mode both sides map the backing descriptor returned by allocation, so
// queue-pointer publication must use the daemon's retained alias of that same
// backing rather than approximating an atomic through process_vm_writev().
TEST_F(KfdIoctlTest, DaemonQueueControlUsesSharedUserptrBacking) {
  ASSERT_NE(soc_, nullptr);
  rocjitsu::SimulatedKfd daemon_driver(*soc_, /*daemon_mode=*/true);
  const uint32_t process_id = daemon_driver.open_process(/*client_pid=*/4242);
  ASSERT_NE(process_id, 0u);

  constexpr uint64_t kQueueVa = 0x400000000ULL;
  constexpr size_t kPageSize = 4096;
  kfd_ioctl_alloc_memory_of_gpu_args allocation{};
  allocation.va_addr = kQueueVa;
  allocation.mmap_offset = kQueueVa;
  allocation.size = kPageSize;
  allocation.gpu_id = 0;
  allocation.flags = KFD_IOC_ALLOC_MEM_FLAGS_USERPTR | KFD_IOC_ALLOC_MEM_FLAGS_WRITABLE |
                     KFD_IOC_ALLOC_MEM_FLAGS_NO_SUBSTITUTE | KFD_IOC_ALLOC_MEM_FLAGS_AQL_QUEUE_MEM |
                     KFD_IOC_ALLOC_MEM_FLAGS_COHERENT;
  ASSERT_EQ(daemon_driver.ioctl(process_id, AMDKFD_IOC_ALLOC_MEMORY_OF_GPU, &allocation), 0);

  const int backing_fd = daemon_driver.get_mmap_backing(process_id, allocation.mmap_offset);
  ASSERT_GE(backing_fd, 0);
  void *client_mapping = rocjitsu::map_memory_backing(nullptr, kPageSize, PROT_READ | PROT_WRITE,
                                                      MAP_SHARED, backing_fd, 0);
  ASSERT_NE(client_mapping, MAP_FAILED) << ::strerror(errno);
  auto *queue = static_cast<amd_queue_t *>(client_mapping);
  queue->read_dispatch_id = 3;
  queue->write_dispatch_id = 7;

  uint32_t device_id = 0;
  kfd_ioctl_map_memory_to_gpu_args map{};
  map.handle = allocation.handle;
  map.device_ids_array_ptr = reinterpret_cast<uint64_t>(&device_id);
  map.n_devices = 1;
  ASSERT_EQ(daemon_driver.ioctl(process_id, AMDKFD_IOC_MAP_MEMORY_TO_GPU, &map), 0);
  ASSERT_EQ(map.n_success, 1u);

  kfd_ioctl_create_queue_args create{};
  create.gpu_id = 0;
  create.queue_type = KFD_IOC_QUEUE_TYPE_COMPUTE_AQL;
  create.ring_base_address = 0x500000000ULL;
  create.ring_size = 4096;
  create.read_pointer_address = kQueueVa + offsetof(amd_queue_t, read_dispatch_id);
  create.write_pointer_address = kQueueVa + offsetof(amd_queue_t, write_dispatch_id);
  ASSERT_EQ(daemon_driver.ioctl(process_id, AMDKFD_IOC_CREATE_QUEUE, &create), 0);

  const std::optional<rocjitsu::amdgpu::GpuVmAccess> access =
      soc_->gpu_vm().snapshot_vmid(process_id);
  ASSERT_TRUE(access);
  EXPECT_EQ(access->atomic_store(create.read_pointer_address, sizeof(uint64_t), 11),
            rocjitsu::amdgpu::VmAccessOutcome::Complete);
  EXPECT_EQ(queue->read_dispatch_id, 11u);
  const rocjitsu::amdgpu::AtomicLoadResult loaded =
      access->atomic_load(create.write_pointer_address, sizeof(uint64_t));
  EXPECT_EQ(loaded.outcome, rocjitsu::amdgpu::VmAccessOutcome::Complete);
  EXPECT_EQ(loaded.value, 7u);

  kfd_ioctl_destroy_queue_args destroy{};
  destroy.queue_id = create.queue_id;
  EXPECT_EQ(daemon_driver.ioctl(process_id, AMDKFD_IOC_DESTROY_QUEUE, &destroy), 0);
  EXPECT_EQ(munmap(client_mapping, kPageSize), 0);
  kfd_ioctl_free_memory_of_gpu_args free{};
  free.handle = allocation.handle;
  EXPECT_EQ(daemon_driver.ioctl(process_id, AMDKFD_IOC_FREE_MEMORY_OF_GPU, &free), 0);
  EXPECT_EQ(daemon_driver.close(process_id), 0);
}

TEST(KfdIoctlStandaloneTest, GetTileConfigReportsRdnaGbAddrConfig) {
  EXPECT_EQ(query_gb_addr_config(std::string(CONFIG_DIR) + "/gfx1100_w7900.json", 7019),
            rocjitsu::kmd::gb_addr_config_for_arch(rocjitsu::IsaFamily::Rdna3));
  EXPECT_EQ(query_gb_addr_config(std::string(CONFIG_DIR) + "/gfx1201_r9700.json", 8716),
            rocjitsu::kmd::gb_addr_config_for_arch(rocjitsu::IsaFamily::Rdna4));
}

TEST_F(KfdIoctlTest, ImportDmabufAndQueryInfo) {
  constexpr size_t kSize = 4096;
  int backing_fd = static_cast<int>(syscall(SYS_memfd_create, "kfd_dmabuf_test", MFD_CLOEXEC));
  ASSERT_GE(backing_fd, 0);
  ASSERT_EQ(ftruncate(backing_fd, kSize), 0);

  void *addr = mmap(nullptr, kSize, PROT_READ | PROT_WRITE, MAP_SHARED, backing_fd, 0);
  ASSERT_NE(addr, MAP_FAILED);
  std::memset(addr, 0xAB, kSize);

  kfd_ioctl_import_dmabuf_args import_args{};
  import_args.dmabuf_fd = backing_fd;
  import_args.gpu_id = kGpuId;
  import_args.va_addr = reinterpret_cast<uint64_t>(addr);

  int rc = driver_->ioctl(AMDKFD_IOC_IMPORT_DMABUF, &import_args);
  ASSERT_EQ(rc, 0);
  EXPECT_NE(import_args.handle, 0u);
  auto process = driver_->find_process(driver_->local_process_id());
  ASSERT_NE(process, nullptr);
  {
    std::shared_lock lock(process->page_table_mutex_);
    EXPECT_TRUE(
        process->page_table_.contains(import_args.va_addr >> rocjitsu::KfdProcess::kPageShift));
  }

  kfd_ioctl_get_dmabuf_info_args info_args{};
  info_args.dmabuf_fd = backing_fd;
  info_args.metadata_ptr = 0;
  info_args.metadata_size = 0;

  rc = driver_->ioctl(AMDKFD_IOC_GET_DMABUF_INFO, &info_args);
  EXPECT_EQ(rc, 0);
  EXPECT_EQ(info_args.size, kSize);
  EXPECT_EQ(info_args.gpu_id, kGpuId);
  EXPECT_EQ(info_args.flags & KFD_IOC_ALLOC_MEM_FLAGS_GTT, KFD_IOC_ALLOC_MEM_FLAGS_GTT);

  kfd_ioctl_free_memory_of_gpu_args free_args{};
  free_args.handle = import_args.handle;
  EXPECT_EQ(driver_->ioctl(AMDKFD_IOC_FREE_MEMORY_OF_GPU, &free_args), 0);
  {
    std::shared_lock lock(process->page_table_mutex_);
    EXPECT_FALSE(
        process->page_table_.contains(import_args.va_addr >> rocjitsu::KfdProcess::kPageShift));
  }
  unsigned char residency = 0;
  ASSERT_EQ(::mincore(addr, kSize, &residency), 0)
      << "the imported CPU mapping remains owned by its caller";
  EXPECT_EQ(*static_cast<uint8_t *>(addr), 0xAB);

  munmap(addr, kSize);
  close(backing_fd);
}

TEST_F(KfdIoctlTest, ImportDmabufRejectsInvalidRangesWithoutPoisoningGpuGrants) {
  int memfd = static_cast<int>(syscall(SYS_memfd_create, "kfd_dmabuf_range", MFD_CLOEXEC));
  ASSERT_GE(memfd, 0);
  auto process = driver_->find_process(driver_->local_process_id());
  ASSERT_NE(process, nullptr);
  const auto grant_before = process->gpu_access_grant(kGpuId, 0x50000000, 4);

  kfd_ioctl_import_dmabuf_args imported{};
  imported.dmabuf_fd = memfd;
  imported.gpu_id = kGpuId;
  imported.va_addr = 0x60000000;
  EXPECT_EQ(driver_->ioctl(AMDKFD_IOC_IMPORT_DMABUF, &imported), -EINVAL);

  ASSERT_EQ(ftruncate(memfd, 4096), 0);
  imported.va_addr = UINT64_MAX - 2048;
  EXPECT_EQ(driver_->ioctl(AMDKFD_IOC_IMPORT_DMABUF, &imported), -EINVAL);
  EXPECT_EQ(process->gpu_access_grant(kGpuId, 0x50000000, 4).allowed, grant_before.allowed);
  EXPECT_EQ(::close(memfd), 0);
}

TEST_F(KfdIoctlTest, IpcImportRejectsInvalidGpuAndOverflowingVaWithoutLeakingBackingFd) {
  kfd_ioctl_alloc_memory_of_gpu_args allocation{};
  allocation.size = 4096;
  allocation.gpu_id = kGpuId;
  allocation.flags = KFD_IOC_ALLOC_MEM_FLAGS_GTT | KFD_IOC_ALLOC_MEM_FLAGS_WRITABLE;
  ASSERT_EQ(driver_->ioctl(AMDKFD_IOC_ALLOC_MEMORY_OF_GPU, &allocation), 0);

  kfd_ioctl_ipc_export_handle_args exported{};
  exported.handle = allocation.handle;
  exported.gpu_id = kGpuId;
  ASSERT_EQ(driver_->ioctl(AMDKFD_IOC_IPC_EXPORT_HANDLE, &exported), 0);

  auto open_fd_count = [] {
    return std::distance(std::filesystem::directory_iterator("/proc/self/fd"),
                         std::filesystem::directory_iterator{});
  };
  const auto before = open_fd_count();
  for (int attempt = 0; attempt < 32; ++attempt) {
    kfd_ioctl_ipc_import_handle_args imported{};
    std::copy(std::begin(exported.share_handle), std::end(exported.share_handle),
              std::begin(imported.share_handle));
    imported.gpu_id = kGpuId + 1;
    EXPECT_EQ(driver_->ioctl(AMDKFD_IOC_IPC_IMPORT_HANDLE, &imported), -EINVAL);
  }

  kfd_ioctl_ipc_import_handle_args imported{};
  std::copy(std::begin(exported.share_handle), std::end(exported.share_handle),
            std::begin(imported.share_handle));
  imported.gpu_id = kGpuId;
  imported.va_addr = UINT64_MAX - 2048;
  EXPECT_EQ(driver_->ioctl(AMDKFD_IOC_IPC_IMPORT_HANDLE, &imported), -EINVAL);

  auto process = driver_->find_process(driver_->local_process_id());
  ASSERT_NE(process, nullptr);
  uint64_t saved_next_va = 0;
  {
    std::lock_guard<std::mutex> lock(process->alloc_mutex_);
    saved_next_va = process->next_gpu_va_;
    process->next_gpu_va_ = UINT64_MAX - 2048;
  }
  imported.va_addr = 0;
  EXPECT_EQ(driver_->ioctl(AMDKFD_IOC_IPC_IMPORT_HANDLE, &imported), -EINVAL);
  {
    std::lock_guard<std::mutex> lock(process->alloc_mutex_);
    EXPECT_EQ(process->next_gpu_va_, UINT64_MAX - 2048);
    process->next_gpu_va_ = saved_next_va;
  }
  EXPECT_EQ(open_fd_count(), before);

  kfd_ioctl_free_memory_of_gpu_args free{};
  free.handle = allocation.handle;
  EXPECT_EQ(driver_->ioctl(AMDKFD_IOC_FREE_MEMORY_OF_GPU, &free), 0);
}

TEST_F(KfdIoctlTest, ClosingExporterRevokesHandlesButKeepsExistingImports) {
  const uint32_t exporter = driver_->open_process();
  const uint32_t importer = driver_->open_process();
  ASSERT_NE(exporter, 0u);
  ASSERT_NE(importer, 0u);

  kfd_ioctl_alloc_memory_of_gpu_args allocation{};
  allocation.size = 4096;
  allocation.gpu_id = kGpuId;
  allocation.flags = KFD_IOC_ALLOC_MEM_FLAGS_GTT | KFD_IOC_ALLOC_MEM_FLAGS_WRITABLE;
  ASSERT_EQ(driver_->ioctl(exporter, AMDKFD_IOC_ALLOC_MEMORY_OF_GPU, &allocation), 0);

  kfd_ioctl_ipc_export_handle_args exported{};
  exported.handle = allocation.handle;
  exported.gpu_id = kGpuId;
  ASSERT_EQ(driver_->ioctl(exporter, AMDKFD_IOC_IPC_EXPORT_HANDLE, &exported), 0);

  kfd_ioctl_ipc_import_handle_args imported{};
  std::copy(std::begin(exported.share_handle), std::end(exported.share_handle),
            std::begin(imported.share_handle));
  imported.gpu_id = kGpuId;
  ASSERT_EQ(driver_->ioctl(importer, AMDKFD_IOC_IPC_IMPORT_HANDLE, &imported), 0);

  const int imported_fd = driver_->get_mmap_memfd(importer, imported.mmap_offset);
  ASSERT_GE(imported_fd, 0);
  struct stat backing {};
  ASSERT_EQ(::fstat(imported_fd, &backing), 0);
  auto backing_fd_count = [&] {
    size_t count = 0;
    for (const auto &entry : std::filesystem::directory_iterator("/proc/self/fd")) {
      const int fd = std::stoi(entry.path().filename().string());
      struct stat candidate {};
      if (::fstat(fd, &candidate) == 0 && candidate.st_dev == backing.st_dev &&
          candidate.st_ino == backing.st_ino) {
        ++count;
      }
    }
    return count;
  };
  EXPECT_EQ(backing_fd_count(), 3u);

  ASSERT_EQ(driver_->close(exporter), 0);
  EXPECT_EQ(backing_fd_count(), 1u)
      << "closing the exporter must release its allocation and export-store descriptors";
  EXPECT_EQ(driver_->ioctl(importer, AMDKFD_IOC_IPC_IMPORT_HANDLE, &imported), -EINVAL);

  void *mapping = rocjitsu::map_memory_backing(nullptr, allocation.size, PROT_READ | PROT_WRITE,
                                               MAP_SHARED, imported_fd, 0);
  ASSERT_NE(mapping, MAP_FAILED);
  *static_cast<uint8_t *>(mapping) = 0xA5;
  EXPECT_EQ(*static_cast<uint8_t *>(mapping), 0xA5);
  EXPECT_EQ(::munmap(mapping, allocation.size), 0);

  kfd_ioctl_free_memory_of_gpu_args free{};
  free.handle = imported.handle;
  EXPECT_EQ(driver_->ioctl(importer, AMDKFD_IOC_FREE_MEMORY_OF_GPU, &free), 0);
  EXPECT_EQ(backing_fd_count(), 0u);
  EXPECT_EQ(driver_->close(importer), 0);
}

TEST_F(KfdIoctlTest, IpcVramGrantLeasesCanonicalBytesAcrossVaReuseAndClose) {
  constexpr size_t kBoSize = 4096;
  constexpr uint64_t kImportVa = 0x6000000000ULL;
  constexpr size_t kOffset = 37;
  rocjitsu::SimulatedKfd daemon_driver({soc_}, {kGpuId}, /*daemon_mode=*/true);
  const uint32_t exporter = daemon_driver.open_process(/*client_pid=*/4242);
  const uint32_t importer = daemon_driver.open_process(/*client_pid=*/4243);
  ASSERT_NE(exporter, 0u);
  ASSERT_NE(importer, 0u);

  kfd_ioctl_alloc_memory_of_gpu_args allocation{};
  allocation.size = kBoSize;
  allocation.gpu_id = kGpuId;
  allocation.flags = KFD_IOC_ALLOC_MEM_FLAGS_VRAM | KFD_IOC_ALLOC_MEM_FLAGS_WRITABLE;
  ASSERT_EQ(daemon_driver.ioctl(exporter, AMDKFD_IOC_ALLOC_MEMORY_OF_GPU, &allocation), 0);
  ASSERT_NE(allocation.va_addr, kImportVa);

  auto map_grant = [&](uint32_t process_id, uint64_t handle) {
    uint32_t gpu_id = kGpuId;
    kfd_ioctl_map_memory_to_gpu_args map{};
    map.handle = handle;
    map.n_devices = 1;
    map.device_ids_array_ptr = reinterpret_cast<uint64_t>(&gpu_id);
    return daemon_driver.ioctl(process_id, AMDKFD_IOC_MAP_MEMORY_TO_GPU, &map);
  };
  ASSERT_EQ(map_grant(exporter, allocation.handle), 0);

  auto source_process = daemon_driver.find_process(exporter);
  ASSERT_NE(source_process, nullptr);
  const auto before_export = source_process->gpu_peer_backing_grant(kGpuId, allocation.va_addr, 1);
  ASSERT_TRUE(before_export.admission.allowed);
  EXPECT_FALSE(before_export.backing);

  kfd_ioctl_ipc_export_handle_args exported{};
  exported.handle = allocation.handle;
  exported.gpu_id = kGpuId;
  ASSERT_EQ(daemon_driver.ioctl(exporter, AMDKFD_IOC_IPC_EXPORT_HANDLE, &exported), 0);

  kfd_ioctl_ipc_import_handle_args imported{};
  std::copy(std::begin(exported.share_handle), std::end(exported.share_handle),
            std::begin(imported.share_handle));
  imported.gpu_id = kGpuId;
  imported.va_addr = kImportVa;
  ASSERT_EQ(daemon_driver.ioctl(importer, AMDKFD_IOC_IPC_IMPORT_HANDLE, &imported), 0);
  ASSERT_EQ(map_grant(importer, imported.handle), 0);

  auto importer_process = daemon_driver.find_process(importer);
  ASSERT_NE(importer_process, nullptr);
  const auto source_grant =
      source_process->gpu_peer_backing_grant(kGpuId, allocation.va_addr + kOffset, 8);
  const auto imported_grant =
      importer_process->gpu_peer_backing_grant(kGpuId, kImportVa + kOffset, 8);
  ASSERT_TRUE(source_grant.admission.allowed);
  ASSERT_TRUE(imported_grant.admission.allowed);
  ASSERT_TRUE(source_grant.backing);
  ASSERT_TRUE(imported_grant.backing);
  EXPECT_TRUE(source_process->gpu_access_grant(kGpuId, allocation.va_addr + kOffset, 8).allowed);
  EXPECT_TRUE(source_grant.backing.same_backing(imported_grant.backing));
  EXPECT_EQ(source_grant.backing.data(), imported_grant.backing.data());
  EXPECT_EQ(source_grant.backing.file_offset(), kOffset);
  EXPECT_EQ(imported_grant.backing.file_offset(), kOffset);
  EXPECT_EQ(imported_grant.backing.size(), 8u);
  EXPECT_EQ(imported_grant.backing.owner_gpu_id(), kGpuId);

  void *source_host_ptr = nullptr;
  void *import_host_ptr = nullptr;
  {
    std::lock_guard lock(source_process->alloc_mutex_);
    source_host_ptr = source_process->allocations_.at(allocation.handle).host_ptr;
  }
  {
    std::lock_guard lock(importer_process->alloc_mutex_);
    import_host_ptr = importer_process->allocations_.at(imported.handle).host_ptr;
  }
  EXPECT_NE(source_host_ptr, import_host_ptr);
  EXPECT_NE(source_grant.backing.data() - kOffset, source_host_ptr);
  EXPECT_NE(imported_grant.backing.data() - kOffset, import_host_ptr);

  source_grant.backing.bytes()[0] = std::byte{0x5a};
  EXPECT_EQ(imported_grant.backing.bytes()[0], std::byte{0x5a});
  EXPECT_EQ(static_cast<std::byte *>(import_host_ptr)[kOffset], std::byte{0x5a});
  EXPECT_FALSE(importer_process->gpu_peer_backing_grant(kGpuId, kImportVa + kBoSize - 1, 2)
                   .admission.allowed);
  EXPECT_FALSE(importer_process->gpu_peer_backing_grant(kGpuId, kImportVa, 0).admission.allowed);

  kfd_ioctl_free_memory_of_gpu_args free{};
  free.handle = allocation.handle;
  ASSERT_EQ(daemon_driver.ioctl(exporter, AMDKFD_IOC_FREE_MEMORY_OF_GPU, &free), 0);
  EXPECT_FALSE(source_process->gpu_peer_backing_grant(kGpuId, allocation.va_addr + kOffset, 8)
                   .admission.allowed);
  imported.va_addr = kImportVa + 2 * kBoSize;
  EXPECT_EQ(daemon_driver.ioctl(importer, AMDKFD_IOC_IPC_IMPORT_HANDLE, &imported), -EINVAL);
  ASSERT_EQ(daemon_driver.close(exporter), 0);
  EXPECT_TRUE(
      importer_process->gpu_peer_backing_grant(kGpuId, kImportVa + kOffset, 8).admission.allowed);

  free.handle = imported.handle;
  ASSERT_EQ(daemon_driver.ioctl(importer, AMDKFD_IOC_FREE_MEMORY_OF_GPU, &free), 0);
  EXPECT_FALSE(
      importer_process->gpu_peer_backing_grant(kGpuId, kImportVa + kOffset, 8).admission.allowed);

  kfd_ioctl_alloc_memory_of_gpu_args reused{};
  reused.va_addr = kImportVa;
  reused.size = kBoSize;
  reused.gpu_id = kGpuId;
  reused.flags = KFD_IOC_ALLOC_MEM_FLAGS_VRAM | KFD_IOC_ALLOC_MEM_FLAGS_WRITABLE;
  ASSERT_EQ(daemon_driver.ioctl(importer, AMDKFD_IOC_ALLOC_MEMORY_OF_GPU, &reused), 0);
  ASSERT_EQ(map_grant(importer, reused.handle), 0);
  const auto reused_grant =
      importer_process->gpu_peer_backing_grant(kGpuId, kImportVa + kOffset, 8);
  EXPECT_TRUE(reused_grant.admission.allowed);
  EXPECT_FALSE(reused_grant.backing);
  source_grant.backing.bytes()[0] = std::byte{0xa7};
  {
    std::lock_guard lock(importer_process->alloc_mutex_);
    EXPECT_NE(static_cast<std::byte *>(
                  importer_process->allocations_.at(reused.handle).host_ptr)[kOffset],
              std::byte{0xa7});
  }

  ASSERT_EQ(daemon_driver.close(importer), 0);
  EXPECT_EQ(source_grant.backing.bytes()[0], std::byte{0xa7});
  EXPECT_EQ(imported_grant.backing.bytes()[0], std::byte{0xa7});
}

TEST_F(KfdIoctlTest, IpcPeerBackingDeniesIneligibleAndSealsBackingSize) {
  rocjitsu::SimulatedKfd daemon_driver({soc_}, {kGpuId}, /*daemon_mode=*/true);
  const uint32_t process_id = daemon_driver.open_process(/*client_pid=*/4242);
  ASSERT_NE(process_id, 0u);
  auto process = daemon_driver.find_process(process_id);
  ASSERT_NE(process, nullptr);

  alignas(4096) std::array<std::byte, 4096> userptr_page{};
  for (uint32_t kind : {KFD_IOC_ALLOC_MEM_FLAGS_GTT, KFD_IOC_ALLOC_MEM_FLAGS_USERPTR,
                        KFD_IOC_ALLOC_MEM_FLAGS_DOORBELL}) {
    kfd_ioctl_alloc_memory_of_gpu_args allocation{};
    if (kind == KFD_IOC_ALLOC_MEM_FLAGS_USERPTR) {
      allocation.mmap_offset = reinterpret_cast<uint64_t>(userptr_page.data());
    }
    allocation.size = 4096;
    allocation.gpu_id = kGpuId;
    allocation.flags = kind | KFD_IOC_ALLOC_MEM_FLAGS_WRITABLE;
    ASSERT_EQ(daemon_driver.ioctl(process_id, AMDKFD_IOC_ALLOC_MEMORY_OF_GPU, &allocation), 0);

    kfd_ioctl_ipc_export_handle_args exported{};
    exported.handle = allocation.handle;
    exported.gpu_id = kGpuId;
    const int export_result =
        daemon_driver.ioctl(process_id, AMDKFD_IOC_IPC_EXPORT_HANDLE, &exported);
    if (kind == KFD_IOC_ALLOC_MEM_FLAGS_DOORBELL) {
      EXPECT_EQ(export_result, -EINVAL);
    } else if (kind == KFD_IOC_ALLOC_MEM_FLAGS_USERPTR) {
      EXPECT_EQ(export_result, -EPERM);
    } else {
      ASSERT_EQ(export_result, 0);
    }
    {
      std::lock_guard lock(process->alloc_mutex_);
      EXPECT_FALSE(process->allocations_.at(allocation.handle).backing_owner);
    }
    if (kind == KFD_IOC_ALLOC_MEM_FLAGS_GTT) {
      uint32_t gpu_id = kGpuId;
      kfd_ioctl_map_memory_to_gpu_args map{};
      map.handle = allocation.handle;
      map.n_devices = 1;
      map.device_ids_array_ptr = reinterpret_cast<uint64_t>(&gpu_id);
      ASSERT_EQ(daemon_driver.ioctl(process_id, AMDKFD_IOC_MAP_MEMORY_TO_GPU, &map), 0);
      const auto grant = process->gpu_peer_backing_grant(kGpuId, allocation.va_addr, 1);
      EXPECT_TRUE(grant.admission.allowed);
      EXPECT_FALSE(grant.backing);
    }
  }

  kfd_ioctl_alloc_memory_of_gpu_args grown{};
  grown.size = 4096;
  grown.gpu_id = kGpuId;
  grown.flags = KFD_IOC_ALLOC_MEM_FLAGS_VRAM | KFD_IOC_ALLOC_MEM_FLAGS_WRITABLE;
  ASSERT_EQ(daemon_driver.ioctl(process_id, AMDKFD_IOC_ALLOC_MEMORY_OF_GPU, &grown), 0);
  const int fd = daemon_driver.get_mmap_memfd(process_id, grown.mmap_offset);
  ASSERT_GE(fd, 0);
  ASSERT_NE(rocjitsu::fcntl_memory_backing(fd, F_GET_SEALS, 0) & F_SEAL_GROW, 0);
  EXPECT_EQ(ftruncate(fd, 8192), -1);
  struct stat backing_stat {};
  ASSERT_EQ(rocjitsu::stat_memory_backing(fd, &backing_stat), 0);
  EXPECT_EQ(backing_stat.st_size, 4096);
  kfd_ioctl_ipc_export_handle_args exported{};
  exported.handle = grown.handle;
  exported.gpu_id = kGpuId;
  EXPECT_EQ(daemon_driver.ioctl(process_id, AMDKFD_IOC_IPC_EXPORT_HANDLE, &exported), 0);
  {
    std::lock_guard lock(process->alloc_mutex_);
    EXPECT_TRUE(process->allocations_.at(grown.handle).backing_owner);
  }
  EXPECT_EQ(daemon_driver.close(process_id), 0);

  kfd_ioctl_alloc_memory_of_gpu_args unbacked{};
  unbacked.va_addr = 0x7600000000ULL;
  unbacked.size = 4096;
  unbacked.gpu_id = kGpuId;
  unbacked.flags = KFD_IOC_ALLOC_MEM_FLAGS_VRAM | KFD_IOC_ALLOC_MEM_FLAGS_PUBLIC |
                   KFD_IOC_ALLOC_MEM_FLAGS_WRITABLE;
  ASSERT_EQ(driver_->ioctl(AMDKFD_IOC_ALLOC_MEMORY_OF_GPU, &unbacked), 0);
  auto local_process = driver_->find_process(driver_->local_process_id());
  ASSERT_NE(local_process, nullptr);
  {
    std::lock_guard lock(local_process->alloc_mutex_);
    EXPECT_EQ(local_process->allocations_.at(unbacked.handle).host_ptr, nullptr);
  }
  exported.handle = unbacked.handle;
  ASSERT_EQ(driver_->ioctl(AMDKFD_IOC_IPC_EXPORT_HANDLE, &exported), 0);
  {
    std::lock_guard lock(local_process->alloc_mutex_);
    EXPECT_FALSE(local_process->allocations_.at(unbacked.handle).backing_owner);
  }
  kfd_ioctl_free_memory_of_gpu_args free{};
  free.handle = unbacked.handle;
  EXPECT_EQ(driver_->ioctl(AMDKFD_IOC_FREE_MEMORY_OF_GPU, &free), 0);
}

TEST_F(KfdIoctlTest, IpcPeerBackingDeniesMissingAndPartialSourceMappings) {
  constexpr size_t kBoSize = 8192;
  for (size_t mapped_bytes : {size_t{0}, kBoSize / 2}) {
    kfd_ioctl_alloc_memory_of_gpu_args allocation{};
    allocation.size = kBoSize;
    allocation.gpu_id = kGpuId;
    allocation.flags = KFD_IOC_ALLOC_MEM_FLAGS_VRAM | KFD_IOC_ALLOC_MEM_FLAGS_PUBLIC |
                       KFD_IOC_ALLOC_MEM_FLAGS_WRITABLE;
    ASSERT_EQ(driver_->ioctl(AMDKFD_IOC_ALLOC_MEMORY_OF_GPU, &allocation), 0);
    if (mapped_bytes != 0) {
      void *mapped = driver_->mmap(nullptr, mapped_bytes, PROT_READ | PROT_WRITE, MAP_SHARED,
                                   static_cast<off_t>(allocation.mmap_offset));
      ASSERT_NE(mapped, MAP_FAILED);
    }

    kfd_ioctl_ipc_export_handle_args exported{};
    exported.handle = allocation.handle;
    exported.gpu_id = kGpuId;
    ASSERT_EQ(driver_->ioctl(AMDKFD_IOC_IPC_EXPORT_HANDLE, &exported), 0);

    auto process = driver_->find_process(driver_->local_process_id());
    ASSERT_NE(process, nullptr);
    {
      std::lock_guard lock(process->alloc_mutex_);
      const auto &source = process->allocations_.at(allocation.handle);
      ASSERT_GE(source.backing_fd, 0);
      EXPECT_EQ(source.host_mapping_size, mapped_bytes);
      EXPECT_FALSE(source.backing_owner);
    }

    uint32_t gpu_id = kGpuId;
    kfd_ioctl_map_memory_to_gpu_args map{};
    map.handle = allocation.handle;
    map.n_devices = 1;
    map.device_ids_array_ptr = reinterpret_cast<uint64_t>(&gpu_id);
    ASSERT_EQ(driver_->ioctl(AMDKFD_IOC_MAP_MEMORY_TO_GPU, &map), 0);
    const auto grant = process->gpu_peer_backing_grant(kGpuId, allocation.va_addr, 1);
    EXPECT_TRUE(grant.admission.allowed);
    EXPECT_FALSE(grant.backing);
    uint64_t local_backing_id = 0;
    {
      std::lock_guard lock(process->alloc_mutex_);
      const auto &source = process->allocations_.at(allocation.handle);
      ASSERT_TRUE(source.local_backing_owner);
      local_backing_id = source.local_backing_owner->backing_id();
    }
    kfd_ioctl_ipc_export_handle_args repeated{};
    repeated.handle = allocation.handle;
    repeated.gpu_id = kGpuId;
    EXPECT_EQ(driver_->ioctl(AMDKFD_IOC_IPC_EXPORT_HANDLE, &repeated), 0);
    {
      std::lock_guard lock(process->alloc_mutex_);
      const auto &source = process->allocations_.at(allocation.handle);
      EXPECT_FALSE(source.backing_owner);
      ASSERT_TRUE(source.local_backing_owner);
      EXPECT_EQ(source.local_backing_owner->backing_id(), local_backing_id);
      EXPECT_EQ(source.host_mapping_size, mapped_bytes);
    }

    kfd_ioctl_free_memory_of_gpu_args free{};
    free.handle = allocation.handle;
    EXPECT_EQ(driver_->ioctl(AMDKFD_IOC_FREE_MEMORY_OF_GPU, &free), 0);
  }
}

TEST_F(KfdIoctlTest, UncachedVramExportKeepsUcPolicyAcrossUnmapAndRemap) {
  using rocjitsu::amdgpu::Mtype;
  constexpr size_t kPage = 4096;
  constexpr size_t kBoSize = 2 * kPage;
  for (const size_t mapped_bytes : {kBoSize, kPage}) {
    SCOPED_TRACE(mapped_bytes);
    kfd_ioctl_alloc_memory_of_gpu_args allocation{};
    allocation.size = kBoSize;
    allocation.gpu_id = kGpuId;
    allocation.flags = KFD_IOC_ALLOC_MEM_FLAGS_VRAM | KFD_IOC_ALLOC_MEM_FLAGS_PUBLIC |
                       KFD_IOC_ALLOC_MEM_FLAGS_WRITABLE | KFD_IOC_ALLOC_MEM_FLAGS_UNCACHED;
    ASSERT_EQ(driver_->ioctl(AMDKFD_IOC_ALLOC_MEMORY_OF_GPU, &allocation), 0);
    auto *host = static_cast<uint8_t *>(driver_->mmap(nullptr, mapped_bytes, PROT_READ | PROT_WRITE,
                                                      MAP_SHARED,
                                                      static_cast<off_t>(allocation.mmap_offset)));
    ASSERT_NE(host, MAP_FAILED);
    host[0] = 0xa6;
    uint32_t gpu_id = kGpuId;
    kfd_ioctl_map_memory_to_gpu_args map{};
    map.handle = allocation.handle;
    map.n_devices = 1;
    map.device_ids_array_ptr = reinterpret_cast<uint64_t>(&gpu_id);
    ASSERT_EQ(driver_->ioctl(AMDKFD_IOC_MAP_MEMORY_TO_GPU, &map), 0);
    const auto process = driver_->find_process(driver_->local_process_id());
    ASSERT_NE(process, nullptr);
    {
      std::lock_guard lock(process->alloc_mutex_);
      const auto &record = process->allocations_.at(allocation.handle);
      EXPECT_FALSE(record.backing_owner);
      EXPECT_FALSE(record.local_backing_owner);
      EXPECT_EQ(record.host_mapping_size, mapped_bytes);
    }

    kfd_ioctl_ipc_export_handle_args exported{};
    exported.handle = allocation.handle;
    exported.gpu_id = kGpuId;
    ASSERT_EQ(driver_->ioctl(AMDKFD_IOC_IPC_EXPORT_HANDLE, &exported), 0);
    {
      std::lock_guard lock(process->alloc_mutex_);
      const auto &record = process->allocations_.at(allocation.handle);
      EXPECT_EQ(static_cast<bool>(record.backing_owner), mapped_bytes == kBoSize);
      EXPECT_FALSE(record.local_backing_owner);
      EXPECT_TRUE(record.ipc_shared);
      EXPECT_EQ(record.ipc_export_retains_local_policy, mapped_bytes != kBoSize);
    }
    const auto peer = process->gpu_peer_backing_grant(kGpuId, allocation.va_addr, 1);
    EXPECT_TRUE(peer.admission.allowed);
    EXPECT_EQ(static_cast<bool>(peer.backing), mapped_bytes == kBoSize);
    {
      std::shared_lock lock(process->page_table_mutex_);
      const auto page =
          process->page_table_.find(allocation.va_addr >> rocjitsu::KfdProcess::kPageShift);
      ASSERT_NE(page, process->page_table_.end());
      EXPECT_EQ(page->second.mtype, Mtype::UC);
    }

    kfd_ioctl_unmap_memory_from_gpu_args unmap{};
    unmap.handle = allocation.handle;
    unmap.n_devices = 1;
    unmap.device_ids_array_ptr = reinterpret_cast<uint64_t>(&gpu_id);
    ASSERT_EQ(driver_->ioctl(AMDKFD_IOC_UNMAP_MEMORY_FROM_GPU, &unmap), 0);
    EXPECT_EQ(unmap.n_success, 1u);
    EXPECT_FALSE(process->gpu_access_grant(kGpuId, allocation.va_addr, 1).allowed);
    map.n_success = 0;
    ASSERT_EQ(driver_->ioctl(AMDKFD_IOC_MAP_MEMORY_TO_GPU, &map), 0);
    EXPECT_EQ(map.n_success, 1u);
    EXPECT_TRUE(process->gpu_access_grant(kGpuId, allocation.va_addr, 1).allowed);
    {
      std::lock_guard lock(process->alloc_mutex_);
      const auto &record = process->allocations_.at(allocation.handle);
      EXPECT_FALSE(record.local_backing_owner);
      EXPECT_EQ(record.host_mapping_size, mapped_bytes);
      EXPECT_EQ(static_cast<bool>(record.backing_owner), mapped_bytes == kBoSize);
    }
    {
      std::shared_lock lock(process->page_table_mutex_);
      const auto page =
          process->page_table_.find(allocation.va_addr >> rocjitsu::KfdProcess::kPageShift);
      ASSERT_NE(page, process->page_table_.end());
      EXPECT_EQ(page->second.mtype, Mtype::UC);
    }
    EXPECT_EQ(host[0], 0xa6);
    kfd_ioctl_free_memory_of_gpu_args free{};
    free.handle = allocation.handle;
    EXPECT_EQ(driver_->ioctl(AMDKFD_IOC_FREE_MEMORY_OF_GPU, &free), 0);
  }
}

TEST_F(KfdIoctlTest, GemMapReclaimsOnlyMappedBytesOfFreedKfdRange) {
  constexpr uint64_t kVa = 0x3000000000ULL;
  constexpr size_t kPage = rocjitsu::KfdProcess::kPageSize;
  auto process = driver_->find_process(driver_->local_process_id());
  ASSERT_TRUE(process);

  kfd_ioctl_alloc_memory_of_gpu_args allocation{};
  allocation.va_addr = kVa;
  allocation.size = 3 * kPage;
  allocation.gpu_id = kGpuId;
  allocation.flags = KFD_IOC_ALLOC_MEM_FLAGS_VRAM | KFD_IOC_ALLOC_MEM_FLAGS_WRITABLE;
  ASSERT_EQ(driver_->ioctl(AMDKFD_IOC_ALLOC_MEMORY_OF_GPU, &allocation), 0);
  kfd_ioctl_free_memory_of_gpu_args free{};
  free.handle = allocation.handle;
  ASSERT_EQ(driver_->ioctl(AMDKFD_IOC_FREE_MEMORY_OF_GPU, &free), 0);
  ASSERT_FALSE(process->gpu_access_grant(kGpuId, kVa + kPage, kPage).allowed);

  alignas(kPage) std::array<std::byte, kPage> backing{};
  auto transaction = driver_->begin_gem_va_transaction();
  ASSERT_TRUE(transaction);
  ASSERT_EQ(transaction->map(kVa + kPage, backing.data(), kPage, allocation.flags, false, 1), 0);
  EXPECT_TRUE(process->gpu_access_grant(kGpuId, kVa + kPage, kPage).allowed);
  EXPECT_FALSE(process->gpu_access_grant(kGpuId, kVa, kPage).allowed);
  EXPECT_FALSE(process->gpu_access_grant(kGpuId, kVa + 2 * kPage, kPage).allowed);
  EXPECT_TRUE(transaction->unmap(kVa + kPage, kPage, 1));
}

TEST_F(KfdIoctlTest, ExportedUncachedVramPolicyMapsGemPagesAfterSourceFree) {
  using rocjitsu::amdgpu::Mtype;
  constexpr uint64_t kVa = 0x3000000000ULL;
  kfd_ioctl_alloc_memory_of_gpu_args allocation{};
  allocation.size = 4096;
  allocation.gpu_id = kGpuId;
  allocation.flags = KFD_IOC_ALLOC_MEM_FLAGS_VRAM | KFD_IOC_ALLOC_MEM_FLAGS_WRITABLE |
                     KFD_IOC_ALLOC_MEM_FLAGS_UNCACHED;
  ASSERT_EQ(driver_->ioctl(AMDKFD_IOC_ALLOC_MEMORY_OF_GPU, &allocation), 0);
  kfd_ioctl_export_dmabuf_args exported{};
  exported.handle = allocation.handle;
  ASSERT_EQ(driver_->ioctl(AMDKFD_IOC_EXPORT_DMABUF, &exported), 0);
  const util::UniqueHandle export_fd{static_cast<int>(exported.dmabuf_fd)};
  ASSERT_TRUE(export_fd);
  kfd_ioctl_free_memory_of_gpu_args free{};
  free.handle = allocation.handle;
  ASSERT_EQ(driver_->ioctl(AMDKFD_IOC_FREE_MEMORY_OF_GPU, &free), 0);

  uint32_t flags = 0;
  ASSERT_EQ(rocjitsu::get_memory_backing_alloc_flags(export_fd.get(), &flags), 1);
  EXPECT_NE(flags & KFD_IOC_ALLOC_MEM_FLAGS_VRAM, 0u);
  EXPECT_NE(flags & KFD_IOC_ALLOC_MEM_FLAGS_UNCACHED, 0u);
  kfd_ioctl_import_dmabuf_args imported{};
  imported.dmabuf_fd = export_fd.get();
  imported.gpu_id = kGpuId;
  ASSERT_EQ(driver_->ioctl(AMDKFD_IOC_IMPORT_DMABUF, &imported), 0);
  kfd_ioctl_export_dmabuf_args reexported{};
  reexported.handle = imported.handle;
  ASSERT_EQ(driver_->ioctl(AMDKFD_IOC_EXPORT_DMABUF, &reexported), 0);
  const util::UniqueHandle reexport_fd{static_cast<int>(reexported.dmabuf_fd)};
  ASSERT_TRUE(reexport_fd);
  uint32_t reexport_flags = 0;
  ASSERT_EQ(rocjitsu::get_memory_backing_alloc_flags(reexport_fd.get(), &reexport_flags), 1);
  EXPECT_EQ(reexport_flags, flags);
  kfd_ioctl_ipc_export_handle_args ipc{};
  ipc.handle = imported.handle;
  ipc.gpu_id = kGpuId;
  ASSERT_EQ(driver_->ioctl(AMDKFD_IOC_IPC_EXPORT_HANDLE, &ipc), 0);
  kfd_ioctl_ipc_import_handle_args ipc_import{};
  std::memcpy(ipc_import.share_handle, ipc.share_handle, sizeof(ipc.share_handle));
  ipc_import.gpu_id = kGpuId;
  ASSERT_EQ(driver_->ioctl(AMDKFD_IOC_IPC_IMPORT_HANDLE, &ipc_import), 0);
  kfd_ioctl_export_dmabuf_args chained_export{};
  chained_export.handle = ipc_import.handle;
  ASSERT_EQ(driver_->ioctl(AMDKFD_IOC_EXPORT_DMABUF, &chained_export), 0);
  const util::UniqueHandle chained_fd{static_cast<int>(chained_export.dmabuf_fd)};
  ASSERT_TRUE(chained_fd);
  uint32_t chained_flags = 0;
  ASSERT_EQ(rocjitsu::get_memory_backing_alloc_flags(chained_fd.get(), &chained_flags), 1);
  EXPECT_EQ(chained_flags, flags);
  free.handle = ipc_import.handle;
  ASSERT_EQ(driver_->ioctl(AMDKFD_IOC_FREE_MEMORY_OF_GPU, &free), 0);
  free.handle = imported.handle;
  ASSERT_EQ(driver_->ioctl(AMDKFD_IOC_FREE_MEMORY_OF_GPU, &free), 0);
  void *host = rocjitsu::map_memory_backing(nullptr, 4096, PROT_READ | PROT_WRITE, MAP_SHARED,
                                            export_fd.get(), 0);
  ASSERT_NE(host, MAP_FAILED);
  std::shared_ptr<void> backing(host, [](void *ptr) { ::munmap(ptr, 4096); });
  auto transaction = driver_->begin_gem_va_transaction();
  ASSERT_TRUE(transaction);
  ASSERT_EQ(transaction->map_backing(kVa, backing, 4096, flags, 1), 0);
  transaction.reset();
  auto process = driver_->find_process(driver_->local_process_id());
  ASSERT_TRUE(process);
  {
    std::shared_lock lock(process->page_table_mutex_);
    const auto page = process->page_table_.find(kVa >> rocjitsu::KfdProcess::kPageShift);
    ASSERT_NE(page, process->page_table_.end());
    EXPECT_EQ(page->second.mtype, Mtype::UC);
  }
  transaction = driver_->begin_gem_va_transaction();
  ASSERT_TRUE(transaction);
  EXPECT_TRUE(transaction->unmap(kVa, 4096, 1));
  transaction->release_backing(backing.get());
}

TEST_F(KfdIoctlTest, TaggedCacheableVramImportKeepsLocalUcAndReexportPolicy) {
  kfd_ioctl_alloc_memory_of_gpu_args allocation{};
  allocation.size = 4096;
  allocation.gpu_id = kGpuId;
  allocation.flags = KFD_IOC_ALLOC_MEM_FLAGS_VRAM | KFD_IOC_ALLOC_MEM_FLAGS_WRITABLE;
  ASSERT_EQ(driver_->ioctl(AMDKFD_IOC_ALLOC_MEMORY_OF_GPU, &allocation), 0);
  kfd_ioctl_export_dmabuf_args exported{};
  exported.handle = allocation.handle;
  ASSERT_EQ(driver_->ioctl(AMDKFD_IOC_EXPORT_DMABUF, &exported), 0);
  const util::UniqueHandle export_fd{static_cast<int>(exported.dmabuf_fd)};
  ASSERT_TRUE(export_fd);
  uint32_t flags = 0;
  ASSERT_EQ(rocjitsu::get_memory_backing_alloc_flags(export_fd.get(), &flags), 1);
  EXPECT_NE(flags & KFD_IOC_ALLOC_MEM_FLAGS_COHERENT, 0u);
  void *host = rocjitsu::map_memory_backing(nullptr, 4096, PROT_READ | PROT_WRITE, MAP_SHARED,
                                            export_fd.get(), 0);
  ASSERT_NE(host, MAP_FAILED);

  kfd_ioctl_import_dmabuf_args imported{};
  imported.dmabuf_fd = export_fd.get();
  imported.gpu_id = kGpuId;
  imported.va_addr = reinterpret_cast<uint64_t>(host);
  ASSERT_EQ(driver_->ioctl(AMDKFD_IOC_IMPORT_DMABUF, &imported), 0);
  uint32_t gpu_id = kGpuId;
  kfd_ioctl_map_memory_to_gpu_args map{};
  map.handle = imported.handle;
  map.n_devices = 1;
  map.device_ids_array_ptr = reinterpret_cast<uint64_t>(&gpu_id);
  ASSERT_EQ(driver_->ioctl(AMDKFD_IOC_MAP_MEMORY_TO_GPU, &map), 0);
  const auto process = driver_->find_process(driver_->local_process_id());
  ASSERT_TRUE(process);
  {
    std::shared_lock lock(process->page_table_mutex_);
    const auto page =
        process->page_table_.find(imported.va_addr >> rocjitsu::KfdProcess::kPageShift);
    ASSERT_NE(page, process->page_table_.end());
    EXPECT_EQ(page->second.mtype, rocjitsu::amdgpu::Mtype::UC);
  }
  kfd_ioctl_export_dmabuf_args reexported{};
  reexported.handle = imported.handle;
  ASSERT_EQ(driver_->ioctl(AMDKFD_IOC_EXPORT_DMABUF, &reexported), 0);
  const util::UniqueHandle reexport_fd{static_cast<int>(reexported.dmabuf_fd)};
  ASSERT_TRUE(reexport_fd);
  uint32_t reexport_flags = 0;
  ASSERT_EQ(rocjitsu::get_memory_backing_alloc_flags(reexport_fd.get(), &reexport_flags), 1);
  EXPECT_EQ(reexport_flags, flags);
  kfd_ioctl_free_memory_of_gpu_args free{};
  free.handle = imported.handle;
  EXPECT_EQ(driver_->ioctl(AMDKFD_IOC_FREE_MEMORY_OF_GPU, &free), 0);
  free.handle = allocation.handle;
  EXPECT_EQ(driver_->ioctl(AMDKFD_IOC_FREE_MEMORY_OF_GPU, &free), 0);
  EXPECT_EQ(::munmap(host, 4096), 0);
}

TEST_F(KfdIoctlTest, GemVaReplacementRetainsOldPagesUntilCommit) {
  constexpr uint64_t kVa = 0x3100000000ULL;
  auto original =
      std::shared_ptr<void>(new uint8_t[8192], [](void *p) { delete[] static_cast<uint8_t *>(p); });
  auto rejected = std::shared_ptr<void>(new uint8_t[12288],
                                        [](void *p) { delete[] static_cast<uint8_t *>(p); });
  auto replacement =
      std::shared_ptr<void>(new uint8_t[4096], [](void *p) { delete[] static_cast<uint8_t *>(p); });
  uint8_t foreign[4096]{};
  auto process = driver_->find_process(driver_->local_process_id());
  ASSERT_TRUE(process);
  ASSERT_EQ(process->map_pages(kVa + 8192, foreign, 4096, rocjitsu::amdgpu::Mtype::RW,
                               rocjitsu::KfdProcess::HostExtentOwner::Application,
                               {rocjitsu::KfdProcess::VaOwnerKind::Kfd, 0}),
            rocjitsu::KfdProcess::PageTableMutationResult::Applied);
  auto transaction = driver_->begin_gem_va_transaction();
  ASSERT_TRUE(transaction);
  ASSERT_EQ(transaction->map_backing(kVa, original, 8192, 0, 17), 0);
  EXPECT_EQ(transaction->map_backing(kVa, rejected, 12288, 0, 17), -EINVAL);
  {
    std::shared_lock lock(process->page_table_mutex_);
    for (uint64_t offset : {0ull, 4096ull}) {
      const auto page =
          process->page_table_.find((kVa + offset) >> rocjitsu::KfdProcess::kPageShift);
      ASSERT_NE(page, process->page_table_.end());
      ASSERT_FALSE(page->second.host_extents.empty());
      EXPECT_EQ(page->second.host_extents.front().host_ptr,
                static_cast<uint8_t *>(original.get()) + offset);
    }
  }
  ASSERT_EQ(transaction->map_backing(kVa, replacement, 4096, 0, 17), 0);
  {
    std::shared_lock lock(process->page_table_mutex_);
    for (auto [offset, expected] : {std::pair<uint64_t, void *>{0, replacement.get()},
                                    {4096, static_cast<uint8_t *>(original.get()) + 4096}}) {
      const auto page =
          process->page_table_.find((kVa + offset) >> rocjitsu::KfdProcess::kPageShift);
      ASSERT_NE(page, process->page_table_.end());
      ASSERT_FALSE(page->second.host_extents.empty());
      EXPECT_EQ(page->second.host_extents.front().host_ptr, expected);
    }
  }
  EXPECT_TRUE(transaction->unmap(kVa, 8192, 17));
  transaction->release_backing(original.get());
  transaction->release_backing(replacement.get());
  transaction.reset();
  EXPECT_EQ(process->unmap_pages(kVa + 8192, 4096, {rocjitsu::KfdProcess::VaOwnerKind::Kfd, 0}),
            rocjitsu::KfdProcess::PageTableMutationResult::Applied);
}

TEST_F(KfdIoctlTest, CacheableVramDmabufExportRejectsLaterUcPeerPromotion) {
  for (bool map_before_export : {false, true}) {
    SCOPED_TRACE(map_before_export);
    kfd_ioctl_alloc_memory_of_gpu_args allocation{};
    allocation.size = 4096;
    allocation.gpu_id = kGpuId;
    allocation.flags = KFD_IOC_ALLOC_MEM_FLAGS_VRAM | KFD_IOC_ALLOC_MEM_FLAGS_PUBLIC |
                       KFD_IOC_ALLOC_MEM_FLAGS_WRITABLE;
    ASSERT_EQ(driver_->ioctl(AMDKFD_IOC_ALLOC_MEMORY_OF_GPU, &allocation), 0);
    void *host = driver_->mmap(nullptr, 4096, PROT_READ | PROT_WRITE, MAP_SHARED,
                               static_cast<off_t>(allocation.mmap_offset));
    ASSERT_NE(host, MAP_FAILED);
    uint32_t gpu_id = kGpuId;
    kfd_ioctl_map_memory_to_gpu_args map{};
    map.handle = allocation.handle;
    map.n_devices = 1;
    map.device_ids_array_ptr = reinterpret_cast<uint64_t>(&gpu_id);
    if (map_before_export) {
      ASSERT_EQ(driver_->ioctl(AMDKFD_IOC_MAP_MEMORY_TO_GPU, &map), 0);
    }
    kfd_ioctl_export_dmabuf_args exported{};
    exported.handle = allocation.handle;
    ASSERT_EQ(driver_->ioctl(AMDKFD_IOC_EXPORT_DMABUF, &exported), 0);
    const util::UniqueHandle export_fd{static_cast<int>(exported.dmabuf_fd)};
    ASSERT_TRUE(export_fd);
    uint32_t flags = 0;
    ASSERT_EQ(rocjitsu::get_memory_backing_alloc_flags(export_fd.get(), &flags), 1);
    EXPECT_NE(flags & KFD_IOC_ALLOC_MEM_FLAGS_COHERENT, 0u);

    kfd_ioctl_ipc_export_handle_args ipc{};
    ipc.handle = allocation.handle;
    ipc.gpu_id = kGpuId;
    EXPECT_EQ(driver_->ioctl(AMDKFD_IOC_IPC_EXPORT_HANDLE, &ipc), -EOPNOTSUPP);
    const auto process = driver_->find_process(driver_->local_process_id());
    ASSERT_TRUE(process);
    {
      std::lock_guard lock(process->alloc_mutex_);
      const auto &record = process->allocations_.at(allocation.handle);
      EXPECT_FALSE(record.backing_owner);
      EXPECT_FALSE(record.backing_promotion_attempted);
      EXPECT_FALSE(record.ipc_shared);
    }
    if (!map_before_export) {
      ASSERT_EQ(driver_->ioctl(AMDKFD_IOC_MAP_MEMORY_TO_GPU, &map), 0);
    }
    {
      std::lock_guard lock(process->alloc_mutex_);
      const auto &record = process->allocations_.at(allocation.handle);
      EXPECT_FALSE(record.backing_owner);
      EXPECT_TRUE(record.local_backing_owner);
    }
    {
      std::shared_lock lock(process->page_table_mutex_);
      const auto page =
          process->page_table_.find(allocation.va_addr >> rocjitsu::KfdProcess::kPageShift);
      ASSERT_NE(page, process->page_table_.end());
      EXPECT_EQ(page->second.mtype, rocjitsu::amdgpu::Mtype::CC);
    }
    EXPECT_EQ(driver_->munmap(host, 4096), 0);
    kfd_ioctl_free_memory_of_gpu_args free{};
    free.handle = allocation.handle;
    EXPECT_EQ(driver_->ioctl(AMDKFD_IOC_FREE_MEMORY_OF_GPU, &free), 0);
  }
}

TEST_F(KfdIoctlTest, IpcPromotedVramDmabufExportCarriesUcPolicy) {
  kfd_ioctl_alloc_memory_of_gpu_args allocation{};
  allocation.size = 4096;
  allocation.gpu_id = kGpuId;
  allocation.flags = KFD_IOC_ALLOC_MEM_FLAGS_VRAM | KFD_IOC_ALLOC_MEM_FLAGS_PUBLIC |
                     KFD_IOC_ALLOC_MEM_FLAGS_WRITABLE;
  ASSERT_EQ(driver_->ioctl(AMDKFD_IOC_ALLOC_MEMORY_OF_GPU, &allocation), 0);
  void *host = driver_->mmap(nullptr, 4096, PROT_READ | PROT_WRITE, MAP_SHARED,
                             static_cast<off_t>(allocation.mmap_offset));
  ASSERT_NE(host, MAP_FAILED);
  uint32_t gpu_id = kGpuId;
  kfd_ioctl_map_memory_to_gpu_args map{};
  map.handle = allocation.handle;
  map.n_devices = 1;
  map.device_ids_array_ptr = reinterpret_cast<uint64_t>(&gpu_id);
  ASSERT_EQ(driver_->ioctl(AMDKFD_IOC_MAP_MEMORY_TO_GPU, &map), 0);
  kfd_ioctl_ipc_export_handle_args ipc{};
  ipc.handle = allocation.handle;
  ipc.gpu_id = kGpuId;
  ASSERT_EQ(driver_->ioctl(AMDKFD_IOC_IPC_EXPORT_HANDLE, &ipc), 0);
  const auto process = driver_->find_process(driver_->local_process_id());
  ASSERT_TRUE(process);
  {
    std::lock_guard lock(process->alloc_mutex_);
    EXPECT_TRUE(process->allocations_.at(allocation.handle).backing_owner);
  }

  kfd_ioctl_export_dmabuf_args exported{};
  exported.handle = allocation.handle;
  ASSERT_EQ(driver_->ioctl(AMDKFD_IOC_EXPORT_DMABUF, &exported), 0);
  const util::UniqueHandle export_fd{static_cast<int>(exported.dmabuf_fd)};
  ASSERT_TRUE(export_fd);
  uint32_t flags = 0;
  ASSERT_EQ(rocjitsu::get_memory_backing_alloc_flags(export_fd.get(), &flags), 1);
  EXPECT_NE(flags & KFD_IOC_ALLOC_MEM_FLAGS_VRAM, 0u);
  EXPECT_NE(flags & KFD_IOC_ALLOC_MEM_FLAGS_UNCACHED, 0u);
  EXPECT_EQ(flags & KFD_IOC_ALLOC_MEM_FLAGS_GTT, 0u);
  EXPECT_EQ(driver_->munmap(host, 4096), 0);
  kfd_ioctl_free_memory_of_gpu_args free{};
  free.handle = allocation.handle;
  EXPECT_EQ(driver_->ioctl(AMDKFD_IOC_FREE_MEMORY_OF_GPU, &free), 0);
}

TEST_F(KfdIoctlTest, IpcPromotionPublishesDirtyLocalL2AndMscBeforeCanonicalAlias) {
  using rocjitsu::amdgpu::KfdPreparedProviderTestAccess;
  using rocjitsu::amdgpu::L2Cache;
  using rocjitsu::amdgpu::MemorySideCache;
  using rocjitsu::amdgpu::Mtype;
  constexpr size_t kPage = 4096;
  constexpr uint32_t kFirstL2Offset = 48;
  constexpr uint32_t kSecondL2Offset = 112;
  constexpr uint32_t kL2CleanOffset = 49;
  constexpr uint32_t kMscLineOffset = MemorySideCache::LINE_SIZE;
  constexpr uint32_t kMscDirtyOffset = kMscLineOffset + 16;
  constexpr uint32_t kMscCleanOffset = kMscLineOffset + 17;

  kfd_ioctl_alloc_memory_of_gpu_args allocation{};
  allocation.size = kPage;
  allocation.gpu_id = kGpuId;
  allocation.flags = KFD_IOC_ALLOC_MEM_FLAGS_VRAM | KFD_IOC_ALLOC_MEM_FLAGS_WRITABLE;
  ASSERT_EQ(driver_->ioctl(AMDKFD_IOC_ALLOC_MEMORY_OF_GPU, &allocation), 0);
  auto *host =
      static_cast<uint8_t *>(driver_->mmap(nullptr, kPage, PROT_READ | PROT_WRITE, MAP_SHARED,
                                           static_cast<off_t>(allocation.mmap_offset)));
  ASSERT_NE(host, MAP_FAILED);
  host[kFirstL2Offset] = 0x11;
  host[kSecondL2Offset] = 0x22;
  host[kL2CleanOffset] = 0x33;
  host[kMscDirtyOffset] = 0x44;
  host[kMscCleanOffset] = 0x55;
  uint32_t gpu_id = kGpuId;
  kfd_ioctl_map_memory_to_gpu_args map{};
  map.handle = allocation.handle;
  map.n_devices = 1;
  map.device_ids_array_ptr = reinterpret_cast<uint64_t>(&gpu_id);
  ASSERT_EQ(driver_->ioctl(AMDKFD_IOC_MAP_MEMORY_TO_GPU, &map), 0);

  const uint32_t process_id = driver_->local_process_id();
  const auto process = driver_->find_process(process_id);
  ASSERT_NE(process, nullptr);
  const auto vmid = soc_->gpu_vm().find_vmid(process_id);
  ASSERT_TRUE(vmid);
  const auto access = soc_->gpu_vm().snapshot(*vmid);
  ASSERT_TRUE(access);
  const auto local_aliases = process->gpu_local_alias_snapshot();
  const auto local = std::ranges::find_if(*local_aliases, [&](const auto &alias) {
    return alias.gpu_va == allocation.va_addr && alias.gpu_id == kGpuId;
  });
  ASSERT_NE(local, local_aliases->end());
  const uint64_t local_backing_id = local->backing_id;
  const uint64_t generation = local->admission_generation;
  int backing_fd = -1;
  {
    std::lock_guard lock(process->alloc_mutex_);
    const auto &record = process->allocations_.at(allocation.handle);
    ASSERT_FALSE(record.backing_owner);
    ASSERT_TRUE(record.local_backing_owner);
    EXPECT_EQ(record.local_backing_owner->backing_id(), local_backing_id);
    backing_fd = record.backing_fd;
  }
  ASSERT_GE(backing_fd, 0);
  auto *l2 = soc_->xcd(0)->l2_cache();
  ASSERT_NE(l2, nullptr);
  const std::array dirty_l2{
      std::pair<uint32_t, uint8_t>{kFirstL2Offset, 0xa1},
      std::pair<uint32_t, uint8_t>{kSecondL2Offset, 0xb2},
  };
  KfdPreparedProviderTestAccess::store_dirty_l2_bytes(
      *l2, allocation.va_addr, process_id, access->cache_identity(), generation, dirty_l2);
  ASSERT_GT(soc_->num_iods(), 0u);
  MemorySideCache *msc = soc_->iod(0)->msc();
  ASSERT_NE(msc, nullptr);
  std::array<uint8_t, MemorySideCache::LINE_SIZE> msc_line{};
  std::copy_n(host + kMscLineOffset, msc_line.size(), msc_line.begin());
  msc_line[16] = 0xc4;
  KfdPreparedProviderTestAccess::store_dirty_msc_line(*msc, allocation.va_addr + kMscLineOffset,
                                                      process_id, access->cache_identity(),
                                                      generation, msc_line);
  const uint64_t writes = l2->backing_write_transactions();
  EXPECT_TRUE(KfdPreparedProviderTestAccess::dirty_l2_byte(*l2, allocation.va_addr, process_id,
                                                           kFirstL2Offset));
  EXPECT_TRUE(KfdPreparedProviderTestAccess::dirty_l2_byte(*l2, allocation.va_addr, process_id,
                                                           kSecondL2Offset));
  EXPECT_TRUE(KfdPreparedProviderTestAccess::dirty_msc_line(
      *msc, allocation.va_addr + kMscLineOffset, process_id));
  std::array<uint8_t, L2Cache::LINE_SIZE> fd_l2{};
  ASSERT_EQ(read_backing_bytes(backing_fd, fd_l2.data(), fd_l2.size(), 0),
            static_cast<ssize_t>(fd_l2.size()));
  EXPECT_EQ(fd_l2[kFirstL2Offset], 0x11);
  EXPECT_EQ(fd_l2[kSecondL2Offset], 0x22);
  EXPECT_EQ(fd_l2[kL2CleanOffset], 0x33);
  std::array<uint8_t, 2> fd_msc{};
  ASSERT_EQ(read_backing_bytes(backing_fd, fd_msc.data(), fd_msc.size(), kMscDirtyOffset),
            static_cast<ssize_t>(fd_msc.size()));
  EXPECT_EQ(fd_msc, (std::array<uint8_t, 2>{0x44, 0x55}));
  {
    std::shared_lock lock(process->page_table_mutex_);
    const auto page =
        process->page_table_.find(allocation.va_addr >> rocjitsu::KfdProcess::kPageShift);
    ASSERT_NE(page, process->page_table_.end());
    EXPECT_EQ(page->second.mtype, Mtype::RW);
  }

  kfd_ioctl_ipc_export_handle_args exported{};
  exported.handle = allocation.handle;
  exported.gpu_id = kGpuId;
  ASSERT_EQ(driver_->ioctl(AMDKFD_IOC_IPC_EXPORT_HANDLE, &exported), 0);
  ASSERT_EQ(read_backing_bytes(backing_fd, fd_l2.data(), fd_l2.size(), 0),
            static_cast<ssize_t>(fd_l2.size()));
  EXPECT_EQ(fd_l2[kFirstL2Offset], 0xa1);
  EXPECT_EQ(fd_l2[kSecondL2Offset], 0xb2);
  EXPECT_EQ(fd_l2[kL2CleanOffset], 0x33);
  ASSERT_EQ(read_backing_bytes(backing_fd, fd_msc.data(), fd_msc.size(), kMscDirtyOffset),
            static_cast<ssize_t>(fd_msc.size()));
  EXPECT_EQ(fd_msc, (std::array<uint8_t, 2>{0xc4, 0x55}));
  EXPECT_EQ(host[kFirstL2Offset], 0xa1);
  EXPECT_EQ(host[kSecondL2Offset], 0xb2);
  EXPECT_EQ(host[kMscDirtyOffset], 0xc4);
  EXPECT_EQ(host[kMscCleanOffset], 0x55);
  EXPECT_EQ(l2->backing_write_transactions(), writes + 2);
  EXPECT_FALSE(KfdPreparedProviderTestAccess::dirty_l2_byte(*l2, allocation.va_addr, process_id,
                                                            kFirstL2Offset));
  EXPECT_FALSE(KfdPreparedProviderTestAccess::dirty_msc_line(
      *msc, allocation.va_addr + kMscLineOffset, process_id));
  EXPECT_TRUE(process->gpu_access_grant(kGpuId, allocation.va_addr, 1).allowed);
  const auto canonical_aliases = process->gpu_canonical_alias_snapshot();
  const auto canonical = std::ranges::find_if(*canonical_aliases, [&](const auto &alias) {
    return alias.gpu_va == allocation.va_addr && alias.gpu_id == kGpuId;
  });
  ASSERT_NE(canonical, canonical_aliases->end());
  EXPECT_EQ(canonical->backing_id, local_backing_id);
  EXPECT_EQ(canonical->admission_generation, generation);
  const auto backing = process->gpu_peer_backing_grant(kGpuId, allocation.va_addr, 1).backing;
  ASSERT_TRUE(backing);
  EXPECT_EQ(backing.backing_id(), local_backing_id);
  {
    std::lock_guard lock(process->alloc_mutex_);
    const auto &record = process->allocations_.at(allocation.handle);
    ASSERT_TRUE(record.backing_owner);
    EXPECT_EQ(record.backing_owner->backing_id(), local_backing_id);
    EXPECT_TRUE(record.ipc_shared);
  }
  {
    std::shared_lock lock(process->page_table_mutex_);
    const auto page =
        process->page_table_.find(allocation.va_addr >> rocjitsu::KfdProcess::kPageShift);
    ASSERT_NE(page, process->page_table_.end());
    EXPECT_EQ(page->second.mtype, Mtype::UC);
  }

  kfd_ioctl_ipc_export_handle_args repeated{};
  repeated.handle = allocation.handle;
  repeated.gpu_id = kGpuId;
  ASSERT_EQ(driver_->ioctl(AMDKFD_IOC_IPC_EXPORT_HANDLE, &repeated), 0);
  EXPECT_EQ(l2->backing_write_transactions(), writes + 2);
  EXPECT_EQ(process->gpu_peer_backing_grant(kGpuId, allocation.va_addr, 1).backing.backing_id(),
            local_backing_id);
  kfd_ioctl_free_memory_of_gpu_args free{};
  free.handle = allocation.handle;
  EXPECT_EQ(driver_->ioctl(AMDKFD_IOC_FREE_MEMORY_OF_GPU, &free), 0);
}

TEST_F(KfdIoctlTest, IpcPromotionRetriesBeforeAndAfterLocalWriteback) {
  using rocjitsu::amdgpu::KfdPreparedProviderTestAccess;
  using rocjitsu::amdgpu::Mtype;
  constexpr size_t kPage = 4096;
  constexpr uint32_t kDirtyOffset = 56;
  constexpr uint32_t kCleanOffset = 57;
  kfd_ioctl_alloc_memory_of_gpu_args allocation{};
  allocation.size = kPage;
  allocation.gpu_id = kGpuId;
  allocation.flags = KFD_IOC_ALLOC_MEM_FLAGS_VRAM | KFD_IOC_ALLOC_MEM_FLAGS_WRITABLE;
  ASSERT_EQ(driver_->ioctl(AMDKFD_IOC_ALLOC_MEMORY_OF_GPU, &allocation), 0);
  auto *host =
      static_cast<uint8_t *>(driver_->mmap(nullptr, kPage, PROT_READ | PROT_WRITE, MAP_SHARED,
                                           static_cast<off_t>(allocation.mmap_offset)));
  ASSERT_NE(host, MAP_FAILED);
  host[kDirtyOffset] = 0x12;
  host[kCleanOffset] = 0x34;
  uint32_t gpu_id = kGpuId;
  kfd_ioctl_map_memory_to_gpu_args map{};
  map.handle = allocation.handle;
  map.n_devices = 1;
  map.device_ids_array_ptr = reinterpret_cast<uint64_t>(&gpu_id);
  ASSERT_EQ(driver_->ioctl(AMDKFD_IOC_MAP_MEMORY_TO_GPU, &map), 0);

  const uint32_t process_id = driver_->local_process_id();
  const auto process = driver_->find_process(process_id);
  ASSERT_NE(process, nullptr);
  const auto vmid = soc_->gpu_vm().find_vmid(process_id);
  ASSERT_TRUE(vmid);
  const auto access = soc_->gpu_vm().snapshot(*vmid);
  ASSERT_TRUE(access);
  const auto local_aliases = process->gpu_local_alias_snapshot();
  const auto found = std::ranges::find_if(*local_aliases, [&](const auto &alias) {
    return alias.gpu_va == allocation.va_addr && alias.gpu_id == kGpuId;
  });
  ASSERT_NE(found, local_aliases->end());
  const auto local = *found;
  int backing_fd = -1;
  void *gpu_backing_ptr = nullptr;
  {
    std::lock_guard lock(process->alloc_mutex_);
    const auto &record = process->allocations_.at(allocation.handle);
    backing_fd = record.backing_fd;
    gpu_backing_ptr = record.host_ptr;
    ASSERT_NE(gpu_backing_ptr, host);
    ASSERT_EQ(record.host_mapping_kind,
              rocjitsu::KfdProcess::GpuAllocation::HostMappingKind::InternalBacking);
  }
  ASSERT_GE(backing_fd, 0);
  auto *l2 = soc_->xcd(0)->l2_cache();
  ASSERT_NE(l2, nullptr);
  const std::array dirty_bytes{std::pair<uint32_t, uint8_t>{kDirtyOffset, 0x9a}};
  KfdPreparedProviderTestAccess::store_dirty_l2_bytes(*l2, allocation.va_addr, process_id,
                                                      access->cache_identity(),
                                                      local.admission_generation, dirty_bytes);
  const uint64_t writes = l2->backing_write_transactions();
  const auto read_backing = [&] {
    std::array<uint8_t, 2> bytes{};
    EXPECT_EQ(read_backing_bytes(backing_fd, bytes.data(), bytes.size(), kDirtyOffset),
              static_cast<ssize_t>(bytes.size()));
    return bytes;
  };
  const auto expect_local_publication = [&] {
    EXPECT_TRUE(process->gpu_alias_grant_current(local));
    EXPECT_TRUE(process->gpu_access_grant(kGpuId, allocation.va_addr, 1).allowed);
    const auto canonical = process->gpu_canonical_alias_snapshot();
    EXPECT_TRUE(std::ranges::none_of(*canonical, [&](const auto &alias) {
      return alias.gpu_va == allocation.va_addr && alias.gpu_id == kGpuId;
    }));
    {
      std::lock_guard lock(process->alloc_mutex_);
      const auto &record = process->allocations_.at(allocation.handle);
      EXPECT_EQ(record.host_ptr, gpu_backing_ptr);
      EXPECT_EQ(record.backing_fd, backing_fd);
      EXPECT_TRUE(record.mapped_device_ids.contains(kGpuId));
      EXPECT_EQ(record.admission_generations.at(kGpuId), local.admission_generation);
      ASSERT_TRUE(record.local_backing_owner);
      EXPECT_EQ(record.local_backing_owner->backing_id(), local.backing_id);
      EXPECT_FALSE(record.backing_promotion_attempted);
    }
    {
      std::shared_lock lock(process->page_table_mutex_);
      const auto page =
          process->page_table_.find(allocation.va_addr >> rocjitsu::KfdProcess::kPageShift);
      ASSERT_NE(page, process->page_table_.end());
      EXPECT_EQ(page->second.mtype, Mtype::RW);
      ASSERT_FALSE(page->second.host_extents.empty());
      EXPECT_EQ(page->second.host_extents.front().host_ptr, gpu_backing_ptr);
    }
  };

  kfd_ioctl_ipc_export_handle_args exported{};
  exported.handle = allocation.handle;
  exported.gpu_id = kGpuId;
  // Prevent a safe pin above the busy target while leaving low capacity
  // for the guarded fallback. Failure must precede any GPU writeback.
  const int slot = fcntl(backing_fd, F_DUPFD_CLOEXEC, 63);
  ASSERT_GE(slot, 0);
  rlimit saved{};
  ASSERT_EQ(getrlimit(RLIMIT_NOFILE, &saved), 0);
  rocjitsu::PrivateKfdFd::Replacement pending;
  const int source = dup(backing_fd);
  ASSERT_GE(source, 0);
  ASSERT_TRUE(pending.reserve(source, slot));
  const rlimit limited{static_cast<rlim_t>(slot + 1), saved.rlim_max};
  EXPECT_EQ(setrlimit(RLIMIT_NOFILE, &limited), 0);
  EXPECT_EQ(rocjitsu::PrivateKfdFd::close_stream(
                slot, [&] { return driver_->ioctl(AMDKFD_IOC_IPC_EXPORT_HANDLE, &exported); }),
            -EBUSY);
  EXPECT_EQ(setrlimit(RLIMIT_NOFILE, &saved), 0);
  pending.returned();
  pending.complete();
  EXPECT_TRUE(pending.finish());
  EXPECT_EQ(close(slot), 0);
  EXPECT_EQ(close(source), 0);
  expect_local_publication();
  EXPECT_EQ(l2->backing_write_transactions(), writes);

  driver_->fail_next_alias_export_writeback_for_testing();
  EXPECT_EQ(driver_->ioctl(AMDKFD_IOC_IPC_EXPORT_HANDLE, &exported), -ENOMEM);
  EXPECT_EQ(read_backing(), (std::array<uint8_t, 2>{0x12, 0x34}));
  EXPECT_EQ(host[kDirtyOffset], 0x12);
  EXPECT_EQ(l2->backing_write_transactions(), writes);
  EXPECT_TRUE(KfdPreparedProviderTestAccess::dirty_l2_byte(*l2, allocation.va_addr, process_id,
                                                           kDirtyOffset));
  expect_local_publication();

  driver_->fail_next_alias_export_publish_for_testing();
  EXPECT_EQ(driver_->ioctl(AMDKFD_IOC_IPC_EXPORT_HANDLE, &exported), -ENOMEM);
  EXPECT_EQ(read_backing(), (std::array<uint8_t, 2>{0x9a, 0x34}));
  EXPECT_EQ(host[kDirtyOffset], 0x9a);
  EXPECT_EQ(l2->backing_write_transactions(), writes + 1);
  EXPECT_FALSE(KfdPreparedProviderTestAccess::dirty_l2_byte(*l2, allocation.va_addr, process_id,
                                                            kDirtyOffset));
  expect_local_publication();

  ASSERT_EQ(driver_->ioctl(AMDKFD_IOC_IPC_EXPORT_HANDLE, &exported), 0);
  EXPECT_EQ(read_backing(), (std::array<uint8_t, 2>{0x9a, 0x34}));
  EXPECT_EQ(l2->backing_write_transactions(), writes + 1);
  const auto canonical = process->gpu_canonical_alias_snapshot();
  const auto promoted = std::ranges::find_if(*canonical, [&](const auto &alias) {
    return alias.gpu_va == allocation.va_addr && alias.gpu_id == kGpuId;
  });
  ASSERT_NE(promoted, canonical->end());
  EXPECT_EQ(promoted->backing_id, local.backing_id);
  {
    std::shared_lock lock(process->page_table_mutex_);
    const auto page =
        process->page_table_.find(allocation.va_addr >> rocjitsu::KfdProcess::kPageShift);
    ASSERT_NE(page, process->page_table_.end());
    EXPECT_EQ(page->second.mtype, Mtype::UC);
  }
  kfd_ioctl_free_memory_of_gpu_args free{};
  free.handle = allocation.handle;
  EXPECT_EQ(driver_->ioctl(AMDKFD_IOC_FREE_MEMORY_OF_GPU, &free), 0);
}

TEST_F(KfdIoctlTest, IpcPromotionWaitsForLocalIngressBeforeChangingPolicy) {
  using rocjitsu::amdgpu::KfdPreparedProviderTestAccess;
  using rocjitsu::amdgpu::MemoryIngressSpan;
  using rocjitsu::amdgpu::Mtype;
  using rocjitsu::amdgpu::VmAccessKind;
  using rocjitsu::amdgpu::VmAccessOutcome;
  constexpr size_t kPage = 4096;
  constexpr uint32_t kDirtyOffset = 64;
  kfd_ioctl_alloc_memory_of_gpu_args allocation{};
  allocation.size = kPage;
  allocation.gpu_id = kGpuId;
  allocation.flags = KFD_IOC_ALLOC_MEM_FLAGS_VRAM | KFD_IOC_ALLOC_MEM_FLAGS_WRITABLE;
  ASSERT_EQ(driver_->ioctl(AMDKFD_IOC_ALLOC_MEMORY_OF_GPU, &allocation), 0);
  auto *host =
      static_cast<uint8_t *>(driver_->mmap(nullptr, kPage, PROT_READ | PROT_WRITE, MAP_SHARED,
                                           static_cast<off_t>(allocation.mmap_offset)));
  ASSERT_NE(host, MAP_FAILED);
  host[kDirtyOffset] = 0x26;
  uint32_t gpu_id = kGpuId;
  kfd_ioctl_map_memory_to_gpu_args map{};
  map.handle = allocation.handle;
  map.n_devices = 1;
  map.device_ids_array_ptr = reinterpret_cast<uint64_t>(&gpu_id);
  ASSERT_EQ(driver_->ioctl(AMDKFD_IOC_MAP_MEMORY_TO_GPU, &map), 0);

  const uint32_t process_id = driver_->local_process_id();
  const auto process = driver_->find_process(process_id);
  ASSERT_NE(process, nullptr);
  const auto local_aliases = process->gpu_local_alias_snapshot();
  const auto found = std::ranges::find_if(*local_aliases, [&](const auto &alias) {
    return alias.gpu_va == allocation.va_addr && alias.gpu_id == kGpuId;
  });
  ASSERT_NE(found, local_aliases->end());
  const auto local = *found;
  const auto vmid = soc_->gpu_vm().find_vmid(process_id);
  ASSERT_TRUE(vmid);
  const auto access = soc_->gpu_vm().snapshot(*vmid);
  ASSERT_TRUE(access);
  int backing_fd = -1;
  {
    std::lock_guard lock(process->alloc_mutex_);
    backing_fd = process->allocations_.at(allocation.handle).backing_fd;
  }
  ASSERT_GE(backing_fd, 0);
  auto *l2 = soc_->xcd(0)->l2_cache();
  ASSERT_NE(l2, nullptr);
  const std::array dirty_bytes{std::pair<uint32_t, uint8_t>{kDirtyOffset, 0x8c}};
  KfdPreparedProviderTestAccess::store_dirty_l2_bytes(*l2, allocation.va_addr, process_id,
                                                      access->cache_identity(),
                                                      local.admission_generation, dirty_bytes);
  const uint64_t writes = l2->backing_write_transactions();
  const std::array spans{
      MemoryIngressSpan{allocation.va_addr + kDirtyOffset, 1, VmAccessKind::Write}};
  auto held = driver_->admit_gpu_alias_ingress(process_id, kGpuId, *access, spans);
  ASSERT_EQ(held.outcome, VmAccessOutcome::Complete);
  ASSERT_TRUE(held.permit);

  kfd_ioctl_ipc_export_handle_args exported{};
  exported.handle = allocation.handle;
  exported.gpu_id = kGpuId;
  auto pending = std::async(
      std::launch::async, [&] { return driver_->ioctl(AMDKFD_IOC_IPC_EXPORT_HANDLE, &exported); });
  const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
  bool closed = false;
  while (std::chrono::steady_clock::now() < deadline) {
    closed = driver_->alias_ingress_closed_for_testing(local);
    if (closed || pending.wait_for(std::chrono::milliseconds(0)) == std::future_status::ready) {
      break;
    }
    std::this_thread::yield();
  }
  EXPECT_TRUE(closed);
  EXPECT_EQ(pending.wait_for(std::chrono::milliseconds(20)), std::future_status::timeout);
  if (closed) {
    EXPECT_EQ(driver_->admit_gpu_alias_ingress(process_id, kGpuId, *access, spans).outcome,
              VmAccessOutcome::Unavailable);
    uint8_t fd_byte = 0;
    EXPECT_EQ(read_backing_bytes(backing_fd, &fd_byte, 1, kDirtyOffset), 1);
    EXPECT_EQ(fd_byte, 0x26);
    EXPECT_EQ(host[kDirtyOffset], 0x26);
    EXPECT_EQ(l2->backing_write_transactions(), writes);
    EXPECT_TRUE(KfdPreparedProviderTestAccess::dirty_l2_byte(*l2, allocation.va_addr, process_id,
                                                             kDirtyOffset));
    EXPECT_TRUE(process->gpu_alias_grant_current(local));
    {
      std::shared_lock lock(process->page_table_mutex_);
      const auto page =
          process->page_table_.find(allocation.va_addr >> rocjitsu::KfdProcess::kPageShift);
      EXPECT_NE(page, process->page_table_.end());
      if (page != process->page_table_.end()) {
        EXPECT_EQ(page->second.mtype, Mtype::RW);
      }
    }
    const auto canonical = process->gpu_canonical_alias_snapshot();
    EXPECT_TRUE(std::ranges::none_of(*canonical, [&](const auto &alias) {
      return alias.gpu_va == allocation.va_addr && alias.gpu_id == kGpuId;
    }));
  }

  held.permit.reset();
  if (pending.wait_for(std::chrono::seconds(5)) != std::future_status::ready) {
    std::fputs("IPC promotion did not finish after releasing local ingress permit\n", stderr);
    std::fflush(stderr);
    std::_Exit(124);
  }
  EXPECT_EQ(pending.get(), 0);
  uint8_t fd_byte = 0;
  ASSERT_EQ(read_backing_bytes(backing_fd, &fd_byte, 1, kDirtyOffset), 1);
  EXPECT_EQ(fd_byte, 0x8c);
  EXPECT_EQ(host[kDirtyOffset], 0x8c);
  EXPECT_EQ(l2->backing_write_transactions(), writes + 1);
  EXPECT_FALSE(KfdPreparedProviderTestAccess::dirty_l2_byte(*l2, allocation.va_addr, process_id,
                                                            kDirtyOffset));
  EXPECT_FALSE(process->gpu_alias_grant_current(local));
  const auto canonical = process->gpu_canonical_alias_snapshot();
  const auto promoted = std::ranges::find_if(*canonical, [&](const auto &alias) {
    return alias.gpu_va == allocation.va_addr && alias.gpu_id == kGpuId;
  });
  ASSERT_NE(promoted, canonical->end());
  EXPECT_EQ(promoted->backing_id, local.backing_id);
  {
    std::shared_lock lock(process->page_table_mutex_);
    const auto page =
        process->page_table_.find(allocation.va_addr >> rocjitsu::KfdProcess::kPageShift);
    ASSERT_NE(page, process->page_table_.end());
    EXPECT_EQ(page->second.mtype, Mtype::UC);
  }
  kfd_ioctl_free_memory_of_gpu_args free{};
  free.handle = allocation.handle;
  EXPECT_EQ(driver_->ioctl(AMDKFD_IOC_FREE_MEMORY_OF_GPU, &free), 0);
}

TEST_F(KfdIoctlTest, IpcExportAfterLocalUnmapPromotesRetiredDriverBacking) {
  using rocjitsu::amdgpu::KfdPreparedProviderTestAccess;
  constexpr size_t kPage = 4096;
  constexpr uint32_t kDirtyOffset = 72;
  constexpr uint32_t kCleanOffset = 73;

  for (const bool failed_promotion : {false, true}) {
    SCOPED_TRACE(failed_promotion ? "failed promotion before UNMAP" : "first export after UNMAP");
    kfd_ioctl_alloc_memory_of_gpu_args allocation{};
    allocation.size = kPage;
    allocation.gpu_id = kGpuId;
    allocation.flags = KFD_IOC_ALLOC_MEM_FLAGS_VRAM | KFD_IOC_ALLOC_MEM_FLAGS_WRITABLE;
    ASSERT_EQ(driver_->ioctl(AMDKFD_IOC_ALLOC_MEMORY_OF_GPU, &allocation), 0);
    auto *host =
        static_cast<uint8_t *>(driver_->mmap(nullptr, kPage, PROT_READ | PROT_WRITE, MAP_SHARED,
                                             static_cast<off_t>(allocation.mmap_offset)));
    ASSERT_NE(host, MAP_FAILED);
    host[kDirtyOffset] = 0x31;
    host[kCleanOffset] = 0x42;
    uint32_t gpu_id = kGpuId;
    kfd_ioctl_map_memory_to_gpu_args map{};
    map.handle = allocation.handle;
    map.n_devices = 1;
    map.device_ids_array_ptr = reinterpret_cast<uint64_t>(&gpu_id);
    ASSERT_EQ(driver_->ioctl(AMDKFD_IOC_MAP_MEMORY_TO_GPU, &map), 0);

    const uint32_t process_id = driver_->local_process_id();
    const auto process = driver_->find_process(process_id);
    ASSERT_NE(process, nullptr);
    const auto vmid = soc_->gpu_vm().find_vmid(process_id);
    ASSERT_TRUE(vmid);
    const auto access = soc_->gpu_vm().snapshot(*vmid);
    ASSERT_TRUE(access);
    const auto local_aliases = process->gpu_local_alias_snapshot();
    const auto found = std::ranges::find_if(*local_aliases, [&](const auto &alias) {
      return alias.gpu_va == allocation.va_addr && alias.gpu_id == kGpuId;
    });
    ASSERT_NE(found, local_aliases->end());
    const auto local = *found;
    int backing_fd = -1;
    void *gpu_backing_ptr = nullptr;
    {
      std::lock_guard lock(process->alloc_mutex_);
      const auto &record = process->allocations_.at(allocation.handle);
      EXPECT_NE(record.host_ptr, host);
      EXPECT_EQ(record.host_mapping_kind,
                rocjitsu::KfdProcess::GpuAllocation::HostMappingKind::InternalBacking);
      gpu_backing_ptr = record.host_ptr;
      EXPECT_EQ(record.host_mapping_size, kPage);
      EXPECT_FALSE(record.backing_owner);
      ASSERT_TRUE(record.local_backing_owner);
      backing_fd = record.backing_fd;
    }
    ASSERT_GE(backing_fd, 0);
    auto *l2 = soc_->xcd(0)->l2_cache();
    ASSERT_NE(l2, nullptr);
    const std::array dirty_bytes{std::pair<uint32_t, uint8_t>{kDirtyOffset, 0xb5}};
    KfdPreparedProviderTestAccess::store_dirty_l2_bytes(*l2, allocation.va_addr, process_id,
                                                        access->cache_identity(),
                                                        local.admission_generation, dirty_bytes);
    const uint64_t writes = l2->backing_write_transactions();
    uint8_t fd_byte = 0;
    ASSERT_EQ(read_backing_bytes(backing_fd, &fd_byte, 1, kDirtyOffset), 1);
    EXPECT_EQ(fd_byte, 0x31);

    kfd_ioctl_ipc_export_handle_args exported{};
    exported.handle = allocation.handle;
    exported.gpu_id = kGpuId;
    if (failed_promotion) {
      driver_->fail_next_alias_export_writeback_for_testing();
      EXPECT_EQ(driver_->ioctl(AMDKFD_IOC_IPC_EXPORT_HANDLE, &exported), -ENOMEM);
      EXPECT_TRUE(driver_->alias_ingress_closed_for_testing(local));
      EXPECT_TRUE(KfdPreparedProviderTestAccess::dirty_l2_byte(*l2, allocation.va_addr, process_id,
                                                               kDirtyOffset));
    }

    kfd_ioctl_unmap_memory_from_gpu_args unmap{};
    unmap.handle = allocation.handle;
    unmap.n_devices = 1;
    unmap.device_ids_array_ptr = reinterpret_cast<uint64_t>(&gpu_id);
    ASSERT_EQ(driver_->ioctl(AMDKFD_IOC_UNMAP_MEMORY_FROM_GPU, &unmap), 0);
    EXPECT_EQ(unmap.n_success, 1u);
    ASSERT_EQ(read_backing_bytes(backing_fd, &fd_byte, 1, kDirtyOffset), 1);
    EXPECT_EQ(fd_byte, 0xb5);
    EXPECT_EQ(host[kDirtyOffset], 0xb5);
    EXPECT_EQ(host[kCleanOffset], 0x42);
    EXPECT_EQ(l2->backing_write_transactions(), writes + 1);
    EXPECT_FALSE(KfdPreparedProviderTestAccess::dirty_l2_byte(*l2, allocation.va_addr, process_id,
                                                              kDirtyOffset));
    EXPECT_FALSE(process->gpu_alias_grant_current(local));
    EXPECT_FALSE(process->gpu_access_grant(kGpuId, allocation.va_addr, 1).allowed);
    {
      std::lock_guard lock(process->alloc_mutex_);
      const auto &record = process->allocations_.at(allocation.handle);
      EXPECT_TRUE(record.mapped_device_ids.empty());
      EXPECT_FALSE(record.backing_promotion_attempted);
      EXPECT_EQ(record.backing_fd, backing_fd);
      EXPECT_EQ(record.host_ptr, gpu_backing_ptr);
    }

    ASSERT_EQ(driver_->ioctl(AMDKFD_IOC_IPC_EXPORT_HANDLE, &exported), 0);
    {
      std::lock_guard lock(process->alloc_mutex_);
      const auto &record = process->allocations_.at(allocation.handle);
      ASSERT_TRUE(record.backing_owner);
      EXPECT_TRUE(record.backing_promotion_attempted);
      EXPECT_EQ(record.backing_fd, backing_fd);
      EXPECT_EQ(record.host_ptr, gpu_backing_ptr);
      EXPECT_TRUE(record.mapped_device_ids.empty());
    }
    EXPECT_EQ(l2->backing_write_transactions(), writes + 1);
    EXPECT_FALSE(process->gpu_access_grant(kGpuId, allocation.va_addr, 1).allowed);
    kfd_ioctl_free_memory_of_gpu_args free{};
    free.handle = allocation.handle;
    EXPECT_EQ(driver_->ioctl(AMDKFD_IOC_FREE_MEMORY_OF_GPU, &free), 0);
  }
}

TEST_F(KfdIoctlTest, IpcExportSurvivesAnIntermediateSourceClose) {
  rocjitsu::SimulatedKfd daemon_driver(*soc_, /*daemon_mode=*/true);
  const uint32_t exporter = daemon_driver.open_process(/*client_pid=*/4242);
  ASSERT_NE(exporter, 0u);
  ASSERT_EQ(daemon_driver.open_process(/*client_pid=*/4242), exporter);
  const uint32_t importer = daemon_driver.open_process(/*client_pid=*/4243);
  ASSERT_NE(importer, 0u);

  kfd_ioctl_alloc_memory_of_gpu_args allocation{};
  allocation.size = 4096;
  allocation.gpu_id = kGpuId;
  allocation.flags = KFD_IOC_ALLOC_MEM_FLAGS_GTT | KFD_IOC_ALLOC_MEM_FLAGS_WRITABLE;
  ASSERT_EQ(daemon_driver.ioctl(exporter, AMDKFD_IOC_ALLOC_MEMORY_OF_GPU, &allocation), 0);

  kfd_ioctl_ipc_export_handle_args exported{};
  exported.handle = allocation.handle;
  exported.gpu_id = kGpuId;
  ASSERT_EQ(daemon_driver.ioctl(exporter, AMDKFD_IOC_IPC_EXPORT_HANDLE, &exported), 0);

  ASSERT_EQ(daemon_driver.close(exporter), 0);
  kfd_ioctl_ipc_import_handle_args imported{};
  std::copy(std::begin(exported.share_handle), std::end(exported.share_handle),
            std::begin(imported.share_handle));
  imported.gpu_id = kGpuId;
  ASSERT_EQ(daemon_driver.ioctl(importer, AMDKFD_IOC_IPC_IMPORT_HANDLE, &imported), 0);

  kfd_ioctl_free_memory_of_gpu_args free{};
  free.handle = imported.handle;
  EXPECT_EQ(daemon_driver.ioctl(importer, AMDKFD_IOC_FREE_MEMORY_OF_GPU, &free), 0);
  ASSERT_EQ(daemon_driver.close(exporter), 0);
  EXPECT_EQ(daemon_driver.ioctl(importer, AMDKFD_IOC_IPC_IMPORT_HANDLE, &imported), -EINVAL);
  EXPECT_EQ(daemon_driver.close(importer), 0);
}

TEST_F(KfdIoctlTest, DuplicatedMmapBackingOutlivesAllocationFree) {
  kfd_ioctl_alloc_memory_of_gpu_args allocation{};
  allocation.size = 4096;
  allocation.gpu_id = kGpuId;
  allocation.flags = KFD_IOC_ALLOC_MEM_FLAGS_GTT | KFD_IOC_ALLOC_MEM_FLAGS_WRITABLE;
  ASSERT_EQ(driver_->ioctl(AMDKFD_IOC_ALLOC_MEMORY_OF_GPU, &allocation), 0);

  const int borrowed = driver_->get_mmap_memfd(allocation.mmap_offset);
  const auto owned = driver_->dup_mmap_memfd(driver_->local_process_id(), allocation.mmap_offset);
  ASSERT_GE(borrowed, 0);
  ASSERT_TRUE(owned.has_value());
  ASSERT_GE(*owned, 0);
  EXPECT_NE(*owned, borrowed);
  EXPECT_GE(::fcntl(borrowed, F_GETFD), 0);
  EXPECT_GE(::fcntl(*owned, F_GETFD), 0);

  kfd_ioctl_free_memory_of_gpu_args free{};
  free.handle = allocation.handle;
  ASSERT_EQ(driver_->ioctl(AMDKFD_IOC_FREE_MEMORY_OF_GPU, &free), 0);
  EXPECT_FALSE(driver_->dup_mmap_memfd(driver_->local_process_id(), allocation.mmap_offset));

  void *mapping = rocjitsu::map_memory_backing(nullptr, allocation.size, PROT_READ | PROT_WRITE,
                                               MAP_SHARED, *owned, 0);
  ASSERT_NE(mapping, MAP_FAILED);
  *static_cast<uint8_t *>(mapping) = 0x5A;
  EXPECT_EQ(*static_cast<uint8_t *>(mapping), 0x5A);
  EXPECT_EQ(::munmap(mapping, allocation.size), 0);
  EXPECT_EQ(::close(*owned), 0);
}

TEST_F(KfdIoctlTest, SvmSetAndGetAttributes) {
  constexpr uint64_t kStart = 0x4000;
  constexpr uint64_t kSize = 0x2000;

  std::vector<uint8_t> buffer(sizeof(kfd_ioctl_svm_args) + 2 * sizeof(kfd_ioctl_svm_attribute));
  auto *svm_args = reinterpret_cast<kfd_ioctl_svm_args *>(buffer.data());
  auto *attrs = reinterpret_cast<kfd_ioctl_svm_attribute *>(svm_args + 1);

  svm_args->start_addr = kStart;
  svm_args->size = kSize;
  svm_args->op = KFD_IOCTL_SVM_OP_SET_ATTR;
  svm_args->nattr = 2;
  attrs[0].type = KFD_IOCTL_SVM_ATTR_PREFERRED_LOC;
  attrs[0].value = kGpuId;
  attrs[1].type = KFD_IOCTL_SVM_ATTR_SET_FLAGS;
  attrs[1].value = KFD_IOCTL_SVM_FLAG_GPU_EXEC;

  unsigned long svm_request = rocjitsu::ioctl_with_size(AMDKFD_IOC_SVM, buffer.size());
  EXPECT_TRUE(rocjitsu::is_svm_ioctl(svm_request));
  EXPECT_EQ(rocjitsu::canonical_ioctl_request(svm_request), AMDKFD_IOC_SVM);
  int rc = driver_->ioctl(svm_request, svm_args);
  EXPECT_EQ(rc, 0);

  svm_args->op = KFD_IOCTL_SVM_OP_GET_ATTR;
  attrs[0].value = 0;
  attrs[1].value = 0;

  rc = driver_->ioctl(svm_request, svm_args);
  EXPECT_EQ(rc, 0);
  EXPECT_EQ(attrs[0].value, kGpuId);
  EXPECT_EQ(attrs[1].value, KFD_IOCTL_SVM_FLAG_GPU_EXEC);
}

TEST_F(KfdIoctlTest, XnackModeQueriesAndChangesOnlyWithoutQueues) {
  kfd_ioctl_set_xnack_mode_args mode{-7};
  ASSERT_EQ(driver_->ioctl(AMDKFD_IOC_SET_XNACK_MODE, &mode), 0);
  EXPECT_EQ(mode.xnack_enabled, 0);
  mode.xnack_enabled = 9;
  ASSERT_EQ(driver_->ioctl(AMDKFD_IOC_SET_XNACK_MODE, &mode), 0);
  EXPECT_EQ(mode.xnack_enabled, 9);
  alignas(64) std::array<hsa_kernel_dispatch_packet_t, 64> ring{};
  uint64_t read_pointer = 0, write_pointer = 0;
  kfd_ioctl_create_queue_args create{};
  create.gpu_id = kGpuId;
  create.queue_type = KFD_IOC_QUEUE_TYPE_COMPUTE_AQL;
  create.ring_base_address = reinterpret_cast<uint64_t>(ring.data());
  create.ring_size = sizeof(ring);
  create.read_pointer_address = reinterpret_cast<uint64_t>(&read_pointer);
  create.write_pointer_address = reinterpret_cast<uint64_t>(&write_pointer);
  create.queue_percentage = 100;
  ASSERT_EQ(driver_->ioctl(AMDKFD_IOC_CREATE_QUEUE, &create), 0);
  mode.xnack_enabled = -1;
  ASSERT_EQ(driver_->ioctl(AMDKFD_IOC_SET_XNACK_MODE, &mode), 0);
  EXPECT_EQ(mode.xnack_enabled, 1);
  mode.xnack_enabled = 1;
  EXPECT_EQ(driver_->ioctl(AMDKFD_IOC_SET_XNACK_MODE, &mode), -EBUSY);
  mode.xnack_enabled = 0;
  EXPECT_EQ(driver_->ioctl(AMDKFD_IOC_SET_XNACK_MODE, &mode), -EBUSY);
  kfd_ioctl_destroy_queue_args destroy{};
  destroy.queue_id = create.queue_id;
  ASSERT_EQ(driver_->ioctl(AMDKFD_IOC_DESTROY_QUEUE, &destroy), 0);
  ASSERT_EQ(driver_->ioctl(AMDKFD_IOC_SET_XNACK_MODE, &mode), 0);
  EXPECT_EQ(mode.xnack_enabled, 0);
}

// Deterministic regression for the close()-vs-in-flight-ioctl teardown ordering.
// After close() fully tears a process down, a subsequent ioctl on that process id
// must FAIL cleanly (-ESRCH) rather than operate on dismantled per-process state
// (allocations/queues/doorbells already cleared). This exercises the lifetime
// invariant that ioctl() must not mutate a torn-down process; the threaded
// SimulatedKfdTest.ConcurrentIoctlAndCloseIsRaceFree covers the racing variant
// under TSan, this one pins the post-teardown contract without timing.
TEST_F(KfdIoctlTest, IoctlAfterCloseFailsCleanly) {
  ASSERT_NE(soc_, nullptr);
  rocjitsu::SimulatedKfd daemon_driver(*soc_, true);
  uint32_t pid = daemon_driver.open_process();
  ASSERT_NE(pid, 0u);

  // A state-touching ioctl works while the process is live.
  kfd_ioctl_alloc_memory_of_gpu_args alloc{};
  alloc.va_addr = 0x100000000ULL;
  alloc.size = 0x1000;
  alloc.gpu_id = kGpuId;
  alloc.flags = KFD_IOC_ALLOC_MEM_FLAGS_VRAM | KFD_IOC_ALLOC_MEM_FLAGS_WRITABLE;
  EXPECT_EQ(daemon_driver.ioctl(pid, AMDKFD_IOC_ALLOC_MEMORY_OF_GPU, &alloc), 0);

  // Tear the process down (single open reference -> full teardown).
  EXPECT_EQ(daemon_driver.close(pid), 0);

  // Any ioctl on the now-closed process id must fail cleanly, not touch freed
  // state. -ESRCH is returned once the process is gone from the table.
  kfd_ioctl_alloc_memory_of_gpu_args after{};
  after.va_addr = 0x200000000ULL;
  after.size = 0x1000;
  after.gpu_id = kGpuId;
  after.flags = KFD_IOC_ALLOC_MEM_FLAGS_VRAM | KFD_IOC_ALLOC_MEM_FLAGS_WRITABLE;
  EXPECT_EQ(daemon_driver.ioctl(pid, AMDKFD_IOC_ALLOC_MEMORY_OF_GPU, &after), -ESRCH);

  kfd_ioctl_get_version_args ver{};
  EXPECT_EQ(daemon_driver.ioctl(pid, AMDKFD_IOC_GET_VERSION, &ver), -ESRCH);
}

// VMIDs/PASIDs are hardware-visible routing keys on a shared SoC, not private
// counters owned by each KFD frontend. Two live frontends must therefore never
// publish the same numeric identity into GpuVm/GpuMemory.
TEST_F(KfdIoctlTest, IndependentDriversUseDistinctProcessIdsOnOneSoc) {
  ASSERT_NE(soc_, nullptr);
  const uint32_t primary_process = driver_->local_process_id();
  ASSERT_NE(primary_process, 0u);

  rocjitsu::SimulatedKfd daemon_driver(*soc_, true);
  const uint32_t daemon_process = daemon_driver.open_process();
  ASSERT_NE(daemon_process, 0u);
  EXPECT_NE(daemon_process, primary_process);
  EXPECT_TRUE(soc_->gpu_vm().find_vmid(primary_process).has_value());
  EXPECT_TRUE(soc_->gpu_vm().find_vmid(daemon_process).has_value());

  EXPECT_EQ(daemon_driver.close(daemon_process), 0);
  EXPECT_TRUE(soc_->gpu_vm().find_vmid(primary_process).has_value());
  EXPECT_FALSE(soc_->gpu_vm().find_vmid(daemon_process).has_value());
}

// Deterministic regression for destructor teardown of a multiply-opened process.
// close() only tears a process down on the LAST open reference, so a process with
// open_ref_count_ > 1 survives a single close(). ~SimulatedKfd must keep closing
// each snapshotted pid until it is fully drained, otherwise its allocations,
// queues, and CP callbacks leak past the driver. This pins that drain: a daemon
// process opened twice (same client_pid -> shared, refcount 2) plus a live
// allocation, then the driver is destroyed without an explicit close().
TEST_F(KfdIoctlTest, DestructorDrainsMultiplyOpenedProcess) {
  ASSERT_NE(soc_, nullptr);
  uint32_t pid = 0;
  {
    rocjitsu::SimulatedKfd daemon_driver(*soc_, true);
    // Same client_pid twice -> one shared process with open_ref_count_ == 2.
    pid = daemon_driver.open_process(/*client_pid=*/4242);
    ASSERT_NE(pid, 0u);
    uint32_t pid2 = daemon_driver.open_process(/*client_pid=*/4242);
    EXPECT_EQ(pid2, pid);

    kfd_ioctl_alloc_memory_of_gpu_args alloc{};
    alloc.va_addr = 0x100000000ULL;
    alloc.size = 0x1000;
    alloc.gpu_id = kGpuId;
    alloc.flags = KFD_IOC_ALLOC_MEM_FLAGS_VRAM | KFD_IOC_ALLOC_MEM_FLAGS_WRITABLE;
    EXPECT_EQ(daemon_driver.ioctl(pid, AMDKFD_IOC_ALLOC_MEMORY_OF_GPU, &alloc), 0);

    // A single close() drops one of the two references; the process is still live.
    EXPECT_EQ(daemon_driver.close(pid), 0);

    // Prove the process survived the first close() (open_ref_count_ still 1): a
    // state-touching ioctl must still succeed rather than return -ESRCH. If close()
    // had torn it down on the first reference, this would fail cleanly instead.
    kfd_ioctl_alloc_memory_of_gpu_args live{};
    live.va_addr = 0x200000000ULL;
    live.size = 0x1000;
    live.gpu_id = kGpuId;
    live.flags = KFD_IOC_ALLOC_MEM_FLAGS_VRAM | KFD_IOC_ALLOC_MEM_FLAGS_WRITABLE;
    EXPECT_EQ(daemon_driver.ioctl(pid, AMDKFD_IOC_ALLOC_MEMORY_OF_GPU, &live), 0);

    // daemon_driver goes out of scope here -> ~SimulatedKfd must drain the
    // still-open (refcount 1) process fully. Under ASan/leak checking this fails
    // if the destructor leaks the process's allocation/backing descriptor.
  }
  // No crash / no leak reported == pass. (pid intentionally unused past scope.)
  (void)pid;
}

TEST_F(KfdIoctlTest, DbgTrapDeviceSnapshotEnumeratesAgent) {
  kfd_ioctl_dbg_trap_args en{};
  en.pid = static_cast<uint32_t>(getpid());
  en.op = KFD_IOC_DBG_TRAP_ENABLE;
  en.enable.dbg_fd = make_debug_fd();
  ASSERT_EQ(driver_->ioctl(AMDKFD_IOC_DBG_TRAP, &en), 0);

  // First call learns the total device count. rocdbgapi's
  // kfd_snapshots::fetch() probes with a real one-entry buffer rather than a
  // null pointer, so model that: the count comes back in num_devices(OUT)
  // whether or not the buffer was big enough.
  kfd_dbg_device_info_entry probe_entry{};
  kfd_ioctl_dbg_trap_args count{};
  count.pid = static_cast<uint32_t>(getpid());
  count.op = KFD_IOC_DBG_TRAP_GET_DEVICE_SNAPSHOT;
  count.device_snapshot.entry_size = sizeof(kfd_dbg_device_info_entry);
  count.device_snapshot.num_devices = 1;
  count.device_snapshot.snapshot_buf_ptr = reinterpret_cast<uint64_t>(&probe_entry);
  ASSERT_EQ(driver_->ioctl(AMDKFD_IOC_DBG_TRAP, &count), 0);
  ASSERT_EQ(count.device_snapshot.num_devices, 1u);
  EXPECT_EQ(count.device_snapshot.entry_size, sizeof(kfd_dbg_device_info_entry));

  // Second call fills one entry.
  kfd_dbg_device_info_entry entry{};
  kfd_ioctl_dbg_trap_args snap{};
  snap.pid = static_cast<uint32_t>(getpid());
  snap.op = KFD_IOC_DBG_TRAP_GET_DEVICE_SNAPSHOT;
  snap.device_snapshot.entry_size = sizeof(entry);
  snap.device_snapshot.num_devices = 1;
  snap.device_snapshot.snapshot_buf_ptr = reinterpret_cast<uint64_t>(&entry);
  ASSERT_EQ(driver_->ioctl(AMDKFD_IOC_DBG_TRAP, &snap), 0);

  const rocjitsu::kmd::DebugTopology topology = rocjitsu::kmd::effective_topology_for(
      loaded_.device.gfx_target_version, loaded_.device.capability, loaded_.device.capability2,
      loaded_.device.debug_prop, loaded_.device.revision_id);
  EXPECT_EQ(entry.gpu_id, kGpuId);
  EXPECT_EQ(entry.gfx_target_version, 90500u); // gfx950 fixture config
  EXPECT_EQ(entry.subsystem_vendor_id, loaded_.device.vendor_id);
  EXPECT_EQ(entry.subsystem_device_id, loaded_.device.device_id);
  EXPECT_EQ(entry.capability, topology.capability);
  EXPECT_EQ(entry.debug_prop, topology.debug_prop);
  // rocm-dbgapi's agent_snapshot fatal-errors if any of these are zero.
  EXPECT_NE(entry.simd_count, 0u);
  EXPECT_NE(entry.max_waves_per_simd, 0u);
  EXPECT_NE(entry.array_count, 0u);
  // Fatal: the shader-engine check below divides by this.
  ASSERT_NE(entry.simd_arrays_per_engine, 0u);

  // The snapshot reports shader arrays per XCC, as amdkfd does. rocdbgapi turns
  // that back into shader engines and uses the result for CWSR and scratch
  // addressing, so it has to agree with the SoC the simulator actually runs —
  // non-zero is not enough.
  uint32_t simulated_shader_engines = 0;
  for (uint32_t i = 0; i < soc_->num_xcds(); ++i) {
    simulated_shader_engines += soc_->xcd(i)->num_shader_engines();
  }
  EXPECT_EQ(entry.array_count * entry.num_xcc / entry.simd_arrays_per_engine,
            simulated_shader_engines);
  EXPECT_EQ(entry.num_xcc, soc_->num_xcds());
}

// kfd_dbg_trap_device_snapshot() validates its arguments before it writes any
// of them: a null snapshot buffer is a malformed request, rejected with -EINVAL
// and with the caller's num_devices/entry_size left exactly as they were. A
// caller cannot read a device total off a call that failed this way.
TEST_F(KfdIoctlTest, DbgTrapDeviceSnapshotRejectsNullBufferWithoutWritingOutputs) {
  kfd_ioctl_dbg_trap_args en{};
  en.pid = static_cast<uint32_t>(getpid());
  en.op = KFD_IOC_DBG_TRAP_ENABLE;
  en.enable.dbg_fd = make_debug_fd();
  ASSERT_EQ(driver_->ioctl(AMDKFD_IOC_DBG_TRAP, &en), 0);

  // Ask for more devices than exist, at a wider stride than the struct, so a
  // written-back output would differ from the input and the assertions can tell
  // "reported" apart from "left as the caller set it".
  constexpr uint32_t kRequestedDevices = 2;
  constexpr uint32_t kRequestedStride = sizeof(kfd_dbg_device_info_entry) + 16;
  kfd_ioctl_dbg_trap_args null_buf{};
  null_buf.pid = static_cast<uint32_t>(getpid());
  null_buf.op = KFD_IOC_DBG_TRAP_GET_DEVICE_SNAPSHOT;
  null_buf.device_snapshot.num_devices = kRequestedDevices;
  null_buf.device_snapshot.entry_size = kRequestedStride;
  EXPECT_EQ(driver_->ioctl(AMDKFD_IOC_DBG_TRAP, &null_buf), -EINVAL);
  EXPECT_EQ(null_buf.device_snapshot.snapshot_buf_ptr, 0u);
  EXPECT_EQ(null_buf.device_snapshot.num_devices, kRequestedDevices)
      << "a rejected request must not report a device total";
  EXPECT_EQ(null_buf.device_snapshot.entry_size, kRequestedStride);
}

// A zero stride is not an error. The driver's per-entry copy_to_user() moves
// entry_size(OUT) == 0 bytes and succeeds, so the call reports the device total
// and writes nothing -- the caller learns the count without providing room for
// a single entry.
TEST_F(KfdIoctlTest, DbgTrapDeviceSnapshotZeroStrideReportsCountAndWritesNothing) {
  kfd_ioctl_dbg_trap_args en{};
  en.pid = static_cast<uint32_t>(getpid());
  en.op = KFD_IOC_DBG_TRAP_ENABLE;
  en.enable.dbg_fd = make_debug_fd();
  ASSERT_EQ(driver_->ioctl(AMDKFD_IOC_DBG_TRAP, &en), 0);

  constexpr uint8_t kSentinel = 0xAB;
  std::array<uint8_t, sizeof(kfd_dbg_device_info_entry)> buffer{};
  buffer.fill(kSentinel);

  kfd_ioctl_dbg_trap_args zero_stride{};
  zero_stride.pid = static_cast<uint32_t>(getpid());
  zero_stride.op = KFD_IOC_DBG_TRAP_GET_DEVICE_SNAPSHOT;
  zero_stride.device_snapshot.num_devices = 1;
  zero_stride.device_snapshot.entry_size = 0;
  zero_stride.device_snapshot.snapshot_buf_ptr = reinterpret_cast<uint64_t>(buffer.data());
  EXPECT_EQ(driver_->ioctl(AMDKFD_IOC_DBG_TRAP, &zero_stride), 0);
  EXPECT_EQ(zero_stride.device_snapshot.num_devices, 1u);
  EXPECT_EQ(zero_stride.device_snapshot.entry_size, 0u);
  EXPECT_TRUE(std::ranges::all_of(buffer, [](uint8_t byte) { return byte == kSentinel; }))
      << "zero-stride snapshot wrote into the caller's buffer";
}

TEST_F(KfdIoctlTest, AllocationBackingPreservesDeviceDumpIdentity) {
  auto first_soc = load_standalone_soc(CONFIG_PATH);
  auto second_soc = load_standalone_soc(CONFIG_PATH);
  ASSERT_NE(first_soc, nullptr);
  ASSERT_NE(second_soc, nullptr);
  const std::array<uint32_t, 2> ids = {kGpuId, kGpuId + 1};
  rocjitsu::SimulatedKfd driver({first_soc.get(), second_soc.get()}, {ids.begin(), ids.end()});
  std::vector<rocjitsu::config::KfdDeviceConfig> devices(2, loaded_.device);
  for (uint32_t i = 0; i < devices.size(); ++i) {
    devices[i].gpu_id = ids[i];
    devices[i].drm_render_minor = 129 + i;
  }
  driver.setup_topology(devices, soc_->num_xcds());
  EXPECT_FALSE(driver.handles_drm_render_minor(128));
  EXPECT_EQ(driver.gpu_info_for_render_minor(128), nullptr);
  for (uint32_t i = 0; i < devices.size(); ++i) {
    ASSERT_TRUE(driver.handles_drm_render_minor(devices[i].drm_render_minor));
    const auto *info = driver.gpu_info_for_render_minor(devices[i].drm_render_minor);
    ASSERT_NE(info, nullptr);
    EXPECT_EQ(info->gpu_id, ids[i]);
  }
  ASSERT_GE(driver.open(), 0);
  for (uint32_t i = 0; i < devices.size(); ++i) {
    kfd_ioctl_alloc_memory_of_gpu_args allocation{};
    allocation.gpu_id = ids[i];
    allocation.size = 4096;
    allocation.flags = KFD_IOC_ALLOC_MEM_FLAGS_GTT | KFD_IOC_ALLOC_MEM_FLAGS_WRITABLE;
    ASSERT_EQ(driver.ioctl(AMDKFD_IOC_ALLOC_MEMORY_OF_GPU, &allocation), 0);
    const int fd = driver.get_mmap_backing(driver.local_process_id(), allocation.mmap_offset);
    ASSERT_GE(fd, 0);
    EXPECT_TRUE(rocjitsu::kmd::is_device_memory_backing(fd));
    if (!rocjitsu::is_memory_backing_token(fd)) {
      std::array<char, 256> name{};
      const auto bytes =
          readlink(("/proc/self/fd/" + std::to_string(fd)).c_str(), name.data(), name.size());
      ASSERT_GT(bytes, 0);
      EXPECT_NE(std::string_view(name.data(), static_cast<size_t>(bytes))
                    .find(std::string(rocjitsu::kmd::kDeviceBackingNamePrefix) +
                          std::to_string(devices[i].drm_render_minor)),
                std::string_view::npos);
    }
    kfd_ioctl_free_memory_of_gpu_args release{};
    release.handle = allocation.handle;
    ASSERT_EQ(driver.ioctl(AMDKFD_IOC_FREE_MEMORY_OF_GPU, &release), 0);
  }
  kfd_ioctl_alloc_memory_of_gpu_args invalid{};
  invalid.gpu_id = ids.back() + 1;
  invalid.size = 4096;
  invalid.flags = KFD_IOC_ALLOC_MEM_FLAGS_GTT;
  EXPECT_EQ(driver.ioctl(AMDKFD_IOC_ALLOC_MEMORY_OF_GPU, &invalid), -EINVAL);
  devices.resize(1);
  driver.setup_topology(devices, soc_->num_xcds());
  invalid.gpu_id = ids.back();
  EXPECT_EQ(driver.ioctl(AMDKFD_IOC_ALLOC_MEMORY_OF_GPU, &invalid), -EINVAL)
      << "a registered GPU without published metadata has no render identity";
  driver.close();
}

TEST(Gfx10KfdTest, AllDeviceOrdinalsUseTheHardwareApertureTags) {
  for (auto arch : {rocjitsu::IsaFamily::Rdna1, rocjitsu::IsaFamily::Rdna2}) {
    rocjitsu::amdgpu::GpuMemory first_memory("aperture_mem0"), second_memory("aperture_mem1");
    rocjitsu::SoC first("aperture_soc0", &first_memory, arch);
    rocjitsu::SoC second("aperture_soc1", &second_memory, arch);
    rocjitsu::SimulatedKfd driver({&first, &second}, {kGpuId, kGpuId + 1});
    ASSERT_GE(driver.open(), 0);
    std::array<kfd_process_device_apertures, 2> apertures{};
    kfd_ioctl_get_process_apertures_new_args args{};
    args.kfd_process_device_apertures_ptr = reinterpret_cast<uint64_t>(apertures.data());
    args.num_of_nodes = apertures.size();
    ASSERT_EQ(driver.ioctl(AMDKFD_IOC_GET_PROCESS_APERTURES_NEW, &args), 0);
    ASSERT_EQ(args.num_of_nodes, apertures.size());
    for (size_t i = 0; i < apertures.size(); ++i) {
      EXPECT_EQ(apertures[i].gpu_id, kGpuId + i);
      EXPECT_EQ(apertures[i].lds_base, 1ull << 48);
      EXPECT_EQ(apertures[i].scratch_base, 2ull << 48);
      EXPECT_EQ(apertures[i].lds_limit - apertures[i].lds_base, UINT32_MAX);
      EXPECT_EQ(apertures[i].scratch_limit - apertures[i].scratch_base, UINT32_MAX);
    }
    const auto &published = apertures[1];
    rocjitsu::amdgpu::ComputeUnitCore::Config config{};
    config.arch = arch;
    config.num_wf_slots = 1;
    config.sgprs_per_wf = 106;
    config.vgprs_per_wf = 16;
    config.lds_size_kb = 64;
    rocjitsu::amdgpu::L2Cache cache("ordinal1_cache");
    cache.set_backing_memory(&second_memory);
    std::unique_ptr<rocjitsu::amdgpu::ComputeUnitCore> unit;
    ASSERT_NO_FATAL_FAILURE(
        rocjitsu::test::initialize_compute_unit(unit, "ordinal1", config, &second_memory, &cache));
    unit->set_apertures(published.lds_base, published.lds_limit, published.scratch_base,
                        published.scratch_limit);
    auto *wave = unit->dispatch_wf(0, 0x1000, 106, 16, 64);
    ASSERT_NE(wave, nullptr);
    wave->set_exec(1);
    wave->set_lds_size(512);
    wave->lds().write32(wave->lds_base() + 4, 0x12345678);
    uint32_t bases = 0;
    ASSERT_EQ(rocjitsu::amdgpu::read_hwreg_field(*wave, 15 | (31 << 11), bases),
              rocjitsu::amdgpu::HwregAccessResult::Success);
    const uint64_t address = (uint64_t{bases >> 16} << 48) + 4;
    unit->write_vgpr(wave->vgpr_alloc().base, 0, static_cast<uint32_t>(address));
    unit->write_vgpr(wave->vgpr_alloc().base + 1, 0, address >> 32);
    second_memory.write32(0x1000, 0xdc300000); // flat_load_dword v8, v[0:1]
    second_memory.write32(0x1004, 0x087d0000);
    second_memory.write32(0x1008, 0xbf8c0000); // s_waitcnt 0
    ASSERT_TRUE(unit->step());
    ASSERT_TRUE(unit->step());
    EXPECT_EQ(unit->read_vgpr(wave->vgpr_alloc().base + 8, 0), 0x12345678u);
    driver.close();
  }
}

TEST_F(KfdIoctlTest, QueueDeletionReportsOnlyTheOwningDeviceToTheDebugger) {
  constexpr uint32_t kSecondGpuId = kGpuId + 1;
  auto first_soc = load_standalone_soc(CONFIG_PATH);
  auto second_soc = load_standalone_soc(CONFIG_PATH);
  ASSERT_NE(first_soc, nullptr);
  ASSERT_NE(second_soc, nullptr);
  rocjitsu::SimulatedKfd multi_gpu_driver({first_soc.get(), second_soc.get()},
                                          {kGpuId, kSecondGpuId});
  std::vector<rocjitsu::config::KfdDeviceConfig> devices(2, loaded_.device);
  devices[1].gpu_id = kSecondGpuId;
  devices[1].location_id++;
  devices[1].drm_render_minor++;
  multi_gpu_driver.setup_topology(devices, soc_->num_xcds());
  ASSERT_GE(multi_gpu_driver.open(), 0);

  kfd_ioctl_dbg_trap_args enable{};
  enable.pid = static_cast<uint32_t>(getpid());
  enable.op = KFD_IOC_DBG_TRAP_ENABLE;
  enable.enable.dbg_fd = make_debug_fd();
  constexpr uint64_t deleted = KFD_EC_MASK(EC_DEVICE_QUEUE_DELETE);
  enable.enable.exception_mask = deleted;
  ASSERT_EQ(multi_gpu_driver.ioctl(AMDKFD_IOC_DBG_TRAP, &enable), 0);

  kfd_ioctl_create_event_args signal{};
  signal.event_type = KFD_IOC_EVENT_SIGNAL;
  ASSERT_EQ(multi_gpu_driver.ioctl(AMDKFD_IOC_CREATE_EVENT, &signal), 0);

  alignas(4096) std::array<uint8_t, 4096> ring{};
  uint64_t read_pointer = 0;
  uint64_t write_pointer = 0;
  for (uint32_t id : {kGpuId, kSecondGpuId}) {
    kfd_ioctl_create_queue_args create{};
    create.gpu_id = id;
    create.queue_type = KFD_IOC_QUEUE_TYPE_COMPUTE_AQL;
    create.ring_base_address = reinterpret_cast<uint64_t>(ring.data());
    create.ring_size = ring.size();
    create.read_pointer_address = reinterpret_cast<uint64_t>(&read_pointer);
    create.write_pointer_address = reinterpret_cast<uint64_t>(&write_pointer);
    ASSERT_EQ(multi_gpu_driver.ioctl(AMDKFD_IOC_CREATE_QUEUE, &create), 0);
    kfd_ioctl_destroy_queue_args destroy{};
    destroy.queue_id = create.queue_id;
    ASSERT_EQ(multi_gpu_driver.ioctl(AMDKFD_IOC_DESTROY_QUEUE, &destroy), 0);
    uint64_t notification = 0;
    ASSERT_EQ(::read(enable.enable.dbg_fd, &notification, sizeof(notification)),
              static_cast<ssize_t>(sizeof(notification)));
    EXPECT_EQ(multi_gpu_driver.ioctl(AMDKFD_IOC_DESTROY_QUEUE, &destroy), -EINVAL);
  }

  // Clear the first device through a truncated snapshot. The second device
  // still owns a deletion, even though both raised the same exception bit.
  kfd_dbg_device_info_entry entry{};
  kfd_ioctl_dbg_trap_args snapshot{};
  snapshot.pid = enable.pid;
  snapshot.op = KFD_IOC_DBG_TRAP_GET_DEVICE_SNAPSHOT;
  snapshot.device_snapshot.snapshot_buf_ptr = reinterpret_cast<uint64_t>(&entry);
  snapshot.device_snapshot.num_devices = 1;
  snapshot.device_snapshot.entry_size = sizeof(entry);
  snapshot.device_snapshot.exception_mask = deleted;
  ASSERT_EQ(multi_gpu_driver.ioctl(AMDKFD_IOC_DBG_TRAP, &snapshot), 0);
  EXPECT_EQ(entry.gpu_id, kGpuId);
  EXPECT_EQ(entry.exception_status, deleted);

  kfd_ioctl_dbg_trap_args query{};
  query.pid = enable.pid;
  query.op = KFD_IOC_DBG_TRAP_QUERY_DEBUG_EVENT;
  ASSERT_EQ(multi_gpu_driver.ioctl(AMDKFD_IOC_DBG_TRAP, &query), 0);
  EXPECT_EQ(query.query_debug_event.queue_id, 0u);
  EXPECT_EQ(query.query_debug_event.gpu_id, kSecondGpuId);
  EXPECT_EQ(query.query_debug_event.exception_mask, deleted);

  uint8_t buffer = 42;
  kfd_ioctl_dbg_trap_args info{};
  info.pid = enable.pid;
  info.op = KFD_IOC_DBG_TRAP_QUERY_EXCEPTION_INFO;
  info.query_exception_info.source_id = kSecondGpuId;
  info.query_exception_info.exception_code = EC_DEVICE_QUEUE_DELETE;
  info.query_exception_info.info_ptr = reinterpret_cast<uint64_t>(&buffer);
  info.query_exception_info.info_size = sizeof(buffer);
  info.query_exception_info.clear_exception = 1;
  ASSERT_EQ(multi_gpu_driver.ioctl(AMDKFD_IOC_DBG_TRAP, &info), 0);
  EXPECT_EQ(info.query_exception_info.info_size, 0u);
  EXPECT_EQ(buffer, 42);
  EXPECT_EQ(multi_gpu_driver.ioctl(AMDKFD_IOC_DBG_TRAP, &info), -ENODATA);
  EXPECT_EQ(multi_gpu_driver.ioctl(AMDKFD_IOC_DBG_TRAP, &query), -EAGAIN);

  kfd_event_data data{};
  data.event_id = signal.event_id;
  data.signal_event_data.last_event_age = 1;
  kfd_ioctl_wait_events_args wait{};
  wait.events_ptr = reinterpret_cast<uint64_t>(&data);
  wait.num_events = 1;
  ASSERT_EQ(multi_gpu_driver.ioctl(AMDKFD_IOC_WAIT_EVENTS, &wait), 0);
  EXPECT_EQ(wait.wait_result, KFD_IOC_WAIT_RESULT_TIMEOUT);
  multi_gpu_driver.close();
}

TEST_F(KfdIoctlTest, DbgTrapDeviceSnapshotEnumeratesMultipleAgentsWithCallerStride) {
  constexpr uint32_t kSecondGpuId = kGpuId + 1;
  auto first_soc = load_standalone_soc(CONFIG_PATH);
  auto second_soc = load_standalone_soc(CONFIG_PATH);
  ASSERT_NE(first_soc, nullptr);
  ASSERT_NE(second_soc, nullptr);
  rocjitsu::SimulatedKfd multi_gpu_driver({first_soc.get(), second_soc.get()},
                                          {kGpuId, kSecondGpuId});
  std::vector<rocjitsu::config::KfdDeviceConfig> devices(2, loaded_.device);
  devices[1].gpu_id = kSecondGpuId;
  devices[1].location_id++;
  devices[1].drm_render_minor++;
  multi_gpu_driver.setup_topology(devices, soc_->num_xcds());
  ASSERT_GE(multi_gpu_driver.open(), 0);

  kfd_ioctl_dbg_trap_args enable{};
  enable.pid = static_cast<uint32_t>(getpid());
  enable.op = KFD_IOC_DBG_TRAP_ENABLE;
  enable.enable.dbg_fd = make_debug_fd();
  ASSERT_EQ(multi_gpu_driver.ioctl(AMDKFD_IOC_DBG_TRAP, &enable), 0);

  constexpr uint32_t kEntryStride = sizeof(kfd_dbg_device_info_entry) + 16;
  std::array<uint8_t, kEntryStride * 2> buffer{};
  kfd_ioctl_dbg_trap_args snapshot{};
  snapshot.pid = static_cast<uint32_t>(getpid());
  snapshot.op = KFD_IOC_DBG_TRAP_GET_DEVICE_SNAPSHOT;
  snapshot.device_snapshot.snapshot_buf_ptr = reinterpret_cast<uint64_t>(buffer.data());
  snapshot.device_snapshot.num_devices = 1;
  snapshot.device_snapshot.entry_size = kEntryStride;
  ASSERT_EQ(multi_gpu_driver.ioctl(AMDKFD_IOC_DBG_TRAP, &snapshot), 0);
  EXPECT_EQ(snapshot.device_snapshot.num_devices, 2u);
  EXPECT_EQ(snapshot.device_snapshot.entry_size, sizeof(kfd_dbg_device_info_entry));
  kfd_dbg_device_info_entry first{};
  std::memcpy(&first, buffer.data(), sizeof(first));
  EXPECT_EQ(first.gpu_id, kGpuId);
  EXPECT_TRUE(std::ranges::all_of(buffer.begin() + sizeof(first), buffer.end(),
                                  [](uint8_t byte) { return byte == 0; }));

  snapshot.device_snapshot.num_devices = 2;
  snapshot.device_snapshot.entry_size = kEntryStride;
  ASSERT_EQ(multi_gpu_driver.ioctl(AMDKFD_IOC_DBG_TRAP, &snapshot), 0);
  kfd_dbg_device_info_entry second{};
  std::memcpy(&first, buffer.data(), sizeof(first));
  std::memcpy(&second, buffer.data() + kEntryStride, sizeof(second));
  EXPECT_EQ(first.gpu_id, kGpuId);
  EXPECT_EQ(second.gpu_id, kSecondGpuId);
  EXPECT_EQ(second.location_id, devices[1].location_id);

  std::array<kfd_process_device_apertures, 2> apertures{};
  kfd_ioctl_get_process_apertures_new_args aperture_args{};
  aperture_args.kfd_process_device_apertures_ptr = reinterpret_cast<uint64_t>(apertures.data());
  aperture_args.num_of_nodes = apertures.size();
  ASSERT_EQ(multi_gpu_driver.ioctl(AMDKFD_IOC_GET_PROCESS_APERTURES_NEW, &aperture_args), 0);
  EXPECT_EQ(aperture_args.num_of_nodes, 2u);
  EXPECT_EQ(first.lds_base, apertures[0].lds_base);
  EXPECT_EQ(first.scratch_base, apertures[0].scratch_base);
  EXPECT_EQ(first.gpuvm_base, apertures[0].gpuvm_base);
  EXPECT_EQ(second.lds_base, apertures[1].lds_base);
  EXPECT_EQ(second.scratch_base, apertures[1].scratch_base);
  EXPECT_EQ(second.gpuvm_base, apertures[1].gpuvm_base);

  multi_gpu_driver.close();
}

// Only devices the snapshot can actually describe are enumerable, so the device
// total is clamped to the per-GPU metadata captured by setup_topology, not to
// the number of SoCs the driver was built over. An embedder is free to skip
// setup_topology entirely, or to call the single-device overload on a driver
// holding several SoCs, and both leave fewer descriptions than GPUs.
//
// Reporting the GPU count regardless would look like the obvious
// simplification, and every other test in this file keeps passing when you make
// it -- the fill loop then indexes gpu_infos_ past its end and the process dies
// on the first snapshot with no metadata (verified: substituting gpus_.size()
// here turns this test into a SIGSEGV). Short of the crash, a partially
// described set would hand rocdbgapi entries with simd_count or array_count
// zero, which its agent_snapshot treats as fatal rather than as a bad ioctl.
TEST_F(KfdIoctlTest, DbgTrapDeviceSnapshotEnumeratesOnlyDescribableDevices) {
  constexpr uint32_t kSecondGpuId = kGpuId + 1;
  constexpr uint32_t kEntryBytes = sizeof(kfd_dbg_device_info_entry);
  constexpr uint8_t kSentinel = 0xAB;

  // Two GPUs, and a snapshot request with room for both, in every case below.
  auto snapshot_two = [&](rocjitsu::SimulatedKfd &driver, std::array<uint8_t, kEntryBytes * 2> &buf,
                          kfd_ioctl_dbg_trap_args &snapshot) {
    ASSERT_GE(driver.open(), 0);
    kfd_ioctl_dbg_trap_args enable{};
    enable.pid = static_cast<uint32_t>(getpid());
    enable.op = KFD_IOC_DBG_TRAP_ENABLE;
    enable.enable.dbg_fd = make_debug_fd();
    ASSERT_EQ(driver.ioctl(AMDKFD_IOC_DBG_TRAP, &enable), 0);

    buf.fill(kSentinel);
    snapshot = {};
    snapshot.pid = static_cast<uint32_t>(getpid());
    snapshot.op = KFD_IOC_DBG_TRAP_GET_DEVICE_SNAPSHOT;
    snapshot.device_snapshot.snapshot_buf_ptr = reinterpret_cast<uint64_t>(buf.data());
    snapshot.device_snapshot.num_devices = 2;
    snapshot.device_snapshot.entry_size = kEntryBytes;
    ASSERT_EQ(driver.ioctl(AMDKFD_IOC_DBG_TRAP, &snapshot), 0);
  };

  // No metadata at all: the request succeeds and reports nothing to describe,
  // rather than handing back two zero-filled entries.
  {
    SCOPED_TRACE("setup_topology never called");
    auto first_soc = load_standalone_soc(CONFIG_PATH);
    auto second_soc = load_standalone_soc(CONFIG_PATH);
    ASSERT_NE(first_soc, nullptr);
    ASSERT_NE(second_soc, nullptr);
    rocjitsu::SimulatedKfd driver({first_soc.get(), second_soc.get()}, {kGpuId, kSecondGpuId});
    std::array<uint8_t, kEntryBytes * 2> buf{};
    kfd_ioctl_dbg_trap_args snapshot{};
    snapshot_two(driver, buf, snapshot);
    EXPECT_EQ(snapshot.device_snapshot.num_devices, 0u);
    EXPECT_EQ(snapshot.device_snapshot.entry_size, kEntryBytes);
    EXPECT_TRUE(std::ranges::all_of(buf, [](uint8_t byte) { return byte == kSentinel; }))
        << "an undescribable device was written out anyway";
    driver.close();
  }

  // Metadata for one of the two: the described GPU is enumerated, the other is
  // not, and its slot is left as the caller had it.
  {
    SCOPED_TRACE("single-device setup_topology on a two-GPU driver");
    auto first_soc = load_standalone_soc(CONFIG_PATH);
    auto second_soc = load_standalone_soc(CONFIG_PATH);
    ASSERT_NE(first_soc, nullptr);
    ASSERT_NE(second_soc, nullptr);
    rocjitsu::SimulatedKfd driver({first_soc.get(), second_soc.get()}, {kGpuId, kSecondGpuId});
    driver.setup_topology(loaded_.device, soc_->num_xcds());
    std::array<uint8_t, kEntryBytes * 2> buf{};
    kfd_ioctl_dbg_trap_args snapshot{};
    snapshot_two(driver, buf, snapshot);
    EXPECT_EQ(snapshot.device_snapshot.num_devices, 1u);
    kfd_dbg_device_info_entry first{};
    std::memcpy(&first, buf.data(), sizeof(first));
    EXPECT_EQ(first.gpu_id, kGpuId);
    EXPECT_NE(first.simd_count, 0u);
    EXPECT_NE(first.array_count, 0u);
    EXPECT_TRUE(std::ranges::all_of(buf.begin() + kEntryBytes, buf.end(), [](uint8_t byte) {
      return byte == kSentinel;
    })) << "the undescribed second GPU was enumerated";
    driver.close();
  }
}

// The simulator services a debugger by writing a CWSR record rocm-dbgapi parses
// out of /proc/<pid>/mem, so an agent it cannot produce a record for is not
// debuggable no matter what the driver would advertise for that part. The
// support bit is what rocdbgapi keys agent_t::supports_debugging() on, so
// withholding it declines at attach instead of at every individual wave stop.
TEST(KfdTopologyTest, TrapDebugSupportTracksTheModelledCwsrLayouts) {
  struct Part {
    uint32_t gfx_target_version;
    const char *name;
  };
  // Every part the arch-keyed predicate accepts, and a representative spread of
  // the ones it does not: an older gfx9 and two RDNA generations.
  constexpr Part kModelled[] = {{90402u, "gfx942"}, {90500u, "gfx950"}, {120500u, "gfx1250"}};
  constexpr Part kUnmodelled[] = {{90010u, "gfx90a"}, {110000u, "gfx1100"}, {120000u, "gfx1200"}};

  for (const Part &part : kModelled) {
    const rocjitsu::kmd::DebugTopology topology =
        rocjitsu::kmd::effective_topology_for(part.gfx_target_version, 0, 0, 0, 0);
    EXPECT_NE(topology.capability & HSA_CAP_TRAP_DEBUG_SUPPORT, 0u) << part.name;
    EXPECT_TRUE(rocjitsu::kmd::cwsr_layout_modelled_for_gc_ip_version(
        rocjitsu::kmd::gc_ip_version_for_gfx_target_version(part.gfx_target_version)))
        << part.name;
  }

  for (const Part &part : kUnmodelled) {
    const rocjitsu::kmd::DebugTopology topology =
        rocjitsu::kmd::effective_topology_for(part.gfx_target_version, 0, 0, 0, 0);
    EXPECT_EQ(topology.capability & HSA_CAP_TRAP_DEBUG_SUPPORT, 0u) << part.name;
    // Only that one bit is withheld: the node still describes the device the
    // driver would, so a non-debug consumer sees no difference.
    EXPECT_NE(topology.capability & HSA_CAP_ATS_PRESENT, 0u) << part.name;
    EXPECT_NE(topology.capability & HSA_CAP_WATCH_POINTS_SUPPORTED, 0u) << part.name;
    EXPECT_NE(topology.debug_prop, 0u) << part.name;
  }
}

// The two selectors name the same layout through different identities, so a
// part added to one or assigned the wrong ABI in the other cannot pass as an
// equivalent boolean support gate.
TEST(KfdTopologyTest, ArchAndGcSpellingsOfTheCwsrGateAgree) {
  struct Part {
    rocjitsu::IsaFamily arch;
    uint32_t gfx_target_version;
    const char *name;
  };
  constexpr Part kParts[] = {
      {rocjitsu::IsaFamily::Cdna1, 90002u, "gfx908"},
      {rocjitsu::IsaFamily::Cdna2, 90010u, "gfx90a"},
      {rocjitsu::IsaFamily::Cdna3, 90402u, "gfx942"},
      {rocjitsu::IsaFamily::Cdna4, 90500u, "gfx950"},
      {rocjitsu::IsaFamily::Cdna5, 120500u, "gfx1250"},
      {rocjitsu::IsaFamily::Rdna3, 110000u, "gfx1100"},
      {rocjitsu::IsaFamily::Rdna4, 120000u, "gfx1200"},
  };

  for (const Part &part : kParts) {
    const auto gc_ip = rocjitsu::kmd::gc_ip_version_for_gfx_target_version(part.gfx_target_version);
    EXPECT_EQ(rocjitsu::kmd::cwsr_layout_kind(part.arch),
              rocjitsu::kmd::cwsr_layout_kind_for_gc_ip_version(gc_ip))
        << part.name;
    if (rocjitsu::kmd::cwsr_layout_modelled(part.arch)) {
      EXPECT_EQ(rocjitsu::kmd::cwsr_arch_for_gc_ip_version(gc_ip), part.arch) << part.name;
    } else {
      EXPECT_EQ(rocjitsu::kmd::cwsr_arch_for_gc_ip_version(gc_ip), rocjitsu::IsaFamily::Invalid)
          << part.name;
    }
  }
}

// A config may capture a real device's capability word, which carries that
// device's trap-debug bit. Inheriting it would restore exactly the mismatch the
// derived gate closes.
TEST(KfdTopologyTest, CapturedCapabilityCannotReadvertiseUnservicableTrapDebug) {
  const uint32_t captured = rocjitsu::kmd::default_non_debug_capability() |
                            HSA_CAP_TRAP_DEBUG_SUPPORT | HSA_CAP_TRAP_DEBUG_FIRMWARE_SUPPORTED;

  const rocjitsu::kmd::DebugTopology unmodelled =
      rocjitsu::kmd::effective_topology_for(110000u, captured, 0, 0, 0);
  EXPECT_EQ(unmodelled.capability & HSA_CAP_TRAP_DEBUG_SUPPORT, 0u);
  EXPECT_NE(unmodelled.capability & HSA_CAP_ATS_PRESENT, 0u) << "the override was discarded";

  // The same captured word on a part the codec does model passes through.
  const rocjitsu::kmd::DebugTopology modelled =
      rocjitsu::kmd::effective_topology_for(90500u, captured, 0, 0, 0);
  EXPECT_NE(modelled.capability & HSA_CAP_TRAP_DEBUG_SUPPORT, 0u);
}

TEST(KfdTopologyTest, EffectiveTopologyDerivesGfx121Capability2) {
  const rocjitsu::kmd::DebugTopology topology =
      rocjitsu::kmd::effective_topology_for(120100u, 0, 0, 0, 0);

  EXPECT_NE(topology.capability & HSA_CAP_ATS_PRESENT, 0u);
  EXPECT_NE(topology.capability2 & HSA_CAP2_TRAP_DEBUG_LDS_OUT_OF_ADDR_RANGE_SUPPORTED, 0u);
}

} // namespace rocjitsu::kfd_test
