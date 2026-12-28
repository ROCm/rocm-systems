// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#pragma once

#include "config_test_util.h"
#include "rocjitsu/config/config_loader.h"
#include "rocjitsu/kmd/linux/cwsr.h"
#include "rocjitsu/kmd/linux/simulated_kfd.h"
#include "rocjitsu/vm/amdgpu/aql/aql_packet_types.h"
#include "rocjitsu/vm/amdgpu/cu/compute_unit.h"
#include "rocjitsu/vm/amdgpu/l2_cache.h"
#include "rocjitsu/vm/amdgpu/memory_side_cache.h"
#include "rocjitsu/vm/amdgpu/xcd.h"
#include "rocjitsu/vm/virtual_machine.h"
#include "simdojo/sim/simulation.h"
#include "util/diagnostic.h"

#include <gtest/gtest.h>

#include <array>
#include <atomic>
#include <cassert>
#include <cerrno>
#include <chrono>
#include <csignal>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <future>
#include <memory>
#include <mutex>
#include <optional>
#include <poll.h>
#include <span>
#include <string>
#include <sys/eventfd.h>
#include <sys/wait.h>
#include <thread>
#include <unistd.h>
#include <utility>
#include <vector>

namespace rocjitsu::amdgpu {

class KfdPreparedProviderTestAccess {
public:
  static auto ordinary_resolver(SimulatedKfd &driver) { return driver.cache_writeback_resolver(); }

  static auto witness_resolver(SimulatedKfd &driver) {
    return [&driver](uint32_t gpu_id, uint32_t vmid, uint64_t line_address, size_t line_size,
                     uint64_t cache_identity, uint64_t admission_generation) {
      return driver.witness_gpu_alias_line_for_vmid(gpu_id, vmid, line_address, line_size,
                                                    cache_identity, admission_generation);
    };
  }

  static VmPrivateUcGttCopySourceAdmission
  admit_private_uc_gtt_copy_source(SimulatedKfd &driver, uint32_t process_id, uint32_t gpu_id,
                                   const GpuVmAccess &access, uint64_t address, size_t size) {
    return driver.admit_private_uc_gtt_copy_source(process_id, gpu_id, access, address, size);
  }

  static bool can_reserve_peer_line(SimulatedKfd &driver, uint64_t backing_id, uint64_t offset,
                                    size_t size) {
    return driver.peer_line_gate_->try_acquire(backing_id, offset, size).has_value();
  }

  static void store_dirty_l2_bytes(L2Cache &cache, uint64_t line_address, uint32_t vmid,
                                   uint64_t cache_identity, uint64_t generation,
                                   std::span<const std::pair<uint32_t, uint8_t>> dirty_bytes) {
    std::array<uint8_t, L2Cache::LINE_SIZE> bytes{};
    for (const auto &[offset, value] : dirty_bytes) {
      assert(offset < L2Cache::LINE_SIZE);
      bytes[offset] = value;
    }
    auto maintenance_lock = cache.acquire_cache_access();
    std::lock_guard set_lock(cache.set_mutex(line_address));
    simdojo::CacheTag *tag = cache.cache_.allocate(line_address, vmid);
    cache.cache_.write_line(line_address, bytes.data(), 0, L2Cache::LINE_SIZE, vmid);
    cache.set_tag_identity(*tag, cache_identity);
    tag->admission_generation = generation;
    tag->dirty = true;
    tag->coherence = simdojo::CoherenceState::MODIFIED;
    for (const auto &dirty_byte : dirty_bytes) {
      cache.mark_dirty_bytes(line_address, dirty_byte.first, 1, vmid);
    }
  }

  static bool dirty_l2_byte(L2Cache &cache, uint64_t line_address, uint32_t vmid, uint32_t offset) {
    auto maintenance_lock = cache.acquire_cache_access();
    std::lock_guard set_lock(cache.set_mutex(line_address));
    std::lock_guard mask_lock(cache.dirty_bytes_mutex_);
    const auto found = cache.dirty_bytes_.find({vmid, line_address});
    return found != cache.dirty_bytes_.end() &&
           (found->second[offset / 64] & (uint64_t{1} << (offset % 64))) != 0;
  }

  static void discard_dirty_l2_line(L2Cache &cache, uint64_t line_address, uint32_t vmid) {
    auto maintenance_lock = cache.acquire_cache_access();
    std::lock_guard set_lock(cache.set_mutex(line_address));
    std::lock_guard mask_lock(cache.dirty_bytes_mutex_);
    cache.cache_.invalidate(line_address, vmid);
    cache.dirty_bytes_.erase({vmid, line_address});
    cache.has_dirty_lines_.store(!cache.dirty_bytes_.empty(), std::memory_order_relaxed);
  }

  static bool line_clean_or_invalid(L2Cache &cache, uint64_t line_address, uint32_t vmid) {
    auto maintenance_lock = cache.acquire_cache_access();
    std::lock_guard set_lock(cache.set_mutex(line_address));
    simdojo::CacheTag *tag = nullptr;
    return !cache.cache_.lookup(line_address, &tag, vmid) || !tag->dirty;
  }

  static std::optional<uint64_t> line_generation(L2Cache &cache, uint64_t line_address,
                                                 uint32_t vmid) {
    auto maintenance_lock = cache.acquire_cache_access();
    std::lock_guard set_lock(cache.set_mutex(line_address));
    simdojo::CacheTag *tag = nullptr;
    if (!cache.cache_.lookup(line_address, &tag, vmid)) {
      return std::nullopt;
    }
    return tag->admission_generation;
  }

  static std::optional<simdojo::CacheTag> line_tag(L2Cache &cache, uint64_t line_address,
                                                   uint32_t vmid) {
    auto maintenance_lock = cache.acquire_cache_access();
    std::lock_guard set_lock(cache.set_mutex(line_address));
    simdojo::CacheTag *tag = nullptr;
    if (!cache.cache_.lookup(line_address, &tag, vmid)) {
      return std::nullopt;
    }
    return *tag;
  }

  static bool set_line_generation(L2Cache &cache, uint64_t line_address, uint32_t vmid,
                                  uint64_t generation) {
    auto maintenance_lock = cache.acquire_cache_access();
    std::lock_guard set_lock(cache.set_mutex(line_address));
    simdojo::CacheTag *tag = nullptr;
    if (!cache.cache_.lookup(line_address, &tag, vmid)) {
      return false;
    }
    tag->admission_generation = generation;
    return true;
  }

  static void store_dirty_msc_line(MemorySideCache &cache, uint64_t line_address, uint32_t vmid,
                                   uint64_t cache_identity, uint64_t generation,
                                   std::span<const uint8_t> bytes) {
    assert(bytes.size() == MemorySideCache::LINE_SIZE);
    std::unique_lock access_lock(cache.access_gate_);
    std::lock_guard stripe_lock(cache.stripes_[cache.stripe_index(line_address)]);
    simdojo::CacheTag *tag = cache.cache_.allocate(line_address, vmid);
    cache.cache_.write_line(line_address, bytes.data(), 0, MemorySideCache::LINE_SIZE, vmid);
    tag->cache_identity = cache_identity;
    tag->admission_generation = generation;
    tag->coherence_epoch = cache.coherence_->current_epoch();
    tag->coherence = simdojo::CoherenceState::MODIFIED;
    cache.mark_line_dirty(*tag);
  }

  static bool dirty_msc_line(MemorySideCache &cache, uint64_t line_address, uint32_t vmid) {
    std::unique_lock access_lock(cache.access_gate_);
    std::lock_guard stripe_lock(cache.stripes_[cache.stripe_index(line_address)]);
    simdojo::CacheTag *tag = nullptr;
    return cache.cache_.lookup(line_address, &tag, vmid) && tag->dirty;
  }
};

} // namespace rocjitsu::amdgpu

namespace rocjitsu::kfd_test {

ssize_t read_backing_bytes(int fd, void *buffer, size_t size, off_t offset);
int wait_for_child_with_timeout(pid_t child, std::chrono::milliseconds timeout);
std::unique_ptr<rocjitsu::SoC> load_standalone_soc(const std::string &config_path);

inline const std::string CONFIG_PATH = std::string(CONFIG_DIR) + "/gfx950_mi350x.json";
inline constexpr uint32_t kGpuId = 38144;
inline const std::string CDNA2_CONFIG_PATH = std::string(CONFIG_DIR) + "/gfx90a_mi210_kmd.json";
inline constexpr uint32_t kCdna2GpuId = 50149;
inline const std::string CDNA3_CONFIG_PATH = std::string(CONFIG_DIR) + "/gfx942_cdna3_kmd.json";
inline const std::string CDNA5_CONFIG_PATH = std::string(CONFIG_DIR) + "/gfx1250_mi455x.json";
inline constexpr uint32_t kCdna5GpuId = 1250;

// A part with no modelled CWSR record layout. gfx1100 is not a debug target:
// kmd::cwsr_layout_modelled() covers gfx942/gfx950/gfx1250, and the driver has to
// decline stops there rather than publish a record rocm-dbgapi would misparse.
inline const std::string RDNA3_CONFIG_PATH = std::string(CONFIG_DIR) + "/gfx1100_w7900.json";
inline constexpr uint32_t kRdna3GpuId = 7019;

class ChildProcessGuard {
public:
  explicit ChildProcessGuard(pid_t pid) : pid_(pid) {}
  ~ChildProcessGuard() {
    if (pid_ <= 0) {
      return;
    }
    kill(pid_, SIGKILL);
    int status = 0;
    while (waitpid(pid_, &status, 0) == -1 && errno == EINTR) {
    }
  }

  ChildProcessGuard(const ChildProcessGuard &) = delete;
  ChildProcessGuard &operator=(const ChildProcessGuard &) = delete;

  void release() { pid_ = -1; }

private:
  pid_t pid_;
};

class KfdIoctlTest : public ::testing::Test {
protected:
  void check_cwsr_handler_exec(bool edit);

  void SetUp() override { SetUpWithConfig(CONFIG_PATH); }
  void check_debug_resume_across_active_xcc_areas();
  void check_unmodelled_cwsr_queue(uint32_t gpu_id);
  void check_rejected_memory_violation(bool private_atomic);
  void check_software_queue_exception_event(uint32_t gpu_id, bool forwarded);

  // Split out so a fixture can bring up a different part. Uses ASSERT_*, so it
  // has to stay void-returning and be called directly from SetUp().
  void SetUpWithConfig(const std::string &config_path, bool publish_topology = true) {
    util::StringDiagnostic admission_diagnostic;
    setenv("RJ_CONFIG", config_path.c_str(), 1);
    ASSERT_TRUE(rocjitsu::test::load_valid_config(config_path.c_str(), loaded_));
    auto root = loaded_.take_root();
    auto *soc = dynamic_cast<rocjitsu::SoC *>(root.get());
    ASSERT_NE(soc, nullptr);
    soc_ = soc;
    auto num_xcds = soc->num_xcds();

    // These tests drive the engine directly and inspect single-partition state,
    // so pin one worker instead of taking the config's default of one partition
    // per XCD.
    loaded_.engine_config.num_threads = 1;
    loaded_.engine_config.max_ticks = 0;
    loaded_.engine_config.await_primaries = true;
    engine_ = std::make_unique<simdojo::SimulationEngine>(loaded_.engine_config);

    auto soc_root = std::unique_ptr<rocjitsu::SoC>(static_cast<rocjitsu::SoC *>(root.release()));
    auto vm = std::make_unique<rocjitsu::VirtualMachine>(std::move(soc_root));
    driver_ = vm->driver();

    engine_->topology().set_root(std::move(vm));
    ASSERT_TRUE(loaded_.wire_links(engine_->topology(), admission_diagnostic.emitter()).succeeded())
        << admission_diagnostic.message();
    soc->wire_backing(engine_->topology());
    ASSERT_TRUE(engine_->create(admission_diagnostic.emitter()).succeeded())
        << admission_diagnostic.message();
    engine_->register_as_primary();

    if (publish_topology) {
      driver_->setup_topology(loaded_.device, num_xcds);
    }
    kfd_fd_ = driver_->open();
    ASSERT_GE(kfd_fd_, 0);
  }

  void TearDown() override {
    if (driver_) {
      driver_->close();
    }
    for (int fd : debug_fds_) {
      ::close(fd);
    }
    debug_fds_.clear();
  }

  // Returns a real eventfd standing in for a debugger's notification target.
  // kfd_dbg_trap_enable() takes a reference to dbg_fd via fget(), so the driver
  // rejects an unusable descriptor; enable-success tests therefore need a live
  // fd. Tracked here so TearDown closes it.
  int make_debug_fd() {
    int fd = eventfd(0, EFD_CLOEXEC | EFD_NONBLOCK);
    EXPECT_GE(fd, 0);
    debug_fds_.push_back(fd);
    return fd;
  }

  /// @brief Read one VM-relative dword through the address-space service.
  /// @details Debugger tests operate on process virtual addresses. Returning
  /// zero on an unavailable or faulted access keeps the helper usable by the
  /// CWSR callback API, whose legacy signature cannot carry a typed outcome;
  /// the surrounding test assertions still reject the missing data.
  uint32_t vm_read32(uint64_t address, uint32_t vmid) const {
    const std::optional<rocjitsu::amdgpu::GpuVmAccess> access = soc_->gpu_vm().snapshot_vmid(vmid);
    if (!access) {
      return 0;
    }
    const rocjitsu::amdgpu::AtomicLoadResult result =
        access->atomic_load(address, sizeof(uint32_t));
    return result.outcome == rocjitsu::amdgpu::VmAccessOutcome::Complete
               ? static_cast<uint32_t>(result.value)
               : 0;
  }

  /// @brief Write one VM-relative dword through the address-space service.
  rocjitsu::amdgpu::VmAccessOutcome vm_write32(uint64_t address, uint32_t value,
                                               uint32_t vmid) const {
    const std::optional<rocjitsu::amdgpu::GpuVmAccess> access = soc_->gpu_vm().snapshot_vmid(vmid);
    return access ? access->atomic_store(address, sizeof(value), value)
                  : rocjitsu::amdgpu::VmAccessOutcome::Unavailable;
  }

  /// @brief Read one VM-relative qword through the address-space service.
  /// @details Debugger tests operate on process virtual addresses. Returning
  /// zero on an unavailable or faulted access keeps the helper usable by the
  /// CWSR callback API, whose legacy signature cannot carry a typed outcome;
  /// the surrounding test assertions still reject the missing data.
  uint64_t vm_read64(uint64_t address, uint32_t vmid) const {
    const std::optional<rocjitsu::amdgpu::GpuVmAccess> access = soc_->gpu_vm().snapshot_vmid(vmid);
    if (!access) {
      return 0;
    }
    const rocjitsu::amdgpu::AtomicLoadResult result =
        access->atomic_load(address, sizeof(uint64_t));
    return result.outcome == rocjitsu::amdgpu::VmAccessOutcome::Complete
               ? static_cast<uint64_t>(result.value)
               : 0;
  }

  uint64_t vm_read_unaligned64(uint64_t address, uint32_t vmid) const {
    return vm_read32(address, vmid) | (uint64_t{vm_read32(address + 4, vmid)} << 32);
  }

  /// @brief Write one VM-relative qword through the address-space service.
  rocjitsu::amdgpu::VmAccessOutcome vm_write64(uint64_t address, uint64_t value,
                                               uint32_t vmid) const {
    const std::optional<rocjitsu::amdgpu::GpuVmAccess> access = soc_->gpu_vm().snapshot_vmid(vmid);
    return access ? access->atomic_store(address, sizeof(value), value)
                  : rocjitsu::amdgpu::VmAccessOutcome::Unavailable;
  }

  void expect_combined_event_subscription_transition(uint64_t initial_mask, uint64_t updated_mask,
                                                     bool publish_from_retry = false) {
    constexpr uint64_t kMemoryViolation = KFD_EC_MASK(EC_QUEUE_WAVE_MEMORY_VIOLATION);
    constexpr uint64_t kWaveTrap = KFD_EC_MASK(EC_QUEUE_WAVE_TRAP);
    constexpr uint64_t kCombined = kMemoryViolation | kWaveTrap;
    ASSERT_NE(initial_mask & kCombined, 0u);
    ASSERT_NE(updated_mask & kCombined, 0u);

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
    enable.enable.exception_mask = initial_mask;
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
    if (publish_from_retry) {
      driver_->set_debug_notifier_dup_error_for_testing(EMFILE);
      EXPECT_FALSE(driver_->notify_debug_event_for_testing(create.queue_id, kCombined,
                                                           /*retain_on_rejection=*/true));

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
        FAIL() << "background notification retry did not reach the writer";
        return;
      }

      exceptions.set_exceptions_enabled.exception_mask = updated_mask;
      mask_update_result = driver_->ioctl(AMDKFD_IOC_DBG_TRAP, &exceptions);
      release_write->set_value();
      pollfd ready{notifier, POLLIN, 0};
      EXPECT_EQ(::poll(&ready, 1, 2000), 1);
      driver_->set_debug_notification_write_hook_for_testing({});
    } else {
      driver_->set_debug_notification_result_hook_for_testing([&](bool delivered) {
        if (!delivered) {
          return;
        }
        exceptions.set_exceptions_enabled.exception_mask = updated_mask;
        mask_update_result = driver_->ioctl(AMDKFD_IOC_DBG_TRAP, &exceptions);
      });
      EXPECT_TRUE(driver_->notify_debug_event_for_testing(create.queue_id, kCombined,
                                                          /*retain_on_rejection=*/true,
                                                          /*reserve_runtime_on_rejection=*/true));
      driver_->set_debug_notification_result_hook_for_testing({});
    }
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
      EXPECT_EQ(queue->second.runtime_exception_pending_status & kCombined, 0u);
    }

    kfd_ioctl_dbg_trap_args query{};
    query.pid = static_cast<uint32_t>(getpid());
    query.op = KFD_IOC_DBG_TRAP_QUERY_DEBUG_EVENT;
    query.query_debug_event.exception_mask = kCombined;
    int query_result = -EAGAIN;
    for (int attempt = 0; attempt < 200 && query_result == -EAGAIN; ++attempt) {
      query.query_debug_event.exception_mask = kCombined;
      query_result = driver_->ioctl(AMDKFD_IOC_DBG_TRAP, &query);
      if (query_result == -EAGAIN) {
        static_cast<void>(::poll(nullptr, 0, 10));
      }
    }
    ASSERT_EQ(query_result, 0);
    EXPECT_EQ(query.query_debug_event.queue_id, create.queue_id);
    EXPECT_EQ(query.query_debug_event.exception_mask, kCombined);
  }

  void expect_queue_wakeup_after_early_query(bool retry) {
    constexpr uint64_t kException = KFD_EC_MASK(EC_QUEUE_WAVE_TRAP);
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

    const int notifier = make_debug_fd();
    kfd_ioctl_dbg_trap_args enable{};
    enable.pid = static_cast<uint32_t>(getpid());
    enable.op = KFD_IOC_DBG_TRAP_ENABLE;
    enable.enable.dbg_fd = notifier;
    enable.enable.exception_mask = kException;
    ASSERT_EQ(driver_->ioctl(AMDKFD_IOC_DBG_TRAP, &enable), 0);
    if (retry) {
      driver_->set_debug_notifier_dup_error_for_testing(EMFILE);
      EXPECT_FALSE(driver_->notify_debug_event_for_testing(create.queue_id, kException, true));
    }
    auto early_query_done = std::make_shared<std::promise<void>>();
    auto early_query_done_future = early_query_done->get_future();
    auto early_query_result = std::make_shared<std::atomic<int>>(-1);
    driver_->set_debug_notification_result_hook_for_testing(
        [this, notifier, pid = enable.pid, early_query_done, early_query_result](bool delivered) {
          EXPECT_TRUE(delivered);
          uint64_t notification = 0;
          EXPECT_EQ(::read(notifier, &notification, sizeof(notification)),
                    static_cast<ssize_t>(sizeof(notification)));
          kfd_ioctl_dbg_trap_args query{};
          query.pid = pid;
          query.op = KFD_IOC_DBG_TRAP_QUERY_DEBUG_EVENT;
          query.query_debug_event.exception_mask = kException;
          early_query_result->store(driver_->ioctl(AMDKFD_IOC_DBG_TRAP, &query));
          early_query_done->set_value();
        });
    if (retry) {
      driver_->set_debug_notifier_dup_error_for_testing(std::nullopt);
      EXPECT_EQ(early_query_done_future.wait_for(std::chrono::seconds(2)),
                std::future_status::ready);
    } else {
      EXPECT_TRUE(driver_->notify_debug_event_for_testing(create.queue_id, kException, false));
    }
    driver_->set_debug_notification_result_hook_for_testing({});
    ASSERT_TRUE(early_query_result->load() == 0 || early_query_result->load() == -EAGAIN);
    if (early_query_result->load() == -EAGAIN) {
      // A consumer goes back to poll after draining the first wake. It must
      // not need timer-driven QUERY calls to discover the committed event.
      pollfd ready{notifier, POLLIN, 0};
      ASSERT_EQ(::poll(&ready, 1, 2000), 1);
      uint64_t notification = 0;
      ASSERT_EQ(::read(notifier, &notification, sizeof(notification)),
                static_cast<ssize_t>(sizeof(notification)));
      kfd_ioctl_dbg_trap_args query{};
      query.pid = enable.pid;
      query.op = KFD_IOC_DBG_TRAP_QUERY_DEBUG_EVENT;
      query.query_debug_event.exception_mask = kException;
      ASSERT_EQ(driver_->ioctl(AMDKFD_IOC_DBG_TRAP, &query), 0);
      EXPECT_EQ(query.query_debug_event.queue_id, create.queue_id);
      EXPECT_NE(query.query_debug_event.exception_mask & kException, 0u);
    }
  }

  void expect_process_notification_after_early_query(bool raise_before_commit,
                                                     bool clear_exception_info = false) {
    constexpr uint64_t kException = KFD_EC_MASK(EC_PROCESS_RUNTIME);
    const int notifier = make_debug_fd();
    kfd_ioctl_dbg_trap_args enable{};
    enable.pid = static_cast<uint32_t>(getpid());
    enable.op = KFD_IOC_DBG_TRAP_ENABLE;
    enable.enable.dbg_fd = notifier;
    enable.enable.exception_mask = kException;
    ASSERT_EQ(driver_->ioctl(AMDKFD_IOC_DBG_TRAP, &enable), 0);
    auto consumed = std::make_shared<std::atomic<bool>>(false);
    driver_->set_debug_notification_result_hook_for_testing([this, notifier, pid = enable.pid,
                                                             consumed, raise_before_commit,
                                                             clear_exception_info](bool delivered) {
      if (consumed->exchange(true)) {
        return;
      }
      EXPECT_TRUE(delivered);
      uint64_t notification = 0;
      EXPECT_EQ(::read(notifier, &notification, sizeof(notification)),
                static_cast<ssize_t>(sizeof(notification)));
      kfd_ioctl_dbg_trap_args query{};
      query.pid = pid;
      if (clear_exception_info) {
        query.op = KFD_IOC_DBG_TRAP_QUERY_EXCEPTION_INFO;
        query.query_exception_info.exception_code = EC_PROCESS_RUNTIME;
        query.query_exception_info.clear_exception = 1;
      } else {
        query.op = KFD_IOC_DBG_TRAP_QUERY_DEBUG_EVENT;
        query.query_debug_event.exception_mask = kException;
      }
      EXPECT_EQ(driver_->ioctl(AMDKFD_IOC_DBG_TRAP, &query), 0);
      if (raise_before_commit) {
        driver_->raise_process_debug_event_for_testing(pid, kException);
      }
    });
    driver_->raise_process_debug_event_for_testing(enable.pid, kException);
    driver_->set_debug_notification_result_hook_for_testing({});
    EXPECT_TRUE(consumed->load());
    if (!raise_before_commit) {
      driver_->raise_process_debug_event_for_testing(enable.pid, kException);
    }
    pollfd ready{notifier, POLLIN, 0};
    ASSERT_EQ(::poll(&ready, 1, 2000), 1);
    uint64_t notification = 0;
    ASSERT_EQ(::read(notifier, &notification, sizeof(notification)),
              static_cast<ssize_t>(sizeof(notification)));
    kfd_ioctl_dbg_trap_args query{};
    query.pid = enable.pid;
    query.op = KFD_IOC_DBG_TRAP_QUERY_DEBUG_EVENT;
    query.query_debug_event.exception_mask = kException;
    ASSERT_EQ(driver_->ioctl(AMDKFD_IOC_DBG_TRAP, &query), 0);
    EXPECT_EQ(query.query_debug_event.exception_mask, kException);
  }

  rocjitsu::config::LoadedConfig loaded_;
  std::unique_ptr<simdojo::SimulationEngine> engine_;
  rocjitsu::SoC *soc_ = nullptr;
  rocjitsu::SimulatedKfd *driver_ = nullptr;
  int kfd_fd_ = -1;
  std::vector<int> debug_fds_;
};

// Same driver surface, brought up on a part whose CWSR layout is not modelled.
// Deriving does not inherit KfdIoctlTest's cases: TEST_F registers against the
// fixture it names, so only the cases written against this one run here.
class KfdIoctlRdna3Test : public KfdIoctlTest {
protected:
  void SetUp() override { SetUpWithConfig(RDNA3_CONFIG_PATH); }
};

class KfdIoctlCdna5Test : public KfdIoctlTest {
protected:
  void SetUp() override { SetUpWithConfig(CDNA5_CONFIG_PATH); }
  void expect_failed_runtime_exception(bool reject_overlapping_debug_notification,
                                       bool unmap_status_on_interrupt = false);
};

} // namespace rocjitsu::kfd_test
