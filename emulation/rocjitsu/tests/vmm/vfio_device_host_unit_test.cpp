// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#include "rocjitsu/vm/amdgpu/gfx12/page_table.h"
#include "rocjitsu/vm/amdgpu/gfx9/page_table.h"
#include "scoped_temp.h"
#include "vfio_host_test_client.h"

#include "rocjitsu/vm/amdgpu/device_cache_coherence.h"
#include "rocjitsu/vm/amdgpu/gpu_memory.h"
#include "rocjitsu/vm/amdgpu/gpu_vm.h"
#include "rocjitsu/vm/amdgpu/l2_cache.h"
#include "rocjitsu/vm/amdgpu/pci/gpu_pci_device_spec.h"
#include "rocjitsu/vm/amdgpu/pci/physical_memory_access.h"
#include "rocjitsu/vm/amdgpu/pci/scratch_pci_device.h"
#include "rocjitsu/vm/amdgpu/sdma_packet_processor.h"
#include "rocjitsu/vm/peer_memory_fabric.h"
#include "rocjitsu/vm/soc.h"
#include "rocjitsu/vmm/vfu/vfio_device_host.h"
#include "rocjitsu/vmm/vfu/vfio_target_grants.h"
#include "simdojo/sim/simulation.h"
#include "simdojo/sim/topology.h"
#include "util/diagnostic.h"

#include <gtest/gtest.h>

// libvfio-user's headers pull in <stdint.h>, <sys/uio.h> and others before
// opening their own linkage block, so those are included first here, outside the
// wrapper, rather than being dragged into C linkage by it. The C++ spelling is
// used where there is one; the rest are POSIX interfaces with no C++ header.
//
// The wrapper is then only around libvfio-user's own declarations. v0.8 guards
// them itself, which makes this nest harmlessly, but releases before it do not,
// and a consumer building against one of those otherwise has to work around the
// name mangling from outside the project.
#include <cstdint>
#include <sys/queue.h>
#include <sys/uio.h>
#include <syslog.h>
#include <unistd.h>

extern "C" {
#include <libvfio-user.h>
}
#include <fcntl.h>
#include <poll.h>
#include <sys/eventfd.h>
#include <sys/mman.h>
#include <sys/stat.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <cerrno>
#include <chrono>
#include <cstring>
#include <format>
#include <future>
#include <limits>
#include <memory>
#include <optional>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace {

using rocjitsu::test::initialize_runtime_directory;

enum class RunCtxFaultState { Idle, Armed, Fired };
std::atomic<RunCtxFaultState> run_ctx_fault_state = RunCtxFaultState::Idle;

rocjitsu::test::ScopedTempDirectory make_runtime_directory(const char *prefix) {
  rocjitsu::test::ScopedTempDirectory directory;
  if (const auto initialized = initialize_runtime_directory(directory, prefix); !initialized) {
    ADD_FAILURE() << initialized.message();
  }
  return directory;
}

} // namespace

extern "C" int __real_vfu_run_ctx(vfu_ctx_t *ctx);
extern "C" int __wrap_vfu_run_ctx(vfu_ctx_t *ctx) {
  // Answer the request before reporting a transport failure. This leaves the
  // client usable while bypassing libvfio-user's lost-connection reset callback.
  const bool armed = run_ctx_fault_state.load() == RunCtxFaultState::Armed;
  const int result = __real_vfu_run_ctx(ctx);
  if (armed && result > 0) {
    run_ctx_fault_state.store(RunCtxFaultState::Fired);
    errno = ENOTCONN;
    return -1;
  }
  return result;
}

namespace {

class ScopedFd {
public:
  explicit ScopedFd(int fd = -1) : fd_(fd) {}
  ~ScopedFd() { reset(); }

  ScopedFd(const ScopedFd &) = delete;
  ScopedFd &operator=(const ScopedFd &) = delete;

  [[nodiscard]] int get() const { return fd_; }
  void reset(int fd = -1) {
    if (fd_ >= 0) {
      ::close(fd_);
    }
    fd_ = fd;
  }

private:
  int fd_;
};

constexpr simdojo::PciId kTestId = {.vendor = 0x1002,
                                    .device = 0x1250,
                                    .subsys_vendor = 0x1002,
                                    .subsys = 0x4321,
                                    .cls = 0x12,
                                    .subcls = 0x00,
                                    .prog_if = 0x00,
                                    .revision = 0x5a};

// Replies precede the serving loop's quiesce and BAR-publication epilogue.
// A subsequent nonquiescing request fences that epilogue before direct access.
bool finish_protocol_request(rocjitsu::test::VfioUserClient &client) {
  uint32_t regions = 0;
  uint32_t irqs = 0;
  return client.device_info(regions, irqs);
}

bool program_peer_bar0(rocjitsu::test::VfioUserClient &owner, uint64_t base,
                       bool is_64bit = false) {
  const auto low = std::bit_cast<std::array<std::byte, 4>>(static_cast<uint32_t>(base) |
                                                           (is_64bit ? uint32_t{4} : uint32_t{0}));
  const auto high = std::bit_cast<std::array<std::byte, 4>>(static_cast<uint32_t>(base >> 32));
  const auto enable = std::bit_cast<std::array<std::byte, 2>>(uint16_t{2});
  if (!owner.region_write(VFU_PCI_DEV_CFG_REGION_IDX, 0x10, low) ||
      (is_64bit && !owner.region_write(VFU_PCI_DEV_CFG_REGION_IDX, 0x14, high)) ||
      !owner.region_write(VFU_PCI_DEV_CFG_REGION_IDX, 0x04, enable)) {
    return false;
  }
  std::array<std::byte, 4> observed{};
  return owner.region_read(VFU_PCI_DEV_CFG_REGION_IDX, 0x10, observed) &&
         (std::to_integer<uint32_t>(observed[0]) & 0xf) == (is_64bit ? uint32_t{4} : uint32_t{0}) &&
         finish_protocol_request(owner);
}

class ServedDevice {
public:
  [[nodiscard]] testing::AssertionResult start() {
    if (const auto result = initialize_runtime_directory(runtime_, "rj-v-"); !result) {
      return result;
    }
    socket_path_ = runtime_.path() + "/v.sock";
    host_.emplace(socket_path_, device_);
    if (!host_->build()) {
      return testing::AssertionFailure() << "Failed to serve " << socket_path_;
    }
    serving_ = std::jthread([this](std::stop_token stop) { (void)host_->run(stop); });
    return testing::AssertionSuccess();
  }

  [[nodiscard]] bool attach(rocjitsu::test::VfioUserClient &client) {
    return client.connect(socket_path_);
  }

  rocjitsu::ScratchPciDevice &device() { return device_; }

  rocjitsu::VfioDeviceHost &host() { return *host_; }

  /// @brief Join the thread before directly observing component state.
  void stop_serving() {
    serving_.request_stop();
    if (serving_.joinable()) {
      serving_.join();
    }
  }

private:
  rocjitsu::test::ScopedTempDirectory runtime_;
  std::string socket_path_;
  rocjitsu::ScratchPciDevice device_{"test-device", kTestId, nullptr};
  // Destroy in this order: join the serving thread, tear down the host, remove its directory.
  std::optional<rocjitsu::VfioDeviceHost> host_;
  std::jthread serving_;
};

/// A mappable BAR whose callback would fail on the second chunk of an
/// 11-byte transfer. Target DMA must use its sealed backing instead.
class MappedBarTestDevice final : public simdojo::PciDevice {
public:
  static constexpr uint64_t kBarSize = 0x4000;
  static constexpr uint64_t kLateFailureOffset = 0x12b;

  explicit MappedBarTestDevice(bool with_msix = false, uint64_t fd_offset = 0,
                               bool is_64bit = false, simdojo::PcieSpec pcie = {})
      : simdojo::PciDevice("mapped-owner", kTestId),
        backing_(::memfd_create("rj-target-map-test", MFD_CLOEXEC | MFD_ALLOW_SEALING)),
        with_msix_(with_msix), fd_offset_(fd_offset), is_64bit_(is_64bit), pcie_(pcie) {
    struct stat backing_stat = {};
    usable_ = backing_.get() >= 0 &&
              fd_offset_ <= static_cast<uint64_t>(std::numeric_limits<off_t>::max()) - kBarSize &&
              ::ftruncate(backing_.get(), static_cast<off_t>(kBarSize + fd_offset_)) == 0 &&
              ::fstat(backing_.get(), &backing_stat) == 0;
    // Duplicate descriptors share the inode. Publish it before either server reads bars().
    backing_id_ = backing_stat.st_ino;
  }

  [[nodiscard]] bool usable() const { return usable_; }
  [[nodiscard]] int fd() const { return backing_.get(); }
  [[nodiscard]] uint64_t backing_id() const { return backing_id_; }
  [[nodiscard]] unsigned bar_calls() const { return bar_calls_.load(); }
  [[nodiscard]] simdojo::PcieSpec pcie() const override { return pcie_; }

  [[nodiscard]] bool seal() const {
    return usable_ &&
           ::fcntl(backing_.get(), F_ADD_SEALS, F_SEAL_SHRINK | F_SEAL_GROW | F_SEAL_SEAL) == 0;
  }

  [[nodiscard]] std::vector<simdojo::BarSpec> bars() const override {
    simdojo::BarSpec bar;
    bar.index = 0;
    bar.size = kBarSize;
    bar.mem = true;
    bar.is_64bit = is_64bit_;
    bar.backing_fd = backing_.get();
    bar.fd_offset = fd_offset_;
    bar.backing_id = backing_id_;
    bar.mmap_areas.push_back({.offset = 0, .length = kBarSize});
    return {bar};
  }

  [[nodiscard]] simdojo::InterruptSpec interrupts() const override {
    return with_msix_ ? simdojo::InterruptSpec{.kind = simdojo::InterruptKind::MsiX,
                                               .vectors = 1,
                                               .table_bar = 0,
                                               .table_offset = 0x2000,
                                               .pending_offset = 0x3000}
                      : simdojo::InterruptSpec{};
  }

  [[nodiscard]] int64_t bar_access(int bar, std::span<std::byte> bytes, uint64_t offset,
                                   bool write) override {
    ++bar_calls_;
    if (bar != 0 || offset >= kLateFailureOffset || offset > kBarSize ||
        bytes.size() > kBarSize - offset) {
      return -1;
    }
    return write ? ::pwrite(backing_.get(), bytes.data(), bytes.size(), fd_offset_ + offset)
                 : ::pread(backing_.get(), bytes.data(), bytes.size(), fd_offset_ + offset);
  }

  void dma_map(const simdojo::DmaRegion &) override {}
  void dma_unmap(const simdojo::DmaRegion &) override {}
  util::Result reset(simdojo::ResetKind, util::DiagnosticEmitter = {}) override {
    return util::Result::success();
  }

private:
  ScopedFd backing_;
  bool with_msix_ = false;
  uint64_t fd_offset_ = 0;
  bool is_64bit_ = false;
  simdojo::PcieSpec pcie_;
  uint64_t backing_id_ = 0;
  bool usable_ = false;
  std::atomic<unsigned> bar_calls_{0};
};

// The topology owns the routes and their ports for the lifetime of the hosts.
rocjitsu::PeerMemoryFabric &wire_grant_fabric(simdojo::Topology &topology,
                                              std::unique_ptr<rocjitsu::PeerMemoryFabric> fabric) {
  auto &endpoint = *fabric;
  topology.set_root(std::move(fabric));
  endpoint.wire(topology, simdojo::ExecMode::FUNCTIONAL);
  return endpoint;
}

rocjitsu::PeerMemoryFabric &
wire_grant_routes(simdojo::Topology &topology,
                  std::vector<rocjitsu::config::SystemPeerRoute> routes) {
  return wire_grant_fabric(topology, rocjitsu::PeerMemoryFabric::create(std::move(routes)));
}

class ScopedPrimaryEngine {
public:
  explicit ScopedPrimaryEngine(simdojo::SimulationEngine &engine) : engine_(engine) {
    engine_.register_as_primary();
  }
  ~ScopedPrimaryEngine() {
    engine_.primary_release();
    engine_.shutdown();
  }
  ScopedPrimaryEngine(const ScopedPrimaryEngine &) = delete;
  ScopedPrimaryEngine &operator=(const ScopedPrimaryEngine &) = delete;

private:
  simdojo::SimulationEngine &engine_;
};

class MappedGrantPair {
public:
  struct Config {
    bool seal_owner = true;
    uint32_t requester_gpu_id = 101;
    uint32_t owner_gpu_id = 202;
    bool owner_msix = false;
    uint64_t owner_fd_offset = 0;
    bool owner_64bit = false;
    simdojo::PcieSpec owner_pcie{};
    rocjitsu::PeerMemoryFabric *fabric = nullptr;
  };

  MappedGrantPair() : MappedGrantPair(Config{}) {}
  explicit MappedGrantPair(const Config &config)
      : runtime_(make_runtime_directory("rj-v-")), requester_("requester", kTestId, nullptr),
        owner_(config.owner_msix, config.owner_fd_offset, config.owner_64bit, config.owner_pcie),
        requester_host_(runtime_.path() + "/requester.sock", requester_),
        owner_host_(runtime_.path() + "/owner.sock", owner_) {
    if (runtime_.path().empty() || !owner_.usable() || (config.seal_owner && !owner_.seal())) {
      return;
    }
    auto &fabric = config.fabric ? *config.fabric
                                 : wire_grant_routes(topology_, {{"requester",
                                                                  "owner",
                                                                  config.requester_gpu_id,
                                                                  config.owner_gpu_id,
                                                                  {"requester", "owner"}}});
    built_ = requester_host_.enable_target_grants(grants_, 0, config.requester_gpu_id, fabric) &&
             owner_host_.enable_target_grants(grants_, 1, config.owner_gpu_id, fabric) &&
             requester_host_.build() && owner_host_.build();
    if (built_) {
      requester_thread_ =
          std::jthread([this](std::stop_token stop) { (void)requester_host_.run(stop); });
      owner_thread_ = std::jthread([this](std::stop_token stop) { (void)owner_host_.run(stop); });
    }
  }

  ~MappedGrantPair() {
    stop_serving();
    requester_host_.detach();
    owner_host_.detach();
  }

  void stop_serving() {
    requester_thread_.request_stop();
    owner_thread_.request_stop();
    if (requester_thread_.joinable()) {
      requester_thread_.join();
    }
    if (owner_thread_.joinable()) {
      owner_thread_.join();
    }
  }

  [[nodiscard]] bool built() const { return built_; }

  [[nodiscard]] bool attach(rocjitsu::test::VfioUserClient &requester,
                            rocjitsu::test::VfioUserClient &owner) const {
    return requester.connect(runtime_.path() + "/requester.sock") &&
           owner.connect(runtime_.path() + "/owner.sock") &&
           program_peer_bar0(owner, 0x30000000, owner_.bars().front().is_64bit);
  }

  MappedBarTestDevice &owner() { return owner_; }
  rocjitsu::VfioDeviceHost &requester_host() { return requester_host_; }
  rocjitsu::VfioDeviceHost &owner_host() { return owner_host_; }
  rocjitsu::VfioTargetGrants &grants() { return grants_; }
  [[nodiscard]] std::string requester_socket() const { return runtime_.path() + "/requester.sock"; }
  [[nodiscard]] std::string owner_socket() const { return runtime_.path() + "/owner.sock"; }

private:
  rocjitsu::test::ScopedTempDirectory runtime_;
  rocjitsu::ScratchPciDevice requester_;
  MappedBarTestDevice owner_;
  simdojo::Topology topology_;
  rocjitsu::VfioTargetGrants grants_{2};
  rocjitsu::VfioDeviceHost requester_host_;
  rocjitsu::VfioDeviceHost owner_host_;
  std::jthread requester_thread_;
  std::jthread owner_thread_;
  bool built_ = false;
};

class MappedGrantTrio {
public:
  MappedGrantTrio()
      : runtime_(make_runtime_directory("rj-v-")), requester_a_("requester-a", kTestId, nullptr),
        requester_b_("requester-b", kTestId, nullptr), owner_(),
        requester_a_host_(runtime_.path() + "/requester-a.sock", requester_a_),
        requester_b_host_(runtime_.path() + "/requester-b.sock", requester_b_),
        owner_host_(runtime_.path() + "/owner.sock", owner_) {
    if (runtime_.path().empty() || !owner_.usable() || !owner_.seal()) {
      return;
    }
    auto &fabric = wire_grant_routes(
        topology_, {{"requester-a", "owner", 100, 102, {"requester-a", "owner"}},
                    {"requester-b", "owner", 101, 102, {"requester-b", "owner"}}});
    built_ = requester_a_host_.enable_target_grants(grants_, 0, 100, fabric) &&
             requester_b_host_.enable_target_grants(grants_, 1, 101, fabric) &&
             owner_host_.enable_target_grants(grants_, 2, 102, fabric) &&
             requester_a_host_.build() && requester_b_host_.build() && owner_host_.build();
    if (built_) {
      requester_a_thread_ =
          std::jthread([this](std::stop_token stop) { (void)requester_a_host_.run(stop); });
      requester_b_thread_ =
          std::jthread([this](std::stop_token stop) { (void)requester_b_host_.run(stop); });
      owner_thread_ = std::jthread([this](std::stop_token stop) { (void)owner_host_.run(stop); });
    }
  }

  ~MappedGrantTrio() {
    requester_a_thread_.request_stop();
    requester_b_thread_.request_stop();
    owner_thread_.request_stop();
    if (requester_a_thread_.joinable()) {
      requester_a_thread_.join();
    }
    if (requester_b_thread_.joinable()) {
      requester_b_thread_.join();
    }
    if (owner_thread_.joinable()) {
      owner_thread_.join();
    }
    requester_a_host_.detach();
    requester_b_host_.detach();
    owner_host_.detach();
  }

  [[nodiscard]] bool built() const { return built_; }

  [[nodiscard]] bool attach(rocjitsu::test::VfioUserClient &requester_a,
                            rocjitsu::test::VfioUserClient &requester_b,
                            rocjitsu::test::VfioUserClient &owner) const {
    return requester_a.connect(runtime_.path() + "/requester-a.sock") &&
           requester_b.connect(runtime_.path() + "/requester-b.sock") &&
           owner.connect(runtime_.path() + "/owner.sock") && program_peer_bar0(owner, 0x34000000);
  }

  rocjitsu::VfioDeviceHost &requester_a_host() { return requester_a_host_; }
  rocjitsu::VfioDeviceHost &requester_b_host() { return requester_b_host_; }
  rocjitsu::VfioTargetGrants &grants() { return grants_; }

private:
  rocjitsu::test::ScopedTempDirectory runtime_;
  rocjitsu::ScratchPciDevice requester_a_;
  rocjitsu::ScratchPciDevice requester_b_;
  MappedBarTestDevice owner_;
  simdojo::Topology topology_;
  rocjitsu::VfioTargetGrants grants_{3};
  rocjitsu::VfioDeviceHost requester_a_host_;
  rocjitsu::VfioDeviceHost requester_b_host_;
  rocjitsu::VfioDeviceHost owner_host_;
  std::jthread requester_a_thread_;
  std::jthread requester_b_thread_;
  std::jthread owner_thread_;
  bool built_ = false;
};

class HostPciMemory : public rocjitsu::PciMemoryAccess {
public:
  explicit HostPciMemory(rocjitsu::VfioDeviceHost &host) : host_(host) {}

  [[nodiscard]] std::shared_ptr<simdojo::PciTransportSession>
  capture_transport_session() const override {
    return host_.target_session_snapshot();
  }
  [[nodiscard]] bool read_vram(uint64_t offset, std::span<std::byte> bytes) override {
    if (offset > local_.size() || bytes.size() > local_.size() - offset) {
      return false;
    }
    std::copy_n(local_.begin() + offset, bytes.size(), bytes.begin());
    return true;
  }
  [[nodiscard]] bool write_vram(uint64_t offset, std::span<const std::byte> bytes) override {
    if (offset > local_.size() || bytes.size() > local_.size() - offset) {
      return false;
    }
    std::copy(bytes.begin(), bytes.end(), local_.begin() + offset);
    return true;
  }
  [[nodiscard]] rocjitsu::amdgpu::AtomicLoadResult atomic_load_vram(uint64_t, uint32_t) override {
    return {};
  }
  [[nodiscard]] rocjitsu::amdgpu::VmAccessOutcome atomic_store_vram(uint64_t, uint32_t,
                                                                    uint64_t) override {
    return rocjitsu::amdgpu::VmAccessOutcome::Faulted;
  }
  [[nodiscard]] rocjitsu::amdgpu::AtomicCompareExchangeResult
  compare_exchange_vram(uint64_t, uint32_t, uint64_t, uint64_t) override {
    return {};
  }
  [[nodiscard]] bool read_register(uint64_t, uint32_t &) override { return false; }
  [[nodiscard]] bool write_register(uint64_t, uint32_t) override { return false; }
  [[nodiscard]] bool deliver_interrupt(const rocjitsu::InterruptEntry &) override { return false; }

  std::array<std::byte, 4096> local_{};

private:
  rocjitsu::VfioDeviceHost &host_;
};

// Read the same BAR-relative backing that the requester mutates via its grant.
class OwnerCache : public HostPciMemory {
public:
  OwnerCache(MappedGrantPair &pair, uint64_t fd_offset,
             std::shared_ptr<rocjitsu::amdgpu::DeviceCacheCoherence> domain)
      : HostPciMemory(pair.owner_host()), fd_(pair.owner().fd()), fd_offset_(fd_offset),
        domain_(std::move(domain)), l2_("owner-l2", domain_) {}

  bool initialize(rocjitsu::amdgpu::GfxVmConfig config = rocjitsu::amdgpu::kGc121PageTable) {
    vm_.configure_page_tables(config);
    constexpr uint64_t root = 0x3000;
    // A local RW leaf at the root maps VA zero to BAR offset zero.
    const uint64_t pte = config == rocjitsu::amdgpu::kGc9PageTable
                             ? (uint64_t{1} << 54) | (uint64_t{1} << 57) | 0x61
                             : (uint64_t{1} << 63) | (uint64_t{2} << 54) | 0x61;
    if (::pwrite(fd_, &pte, sizeof(pte), fd_offset_ + root) != sizeof(pte)) {
      return false;
    }
    auto physical = std::make_shared<rocjitsu::PciPhysicalMemoryAccess>(*this);
    access_ = vm_.snapshot(vm_.register_gfx_address_space(7, root | 1, std::move(physical)));
    l2_.set_gpu_vm(&vm_);
    l2_.set_legacy_maintenance_memory(&legacy_backing_);
    l2_.set_legacy_maintenance_vm(&vm_);
    return access_.has_value();
  }

  void expect_value(uint64_t offset, uint64_t expected) {
    std::array<uint8_t, sizeof(expected)> bytes{};
    const auto lease = domain_->acquire_local_cache_access();
    ASSERT_EQ(
        l2_.read_translated_local(*access_, offset, bytes, rocjitsu::amdgpu::Mtype::RW, lease),
        rocjitsu::amdgpu::VmAccessOutcome::Complete);
    EXPECT_EQ(std::bit_cast<uint64_t>(bytes), expected);
  }

  uint64_t backing_reads() const { return l2_.backing_read_transactions(); }

  bool supports_translated_local_cache() const override { return true; }
  bool read_vram(uint64_t offset, std::span<std::byte> bytes) override {
    return ::pread(fd_, bytes.data(), bytes.size(), fd_offset_ + offset) ==
           static_cast<ssize_t>(bytes.size());
  }

private:
  int fd_;
  uint64_t fd_offset_;
  std::shared_ptr<rocjitsu::amdgpu::DeviceCacheCoherence> domain_;
  rocjitsu::amdgpu::GpuVm vm_;
  rocjitsu::amdgpu::GpuMemory legacy_backing_{"owner-cache-maintenance"};
  rocjitsu::amdgpu::L2Cache l2_;
  std::optional<rocjitsu::amdgpu::GpuVmAccess> access_;
};

TEST(VfioQuiesceWake, SignalsOnlyWhileAHostIsWaitingForPermits) {
  rocjitsu::VfioQuiesceWake wake;
  ASSERT_GE(wake.fd(), 0);
  pollfd fd{.fd = wake.fd(), .events = POLLIN, .revents = 0};
  wake.notify_if_waiting();
  EXPECT_EQ(::poll(&fd, 1, 0), 0);
  wake.set_waiting(true);
  wake.notify_if_waiting();
  ASSERT_EQ(::poll(&fd, 1, 0), 1);
  uint64_t completions = 0;
  ASSERT_EQ(::read(wake.fd(), &completions, sizeof(completions)), sizeof(completions));
  EXPECT_EQ(completions, 1u);
  wake.set_waiting(false);
  wake.notify_if_waiting();
  EXPECT_EQ(::poll(&fd, 1, 0), 0);
}

TEST(VfioDeviceHost, AnnouncesAWindowTheClientSharesMappably) {
  ServedDevice served;
  ASSERT_TRUE(served.start());
  rocjitsu::test::VfioUserClient client;
  ASSERT_TRUE(served.attach(client));

  constexpr uint64_t kWindowSize = 0x2000;
  const int backing = ::memfd_create("rj-vfu-test-window", 0);
  ASSERT_GE(backing, 0);
  ASSERT_EQ(::ftruncate(backing, kWindowSize), 0);

  ASSERT_TRUE(client.dma_map(0x100000, kWindowSize, backing, 0));
  EXPECT_EQ(served.device().mapped_regions(), 1u);

  ASSERT_TRUE(client.dma_unmap(0x100000, kWindowSize));
  EXPECT_EQ(served.device().mapped_regions(), 0u);
  ::close(backing);
}

TEST(VfioDeviceHost, PerformsTypedAtomicAccessOnlyOnLiveMappedGuestMemory) {
  ServedDevice served;
  ASSERT_TRUE(served.start());

  constexpr uint64_t kGuestAddress = 0x180000;
  constexpr uint64_t kWindowSize = 0x1000;
  EXPECT_EQ(served.host().atomic_load(kGuestAddress, sizeof(uint64_t)).outcome,
            simdojo::DmaAccessOutcome::Unavailable);
  EXPECT_EQ(served.host().atomic_store(kGuestAddress + 1, sizeof(uint64_t), 1),
            simdojo::DmaAccessOutcome::Malformed);

  rocjitsu::test::VfioUserClient client;
  ASSERT_TRUE(served.attach(client));
  const int backing = ::memfd_create("rj-vfu-test-atomic-window", 0);
  ASSERT_GE(backing, 0);
  ASSERT_EQ(::ftruncate(backing, kWindowSize), 0);
  void *mapping = ::mmap(nullptr, kWindowSize, PROT_READ | PROT_WRITE, MAP_SHARED, backing, 0);
  ASSERT_NE(mapping, MAP_FAILED);
  auto *value = static_cast<uint64_t *>(mapping);
  std::atomic_ref<uint64_t>(*value).store(7, std::memory_order_release);
  ASSERT_TRUE(client.dma_map(kGuestAddress, kWindowSize, backing, 0));

  const simdojo::DmaAtomicLoadResult loaded =
      served.host().atomic_load(kGuestAddress, sizeof(uint64_t));
  EXPECT_EQ(loaded.outcome, simdojo::DmaAccessOutcome::Complete);
  EXPECT_EQ(loaded.value, 7u);
  const simdojo::DmaAtomicLoadResult loaded16 =
      served.host().atomic_load(kGuestAddress, sizeof(uint16_t));
  EXPECT_EQ(loaded16.outcome, simdojo::DmaAccessOutcome::Complete);
  EXPECT_EQ(loaded16.value, 7u);
  EXPECT_EQ(served.host().atomic_store(kGuestAddress, sizeof(uint64_t), 11),
            simdojo::DmaAccessOutcome::Complete);
  EXPECT_EQ(std::atomic_ref<uint64_t>(*value).load(std::memory_order_acquire), 11u);

  const simdojo::DmaAtomicCompareExchangeResult exchanged =
      served.host().compare_exchange(kGuestAddress, sizeof(uint64_t), 11, 13);
  EXPECT_EQ(exchanged.outcome, simdojo::DmaAccessOutcome::Complete);
  EXPECT_EQ(exchanged.observed, 11u);
  EXPECT_TRUE(exchanged.exchanged);
  EXPECT_EQ(std::atomic_ref<uint64_t>(*value).load(std::memory_order_acquire), 13u);

  const simdojo::DmaAtomicCompareExchangeResult mismatch =
      served.host().compare_exchange(kGuestAddress, sizeof(uint64_t), 11, 17);
  EXPECT_EQ(mismatch.outcome, simdojo::DmaAccessOutcome::Complete);
  EXPECT_EQ(mismatch.observed, 13u);
  EXPECT_FALSE(mismatch.exchanged);
  EXPECT_EQ(served.host().atomic_load(kGuestAddress + kWindowSize, sizeof(uint64_t)).outcome,
            simdojo::DmaAccessOutcome::Faulted);

  ASSERT_TRUE(client.dma_unmap(kGuestAddress, kWindowSize));
  ASSERT_EQ(::munmap(mapping, kWindowSize), 0);
  ::close(backing);
}

TEST(VfioDeviceHost, MappedDmaWritePreservesSuccessfulGuestCompareExchange) {
  using namespace std::chrono_literals;
  ServedDevice served;
  ASSERT_TRUE(served.start());
  rocjitsu::test::VfioUserClient client;
  ASSERT_TRUE(served.attach(client));

  constexpr uint64_t kGuestAddress = 0x180000;
  constexpr std::size_t kWindowSize = 0x1000;
  ScopedFd backing(::memfd_create("rj-vfu-guest-exchange", MFD_CLOEXEC));
  ASSERT_GE(backing.get(), 0);
  ASSERT_EQ(::ftruncate(backing.get(), kWindowSize), 0);
  ASSERT_TRUE(client.dma_map(kGuestAddress, kWindowSize, backing.get(), 0));
  void *address =
      ::mmap(nullptr, kWindowSize, PROT_READ | PROT_WRITE, MAP_SHARED, backing.get(), 0);
  ASSERT_NE(address, MAP_FAILED);
  const auto unmap = [](void *memory) { (void)::munmap(memory, kWindowSize); };
  std::unique_ptr<void, decltype(unmap)> mapping(address, unmap);

  // The DMA spans two cache lines. If the copy stores its first word twice,
  // a guest exchange through the other mapping can land between the stores.
  constexpr std::size_t kOffset = 64 - sizeof(uint32_t);
  const std::atomic_ref<uint32_t> word(
      static_cast<uint32_t *>(mapping.get())[kOffset / sizeof(uint32_t)]);
  std::atomic<uint32_t> exchanged{0};
  std::jthread guest([&](std::stop_token stop) {
    for (uint32_t round = 1; !stop.stop_requested(); ++round) {
      uint32_t expected = 2 * round;
      unsigned attempts = 0;
      while (!word.compare_exchange_strong(expected, 2 * round + 1)) {
        if (stop.stop_requested()) {
          return;
        }
        if (++attempts % 64 == 0) {
          std::this_thread::yield();
        }
        expected = 2 * round;
      }
      exchanged.store(round);
    }
  });

  // Each even value can only come from its own DMA. Check the guest's odd
  // replacement after both operations have finished, before writing again.
  const auto deadline = std::chrono::steady_clock::now() + 5s;
  uint32_t rounds = 0;
  while (rounds < 100'000 && std::chrono::steady_clock::now() < deadline) {
    ++rounds;
    const std::array<uint32_t, 2> payload{2 * rounds, 0x3333cccc};
    ASSERT_TRUE(served.host().write(kGuestAddress + kOffset, std::as_bytes(std::span(payload))));
    while (exchanged.load() != rounds) {
      ASSERT_TRUE(std::chrono::steady_clock::now() < deadline + 1s)
          << "Guest did not see DMA write " << rounds;
      std::this_thread::yield();
    }
    ASSERT_EQ(word.load(), 2 * rounds + 1) << "DMA undid guest exchange " << rounds;
  }
  RecordProperty("rounds", std::to_string(rounds));
  EXPECT_GE(rounds, 16u);
}

// The transport serves only windows it can map. One shared without a descriptor
// is accepted at the protocol level -- there is no way to refuse a single window
// -- and then withheld from the device, so the device never holds a window whose
// every access would fail.
TEST(VfioDeviceHost, WithholdsAWindowSharedWithoutADescriptor) {
  ServedDevice served;
  ASSERT_TRUE(served.start());
  rocjitsu::test::VfioUserClient client;
  ASSERT_TRUE(served.attach(client));

  ASSERT_TRUE(client.dma_map(0x200000, 0x1000, -1, 0));

  EXPECT_EQ(served.device().mapped_regions(), 0u)
      << "the device must not be told about a window it could never read";
}

TEST(VfioTargetGrants, StandardDescriptorlessMapResolvesOwnerFromPciBar) {
  MappedGrantPair pair;
  ASSERT_TRUE(pair.built());
  rocjitsu::test::VfioUserClient requester;
  rocjitsu::test::VfioUserClient owner;
  ASSERT_TRUE(requester.connect(pair.requester_socket()));
  ASSERT_TRUE(owner.connect(pair.owner_socket()));

  EXPECT_TRUE(pair.requester_host().can_route_peer(202));
  EXPECT_FALSE(pair.requester_host().can_route_peer(101));
  constexpr uint32_t kBarBase = 0x30000000;
  ASSERT_TRUE(program_peer_bar0(owner, kBarBase));

  constexpr uint64_t kOwnerOffset = 0x1000;
  constexpr uint64_t kIova = kBarBase + kOwnerOffset;
  constexpr std::array<std::byte, 4> kInitial{std::byte{0x12}, std::byte{0x34}, std::byte{0x56},
                                              std::byte{0x78}};
  constexpr std::array<std::byte, 4> kReplacement{std::byte{0x87}, std::byte{0x65}, std::byte{0x43},
                                                  std::byte{0x21}};
  ASSERT_EQ(::pwrite(pair.owner().fd(), kInitial.data(), kInitial.size(), kOwnerOffset), 4);
  ASSERT_TRUE(requester.dma_map(kIova, 0x1000, -1, 0));
  ASSERT_TRUE(finish_protocol_request(requester));

  std::array<std::byte, 4> read{};
  ASSERT_EQ(pair.requester_host().read_outcome(kIova, read), simdojo::DmaAccessOutcome::Complete);
  EXPECT_EQ(read, kInitial);
  ASSERT_EQ(pair.requester_host().write_outcome(kIova, kReplacement),
            simdojo::DmaAccessOutcome::Complete);
  ASSERT_EQ(::pread(pair.owner().fd(), read.data(), read.size(), kOwnerOffset), 4);
  EXPECT_EQ(read, kReplacement);
  ASSERT_TRUE(requester.dma_unmap(kIova, 0x1000));
  ASSERT_TRUE(finish_protocol_request(requester));
  EXPECT_NE(pair.requester_host().read_outcome(kIova, read), simdojo::DmaAccessOutcome::Complete);
}

TEST(VfioTargetGrants, StandardMapResolves64BitPeerBarAbove4GiB) {
  MappedGrantPair pair({.owner_64bit = true});
  ASSERT_TRUE(pair.built());
  rocjitsu::test::VfioUserClient requester;
  rocjitsu::test::VfioUserClient owner;
  ASSERT_TRUE(requester.connect(pair.requester_socket()));
  ASSERT_TRUE(owner.connect(pair.owner_socket()));

  constexpr uint64_t kBarBase = 0xc080000000;
  constexpr uint64_t kOwnerOffset = 0x1000;
  constexpr uint64_t kIova = kBarBase + kOwnerOffset;
  const auto low = std::bit_cast<std::array<std::byte, 4>>(uint32_t{0x8000000c});
  const auto high = std::bit_cast<std::array<std::byte, 4>>(uint32_t{0xc0});
  const auto enable = std::bit_cast<std::array<std::byte, 2>>(uint16_t{0x0002});
  ASSERT_TRUE(owner.region_write(VFU_PCI_DEV_CFG_REGION_IDX, 0x10, low));
  ASSERT_TRUE(owner.region_write(VFU_PCI_DEV_CFG_REGION_IDX, 0x14, high));
  ASSERT_TRUE(owner.region_write(VFU_PCI_DEV_CFG_REGION_IDX, 0x04, enable));
  std::array<std::byte, 4> actual_high{};
  ASSERT_TRUE(owner.region_read(VFU_PCI_DEV_CFG_REGION_IDX, 0x14, actual_high));
  EXPECT_EQ(actual_high, high);

  constexpr std::array<std::byte, 4> kInitial{std::byte{0x12}, std::byte{0x34}, std::byte{0x56},
                                              std::byte{0x78}};
  ASSERT_EQ(::pwrite(pair.owner().fd(), kInitial.data(), kInitial.size(), kOwnerOffset), 4);
  ASSERT_TRUE(requester.dma_map(kBarBase, MappedBarTestDevice::kBarSize, -1, 0));
  ASSERT_TRUE(finish_protocol_request(requester));
  std::array<std::byte, 4> read{};
  EXPECT_EQ(pair.requester_host().read_outcome(kIova, read), simdojo::DmaAccessOutcome::Complete);
  EXPECT_EQ(read, kInitial);
}

TEST(VfioTargetGrants, StandardMapWithMissingFabricRouteLeavesPeerWindowUnreachable) {
  // GPU 303 connects to both endpoints but cannot relay peer traffic.
  simdojo::Topology topology;
  auto &fabric =
      wire_grant_routes(topology, {{"requester", "other", 101, 303, {"requester", "other"}},
                                   {"other", "owner", 303, 202, {"other", "owner"}}});
  MappedGrantPair pair({.fabric = &fabric});
  ASSERT_TRUE(pair.built());
  rocjitsu::test::VfioUserClient requester;
  rocjitsu::test::VfioUserClient owner;
  ASSERT_TRUE(pair.attach(requester, owner));

  constexpr uint64_t kIova = 0x3000'0000;
  constexpr std::array<std::byte, 4> kOwnerBytes{std::byte{1}, std::byte{2}, std::byte{3},
                                                 std::byte{4}};
  ASSERT_EQ(::pwrite(pair.owner().fd(), kOwnerBytes.data(), kOwnerBytes.size(), 0), 4);
  // The VFIO-user DMA_MAP completes, but no peer backing is published.
  ASSERT_TRUE(requester.dma_map(kIova, 0x1000, -1, 0));
  ASSERT_TRUE(finish_protocol_request(requester));
  const auto session = pair.requester_host().target_session_snapshot();
  ASSERT_NE(session, nullptr);
  EXPECT_EQ(pair.grants().prepare_peer(0, session->generation(), kIova, 4, false).kind,
            rocjitsu::VfioTargetGrants::PeerKind::Rejected);
  EXPECT_EQ(pair.grants().prepare(0, session->generation(), kIova, 4, false).outcome,
            simdojo::DmaAccessOutcome::Faulted);
  std::array<std::byte, 4> bytes{std::byte{0xee}, std::byte{0xee}, std::byte{0xee},
                                 std::byte{0xee}};
  const auto unchanged = bytes;
  EXPECT_EQ(pair.requester_host().read_outcome(kIova, bytes), simdojo::DmaAccessOutcome::Faulted);
  EXPECT_EQ(bytes, unchanged);
  EXPECT_EQ(pair.requester_host().write_outcome(kIova, unchanged),
            simdojo::DmaAccessOutcome::Faulted);
  ASSERT_EQ(::pread(pair.owner().fd(), bytes.data(), bytes.size(), 0), 4);
  EXPECT_EQ(bytes, kOwnerBytes);

  ScopedFd ordinary(::memfd_create("rj-denied-peer-neighbor", 0));
  ASSERT_GE(ordinary.get(), 0);
  ASSERT_EQ(::ftruncate(ordinary.get(), 0x1000), 0);
  constexpr std::array<std::byte, 4> kOrdinaryBytes{std::byte{5}, std::byte{6}, std::byte{7},
                                                    std::byte{8}};
  ASSERT_EQ(::pwrite(ordinary.get(), kOrdinaryBytes.data(), kOrdinaryBytes.size(), 0xffc), 4);
  ASSERT_TRUE(requester.dma_map(kIova - 0x1000, 0x1000, ordinary.get(), 0));
  ASSERT_TRUE(finish_protocol_request(requester));
  std::array<std::byte, 8> mixed;
  mixed.fill(std::byte{0xee});
  const auto mixed_unchanged = mixed;
  EXPECT_EQ(pair.requester_host().read_outcome(kIova - 4, mixed),
            simdojo::DmaAccessOutcome::Faulted);
  EXPECT_EQ(mixed, mixed_unchanged);
  EXPECT_EQ(pair.requester_host().write_outcome(kIova - 4, mixed_unchanged),
            simdojo::DmaAccessOutcome::Faulted);
  ASSERT_EQ(::pread(ordinary.get(), bytes.data(), bytes.size(), 0xffc), 4);
  EXPECT_EQ(bytes, kOrdinaryBytes);
  ASSERT_EQ(::pread(pair.owner().fd(), bytes.data(), bytes.size(), 0), 4);
  EXPECT_EQ(bytes, kOwnerBytes);
  ASSERT_TRUE(requester.dma_unmap(kIova - 0x1000, 0x1000));
  ASSERT_TRUE(finish_protocol_request(requester));
  EXPECT_TRUE(requester.dma_unmap(kIova, 0x1000));
  EXPECT_EQ(pair.grants().prepare_peer(0, session->generation(), kIova, 4, false).kind,
            rocjitsu::VfioTargetGrants::PeerKind::Rejected);
}

TEST(VfioTargetGrants, BarReprogramAndOwnerResetRevokeStandardPeerMaps) {
  MappedGrantPair pair;
  ASSERT_TRUE(pair.built());
  rocjitsu::test::VfioUserClient requester;
  rocjitsu::test::VfioUserClient owner;
  ASSERT_TRUE(pair.attach(requester, owner));

  constexpr uint64_t kOffset = 0x1000;
  constexpr uint64_t kOldIova = 0x30000000 + kOffset;
  constexpr uint64_t kNewBase = 0x31000000;
  constexpr uint64_t kNewIova = kNewBase + kOffset;
  constexpr uint32_t kValue = 0x13579bdf;
  ASSERT_EQ(::pwrite(pair.owner().fd(), &kValue, sizeof(kValue), kOffset), sizeof(kValue));
  ASSERT_TRUE(requester.dma_map(kOldIova, 0x1000, -1, 0));
  ASSERT_TRUE(finish_protocol_request(requester));
  std::array<std::byte, 4> read{};
  EXPECT_EQ(pair.requester_host().read_outcome(kOldIova, read),
            simdojo::DmaAccessOutcome::Complete);

  ASSERT_TRUE(program_peer_bar0(owner, kNewBase));
  EXPECT_NE(pair.requester_host().read_outcome(kOldIova, read),
            simdojo::DmaAccessOutcome::Complete);
  ASSERT_TRUE(requester.dma_unmap(kOldIova, 0x1000));
  ASSERT_TRUE(finish_protocol_request(requester));
  ASSERT_TRUE(requester.dma_map(kNewIova, 0x1000, -1, 0));
  ASSERT_TRUE(finish_protocol_request(requester));
  EXPECT_EQ(pair.requester_host().read_outcome(kNewIova, read),
            simdojo::DmaAccessOutcome::Complete);
  uint32_t observed = 0;
  std::memcpy(&observed, read.data(), sizeof(observed));
  EXPECT_EQ(observed, kValue);

  ASSERT_TRUE(owner.device_reset());
  EXPECT_NE(pair.requester_host().read_outcome(kNewIova, read),
            simdojo::DmaAccessOutcome::Complete);
}

TEST(VfioTargetGrants, StandardPeerMapsValidateWholeMixedTransfer) {
  MappedGrantPair pair;
  ASSERT_TRUE(pair.built());
  rocjitsu::test::VfioUserClient requester;
  rocjitsu::test::VfioUserClient owner;
  ASSERT_TRUE(pair.attach(requester, owner));

  constexpr uint64_t kFirstIova = 0x30001000;
  constexpr uint64_t kSecondIova = 0x30002000;
  constexpr std::array<std::byte, 8> kValue{std::byte{1}, std::byte{2}, std::byte{3}, std::byte{4},
                                            std::byte{5}, std::byte{6}, std::byte{7}, std::byte{8}};
  ASSERT_EQ(::pwrite(pair.owner().fd(), kValue.data(), 4, 0x1ffc), 4);
  ASSERT_EQ(::pwrite(pair.owner().fd(), kValue.data() + 4, 4, 0x2000), 4);
  ASSERT_TRUE(requester.dma_map(kFirstIova, 0x1000, -1, 0));
  ASSERT_TRUE(finish_protocol_request(requester));
  ASSERT_TRUE(requester.dma_map(kSecondIova, 0x1000, -1, 0));
  ASSERT_TRUE(finish_protocol_request(requester));
  std::array<std::byte, 8> read{};
  EXPECT_EQ(pair.requester_host().read_outcome(kSecondIova - 4, read),
            simdojo::DmaAccessOutcome::Complete);
  EXPECT_EQ(read, kValue);

  ASSERT_TRUE(requester.dma_unmap(kSecondIova, 0x1000));
  ASSERT_TRUE(finish_protocol_request(requester));
  read.fill(std::byte{0xee});
  const auto unchanged = read;
  EXPECT_NE(pair.requester_host().read_outcome(kSecondIova - 4, read),
            simdojo::DmaAccessOutcome::Complete);
  EXPECT_EQ(read, unchanged);
  ASSERT_TRUE(requester.dma_map(kSecondIova, 0x1000, -1, 0, /*writable=*/false));
  ASSERT_TRUE(finish_protocol_request(requester));
  EXPECT_NE(pair.requester_host().write_outcome(kSecondIova - 4, unchanged),
            simdojo::DmaAccessOutcome::Complete);
  ASSERT_EQ(::pread(pair.owner().fd(), read.data(), read.size(), 0x1ffc), 8);
  EXPECT_EQ(read, kValue);
}

TEST(VfioTargetGrants, QueuedAdmissionHandleFailsClosedAfterCoordinatorDestruction) {
  std::function<rocjitsu::amdgpu::MemoryIngressAdmission()> queued;
  {
    rocjitsu::VfioTargetGrants grants(2);
    queued = grants.capture_admission({});
  }
  EXPECT_EQ(queued().outcome, rocjitsu::amdgpu::VmAccessOutcome::Revoked);
}

TEST(VfioTargetGrants, CopiesSealedBackingWithoutCallingFallibleBarAccess) {
  MappedGrantPair pair;
  ASSERT_TRUE(pair.built());
  rocjitsu::test::VfioUserClient requester;
  rocjitsu::test::VfioUserClient owner;
  ASSERT_TRUE(pair.attach(requester, owner));

  constexpr uint64_t kIova = 0x3000'0123;
  constexpr uint64_t kOwnerOffset = 0x123;
  constexpr uint64_t kSize = 0x1000;
  std::array<std::byte, 11> seeded{};
  std::array<std::byte, 11> replacement{};
  for (std::size_t index = 0; index < seeded.size(); ++index) {
    seeded[index] = std::byte{static_cast<uint8_t>(0x20 + index)};
    replacement[index] = std::byte{static_cast<uint8_t>(0x60 + index)};
  }
  ASSERT_EQ(::pwrite(pair.owner().fd(), seeded.data(), seeded.size(), kOwnerOffset),
            static_cast<ssize_t>(seeded.size()));
  ASSERT_TRUE(requester.dma_map(kIova, kSize, -1, 0));
  ASSERT_TRUE(finish_protocol_request(requester));

  std::array<std::byte, 11> copied{};
  EXPECT_EQ(pair.requester_host().read_outcome(kIova, copied), simdojo::DmaAccessOutcome::Complete);
  EXPECT_EQ(copied, seeded);
  EXPECT_EQ(pair.requester_host().write_outcome(kIova, replacement),
            simdojo::DmaAccessOutcome::Complete);
  ASSERT_EQ(::pread(pair.owner().fd(), copied.data(), copied.size(), kOwnerOffset),
            static_cast<ssize_t>(copied.size()));
  EXPECT_EQ(copied, replacement);
  EXPECT_EQ(pair.owner().bar_calls(), 0u)
      << "the BAR callback would reject the later chunk of this transfer";
}

TEST(VfioTargetGrants, RefusesPeerAtomicsWhileEndpointCompleterIsUnadvertised) {
  simdojo::Topology topology;
  auto &fabric =
      wire_grant_routes(topology, {{"requester",
                                    "owner",
                                    101,
                                    202,
                                    {"requester", "owner"},
                                    {rocjitsu::config::SystemLinkClass::InfinityFabric}}});
  ASSERT_TRUE(fabric.initialize().succeeded());
  MappedGrantPair pair({.fabric = &fabric});
  ASSERT_TRUE(pair.built());
  rocjitsu::test::VfioUserClient requester;
  rocjitsu::test::VfioUserClient owner;
  ASSERT_TRUE(pair.attach(requester, owner));

  constexpr uint64_t kIova = 0x3000'0100;
  constexpr uint64_t kOffset = 0x100;
  constexpr uint64_t kInitial = 0x1122334455667788;
  ASSERT_EQ(::pwrite(pair.owner().fd(), &kInitial, sizeof(kInitial), kOffset),
            static_cast<ssize_t>(sizeof(kInitial)));
  ASSERT_TRUE(requester.dma_map(kIova, 0x1000, -1, 0));
  ASSERT_TRUE(finish_protocol_request(requester));

  std::array<std::byte, sizeof(kInitial)> bytes{};
  EXPECT_EQ(pair.requester_host().read_outcome(kIova, bytes), simdojo::DmaAccessOutcome::Complete);
  uint64_t ordinary_read = 0;
  std::memcpy(&ordinary_read, bytes.data(), bytes.size());
  EXPECT_EQ(ordinary_read, kInitial);

  EXPECT_EQ(pair.requester_host().atomic_load(kIova, sizeof(kInitial)).outcome,
            simdojo::DmaAccessOutcome::Faulted);
  EXPECT_EQ(pair.requester_host().atomic_store(kIova, sizeof(kInitial), 9),
            simdojo::DmaAccessOutcome::Faulted);
  EXPECT_EQ(pair.requester_host().compare_exchange(kIova, sizeof(kInitial), kInitial, 9).outcome,
            simdojo::DmaAccessOutcome::Faulted);
  uint64_t after = 0;
  ASSERT_EQ(::pread(pair.owner().fd(), &after, sizeof(after), kOffset),
            static_cast<ssize_t>(sizeof(after)));
  EXPECT_EQ(after, kInitial);
  fabric.shutdown();
}

TEST(VfioTargetGrants, PeerAtomicsRequireALiveRouteAndAnAdvertisedWidth) {
  using simdojo::DmaAccessOutcome;
  simdojo::Topology topology;
  auto &fabric =
      wire_grant_routes(topology, {{"requester",
                                    "owner",
                                    101,
                                    202,
                                    {"requester", "owner"},
                                    {rocjitsu::config::SystemLinkClass::InfinityFabric}}});
  MappedGrantPair pair({.owner_pcie = {.atomic_completer_32 = true}, .fabric = &fabric});
  ASSERT_TRUE(pair.built());
  rocjitsu::test::VfioUserClient requester;
  rocjitsu::test::VfioUserClient owner;
  ASSERT_TRUE(pair.attach(requester, owner));
  constexpr uint64_t kIova = 0x3000'0100;
  ASSERT_TRUE(requester.dma_map(kIova, 0x1000, -1, 0));
  ASSERT_TRUE(finish_protocol_request(requester));
  auto &host = pair.requester_host();
  EXPECT_EQ(host.atomic_store(kIova, 4, 11), DmaAccessOutcome::Faulted);
  ASSERT_TRUE(fabric.initialize().succeeded());
  ASSERT_EQ(host.atomic_store(kIova, 4, 11), DmaAccessOutcome::Complete);
  EXPECT_EQ(host.atomic_load(kIova, 2).outcome, DmaAccessOutcome::Faulted);
  EXPECT_EQ(host.atomic_load(kIova, 8).outcome, DmaAccessOutcome::Faulted);
  EXPECT_EQ(host.atomic_store(kIova, 8, 12), DmaAccessOutcome::Faulted);
  EXPECT_EQ(host.compare_exchange(kIova, 8, 11, 12).outcome, DmaAccessOutcome::Faulted);
  EXPECT_EQ(host.atomic_load(kIova, 4).value, 11u);
  fabric.shutdown();
  EXPECT_EQ(host.atomic_load(kIova, 4).outcome, DmaAccessOutcome::Faulted);
}

TEST(VfioTargetGrants, PeerAtomicsUpdateOnlyTheGrantedWordAndRespectRevocation) {
  using simdojo::DmaAccessOutcome;
  simdojo::Topology topology;
  auto domain = std::make_shared<rocjitsu::amdgpu::DeviceCacheCoherence>();
  auto fabric_ptr =
      rocjitsu::PeerMemoryFabric::create({{"requester",
                                           "owner",
                                           101,
                                           202,
                                           {"requester", "owner"},
                                           {rocjitsu::config::SystemLinkClass::InfinityFabric}}},
                                         {domain});
  ASSERT_NE(fabric_ptr, nullptr);
  auto &fabric = *fabric_ptr;
  topology.set_root(std::move(fabric_ptr));
  fabric.wire(topology, simdojo::ExecMode::FUNCTIONAL);
  ASSERT_TRUE(fabric.initialize().succeeded());
  constexpr uint64_t kBase = 0x3000'0000;
  constexpr uint64_t kOffset = 0x138;
  constexpr uint64_t kIova = kBase + kOffset;
  constexpr uint64_t kFdOffset = 0x1000;
  constexpr uint64_t kInitial = 0x87654321'12345678;
  MappedGrantPair pair({.owner_fd_offset = kFdOffset,
                        .owner_pcie = {.atomic_completer_32 = true, .atomic_completer_64 = true},
                        .fabric = &fabric});
  ASSERT_TRUE(pair.built());
  rocjitsu::test::VfioUserClient requester;
  rocjitsu::test::VfioUserClient owner;
  ASSERT_TRUE(pair.attach(requester, owner));
  ASSERT_TRUE(requester.dma_map(kBase, 0x1000, -1, 0));
  ASSERT_TRUE(finish_protocol_request(requester));
  auto &host = pair.requester_host();
  OwnerCache cache(pair, kFdOffset, domain);
  ASSERT_TRUE(cache.initialize());
  cache.expect_value(kOffset, 0);
  const auto reads = cache.backing_reads();
  cache.expect_value(kOffset, 0);
  EXPECT_EQ(cache.backing_reads(), reads);
  ASSERT_EQ(host.atomic_store(kIova, 8, kInitial), DmaAccessOutcome::Complete);
  cache.expect_value(kOffset, kInitial);
  const auto hit = host.compare_exchange(kIova, 4, 0x12345678, 42);
  EXPECT_EQ(hit.outcome, DmaAccessOutcome::Complete);
  EXPECT_TRUE(hit.exchanged);
  EXPECT_EQ(hit.observed, 0x12345678u);
  constexpr uint64_t kUpdated = 0x87654321'0000002a;
  cache.expect_value(kOffset, kUpdated);
  const auto miss = host.compare_exchange(kIova, 8, kInitial, 0);
  EXPECT_EQ(miss.outcome, DmaAccessOutcome::Complete);
  EXPECT_FALSE(miss.exchanged);
  EXPECT_EQ(miss.observed, kUpdated);
  EXPECT_EQ(host.atomic_load(kIova, 8).value, kUpdated);
  const auto gates = pair.grants().begin_quiesce(1);
  ASSERT_EQ(gates.size(), 1u);
  EXPECT_EQ(host.compare_exchange(kIova, 8, kUpdated, 0).outcome, DmaAccessOutcome::Unavailable);
  pair.grants().end_quiesce(1);
  ASSERT_TRUE(requester.dma_unmap(kBase, 0x1000));
  ASSERT_TRUE(finish_protocol_request(requester));
  EXPECT_EQ(host.atomic_load(kIova, 8).outcome, DmaAccessOutcome::Faulted);
  ASSERT_TRUE(requester.dma_map(kBase, 0x1000, -1, 0, false));
  ASSERT_TRUE(finish_protocol_request(requester));
  EXPECT_EQ(host.atomic_store(kIova, 8, 0), DmaAccessOutcome::Faulted);
  EXPECT_EQ(host.compare_exchange(kIova, 4, 42, 0).outcome, DmaAccessOutcome::Faulted);
  uint64_t observed = 0;
  ASSERT_EQ(::pread(pair.owner().fd(), &observed, sizeof(observed), kFdOffset + kOffset),
            static_cast<ssize_t>(sizeof(observed)));
  EXPECT_EQ(observed, kUpdated);
  EXPECT_EQ(pair.owner().bar_calls(), 0u);
  fabric.shutdown();
}

TEST(VfioTargetGrants, Gfx1250SdmaReadsSignalMetadataOnlyForGuestRam) {
  using namespace rocjitsu::amdgpu;
  constexpr uint64_t kPeerIova = 0x3000'0000;
  constexpr uint64_t kRamIova = 0x1000'0000;
  constexpr uint64_t kAperture = 0x8000'0000;
  constexpr uint64_t kPageBytes = 0x1000;
  simdojo::Topology topology;
  auto &fabric =
      wire_grant_routes(topology, {{"requester",
                                    "owner",
                                    101,
                                    202,
                                    {"requester", "owner"},
                                    {rocjitsu::config::SystemLinkClass::InfinityFabric}}});
  ASSERT_TRUE(fabric.initialize().succeeded());
  MappedGrantPair pair({.owner_pcie = {.atomic_completer_64 = true}, .fabric = &fabric});
  ASSERT_TRUE(pair.built());
  rocjitsu::test::VfioUserClient requester;
  rocjitsu::test::VfioUserClient owner;
  ASSERT_TRUE(pair.attach(requester, owner));
  ASSERT_TRUE(requester.dma_map(kPeerIova, kPageBytes, -1, 0));

  ScopedFd ram(::memfd_create("rj-sdma-signal", 0));
  ASSERT_GE(ram.get(), 0);
  ASSERT_EQ(::ftruncate(ram.get(), kPageBytes), 0);
  ASSERT_TRUE(requester.dma_map(kRamIova, kPageBytes, ram.get(), 0));
  ASSERT_TRUE(finish_protocol_request(requester));

  HostPciMemory memory(pair.requester_host());
  constexpr uint64_t kFlags = (1ull << 63) | (3ull << 54) | 0x63; // Valid writable UC System leaf.
  const std::array ptes{kPeerIova | kFlags, uint64_t{0}, kRamIova | kFlags};
  ASSERT_TRUE(memory.write_vram(0, std::as_bytes(std::span(ptes))));
  auto physical = std::make_shared<rocjitsu::PciPhysicalMemoryAccess>(memory);
  auto translator = std::make_shared<GfxGartTranslator>(
      physical, 1, kAperture, kAperture + 3 * kPageBytes - 1, kGc121PageTable);
  GpuVm vm;
  auto access = vm.snapshot_pinned(vm.register_address_space(0, translator, physical));
  ASSERT_TRUE(access);
  std::vector<uint32_t> interrupts;
  SdmaPacketCallbacks callbacks;
  callbacks.deliver_interrupt = [&](uint32_t event) {
    interrupts.push_back(event);
    return VmAccessOutcome::Complete;
  };
  SdmaPacketProcessor processor(SdmaPacketDialect::Gfx1250, std::move(callbacks));
  const auto decrement = [&](uint64_t address) {
    const std::array<uint32_t, 8> packet{10u | (47u << 25), static_cast<uint32_t>(address),
                                         static_cast<uint32_t>(address >> 32), UINT32_MAX,
                                         UINT32_MAX};
    SdmaPacketContinuation continuation;
    const auto result = processor.process({packet, *access, continuation});
    EXPECT_EQ(result.packet.status, PacketProcessStatus::Complete);
    EXPECT_EQ(result.packet.retirement_bytes, sizeof(packet));
  };

  // Only the peer counter is mapped. Its following page has no PTE.
  constexpr uint64_t kPeerCounter = kAperture + kPageBytes - 8;
  ASSERT_EQ(access->atomic_store(kPeerCounter, 8, 2), VmAccessOutcome::Complete);
  decrement(kPeerCounter);
  EXPECT_EQ(access->atomic_load(kPeerCounter, 8).value, 1u);
  EXPECT_TRUE(interrupts.empty());

  // The same queue must still publish a guest RAM signal's mailbox and IRQ.
  constexpr uint64_t kRamCounter = kAperture + 2 * kPageBytes + 8;
  constexpr uint64_t kMailbox = kRamCounter + 0x40;
  ASSERT_EQ(access->atomic_store(kRamCounter, 8, 2), VmAccessOutcome::Complete);
  ASSERT_EQ(access->atomic_store(kRamCounter + 8, 8, kMailbox), VmAccessOutcome::Complete);
  ASSERT_EQ(access->atomic_store(kRamCounter + 16, 4, 37), VmAccessOutcome::Complete);
  decrement(kRamCounter);
  EXPECT_EQ(access->atomic_load(kRamCounter, 8).value, 1u);
  EXPECT_EQ(access->atomic_load(kMailbox, 8).value, 37u);
  EXPECT_EQ(interrupts, std::vector<uint32_t>{37});
  fabric.shutdown();
}

TEST(VfioTargetGrants, ClassifiesOnePeerStepAndRetainsSameIovaTombstone) {
  constexpr uint64_t kFdOffset = 0x1000;
  MappedGrantPair pair({.owner_fd_offset = kFdOffset});
  ASSERT_TRUE(pair.built());
  rocjitsu::test::VfioUserClient requester;
  rocjitsu::test::VfioUserClient owner;
  ASSERT_TRUE(pair.attach(requester, owner));

  constexpr uint64_t kIova = 0x3000'0100;
  constexpr uint64_t kSize = 0x1000;
  constexpr uint64_t kOffset = 0x100;
  ASSERT_TRUE(requester.dma_map(kIova, kSize, -1, 0, /*writable=*/false));
  ASSERT_TRUE(finish_protocol_request(requester));
  const auto session = pair.requester_host().target_session_snapshot();
  ASSERT_NE(session, nullptr);
  const uint64_t generation = session->generation();
  auto read = pair.grants().prepare_peer(0, generation, kIova + 8, 16, false);
  ASSERT_EQ(read.kind, rocjitsu::VfioTargetGrants::PeerKind::Ready);
  EXPECT_EQ(read.snapshot.map_id, 1u);
  EXPECT_EQ(read.snapshot.owner_offset, kOffset + 8);
  EXPECT_EQ(read.snapshot.backing_offset, kFdOffset + kOffset + 8);
  EXPECT_EQ(read.snapshot.backing_id, pair.owner().backing_id());
  EXPECT_NE(read.snapshot.backing_id, 0u);
  EXPECT_EQ(pair.grants().prepare_peer(0, generation, kIova + 8, 16, true).kind,
            rocjitsu::VfioTargetGrants::PeerKind::Rejected);
  EXPECT_EQ(pair.grants().prepare_peer(0, generation, kIova - 8, 16, false).kind,
            rocjitsu::VfioTargetGrants::PeerKind::Rejected);
  EXPECT_EQ(pair.grants().prepare_peer(0, generation, kIova + kSize - 8, 16, false).kind,
            rocjitsu::VfioTargetGrants::PeerKind::Rejected);
  EXPECT_EQ(pair.grants().prepare_peer(0, generation, 0x1100'0000, 16, false).kind,
            rocjitsu::VfioTargetGrants::PeerKind::OrdinaryRam);

  ASSERT_TRUE(requester.dma_unmap(kIova, kSize));
  ASSERT_TRUE(finish_protocol_request(requester));
  EXPECT_EQ(pair.grants().admit_peer(read.snapshot).outcome,
            rocjitsu::amdgpu::VmAccessOutcome::Revoked);
  EXPECT_EQ(pair.grants().prepare_peer(0, generation, kIova + 8, 16, false).kind,
            rocjitsu::VfioTargetGrants::PeerKind::Rejected);

  ScopedFd reused_ram(::memfd_create("rj-target-reused-iova", 0));
  ASSERT_GE(reused_ram.get(), 0);
  ASSERT_EQ(::ftruncate(reused_ram.get(), kSize), 0);
  ASSERT_TRUE(requester.dma_map(kIova, kSize, reused_ram.get(), 0));
  ASSERT_TRUE(finish_protocol_request(requester));
  EXPECT_EQ(pair.grants().prepare_peer(0, generation, kIova + 8, 16, false).kind,
            rocjitsu::VfioTargetGrants::PeerKind::Rejected);
  ASSERT_TRUE(requester.dma_unmap(kIova, kSize));
  ASSERT_TRUE(finish_protocol_request(requester));
  ASSERT_TRUE(requester.dma_map(kIova, kSize, -1, 0, /*writable=*/false));
  ASSERT_TRUE(finish_protocol_request(requester));
  auto replacement = pair.grants().prepare_peer(0, generation, kIova + 8, 16, false);
  ASSERT_EQ(replacement.kind, rocjitsu::VfioTargetGrants::PeerKind::Ready);
  EXPECT_EQ(replacement.snapshot.map_id, 2u);
  EXPECT_EQ(replacement.snapshot.backing_id, read.snapshot.backing_id);
  EXPECT_EQ(replacement.snapshot.backing_offset, read.snapshot.backing_offset);
  EXPECT_EQ(pair.grants().admit_peer(read.snapshot).outcome,
            rocjitsu::amdgpu::VmAccessOutcome::Revoked);
}

TEST(VfioTargetGrants, RetainedBarSubviewAccessesOnlyItsBytes) {
  MappedGrantPair pair;
  ASSERT_TRUE(pair.built());
  rocjitsu::test::VfioUserClient requester, owner;
  ASSERT_TRUE(pair.attach(requester, owner));
  constexpr uint64_t iova = 0x3000'0100;
  ASSERT_TRUE(requester.dma_map(iova, 16, -1, 0));
  ASSERT_TRUE(finish_protocol_request(requester));
  const auto session = pair.requester_host().target_session_snapshot();
  ASSERT_TRUE(session);
  const auto prepared = pair.grants().prepare_peer(0, session->generation(), iova, 8, true);
  ASSERT_EQ(prepared.kind, rocjitsu::VfioTargetGrants::PeerKind::Ready);
  auto admission = pair.grants().admit_peer(prepared.snapshot);
  ASSERT_EQ(admission.outcome, rocjitsu::amdgpu::VmAccessOutcome::Complete);
  const auto range = prepared.snapshot.retain_backing_range().storage;
  const uint64_t backing_offset = prepared.snapshot.backing_offset;
  const auto child = range.subview(backing_offset + 2, 4);
  ASSERT_TRUE(child);
  std::array<std::byte, 8> expected{};
  ASSERT_TRUE(range.read(expected));
  const std::array update{std::byte{1}, std::byte{2}, std::byte{3}, std::byte{4}};
  ASSERT_TRUE(child.write(update));
  std::array<std::byte, 4> readback{};
  ASSERT_TRUE(child.read(readback));
  EXPECT_EQ(readback, update);
  std::copy(update.begin(), update.end(), expected.begin() + 2);
  std::array<std::byte, 8> actual{};
  ASSERT_TRUE(range.read(actual));
  EXPECT_EQ(actual, expected);
  EXPECT_FALSE(child.subview(backing_offset, 1));
}

TEST(VfioTargetGrants, RejectsPeerSnapshotWithChangedCanonicalBacking) {
  constexpr uint64_t kFdOffset = 0x1000;
  MappedGrantPair pair({.owner_fd_offset = kFdOffset});
  ASSERT_TRUE(pair.built());
  rocjitsu::test::VfioUserClient requester;
  rocjitsu::test::VfioUserClient owner;
  ASSERT_TRUE(pair.attach(requester, owner));

  constexpr uint64_t kIova = 0x3000'0100;
  ASSERT_TRUE(requester.dma_map(kIova, 0x1000, -1, 0, /*writable=*/false));
  ASSERT_TRUE(finish_protocol_request(requester));
  const auto session = pair.requester_host().target_session_snapshot();
  ASSERT_NE(session, nullptr);
  auto peer = pair.grants().prepare_peer(0, session->generation(), kIova + 8, 16, false);
  ASSERT_EQ(peer.kind, rocjitsu::VfioTargetGrants::PeerKind::Ready);
  ASSERT_EQ(peer.snapshot.backing_offset, kFdOffset + 0x108);
  ASSERT_NE(peer.snapshot.backing_id, 0u);

  auto admitted = pair.grants().admit_peer(peer.snapshot);
  ASSERT_EQ(admitted.outcome, rocjitsu::amdgpu::VmAccessOutcome::Complete);
  // Join both servers so neither can consume a stray wake after the MAP.
  pair.stop_serving();
  std::array wakes{pollfd{pair.requester_host().quiesce_wake()->fd(), POLLIN, 0},
                   pollfd{pair.owner_host().quiesce_wake()->fd(), POLLIN, 0}};
  ASSERT_GE(wakes[0].fd, 0);
  ASSERT_GE(wakes[1].fd, 0);
  ASSERT_EQ(::poll(wakes.data(), wakes.size(), 0), 0);
  admitted.permit.reset();
  EXPECT_EQ(::poll(wakes.data(), wakes.size(), 0), 0);

  admitted = pair.grants().admit_peer(peer.snapshot);
  ASSERT_EQ(admitted.outcome, rocjitsu::amdgpu::VmAccessOutcome::Complete);
  pair.owner_host().quiesce_wake()->set_waiting(true);
  ASSERT_EQ(::poll(wakes.data(), wakes.size(), 0), 0);
  admitted.permit.reset();
  pair.owner_host().quiesce_wake()->set_waiting(false);
  EXPECT_EQ(::poll(wakes.data(), wakes.size(), 0), 1);
  EXPECT_EQ(wakes[0].revents, 0);
  EXPECT_EQ(wakes[1].revents, POLLIN);

  auto wrong_id = peer.snapshot;
  ++wrong_id.backing_id;
  EXPECT_EQ(pair.grants().admit_peer(wrong_id).outcome, rocjitsu::amdgpu::VmAccessOutcome::Revoked);
  auto wrong_offset = peer.snapshot;
  ++wrong_offset.backing_offset;
  EXPECT_EQ(pair.grants().admit_peer(wrong_offset).outcome,
            rocjitsu::amdgpu::VmAccessOutcome::Revoked);
}

TEST(VfioTargetGrants, PinsOverlappingTargetMapsThroughPeerEffect) {
  MappedGrantTrio trio;
  ASSERT_TRUE(trio.built());
  rocjitsu::test::VfioUserClient requester_a;
  rocjitsu::test::VfioUserClient requester_b;
  rocjitsu::test::VfioUserClient owner;
  ASSERT_TRUE(trio.attach(requester_a, requester_b, owner));
  ASSERT_TRUE(requester_b.set_io_timeout(std::chrono::seconds(3)));

  constexpr uint64_t kIovaA = 0x3400'0100;
  constexpr uint64_t kIovaB = 0x3400'0120;
  constexpr uint64_t kMapSize = 0x1000;
  ASSERT_TRUE(requester_a.dma_map(kIovaA, kMapSize, -1, 0, /*writable=*/false));
  ASSERT_TRUE(finish_protocol_request(requester_a));
  ASSERT_TRUE(requester_b.dma_map(kIovaB, kMapSize, -1, 0, /*writable=*/false));
  ASSERT_TRUE(finish_protocol_request(requester_b));
  const auto session_a = trio.requester_a_host().target_session_snapshot();
  const auto session_b = trio.requester_b_host().target_session_snapshot();
  ASSERT_NE(session_a, nullptr);
  ASSERT_NE(session_b, nullptr);
  auto peer_a = trio.grants().prepare_peer(0, session_a->generation(), kIovaA + 8, 16, false);
  auto peer_b = trio.grants().prepare_peer(1, session_b->generation(), kIovaB + 8, 16, false);
  ASSERT_EQ(peer_a.kind, rocjitsu::VfioTargetGrants::PeerKind::Ready);
  ASSERT_EQ(peer_b.kind, rocjitsu::VfioTargetGrants::PeerKind::Ready);
  ASSERT_EQ(peer_a.snapshot.backing_id, peer_b.snapshot.backing_id);

  auto admitted_a = trio.grants().admit_peer(peer_a.snapshot);
  ASSERT_EQ(admitted_a.outcome, rocjitsu::amdgpu::VmAccessOutcome::Complete);
  auto unmap_b =
      std::async(std::launch::async, [&] { return requester_b.dma_unmap(kIovaB, kMapSize); });
  bool quiescing_b = false;
  for (int attempt = 0; attempt < 200 && !quiescing_b; ++attempt) {
    auto probe = trio.grants().admit_peer(peer_b.snapshot);
    quiescing_b = probe.outcome == rocjitsu::amdgpu::VmAccessOutcome::Unavailable;
    probe.permit.reset();
    if (quiescing_b ||
        unmap_b.wait_for(std::chrono::milliseconds(0)) == std::future_status::ready) {
      break;
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(5));
  }
  EXPECT_TRUE(quiescing_b) << "UNMAP must enter quiesce while the cohort holds B's grant";
  EXPECT_EQ(unmap_b.wait_for(std::chrono::milliseconds(0)), std::future_status::timeout);
  admitted_a.permit.reset();
  ASSERT_EQ(unmap_b.wait_for(std::chrono::seconds(5)), std::future_status::ready);
  EXPECT_TRUE(unmap_b.get());
  ASSERT_TRUE(finish_protocol_request(requester_b));

  EXPECT_EQ(trio.grants().admit_peer(peer_b.snapshot).outcome,
            rocjitsu::amdgpu::VmAccessOutcome::Revoked);
  auto admitted_again = trio.grants().admit_peer(peer_a.snapshot);
  ASSERT_EQ(admitted_again.outcome, rocjitsu::amdgpu::VmAccessOutcome::Complete);
  admitted_again.permit.reset();

  constexpr uint64_t kDisjointIova = 0x3400'2000;
  ASSERT_TRUE(requester_b.dma_map(kDisjointIova, kMapSize, -1, 0, /*writable=*/false));
  ASSERT_TRUE(finish_protocol_request(requester_b));
  auto disjoint =
      trio.grants().prepare_peer(1, session_b->generation(), kDisjointIova + 8, 16, false);
  ASSERT_EQ(disjoint.kind, rocjitsu::VfioTargetGrants::PeerKind::Ready);
  auto held_a = trio.grants().admit_peer(peer_a.snapshot);
  ASSERT_EQ(held_a.outcome, rocjitsu::amdgpu::VmAccessOutcome::Complete);
  auto unmap_disjoint = std::async(std::launch::async,
                                   [&] { return requester_b.dma_unmap(kDisjointIova, kMapSize); });
  const auto disjoint_result = unmap_disjoint.wait_for(std::chrono::seconds(3));
  held_a.permit.reset();
  EXPECT_EQ(disjoint_result, std::future_status::ready);
  EXPECT_TRUE(unmap_disjoint.get());
  ASSERT_TRUE(finish_protocol_request(requester_b));
}

TEST(VfioTargetGrants, QuiesceWaitsForAdmittedEffectAndResumesAfterUnrelatedMap) {
  MappedGrantPair pair;
  ASSERT_TRUE(pair.built());
  rocjitsu::test::VfioUserClient requester;
  rocjitsu::test::VfioUserClient owner;
  ASSERT_TRUE(pair.attach(requester, owner));
  ASSERT_TRUE(requester.set_io_timeout(std::chrono::seconds(3)));

  constexpr uint64_t kIova = 0x3000'0100;
  constexpr uint64_t kSize = 0x1000;
  ASSERT_TRUE(requester.dma_map(kIova, kSize, -1, 0));
  ASSERT_TRUE(finish_protocol_request(requester));
  const auto session = pair.requester_host().target_session_snapshot();
  ASSERT_NE(session, nullptr);
  auto peer = pair.grants().prepare_peer(0, session->generation(), kIova, 4, true);
  ASSERT_EQ(peer.kind, rocjitsu::VfioTargetGrants::PeerKind::Ready);

  auto admitted = pair.grants().admit_peer(peer.snapshot);
  ASSERT_EQ(admitted.outcome, rocjitsu::amdgpu::VmAccessOutcome::Complete);
  ScopedFd ordinary(::memfd_create("rj-target-quiesce-ram", 0));
  ASSERT_GE(ordinary.get(), 0);
  ASSERT_EQ(::ftruncate(ordinary.get(), kSize), 0);
  auto map = std::async(std::launch::async,
                        [&] { return requester.dma_map(0x1200'0000, kSize, ordinary.get(), 0); });
  EXPECT_EQ(map.wait_for(std::chrono::milliseconds(100)), std::future_status::timeout);
  admitted.permit.reset();
  ASSERT_EQ(map.wait_for(std::chrono::seconds(5)), std::future_status::ready);
  ASSERT_TRUE(map.get());
  ASSERT_TRUE(finish_protocol_request(requester));
  auto after_map = pair.grants().admit_peer(peer.snapshot);
  EXPECT_EQ(after_map.outcome, rocjitsu::amdgpu::VmAccessOutcome::Complete);
  after_map.permit.reset();
  ASSERT_TRUE(requester.dma_unmap(0x1200'0000, kSize));
  ASSERT_TRUE(finish_protocol_request(requester));

  auto entered = pair.grants().admit_peer(peer.snapshot);
  ASSERT_EQ(entered.outcome, rocjitsu::amdgpu::VmAccessOutcome::Complete);
  auto unmap = std::async(std::launch::async, [&] { return requester.dma_unmap(kIova, kSize); });
  EXPECT_EQ(unmap.wait_for(std::chrono::milliseconds(100)), std::future_status::timeout);
  entered.permit.reset();
  ASSERT_EQ(unmap.wait_for(std::chrono::seconds(5)), std::future_status::ready);
  EXPECT_TRUE(unmap.get());
  ASSERT_TRUE(finish_protocol_request(requester));
  EXPECT_EQ(pair.grants().admit_peer(peer.snapshot).outcome,
            rocjitsu::amdgpu::VmAccessOutcome::Revoked);
}

TEST(VfioTargetGrants, OwnerResetDrainsIncomingPeerEffectBeforeReply) {
  MappedGrantPair pair({.owner_msix = true});
  ASSERT_TRUE(pair.built());
  rocjitsu::test::VfioUserClient requester;
  rocjitsu::test::VfioUserClient owner;
  ASSERT_TRUE(pair.attach(requester, owner));
  ASSERT_TRUE(owner.set_io_timeout(std::chrono::seconds(3)));
  ScopedFd signalled(::eventfd(0, EFD_NONBLOCK | EFD_CLOEXEC));
  ASSERT_GE(signalled.get(), 0);
  ASSERT_TRUE(owner.arm_irq(VFIO_PCI_MSIX_IRQ_INDEX, signalled.get()));
  constexpr uint64_t kIova = 0x3000'0100;
  constexpr uint64_t kSize = 0x1000;
  ASSERT_TRUE(requester.dma_map(kIova, kSize, -1, 0, /*writable=*/false));
  ASSERT_TRUE(finish_protocol_request(requester));
  const auto session = pair.requester_host().target_session_snapshot();
  ASSERT_NE(session, nullptr);
  auto peer = pair.grants().prepare_peer(0, session->generation(), kIova, 4, false);
  ASSERT_EQ(peer.kind, rocjitsu::VfioTargetGrants::PeerKind::Ready);
  auto admitted = pair.grants().admit_peer(peer.snapshot);
  ASSERT_EQ(admitted.outcome, rocjitsu::amdgpu::VmAccessOutcome::Complete);
  auto reset = std::async(std::launch::async, [&] { return owner.device_reset(); });
  EXPECT_EQ(reset.wait_for(std::chrono::milliseconds(100)), std::future_status::timeout);
  bool paused = false;
  for (int attempt = 0; attempt < 200 && !paused; ++attempt) {
    auto probe = pair.grants().admit_peer(peer.snapshot);
    paused = probe.outcome == rocjitsu::amdgpu::VmAccessOutcome::Unavailable;
    probe.permit.reset();
    if (!paused) {
      std::this_thread::sleep_for(std::chrono::milliseconds(5));
    }
  }
  EXPECT_TRUE(paused) << "reset must enter quiesce before completion is signalled";
  // An admitted effect may signal completion while reset waits for its permit.
  EXPECT_TRUE(pair.owner_host().trigger(0));
  uint64_t irq_count = 0;
  const auto irq_bytes = ::read(signalled.get(), &irq_count, sizeof(irq_count));
  EXPECT_EQ(irq_bytes, static_cast<ssize_t>(sizeof(irq_count)));
  if (irq_bytes == static_cast<ssize_t>(sizeof(irq_count))) {
    EXPECT_EQ(irq_count, 1u);
  }
  EXPECT_EQ(reset.wait_for(std::chrono::milliseconds(0)), std::future_status::timeout);
  admitted.permit.reset();
  ASSERT_EQ(reset.wait_for(std::chrono::seconds(5)), std::future_status::ready);
  EXPECT_TRUE(reset.get());
  EXPECT_NE(pair.grants().admit_peer(peer.snapshot).outcome,
            rocjitsu::amdgpu::VmAccessOutcome::Complete);
  ASSERT_TRUE(finish_protocol_request(owner));
  EXPECT_EQ(pair.grants().admit_peer(peer.snapshot).outcome,
            rocjitsu::amdgpu::VmAccessOutcome::Revoked);
  EXPECT_EQ(pair.grants().prepare_peer(0, session->generation(), kIova, 4, false).kind,
            rocjitsu::VfioTargetGrants::PeerKind::Rejected);
}

TEST(VfioTargetGrants, ConcurrentHostDetachDrainsSharedAdmittedEffect) {
  using namespace std::chrono_literals;
  MappedGrantPair pair;
  ASSERT_TRUE(pair.built());
  rocjitsu::test::VfioUserClient requester;
  rocjitsu::test::VfioUserClient owner;
  ASSERT_TRUE(pair.attach(requester, owner));

  constexpr uint64_t kIova = 0x3000'0100;
  constexpr uint64_t kSize = 0x1000;
  ASSERT_TRUE(requester.dma_map(kIova, kSize, -1, 0, /*writable=*/false));
  ASSERT_TRUE(finish_protocol_request(requester));
  const auto session = pair.requester_host().target_session_snapshot();
  ASSERT_NE(session, nullptr);
  auto peer = pair.grants().prepare_peer(0, session->generation(), kIova, 4, false);
  ASSERT_EQ(peer.kind, rocjitsu::VfioTargetGrants::PeerKind::Ready);
  auto admitted = pair.grants().admit_peer(peer.snapshot);
  ASSERT_EQ(admitted.outcome, rocjitsu::amdgpu::VmAccessOutcome::Complete);

  pair.stop_serving();
  auto requester_detach = std::async(std::launch::async, [&] { pair.requester_host().detach(); });
  bool gate_closed = false;
  for (int attempt = 0; attempt < 200; ++attempt) {
    if (!peer.snapshot.effect_gate->try_acquire()) {
      gate_closed = true;
      break;
    }
    std::this_thread::sleep_for(1ms);
  }
  if (!gate_closed) {
    admitted.permit.reset();
    requester_detach.wait();
    FAIL() << "requester detach did not close its peer grant";
  }
  // The old erase-before-drain path removed the grant immediately. Starting
  // the owner here made it reset while the requester was still waiting.
  std::this_thread::sleep_for(50ms);
  auto owner_detach = std::async(std::launch::async, [&] { pair.owner_host().detach(); });
  EXPECT_EQ(requester_detach.wait_for(50ms), std::future_status::timeout);
  EXPECT_EQ(owner_detach.wait_for(50ms), std::future_status::timeout);
  admitted.permit.reset();
  ASSERT_EQ(requester_detach.wait_for(5s), std::future_status::ready);
  ASSERT_EQ(owner_detach.wait_for(5s), std::future_status::ready);
  requester_detach.get();
  owner_detach.get();
}

class Gfx950SnoopedPeer : public testing::TestWithParam<rocjitsu::config::SystemLinkClass> {};

TEST_P(Gfx950SnoopedPeer, UsesOnlyALiveInfinityFabricRouteAndRechecksTheLeaf) {
  using rocjitsu::amdgpu::DeviceCacheCoherence;
  using rocjitsu::amdgpu::GfxPageTableTranslator;
  using rocjitsu::amdgpu::GpuVm;
  using rocjitsu::amdgpu::VmAccessOutcome;
  using rocjitsu::amdgpu::VmTransferToken;
  constexpr uint64_t kRoot = 0x1000'0000;
  constexpr uint64_t kPeer = 0x3000'0000;
  constexpr uint64_t kOffset = 0x100;
  constexpr uint64_t kSnoop = 4;
  constexpr uint64_t kNc = kPeer | 1 | 2 | kSnoop | 32 | 64;
  constexpr uint64_t kRw = kNc | (uint64_t{1} << 57);
  constexpr uint64_t kCc = kNc | (uint64_t{2} << 57);
  simdojo::SimulationEngine engine({.num_threads = 1});
  auto requester_domain = std::make_shared<DeviceCacheCoherence>();
  auto domain = std::make_shared<DeviceCacheCoherence>();
  auto fabric = rocjitsu::PeerMemoryFabric::create(
      {{"g0", "g1", 0, 202, {"g0", "g1"}, {GetParam()}}}, {requester_domain, domain});
  ASSERT_NE(fabric, nullptr);
  auto *endpoint = &wire_grant_fabric(engine.topology(), std::move(fabric));
  ASSERT_TRUE(engine.create().succeeded());
  ScopedPrimaryEngine primary(engine);

  MappedGrantPair pair({.requester_gpu_id = 0,
                        .owner_fd_offset = 0x1000,
                        .owner_pcie = {.atomic_completer_32 = true, .atomic_completer_64 = true},
                        .fabric = endpoint});
  ASSERT_TRUE(pair.built());
  rocjitsu::test::VfioUserClient requester;
  rocjitsu::test::VfioUserClient owner;
  ASSERT_TRUE(pair.attach(requester, owner));
  ASSERT_TRUE(program_peer_bar0(owner, kPeer));
  ScopedFd tables(::memfd_create("rj-gfx950-peer", 0));
  ASSERT_GE(tables.get(), 0);
  ASSERT_EQ(::ftruncate(tables.get(), 0x3000), 0);
  const auto install = [&](off_t offset, uint64_t value) {
    return ::pwrite(tables.get(), &value, sizeof(value), offset) == sizeof(value);
  };
  ASSERT_TRUE(install(0, (kRoot + 0x1000) | 3));
  ASSERT_TRUE(install(0x1000, (kRoot + 0x2000) | 3));
  ASSERT_TRUE(install(0x2000, kNc));
  ASSERT_TRUE(requester.dma_map(kRoot, 0x3000, tables.get(), 0));
  ASSERT_TRUE(requester.dma_map(kPeer, 0x1000, -1, 0));
  ASSERT_TRUE(finish_protocol_request(requester));
  auto &host = pair.requester_host();
  HostPciMemory memory(host);
  auto physical = std::make_shared<rocjitsu::PciPhysicalMemoryAccess>(memory);
  auto translator = std::make_shared<GfxPageTableTranslator>(physical, kRoot | 3,
                                                             rocjitsu::amdgpu::kGc9PageTable);
  GpuVm vm;
  const auto handle = vm.register_address_space(7, translator, physical);
  ASSERT_TRUE(handle);
  auto access = vm.snapshot_pinned(handle);
  ASSERT_TRUE(access);
  VmTransferToken token;
  std::size_t completed = 0;
  const auto payload =
      std::bit_cast<std::array<std::byte, 16>>(std::array<uint64_t, 2>{0x1111, 0x2222});
  const auto write = [&] { return access->write(kOffset, payload, completed, token); };
  const auto finish = [&](auto operation) {
    auto outcome = VmAccessOutcome::Unavailable;
    for (int step = 0; step < 16 && outcome == VmAccessOutcome::Unavailable; ++step) {
      EXPECT_TRUE(engine.step());
      outcome = operation();
    }
    return outcome;
  };

  if (GetParam() == rocjitsu::config::SystemLinkClass::ScaleUp) {
    EXPECT_EQ(write(), VmAccessOutcome::Faulted);
    std::array<std::byte, 16> bytes{};
    EXPECT_EQ(access->read(kOffset, bytes, completed, token), VmAccessOutcome::Faulted);
    EXPECT_EQ(completed, 0u);
    EXPECT_FALSE(token.pending());
    EXPECT_EQ(endpoint->diagnostics().effects, 0u);
    return;
  }
  for (const auto pte : {kNc & ~kSnoop, kRw, kCc, kNc & ~uint64_t{64}}) {
    ASSERT_TRUE(install(0x2000, pte));
    EXPECT_EQ(write(), VmAccessOutcome::Faulted);
    EXPECT_EQ(completed, 0u);
    ASSERT_TRUE(install(0x2000, kNc));
    ASSERT_EQ(write(), VmAccessOutcome::Unavailable);
    ASSERT_TRUE(token.pending());
    ASSERT_TRUE(install(0x2000, pte));
    EXPECT_EQ(finish(write), VmAccessOutcome::Revoked);
    EXPECT_EQ(completed, 0u);
  }
  EXPECT_EQ(endpoint->diagnostics().effects, 0u);
  ASSERT_TRUE(install(0x2000, kNc));
  ASSERT_EQ(write(), VmAccessOutcome::Unavailable);
  ASSERT_EQ(finish(write), VmAccessOutcome::Complete);
  ASSERT_EQ(completed, payload.size());

  // Atomics bypass the deferred transfer. A successful mutation must
  // invalidate the owner's translated line at its BAR-relative offset.
  OwnerCache cache(pair, 0x1000, domain);
  ASSERT_TRUE(cache.initialize(rocjitsu::amdgpu::kGc9PageTable));
  cache.expect_value(kOffset, 0x1111);
  const auto reads = cache.backing_reads();
  cache.expect_value(kOffset, 0x1111);
  EXPECT_EQ(cache.backing_reads(), reads);
  const auto before = domain->current_local_line_epoch(kOffset);
  ASSERT_TRUE(install(0x2000, kNc & ~uint64_t{64}));
  const auto denied = access->compare_exchange(kOffset, 8, 0x1111, 0x3333);
  EXPECT_EQ(denied.outcome, VmAccessOutcome::Faulted);
  EXPECT_FALSE(denied.exchanged);
  EXPECT_EQ(domain->current_local_line_epoch(kOffset), before);

  // RW is rejected by the deferred path above. Synchronous CAS still
  // checks translation permissions and the owner's atomic route.
  ASSERT_TRUE(install(0x2000, kRw));
  const auto hit = access->compare_exchange(kOffset, 8, 0x1111, 0x3333);
  ASSERT_EQ(hit.outcome, VmAccessOutcome::Complete);
  EXPECT_TRUE(hit.exchanged);
  cache.expect_value(kOffset, 0x3333);
  EXPECT_EQ(hit.observed, 0x1111u);
  const auto after = domain->current_local_line_epoch(kOffset);
  EXPECT_NE(before, after);
  ASSERT_TRUE(install(0x2000, kNc));
  const auto miss = access->compare_exchange(kOffset, 8, 0x1111, 0);
  ASSERT_EQ(miss.outcome, VmAccessOutcome::Complete);
  EXPECT_FALSE(miss.exchanged);
  EXPECT_EQ(miss.observed, 0x3333u);
  EXPECT_EQ(domain->current_local_line_epoch(kOffset), after);
  EXPECT_EQ(access->atomic_store(kOffset, 8, 0x1111), VmAccessOutcome::Complete);
  EXPECT_NE(domain->current_local_line_epoch(kOffset), after);

  completed = 0;
  std::array<std::byte, 16> bytes{};
  auto read = [&] { return access->read(kOffset, bytes, completed, token); };
  ASSERT_EQ(read(), VmAccessOutcome::Unavailable);
  EXPECT_EQ(finish(read), VmAccessOutcome::Complete);
  EXPECT_EQ(bytes, payload);
  EXPECT_EQ(endpoint->diagnostics().effects, 2u);

  // After a read retires the packet can rewalk. A posted write must still
  // lose its effect gate on a flush.
  uint64_t effects = 2;
  for (auto kind : {GpuVm::PinKind::SdmaPacket, GpuVm::PinKind::AqlPacket}) {
    access = vm.snapshot_pinned(handle, kind);
    ASSERT_TRUE(access);
    completed = 0;
    bytes.fill(std::byte{});
    ASSERT_EQ(read(), VmAccessOutcome::Unavailable);
    ASSERT_EQ(finish(read), VmAccessOutcome::Complete);
    EXPECT_EQ(bytes, payload);
    ++effects;
    ASSERT_TRUE(vm.invalidate(handle, GpuVm::Invalidation::ProcessTlbFlush));
    ASSERT_TRUE(access->is_current());
    completed = 0;
    ASSERT_EQ(write(), VmAccessOutcome::Unavailable);
    ASSERT_TRUE(token.pending());
    ASSERT_TRUE(vm.invalidate(handle, GpuVm::Invalidation::ProcessTlbFlush));
    EXPECT_TRUE(access->revoked());
    EXPECT_EQ(finish(write), VmAccessOutcome::Revoked);
    EXPECT_EQ(completed, 0u);
    EXPECT_EQ(endpoint->diagnostics().effects, effects);
  }
}

INSTANTIATE_TEST_SUITE_P(LinkClass, Gfx950SnoopedPeer,
                         testing::Values(rocjitsu::config::SystemLinkClass::InfinityFabric,
                                         rocjitsu::config::SystemLinkClass::ScaleUp));

TEST(VfioTargetGrants, Gfx12GartPeerReadWriteUsesFabricWithStockPageTableWalks) {
  using rocjitsu::amdgpu::VmAccessOutcome;
  constexpr uint64_t kPageTableIova = 0x1000'0000;
  constexpr uint64_t kPeerIova = 0x3300'0000;
  constexpr uint64_t kAperture = 0x8000'0000;
  constexpr uint64_t kOwnerOffset = 0;
  constexpr uint64_t kFdOffset = 0x1000;
  constexpr uint64_t kPteFlags = (uint64_t{1} << 63) | 1 | 2 | 4 | 32 | 64;
  simdojo::SimulationEngine engine({.num_threads = 1});
  auto fabric = rocjitsu::PeerMemoryFabric::create(
      std::vector<rocjitsu::config::SystemPeerRoute>{{"g0", "g1", 0, 202, {"e0", "switch", "e1"}}});
  ASSERT_NE(fabric, nullptr);
  auto *endpoint = &wire_grant_fabric(engine.topology(), std::move(fabric));
  ASSERT_TRUE(engine.create().succeeded());
  ScopedPrimaryEngine primary(engine);

  MappedGrantPair pair({.requester_gpu_id = 0, .owner_fd_offset = kFdOffset, .fabric = endpoint});
  ASSERT_TRUE(pair.built());
  rocjitsu::test::VfioUserClient requester;
  rocjitsu::test::VfioUserClient owner;
  ASSERT_TRUE(pair.attach(requester, owner));
  ASSERT_TRUE(program_peer_bar0(owner, kPeerIova));
  ScopedFd page_table(::memfd_create("rj-gart-peer-page-table", 0));
  ASSERT_GE(page_table.get(), 0);
  ASSERT_EQ(::ftruncate(page_table.get(), 0x3000), 0);
  const uint64_t peer_pte = kPeerIova | kPteFlags;
  const uint64_t ram_pte = (kPageTableIova + 0x1000) | kPteFlags;
  ASSERT_EQ(::pwrite(page_table.get(), &peer_pte, sizeof(peer_pte), 0),
            static_cast<ssize_t>(sizeof(peer_pte)));
  ASSERT_EQ(::pwrite(page_table.get(), &ram_pte, sizeof(ram_pte), sizeof(peer_pte)),
            static_cast<ssize_t>(sizeof(ram_pte)));
  constexpr std::array<std::byte, 4> ram_data{std::byte{0x11}, std::byte{0x22}, std::byte{0x33},
                                              std::byte{0x44}};
  ASSERT_EQ(::pwrite(page_table.get(), ram_data.data(), ram_data.size(), 0x1000), 4);
  ASSERT_TRUE(requester.dma_map(kPageTableIova, 0x3000, page_table.get(), 0));
  ASSERT_TRUE(finish_protocol_request(requester));

  constexpr std::array<std::byte, 4> peer_data{std::byte{0xa1}, std::byte{0xb2}, std::byte{0xc3},
                                               std::byte{0xd4}};
  ASSERT_EQ(
      ::pwrite(pair.owner().fd(), peer_data.data(), peer_data.size(), kFdOffset + kOwnerOffset), 4);
  ASSERT_TRUE(requester.dma_map(kPeerIova, 0x1000, -1, 0));
  ASSERT_TRUE(finish_protocol_request(requester));
  const auto requester_session = pair.requester_host().target_session_snapshot();
  ASSERT_NE(requester_session, nullptr);
  EXPECT_EQ(
      pair.grants().prepare_peer(0, requester_session->generation(), kPeerIova, 4, false).kind,
      rocjitsu::VfioTargetGrants::PeerKind::Ready);
  std::array<std::byte, 4> direct_read{};
  EXPECT_EQ(pair.requester_host().read_outcome(kPeerIova, direct_read),
            simdojo::DmaAccessOutcome::Complete);
  EXPECT_EQ(direct_read, peer_data);

  HostPciMemory host_memory(pair.requester_host());
  host_memory.local_[0x80] = std::byte{0x5a};
  auto physical = std::make_shared<rocjitsu::PciPhysicalMemoryAccess>(host_memory);
  auto translator = std::make_shared<rocjitsu::amdgpu::GfxGartTranslator>(
      physical, kPageTableIova | 3, kAperture, kAperture + 0x1fff,
      rocjitsu::amdgpu::kGc121PageTable);
  rocjitsu::amdgpu::GpuVm vm;
  const auto handle = vm.register_address_space(0, translator, physical);
  ASSERT_TRUE(handle);
  auto access = vm.snapshot_pinned(handle);
  ASSERT_TRUE(access.has_value());

  ASSERT_TRUE(endpoint->enable_effect_trace(1));
  std::array<std::byte, 4> read{};
  rocjitsu::amdgpu::VmTransferToken token;
  std::size_t completed = 0;
  EXPECT_EQ(access->read(kAperture, read, completed, token), VmAccessOutcome::Unavailable);
  ASSERT_TRUE(token.pending());
  for (int step = 0; step < 16 && completed == 0; ++step) {
    ASSERT_TRUE(engine.step());
    const auto outcome = access->read(kAperture, read, completed, token);
    if (outcome != VmAccessOutcome::Unavailable) {
      EXPECT_EQ(outcome, VmAccessOutcome::Complete);
    }
  }
  ASSERT_EQ(completed, read.size());
  EXPECT_EQ(read, peer_data);
  const auto effects = endpoint->diagnostics().committed_effects;
  ASSERT_EQ(effects.size(), 1u);
  EXPECT_EQ(effects.front().backing_id, pair.owner().backing_id());
  EXPECT_EQ(effects.front().backing_offset, kFdOffset + kOwnerOffset);
  EXPECT_EQ(effects.front().bytes, read.size());
  EXPECT_FALSE(effects.front().write);
  EXPECT_EQ(endpoint->diagnostics().effects, 1u);

  constexpr std::array<std::byte, 4> replacement{std::byte{0x01}, std::byte{0x02}, std::byte{0x03},
                                                 std::byte{0x04}};
  completed = 0;
  EXPECT_EQ(access->write(kAperture, replacement, completed, token), VmAccessOutcome::Unavailable);
  for (int step = 0; step < 16 && completed == 0; ++step) {
    ASSERT_TRUE(engine.step());
    const auto outcome = access->write(kAperture, replacement, completed, token);
    if (outcome != VmAccessOutcome::Unavailable) {
      EXPECT_EQ(outcome, VmAccessOutcome::Complete);
    }
  }
  ASSERT_EQ(completed, replacement.size());
  ASSERT_EQ(::pread(pair.owner().fd(), read.data(), read.size(), kFdOffset + kOwnerOffset), 4);
  EXPECT_EQ(read, replacement);
  EXPECT_EQ(endpoint->diagnostics().effects, 2u);

  // The queued effect must rewalk the ordinary GART PTE. Repointing the VA
  // before the owner event rejects the old peer translation.
  completed = 0;
  read.fill(std::byte{0xee});
  EXPECT_EQ(access->read(kAperture, read, completed, token), VmAccessOutcome::Unavailable);
  ASSERT_TRUE(token.pending());
  ASSERT_EQ(::pwrite(page_table.get(), &ram_pte, sizeof(ram_pte), 0),
            static_cast<ssize_t>(sizeof(ram_pte)));
  VmAccessOutcome repointed = VmAccessOutcome::Unavailable;
  for (int step = 0; step < 16 && repointed == VmAccessOutcome::Unavailable; ++step) {
    ASSERT_TRUE(engine.step());
    repointed = access->read(kAperture, read, completed, token);
  }
  EXPECT_EQ(repointed, VmAccessOutcome::Revoked);
  EXPECT_EQ(completed, 0u);
  EXPECT_EQ(endpoint->diagnostics().effects, 2u);

  // Guest RAM and device-local VRAM stay on their ordinary non-fabric paths.
  EXPECT_EQ(access->read(kAperture + 0x1000, read, completed, token), VmAccessOutcome::Complete);
  EXPECT_EQ(read, ram_data);
  std::array<std::byte, 1> local{};
  completed = 0;
  EXPECT_EQ(access->read(0x80, local, completed, token), VmAccessOutcome::Complete);
  EXPECT_EQ(local[0], std::byte{0x5a});
  EXPECT_EQ(endpoint->diagnostics().effects, 2u);

  // The same GFX12 PTE decoder also serves process VMIDs. A process peer PTE
  // marked cacheable must not be acknowledged by the currently uncached PCI
  // path, even though its target grant and backing are otherwise valid.
  ASSERT_EQ(::pwrite(page_table.get(), &peer_pte, sizeof(peer_pte), 0),
            static_cast<ssize_t>(sizeof(peer_pte)));
  const auto process_handle = vm.register_address_space(7, translator, physical);
  ASSERT_TRUE(process_handle);
  auto process = vm.snapshot_pinned(process_handle);
  ASSERT_TRUE(process.has_value());
  completed = 0;
  read.fill(std::byte{0xee});
  EXPECT_EQ(process->read(kAperture, read, completed, token), VmAccessOutcome::Faulted);
  EXPECT_EQ(completed, 0u);
  EXPECT_EQ(read, (std::array<std::byte, 4>{std::byte{0xee}, std::byte{0xee}, std::byte{0xee},
                                            std::byte{0xee}}));
  completed = 0;
  EXPECT_EQ(process->write(kAperture, replacement, completed, token), VmAccessOutcome::Faulted);
  EXPECT_EQ(completed, 0u);
  EXPECT_EQ(endpoint->diagnostics().effects, 2u);

  // The stock guest's UC peer PTE takes the fabric route. Exact UNMAP retires
  // that route before any later effect can reach the same owner backing.
  const uint64_t uc_peer_pte = peer_pte | (uint64_t{3} << 54);
  ASSERT_EQ(::pwrite(page_table.get(), &uc_peer_pte, sizeof(uc_peer_pte), 0),
            static_cast<ssize_t>(sizeof(uc_peer_pte)));
  completed = 0;
  EXPECT_EQ(process->read(kAperture, read, completed, token), VmAccessOutcome::Unavailable);
  for (int step = 0; step < 16 && completed == 0; ++step) {
    ASSERT_TRUE(engine.step());
    const auto outcome = process->read(kAperture, read, completed, token);
    if (outcome != VmAccessOutcome::Unavailable) {
      EXPECT_EQ(outcome, VmAccessOutcome::Complete);
    }
  }
  ASSERT_EQ(completed, read.size());
  EXPECT_EQ(read, replacement);
  EXPECT_EQ(endpoint->diagnostics().effects, 3u);
  ASSERT_TRUE(requester.dma_unmap(kPeerIova, 0x1000));
  ASSERT_TRUE(finish_protocol_request(requester));
  completed = 0;
  EXPECT_EQ(process->read(kAperture, read, completed, token), VmAccessOutcome::Faulted);
  EXPECT_FALSE(token.pending());
  EXPECT_EQ(completed, 0u);
  EXPECT_EQ(endpoint->diagnostics().effects, 3u);
}

TEST(VfioTargetGrants, RejectsUnsealedBackingWithoutLeavingAGrant) {
  MappedGrantPair pair({.seal_owner = false});
  ASSERT_TRUE(pair.built());
  rocjitsu::test::VfioUserClient requester;
  rocjitsu::test::VfioUserClient owner;
  ASSERT_TRUE(pair.attach(requester, owner));

  constexpr uint64_t kIova = 0x3000'0123;
  constexpr uint64_t kSize = 0x1000;
  ASSERT_TRUE(requester.dma_map(kIova, kSize, -1, 0));
  ASSERT_TRUE(finish_protocol_request(requester));
  std::array<std::byte, 4> copied{};
  EXPECT_NE(pair.requester_host().read_outcome(kIova, copied), simdojo::DmaAccessOutcome::Complete);
  ASSERT_TRUE(requester.dma_unmap(kIova, kSize));
  ASSERT_TRUE(finish_protocol_request(requester));

  ASSERT_TRUE(pair.owner().seal());
  ASSERT_TRUE(requester.dma_map(kIova, kSize, -1, 0));
  ASSERT_TRUE(finish_protocol_request(requester));
  EXPECT_EQ(pair.requester_host().read_outcome(kIova, copied), simdojo::DmaAccessOutcome::Complete);
  EXPECT_EQ(pair.owner().bar_calls(), 0u);
}

TEST(VfioDeviceHost, FailedReadAcrossAnUnreachableWindowLeavesTheDestinationUnchanged) {
  ServedDevice served;
  ASSERT_TRUE(served.start());
  rocjitsu::test::VfioUserClient client;
  ASSERT_TRUE(served.attach(client));

  constexpr uint64_t kGuestAddress = 0x280000;
  constexpr std::size_t kWindowSize = 0x1000;
  constexpr std::size_t kTransferSize = 16;
  const int backing = ::memfd_create("rj-vfu-test-atomic-read", 0);
  ASSERT_GE(backing, 0);
  ASSERT_EQ(::ftruncate(backing, kWindowSize), 0);
  void *mapping = ::mmap(nullptr, kWindowSize, PROT_READ | PROT_WRITE, MAP_SHARED, backing, 0);
  ASSERT_NE(mapping, MAP_FAILED);
  std::memset(mapping, 0xa5, kWindowSize);

  ASSERT_TRUE(client.dma_map(kGuestAddress, kWindowSize, backing, 0));
  ASSERT_TRUE(client.dma_map(kGuestAddress + kWindowSize, kWindowSize, -1, 0));

  std::array<std::byte, kTransferSize> destination{};
  destination.fill(std::byte{0x5a});
  const std::array<std::byte, kTransferSize> before = destination;
  EXPECT_EQ(
      served.host().read_outcome(kGuestAddress + kWindowSize - kTransferSize / 2, destination),
      simdojo::DmaAccessOutcome::Faulted);
  EXPECT_EQ(destination, before)
      << "a failed physical read must not expose the prefix from the reachable window";

  ASSERT_EQ(::munmap(mapping, kWindowSize), 0);
  ::close(backing);
}

TEST(VfioDeviceHost, FailedWriteAcrossAnUnreachableWindowLeavesGuestMemoryUnchanged) {
  ServedDevice served;
  ASSERT_TRUE(served.start());
  rocjitsu::test::VfioUserClient client;
  ASSERT_TRUE(served.attach(client));

  constexpr uint64_t kGuestAddress = 0x2a0000;
  constexpr std::size_t kWindowSize = 0x1000;
  constexpr std::size_t kTransferSize = 16;
  const int backing = ::memfd_create("rj-vfu-test-atomic-write", 0);
  ASSERT_GE(backing, 0);
  ASSERT_EQ(::ftruncate(backing, kWindowSize), 0);
  void *mapping = ::mmap(nullptr, kWindowSize, PROT_READ | PROT_WRITE, MAP_SHARED, backing, 0);
  ASSERT_NE(mapping, MAP_FAILED);
  std::memset(mapping, 0x3c, kWindowSize);

  ASSERT_TRUE(client.dma_map(kGuestAddress, kWindowSize, backing, 0));
  ASSERT_TRUE(client.dma_map(kGuestAddress + kWindowSize, kWindowSize, -1, 0));

  const auto *bytes = static_cast<const std::byte *>(mapping);
  const std::array<std::byte, kTransferSize / 2> before = {
      bytes[kWindowSize - 8], bytes[kWindowSize - 7], bytes[kWindowSize - 6],
      bytes[kWindowSize - 5], bytes[kWindowSize - 4], bytes[kWindowSize - 3],
      bytes[kWindowSize - 2], bytes[kWindowSize - 1]};
  std::array<std::byte, kTransferSize> source{};
  source.fill(std::byte{0xc3});
  EXPECT_EQ(served.host().write_outcome(kGuestAddress + kWindowSize - kTransferSize / 2, source),
            simdojo::DmaAccessOutcome::Faulted);
  EXPECT_TRUE(
      std::ranges::equal(before, std::span(bytes + kWindowSize - before.size(), before.size())))
      << "a failed physical write must not modify the reachable window's prefix";

  ASSERT_EQ(::munmap(mapping, kWindowSize), 0);
  ::close(backing);
}

TEST(VfioDeviceHost, ReadsAcrossHundredsOfMappedWindows) {
  ServedDevice served;
  ASSERT_TRUE(served.start());
  rocjitsu::test::VfioUserClient client;
  ASSERT_TRUE(served.attach(client));

  constexpr uint64_t kGuestAddress = 0x400000;
  constexpr std::size_t kWindowSize = 0x1000;
  // One more than the former streaming threshold keeps highly fragmented
  // requests on the same all-or-nothing aggregate path as ordinary requests.
  constexpr std::size_t kWindowCount = 257;
  constexpr std::size_t kTransferSize = kWindowSize * kWindowCount;
  ScopedFd backing(::memfd_create("rj-vfu-test-many-windows", MFD_CLOEXEC));
  ASSERT_GE(backing.get(), 0);
  std::vector<std::byte> expected(kTransferSize, std::byte{0x69});
  for (std::size_t index = 0; index < kWindowCount; ++index) {
    std::memcpy(expected.data() + index * kWindowSize, &index, sizeof(index));
  }
  ASSERT_EQ(::pwrite(backing.get(), expected.data(), expected.size(), 0),
            static_cast<ssize_t>(expected.size()));

  for (std::size_t index = 0; index < kWindowCount; ++index) {
    ASSERT_TRUE(client.dma_map(kGuestAddress + index * kWindowSize, kWindowSize, backing.get(),
                               index * kWindowSize));
  }

  std::vector<std::byte> destination(kTransferSize);
  ASSERT_EQ(served.host().read_outcome(kGuestAddress, destination),
            simdojo::DmaAccessOutcome::Complete);
  EXPECT_EQ(destination, expected);

  constexpr uint64_t kLastWindow = kGuestAddress + kTransferSize - kWindowSize;
  ASSERT_TRUE(client.dma_unmap(kLastWindow, kWindowSize));
  ASSERT_TRUE(client.dma_map(kLastWindow, kWindowSize, -1, 0));
  std::ranges::fill(destination, std::byte{0xee});
  EXPECT_EQ(served.host().read_outcome(kGuestAddress, destination),
            simdojo::DmaAccessOutcome::Faulted);
  EXPECT_TRUE(
      std::ranges::all_of(destination, [](std::byte value) { return value == std::byte{0xee}; }));
}

TEST(VfioDeviceHost, KeepsCountWhenTheSameWindowIsSharedTwice) {
  ServedDevice served;
  ASSERT_TRUE(served.start());
  rocjitsu::test::VfioUserClient client;
  ASSERT_TRUE(served.attach(client));

  constexpr uint64_t kWindowSize = 0x1000;
  const int backing = ::memfd_create("rj-vfu-test-dup", 0);
  ASSERT_GE(backing, 0);
  ASSERT_EQ(::ftruncate(backing, kWindowSize), 0);

  ASSERT_TRUE(client.dma_map(0x300000, kWindowSize, backing, 0));
  (void)client.dma_map(0x300000, kWindowSize, backing, 0);

  EXPECT_EQ(served.device().mapped_regions(), 1u)
      << "one logical window must produce one device mapping";
  ::close(backing);
}

TEST(VfioDeviceHostLifecycle, PublishesCompletedDisconnectsAfterTrappedClientSessions) {
  ServedDevice served;
  ASSERT_TRUE(served.start());
  EXPECT_EQ(served.host().client_snapshot().completed_disconnects, 0u);
  EXPECT_FALSE(served.host().client_snapshot().attached);
  EXPECT_FALSE(served.host().client_snapshot().disconnect_in_progress);

  for (uint64_t expected_disconnects = 1; expected_disconnects <= 2; ++expected_disconnects) {
    {
      rocjitsu::test::VfioUserClient client;
      ASSERT_TRUE(served.attach(client));
      uint32_t regions = 0;
      uint32_t irqs = 0;
      ASSERT_TRUE(client.device_info(regions, irqs));
      const rocjitsu::VfioDeviceHost::ClientSnapshot attached = served.host().client_snapshot();
      EXPECT_TRUE(attached.attached);
      EXPECT_FALSE(attached.disconnect_in_progress);
      EXPECT_EQ(attached.completed_disconnects, expected_disconnects - 1);
    }

    rocjitsu::VfioDeviceHost::ClientSnapshot departed = served.host().client_snapshot();
    for (int attempt = 0; attempt < 500 && departed.completed_disconnects < expected_disconnects;
         ++attempt) {
      std::this_thread::sleep_for(std::chrono::milliseconds(10));
      departed = served.host().client_snapshot();
    }
    EXPECT_EQ(departed.completed_disconnects, expected_disconnects);
    EXPECT_FALSE(departed.attached);
    EXPECT_FALSE(departed.disconnect_in_progress);
  }

  served.stop_serving();
  EXPECT_EQ(served.host().client_snapshot().completed_disconnects, 2u)
      << "a requested serving stop must not count as another client disconnect";
}

/// @brief A trapped-only device that records the state at its first reset.
class ResetObservingDevice final : public simdojo::PciDevice {
public:
  struct Observation {
    simdojo::ResetKind kind;
    uint64_t active_generation;
    simdojo::PciTransportSession::State old_session_state;
  };

  explicit ResetObservingDevice(std::shared_future<void> reset_release = {},
                                bool fail_reset = false)
      : simdojo::PciDevice("reset-observer", kTestId), reset_release_(std::move(reset_release)),
        fail_reset_(fail_reset) {}

  [[nodiscard]] std::vector<simdojo::BarSpec> bars() const override {
    simdojo::BarSpec bar;
    bar.index = 0;
    bar.size = 4096;
    bar.mem = true;
    return {bar};
  }

  [[nodiscard]] int64_t bar_access(int, std::span<std::byte> bytes, uint64_t, bool write) override {
    if (!write) {
      std::ranges::fill(bytes, std::byte{0});
    }
    return static_cast<int64_t>(bytes.size());
  }

  void dma_map(const simdojo::DmaRegion &) override {}
  void dma_unmap(const simdojo::DmaRegion &) override {}

  util::Result reset(simdojo::ResetKind kind, util::DiagnosticEmitter diag = {}) override {
    if (recorded_.exchange(true)) {
      return util::Result::success();
    }
    // Cleanup may reset after a failed setup, before the test has captured a session.
    first_reset_.set_value({.kind = kind,
                            .active_generation = transport_session_generation(),
                            .old_session_state = watched_session_ != nullptr
                                                     ? watched_session_->state()
                                                     : simdojo::PciTransportSession::State::Open});
    if (reset_release_.valid()) {
      reset_release_.wait();
    }
    if (fail_reset_) {
      return diag.emit() << "injected reset failure";
    }
    return util::Result::success();
  }

  [[nodiscard]] std::shared_ptr<simdojo::PciTransportSession> current_session() const {
    return transport_session();
  }

  void watch_session(std::shared_ptr<simdojo::PciTransportSession> session) {
    watched_session_ = std::move(session);
  }

  [[nodiscard]] std::future<Observation> first_reset() { return first_reset_.get_future(); }

private:
  std::shared_ptr<simdojo::PciTransportSession> watched_session_;
  std::promise<Observation> first_reset_;
  std::atomic<bool> recorded_ = false;
  std::shared_future<void> reset_release_;
  bool fail_reset_;
};

class ScopedResetRelease {
public:
  explicit ScopedResetRelease(std::promise<void> &promise) : promise_(promise) {}
  ~ScopedResetRelease() { release(); }

  ScopedResetRelease(const ScopedResetRelease &) = delete;
  ScopedResetRelease &operator=(const ScopedResetRelease &) = delete;

  void release() {
    if (released_) {
      return;
    }
    promise_.set_value();
    released_ = true;
  }

private:
  std::promise<void> &promise_;
  bool released_ = false;
};

TEST(VfioDeviceHostLifecycle, FailedDisconnectResetStopsServingWithoutReportingCompletion) {
  rocjitsu::test::ScopedTempDirectory runtime;
  ASSERT_TRUE(initialize_runtime_directory(runtime, "rj-v-"));
  const std::string socket_path = std::format("{}/gpu.sock", runtime.path());
  ResetObservingDevice device({}, /*fail_reset=*/true);
  rocjitsu::VfioDeviceHost host(socket_path, device);
  ASSERT_TRUE(host.build());
  std::promise<rocjitsu::VfioDeviceHost::ServeResult> result;
  std::future<rocjitsu::VfioDeviceHost::ServeResult> finished = result.get_future();
  std::jthread serving([&](std::stop_token stop) { result.set_value(host.run(stop)); });
  std::shared_ptr<simdojo::PciTransportSession> old_session;
  {
    rocjitsu::test::VfioUserClient client;
    ASSERT_TRUE(client.connect(socket_path));
    uint32_t regions = 0;
    uint32_t irqs = 0;
    ASSERT_TRUE(client.device_info(regions, irqs));
    old_session = device.current_session();
    ASSERT_NE(old_session, nullptr);
  }
  ASSERT_EQ(finished.wait_for(std::chrono::seconds(3)), std::future_status::ready);
  EXPECT_EQ(finished.get(), rocjitsu::VfioDeviceHost::ServeResult::Failed);
  serving.join();
  const rocjitsu::VfioDeviceHost::ClientSnapshot snapshot = host.client_snapshot();
  EXPECT_FALSE(snapshot.attached);
  EXPECT_EQ(snapshot.completed_disconnects, 0u);
  EXPECT_EQ(device.current_session(), nullptr);
  EXPECT_FALSE(old_session->acquire());
}

TEST(VfioDeviceHostLifecycle, KeepsClosedSnapshotWhileDisconnectResetIsSlow) {
  rocjitsu::test::ScopedTempDirectory runtime;
  ASSERT_TRUE(initialize_runtime_directory(runtime, "rj-v-"));
  const std::string socket_path = std::format("{}/gpu.sock", runtime.path());
  std::promise<void> reset_release;
  ResetObservingDevice device(reset_release.get_future().share());
  std::future<ResetObservingDevice::Observation> reset_started = device.first_reset();
  rocjitsu::VfioDeviceHost host(socket_path, device);
  ASSERT_TRUE(host.build());
  std::jthread serving([&](std::stop_token stop) { (void)host.run(stop); });
  // Constructed after the serving thread so even a failed assertion releases
  // the reset before the thread's destructor joins it.
  ScopedResetRelease release_on_exit(reset_release);

  {
    rocjitsu::test::VfioUserClient client;
    ASSERT_TRUE(client.connect(socket_path));
    uint32_t regions = 0;
    uint32_t irqs = 0;
    ASSERT_TRUE(client.device_info(regions, irqs));
  }

  ASSERT_EQ(reset_started.wait_for(std::chrono::seconds(3)), std::future_status::ready);
  EXPECT_EQ(reset_started.get().kind, simdojo::ResetKind::LostConnection);
  const rocjitsu::VfioDeviceHost::ClientSnapshot draining = host.client_snapshot();
  EXPECT_FALSE(draining.attached);
  EXPECT_TRUE(draining.disconnect_in_progress);
  EXPECT_EQ(draining.completed_disconnects, 0u);

  release_on_exit.release();
  rocjitsu::VfioDeviceHost::ClientSnapshot completed = host.client_snapshot();
  for (int attempt = 0; attempt < 500 && completed.completed_disconnects == 0; ++attempt) {
    std::this_thread::sleep_for(std::chrono::milliseconds(10));
    completed = host.client_snapshot();
  }
  EXPECT_FALSE(completed.attached);
  EXPECT_FALSE(completed.disconnect_in_progress);
  EXPECT_EQ(completed.completed_disconnects, 1u);
  serving.request_stop();
  serving.join();
  host.detach();
}

// The library normally invokes its reset callback before returning ENOTCONN.
// This injects the raw errno path without that callback, while the first client
// is still connected.
TEST(VfioDeviceHostLifecycle, RawEnotconnRevokesAndResetsBeforeDetach) {
  using namespace std::chrono_literals;
  rocjitsu::test::ScopedTempDirectory runtime;
  ASSERT_TRUE(initialize_runtime_directory(runtime, "rj-v-"));
  const std::string socket_path = runtime.path() + "/v.sock";
  ResetObservingDevice device;
  auto first_reset = device.first_reset();
  rocjitsu::VfioDeviceHost host(socket_path, device);
  ASSERT_TRUE(host.build());
  // Keep the client open until the serving thread has joined so closing its
  // socket cannot trigger the library's normal lost-connection reset.
  rocjitsu::test::VfioUserClient client;
  auto serve_result = rocjitsu::VfioDeviceHost::ServeResult::Failed;
  std::jthread serving([&](std::stop_token stop) { serve_result = host.run(stop); });
  ASSERT_TRUE(client.connect(socket_path));
  ASSERT_TRUE(finish_protocol_request(client));
  const auto old_session = device.current_session();
  ASSERT_NE(old_session, nullptr);
  ASSERT_EQ(old_session->state(), simdojo::PciTransportSession::State::Open);
  device.watch_session(old_session);

  struct ArmedDisconnect {
    ArmedDisconnect() { run_ctx_fault_state.store(RunCtxFaultState::Armed); }
    ~ArmedDisconnect() { run_ctx_fault_state.store(RunCtxFaultState::Idle); }
  } disconnect;
  ASSERT_TRUE(finish_protocol_request(client));
  ASSERT_EQ(first_reset.wait_for(3s), std::future_status::ready);
  const auto observed = first_reset.get();
  EXPECT_EQ(run_ctx_fault_state.load(), RunCtxFaultState::Fired);
  EXPECT_EQ(observed.kind, simdojo::ResetKind::LostConnection);
  EXPECT_EQ(observed.active_generation, 0u);
  EXPECT_EQ(observed.old_session_state, simdojo::PciTransportSession::State::Revoked);
  EXPECT_EQ(device.transport_session_generation(), 0u);
  EXPECT_FALSE(old_session->acquire());

  serving.request_stop();
  serving.join();
  const auto snapshot = host.client_snapshot();
  EXPECT_FALSE(snapshot.attached);
  EXPECT_FALSE(snapshot.disconnect_in_progress);
  EXPECT_EQ(snapshot.completed_disconnects, 1u);
  EXPECT_EQ(serve_result, rocjitsu::VfioDeviceHost::ServeResult::Stopped);
}

TEST(VfioDeviceHost, DisarmingMsixSuppressesOnlyNotification) {
  rocjitsu::test::ScopedTempDirectory runtime;
  ASSERT_TRUE(initialize_runtime_directory(runtime, "rj-v-"));
  const std::string socket_path = runtime.path() + "/v.sock";
  MappedBarTestDevice device(/*with_msix=*/true);
  ASSERT_TRUE(device.usable());
  rocjitsu::VfioDeviceHost host(socket_path, device);
  ASSERT_TRUE(host.build());
  rocjitsu::test::VfioUserClient client;
  std::jthread serving([&host](std::stop_token stop) { (void)host.run(stop); });
  ASSERT_TRUE(client.connect(socket_path));
  ScopedFd event(::eventfd(0, EFD_NONBLOCK | EFD_CLOEXEC));
  ASSERT_GE(event.get(), 0);

  ASSERT_TRUE(client.arm_irq(VFIO_PCI_MSIX_IRQ_INDEX, event.get()));
  ASSERT_TRUE(host.trigger(0));
  eventfd_t count = 0;
  ASSERT_EQ(::eventfd_read(event.get(), &count), 0);
  EXPECT_EQ(count, 1u);

  ASSERT_TRUE(client.arm_irq(VFIO_PCI_MSIX_IRQ_INDEX, -1));
  EXPECT_TRUE(host.trigger(0));
  EXPECT_FALSE(host.trigger(1));
  pollfd pending{event.get(), POLLIN, 0};
  EXPECT_EQ(::poll(&pending, 1, 0), 0);

  ASSERT_TRUE(client.arm_irq(VFIO_PCI_MSIX_IRQ_INDEX, event.get()));
  ASSERT_TRUE(host.trigger(0));
  ASSERT_EQ(::eventfd_read(event.get(), &count), 0);
  EXPECT_EQ(count, 1u);
  serving.request_stop();
  serving.join();
  host.detach();
  EXPECT_FALSE(host.trigger(0));
  EXPECT_EQ(::poll(&pending, 1, 0), 0);
}

// MP1 15.0.8 host message port in the gfx1250 register BAR.
constexpr uint64_t kSmuMessage = (0x1ce00 + 0x68) * 4;
constexpr uint64_t kSmuResponse = kSmuMessage + 4;
constexpr uint64_t kSmuArg0 = kSmuMessage + 8;

// Model just the engine drain around the GPU's own MODE2 command. A bounded
// wait lets the serving thread release its lock even if completion regresses
// to running under that lock.
class InterruptDrainingGpu final : public simdojo::PciDevice {
public:
  explicit InterruptDrainingGpu(rocjitsu::GpuPciDevice &gpu)
      : simdojo::PciDevice("draining-gpu", kTestId), gpu_(gpu) {}

  [[nodiscard]] std::vector<simdojo::BarSpec> bars() const override { return gpu_.bars(); }
  [[nodiscard]] simdojo::InterruptSpec interrupts() const override { return gpu_.interrupts(); }
  void dma_map(const simdojo::DmaRegion &region) override { gpu_.dma_map(region); }
  void dma_unmap(const simdojo::DmaRegion &region) override { gpu_.dma_unmap(region); }

  [[nodiscard]] int64_t bar_access(int bar, std::span<std::byte> buf, uint64_t offset,
                                   bool write) override {
    return gpu_.bar_access(bar, buf, offset, write);
  }

  int64_t begin_bar_access(int bar, std::span<std::byte> buf, uint64_t offset, bool write,
                           std::function<void()> &completion) override {
    using namespace std::chrono_literals;
    const int64_t serviced = gpu_.begin_bar_access(bar, buf, offset, write, completion);
    if (!write || offset != kSmuMessage || !completion) {
      return serviced;
    }

    // Admit the operation while the BAR callback holds the serving lock.
    // Its trigger on another thread needs that very lock to signal the guest.
    std::promise<void> admission;
    auto admitted = admission.get_future();
    engine_ = std::async(std::launch::async, [this, admission = std::move(admission)]() mutable {
      auto transport = acquire_transport();
      admission.set_value();
      return transport && transport.trigger(0);
    });
    if (admitted.wait_for(3s) != std::future_status::ready) {
      return -1;
    }

    completion = [this, reset = std::move(completion)] {
      ASSERT_EQ(engine_.wait_for(3s), std::future_status::ready)
          << "The admitted IRQ could not drain during MODE2 completion";
      ASSERT_TRUE(engine_.get());
      std::array<std::byte, 4> response{};
      ASSERT_EQ(gpu_.bar_access(rocjitsu::GpuPciDevice::kRegisterBar, response, kSmuResponse,
                                /*write=*/false),
                4);
      EXPECT_EQ(std::bit_cast<uint32_t>(response), 0u);
      reset();
    };
    return serviced;
  }

private:
  rocjitsu::GpuPciDevice &gpu_;
  std::future<bool> engine_;
};

TEST(VfioDeviceHost, GpuAccessesUseTheCurrentEnabledLocalDoorbellBar) {
  using rocjitsu::GpuPciDevice;
  using simdojo::DmaAccessOutcome;
  rocjitsu::config::KfdDeviceConfig config;
  config.gfx_target_version = 90500;
  config.device_id = 0x75a0;
  config.local_mem_size = 16 * 1024 * 1024;
  simdojo::SimulationEngine engine({.num_threads = 1});
  auto bus = std::make_unique<simdojo::CompositeComponent>("pci");
  auto gpu = std::make_unique<GpuPciDevice>("gpu", rocjitsu::gpu_pci_spec_from_config(config, {}),
                                            nullptr);
  ASSERT_TRUE(gpu->usable());
  auto &device = *gpu;
  bus->add_child(std::move(gpu));
  engine.topology().set_root(std::move(bus));
  ASSERT_TRUE(engine.create().succeeded());
  rocjitsu::test::ScopedTempDirectory runtime;
  ASSERT_TRUE(initialize_runtime_directory(runtime, "rj-v-"));
  const std::string socket = runtime.path() + "/v.sock";
  rocjitsu::VfioDeviceHost host(socket, device);
  ASSERT_TRUE(host.build());
  std::jthread serving([&](std::stop_token stop) { (void)host.run(stop); });
  rocjitsu::test::VfioUserClient client;
  ASSERT_TRUE(client.connect(socket));
  const auto configure = [&](uint64_t address, bool enabled) {
    const auto low = std::bit_cast<std::array<std::byte, 4>>(static_cast<uint32_t>(address) | 0xcu);
    const auto high = std::bit_cast<std::array<std::byte, 4>>(static_cast<uint32_t>(address >> 32));
    const auto command =
        std::bit_cast<std::array<std::byte, 2>>(static_cast<uint16_t>(enabled ? 2 : 0));
    return client.region_write(VFU_PCI_DEV_CFG_REGION_IDX, 0x18, low) &&
           client.region_write(VFU_PCI_DEV_CFG_REGION_IDX, 0x1c, high) &&
           client.region_write(VFU_PCI_DEV_CFG_REGION_IDX, 4, command) &&
           finish_protocol_request(client);
  };
  constexpr uint64_t kBase = 0xc0c0000000;
  constexpr uint64_t kOffset = 0x4800;
  constexpr uint64_t kAddress = kBase + kOffset;
  const auto data = std::bit_cast<std::array<std::byte, 8>>(uint64_t{0x12345678'98765432});
  const std::array<std::byte, 8> zeros{};
  std::array<std::byte, 8> observed{};
  ASSERT_TRUE(configure(kBase, false));
  EXPECT_EQ(host.write_outcome(kAddress, data), DmaAccessOutcome::Faulted);
  ASSERT_TRUE(configure(kBase, true));
  EXPECT_EQ(host.write_outcome(kAddress + 1, data), DmaAccessOutcome::Faulted);
  EXPECT_EQ(host.write_outcome(kAddress, std::span(data).first(4)), DmaAccessOutcome::Complete);
  // The PCI function is the sole event source. A store to its shadow alone
  // would leave the engine quiescent here.
  ASSERT_TRUE(engine.step());
  EXPECT_EQ(host.write_outcome(kAddress, data), DmaAccessOutcome::Complete);
  ASSERT_TRUE(engine.step());
  ASSERT_TRUE(client.region_read(GpuPciDevice::kDoorbellBar, kOffset, observed));
  EXPECT_EQ(observed, data);
  observed = {};
  EXPECT_EQ(host.read_outcome(kAddress, observed), DmaAccessOutcome::Complete);
  EXPECT_EQ(observed, data);
  EXPECT_EQ(host.compare_exchange(kAddress, 8, 0, 42).outcome, DmaAccessOutcome::Faulted);

  // An ordinary IOVA still targets its DMA mapping even when the guest
  // assigns a colliding bus address to the doorbell BAR.
  ScopedFd ram(::memfd_create("rj-doorbell-overlap", 0));
  ASSERT_GE(ram.get(), 0);
  ASSERT_EQ(::ftruncate(ram.get(), 4096), 0);
  ASSERT_TRUE(client.dma_map(kBase + 0x4000, 4096, ram.get(), 0));
  ASSERT_TRUE(finish_protocol_request(client));
  ASSERT_EQ(host.write_outcome(kAddress, zeros), DmaAccessOutcome::Complete);
  ASSERT_TRUE(client.region_read(GpuPciDevice::kDoorbellBar, kOffset, observed));
  EXPECT_EQ(observed, data);
  ASSERT_TRUE(client.dma_unmap(kBase + 0x4000, 4096));
  ASSERT_TRUE(finish_protocol_request(client));

  // A descriptorless read-only map that lacks a peer route is still a
  // client-owned interval. BAR programming cannot grant write permission.
  ASSERT_TRUE(client.dma_map(kBase + 0x4000, 4096, -1, 0, false));
  ASSERT_TRUE(finish_protocol_request(client));
  EXPECT_EQ(host.write_outcome(kAddress, zeros), DmaAccessOutcome::Faulted);
  ASSERT_TRUE(client.region_read(GpuPciDevice::kDoorbellBar, kOffset, observed));
  EXPECT_EQ(observed, data);
  ASSERT_TRUE(client.dma_unmap(kBase + 0x4000, 4096));
  ASSERT_TRUE(finish_protocol_request(client));
  EXPECT_EQ(host.write_outcome(kAddress, data), DmaAccessOutcome::Complete);

  ASSERT_TRUE(configure(kBase + 0x100000000, true));
  EXPECT_EQ(host.write_outcome(kAddress, zeros), DmaAccessOutcome::Faulted);
  ASSERT_TRUE(client.region_read(GpuPciDevice::kDoorbellBar, kOffset, observed));
  EXPECT_EQ(observed, data);
  EXPECT_EQ(host.write_outcome(kAddress + 0x100000000, zeros), DmaAccessOutcome::Complete);
  ASSERT_TRUE(client.region_read(GpuPciDevice::kDoorbellBar, kOffset, observed));
  EXPECT_EQ(observed, zeros);
}

TEST(VfioDeviceHost, GpuAccessesItsOwnVramAndRegisterApertures) {
  using rocjitsu::GpuPciDevice;
  using simdojo::DmaAccessOutcome;
  rocjitsu::config::KfdDeviceConfig config;
  config.gfx_target_version = 120500;
  config.device_id = kTestId.device;
  config.local_mem_size = 16 * 1024 * 1024;
  rocjitsu::SoC soc("soc", nullptr, rocjitsu::IsaFamily::Cdna5);
  GpuPciDevice gpu("gpu", rocjitsu::gpu_pci_spec_from_config(config, {}), nullptr, &soc);
  ASSERT_TRUE(gpu.usable());
  auto runtime = make_runtime_directory("rj-v-");
  const std::string socket = runtime.path() + "/v.sock";
  rocjitsu::VfioDeviceHost host(socket, gpu);
  ASSERT_TRUE(host.build());
  std::jthread serving([&](std::stop_token stop) { (void)host.run(stop); });
  rocjitsu::test::VfioUserClient client;
  ASSERT_TRUE(client.connect(socket));
  constexpr uint64_t kVram = 0x38'0000'0000;
  constexpr uint32_t kRegisters = 0xc0000000;
  const auto vram_low = std::bit_cast<std::array<std::byte, 4>>(static_cast<uint32_t>(kVram) | 0xc);
  const auto vram_high =
      std::bit_cast<std::array<std::byte, 4>>(static_cast<uint32_t>(kVram >> 32));
  const auto reg_base = std::bit_cast<std::array<std::byte, 4>>(kRegisters);
  constexpr uint32_t kMsix = 0xa0000000;
  const auto msix_base = std::bit_cast<std::array<std::byte, 4>>(kMsix);
  const auto enable = std::bit_cast<std::array<std::byte, 2>>(uint16_t{2});
  ASSERT_TRUE(client.region_write(VFU_PCI_DEV_CFG_REGION_IDX, 0x10, vram_low));
  ASSERT_TRUE(client.region_write(VFU_PCI_DEV_CFG_REGION_IDX, 0x14, vram_high));
  ASSERT_TRUE(client.region_write(VFU_PCI_DEV_CFG_REGION_IDX, 0x24, reg_base));
  ASSERT_TRUE(client.region_write(VFU_PCI_DEV_CFG_REGION_IDX, 0x20, msix_base));
  ASSERT_TRUE(client.region_write(VFU_PCI_DEV_CFG_REGION_IDX, 0x04, enable));
  ASSERT_TRUE(finish_protocol_request(client));

  std::array<std::byte, 64> wave_data{};
  for (std::size_t i = 0; i < wave_data.size(); ++i) {
    wave_data[i] = static_cast<std::byte>(i + 1);
  }
  ASSERT_EQ(host.write_outcome(kVram + 0x123, wave_data), DmaAccessOutcome::Complete);
  std::array<std::byte, 8> lane{};
  ASSERT_EQ(gpu.bar_access(GpuPciDevice::kVramBar, lane, 0x123, false), 8);
  EXPECT_TRUE(std::ranges::equal(lane, std::span(wave_data).first(lane.size())));
  std::array<std::byte, 64> readback{};
  ASSERT_EQ(host.read_outcome(kVram + 0x123, readback), DmaAccessOutcome::Complete);
  EXPECT_EQ(readback, wave_data);
  constexpr uint64_t word = kVram + 0x80;
  const auto epoch = [&] { return soc.cache_coherence()->current_local_line_epoch(0x80); };
  const auto before = epoch();
  ASSERT_EQ(host.atomic_store(word, 8, 0x123456789abcdef0), DmaAccessOutcome::Complete);
  const auto stored = epoch();
  EXPECT_NE(stored, before);
  const auto load = host.atomic_load(word, 2);
  ASSERT_EQ(load.outcome, DmaAccessOutcome::Complete);
  EXPECT_EQ(load.value, 0xdef0u);
  EXPECT_EQ(epoch(), stored);
  const auto miss = host.compare_exchange(word, 8, 1, 2);
  ASSERT_EQ(miss.outcome, DmaAccessOutcome::Complete);
  EXPECT_FALSE(miss.exchanged);
  EXPECT_EQ(miss.observed, 0x123456789abcdef0u);
  EXPECT_EQ(epoch(), stored);
  const auto hit = host.compare_exchange(word, 8, miss.observed, 2);
  ASSERT_EQ(hit.outcome, DmaAccessOutcome::Complete);
  EXPECT_TRUE(hit.exchanged);
  EXPECT_NE(epoch(), stored);
  ASSERT_EQ(gpu.bar_access(GpuPciDevice::kVramBar, lane, 0x80, false), 8);
  EXPECT_EQ(std::bit_cast<uint64_t>(lane), 2u);
  EXPECT_EQ(host.atomic_load(word + 1, 4).outcome, DmaAccessOutcome::Malformed);
  EXPECT_EQ(host.atomic_store(kRegisters, 4, 3), DmaAccessOutcome::Faulted);
  // Refuse an access straddling the base before changing any aperture bytes.
  EXPECT_EQ(host.write_outcome(kVram - 1, wave_data), DmaAccessOutcome::Faulted);
  ASSERT_EQ(host.read_outcome(kVram, readback), DmaAccessOutcome::Complete);
  EXPECT_EQ(readback, (std::array<std::byte, 64>{}));

  // The VMM owns its live vector table and PBA. Ordinary bytes of the
  // trapped aperture still reach the device.
  EXPECT_EQ(host.read_outcome(kMsix + GpuPciDevice::kMsixTableOffset, lane),
            DmaAccessOutcome::Faulted);
  EXPECT_EQ(host.write_outcome(kMsix + GpuPciDevice::kMsixPendingOffset, lane),
            DmaAccessOutcome::Faulted);
  EXPECT_EQ(host.write_outcome(kMsix + 0x100, lane), DmaAccessOutcome::Complete);
  std::array<std::byte, 8> msix_read{};
  ASSERT_TRUE(client.region_read(GpuPciDevice::kMsixBar, 0x100, msix_read));
  EXPECT_EQ(msix_read, lane);

  const auto version = std::bit_cast<std::array<std::byte, 4>>(uint32_t{4});
  const auto reset = std::bit_cast<std::array<std::byte, 4>>(uint32_t{3});
  const auto mode2 = std::bit_cast<std::array<std::byte, 4>>(uint32_t{2});
  std::array<std::byte, 4> response{};
  ASSERT_EQ(host.write_outcome(kRegisters + kSmuMessage, version), DmaAccessOutcome::Complete);
  ASSERT_EQ(host.read_outcome(kRegisters + kSmuResponse, response), DmaAccessOutcome::Complete);
  EXPECT_EQ(std::bit_cast<uint32_t>(response), 1u);

  // Pause the serving thread to keep the first invalidation posted. A
  // second write to the same engine must wait until the first ACK is visible.
  serving.request_stop();
  serving.join();
  constexpr uint64_t kRequest = kRegisters + (0x1260 + 0x1657) * 4;
  constexpr uint64_t kAck = kRegisters + (0x1260 + 0x1669) * 4;
  const auto vmids = std::bit_cast<std::array<std::byte, 4>>(uint32_t{2});
  ASSERT_EQ(host.write_outcome(kRequest, vmids), DmaAccessOutcome::Complete);
  EXPECT_EQ(host.write_outcome(kRequest, vmids), DmaAccessOutcome::Unavailable);
  ASSERT_EQ(host.read_outcome(kAck, response), DmaAccessOutcome::Complete);
  EXPECT_EQ(std::bit_cast<uint32_t>(response) & 2u, 0u);
  serving = std::jthread([&](std::stop_token stop) { (void)host.run(stop); });
  // Client readback also orders the earlier GPU command before its reply.
  ASSERT_TRUE(client.region_read(GpuPciDevice::kRegisterBar, kAck - kRegisters, response));
  EXPECT_EQ(std::bit_cast<uint32_t>(response) & 2u, 2u);

  ASSERT_EQ(host.write_outcome(kRegisters + kSmuArg0, mode2), DmaAccessOutcome::Complete);
  ASSERT_EQ(host.write_outcome(kRegisters + kSmuMessage, reset), DmaAccessOutcome::Complete);
  // Poll from the GPU side. The serving thread must finish the posted reset
  // even when the guest sends no further VFIO-user requests.
  response = {};
  const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(3);
  do {
    const auto result = host.read_outcome(kRegisters + kSmuResponse, response);
    if (result == DmaAccessOutcome::Complete && std::bit_cast<uint32_t>(response) == 1u) {
      break;
    }
    ASSERT_TRUE(result == DmaAccessOutcome::Complete || result == DmaAccessOutcome::Unavailable);
    std::this_thread::yield();
  } while (std::chrono::steady_clock::now() < deadline);
  EXPECT_EQ(std::bit_cast<uint32_t>(response), 1u);
}

TEST(VfioDeviceHostLifecycle, BarCompletionLetsAnEngineDeliverItsLastInterrupt) {
  rocjitsu::config::KfdDeviceConfig config;
  config.gfx_target_version = 120500;
  config.device_id = kTestId.device;
  config.local_mem_size = 16 * 1024 * 1024;
  rocjitsu::GpuPciDevice gpu("gpu", rocjitsu::gpu_pci_spec_from_config(config, {}), nullptr);
  ASSERT_TRUE(gpu.usable());
  InterruptDrainingGpu device(gpu);
  rocjitsu::test::ScopedTempDirectory runtime;
  ASSERT_TRUE(initialize_runtime_directory(runtime, "rj-v-"));
  const std::string socket_path = runtime.path() + "/v.sock";
  rocjitsu::VfioDeviceHost host(socket_path, device);
  ASSERT_TRUE(host.build());
  rocjitsu::test::VfioUserClient client;
  std::jthread serving([&host](std::stop_token stop) { (void)host.run(stop); });
  ASSERT_TRUE(client.connect(socket_path));
  ScopedFd event(::eventfd(0, EFD_NONBLOCK | EFD_CLOEXEC));
  ASSERT_GE(event.get(), 0);
  ASSERT_TRUE(client.arm_irq(VFIO_PCI_MSIX_IRQ_INDEX, event.get()));

  const auto mode2 = std::bit_cast<std::array<std::byte, 4>>(uint32_t{2});
  const auto driver_reset = std::bit_cast<std::array<std::byte, 4>>(uint32_t{3});
  ASSERT_TRUE(client.region_write(VFU_PCI_DEV_BAR5_REGION_IDX, kSmuArg0, mode2));
  ASSERT_TRUE(client.region_write(VFU_PCI_DEV_BAR5_REGION_IDX, kSmuMessage, driver_reset));
  std::array<std::byte, 4> response{};
  ASSERT_TRUE(client.region_read(VFU_PCI_DEV_BAR5_REGION_IDX, kSmuResponse, response));
  EXPECT_EQ(std::bit_cast<uint32_t>(response), 1u);
  eventfd_t count = 0;
  ASSERT_EQ(::eventfd_read(event.get(), &count), 0);
  EXPECT_EQ(count, 1u);
}

} // namespace
