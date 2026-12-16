// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#include "scoped_temp.h"

#include "rocjitsu/vm/amdgpu/gpu_vm.h"
#include "rocjitsu/vm/amdgpu/pci/scratch_pci_device.h"
#include "rocjitsu/vmm/vfu/vfio_device_host.h"

#include <gtest/gtest.h>

#include <poll.h>
#include <sys/mman.h>
#include <sys/socket.h>
#include <sys/un.h>
#include <unistd.h>

#include <array>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <mutex>
#include <optional>
#include <span>
#include <stop_token>
#include <string>
#include <thread>
#include <vector>

namespace {

using rocjitsu::VfioDeviceHost;

constexpr simdojo::PciId kTestId = {.vendor = 0x1002,
                                    .device = 0x1250,
                                    .subsys_vendor = 0x1002,
                                    .subsys = 0x0000,
                                    .cls = 0x12,
                                    .subcls = 0x00,
                                    .prog_if = 0x00,
                                    .revision = 0x00};

/// @brief Where the client announces another device's BAR, and how much of it.
constexpr uint64_t kPeerBar = 0x280000000;
constexpr uint64_t kPeerBarLength = 0x4000;
/// @brief A doorbell in that BAR.
constexpr uint64_t kDoorbell = kPeerBar + 0x1008;

/// @brief A second window, announced with a descriptor and FILE_IO access.
constexpr uint64_t kFileIoWindow = 0x290000000;
constexpr uint64_t kFileIoWindowLength = 0x1000;

/// @brief How long either side is given to answer.
/// @details Only a side that never answers runs into it.
constexpr std::chrono::seconds kDeadline{30};

// The parts of the vfio-user wire format a client needs here, as the
// specification lays them out.
constexpr uint16_t kCmdVersion = 1;
constexpr uint16_t kCmdDmaMap = 2;
constexpr uint16_t kCmdDmaWrite = 12;
constexpr uint32_t kFlagReply = 0x1;
constexpr uint32_t kFlagError = 0x20;
constexpr uint32_t kDmaRegionRead = 1U << 0;
constexpr uint32_t kDmaRegionWrite = 1U << 1;
constexpr uint32_t kDmaRegionFileIo = 1U << 3;

struct [[gnu::packed]] Header {
  uint16_t msg_id;
  uint16_t cmd;
  uint32_t msg_size;
  uint32_t flags;
  uint32_t error_no;
};

struct [[gnu::packed]] Version {
  uint16_t major;
  uint16_t minor;
};

struct [[gnu::packed]] DmaMap {
  uint32_t argsz;
  uint32_t flags;
  uint64_t offset;
  uint64_t addr;
  uint64_t size;
};

struct [[gnu::packed]] DmaAccess {
  uint64_t addr;
  uint64_t count;
};

/// @brief A store the server asked the client to perform.
struct Store {
  uint64_t addr = 0;
  std::vector<std::byte> bytes;
};

/// @brief A vfio-user client that announces one window without a descriptor
/// and performs, or refuses, the stores the server sends for it.
class Client {
public:
  ~Client() {
    answering_.request_stop();
    if (answerer_.joinable()) {
      answerer_.join();
    }
    if (fd_ >= 0) {
      (void)::close(fd_);
    }
  }

  /// @brief Connect to @p socket_path and negotiate the protocol version.
  [[nodiscard]] testing::AssertionResult connect(const std::string &socket_path) {
    fd_ = ::socket(AF_UNIX, SOCK_STREAM, 0);
    if (fd_ < 0) {
      return testing::AssertionFailure() << "socket: " << std::strerror(errno);
    }
    sockaddr_un address{};
    address.sun_family = AF_UNIX;
    if (socket_path.size() >= sizeof(address.sun_path)) {
      return testing::AssertionFailure() << socket_path << " is too long for a socket";
    }
    std::memcpy(address.sun_path, socket_path.data(), socket_path.size());
    if (::connect(fd_, reinterpret_cast<const sockaddr *>(&address), sizeof(address)) != 0) {
      return testing::AssertionFailure() << "connect: " << std::strerror(errno);
    }
    const Version version{.major = 0, .minor = 1};
    return command(kCmdVersion, std::as_bytes(std::span(&version, 1)));
  }

  /// @brief Announce [@p addr, @p addr + @p size) with no descriptor behind it.
  [[nodiscard]] testing::AssertionResult announce(uint64_t addr, uint64_t size) {
    const DmaMap map{.argsz = sizeof(DmaMap),
                     .flags = kDmaRegionRead | kDmaRegionWrite,
                     .offset = 0,
                     .addr = addr,
                     .size = size};
    return command(kCmdDmaMap, std::as_bytes(std::span(&map, 1)));
  }

  /// @brief Announce [@p addr, @p addr + @p size) as FILE_IO, backed by @p fd.
  /// @details Unlike announce(), a real descriptor stands behind this window;
  /// a well-behaved server services it with pread()/pwrite() rather than a
  /// protocol message. @p fd is duplicated into the message and is still the
  /// caller's to close either way.
  [[nodiscard]] testing::AssertionResult announce_file_io(uint64_t addr, uint64_t size, int fd) {
    const DmaMap map{.argsz = sizeof(DmaMap),
                     .flags = kDmaRegionRead | kDmaRegionWrite | kDmaRegionFileIo,
                     .offset = 0,
                     .addr = addr,
                     .size = size};
    return command_with_fd(kCmdDmaMap, std::as_bytes(std::span(&map, 1)), fd);
  }

  /// @brief Answer the server's stores on another thread from here on.
  void answer_stores() {
    answerer_ = std::thread([this] { answer(answering_.get_token()); });
  }

  /// @brief Refuse every store from here on with @p error_no, as a client
  /// does for an address it cannot write. The value is the client's content,
  /// not a signal about the connection: it is answered in a well-formed
  /// reply and can be any value the client chooses, including one a POSIX
  /// errno header also defines for something else entirely.
  void refuse_stores(int error_no = ENODEV) {
    refuse_error_no_.store(error_no, std::memory_order_release);
    refusing_.store(true, std::memory_order_release);
  }

  /// @brief Close the connection on the next store instead of answering it.
  /// @details The server finds it lost the next time it reads, and resets.
  void hang_up_on_stores() { hanging_up_.store(true, std::memory_order_release); }

  /// @brief Receive the next store and never answer it or close the
  /// connection, as a client that paused (not disconnected) would. The store
  /// stays in progress.
  void stall_on_stores() { stalling_.store(true, std::memory_order_release); }

  /// @brief Instead of answering the next store, send the server a command
  /// of its own: what crosses a store's reply on a socket without
  /// twin_socket, without needing a second request in flight. The server
  /// answers the command like any other and the store stays in progress.
  void cross_replies_with_a_command() { crossing_.store(true, std::memory_order_release); }

  /// @brief The stores performed so far, oldest first.
  [[nodiscard]] std::vector<Store> performed() const {
    const std::lock_guard lock(mutex_);
    return performed_;
  }

  /// @brief How many stores were asked for, performed or not.
  [[nodiscard]] std::size_t asked() const {
    const std::lock_guard lock(mutex_);
    return asked_;
  }

private:
  [[nodiscard]] bool wait_readable(std::chrono::milliseconds timeout) const {
    pollfd wait{.fd = fd_, .events = POLLIN, .revents = 0};
    return ::poll(&wait, 1, static_cast<int>(timeout.count())) == 1;
  }

  [[nodiscard]] bool receive(std::span<std::byte> into) const {
    std::size_t done = 0;
    while (done < into.size()) {
      if (!wait_readable(kDeadline)) {
        return false;
      }
      const ssize_t got = ::recv(fd_, into.data() + done, into.size() - done, 0);
      if (got <= 0) {
        return false;
      }
      done += static_cast<std::size_t>(got);
    }
    return true;
  }

  [[nodiscard]] bool send(const Header &header, std::span<const std::byte> body) const {
    std::vector<std::byte> message(sizeof(header) + body.size());
    std::memcpy(message.data(), &header, sizeof(header));
    if (!body.empty()) {
      std::memcpy(message.data() + sizeof(header), body.data(), body.size());
    }
    return ::send(fd_, message.data(), message.size(), MSG_NOSIGNAL) ==
           static_cast<ssize_t>(message.size());
  }

  /// @brief Like send(), with @p fd attached as an SCM_RIGHTS ancillary message.
  [[nodiscard]] bool send_with_fd(const Header &header, std::span<const std::byte> body,
                                  int fd) const {
    std::vector<std::byte> message(sizeof(header) + body.size());
    std::memcpy(message.data(), &header, sizeof(header));
    if (!body.empty()) {
      std::memcpy(message.data() + sizeof(header), body.data(), body.size());
    }
    iovec iov{.iov_base = message.data(), .iov_len = message.size()};
    alignas(cmsghdr) std::array<std::byte, CMSG_SPACE(sizeof(fd))> control{};
    msghdr msg{.msg_name = nullptr,
               .msg_namelen = 0,
               .msg_iov = &iov,
               .msg_iovlen = 1,
               .msg_control = control.data(),
               .msg_controllen = control.size(),
               .msg_flags = 0};
    cmsghdr *cmsg = CMSG_FIRSTHDR(&msg);
    cmsg->cmsg_level = SOL_SOCKET;
    cmsg->cmsg_type = SCM_RIGHTS;
    cmsg->cmsg_len = CMSG_LEN(sizeof(fd));
    std::memcpy(CMSG_DATA(cmsg), &fd, sizeof(fd));
    return ::sendmsg(fd_, &msg, MSG_NOSIGNAL) == static_cast<ssize_t>(message.size());
  }

  [[nodiscard]] testing::AssertionResult command(uint16_t cmd, std::span<const std::byte> body) {
    const Header header{.msg_id = next_id_++,
                        .cmd = cmd,
                        .msg_size = static_cast<uint32_t>(sizeof(Header) + body.size()),
                        .flags = 0,
                        .error_no = 0};
    if (!send(header, body)) {
      return testing::AssertionFailure() << "cannot send command " << cmd;
    }
    return reply_to(cmd, header.msg_id);
  }

  [[nodiscard]] testing::AssertionResult command_with_fd(uint16_t cmd, std::span<const std::byte> body,
                                                         int fd) {
    const Header header{.msg_id = next_id_++,
                        .cmd = cmd,
                        .msg_size = static_cast<uint32_t>(sizeof(Header) + body.size()),
                        .flags = 0,
                        .error_no = 0};
    if (!send_with_fd(header, body, fd)) {
      return testing::AssertionFailure() << "cannot send command " << cmd << " with an fd";
    }
    return reply_to(cmd, header.msg_id);
  }

  [[nodiscard]] testing::AssertionResult reply_to(uint16_t cmd, uint16_t msg_id) {
    Header reply{};
    if (!receive(std::as_writable_bytes(std::span(&reply, 1))) || reply.msg_size < sizeof(Header)) {
      return testing::AssertionFailure() << "no reply to command " << cmd;
    }
    std::vector<std::byte> rest(reply.msg_size - sizeof(Header));
    if (!receive(rest)) {
      return testing::AssertionFailure() << "short reply to command " << cmd;
    }
    if ((reply.flags & kFlagReply) == 0 || reply.msg_id != msg_id) {
      return testing::AssertionFailure() << "command " << cmd << " was answered by something else";
    }
    if ((reply.flags & kFlagError) != 0) {
      return testing::AssertionFailure()
             << "command " << cmd << " failed: " << std::strerror(static_cast<int>(reply.error_no));
    }
    return testing::AssertionSuccess();
  }

  void answer(const std::stop_token &stop) {
    while (!stop.stop_requested()) {
      if (!wait_readable(std::chrono::milliseconds(20))) {
        continue;
      }
      Header header{};
      if (!receive(std::as_writable_bytes(std::span(&header, 1))) ||
          header.msg_size < sizeof(Header)) {
        return;
      }
      std::vector<std::byte> body(header.msg_size - sizeof(Header));
      if (!receive(body)) {
        return;
      }
      Header reply{.msg_id = header.msg_id,
                   .cmd = header.cmd,
                   .msg_size = sizeof(Header),
                   .flags = kFlagReply,
                   .error_no = 0};
      DmaAccess access{};
      const bool is_store = header.cmd == kCmdDmaWrite && body.size() >= sizeof(access);
      if (is_store) {
        std::memcpy(&access, body.data(), sizeof(access));
      }
      const bool refuses = is_store && refusing_.load(std::memory_order_acquire);
      const bool performs = is_store && body.size() == sizeof(access) + access.count && !refuses;
      const bool hangs_up = is_store && hanging_up_.load(std::memory_order_acquire);
      const bool stalls = is_store && stalling_.load(std::memory_order_acquire);
      const bool crosses = is_store && crossing_.load(std::memory_order_acquire);
      {
        const std::lock_guard lock(mutex_);
        asked_ += is_store ? 1 : 0;
        if (performs && !hangs_up && !stalls) {
          performed_.push_back(
              {.addr = access.addr,
               .bytes = {body.begin() + static_cast<std::ptrdiff_t>(sizeof(access)), body.end()}});
        }
      }
      if (stalls) {
        // Neither a reply nor a close: the socket stays open and silent,
        // same as a client that paused rather than one that left.
        return;
      }
      if (crosses) {
        // A command, not a reply: what a real command crossing the store's
        // reply looks like to the server. No reply to the store follows; there
        // is nothing left to answer sensibly with once this has gone out.
        const Header rogue{.msg_id = next_id_++,
                           .cmd = kCmdVersion,
                           .msg_size = sizeof(Header),
                           .flags = 0,
                           .error_no = 0};
        (void)send(rogue, {});
        return;
      }
      if (hangs_up) {
        // The descriptor stays open for the destructor to close.
        (void)::shutdown(fd_, SHUT_RDWR);
        return;
      }
      if (!performs) {
        reply.flags |= kFlagError;
        reply.error_no = refuses ? refuse_error_no_.load(std::memory_order_acquire) : ENODEV;
        (void)send(reply, {});
        continue;
      }
      reply.msg_size += sizeof(access);
      (void)send(reply, std::as_bytes(std::span(&access, 1)));
    }
  }

  int fd_ = -1;
  uint16_t next_id_ = 1;
  std::atomic<bool> refusing_{false};
  std::atomic<int> refuse_error_no_{ENODEV};
  std::atomic<bool> hanging_up_{false};
  std::atomic<bool> stalling_{false};
  std::atomic<bool> crossing_{false};
  mutable std::mutex mutex_;
  std::vector<Store> performed_;
  std::size_t asked_ = 0;
  std::stop_source answering_;
  std::thread answerer_;
};

/// @brief What a GPU's address space is to the host: every address is itself, and
/// a store the host can defer is deferred to it.
/// @details Stands in for the translator and physical-memory pair the GPU model
/// puts between a worker thread and the host, so a store reaches
/// VfioDeviceHost::prepare_peer_write() the way it does in the server, through
/// GpuVmAccess and its token. Everything the host declines is a fault.
class HostMemory final : public rocjitsu::amdgpu::AddressSpaceTranslator,
                         public rocjitsu::amdgpu::PhysicalMemoryAccess {
public:
  explicit HostMemory(VfioDeviceHost &host) : host_(host) {}

  [[nodiscard]] rocjitsu::amdgpu::VmTranslationResult
  translate(uint64_t address, std::size_t size, rocjitsu::amdgpu::VmAccessKind) const override {
    return {.outcome = rocjitsu::amdgpu::VmAccessOutcome::Complete,
            .translation = {.domain = rocjitsu::amdgpu::VmMemoryDomain::System,
                            .address = address,
                            .contiguous_bytes = size,
                            .permissions = {.readable = true, .writable = true, .executable = true}}};
  }

  [[nodiscard]] std::optional<rocjitsu::amdgpu::VmTransferToken> prepare_deferred_write(
      rocjitsu::amdgpu::PhysicalMemoryAccess &, uint64_t address, std::span<const std::byte> bytes,
      const std::shared_ptr<rocjitsu::amdgpu::VmTransferEffectGate> &gate) const override {
    return host_.prepare_peer_write(0, address, bytes, gate, nullptr, 0, nullptr, {});
  }

  rocjitsu::amdgpu::VmAccessOutcome read(rocjitsu::amdgpu::VmMemoryDomain, uint64_t,
                                         std::span<std::byte>) override {
    return rocjitsu::amdgpu::VmAccessOutcome::Faulted;
  }
  rocjitsu::amdgpu::VmAccessOutcome write(rocjitsu::amdgpu::VmMemoryDomain, uint64_t,
                                          std::span<const std::byte>) override {
    return rocjitsu::amdgpu::VmAccessOutcome::Faulted;
  }

private:
  VfioDeviceHost &host_;
};

using rocjitsu::amdgpu::VmAccessOutcome;
using rocjitsu::amdgpu::VmTransferToken;

/// @brief A standalone host with a client that announced one peer BAR.
class VfioDeviceHostMessageStore : public testing::Test {
protected:
  /// @brief Whether the host is asked to send stores as messages.
  [[nodiscard]] virtual bool message_stores() const { return true; }

  /// @brief Announce every window @ref client_ needs for this test.
  /// @details Everything a test's client announces must happen here, before
  /// SetUp() starts answer_stores(): once that background thread is reading
  /// the socket, it races a synchronous command issued from the test body for
  /// whatever arrives next, server store or command reply alike.
  virtual void announce_windows() { ASSERT_TRUE(client_.announce(kPeerBar, kPeerBarLength)); }

  void SetUp() override {
    ASSERT_TRUE(rocjitsu::test::initialize_runtime_directory(directory_, "rj-vfu-message-store"));
    socket_path_ = directory_.path() + "/host.sock";
    host_.emplace(socket_path_, device_);
    if (message_stores()) {
      ASSERT_TRUE(host_->enable_message_stores());
    }
    ASSERT_TRUE(host_->build());
    server_ = std::jthread([this](const std::stop_token &stop) { served_ = host_->run(stop); });
    ASSERT_TRUE(attach(client_));
    announce_windows();
    client_.answer_stores();

    memory_ = std::make_shared<HostMemory>(*host_);
    const rocjitsu::amdgpu::AddressSpaceHandle handle = vm_.register_translated(7, memory_, memory_);
    access_ = vm_.snapshot(handle);
    ASSERT_TRUE(access_);
  }

  /// @brief Connect @p client and wait for the host to take it.
  [[nodiscard]] testing::AssertionResult attach(Client &client) {
    if (const testing::AssertionResult connected = client.connect(socket_path_); !connected) {
      return connected;
    }
    if (!wait_for([this] { return host_->client_snapshot().attached; })) {
      return testing::AssertionFailure() << "the host never attached the client";
    }
    return testing::AssertionSuccess();
  }

  /// @brief Wait for @p reached, for as long as either side is given to answer.
  template <typename Predicate> [[nodiscard]] static bool wait_for(Predicate reached) {
    const auto deadline = std::chrono::steady_clock::now() + kDeadline;
    while (!reached()) {
      if (std::chrono::steady_clock::now() >= deadline) {
        return false;
      }
      std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    return true;
  }

  void TearDown() override {
    server_.request_stop();
    if (server_.joinable()) {
      server_.join();
    }
    EXPECT_EQ(served_, VfioDeviceHost::ServeResult::Stopped);
  }

  /// @brief A store as a GPU worker makes it: handed a token that says whether it
  ///        is done, and asking again until it is.
  struct InFlight {
    std::size_t progress = 0;
    VmTransferToken token;
  };

  /// @brief Ask once. Unavailable means the store was issued and is in progress.
  [[nodiscard]] VmAccessOutcome ask(InFlight &store, uint64_t guest_phys,
                                    std::span<const std::byte> bytes) {
    return access_->write(guest_phys, bytes, store.progress, store.token);
  }

  /// @brief Ask until the store is not in progress any more.
  /// @param[out] asks How many times it was in progress, if wanted.
  [[nodiscard]] VmAccessOutcome store_outcome(uint64_t guest_phys, std::span<const std::byte> bytes,
                                              std::size_t *asks = nullptr) {
    InFlight store;
    const auto deadline = std::chrono::steady_clock::now() + kDeadline;
    std::size_t in_progress = 0;
    VmAccessOutcome outcome = ask(store, guest_phys, bytes);
    while (outcome == VmAccessOutcome::Unavailable && std::chrono::steady_clock::now() < deadline) {
      ++in_progress;
      std::this_thread::sleep_for(std::chrono::milliseconds(1));
      outcome = ask(store, guest_phys, bytes);
    }
    if (asks != nullptr) {
      *asks = in_progress;
    }
    return outcome;
  }

  [[nodiscard]] bool store(uint64_t guest_phys, std::span<const std::byte> bytes) {
    return store_outcome(guest_phys, bytes) == VmAccessOutcome::Complete;
  }

  rocjitsu::test::ScopedTempDirectory directory_;
  std::string socket_path_;
  rocjitsu::ScratchPciDevice device_{"scratch", kTestId, nullptr};
  std::optional<VfioDeviceHost> host_;
  Client client_;
  std::jthread server_;
  VfioDeviceHost::ServeResult served_ = VfioDeviceHost::ServeResult::Failed;
  rocjitsu::amdgpu::GpuVm vm_;
  std::shared_ptr<HostMemory> memory_;
  std::optional<rocjitsu::amdgpu::GpuVmAccess> access_;
};

// A window announced without a descriptor has no memory behind it to map. A
// register-width store to it is sent to the client, which is how a device rings
// the doorbell of a controller the same guest holds.
TEST_F(VfioDeviceHostMessageStore, ARegisterStoreToAnUnmappableWindowIsSentToTheClient) {
  const uint32_t tail = 0x00c0ffee;
  ASSERT_TRUE(store(kDoorbell, std::as_bytes(std::span(&tail, 1))));

  const uint64_t wide = 0x0123456789abcdefULL;
  ASSERT_TRUE(store(kPeerBar + 0x2000, std::as_bytes(std::span(&wide, 1))));

  const std::vector<Store> performed = client_.performed();
  ASSERT_EQ(performed.size(), 2u);
  EXPECT_EQ(performed[0].addr, kDoorbell);
  ASSERT_EQ(performed[0].bytes.size(), sizeof(tail));
  EXPECT_EQ(std::memcmp(performed[0].bytes.data(), &tail, sizeof(tail)), 0);
  EXPECT_EQ(performed[1].addr, kPeerBar + 0x2000);
  ASSERT_EQ(performed[1].bytes.size(), sizeof(wide));
  EXPECT_EQ(std::memcmp(performed[1].bytes.data(), &wide, sizeof(wide)), 0);
}

// Stores reach the client in the order they were made, because a caller makes the
// next one only after the first has completed.
TEST_F(VfioDeviceHostMessageStore, StoresReachTheClientInOrder) {
  for (uint32_t index = 0; index < 32; ++index) {
    ASSERT_TRUE(store(kDoorbell, std::as_bytes(std::span(&index, 1)))) << index;
  }
  const std::vector<Store> performed = client_.performed();
  ASSERT_EQ(performed.size(), 32u);
  for (uint32_t index = 0; index < 32; ++index) {
    uint32_t sent = 0;
    ASSERT_EQ(performed[index].bytes.size(), sizeof(sent));
    std::memcpy(&sent, performed[index].bytes.data(), sizeof(sent));
    EXPECT_EQ(sent, index);
  }
}

// Several threads issue stores at once, as the SDMA and CU workers do. Each is
// sent once, whole.
TEST_F(VfioDeviceHostMessageStore, StoresFromSeveralThreadsAreEachSentOnce) {
  constexpr uint32_t kThreads = 4;
  constexpr uint32_t kEach = 16;
  std::atomic<uint32_t> completed{0};
  std::vector<std::jthread> workers;
  for (uint32_t thread = 0; thread < kThreads; ++thread) {
    workers.emplace_back([this, thread, &completed] {
      for (uint32_t index = 0; index < kEach; ++index) {
        const uint32_t tag = thread * 1000 + index;
        if (store(kDoorbell + 8 * thread, std::as_bytes(std::span(&tag, 1)))) {
          completed.fetch_add(1, std::memory_order_relaxed);
        }
      }
    });
  }
  workers.clear();
  EXPECT_EQ(completed.load(), kThreads * kEach);
  EXPECT_EQ(client_.performed().size(), kThreads * kEach);
  EXPECT_EQ(client_.asked(), kThreads * kEach);
}

// Only what a register access can be is sent. A longer transfer, or one that is
// not naturally aligned, was aimed at memory and stays a fault the client never
// hears of.
TEST_F(VfioDeviceHostMessageStore, AStoreThatIsNotARegisterAccessStaysAFault) {
  const std::array<std::byte, 16> block{};
  EXPECT_EQ(store_outcome(kDoorbell, block), VmAccessOutcome::Faulted);

  const std::array<std::byte, 3> odd{};
  EXPECT_EQ(store_outcome(kDoorbell, odd), VmAccessOutcome::Faulted);

  const uint32_t value = 1;
  EXPECT_EQ(store_outcome(kDoorbell + 1, std::as_bytes(std::span(&value, 1))),
            VmAccessOutcome::Faulted);

  EXPECT_EQ(client_.asked(), 0u);
}

// An address the client announced nothing for is no register of its, so there
// is nobody to send the store to.
TEST_F(VfioDeviceHostMessageStore, AStoreOutsideEveryWindowStaysAFault) {
  const uint32_t value = 1;
  EXPECT_EQ(store_outcome(kPeerBar + kPeerBarLength, std::as_bytes(std::span(&value, 1))),
            VmAccessOutcome::Faulted);
  EXPECT_EQ(store_outcome(kPeerBar - sizeof(value), std::as_bytes(std::span(&value, 1))),
            VmAccessOutcome::Faulted);
  EXPECT_EQ(client_.asked(), 0u);
}

// The client decides whether the address can be written. What it refuses is a
// fault, not a store reported as done.
TEST_F(VfioDeviceHostMessageStore, AStoreTheClientRefusesIsAFault) {
  client_.refuse_stores();
  const uint32_t value = 1;
  EXPECT_EQ(store_outcome(kDoorbell, std::as_bytes(std::span(&value, 1))), VmAccessOutcome::Faulted);
  EXPECT_EQ(client_.asked(), 1u);
  EXPECT_TRUE(client_.performed().empty());
}

// A reply's error_no is the client's content, not a transport signal; one that
// happens to equal ENOTCONN on a connection nothing else indicates was lost is a
// live refusal, not a disconnect, and stays a terminal fault.
TEST_F(VfioDeviceHostMessageStore,
       ALiveRefusalNumberedEnotconnIsFaultedNotRevoked) {  // # pre-commit: ignore
  client_.refuse_stores(ENOTCONN);
  const uint32_t value = 1;
  EXPECT_EQ(store_outcome(kDoorbell, std::as_bytes(std::span(&value, 1))), VmAccessOutcome::Faulted);
  EXPECT_EQ(client_.asked(), 1u);
  EXPECT_TRUE(host_->client_snapshot().attached);
  EXPECT_EQ(host_->client_snapshot().completed_disconnects, 0u);
}

// A caller that cannot hold a token would have to wait for the client where only
// the serving thread can read the answer. It is refused instead, and the client
// never hears of the store.
TEST_F(VfioDeviceHostMessageStore, APlainWriteToTheWindowIsRefusedAndNeverSent) {
  const uint32_t value = 1;
  EXPECT_FALSE(host_->write(kDoorbell, std::as_bytes(std::span(&value, 1))));
  EXPECT_EQ(host_->write_outcome(kDoorbell, std::as_bytes(std::span(&value, 1))),
            simdojo::DmaAccessOutcome::Faulted);
  EXPECT_EQ(client_.asked(), 0u);
}

// The point of the design: a store in progress is a token, not a wait. A client
// that never answers leaves the store in progress, asking again collects the same
// store, and it is sent exactly once.
TEST_F(VfioDeviceHostMessageStore, AStoreInProgressIsNotSentAgainWhenAskedAgain) {
  client_.stall_on_stores();
  const uint32_t value = 0x1234;
  InFlight store;
  const auto bytes = std::as_bytes(std::span(&value, 1));
  EXPECT_EQ(ask(store, kDoorbell, bytes), VmAccessOutcome::Unavailable);
  ASSERT_TRUE(wait_for([this] { return client_.asked() == 1; }));
  for (int again = 0; again < 100; ++again) {
    EXPECT_EQ(ask(store, kDoorbell, bytes), VmAccessOutcome::Unavailable);
    std::this_thread::sleep_for(std::chrono::milliseconds(1));
  }
  EXPECT_EQ(client_.asked(), 1u);
  EXPECT_TRUE(client_.performed().empty());
}

// The reason for all of it: while a store waits for the client, the serving thread
// is free. A client command that arrives then, here a DMA map, is answered at once,
// whereas a server that waited for the store would leave it unanswered.
TEST_F(VfioDeviceHostMessageStore, TheServerAnswersAClientCommandWhileAStoreIsInProgress) {
  client_.stall_on_stores();
  const uint32_t value = 1;
  InFlight store;
  const auto bytes = std::as_bytes(std::span(&value, 1));
  EXPECT_EQ(ask(store, kDoorbell, bytes), VmAccessOutcome::Unavailable);
  // The client has the store and has stopped answering; its answering thread is
  // gone, so this thread may speak on the socket.
  ASSERT_TRUE(wait_for([this] { return client_.asked() == 1; }));

  EXPECT_TRUE(client_.announce(kPeerBar + 0x100000, kPeerBarLength));
  EXPECT_EQ(ask(store, kDoorbell, bytes), VmAccessOutcome::Unavailable);
  EXPECT_EQ(client_.asked(), 1u);
}

// A client command that arrives while a store is in progress is a command like
// any other: the host stays attached and the store stays in progress, rather than
// the connection being retired because the stream looks crossed.
TEST_F(VfioDeviceHostMessageStore, ACommandThatCrossesTheStoreDoesNotRetireTheSession) {
  client_.cross_replies_with_a_command();
  const uint32_t value = 1;
  InFlight store;
  const auto bytes = std::as_bytes(std::span(&value, 1));
  EXPECT_EQ(ask(store, kDoorbell, bytes), VmAccessOutcome::Unavailable);
  ASSERT_TRUE(wait_for([this] { return client_.asked() == 1; }));
  std::this_thread::sleep_for(std::chrono::milliseconds(200));
  EXPECT_TRUE(host_->client_snapshot().attached);
  EXPECT_EQ(host_->client_snapshot().completed_disconnects, 0u);
  EXPECT_EQ(ask(store, kDoorbell, bytes), VmAccessOutcome::Unavailable);
}

// The library finds the connection lost when it reads the next message, on the
// serving thread. Every store in progress ends as revoked, the serving loop
// finishes the reset, and it goes on to serve the next client.
TEST_F(VfioDeviceHostMessageStore, AClientLostBeforeItsReplyRevokesTheStoreAndIsReset) {
  client_.hang_up_on_stores();
  const uint32_t value = 1;
  EXPECT_EQ(store_outcome(kDoorbell, std::as_bytes(std::span(&value, 1))), VmAccessOutcome::Revoked);
  EXPECT_EQ(client_.asked(), 1u);
  EXPECT_TRUE(client_.performed().empty());

  ASSERT_TRUE(wait_for([this] { return host_->client_snapshot().completed_disconnects == 1; }));
  EXPECT_FALSE(host_->client_snapshot().attached);
  // Nothing is sent to a client that is gone.
  EXPECT_NE(store_outcome(kDoorbell, std::as_bytes(std::span(&value, 1))), VmAccessOutcome::Complete);

  Client next;
  ASSERT_TRUE(attach(next));
  ASSERT_TRUE(next.announce(kPeerBar, kPeerBarLength));
  next.answer_stores();
  EXPECT_TRUE(store(kDoorbell, std::as_bytes(std::span(&value, 1))));
  EXPECT_EQ(next.performed().size(), 1u);
}

// A client that received the store and then paused -- socket open, no reply
// coming -- cannot hang the host down. Nothing holds a lock or a lease while the
// store is in progress, so stopping, joining and detaching all return, and the
// store ends as revoked.
TEST_F(VfioDeviceHostMessageStore, ShutdownDoesNotWaitForAStoreAClientNeverAnswers) {
  client_.stall_on_stores();
  const uint32_t value = 1;
  InFlight store;
  const auto bytes = std::as_bytes(std::span(&value, 1));
  EXPECT_EQ(ask(store, kDoorbell, bytes), VmAccessOutcome::Unavailable);
  ASSERT_TRUE(wait_for([this] { return client_.asked() == 1; }));

  server_.request_stop();
  std::atomic<bool> join_returned{false};
  std::jthread joiner([this, &join_returned] {
    if (server_.joinable()) {
      server_.join();
    }
    join_returned.store(true, std::memory_order_release);
  });
  EXPECT_TRUE(wait_for([&join_returned] { return join_returned.load(std::memory_order_acquire); }))
      << "joining the serving thread did not return while a store was in progress";
  EXPECT_EQ(served_, VfioDeviceHost::ServeResult::Stopped);

  std::atomic<bool> detach_returned{false};
  std::jthread detacher([this, &detach_returned] {
    host_->detach();
    detach_returned.store(true, std::memory_order_release);
  });
  EXPECT_TRUE(wait_for([&detach_returned] { return detach_returned.load(std::memory_order_acquire); }))
      << "detach() did not return while a store was in progress";

  EXPECT_EQ(ask(store, kDoorbell, bytes), VmAccessOutcome::Revoked);
}

// Announced before answer_stores() starts (see announce_windows()), since a
// descriptor rides along with this one and the reply to it must not race the
// background thread that answers ordinary stores.
class VfioDeviceHostMessageStoreWithFileIoWindow  // # pre-commit: ignore
    : public VfioDeviceHostMessageStore {
protected:
  void announce_windows() override {
    VfioDeviceHostMessageStore::announce_windows();
    file_io_fd_ = ::memfd_create("rj-vfu-file-io-test", 0);
    ASSERT_GE(file_io_fd_, 0) << std::strerror(errno);
    ASSERT_EQ(::ftruncate(file_io_fd_, static_cast<off_t>(kFileIoWindowLength)), 0)
        << std::strerror(errno);
    // The descriptor is duplicated into the message; the original is still
    // this fixture's to close, in TearDown() rather than right here, since
    // libvfio-user may not finish admitting the region until later.
    ASSERT_TRUE(client_.announce_file_io(kFileIoWindow, kFileIoWindowLength, file_io_fd_));
  }

  void TearDown() override {
    VfioDeviceHostMessageStore::TearDown();
    if (file_io_fd_ >= 0) {
      (void)::close(file_io_fd_);
    }
  }

  int file_io_fd_ = -1;
};

// Upstream libvfio-user gives this host no way to tell a window the client
// marked FILE_IO -- a real file serviced by pread()/pwrite() -- from one it
// announced with no descriptor at all. A register-width store to either
// therefore takes the same path, documented in qemu-vfio.md; this proves it
// rather than leaving the broadened scope asserted only in prose.
TEST_F(VfioDeviceHostMessageStoreWithFileIoWindow,  // # pre-commit: ignore
       ARegisterStoreToAFileIoWindowIsAlsoSentAsAMessage) {  // # pre-commit: ignore
  const uint32_t value = 0xfeedfaceU;
  ASSERT_TRUE(store(kFileIoWindow + 0x8, std::as_bytes(std::span(&value, 1))));

  const std::vector<Store> performed = client_.performed();
  ASSERT_EQ(performed.size(), 1u);
  EXPECT_EQ(performed[0].addr, kFileIoWindow + 0x8);
  ASSERT_EQ(performed[0].bytes.size(), sizeof(value));
  EXPECT_EQ(std::memcmp(performed[0].bytes.data(), &value, sizeof(value)), 0);
}

// The choice is made before the host is built and is a standalone host's.
TEST_F(VfioDeviceHostMessageStore, MessageStoresCannotBeEnabledOnceBuilt) {
  EXPECT_FALSE(host_->enable_message_stores());
}

/// @brief The same host and client, with message stores left off.
class VfioDeviceHostWithoutMessageStores : public VfioDeviceHostMessageStore {
protected:
  [[nodiscard]] bool message_stores() const override { return false; }
};

// The store needs the client's answer, so a host that was not asked sends nothing.
TEST_F(VfioDeviceHostWithoutMessageStores, ARegisterStoreStaysAFaultUnlessAskedFor) {
  const uint32_t value = 1;
  EXPECT_EQ(store_outcome(kDoorbell, std::as_bytes(std::span(&value, 1))), VmAccessOutcome::Faulted);
  EXPECT_FALSE(host_->write(kDoorbell, std::as_bytes(std::span(&value, 1))));
  EXPECT_EQ(client_.asked(), 0u);
}

} // namespace
