// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#include "scoped_temp.h"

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
#include <memory>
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
constexpr uint16_t kCmdRegionRead = 9;
constexpr uint16_t kCmdDmaWrite = 12;
/// @brief The region index of PCI configuration space.
constexpr uint32_t kConfigRegion = 7;

/// @brief Ordinary guest RAM, which a client shares with a descriptor.
constexpr uint64_t kGuestRam = 0x100000;
constexpr uint64_t kGuestRamLength = 0x1000;

/// @brief Guest RAM the client shares before any store is sent.
constexpr uint64_t kSharedRam = 0x200000;
constexpr uint64_t kSharedRamLength = 0x1000;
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

struct [[gnu::packed]] RegionAccess {
  uint64_t offset;
  uint32_t region;
  uint32_t count;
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
  [[nodiscard]] testing::AssertionResult
  announce(uint64_t addr, uint64_t size, uint32_t flags = kDmaRegionRead | kDmaRegionWrite) {
    const DmaMap map{
        .argsz = sizeof(DmaMap), .flags = flags, .offset = 0, .addr = addr, .size = size};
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

  /// @brief Share [@p addr, @p addr + @p size) as guest RAM backed by @p fd,
  /// which the server maps. @p fd stays the caller's to close.
  [[nodiscard]] testing::AssertionResult share_ram(uint64_t addr, uint64_t size, int fd) {
    const DmaMap map{.argsz = sizeof(DmaMap),
                     .flags = kDmaRegionRead | kDmaRegionWrite,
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
  void hang_up_on_stores() { hanging_up_.store(true, std::memory_order_release); }

  /// @brief Answer the next store correctly, but only after a guest RAM map
  /// that carries a descriptor, and follow the reply with a config read.
  /// @details What QEMU does when the guest maps RAM while a doorbell is
  /// rung. The server reads the map's header in place of the reply, and the
  /// map's body, the reply and the read are left queued behind it.
  void bury_reply_under_commands() { burying_.store(true, std::memory_order_release); }

  /// @brief How many bytes the server sent after the buried reply, once it
  /// has closed the connection; nothing until then.
  [[nodiscard]] std::optional<std::size_t> sent_after_buried_reply() const {
    const std::lock_guard lock(mutex_);
    return sent_after_buried_reply_;
  }

  /// @brief Receive the next store and never answer it or close the
  /// connection, as a client that paused (not disconnected) would.
  void stall_on_stores() { stalling_.store(true, std::memory_order_release); }

  /// @brief Instead of answering the next store, send the server a command
  /// of its own: what crosses a store's reply on a socket without
  /// twin_socket, without needing a second request in flight.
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

  [[nodiscard]] testing::AssertionResult command_with_fd(uint16_t cmd,
                                                         std::span<const std::byte> body, int fd) {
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
        // A command, not a reply: wrong type for what the writer's blocked
        // receive expects, the same desync a real command crossing it would
        // leave. No reply follows; there is nothing left to answer sensibly
        // with once this has gone out.
        const Header rogue{.msg_id = next_id_++,
                           .cmd = kCmdVersion,
                           .msg_size = sizeof(Header),
                           .flags = 0,
                           .error_no = 0};
        (void)send(rogue, {});
        return;
      }
      if (is_store && burying_.load(std::memory_order_acquire)) {
        bury(reply, access);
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

  void bury(Header reply, const DmaAccess &access) {
    const int ram = ::memfd_create("rj-vfu-guest-ram", 0);
    if (ram < 0 || ::ftruncate(ram, static_cast<off_t>(kGuestRamLength)) != 0) {
      return;
    }
    const DmaMap map{.argsz = sizeof(DmaMap),
                     .flags = kDmaRegionRead | kDmaRegionWrite,
                     .offset = 0,
                     .addr = kGuestRam,
                     .size = kGuestRamLength};
    const Header map_header{.msg_id = next_id_++,
                            .cmd = kCmdDmaMap,
                            .msg_size = sizeof(Header) + sizeof(DmaMap),
                            .flags = 0,
                            .error_no = 0};
    (void)send_with_fd(map_header, std::as_bytes(std::span(&map, 1)), ram);
    (void)::close(ram);

    reply.msg_size += sizeof(access);
    (void)send(reply, std::as_bytes(std::span(&access, 1)));

    const RegionAccess read{.offset = 0, .region = kConfigRegion, .count = 4};
    const Header read_header{.msg_id = next_id_++,
                             .cmd = kCmdRegionRead,
                             .msg_size = sizeof(Header) + sizeof(RegionAccess),
                             .flags = 0,
                             .error_no = 0};
    (void)send(read_header, std::as_bytes(std::span(&read, 1)));

    // Everything the server sends from here on answers something it should
    // never have dispatched.
    std::size_t sent = 0;
    std::array<std::byte, 256> bytes{};
    while (wait_readable(kDeadline)) {
      const ssize_t got = ::recv(fd_, bytes.data(), bytes.size(), 0);
      if (got <= 0) {
        const std::lock_guard lock(mutex_);
        sent_after_buried_reply_ = sent;
        return;
      }
      sent += static_cast<std::size_t>(got);
    }
  }

  int fd_ = -1;
  uint16_t next_id_ = 1;
  std::atomic<bool> burying_{false};
  std::optional<std::size_t> sent_after_buried_reply_;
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

  [[nodiscard]] bool store(uint64_t guest_phys, std::span<const std::byte> bytes) {
    return host_->write(guest_phys, bytes);
  }

  [[nodiscard]] simdojo::DmaAccessOutcome store_outcome(uint64_t guest_phys,
                                                        std::span<const std::byte> bytes) {
    return host_->write_outcome(guest_phys, bytes);
  }

  rocjitsu::test::ScopedTempDirectory directory_;
  std::string socket_path_;
  rocjitsu::ScratchPciDevice device_{"scratch", kTestId, nullptr};
  std::optional<VfioDeviceHost> host_;
  Client client_;
  std::jthread server_;
  VfioDeviceHost::ServeResult served_ = VfioDeviceHost::ServeResult::Failed;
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

// Only what a register access can be is sent. A longer transfer, or one that is
// not naturally aligned, was aimed at memory and stays a fault the client never
// hears of.
TEST_F(VfioDeviceHostMessageStore, AStoreThatIsNotARegisterAccessStaysAFault) {
  const std::array<std::byte, 16> block{};
  EXPECT_FALSE(store(kDoorbell, block));

  const std::array<std::byte, 3> odd{};
  EXPECT_FALSE(store(kDoorbell, odd));

  const uint32_t value = 1;
  EXPECT_FALSE(store(kDoorbell + 1, std::as_bytes(std::span(&value, 1))));

  EXPECT_EQ(client_.asked(), 0u);
}

// An address the client announced nothing for is no register of its, so there
// is nobody to send the store to.
TEST_F(VfioDeviceHostMessageStore, AStoreOutsideEveryWindowStaysAFault) {
  const uint32_t value = 1;
  EXPECT_FALSE(store(kPeerBar + kPeerBarLength, std::as_bytes(std::span(&value, 1))));
  EXPECT_FALSE(store(kPeerBar - sizeof(value), std::as_bytes(std::span(&value, 1))));
  EXPECT_EQ(client_.asked(), 0u);
}

// The client decides whether the address can be written. What it refuses is a
// fault, not a store reported as done.
TEST_F(VfioDeviceHostMessageStore, AStoreTheClientRefusesIsAFault) {
  client_.refuse_stores();
  const uint32_t value = 1;
  EXPECT_EQ(store_outcome(kDoorbell, std::as_bytes(std::span(&value, 1))),
            simdojo::DmaAccessOutcome::Faulted);
  EXPECT_EQ(client_.asked(), 1u);
  EXPECT_TRUE(client_.performed().empty());

  // A refusal reads the same as a client command that crossed the reply, so
  // the connection ends after it and nothing more is sent on it.
  EXPECT_EQ(store_outcome(kDoorbell, std::as_bytes(std::span(&value, 1))),
            simdojo::DmaAccessOutcome::Unavailable);
  EXPECT_EQ(client_.asked(), 1u);
  EXPECT_TRUE(wait_for([this] { return host_->client_snapshot().completed_disconnects == 1; }));
}

// The library resets a connection it finds lost while it waits for the reply,
// on the thread that sent the store, and that reset calls back into the host.
// The store must come back as a fault, and the serving loop must finish the
// reset and go on to serve the next client.
TEST_F(VfioDeviceHostMessageStore, AClientLostBeforeItsReplyFaultsTheStoreAndIsReset) {
  client_.hang_up_on_stores();
  const uint32_t value = 1;
  EXPECT_FALSE(store(kDoorbell, std::as_bytes(std::span(&value, 1))));
  EXPECT_EQ(client_.asked(), 1u);
  EXPECT_TRUE(client_.performed().empty());

  ASSERT_TRUE(wait_for([this] { return host_->client_snapshot().completed_disconnects == 1; }));
  EXPECT_FALSE(host_->client_snapshot().attached);
  // Nothing is sent to a client that is gone.
  EXPECT_FALSE(store(kDoorbell, std::as_bytes(std::span(&value, 1))));

  Client next;
  ASSERT_TRUE(attach(next));
  ASSERT_TRUE(next.announce(kPeerBar, kPeerBarLength));
  next.answer_stores();
  EXPECT_TRUE(store(kDoorbell, std::as_bytes(std::span(&value, 1))));
  EXPECT_EQ(next.performed().size(), 1u);
}

// A reply's error_no is the client's content, not a transport signal; one
// that happens to equal ENOTCONN on a connection nothing else indicates was
// lost is a live refusal, not a disconnect, and must stay a terminal fault
// rather than something a retrying caller treats as transient.
TEST_F(VfioDeviceHostMessageStore,
       ALiveRefusalNumberedEnotconnIsFaultedNotUnavailable) { // # pre-commit: ignore
  client_.refuse_stores(ENOTCONN);
  const uint32_t value = 1;
  EXPECT_EQ(store_outcome(kDoorbell, std::as_bytes(std::span(&value, 1))),
            simdojo::DmaAccessOutcome::Faulted);
  EXPECT_EQ(client_.asked(), 1u);
}

// QEMU maps guest RAM with a descriptor. If that map crosses a store's reply,
// the server reads the map's header where it expected the reply and the rest
// stays queued: the map's body, the reply itself, and whatever the client
// sends next. None of it may be dispatched, or the server answers message
// IDs taken from the middle of a message.
TEST_F(VfioDeviceHostMessageStore, NothingBehindACrossedMapIsDispatched) {
  client_.bury_reply_under_commands();
  testing::internal::CaptureStderr();
  const uint32_t value = 1;
  const simdojo::DmaAccessOutcome outcome =
      store_outcome(kDoorbell, std::as_bytes(std::span(&value, 1)));
  const bool client_done =
      wait_for([this] { return client_.sent_after_buried_reply().has_value(); });
  const bool disconnected =
      wait_for([this] { return host_->client_snapshot().completed_disconnects == 1; });
  const std::string logged = testing::internal::GetCapturedStderr();

  EXPECT_EQ(outcome, simdojo::DmaAccessOutcome::Faulted);
  ASSERT_TRUE(client_done);
  EXPECT_EQ(client_.sent_after_buried_reply(), 0u);
  EXPECT_TRUE(disconnected);
  // The library names each header it reads and cannot use. The server sends
  // nothing once its socket is shut down, so this is the only sign that it
  // read what was queued.
  EXPECT_EQ(logged.find("vfu: msg"), std::string::npos) << logged;
}

/// @brief The same host, with a client that also shares writable guest RAM.
class VfioDeviceHostMessageStoreWithRam : public VfioDeviceHostMessageStore {
protected:
  void announce_windows() override {
    VfioDeviceHostMessageStore::announce_windows();
    ram_fd_ = ::memfd_create("rj-vfu-shared-ram", 0);
    ASSERT_GE(ram_fd_, 0) << std::strerror(errno);
    ASSERT_EQ(::ftruncate(ram_fd_, static_cast<off_t>(kSharedRamLength)), 0)
        << std::strerror(errno);
    ASSERT_TRUE(client_.share_ram(kSharedRam, kSharedRamLength, ram_fd_));
  }

  void TearDown() override {
    VfioDeviceHostMessageStore::TearDown();
    if (ram_fd_ >= 0) {
      (void)::close(ram_fd_);
    }
  }

  /// @brief The first word of the shared RAM, as the client's file holds it.
  [[nodiscard]] uint32_t ram_word() const {
    uint32_t word = 0;
    EXPECT_EQ(::pread(ram_fd_, &word, sizeof(word), 0), static_cast<ssize_t>(sizeof(word)));
    return word;
  }

  int ram_fd_ = -1;
};

// Ending the connection takes the serving thread a moment: it has to read the
// end-of-file first. A device that could still borrow a lease in that moment
// would write the RAM of a guest that has already lost the device, through a
// mapped window that never asks whether the session is still good.
TEST_F(VfioDeviceHostMessageStoreWithRam, NoLeaseIsGrantedOnceTheSessionIsRetired) {
  const std::shared_ptr<simdojo::PciTransportSession> session = host_->target_session_snapshot();
  ASSERT_NE(session, nullptr);
  const uint32_t before = 0x11111111;
  {
    const auto lease = session->borrow();
    ASSERT_TRUE(lease);
    ASSERT_EQ(lease.write(kSharedRam, std::as_bytes(std::span(&before, 1))),
              simdojo::DmaAccessOutcome::Complete);
  }
  ASSERT_EQ(ram_word(), before);

  client_.bury_reply_under_commands();
  const uint32_t value = 1;
  ASSERT_EQ(store_outcome(kDoorbell, std::as_bytes(std::span(&value, 1))),
            simdojo::DmaAccessOutcome::Faulted);

  const uint32_t after = 0x22222222;
  const auto lease = session->borrow();
  EXPECT_FALSE(lease);
  if (lease) {
    (void)lease.write(kSharedRam, std::as_bytes(std::span(&after, 1)));
  }
  EXPECT_EQ(ram_word(), before);
}

/// @brief The same host, with the peer BAR announced read-only.
class VfioDeviceHostMessageStoreReadOnly : public VfioDeviceHostMessageStore {
protected:
  void announce_windows() override {
    ASSERT_TRUE(client_.announce(kPeerBar, kPeerBarLength, kDmaRegionRead));
  }
};

// QEMU announces a BAR read-only when a guest IOMMU maps it that way. A store
// to it is not the client's to perform, so it is never asked.
TEST_F(VfioDeviceHostMessageStoreReadOnly, AStoreToAReadOnlyWindowStaysAFault) {
  const uint32_t value = 1;
  EXPECT_EQ(store_outcome(kDoorbell, std::as_bytes(std::span(&value, 1))),
            simdojo::DmaAccessOutcome::Faulted);
  EXPECT_EQ(client_.asked(), 0u);
  EXPECT_TRUE(host_->client_snapshot().attached);
}

// A client command that crosses the reply leaves the byte stream desynced:
// libvfio-user does not reset the connection for this on its own (only a
// clean loss, ENOMSG or ECONNRESET, does that). The host must retire the
// session itself, not leave it open for a later read to misparse.
TEST_F(VfioDeviceHostMessageStore,
       ACrossedClientCommandRetiresTheSessionInsteadOfDesyncingIt) { // # pre-commit: ignore
  client_.cross_replies_with_a_command();
  const uint32_t value = 1;
  EXPECT_EQ(store_outcome(kDoorbell, std::as_bytes(std::span(&value, 1))),
            simdojo::DmaAccessOutcome::Faulted);

  ASSERT_TRUE(wait_for([this] { return host_->client_snapshot().completed_disconnects == 1; }));
  EXPECT_FALSE(host_->client_snapshot().attached);

  Client next;
  ASSERT_TRUE(attach(next));
  ASSERT_TRUE(next.announce(kPeerBar, kPeerBarLength));
  next.answer_stores();
  EXPECT_TRUE(store(kDoorbell, std::as_bytes(std::span(&value, 1))));
  EXPECT_EQ(next.performed().size(), 1u);
}

// A client that received the store and then paused -- socket open, no reply
// coming -- must not be able to hang the host down: shutdown has to recover
// the lease the blocked writer holds, not wait on a client that may never
// answer.
TEST_F(VfioDeviceHostMessageStore,
       ShutdownInterruptsAStoreAClientNeverAnswers) { // # pre-commit: ignore
  client_.stall_on_stores();
  std::atomic<bool> store_returned{false};
  std::jthread writer([this, &store_returned] {
    const uint32_t value = 1;
    (void)store(kDoorbell, std::as_bytes(std::span(&value, 1)));
    store_returned.store(true, std::memory_order_release);
  });
  ASSERT_TRUE(wait_for([this] { return client_.asked() == 1; }));
  EXPECT_FALSE(store_returned.load(std::memory_order_acquire));

  // A serving thread still inside its poll sees a stop request without taking
  // the library lock. Wait several poll intervals, so that it has come round
  // and is queued behind the lock the unanswered store holds: only then does
  // stopping it depend on the store being interrupted.
  std::this_thread::sleep_for(std::chrono::milliseconds(500));

  // The server's own stop sequence, so that this fails if that sequence stops
  // interrupting the store before it joins the serving thread.
  std::atomic<bool> stopped{false};
  std::jthread stopper([this, &stopped] {
    const std::array<std::jthread *, 1> threads{&server_};
    const std::array<VfioDeviceHost *, 1> hosts{&*host_};
    rocjitsu::stop_serving(threads, hosts);
    stopped.store(true, std::memory_order_release);
  });
  const bool stopped_in_time =
      wait_for([&stopped] { return stopped.load(std::memory_order_acquire); });
  EXPECT_TRUE(stopped_in_time)
      << "stopping the serving thread waited on a store the client never answered";
  if (!stopped_in_time) {
    // Let the threads above finish so the failure is reported, not hung on.
    host_->force_disconnect();
  }
  stopper.join();
  EXPECT_EQ(served_, VfioDeviceHost::ServeResult::Stopped);

  std::atomic<bool> detach_returned{false};
  std::jthread detacher([this, &detach_returned] {
    host_->detach();
    detach_returned.store(true, std::memory_order_release);
  });
  EXPECT_TRUE(wait_for([&detach_returned] {
    return detach_returned.load(std::memory_order_acquire);
  })) << "detach() did not return while a message store was outstanding";
  EXPECT_TRUE(
      wait_for([&store_returned] { return store_returned.load(std::memory_order_acquire); }));
}

// Announced before answer_stores() starts (see announce_windows()), since a
// descriptor rides along with this one and the reply to it must not race the
// background thread that answers ordinary stores.
class VfioDeviceHostMessageStoreWithFileIoWindow // # pre-commit: ignore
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
TEST_F(VfioDeviceHostMessageStoreWithFileIoWindow,          // # pre-commit: ignore
       ARegisterStoreToAFileIoWindowIsAlsoSentAsAMessage) { // # pre-commit: ignore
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

// A store and a client's own command share one socket until the client
// negotiates twin_socket, so a host that was not asked sends nothing.
TEST_F(VfioDeviceHostWithoutMessageStores, ARegisterStoreStaysAFaultUnlessAskedFor) {
  const uint32_t value = 1;
  EXPECT_FALSE(store(kDoorbell, std::as_bytes(std::span(&value, 1))));
  EXPECT_EQ(client_.asked(), 0u);
}

} // namespace
