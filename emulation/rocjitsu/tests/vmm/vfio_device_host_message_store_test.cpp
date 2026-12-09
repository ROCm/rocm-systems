// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#include "scoped_temp.h"

#include "rocjitsu/vm/amdgpu/pci/scratch_pci_device.h"
#include "rocjitsu/vmm/vfu/vfio_device_host.h"

#include <gtest/gtest.h>

#include <poll.h>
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

  /// @brief Answer the server's stores on another thread from here on.
  void answer_stores() {
    answerer_ = std::thread([this] { answer(answering_.get_token()); });
  }

  /// @brief Refuse every store from here on, as a client does for an address
  /// it cannot write.
  void refuse_stores() { refusing_.store(true, std::memory_order_release); }

  /// @brief Close the connection on the next store instead of answering it.
  void hang_up_on_stores() { hanging_up_.store(true, std::memory_order_release); }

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

  [[nodiscard]] testing::AssertionResult command(uint16_t cmd, std::span<const std::byte> body) {
    const Header header{.msg_id = next_id_++,
                        .cmd = cmd,
                        .msg_size = static_cast<uint32_t>(sizeof(Header) + body.size()),
                        .flags = 0,
                        .error_no = 0};
    if (!send(header, body)) {
      return testing::AssertionFailure() << "cannot send command " << cmd;
    }
    Header reply{};
    if (!receive(std::as_writable_bytes(std::span(&reply, 1))) || reply.msg_size < sizeof(Header)) {
      return testing::AssertionFailure() << "no reply to command " << cmd;
    }
    std::vector<std::byte> rest(reply.msg_size - sizeof(Header));
    if (!receive(rest)) {
      return testing::AssertionFailure() << "short reply to command " << cmd;
    }
    if ((reply.flags & kFlagReply) == 0 || reply.msg_id != header.msg_id) {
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
      const bool performs = is_store && body.size() == sizeof(access) + access.count &&
                            !refusing_.load(std::memory_order_acquire);
      const bool hangs_up = is_store && hanging_up_.load(std::memory_order_acquire);
      {
        const std::lock_guard lock(mutex_);
        asked_ += is_store ? 1 : 0;
        if (performs && !hangs_up) {
          performed_.push_back(
              {.addr = access.addr,
               .bytes = {body.begin() + static_cast<std::ptrdiff_t>(sizeof(access)), body.end()}});
        }
      }
      if (hangs_up) {
        // The descriptor stays open for the destructor to close.
        (void)::shutdown(fd_, SHUT_RDWR);
        return;
      }
      if (!performs) {
        reply.flags |= kFlagError;
        reply.error_no = ENODEV;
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
  std::atomic<bool> hanging_up_{false};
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
    ASSERT_TRUE(client_.announce(kPeerBar, kPeerBarLength));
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
  EXPECT_FALSE(store(kDoorbell, std::as_bytes(std::span(&value, 1))));
  EXPECT_EQ(client_.asked(), 1u);
  EXPECT_TRUE(client_.performed().empty());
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
