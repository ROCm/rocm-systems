/******************************************************************************
 * Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
 *
 * SPDX-License-Identifier: MIT
 *
 * Permission is hereby granted, free of charge, to any person obtaining a copy
 * of this software and associated documentation files (the "Software"), to deal
 * in the Software without restriction, including without limitation the rights
 * to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
 * copies of the Software, and to permit persons to whom the Software is
 * furnished to do so, subject to the following conditions:
 *
 * The above copyright notice and this permission notice shall be included in
 * all copies or substantial portions of the Software.
 *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
 * IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
 * FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
 * AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
 * LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
 * OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
 * SOFTWARE.
 *****************************************************************************/

/*
 * Bootstrap socket handshake robustness.
 *
 * Each test has a misbehaving peer reach the listener first, then a well-formed
 * rocSHMEM Socket client. The accepting Socket must discard the bad connection
 * without aborting the process and then complete the good one. Several of these
 * cases (wrong type, close after magic, reset) aborted the process before the
 * hello was made non-fatal on the accept side.
 */

#include <netinet/in.h>
#include <netinet/tcp.h>
#include <sys/socket.h>
#include <unistd.h>

#include <chrono>
#include <cstdint>
#include <cstring>
#include <functional>
#include <future>
#include <string>
#include <thread>
#include <vector>

#include "gtest/gtest.h"
#include "bootstrap/bootstrap.hpp"
#include "bootstrap/socket.hpp"

using namespace rocshmem;

namespace {

constexpr uint64_t kMagic = 0x0123456789abcdefULL;
constexpr int64_t kAcceptTimeoutUs = 10 * 1000 * 1000;  // timeout aborts: fail loudly, never hang

SocketAddress loopbackAny() {
  SocketAddress a;
  std::memset(&a, 0, sizeof(a));
  a.sin.sin_family = AF_INET;
  a.sin.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
  a.sin.sin_port = 0;
  return a;
}

// Plain TCP connection to the listener, outside the rocSHMEM Socket class, so a
// test can put arbitrary bytes on the wire.
int rawConnect(const SocketAddress& addr) {
  int fd = ::socket(AF_INET, SOCK_STREAM, 0);
  if (fd < 0) return -1;
  if (::connect(fd, &addr.sa, sizeof(addr.sin)) != 0) {
    ::close(fd);
    return -1;
  }
  return fd;
}

void rawSend(int fd, const void* data, size_t len) {
  const char* p = static_cast<const char*>(data);
  while (len > 0) {
    ssize_t n = ::send(fd, p, len, MSG_NOSIGNAL);
    ASSERT_GT(n, 0) << "errno " << errno;
    p += n;
    len -= n;
  }
}

std::vector<char> hello(uint64_t magic, SocketType type) {
  std::vector<char> h(Socket::kHelloBytes);
  std::memcpy(h.data(), &magic, sizeof(magic));
  std::memcpy(h.data() + sizeof(magic), &type, sizeof(type));
  return h;
}

class BootstrapSocketTest : public ::testing::Test {
 protected:
  void SetUp() override {
    SocketAddress any = loopbackAny();
    listener_ = std::make_unique<Socket>(&any, kMagic, SocketTypeBootstrap, &abortFlag_);
    listener_->bindAndListen();
    ASSERT_EQ(listener_->getState(), SocketStateReady);
    listenAddr_ = listener_->getAddr();
  }

  void TearDown() override {
    for (int fd : rawFds_) ::close(fd);
  }

  int connectRaw() {
    int fd = rawConnect(listenAddr_);
    EXPECT_GE(fd, 0) << "errno " << errno;
    rawFds_.push_back(fd);
    return fd;
  }

  // Run `badPeer` (which talks to the listener with raw sockets), then connect a
  // well-formed client and send a payload. Returns true if the acceptor ended
  // up with the good client and received the payload intact.
  bool badPeerThenGoodPeer(const std::function<void()>& badPeer) {
    // The acceptor runs concurrently so stalled bad peers are exercised the
    // same way the bootstrap root sees them.
    auto acceptor = std::async(std::launch::async, [this]() {
      Socket sock(nullptr, ROCSHMEM_SOCKET_MAGIC, SocketTypeUnknown, &abortFlag_);
      sock.accept(listener_.get(), kAcceptTimeoutUs);
      if (sock.getState() != SocketStateReady) return std::string("<not ready>");
      int len = 0;
      sock.recv(&len, sizeof(len));
      std::string payload(len, '\0');
      sock.recv(payload.data(), len);
      return payload;
    });

    badPeer();

    const std::string payload = "good-peer-payload";
    Socket client(&listenAddr_, kMagic, SocketTypeBootstrap, &abortFlag_);
    client.connect(kAcceptTimeoutUs);
    EXPECT_EQ(client.getState(), SocketStateReady);
    int len = static_cast<int>(payload.size());
    client.send(&len, sizeof(len));
    client.send(const_cast<char*>(payload.data()), len);

    return acceptor.get() == payload;
  }

  volatile uint32_t abortFlag_ = 0;
  std::unique_ptr<Socket> listener_;
  SocketAddress listenAddr_;
  std::vector<int> rawFds_;
};

}  // namespace

TEST_F(BootstrapSocketTest, WellFormedPeerIsAccepted) {
  EXPECT_TRUE(badPeerThenGoodPeer([] {}));
}

// The hello is 12 bytes: the 8-byte magic followed by the 4-byte SocketType,
// with no framing. Changing this breaks mixed-version jobs.
TEST_F(BootstrapSocketTest, HelloWireFormat) {
  ASSERT_EQ(Socket::kHelloBytes, 12);

  int lfd = ::socket(AF_INET, SOCK_STREAM, 0);
  ASSERT_GE(lfd, 0);
  SocketAddress addr = loopbackAny();
  ASSERT_EQ(::bind(lfd, &addr.sa, sizeof(addr.sin)), 0);
  ASSERT_EQ(::listen(lfd, 1), 0);
  socklen_t alen = sizeof(addr.sin);
  ASSERT_EQ(::getsockname(lfd, &addr.sa, &alen), 0);

  Socket client(&addr, kMagic, SocketTypeBootstrap, &abortFlag_);
  client.connect(kAcceptTimeoutUs);
  ASSERT_EQ(client.getState(), SocketStateReady);

  int cfd = ::accept(lfd, nullptr, nullptr);
  ASSERT_GE(cfd, 0);
  std::vector<char> got(Socket::kHelloBytes);
  size_t have = 0;
  while (have < got.size()) {
    ssize_t n = ::recv(cfd, got.data() + have, got.size() - have, 0);
    ASSERT_GT(n, 0);
    have += n;
  }
  EXPECT_EQ(got, hello(kMagic, SocketTypeBootstrap));
  ::close(cfd);
  ::close(lfd);
}

TEST_F(BootstrapSocketTest, WrongMagicIsDiscarded) {
  EXPECT_TRUE(badPeerThenGoodPeer([this] {
    int fd = connectRaw();
    auto h = hello(kMagic ^ 1, SocketTypeBootstrap);
    rawSend(fd, h.data(), h.size());
  }));
}

TEST_F(BootstrapSocketTest, WrongTypeIsDiscarded) {
  EXPECT_TRUE(badPeerThenGoodPeer([this] {
    int fd = connectRaw();
    auto h = hello(kMagic, SocketTypeProxy);
    rawSend(fd, h.data(), h.size());
  }));
}

TEST_F(BootstrapSocketTest, CloseBeforeHelloIsDiscarded) {
  EXPECT_TRUE(badPeerThenGoodPeer([this] {
    int fd = connectRaw();
    ::close(fd);
    rawFds_.pop_back();
  }));
}

TEST_F(BootstrapSocketTest, CloseAfterPartialMagicIsDiscarded) {
  EXPECT_TRUE(badPeerThenGoodPeer([this] {
    int fd = connectRaw();
    auto h = hello(kMagic, SocketTypeBootstrap);
    rawSend(fd, h.data(), 3);
    ::close(fd);
    rawFds_.pop_back();
  }));
}

TEST_F(BootstrapSocketTest, CloseAfterMagicBeforeTypeIsDiscarded) {
  EXPECT_TRUE(badPeerThenGoodPeer([this] {
    int fd = connectRaw();
    auto h = hello(kMagic, SocketTypeBootstrap);
    rawSend(fd, h.data(), sizeof(uint64_t));
    ::close(fd);
    rawFds_.pop_back();
  }));
}

TEST_F(BootstrapSocketTest, ResetBeforeHelloIsDiscarded) {
  EXPECT_TRUE(badPeerThenGoodPeer([this] {
    int fd = connectRaw();
    // SO_LINGER with zero timeout makes close() send RST, so the acceptor's
    // recv fails with ECONNRESET rather than seeing an orderly close.
    struct linger lg = {1, 0};
    ASSERT_EQ(::setsockopt(fd, SOL_SOCKET, SO_LINGER, &lg, sizeof(lg)), 0);
    ::close(fd);
    rawFds_.pop_back();
  }));
}

TEST_F(BootstrapSocketTest, NonRocshmemProtocolIsDiscarded) {
  EXPECT_TRUE(badPeerThenGoodPeer([this] {
    int fd = connectRaw();
    const char req[] = "GET / HTTP/1.1\r\nHost: x\r\n\r\n";
    rawSend(fd, req, sizeof(req) - 1);
  }));
}

TEST_F(BootstrapSocketTest, StalledPeerIsDiscardedAfterTimeout) {
  auto start = std::chrono::steady_clock::now();
  EXPECT_TRUE(badPeerThenGoodPeer([this] {
    int fd = connectRaw();
    auto h = hello(kMagic, SocketTypeBootstrap);
    rawSend(fd, h.data(), 5);  // partial hello, then hold the connection open
  }));
  auto waited = std::chrono::steady_clock::now() - start;
  EXPECT_GE(waited, std::chrono::milliseconds(ROCSHMEM_SOCKET_HELLO_TIMEOUT_MS));
}

TEST_F(BootstrapSocketTest, SeveralBadPeersThenGoodPeer) {
  EXPECT_TRUE(badPeerThenGoodPeer([this] {
    for (int i = 0; i < 8; i++) {
      int fd = connectRaw();
      auto h = hello(kMagic + i + 1, SocketTypeBootstrap);
      rawSend(fd, h.data(), h.size());
    }
  }));
}

// recvFrame() must accept only a frame of exactly the expected size. A short
// (including zero-length) frame would otherwise leave the destination partly
// uninitialized, e.g. the peer/tag header ints of a peer connection. A
// zero-length frame is still valid when zero bytes are expected (empty
// std::vector messages).
TEST_F(BootstrapSocketTest, RecvFrameRequiresExactLength) {
  struct Case {
    const char* name;
    int frameLength;  // length prefix the peer sends
    int expected;     // size the receiver asks for
    bool accepted;
  };
  const Case cases[] = {
      {"exact int", 4, 4, true},          {"zero-length frame for an int", 0, 4, false},
      {"short frame", 2, 4, false},       {"long frame", 8, 4, false},
      {"negative length", -1, 4, false},  {"zero-length frame for zero bytes", 0, 0, true},
  };
  constexpr int kUntouched = -12345;
  for (const Case& c : cases) {
    SCOPED_TRACE(c.name);
    auto receiver = std::async(std::launch::async, [this, &c]() {
      Socket sock(nullptr, ROCSHMEM_SOCKET_MAGIC, SocketTypeUnknown, &abortFlag_);
      sock.accept(listener_.get(), kAcceptTimeoutUs);
      int value = kUntouched;
      bool ok = recvFrame(&sock, &value, c.expected);
      return std::make_pair(ok, value);
    });
    int fd = connectRaw();
    auto h = hello(kMagic, SocketTypeBootstrap);
    rawSend(fd, h.data(), h.size());
    int32_t length = c.frameLength;
    rawSend(fd, &length, sizeof(length));
    if (c.frameLength > 0) {
      std::vector<char> payload(c.frameLength, 0x11);
      rawSend(fd, payload.data(), payload.size());
    }
    auto [ok, value] = receiver.get();
    EXPECT_EQ(ok, c.accepted);
    if (c.accepted && c.expected == 4) EXPECT_EQ(value, 0x11111111);
    if (!c.accepted) EXPECT_EQ(value, kUntouched) << "nothing may be written when a frame is rejected";
  }
}
