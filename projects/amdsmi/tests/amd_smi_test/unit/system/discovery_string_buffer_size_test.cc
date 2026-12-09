// Copyright Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// amdsmi_get_socket_info() and amdsmi_get_processor_info() buffer-size contract, on a synthetic
// socket and processor (no hardware needed).

#include <gtest/gtest.h>

#include <algorithm>
#include <cstddef>
#include <string>
#include <vector>

#include "amd_smi/amdsmi.h"
#include "amd_smi/impl/amd_smi_socket.h"
#include "amd_smi/impl/amd_smi_system.h"
#include "test_fixture_utils.h"

namespace {

using amd::smi::AMDSmiSocket;
using amd::smi::AMDSmiSystem;

constexpr char kSocketId[] = "0000:03:00.0";
constexpr size_t kBufSize = 64;
constexpr char kFill = 'X';

// A socket registered with AMDSmiSystem for the life of the object.
class FakeSocket {
 public:
  FakeSocket() : socket_(kSocketId) {
    AMDSmiSystem::getInstance().get_sockets().push_back(&socket_);
  }
  ~FakeSocket() {
    auto& sockets = AMDSmiSystem::getInstance().get_sockets();
    sockets.erase(std::remove(sockets.begin(), sockets.end(), &socket_), sockets.end());
  }
  FakeSocket(const FakeSocket&) = delete;
  FakeSocket& operator=(const FakeSocket&) = delete;

  amdsmi_socket_handle handle() { return reinterpret_cast<amdsmi_socket_handle>(&socket_); }

 private:
  ScopedAmdsmiInit init_;
  AMDSmiSocket socket_;
};

// The trailing NUL keeps buf.data() a C string when a getter fails before writing.
std::vector<char> FilledBuffer() {
  std::vector<char> buf(kBufSize, kFill);
  buf.back() = '\0';
  return buf;
}

}  // namespace

TEST(SystemUnit, SocketInfoFitsExactly) {
  FakeSocket socket;
  auto buf = FilledBuffer();
  EXPECT_EQ(amdsmi_get_socket_info(socket.handle(), sizeof(kSocketId), buf.data()),
            AMDSMI_STATUS_SUCCESS);
  EXPECT_STREQ(buf.data(), kSocketId);
}

TEST(SystemUnit, SocketInfoZeroLengthIsInval) {
  FakeSocket socket;
  auto buf = FilledBuffer();
  EXPECT_EQ(amdsmi_get_socket_info(socket.handle(), 0, buf.data()), AMDSMI_STATUS_INVAL)
      << "len=0 must be rejected, not reported as SUCCESS with nothing written";
  EXPECT_EQ(buf[0], kFill) << "len=0 must not write to the buffer";
}

TEST(SystemUnit, SocketInfoShortBufferIsInsufficientSize) {
  FakeSocket socket;
  for (size_t len : {size_t{1}, size_t{4}, sizeof(kSocketId) - 1}) {
    auto buf = FilledBuffer();
    EXPECT_EQ(amdsmi_get_socket_info(socket.handle(), len, buf.data()),
              AMDSMI_STATUS_INSUFFICIENT_SIZE)
        << "truncated socket id reported as SUCCESS, len=" << len;
    EXPECT_EQ(std::string(buf.data()), std::string(kSocketId, len - 1))
        << "expected a NUL-terminated prefix, len=" << len;
    EXPECT_EQ(buf[len], kFill) << "wrote past len=" << len;
  }
}
