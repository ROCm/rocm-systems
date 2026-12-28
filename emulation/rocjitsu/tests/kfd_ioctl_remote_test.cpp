// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#include "kfd_ioctl_test_util.h"
#include "scoped_temp.h"
#include "syscall_error_filter.h"

#include "rocjitsu/kmd/linux/kfd_ioctl_utils.h"
#include "rocjitsu/kmd/linux/memory_backing.h"
#include "rocjitsu/kmd/linux/remote_driver.h"
#include "rocjitsu/kmd/linux/rpc.h"
#include "rocjitsu/kmd/linux/simulated_kfd.h"
#include "rocjitsu/vm/amdgpu/aql/aql_packet_types.h"
#include "rocjitsu/vm/rj_vm.h"
#include "rocjitsu/vm/rj_vm_impl.h"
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
#include <cassert>
#include <cerrno>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fcntl.h>
#include <filesystem>
#include <format>
#include <functional>
#include <future>
#include <limits>
#include <linux/filter.h>
#include <linux/seccomp.h>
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
#include <sys/resource.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/syscall.h>
#include <sys/time.h>
#include <thread>
#include <unistd.h>
#include <utility>
#include <vector>

namespace rocjitsu::kfd_test {

// Serializing an ioctl with an embedded input array grows the request vector.
// Capture the application pointer before that resize: pointers into the vector's
// copied argument area are invalidated when its storage is reallocated.
TEST(RemoteDriverEmbeddedArrayTest, MapMemorySerializesDeviceIdsAcrossBufferGrowth) {
  int sv[2];
  ASSERT_EQ(socketpair(AF_UNIX, SOCK_STREAM, 0, sv), 0) << strerror(errno);

  constexpr std::array<uint32_t, 2> device_ids{38144, 38145};
  std::jthread server([server_fd = sv[1], device_ids] {
    rocjitsu::RpcHeader hdr{};
    ASSERT_TRUE(rocjitsu::rpc_recv_exact(server_fd, &hdr, sizeof(hdr)));
    ASSERT_EQ(hdr.opcode, rocjitsu::RPC_IOCTL);
    std::vector<uint8_t> payload(hdr.payload_bytes);
    ASSERT_TRUE(rocjitsu::rpc_recv_exact(server_fd, payload.data(), payload.size()));

    const auto *request = reinterpret_cast<const rocjitsu::RpcIoctlRequest *>(payload.data());
    EXPECT_EQ(request->ioctl_cmd, AMDKFD_IOC_MAP_MEMORY_TO_GPU);
    const auto *args = reinterpret_cast<const kfd_ioctl_map_memory_to_gpu_args *>(payload.data() +
                                                                                  sizeof(*request));
    const auto *inline_ids =
        reinterpret_cast<const uint32_t *>(payload.data() + sizeof(*request) + sizeof(*args));
    ASSERT_EQ(args->n_devices, device_ids.size());
    EXPECT_TRUE(std::ranges::equal(device_ids, std::span(inline_ids, device_ids.size())));

    rocjitsu::RpcHeader response{};
    response.opcode = rocjitsu::RPC_IOCTL;
    response.request_id = hdr.request_id;
    response.result = -EINVAL;
    ASSERT_TRUE(rocjitsu::rpc_send_exact(server_fd, &response, sizeof(response)));
    ::close(server_fd);
  });

  rocjitsu::RemoteDriver driver(sv[0]);
  kfd_ioctl_map_memory_to_gpu_args args{};
  args.device_ids_array_ptr = reinterpret_cast<uint64_t>(device_ids.data());
  args.n_devices = device_ids.size();
  EXPECT_EQ(driver.ioctl(AMDKFD_IOC_MAP_MEMORY_TO_GPU, &args), -EINVAL);
}

TEST(RemoteDriverEmbeddedArrayTest, MapAndUnmapRejectBadArraysBeforeSending) {
  int sv[2];
  ASSERT_EQ(socketpair(AF_UNIX, SOCK_STREAM, 0, sv), 0) << strerror(errno);
  rocjitsu::RemoteDriver driver(sv[0]);

  for (const unsigned long request :
       {AMDKFD_IOC_MAP_MEMORY_TO_GPU, AMDKFD_IOC_UNMAP_MEMORY_FROM_GPU}) {
    kfd_ioctl_map_memory_to_gpu_args args{};
    args.handle = 1;
    args.device_ids_array_ptr = 1;
    args.n_devices = 1;
    EXPECT_EQ(driver.ioctl(request, &args), -EFAULT);
    EXPECT_EQ(args.device_ids_array_ptr, 1u);

    // The wire payload is bounded before any allocation or pointer read.
    args.n_devices = std::numeric_limits<uint32_t>::max();
    EXPECT_EQ(driver.ioctl(request, &args), -E2BIG);
  }
  pollfd pending{sv[1], POLLIN, 0};
  EXPECT_EQ(::poll(&pending, 1, 0), 0);
  ::close(sv[1]);
}

TEST(RemoteDriverEmbeddedArrayTest, CuMaskClipsInlineArrayAndPreservesCallerPointer) {
  int sv[2];
  ASSERT_EQ(socketpair(AF_UNIX, SOCK_STREAM, 0, sv), 0) << strerror(errno);
  std::array<uint32_t, 32> mask{};
  mask.front() = 1;
  mask.back() = 0x80000000u;
  std::jthread server([server_fd = sv[1], mask] {
    rocjitsu::RpcHeader header{};
    ASSERT_TRUE(rocjitsu::rpc_recv_exact(server_fd, &header, sizeof(header)));
    std::vector<uint8_t> payload(header.payload_bytes);
    ASSERT_TRUE(rocjitsu::rpc_recv_exact(server_fd, payload.data(), payload.size()));
    const auto *request = reinterpret_cast<const rocjitsu::RpcIoctlRequest *>(payload.data());
    ASSERT_EQ(request->ioctl_cmd, AMDKFD_IOC_SET_CU_MASK);
    ASSERT_EQ(payload.size(), sizeof(*request) + sizeof(kfd_ioctl_set_cu_mask_args) + sizeof(mask));
    auto *args = reinterpret_cast<kfd_ioctl_set_cu_mask_args *>(payload.data() + sizeof(*request));
    EXPECT_EQ(args->num_cu_mask, 1056u);
    EXPECT_EQ(std::memcmp(args + 1, mask.data(), sizeof(mask)), 0);
    // Model the daemon's reconstructed pointer in its reply.
    args->cu_mask_ptr = 0xDEADBEEF;
    header.result = 0;
    header.payload_bytes = sizeof(*args);
    ASSERT_TRUE(rocjitsu::rpc_send_exact(server_fd, &header, sizeof(header)));
    ASSERT_TRUE(rocjitsu::rpc_send_exact(server_fd, args, sizeof(*args)));
    ::close(server_fd);
  });
  rocjitsu::RemoteDriver driver(sv[0]);
  kfd_ioctl_set_cu_mask_args args{};
  args.queue_id = 1;
  args.num_cu_mask = 1056;
  args.cu_mask_ptr = reinterpret_cast<uint64_t>(mask.data());
  EXPECT_EQ(driver.ioctl(AMDKFD_IOC_SET_CU_MASK, &args), 0);
  EXPECT_EQ(args.cu_mask_ptr, reinterpret_cast<uint64_t>(mask.data()));
}

TEST(RemoteDriverEmbeddedArrayTest, WaitEventsSerializesEventsAcrossBufferGrowth) {
  int sv[2];
  ASSERT_EQ(socketpair(AF_UNIX, SOCK_STREAM, 0, sv), 0) << strerror(errno);

  std::array<kfd_event_data, 2> events{};
  events[0].event_id = 17;
  events[1].event_id = 29;
  std::jthread server([server_fd = sv[1]] {
    rocjitsu::RpcHeader hdr{};
    ASSERT_TRUE(rocjitsu::rpc_recv_exact(server_fd, &hdr, sizeof(hdr)));
    ASSERT_EQ(hdr.opcode, rocjitsu::RPC_IOCTL);
    std::vector<uint8_t> payload(hdr.payload_bytes);
    ASSERT_TRUE(rocjitsu::rpc_recv_exact(server_fd, payload.data(), payload.size()));

    const auto *request = reinterpret_cast<const rocjitsu::RpcIoctlRequest *>(payload.data());
    EXPECT_EQ(request->ioctl_cmd, AMDKFD_IOC_WAIT_EVENTS);
    const auto *args =
        reinterpret_cast<const kfd_ioctl_wait_events_args *>(payload.data() + sizeof(*request));
    const auto *inline_events =
        reinterpret_cast<const kfd_event_data *>(payload.data() + sizeof(*request) + sizeof(*args));
    ASSERT_EQ(args->num_events, 2u);
    EXPECT_EQ(inline_events[0].event_id, 17u);
    EXPECT_EQ(inline_events[1].event_id, 29u);

    rocjitsu::RpcHeader response{};
    response.opcode = rocjitsu::RPC_IOCTL;
    response.request_id = hdr.request_id;
    response.result = -EINVAL;
    ASSERT_TRUE(rocjitsu::rpc_send_exact(server_fd, &response, sizeof(response)));
    ::close(server_fd);
  });

  rocjitsu::RemoteDriver driver(sv[0]);
  kfd_ioctl_wait_events_args args{};
  args.events_ptr = reinterpret_cast<uint64_t>(events.data());
  args.num_events = events.size();
  args.timeout = 1;
  EXPECT_EQ(driver.ioctl(AMDKFD_IOC_WAIT_EVENTS, &args), -EINVAL);
}

// --- Authorizing the daemon to reach into this address space ---
//
// A client names the daemon a permitted ptracer so the daemon's memory bridge
// can service GPU access to host memory it holds no mapping for. That grant is
// process-wide and outlives the connection, so who receives it, and when, is a
// trust decision rather than a detail. These cover the decision itself; the
// syscall behind it is the kernel's.

namespace {

/// @brief Serve one RPC_HANDSHAKE and stop.
/// @param[in] fd Server end of the socketpair.
/// @param[in] result Header result: nonzero makes the client reject the peer.
void serve_one_handshake(int fd, int32_t result, uint32_t version = rocjitsu::kRpcProtocolVersion) {
  rocjitsu::RpcHeader request{};
  if (!rocjitsu::rpc_recv_exact(fd, &request, sizeof(request))) {
    return;
  }
  rocjitsu::RpcHeader response{};
  response.opcode = rocjitsu::RPC_HANDSHAKE;
  response.request_id = request.request_id;
  response.result = result;
  response.payload_bytes =
      result == 0 ? static_cast<uint32_t>(sizeof(rocjitsu::RpcHandshakeResponse)) : 0;
  if (!rocjitsu::rpc_send_exact(fd, &response, sizeof(response)) || result != 0) {
    return;
  }
  rocjitsu::RpcHandshakeResponse payload{};
  payload.version = version;
  rocjitsu::rpc_send_exact(fd, &payload, sizeof(payload));
}

} // namespace

TEST(RemoteDriverDisconnectTest, ReportsPeerExitWithoutAnotherRpc) {
  int sv[2];
  ASSERT_EQ(socketpair(AF_UNIX, SOCK_STREAM, 0, sv), 0) << strerror(errno);
  const util::UniqueHandle server_closer{sv[1]};
  std::jthread server([fd = sv[1]] { serve_one_handshake(fd, 0); });
  std::mutex mutex;
  std::condition_variable cv;
  unsigned notifications = 0;
  rocjitsu::RemoteDriver driver(sv[0], [&] {
    std::lock_guard lock(mutex);
    ++notifications;
    cv.notify_all();
  });
  const int kfd = driver.open();
  ASSERT_GE(kfd, 0);
  const util::UniqueHandle kfd_closer{kfd};
  server.join();

  ASSERT_EQ(shutdown(sv[1], SHUT_WR), 0);
  {
    std::unique_lock lock(mutex);
    ASSERT_TRUE(cv.wait_for(lock, std::chrono::seconds(2), [&] { return notifications != 0; }));
  }
  kfd_ioctl_get_version_args version{};
  EXPECT_EQ(driver.ioctl(AMDKFD_IOC_GET_VERSION, &version), -EPROTO);
  EXPECT_EQ(driver.close(), -EIO);
  EXPECT_EQ(notifications, 1u);
}

TEST(RemoteDriverDisconnectTest, HangupOnReusedSlotRechecksLiveSocket) {
  int pair[2], pipefd[2];
  ASSERT_EQ(socketpair(AF_UNIX, SOCK_STREAM, 0, pair), 0);
  const util::UniqueHandle peer{pair[1]};
  rocjitsu::PrivateKfdFd socket(pair[0]);
  socket.set_mode(rocjitsu::PrivateKfdFd::Mode::Relocate);
  ASSERT_EQ(pipe(pipefd), 0);
  const util::UniqueHandle reader{pipefd[0]};
  ASSERT_EQ(close(pipefd[1]), 0);
  // Snapshot first, then redirect before the monitor enters poll.
  const int observed = socket.get();
  ASSERT_EQ(
      rocjitsu::PrivateKfdFd::replace(observed, [&](int) { return dup2(pipefd[0], observed); }),
      observed);
  const util::UniqueHandle replacement{observed};
  ASSERT_NE(socket.get(), observed);
  pollfd stale{observed, POLLRDHUP, 0};
  ASSERT_EQ(poll(&stale, 1, 0), 1);
  ASSERT_NE(stale.revents & POLLHUP, 0);
  EXPECT_FALSE(socket.poll_disconnect(observed));
  // Linux returns EINVAL from poll(nfds=1) at a zero soft limit.
  // Inject it only on this thread so sanitizer pipes still work.
  std::thread no_poll([&] {
#ifdef SYS_poll
    rocjitsu::test::set_syscall_error(SYS_poll, EINVAL);
#endif
    rocjitsu::test::set_syscall_error(SYS_ppoll, EINVAL);
    EXPECT_FALSE(socket.poll_disconnect(observed));
    EXPECT_EQ(write(pair[1], "x", 1), 1);
    EXPECT_FALSE(socket.poll_disconnect(observed));
    char byte = 0;
    EXPECT_EQ(recv(socket.get(), &byte, 1, MSG_DONTWAIT), 1);
    EXPECT_EQ(byte, 'x');
    EXPECT_EQ(shutdown(pair[1], SHUT_WR), 0);
    EXPECT_TRUE(socket.poll_disconnect(observed));
  });
  no_poll.join();
  EXPECT_TRUE(socket.poll_disconnect(observed));
  EXPECT_TRUE(socket.poll_disconnect(socket.get()));
}

TEST(RemoteDriverDisconnectTest, ReportsSocketDisplacedBeforeMonitorStarts) {
  int sv[2];
  ASSERT_EQ(socketpair(AF_UNIX, SOCK_STREAM, 0, sv), 0);
  const util::UniqueHandle server_closer{sv[1]};
  std::jthread server([fd = sv[1]] { serve_one_handshake(fd, 0); });
  std::promise<void> disconnected;
  auto notified = disconnected.get_future();
  rocjitsu::RemoteDriver driver(sv[0], [&] { disconnected.set_value(); });
  ASSERT_EQ(driver.open_connection(), 0);
  server.join();
  ASSERT_EQ(rocjitsu::PrivateKfdFd::replace(sv[0], [&](int) { return dup2(sv[1], sv[0]); }), sv[0]);
  const util::UniqueHandle replacement{sv[0]};
  ASSERT_EQ(driver.start_disconnect_monitor(), 0);
  ASSERT_EQ(notified.wait_for(std::chrono::seconds(2)), std::future_status::ready);
  kfd_ioctl_get_version_args version{};
  EXPECT_EQ(driver.ioctl(AMDKFD_IOC_GET_VERSION, &version), -EPROTO);
}

TEST(RemoteDriverDisconnectTest, GracefulCloseAndDestructionStopTheMonitor) {
  for (bool explicit_close : {false, true}) {
    SCOPED_TRACE(explicit_close);
    int sv[2];
    ASSERT_EQ(socketpair(AF_UNIX, SOCK_STREAM, 0, sv), 0) << strerror(errno);
    const util::UniqueHandle server_closer{sv[1]};
    std::jthread server([fd = sv[1]] {
      serve_one_handshake(fd, 0);
      rocjitsu::RpcHeader request{};
      if (!rocjitsu::rpc_recv_exact(fd, &request, sizeof(request))) {
        return;
      }
      if (request.opcode != rocjitsu::RPC_CLOSE) {
        return;
      }
      rocjitsu::RpcHeader response{};
      response.opcode = rocjitsu::RPC_CLOSE;
      response.request_id = request.request_id;
      rocjitsu::rpc_send_exact(fd, &response, sizeof(response));
    });
    std::atomic<unsigned> notifications{0};
    {
      rocjitsu::RemoteDriver driver(sv[0], [&] { ++notifications; });
      const int kfd = driver.open();
      ASSERT_GE(kfd, 0);
      const util::UniqueHandle kfd_closer{kfd};
      if (explicit_close) {
        EXPECT_EQ(driver.close(), 0);
      }
    }
    server.join();
    EXPECT_EQ(notifications.load(), 0u);
  }
}

TEST(RemoteDriverDisconnectTest, FailedHandshakeDoesNotStartTheMonitor) {
  int sv[2];
  ASSERT_EQ(socketpair(AF_UNIX, SOCK_STREAM, 0, sv), 0) << strerror(errno);
  std::jthread server([fd = sv[1]] {
    serve_one_handshake(fd, -EPROTO);
    close(fd);
  });
  std::atomic<unsigned> notifications{0};
  {
    rocjitsu::RemoteDriver driver(sv[0], [&] { ++notifications; });
    EXPECT_LT(driver.open(), 0);
  }
  EXPECT_EQ(notifications.load(), 0u);
}

TEST(RemoteDriverDisconnectTest, HandshakeFailureDoesNotInheritErrno) {
  for (int status : {0, -ENOMEM, 1}) {
    SCOPED_TRACE(status);
    int sv[2];
    ASSERT_EQ(socketpair(AF_UNIX, SOCK_STREAM, 0, sv), 0);
    std::jthread server([status, fd = sv[1]] {
      serve_one_handshake(fd, status, rocjitsu::kRpcProtocolVersion + 1);
      close(fd);
    });
    rocjitsu::RemoteDriver driver(sv[0]);
    errno = EMFILE;
    const int fd = driver.open();
    const int error = errno;
    EXPECT_EQ(fd, -1);
    EXPECT_EQ(error, status == -ENOMEM ? ENOMEM : EPROTO);
  }
}

TEST(RemoteDriverDisconnectTest, HandshakeRejectsUnrelatedReplies) {
  for (int field : {0, 1, 2}) {
    SCOPED_TRACE(field);
    int sv[2];
    ASSERT_EQ(socketpair(AF_UNIX, SOCK_STREAM, 0, sv), 0);
    std::jthread server([field, fd = sv[1]] {
      rocjitsu::RpcHeader reply{};
      EXPECT_TRUE(rocjitsu::rpc_recv_exact(fd, &reply, sizeof(reply)));
      if (field == 0) {
        reply.opcode = rocjitsu::RPC_CLOSE;
      }
      if (field == 1) {
        ++reply.request_id;
      }
      if (field == 2) {
        reply.reserved = 1;
      }
      reply.result = -ENOMEM;
      EXPECT_TRUE(rocjitsu::rpc_send_exact(fd, &reply, sizeof(reply)));
      close(fd);
    });
    rocjitsu::RemoteDriver driver(sv[0]);
    const int result = driver.open();
    const int error = errno;
    EXPECT_EQ(result, -1);
    EXPECT_EQ(error, EPROTO);
  }
}

TEST(RemoteDriverDisconnectTest, HandshakeDistinguishesResetFromTruncation) {
  for (bool reset : {false, true}) {
    SCOPED_TRACE(reset);
    int sv[2];
    ASSERT_EQ(socketpair(AF_UNIX, SOCK_STREAM, 0, sv), 0);
    std::jthread server([reset, fd = sv[1]] {
      rocjitsu::RpcHeader request{};
      // On Linux, closing with an unread request resets the connection.
      EXPECT_EQ(recv(fd, &request, sizeof(request), MSG_WAITALL | (reset ? MSG_PEEK : 0)),
                static_cast<ssize_t>(sizeof(request)));
      if (!reset) {
        EXPECT_EQ(send(fd, &request, 1, MSG_NOSIGNAL), 1);
      }
      close(fd);
    });
    rocjitsu::RemoteDriver driver(sv[0]);
    errno = EMFILE;
    const int result = driver.open();
    const int error = errno;
    EXPECT_EQ(result, -1);
    EXPECT_EQ(error, reset ? ECONNRESET : EPROTO);
  }
}

TEST(RemoteDriverDisconnectTest, FailedFirstAllocationDoesNotReportPeerExit) {
  int sv[2];
  ASSERT_EQ(socketpair(AF_UNIX, SOCK_STREAM, 0, sv), 0);
  std::jthread server([fd = sv[1]] {
    serve_one_handshake(fd, 0);
    close(fd);
  });
  std::promise<void> disconnected;
  auto notified = disconnected.get_future();
  {
    rocjitsu::RemoteDriver driver(sv[0], [&] { disconnected.set_value(); });
    // Fail allocation of the application eventfd after a valid handshake.
    // Keep the filter off the test runner.
    std::jthread opener([&] {
      rocjitsu::test::set_syscall_error(SYS_eventfd2, EMFILE);
      EXPECT_EQ(driver.open(), -1);
      EXPECT_EQ(errno, EMFILE);
    });
    opener.join();
    server.join();
    EXPECT_EQ(notified.wait_for(std::chrono::milliseconds(100)), std::future_status::timeout);
  }
  EXPECT_EQ(notified.wait_for(std::chrono::seconds(0)), std::future_status::timeout);
}

// Both ends of a socketpair belong to this process, so SO_PEERCRED reports this
// PID -- which is what makes the launcher's PID the only variable here.
TEST(RemoteDriverPtracerGrantTest, AuthorizesOnlyTheDaemonItsLauncherStarted) {
  const rocjitsu::test::ScopedEnvironmentVariable daemon_pid(rocjitsu::kRpcDaemonPidEnv,
                                                             std::to_string(getpid()));
  int sv[2];
  ASSERT_EQ(socketpair(AF_UNIX, SOCK_STREAM, 0, sv), 0) << strerror(errno);
  std::jthread server([fd = sv[1]] {
    serve_one_handshake(fd, 0);
    ::close(fd);
  });

  rocjitsu::RemoteDriver driver(sv[0]);
  ASSERT_GE(driver.open(), 0);

  ASSERT_TRUE(driver.ptracer_verdict().has_value());
  EXPECT_EQ(*driver.ptracer_verdict(), rocjitsu::PtracerGrantVerdict::Grant);
}

// The socket path is well known, so a same-user process can be listening on it.
// SO_PEERCRED reports that process truthfully; it is simply not the daemon this
// client's launcher started, and Yama's relationship check is exactly what
// would otherwise separate them.
TEST(RemoteDriverPtracerGrantTest, RefusesAListenerThatIsNotTheLaunchedDaemon) {
  const rocjitsu::test::ScopedEnvironmentVariable daemon_pid(rocjitsu::kRpcDaemonPidEnv,
                                                             std::to_string(getpid() + 1));
  int sv[2];
  ASSERT_EQ(socketpair(AF_UNIX, SOCK_STREAM, 0, sv), 0) << strerror(errno);
  std::jthread server([fd = sv[1]] {
    serve_one_handshake(fd, 0);
    ::close(fd);
  });

  rocjitsu::RemoteDriver driver(sv[0]);
  ASSERT_GE(driver.open(), 0);

  ASSERT_TRUE(driver.ptracer_verdict().has_value());
  EXPECT_EQ(*driver.ptracer_verdict(), rocjitsu::PtracerGrantVerdict::RefusedPeerMismatch);
}

// Attach mode trusts the same-user socket peer without a launcher-provided PID.
TEST(RemoteDriverPtracerGrantTest, TrustsTheSocketWhenNoLauncherNamedADaemon) {
  // Empty rather than unset: both mean "no launcher named one", and the empty
  // spelling is also what an inherited-but-cleared environment looks like.
  const rocjitsu::test::ScopedEnvironmentVariable daemon_pid(rocjitsu::kRpcDaemonPidEnv, "");
  int sv[2];
  ASSERT_EQ(socketpair(AF_UNIX, SOCK_STREAM, 0, sv), 0) << strerror(errno);
  std::jthread server([fd = sv[1]] {
    serve_one_handshake(fd, 0);
    ::close(fd);
  });

  rocjitsu::RemoteDriver driver(sv[0]);
  testing::internal::CaptureStderr();
  const int fd = driver.open();
  const std::string stderr_output = testing::internal::GetCapturedStderr();
  ASSERT_GE(fd, 0);

  ASSERT_TRUE(driver.ptracer_verdict().has_value());
  EXPECT_EQ(*driver.ptracer_verdict(), rocjitsu::PtracerGrantVerdict::GrantUnverifiedPeer);
  EXPECT_EQ(stderr_output.find("[rj warn] daemon: authorizing pid"), std::string::npos)
      << stderr_output;
}

// Having named a daemon outranks trusting the socket, so a peer failing the PID
// check is refused rather than falling back to being trusted -- which would
// make the check decorative.
TEST(RemoteDriverPtracerGrantTest, DoesNotFallBackToTrustWhenTheNamedPidMismatches) {
  const uid_t self = geteuid();
  EXPECT_EQ(rocjitsu::ptracer_grant_verdict(4242, 4243, self, self),
            rocjitsu::PtracerGrantVerdict::RefusedPeerMismatch);
}

// A peer that fails the handshake has proved nothing, so the question of
// authorizing it is never reached -- not asked and refused, but not asked.
TEST(RemoteDriverPtracerGrantTest, NeverReachesTheQuestionWhenTheHandshakeFails) {
  const rocjitsu::test::ScopedEnvironmentVariable daemon_pid(rocjitsu::kRpcDaemonPidEnv,
                                                             std::to_string(getpid()));
  int sv[2];
  ASSERT_EQ(socketpair(AF_UNIX, SOCK_STREAM, 0, sv), 0) << strerror(errno);
  std::jthread server([fd = sv[1]] {
    serve_one_handshake(fd, -EPROTO);
    ::close(fd);
  });

  rocjitsu::RemoteDriver driver(sv[0]);
  EXPECT_LT(driver.open(), 0);

  EXPECT_FALSE(driver.ptracer_verdict().has_value())
      << "a peer that never completed the handshake must not be considered for a grant";
}

TEST(RemoteDriverPtracerGrantTest, ReadsYamaScopeAsThePolicyItDenotes) {
  using rocjitsu::PtraceScopePolicy;
  EXPECT_EQ(rocjitsu::ptrace_scope_policy_from_text(std::nullopt), PtraceScopePolicy::Absent);
  EXPECT_EQ(rocjitsu::ptrace_scope_policy_from_text("0"), PtraceScopePolicy::Disabled);
  EXPECT_EQ(rocjitsu::ptrace_scope_policy_from_text("1\n"), PtraceScopePolicy::Relational);
  EXPECT_EQ(rocjitsu::ptrace_scope_policy_from_text(" 2 "), PtraceScopePolicy::AdminOnly);
  EXPECT_EQ(rocjitsu::ptrace_scope_policy_from_text("3"), PtraceScopePolicy::NoAttach);
  // A scope this build does not know, and a value that is not one at all, both
  // resolve to "attempt the grant" rather than to "skip it": skipping is the
  // answer that silently loses the access.
  EXPECT_EQ(rocjitsu::ptrace_scope_policy_from_text("4"), PtraceScopePolicy::Unknown);
  EXPECT_EQ(rocjitsu::ptrace_scope_policy_from_text(""), PtraceScopePolicy::Unknown);
  EXPECT_EQ(rocjitsu::ptrace_scope_policy_from_text("banana"), PtraceScopePolicy::Unknown);
}

TEST(RemoteDriverPtracerGrantTest, RefusesAPeerBelongingToAnotherUser) {
  const uid_t self = geteuid();
  EXPECT_EQ(rocjitsu::ptracer_grant_verdict(4242, 4242, self + 1, self),
            rocjitsu::PtracerGrantVerdict::RefusedForeignUser);
  EXPECT_EQ(rocjitsu::ptracer_grant_verdict(4242, 0, self, self),
            rocjitsu::PtracerGrantVerdict::RefusedNoPeer);
}

// Run the irreversible filter in a child so it never covers gtest or TSan.
// glibc lowers send/recv to the denied sendto/recvfrom calls; unrestricted tests
// would stay green if either returned. Exit codes distinguish filter setup,
// exact write and exact read failures, and the parent checks only that result.
TEST(RpcTransportTest, ExactIoUsesDescriptorPassingSyscallsUnderSeccomp) {
  int sv[2];
  ASSERT_EQ(socketpair(AF_UNIX, SOCK_STREAM, 0, sv), 0) << strerror(errno);

  const pid_t child = fork();
  ASSERT_GE(child, 0);
  if (child == 0) {
    std::array<sock_filter, 5> filter{{
        BPF_STMT(BPF_LD | BPF_W | BPF_ABS, offsetof(seccomp_data, nr)),
        BPF_JUMP(BPF_JMP | BPF_JEQ | BPF_K, SYS_sendto, 2, 0),
        BPF_JUMP(BPF_JMP | BPF_JEQ | BPF_K, SYS_recvfrom, 1, 0),
        BPF_STMT(BPF_RET | BPF_K, SECCOMP_RET_ALLOW),
        BPF_STMT(BPF_RET | BPF_K, SECCOMP_RET_ERRNO | EPERM),
    }};
    sock_fprog program{static_cast<unsigned short>(filter.size()), filter.data()};
    if (prctl(PR_SET_NO_NEW_PRIVS, 1, 0, 0, 0) != 0 ||
        syscall(SYS_seccomp, SECCOMP_SET_MODE_FILTER, 0, &program) != 0) {
      _exit(1);
    }

    std::array<uint8_t, 64> sent{};
    for (size_t i = 0; i < sent.size(); ++i) {
      sent[i] = static_cast<uint8_t>(i);
    }
    size_t bytes_sent = 0;
    if (!rocjitsu::rpc_send_exact(sv[0], sent.data(), sent.size(), &bytes_sent) ||
        bytes_sent != sent.size()) {
      _exit(2);
    }

    std::array<uint8_t, 64> received{};
    if (!rocjitsu::rpc_recv_exact(sv[1], received.data(), received.size()) || received != sent) {
      _exit(3);
    }
    _exit(0);
  }

  ChildProcessGuard child_guard(child);
  ::close(sv[0]);
  ::close(sv[1]);
  const int child_result = wait_for_child_with_timeout(child, std::chrono::seconds(5));
  EXPECT_EQ(child_result, 0);
  if (child_result >= 0) {
    child_guard.release();
  }
}

// --- Daemon-mode DBG_TRAP notifier-fd transfer via SCM_RIGHTS ---
//
// In daemon mode the debugger's dbg_fd is a number in the *client's* fd table
// and is meaningless to the daemon. The client hands the real fd over
// out-of-band as SCM_RIGHTS ancillary data; the daemon receives it in its own
// fd space and the rj_vm_execute_as() glue substitutes it into DBG_TRAP
// ENABLE's dbg_fd so the debug session can later signal it, releasing it on
// DISABLE. These tests exercise the real rj_vm_execute_as() dispatch path
// (where the substitution and adoption live), not the raw driver ioctl.
class DbgTrapDaemonTest : public ::testing::Test {
protected:
  void SetUp() override {
    ASSERT_EQ(rj_vm_create(CONFIG_PATH.c_str(), RJ_VM_MODE_DAEMON, &vm_), ROCJITSU_STATUS_SUCCESS);
    ASSERT_NE(vm_, nullptr);
    ASSERT_EQ(rj_vm_device_open(vm_, kClientPid, &process_id_), ROCJITSU_STATUS_SUCCESS);
    ASSERT_NE(process_id_, 0u);
  }

  void TearDown() override {
    if (vm_ != nullptr) {
      if (process_id_ != 0) {
        rj_vm_device_close(vm_, process_id_);
      }
      rj_vm_destroy(vm_);
    }
    if (queue_view_ != MAP_FAILED) {
      EXPECT_EQ(munmap(queue_view_, queue_view_size_), 0);
    }
    if (queue_memfd_ >= 0) {
      EXPECT_EQ(::close(queue_memfd_), 0);
    }
  }

  bool map_queue_allocation(const kfd_ioctl_alloc_memory_of_gpu_args &allocation) {
    if (rj_vm_dup_shared_mem_as(vm_, process_id_, allocation.mmap_offset, &queue_memfd_) !=
            ROCJITSU_STATUS_SUCCESS ||
        queue_memfd_ < 0) {
      return false;
    }
    queue_view_size_ = static_cast<size_t>(allocation.size);
    queue_view_ =
        mmap(nullptr, queue_view_size_, PROT_READ | PROT_WRITE, MAP_SHARED, queue_memfd_, 0);
    if (queue_view_ == MAP_FAILED) {
      return false;
    }
    struct MapPayload {
      kfd_ioctl_map_memory_to_gpu_args args{};
      uint32_t gpu_id = 0;
    } map;
    static_assert(offsetof(MapPayload, gpu_id) == sizeof(kfd_ioctl_map_memory_to_gpu_args));
    map.args.handle = allocation.handle;
    map.args.n_devices = 1;
    map.gpu_id = allocation.gpu_id;
    return execute(AMDKFD_IOC_MAP_MEMORY_TO_GPU, &map, sizeof(map), -1, nullptr) == 0 &&
           map.args.n_success == 1;
  }

  // Runs one ioctl through rj_vm_execute_as() (the daemon dispatch path), with
  // an optional in_handle carried in cmd.in_handle. On return, *in_handle_out
  // (when given) carries cmd.in_handle, which the glue clears to -1 once the
  // debug session has adopted the transferred fd.
  int execute(uint32_t cmd_id, void *buf, size_t buf_size, int in_handle, int *in_handle_out) {
    rj_vm_cmd_t cmd{};
    cmd.cmd = cmd_id;
    cmd.buf = buf;
    cmd.buf_size = buf_size;
    cmd.shared_handle = -1;
    cmd.in_handle = in_handle;
    cmd.in_mem_handle = -1;
    cmd.in_proc_handle = -1;
    if (cmd_id == AMDKFD_IOC_DBG_TRAP && in_handle >= 0) {
      auto *dbg = static_cast<kfd_ioctl_dbg_trap_args *>(buf);
      if (dbg->op == KFD_IOC_DBG_TRAP_ENABLE) {
        cmd.in_proc_handle = ::open("/proc/self", O_RDONLY | O_DIRECTORY | O_CLOEXEC);
        if (cmd.in_proc_handle < 0) {
          return -errno;
        }
        // mem_mismatch_path_ lets a test transfer a writable mem fd belonging to
        // some other process, which is what the identity check exists to catch.
        const char *mem_path =
            mem_mismatch_path_.empty() ? "/proc/self/mem" : mem_mismatch_path_.c_str();
        cmd.in_mem_handle = ::open(mem_path, O_RDWR | O_CLOEXEC);
        if (cmd.in_mem_handle < 0) {
          ::close(cmd.in_proc_handle);
          return -errno;
        }
      }
    }
    rj_vm_execute_as(vm_, process_id_, &cmd);
    if (cmd.in_mem_handle >= 0) {
      ::close(cmd.in_mem_handle);
    }
    if (cmd.in_proc_handle >= 0) {
      ::close(cmd.in_proc_handle);
    }
    if (in_handle_out != nullptr) {
      *in_handle_out = cmd.in_handle;
    }
    return cmd.result;
  }

  int enable_with_notifier(int in_handle, int *in_handle_out) {
    kfd_ioctl_dbg_trap_args en{};
    en.pid = static_cast<uint32_t>(kClientPid);
    en.op = KFD_IOC_DBG_TRAP_ENABLE;
    en.enable.dbg_fd = 0x0BADF00D; // meaningless client-side number; must be replaced
    return execute(AMDKFD_IOC_DBG_TRAP, &en, sizeof(en), in_handle, in_handle_out);
  }

  int disable() {
    kfd_ioctl_dbg_trap_args dis{};
    dis.pid = static_cast<uint32_t>(kClientPid);
    dis.op = KFD_IOC_DBG_TRAP_DISABLE;
    return execute(AMDKFD_IOC_DBG_TRAP, &dis, sizeof(dis), -1, nullptr);
  }

  const rj_client_pid_t kClientPid = getpid();
  rj_vm_t *vm_ = nullptr;
  uint32_t process_id_ = 0;
  std::string mem_mismatch_path_;
  int queue_memfd_ = -1;
  void *queue_view_ = MAP_FAILED;
  size_t queue_view_size_ = 0;
};

TEST_F(DbgTrapDaemonTest, AbortingDeliveryWaitsForAnActiveRetirement) {
  auto *driver = vm_->vm->driver();
  driver->stage_daemon_allocations();
  kfd_ioctl_alloc_memory_of_gpu_args alloc{};
  alloc.size = 4096;
  alloc.gpu_id = driver->gpu_id();
  alloc.flags = KFD_IOC_ALLOC_MEM_FLAGS_VRAM | KFD_IOC_ALLOC_MEM_FLAGS_WRITABLE;
  ASSERT_EQ(execute(AMDKFD_IOC_ALLOC_MEMORY_OF_GPU, &alloc, sizeof(alloc), -1, nullptr), 0);
  const auto process = driver->find_process(process_id_);
  ASSERT_NE(process, nullptr);
  // Model a sibling's canonical retirement while it owns the operation
  // lock. A disconnected session has no caller to retry an ordinary FREE.
  std::unique_lock operation(process->op_mutex_);
  ++process->canonical_retirements_pending_;
  std::promise<void> started;
  auto result = std::async(std::launch::async, [&] {
    started.set_value();
    return driver->finish_allocation_delivery(process_id_, alloc.handle, true);
  });
  started.get_future().wait();
  EXPECT_EQ(result.wait_for(std::chrono::milliseconds(50)), std::future_status::timeout);
  --process->canonical_retirements_pending_;
  operation.unlock();
  ASSERT_EQ(result.get(), 0);
  const auto address = alloc.va_addr;
  alloc.va_addr = 0;
  ASSERT_EQ(execute(AMDKFD_IOC_ALLOC_MEMORY_OF_GPU, &alloc, sizeof(alloc), -1, nullptr), 0);
  EXPECT_EQ(alloc.va_addr, address);
  EXPECT_EQ(driver->finish_allocation_delivery(process_id_, alloc.handle, true), 0);
}

TEST_F(DbgTrapDaemonTest, SharedMemDupFailureIsNotReportedAsMissingBacking) {
  kfd_ioctl_alloc_memory_of_gpu_args allocation{};
  allocation.size = 4096;
  allocation.gpu_id = kGpuId;
  allocation.flags = KFD_IOC_ALLOC_MEM_FLAGS_GTT | KFD_IOC_ALLOC_MEM_FLAGS_WRITABLE;
  ASSERT_EQ(execute(AMDKFD_IOC_ALLOC_MEMORY_OF_GPU, &allocation, sizeof(allocation), -1, nullptr),
            0);

  auto *driver = vm_->vm->driver();
  ASSERT_NE(driver, nullptr);
  driver->fail_next_mmap_memfd_dup_for_testing();
  rj_handle_t owned = -1;
  EXPECT_EQ(rj_vm_dup_shared_mem_as(vm_, process_id_, allocation.mmap_offset, &owned),
            ROCJITSU_STATUS_ERROR);
  EXPECT_EQ(owned, -1);

  ASSERT_EQ(rj_vm_dup_shared_mem_as(vm_, process_id_, allocation.mmap_offset, &owned),
            ROCJITSU_STATUS_SUCCESS);
  ASSERT_GE(owned, 0);
  EXPECT_GE(::fcntl(owned, F_GETFD), 0);
  EXPECT_EQ(::close(owned), 0);

  kfd_ioctl_free_memory_of_gpu_args free{};
  free.handle = allocation.handle;
  ASSERT_EQ(execute(AMDKFD_IOC_FREE_MEMORY_OF_GPU, &free, sizeof(free), -1, nullptr), 0);
  EXPECT_EQ(rj_vm_dup_shared_mem_as(vm_, process_id_, allocation.mmap_offset, &owned),
            ROCJITSU_STATUS_SUCCESS);
  EXPECT_EQ(owned, -1);
}

// The transferred mem fd becomes authoritative for guest reads and CWSR writes,
// so O_RDWR is not enough to accept it -- it also has to name the memory of the
// process whose /proc directory was pinned. A writable mem fd for some other
// live process must be refused, or the daemon would silently redirect both at
// the wrong address space.
TEST_F(DbgTrapDaemonTest, EnableRejectsAMemFdForADifferentProcess) {
  // A live child, so /proc/<pid>/mem exists and is openable for the whole test.
  // ChildProcessGuard rather than a hand-rolled reap: every ASSERT_* below
  // returns from the test, and only RAII kills and waits on all of those paths.
  pid_t other = fork();
  ASSERT_GE(other, 0);
  if (other == 0) {
    for (;;) {
      pause();
    }
    _exit(0);
  }
  ChildProcessGuard other_guard(other);

  const std::string other_mem = std::format("/proc/{}/mem", other);
  // Confirm the premise: procfs gives it a different inode from our own.
  struct stat ours {};
  struct stat theirs {};
  const util::UniqueHandle self_mem{::open("/proc/self/mem", O_RDWR | O_CLOEXEC)};
  ASSERT_GE(self_mem.get(), 0);
  const util::UniqueHandle their_mem{::open(other_mem.c_str(), O_RDWR | O_CLOEXEC)};
  if (their_mem.get() < 0) {
    // Hardened kernels can refuse this open outright; the gate is then moot.
    GTEST_SKIP() << "cannot open another process's mem: " << strerror(errno);
  }
  ASSERT_EQ(fstat(self_mem.get(), &ours), 0);
  ASSERT_EQ(fstat(their_mem.get(), &theirs), 0);
  EXPECT_NE(ours.st_ino, theirs.st_ino);

  int notifier = eventfd(0, EFD_CLOEXEC | EFD_NONBLOCK);
  ASSERT_GE(notifier, 0);
  util::UniqueHandle notifier_closer{notifier};

  mem_mismatch_path_ = other_mem;
  kfd_ioctl_dbg_trap_args en{};
  en.pid = static_cast<uint32_t>(kClientPid);
  en.op = KFD_IOC_DBG_TRAP_ENABLE;
  en.enable.dbg_fd = 0x0BADF00D;
  // -1 rather than a sentinel the assertion would accept: execute() leaves the
  // out-param untouched on its own early returns, and initialising it to
  // anything else lets "never written" pass as "not adopted".
  int in_handle_out = -1;
  const int rejected = execute(AMDKFD_IOC_DBG_TRAP, &en, sizeof(en), notifier, &in_handle_out);
  EXPECT_EQ(rejected, -ESRCH) << "a writable mem fd for another process was accepted";
  EXPECT_NE(in_handle_out, -1) << "the notifier was adopted by a rejected ENABLE";
  // Only a rejected ENABLE leaves the fd ours to close. If the gate regressed
  // and the session took it, dropping ownership here keeps the failure to one
  // assertion instead of adding a close() of a descriptor since reissued.
  if (rejected == 0) {
    (void)notifier_closer.release();
  }

  // The matching fd still works, so the gate rejects the mismatch and not the
  // transfer itself.
  mem_mismatch_path_.clear();
  int notifier2 = eventfd(0, EFD_CLOEXEC | EFD_NONBLOCK);
  ASSERT_GE(notifier2, 0);
  util::UniqueHandle notifier2_closer{notifier2};
  kfd_ioctl_dbg_trap_args ok{};
  ok.pid = static_cast<uint32_t>(kClientPid);
  ok.op = KFD_IOC_DBG_TRAP_ENABLE;
  ok.enable.dbg_fd = 0x0BADF00D;
  const int accepted = execute(AMDKFD_IOC_DBG_TRAP, &ok, sizeof(ok), notifier2, nullptr);
  EXPECT_EQ(accepted, 0);
  // Adopted by the session on success, so hand it over; still ours to close if
  // the ENABLE failed.
  if (accepted == 0) {
    (void)notifier2_closer.release();
  }
  EXPECT_EQ(disable(), 0);
}

// The transferred fd (in_handle) replaces the client-side dbg_fd in the payload
// and the session takes ownership (in_handle cleared so the transport does not
// reclaim it).
TEST_F(DbgTrapDaemonTest, EnableAdoptsTransferredNotifierFd) {
  int notifier = eventfd(0, EFD_CLOEXEC | EFD_NONBLOCK);
  ASSERT_GE(notifier, 0);

  kfd_ioctl_dbg_trap_args en{};
  en.pid = static_cast<uint32_t>(kClientPid);
  en.op = KFD_IOC_DBG_TRAP_ENABLE;
  en.enable.dbg_fd = 0x0BADF00D; // client-side number the daemon must replace

  int in_handle_out = -2;
  ASSERT_EQ(execute(AMDKFD_IOC_DBG_TRAP, &en, sizeof(en), notifier, &in_handle_out), 0);

  EXPECT_EQ(en.enable.dbg_fd, static_cast<uint32_t>(notifier)); // substituted
  EXPECT_EQ(in_handle_out, -1);                                 // adopted
  EXPECT_NE(fcntl(notifier, F_GETFD), -1);                      // still open (session owns it)

  EXPECT_EQ(disable(), 0); // releases the adopted fd (asserted in its own test)
}

// DISABLE releases the fd the daemon owns; the descriptor is closed afterward.
TEST_F(DbgTrapDaemonTest, DisableClosesAdoptedNotifierFd) {
  int notifier = eventfd(0, EFD_CLOEXEC | EFD_NONBLOCK);
  ASSERT_GE(notifier, 0);

  ASSERT_EQ(enable_with_notifier(notifier, nullptr), 0);
  ASSERT_NE(fcntl(notifier, F_GETFD), -1); // open after ENABLE

  ASSERT_EQ(disable(), 0);

  // The daemon owned the transferred fd and closed it on DISABLE.
  EXPECT_EQ(fcntl(notifier, F_GETFD), -1);
  EXPECT_EQ(errno, EBADF);
}

// Without a transferred fd (in_handle == -1, e.g. the client passed
// KFD_INVALID_FD), nothing is substituted, so the notifier stays invalid and
// daemon-mode ENABLE is rejected with -EBADF (matching the kernel's fget()
// check) rather than adopting a bogus descriptor.
TEST_F(DbgTrapDaemonTest, EnableWithoutTransferredFdReturnsEbadf) {
  kfd_ioctl_dbg_trap_args en{};
  en.pid = static_cast<uint32_t>(kClientPid);
  en.op = KFD_IOC_DBG_TRAP_ENABLE;
  en.enable.dbg_fd = KFD_INVALID_FD;

  int in_handle_out = -2;
  EXPECT_EQ(execute(AMDKFD_IOC_DBG_TRAP, &en, sizeof(en), -1, &in_handle_out), -EBADF);
  EXPECT_EQ(in_handle_out, -1); // nothing adopted
}

// Security: a client can name a small, plausible integer in dbg_fd that happens
// to be a *live descriptor in the daemon* while attaching nothing over
// SCM_RIGHTS. The daemon must never interpret that number in its own fd
// namespace (confused deputy): with no transferred fd the dbg_fd is scrubbed to
// KFD_INVALID_FD, so ENABLE is rejected with -EBADF and the daemon's own
// descriptor is neither adopted nor closed.
TEST_F(DbgTrapDaemonTest, EnableWithClientChosenFdNumberIsNotTrustedInDaemonNamespace) {
  // A real, live fd in *this* (daemon) process. The client names exactly this
  // number in dbg_fd; without the scrub the handler's fcntl() would validate it
  // against the daemon's fd table and adopt it.
  const int daemon_fd = eventfd(0, EFD_CLOEXEC | EFD_NONBLOCK);
  ASSERT_GE(daemon_fd, 0);

  kfd_ioctl_dbg_trap_args en{};
  en.pid = static_cast<uint32_t>(kClientPid);
  en.op = KFD_IOC_DBG_TRAP_ENABLE;
  en.enable.dbg_fd = static_cast<uint32_t>(daemon_fd); // live in the daemon, not the client

  int in_handle_out = -2;
  EXPECT_EQ(execute(AMDKFD_IOC_DBG_TRAP, &en, sizeof(en), -1, &in_handle_out), -EBADF);
  EXPECT_EQ(in_handle_out, -1); // nothing adopted

  // The daemon's own descriptor was left untouched: not adopted, not closed.
  EXPECT_NE(fcntl(daemon_fd, F_GETFD), -1);
  ::close(daemon_fd);
}

// End-to-end: RemoteDriver::open() returns the synthetic primary KFD eventfd,
// the client passes that exact descriptor through DBG_TRAP_ENABLE, and the
// in-process daemon adopts it over SCM_RIGHTS. Creating a queue in the daemon
// then has to make the original client descriptor readable, and QUERY through
// RemoteDriver must return the same event.
TEST_F(DbgTrapDaemonTest, EnableSendsNotifierFdOverScmRights) {
  int sv[2];
  ASSERT_EQ(socketpair(AF_UNIX, SOCK_STREAM, 0, sv), 0) << strerror(errno);

  constexpr uint64_t kMemorySentinel = 0x8877665544332211ULL;
  uint64_t target_memory = 0;
  std::atomic<int> fds_received{0};
  std::atomic<int> in_handle_after{-2};
  std::atomic<int> notifier_cloexec{-1};

  // Minimal stand-in for the daemon's RPC_IOCTL loop: capture an optional
  // SCM_RIGHTS fd on the header (rpc_recv_msg, exactly as tools/rocjitsu does),
  // thread it through cmd.in_handle into the real rj_vm_execute_as() path, and
  // reclaim it only if the session did not adopt it. jthread so an ASSERT_*
  // failure unwinds without std::terminate() on a joinable thread.
  std::jthread server([&, server_fd = sv[1]] {
    for (;;) {
      rocjitsu::RpcHeader hdr{};
      int in_fds[3] = {-1, -1, -1};
      size_t num_in = 3;
      if (rocjitsu::rpc_recv_msg(server_fd, &hdr, sizeof(hdr), in_fds, &num_in) <= 0) {
        break;
      }
      int in_fd = (num_in > 0) ? in_fds[0] : -1;
      int in_mem_fd = (num_in > 1) ? in_fds[1] : -1;
      int in_proc_fd = (num_in > 2) ? in_fds[2] : -1;

      if (hdr.opcode == rocjitsu::RPC_HANDSHAKE) {
        rocjitsu::RpcHeader resp{};
        resp.opcode = rocjitsu::RPC_HANDSHAKE;
        resp.request_id = hdr.request_id;
        resp.payload_bytes = sizeof(rocjitsu::RpcHandshakeResponse);
        rocjitsu::RpcHandshakeResponse handshake{};
        handshake.version = rocjitsu::kRpcProtocolVersion;
        if (!rocjitsu::rpc_send_exact(server_fd, &resp, sizeof(resp)) ||
            !rocjitsu::rpc_send_exact(server_fd, &handshake, sizeof(handshake))) {
          break;
        }
        continue;
      }

      if (hdr.opcode == rocjitsu::RPC_CLOSE) {
        rocjitsu::RpcHeader resp{};
        resp.request_id = hdr.request_id;
        rocjitsu::rpc_send_exact(server_fd, &resp, sizeof(resp));
        if (in_fd >= 0) {
          ::close(in_fd);
        }
        if (in_mem_fd >= 0) {
          ::close(in_mem_fd);
        }
        if (in_proc_fd >= 0) {
          ::close(in_proc_fd);
        }
        break;
      }
      if (hdr.opcode != rocjitsu::RPC_IOCTL) {
        rocjitsu::RpcHeader resp{};
        resp.request_id = hdr.request_id;
        rocjitsu::rpc_send_exact(server_fd, &resp, sizeof(resp));
        if (in_fd >= 0) {
          ::close(in_fd);
        }
        if (in_mem_fd >= 0) {
          ::close(in_mem_fd);
        }
        if (in_proc_fd >= 0) {
          ::close(in_proc_fd);
        }
        continue;
      }

      std::vector<uint8_t> payload(hdr.payload_bytes);
      if (!rocjitsu::rpc_recv_exact(server_fd, payload.data(), hdr.payload_bytes)) {
        if (in_fd >= 0) {
          ::close(in_fd);
        }
        if (in_mem_fd >= 0) {
          ::close(in_mem_fd);
        }
        if (in_proc_fd >= 0) {
          ::close(in_proc_fd);
        }
        break;
      }
      auto *ireq = reinterpret_cast<rocjitsu::RpcIoctlRequest *>(payload.data());

      if (in_fd >= 0) {
        fds_received.store(static_cast<int>(num_in));
        // rpc_recv_msg passes MSG_CMSG_CLOEXEC, so the transferred notifier must
        // arrive close-on-exec and cannot leak through a later exec.
        int fd_flags = ::fcntl(in_fd, F_GETFD);
        notifier_cloexec.store((fd_flags >= 0 && (fd_flags & FD_CLOEXEC)) ? 1 : 0);
      }
      if (in_mem_fd >= 0) {
        [[maybe_unused]] ssize_t w =
            ::pwrite(in_mem_fd, &kMemorySentinel, sizeof(kMemorySentinel),
                     static_cast<off_t>(reinterpret_cast<uintptr_t>(&target_memory)));
      }

      rj_vm_cmd_t cmd{};
      cmd.cmd = ireq->ioctl_cmd;
      cmd.buf = payload.data() + sizeof(rocjitsu::RpcIoctlRequest);
      cmd.buf_size = ireq->args_bytes;
      cmd.shared_handle = -1;
      cmd.in_handle = in_fd;
      cmd.in_mem_handle = in_mem_fd;
      cmd.in_proc_handle = in_proc_fd;
      rj_vm_execute_as(vm_, process_id_, &cmd);
      in_handle_after.store(cmd.in_handle);
      if (cmd.in_handle >= 0) {
        ::close(cmd.in_handle);
      }
      if (cmd.in_mem_handle >= 0) {
        ::close(cmd.in_mem_handle);
      }
      if (cmd.in_proc_handle >= 0) {
        ::close(cmd.in_proc_handle);
      }

      rocjitsu::RpcHeader resp{};
      resp.opcode = rocjitsu::RPC_IOCTL;
      resp.request_id = hdr.request_id;
      resp.result = cmd.result;
      resp.payload_bytes = static_cast<uint32_t>(cmd.buf_size);
      if (!rocjitsu::rpc_send_exact(server_fd, &resp, sizeof(resp))) {
        break;
      }
      if (cmd.buf_size > 0 && !rocjitsu::rpc_send_exact(server_fd, cmd.buf, cmd.buf_size)) {
        break;
      }
    }
    ::close(server_fd);
  });

  rocjitsu::RemoteDriver rd(sv[0]);
  const int notifier = rd.open();
  ASSERT_GE(notifier, 0);
  pollfd pfd{notifier, POLLIN, 0};
  ASSERT_EQ(::poll(&pfd, 1, 0), 0);

  kfd_ioctl_dbg_trap_args en{};
  en.pid = static_cast<uint32_t>(kClientPid);
  en.op = KFD_IOC_DBG_TRAP_ENABLE;
  en.enable.dbg_fd = static_cast<uint32_t>(notifier);
  en.enable.exception_mask = KFD_EC_MASK(EC_QUEUE_NEW);
  ASSERT_EQ(rd.ioctl(AMDKFD_IOC_DBG_TRAP, &en), 0);

  // The client sent the notifier, target memory and pinned proc directory; the
  // session adopted the first two and the transport reclaimed the identity fd.
  EXPECT_EQ(fds_received.load(), 3);
  EXPECT_EQ(in_handle_after.load(), -1);
  // The transferred notifier was received close-on-exec (MSG_CMSG_CLOEXEC), so
  // it cannot leak through a later exec in the daemon.
  EXPECT_EQ(notifier_cloexec.load(), 1);

  ASSERT_EQ(::poll(&pfd, 1, 0), 0);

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
  ASSERT_EQ(rd.ioctl(AMDKFD_IOC_CREATE_QUEUE, &create), 0);

  // Queue creation retains EC_QUEUE_NEW in the daemon snapshot. The mask op is
  // the production retry boundary that publishes already-retained events.
  kfd_ioctl_dbg_trap_args exceptions{};
  exceptions.pid = static_cast<uint32_t>(kClientPid);
  exceptions.op = KFD_IOC_DBG_TRAP_SET_EXCEPTIONS_ENABLED;
  exceptions.set_exceptions_enabled.exception_mask = KFD_EC_MASK(EC_QUEUE_NEW);
  ASSERT_EQ(rd.ioctl(AMDKFD_IOC_DBG_TRAP, &exceptions), 0);

  ASSERT_EQ(::poll(&pfd, 1, 1000), 1);
  uint64_t got = 0;
  ASSERT_EQ(::read(notifier, &got, sizeof(got)), static_cast<ssize_t>(sizeof(got)))
      << "notifier fd was not transferred: " << strerror(errno);
  EXPECT_EQ(got, 1u);
  EXPECT_EQ(target_memory, kMemorySentinel);

  kfd_ioctl_dbg_trap_args query{};
  query.pid = static_cast<uint32_t>(kClientPid);
  query.op = KFD_IOC_DBG_TRAP_QUERY_DEBUG_EVENT;
  query.query_debug_event.exception_mask = KFD_EC_MASK(EC_QUEUE_NEW);
  ASSERT_EQ(rd.ioctl(AMDKFD_IOC_DBG_TRAP, &query), 0);
  EXPECT_EQ(query.query_debug_event.queue_id, create.queue_id);
  EXPECT_EQ(query.query_debug_event.exception_mask, KFD_EC_MASK(EC_QUEUE_NEW));

  // Release the adopted fd through the transport for symmetry.
  kfd_ioctl_dbg_trap_args dis{};
  dis.pid = static_cast<uint32_t>(kClientPid);
  dis.op = KFD_IOC_DBG_TRAP_DISABLE;
  EXPECT_EQ(rd.ioctl(AMDKFD_IOC_DBG_TRAP, &dis), 0);

  rd.close(); // sends RPC_CLOSE so the server loop exits
  server.join();
  ::close(notifier);
}

// A debug session belongs to the debugger that enabled it: a *different* client
// may not drive it (kernel: EPERM). Only the resolved target itself (self-debug)
// or the registered debugger passes the permission gate.
TEST_F(DbgTrapDaemonTest, ForeignClientCannotDriveAnothersSession) {
  // Client A (kClientPid) self-enables debug, becoming its own debugger.
  int notifier = eventfd(0, EFD_CLOEXEC | EFD_NONBLOCK);
  ASSERT_GE(notifier, 0);
  ASSERT_EQ(enable_with_notifier(notifier, nullptr), 0);

  // A second, unrelated client B.
  constexpr rj_client_pid_t kOtherPid = 5555;
  uint32_t other_pid = 0;
  ASSERT_EQ(rj_vm_device_open(vm_, kOtherPid, &other_pid), ROCJITSU_STATUS_SUCCESS);
  ASSERT_NE(other_pid, 0u);

  // B targets A's session with a non-DISABLE op: rejected with -EPERM.
  kfd_ioctl_dbg_trap_args op{};
  op.pid = static_cast<uint32_t>(kClientPid); // target = A
  op.op = KFD_IOC_DBG_TRAP_SET_EXCEPTIONS_ENABLED;
  rj_vm_cmd_t cmd{};
  cmd.cmd = AMDKFD_IOC_DBG_TRAP;
  cmd.buf = &op;
  cmd.buf_size = sizeof(op);
  cmd.shared_handle = -1;
  rj_vm_execute_as(vm_, other_pid, &cmd); // caller = B
  EXPECT_EQ(cmd.result, -EPERM);

  rj_vm_device_close(vm_, other_pid);
  EXPECT_EQ(disable(), 0); // A tears down its session (closes the notifier)
}

// GET_DEVICE_SNAPSHOT through the production daemon dispatch, over the same
// cases the local path pins (count probe, zero stride, null buffer, an entry at
// the struct stride, and more entries than devices).
//
// The RemoteDriverDbgSnapshotTest suite answers with serve_one_ioctl_reply(), a
// stand-in that never runs reconstruct_embedded_pointers(): it echoes the arg
// struct and whatever tail the test tells it to. That is the right tool for
// pinning what the *client* does with a reply, but it can agree with a daemon
// that does not exist. rj_vm_execute_as() is the real thing -- it repoints
// snapshot_buf_ptr at the inline tail and hands the request to SimulatedKfd --
// so running the local contract through it is what makes the two transports
// comparable rather than separately self-consistent.
TEST_F(DbgTrapDaemonTest, DeviceSnapshotDispatchMatchesTheLocalContract) {
  int notifier = eventfd(0, EFD_CLOEXEC | EFD_NONBLOCK);
  ASSERT_GE(notifier, 0);
  ASSERT_EQ(enable_with_notifier(notifier, nullptr), 0);

  constexpr uint32_t kEntryBytes = sizeof(kfd_dbg_device_info_entry);
  constexpr uint32_t kDeviceTotal = 1; // the fixture config declares one GPU
  constexpr uint8_t kSentinel = 0xAB;

  // Lay the request out the way the transport does: the arg struct followed by
  // the inline tail that stands in for the caller's snapshot buffer. A tail is
  // what triggers the daemon's pointer reconstruction, so `tail_bytes == 0`
  // models the requests the client sends without one (count probe, zero
  // stride) -- there snapshot_buf_ptr survives as the client gave it, which is
  // why those cases pass a real buffer and assert it stays untouched.
  struct SnapshotResult {
    int rc;
    kfd_ioctl_dbg_trap_args args;
    std::vector<uint8_t> tail;
  };
  auto run_snapshot = [&](uint32_t num_devices, uint32_t entry_size, size_t tail_bytes,
                          uint64_t buf_ptr) {
    std::vector<uint8_t> payload(sizeof(kfd_ioctl_dbg_trap_args) + tail_bytes, kSentinel);
    kfd_ioctl_dbg_trap_args snap{};
    snap.pid = static_cast<uint32_t>(kClientPid);
    snap.op = KFD_IOC_DBG_TRAP_GET_DEVICE_SNAPSHOT;
    snap.device_snapshot.num_devices = num_devices;
    snap.device_snapshot.entry_size = entry_size;
    snap.device_snapshot.snapshot_buf_ptr = buf_ptr;
    std::memcpy(payload.data(), &snap, sizeof(snap));

    SnapshotResult result{};
    result.rc = execute(AMDKFD_IOC_DBG_TRAP, payload.data(), payload.size(), -1, nullptr);
    std::memcpy(&result.args, payload.data(), sizeof(result.args));
    result.tail.assign(payload.begin() + sizeof(kfd_ioctl_dbg_trap_args), payload.end());
    return result;
  };
  auto all_sentinel = [](const std::vector<uint8_t> &bytes, size_t from, size_t to) {
    return std::ranges::all_of(bytes.begin() + from, bytes.begin() + to,
                               [](uint8_t byte) { return byte == kSentinel; });
  };

  // A null buffer is rejected before any output is written, exactly as
  // DbgTrapDeviceSnapshotRejectsNullBufferWithoutWritingOutputs pins locally.
  // No tail, so the reconstruction leaves the null in place for the driver to
  // find -- this is the case the RemoteDriver rejects client-side, because on
  // the wire a null pointer would otherwise arrive as a reconstructed tail.
  {
    constexpr uint32_t kRequested = 2;
    constexpr uint32_t kStride = kEntryBytes + 16;
    auto null_buf = run_snapshot(kRequested, kStride, 0, 0);
    EXPECT_EQ(null_buf.rc, -EINVAL);
    EXPECT_EQ(null_buf.args.device_snapshot.num_devices, kRequested);
    EXPECT_EQ(null_buf.args.device_snapshot.entry_size, kStride);
  }

  // Count-only probe: no capacity, so the total is reported and nothing is
  // written.
  {
    std::array<uint8_t, kEntryBytes> caller_buf{};
    caller_buf.fill(kSentinel);
    auto probe = run_snapshot(0, kEntryBytes, 0, reinterpret_cast<uint64_t>(caller_buf.data()));
    EXPECT_EQ(probe.rc, 0);
    EXPECT_EQ(probe.args.device_snapshot.num_devices, kDeviceTotal);
    EXPECT_EQ(probe.args.device_snapshot.entry_size, kEntryBytes);
    EXPECT_TRUE(std::ranges::all_of(caller_buf, [](uint8_t byte) { return byte == kSentinel; }));
  }

  // Zero stride: success, the total reported, entry_size(OUT) zero, no bytes
  // written -- DbgTrapDeviceSnapshotZeroStrideReportsCountAndWritesNothing.
  {
    std::array<uint8_t, kEntryBytes> caller_buf{};
    caller_buf.fill(kSentinel);
    auto zero_stride =
        run_snapshot(kDeviceTotal, 0, 0, reinterpret_cast<uint64_t>(caller_buf.data()));
    EXPECT_EQ(zero_stride.rc, 0);
    EXPECT_EQ(zero_stride.args.device_snapshot.num_devices, kDeviceTotal);
    EXPECT_EQ(zero_stride.args.device_snapshot.entry_size, 0u);
    EXPECT_TRUE(std::ranges::all_of(caller_buf, [](uint8_t byte) { return byte == kSentinel; }));
  }

  // One entry at the compact stride the client transmits: the agent lands in
  // the tail, which is the buffer the client scatters into the caller's slots.
  {
    auto filled = run_snapshot(kDeviceTotal, kEntryBytes, kEntryBytes, 0xDEADBEEF);
    ASSERT_EQ(filled.rc, 0);
    EXPECT_EQ(filled.args.device_snapshot.num_devices, kDeviceTotal);
    EXPECT_EQ(filled.args.device_snapshot.entry_size, kEntryBytes);
    ASSERT_EQ(filled.tail.size(), kEntryBytes);
    kfd_dbg_device_info_entry entry{};
    std::memcpy(&entry, filled.tail.data(), sizeof(entry));
    EXPECT_EQ(entry.gpu_id, kGpuId);
    // The same fields rocdbgapi's agent_snapshot fatal-errors on if zero.
    EXPECT_NE(entry.simd_count, 0u);
    EXPECT_NE(entry.max_waves_per_simd, 0u);
    EXPECT_NE(entry.array_count, 0u);
    EXPECT_NE(entry.num_xcc, 0u);
  }

  // Capacity beyond the device total: the driver fills what exists and leaves
  // the rest of the buffer as the caller left it.
  {
    auto oversized = run_snapshot(kDeviceTotal + 1, kEntryBytes, 2 * kEntryBytes, 0xDEADBEEF);
    ASSERT_EQ(oversized.rc, 0);
    EXPECT_EQ(oversized.args.device_snapshot.num_devices, kDeviceTotal);
    ASSERT_EQ(oversized.tail.size(), 2 * kEntryBytes);
    kfd_dbg_device_info_entry entry{};
    std::memcpy(&entry, oversized.tail.data(), sizeof(entry));
    EXPECT_EQ(entry.gpu_id, kGpuId);
    EXPECT_TRUE(all_sentinel(oversized.tail, kEntryBytes, 2 * kEntryBytes))
        << "the daemon wrote past the devices it enumerated";
  }

  EXPECT_EQ(disable(), 0);
}

// GET_QUEUE_SNAPSHOT through the same production daemon dispatch, over the
// cases the local path pins: a live queue's metadata reconstructed into the
// inline tail, a null buffer with queues to report, and a request that declares
// entries but carries no tail for them.
TEST_F(DbgTrapDaemonTest, QueueSnapshotReconstructsInlineBufferAndValidatesErrors) {
  constexpr uint64_t kQueueMemoryBase = 0x100000;
  constexpr uint64_t kQueueDescriptorAddress = kQueueMemoryBase + 0x1000;
  constexpr uint64_t kCtxSaveAddress = kQueueMemoryBase + 0x2000;
  constexpr uint32_t kCtxSaveSize = 0x8000;
  kfd_ioctl_alloc_memory_of_gpu_args allocation{};
  allocation.va_addr = kQueueMemoryBase;
  allocation.mmap_offset = kQueueMemoryBase;
  allocation.size = 0xA000;
  allocation.gpu_id = kGpuId;
  allocation.flags = KFD_IOC_ALLOC_MEM_FLAGS_USERPTR | KFD_IOC_ALLOC_MEM_FLAGS_WRITABLE |
                     KFD_IOC_ALLOC_MEM_FLAGS_NO_SUBSTITUTE | KFD_IOC_ALLOC_MEM_FLAGS_AQL_QUEUE_MEM |
                     KFD_IOC_ALLOC_MEM_FLAGS_COHERENT;
  ASSERT_EQ(execute(AMDKFD_IOC_ALLOC_MEMORY_OF_GPU, &allocation, sizeof(allocation), -1, nullptr),
            0);
  ASSERT_TRUE(map_queue_allocation(allocation));

  kfd_ioctl_create_queue_args queue{};
  queue.gpu_id = kGpuId;
  queue.queue_type = KFD_IOC_QUEUE_TYPE_COMPUTE_AQL;
  queue.ring_base_address = kQueueMemoryBase;
  queue.ring_size = 4096;
  queue.read_pointer_address = kQueueDescriptorAddress + offsetof(amd_queue_t, read_dispatch_id);
  queue.write_pointer_address = kQueueDescriptorAddress + offsetof(amd_queue_t, write_dispatch_id);
  queue.ctx_save_restore_address = kCtxSaveAddress;
  queue.ctx_save_restore_size = kCtxSaveSize;
  ASSERT_EQ(execute(AMDKFD_IOC_CREATE_QUEUE, &queue, sizeof(queue), -1, nullptr), 0);

  int notifier = eventfd(0, EFD_CLOEXEC | EFD_NONBLOCK);
  ASSERT_GE(notifier, 0);
  ASSERT_EQ(enable_with_notifier(notifier, nullptr), 0);

  std::array<uint8_t, sizeof(kfd_ioctl_dbg_trap_args) + sizeof(kfd_queue_snapshot_entry)> payload{};
  auto *snap = reinterpret_cast<kfd_ioctl_dbg_trap_args *>(payload.data());
  snap->pid = static_cast<uint32_t>(kClientPid);
  snap->op = KFD_IOC_DBG_TRAP_GET_QUEUE_SNAPSHOT;
  snap->queue_snapshot.num_queues = 1;
  snap->queue_snapshot.entry_size = sizeof(kfd_queue_snapshot_entry);
  snap->queue_snapshot.snapshot_buf_ptr = 0xDEADBEEF; // daemon must replace this client pointer
  ASSERT_EQ(execute(AMDKFD_IOC_DBG_TRAP, payload.data(), payload.size(), -1, nullptr), 0);

  const auto *entry = reinterpret_cast<const kfd_queue_snapshot_entry *>(
      payload.data() + sizeof(kfd_ioctl_dbg_trap_args));
  EXPECT_EQ(snap->queue_snapshot.num_queues, 1u);
  EXPECT_EQ(entry->queue_id, queue.queue_id);
  EXPECT_EQ(entry->gpu_id, kGpuId);
  EXPECT_EQ(entry->ctx_save_restore_address, queue.ctx_save_restore_address);
  EXPECT_EQ(entry->exception_status, KFD_EC_MASK(EC_QUEUE_NEW));

  // A null buffer survives reconstruction (rj_vm.cpp only repoints a non-null
  // one), so the driver sees the null the caller sent. With a queue to report
  // and nowhere to put it that is -EFAULT, and nothing is written.
  constexpr uint8_t kSentinel = 0xAB;
  std::array<uint8_t, sizeof(kfd_ioctl_dbg_trap_args) + sizeof(kfd_queue_snapshot_entry)>
      null_queue_payload;
  null_queue_payload.fill(kSentinel);
  auto *null_queue = reinterpret_cast<kfd_ioctl_dbg_trap_args *>(null_queue_payload.data());
  *null_queue = {};
  null_queue->pid = static_cast<uint32_t>(kClientPid);
  null_queue->op = KFD_IOC_DBG_TRAP_GET_QUEUE_SNAPSHOT;
  null_queue->queue_snapshot.num_queues = 1;
  null_queue->queue_snapshot.entry_size = sizeof(kfd_queue_snapshot_entry);
  ASSERT_EQ(execute(AMDKFD_IOC_DBG_TRAP, null_queue_payload.data(), null_queue_payload.size(), -1,
                    nullptr),
            -EFAULT);
  EXPECT_EQ(null_queue->queue_snapshot.snapshot_buf_ptr, 0u);
  EXPECT_TRUE(std::ranges::all_of(null_queue_payload.begin() + sizeof(kfd_ioctl_dbg_trap_args),
                                  null_queue_payload.end(),
                                  [](uint8_t byte) { return byte == kSentinel; }));

  // The device op reaches the same null the same way, but answers it with
  // -EINVAL: kfd_dbg_trap_device_snapshot() validates the buffer before writing
  // any output, which is what DeviceSnapshotDispatchMatchesTheLocalContract and
  // DbgTrapDeviceSnapshotRejectsNullBufferWithoutWritingOutputs pin. The two ops
  // differ here because the drivers they mirror do.
  std::array<uint8_t, sizeof(kfd_ioctl_dbg_trap_args) + sizeof(kfd_dbg_device_info_entry)>
      null_device_payload;
  null_device_payload.fill(kSentinel);
  auto *null_device = reinterpret_cast<kfd_ioctl_dbg_trap_args *>(null_device_payload.data());
  *null_device = {};
  null_device->pid = static_cast<uint32_t>(kClientPid);
  null_device->op = KFD_IOC_DBG_TRAP_GET_DEVICE_SNAPSHOT;
  null_device->device_snapshot.num_devices = 1;
  null_device->device_snapshot.entry_size = sizeof(kfd_dbg_device_info_entry);
  ASSERT_EQ(execute(AMDKFD_IOC_DBG_TRAP, null_device_payload.data(), null_device_payload.size(), -1,
                    nullptr),
            -EINVAL);
  EXPECT_EQ(null_device->device_snapshot.snapshot_buf_ptr, 0u);
  EXPECT_EQ(null_device->device_snapshot.num_devices, 1u)
      << "a rejected request must not report a device total";
  EXPECT_EQ(null_device->device_snapshot.entry_size, sizeof(kfd_dbg_device_info_entry));
  EXPECT_TRUE(std::ranges::all_of(null_device_payload.begin() + sizeof(kfd_ioctl_dbg_trap_args),
                                  null_device_payload.end(),
                                  [](uint8_t byte) { return byte == kSentinel; }));

  // Entries declared with no tail to hold them: the payload is one arg struct
  // short of what num_queues * entry_size demands, so the request is malformed.
  kfd_ioctl_dbg_trap_args missing_inline{};
  missing_inline.pid = static_cast<uint32_t>(kClientPid);
  missing_inline.op = KFD_IOC_DBG_TRAP_GET_QUEUE_SNAPSHOT;
  missing_inline.queue_snapshot.num_queues = 1;
  missing_inline.queue_snapshot.entry_size = sizeof(kfd_queue_snapshot_entry);
  EXPECT_EQ(execute(AMDKFD_IOC_DBG_TRAP, &missing_inline, sizeof(missing_inline), -1, nullptr),
            -EINVAL);

  kfd_ioctl_destroy_queue_args destroy{};
  destroy.queue_id = queue.queue_id;
  EXPECT_EQ(execute(AMDKFD_IOC_DESTROY_QUEUE, &destroy, sizeof(destroy), -1, nullptr), 0);
  kfd_ioctl_free_memory_of_gpu_args free{};
  free.handle = allocation.handle;
  EXPECT_EQ(execute(AMDKFD_IOC_FREE_MEMORY_OF_GPU, &free, sizeof(free), -1, nullptr), 0);
  EXPECT_EQ(disable(), 0);
}

// CREATE_QUEUE has to read the debugger exception fields from the client's
// context-save allocation. That allocation is ordinary client memory in ROCr,
// so it is intentionally outside the GPU allocation that backs the queue.
TEST_F(DbgTrapDaemonTest, CreateQueueReadsClientOwnedContextSaveFields) {
  int notifier = eventfd(0, EFD_CLOEXEC);
  ASSERT_GE(notifier, 0);
  ASSERT_EQ(enable_with_notifier(notifier, nullptr), 0);

  constexpr uint64_t kQueueMemoryBase = 0x100000;
  constexpr uint64_t kQueueDescriptorAddress = kQueueMemoryBase + 0x1000;
  constexpr uint32_t kCtxSaveSize = 0x8000;
  kfd_ioctl_alloc_memory_of_gpu_args allocation{};
  allocation.va_addr = kQueueMemoryBase;
  allocation.mmap_offset = kQueueMemoryBase;
  allocation.size = 0x2000;
  allocation.gpu_id = kGpuId;
  allocation.flags = KFD_IOC_ALLOC_MEM_FLAGS_USERPTR | KFD_IOC_ALLOC_MEM_FLAGS_WRITABLE |
                     KFD_IOC_ALLOC_MEM_FLAGS_NO_SUBSTITUTE | KFD_IOC_ALLOC_MEM_FLAGS_AQL_QUEUE_MEM |
                     KFD_IOC_ALLOC_MEM_FLAGS_COHERENT;
  ASSERT_EQ(execute(AMDKFD_IOC_ALLOC_MEMORY_OF_GPU, &allocation, sizeof(allocation), -1, nullptr),
            0);

  std::vector<std::byte> client_ctx_save(kCtxSaveSize);
  uint64_t exception_status = 0;
  const uint64_t exception_status_address = reinterpret_cast<uint64_t>(&exception_status);
  constexpr uint64_t kExceptionEventId = 37;
  constexpr size_t kErrorReasonOffset = 6 * sizeof(uint32_t);
  std::memcpy(client_ctx_save.data() + kErrorReasonOffset, &exception_status_address,
              sizeof(exception_status_address));
  std::memcpy(client_ctx_save.data() + kErrorReasonOffset + sizeof(exception_status_address),
              &kExceptionEventId, sizeof(kExceptionEventId));

  kfd_ioctl_create_queue_args queue{};
  queue.gpu_id = kGpuId;
  queue.queue_type = KFD_IOC_QUEUE_TYPE_COMPUTE_AQL;
  queue.ring_base_address = kQueueMemoryBase;
  queue.ring_size = 4096;
  queue.read_pointer_address = kQueueDescriptorAddress + offsetof(amd_queue_t, read_dispatch_id);
  queue.write_pointer_address = kQueueDescriptorAddress + offsetof(amd_queue_t, write_dispatch_id);
  queue.ctx_save_restore_address = reinterpret_cast<uint64_t>(client_ctx_save.data());
  queue.ctx_save_restore_size = kCtxSaveSize;
  ASSERT_EQ(execute(AMDKFD_IOC_CREATE_QUEUE, &queue, sizeof(queue), -1, nullptr), 0);

  kfd_ioctl_destroy_queue_args destroy{};
  destroy.queue_id = queue.queue_id;
  EXPECT_EQ(execute(AMDKFD_IOC_DESTROY_QUEUE, &destroy, sizeof(destroy), -1, nullptr), 0);
  kfd_ioctl_free_memory_of_gpu_args free{};
  free.handle = allocation.handle;
  EXPECT_EQ(execute(AMDKFD_IOC_FREE_MEMORY_OF_GPU, &free, sizeof(free), -1, nullptr), 0);
  EXPECT_EQ(disable(), 0);
}

TEST_F(DbgTrapDaemonTest, VmDestructionDrainsAnOpenProcessWithALiveQueue) {
  constexpr uint64_t kQueueMemoryBase = 0x100000;
  constexpr uint64_t kQueueDescriptorAddress = kQueueMemoryBase + 0x1000;
  constexpr uint64_t kCtxSaveAddress = kQueueMemoryBase + 0x2000;
  constexpr uint32_t kCtxSaveSize = 0x8000;
  kfd_ioctl_alloc_memory_of_gpu_args allocation{};
  allocation.va_addr = kQueueMemoryBase;
  allocation.mmap_offset = kQueueMemoryBase;
  allocation.size = 0xA000;
  allocation.gpu_id = kGpuId;
  allocation.flags = KFD_IOC_ALLOC_MEM_FLAGS_USERPTR | KFD_IOC_ALLOC_MEM_FLAGS_WRITABLE |
                     KFD_IOC_ALLOC_MEM_FLAGS_NO_SUBSTITUTE | KFD_IOC_ALLOC_MEM_FLAGS_AQL_QUEUE_MEM |
                     KFD_IOC_ALLOC_MEM_FLAGS_COHERENT;
  ASSERT_EQ(execute(AMDKFD_IOC_ALLOC_MEMORY_OF_GPU, &allocation, sizeof(allocation), -1, nullptr),
            0);
  ASSERT_TRUE(map_queue_allocation(allocation));

  kfd_ioctl_create_queue_args queue{};
  queue.gpu_id = kGpuId;
  queue.queue_type = KFD_IOC_QUEUE_TYPE_COMPUTE_AQL;
  queue.ring_base_address = kQueueMemoryBase;
  queue.ring_size = 4096;
  queue.read_pointer_address = kQueueDescriptorAddress + offsetof(amd_queue_t, read_dispatch_id);
  queue.write_pointer_address = kQueueDescriptorAddress + offsetof(amd_queue_t, write_dispatch_id);
  queue.ctx_save_restore_address = kCtxSaveAddress;
  queue.ctx_save_restore_size = kCtxSaveSize;
  ASSERT_EQ(execute(AMDKFD_IOC_CREATE_QUEUE, &queue, sizeof(queue), -1, nullptr), 0);

  // Leave both the process and queue live. TearDown must destroy the KFD
  // frontend before the VM services and adopted XCD children it references.
  process_id_ = 0;
}

TEST_F(DbgTrapDaemonTest, QueueControlReconstructsRequestedIdsAndReportsInvalidQueues) {
  kfd_ioctl_runtime_enable_args runtime{};
  runtime.mode_mask = KFD_RUNTIME_ENABLE_MODE_ENABLE_MASK;
  ASSERT_EQ(execute(AMDKFD_IOC_RUNTIME_ENABLE, &runtime, sizeof(runtime), -1, nullptr), 0);

  constexpr uint64_t kQueueMemoryBase = 0x100000;
  constexpr uint64_t kQueueDescriptorAddress = kQueueMemoryBase + 0x1000;
  constexpr uint64_t kCtxSaveAddress = kQueueMemoryBase + 0x2000;
  constexpr uint32_t kCtxSaveSize = 0x8000;
  kfd_ioctl_alloc_memory_of_gpu_args allocation{};
  allocation.va_addr = kQueueMemoryBase;
  allocation.mmap_offset = kQueueMemoryBase;
  allocation.size = 0xA000;
  allocation.gpu_id = kGpuId;
  allocation.flags = KFD_IOC_ALLOC_MEM_FLAGS_USERPTR | KFD_IOC_ALLOC_MEM_FLAGS_WRITABLE |
                     KFD_IOC_ALLOC_MEM_FLAGS_NO_SUBSTITUTE | KFD_IOC_ALLOC_MEM_FLAGS_AQL_QUEUE_MEM |
                     KFD_IOC_ALLOC_MEM_FLAGS_COHERENT;
  ASSERT_EQ(execute(AMDKFD_IOC_ALLOC_MEMORY_OF_GPU, &allocation, sizeof(allocation), -1, nullptr),
            0);
  ASSERT_TRUE(map_queue_allocation(allocation));

  kfd_ioctl_create_queue_args queue{};
  queue.gpu_id = kGpuId;
  queue.queue_type = KFD_IOC_QUEUE_TYPE_COMPUTE_AQL;
  queue.ring_base_address = kQueueMemoryBase;
  queue.ring_size = 4096;
  queue.read_pointer_address = kQueueDescriptorAddress + offsetof(amd_queue_t, read_dispatch_id);
  queue.write_pointer_address = kQueueDescriptorAddress + offsetof(amd_queue_t, write_dispatch_id);
  queue.ctx_save_restore_address = kCtxSaveAddress;
  queue.ctx_save_restore_size = kCtxSaveSize;
  ASSERT_EQ(execute(AMDKFD_IOC_CREATE_QUEUE, &queue, sizeof(queue), -1, nullptr), 0);

  int notifier = eventfd(0, EFD_CLOEXEC | EFD_NONBLOCK);
  ASSERT_GE(notifier, 0);
  ASSERT_EQ(enable_with_notifier(notifier, nullptr), 0);

  // Clear EC_QUEUE_NEW; real KFD rejects suspension until the debugger has
  // observed and cleared that queue lifecycle event.
  std::array<uint8_t, sizeof(kfd_ioctl_dbg_trap_args) + sizeof(kfd_queue_snapshot_entry)>
      snapshot_payload{};
  auto *snapshot = reinterpret_cast<kfd_ioctl_dbg_trap_args *>(snapshot_payload.data());
  snapshot->pid = static_cast<uint32_t>(kClientPid);
  snapshot->op = KFD_IOC_DBG_TRAP_GET_QUEUE_SNAPSHOT;
  snapshot->queue_snapshot.exception_mask = KFD_EC_MASK(EC_QUEUE_NEW);
  snapshot->queue_snapshot.num_queues = 1;
  snapshot->queue_snapshot.entry_size = sizeof(kfd_queue_snapshot_entry);
  snapshot->queue_snapshot.snapshot_buf_ptr = 1;
  ASSERT_EQ(
      execute(AMDKFD_IOC_DBG_TRAP, snapshot_payload.data(), snapshot_payload.size(), -1, nullptr),
      0);

  constexpr uint32_t kMissingQueue = 0x1234;
  constexpr uint32_t kInvalid = uint32_t{1} << KFD_DBG_QUEUE_INVALID_BIT;
  std::array<uint8_t, sizeof(kfd_ioctl_dbg_trap_args) + 2 * sizeof(uint32_t)> suspend_payload{};
  auto *suspend = reinterpret_cast<kfd_ioctl_dbg_trap_args *>(suspend_payload.data());
  suspend->pid = static_cast<uint32_t>(kClientPid);
  suspend->op = KFD_IOC_DBG_TRAP_SUSPEND_QUEUES;
  suspend->suspend_queues.queue_array_ptr = 1;
  suspend->suspend_queues.num_queues = 2;
  auto *suspend_ids = reinterpret_cast<uint32_t *>(suspend_payload.data() + sizeof(*suspend));
  suspend_ids[0] = queue.queue_id;
  suspend_ids[1] = kMissingQueue;
  EXPECT_EQ(
      execute(AMDKFD_IOC_DBG_TRAP, suspend_payload.data(), suspend_payload.size(), -1, nullptr), 1);
  EXPECT_EQ(suspend_ids[0], queue.queue_id);
  EXPECT_EQ(suspend_ids[1], kMissingQueue | kInvalid);

  std::array<uint8_t, sizeof(kfd_ioctl_dbg_trap_args) + sizeof(uint32_t)> resume_payload{};
  auto *resume = reinterpret_cast<kfd_ioctl_dbg_trap_args *>(resume_payload.data());
  resume->pid = static_cast<uint32_t>(kClientPid);
  resume->op = KFD_IOC_DBG_TRAP_RESUME_QUEUES;
  resume->resume_queues.queue_array_ptr = 1;
  resume->resume_queues.num_queues = 1;
  auto *resume_id = reinterpret_cast<uint32_t *>(resume_payload.data() + sizeof(*resume));
  *resume_id = queue.queue_id;
  EXPECT_EQ(execute(AMDKFD_IOC_DBG_TRAP, resume_payload.data(), resume_payload.size(), -1, nullptr),
            1);
  EXPECT_EQ(*resume_id, queue.queue_id);

  kfd_ioctl_destroy_queue_args destroy{};
  destroy.queue_id = queue.queue_id;
  EXPECT_EQ(execute(AMDKFD_IOC_DESTROY_QUEUE, &destroy, sizeof(destroy), -1, nullptr), 0);
  kfd_ioctl_free_memory_of_gpu_args free{};
  free.handle = allocation.handle;
  EXPECT_EQ(execute(AMDKFD_IOC_FREE_MEMORY_OF_GPU, &free, sizeof(free), -1, nullptr), 0);
  EXPECT_EQ(disable(), 0);
}

// --- RemoteDriver DBG_TRAP snapshot response copy-back ---
//
// The client saves the caller's snapshot buffer pointer and capacity
// (num_devices * entry_size) before serialization, then on the response only
// writes it back on success, clamped to that capacity. This guards daemon mode
// against a failed op (e.g. -ENOSYS) mutating caller memory and against a
// daemon-returned count larger than the caller's buffer.

// Closes an fd however the enclosing scope exits. A daemon stand-in that
// returns early without closing leaves the client blocked in rpc_recv_msg()
// waiting for an EOF that never arrives, which hangs the run instead of
// failing the test. util::UniqueHandle already owns a POSIX fd exactly this
// way, so there is nothing to hand-roll.
using CloseOnScopeExit = util::UniqueHandle;

void check_mmap_reply_ownership(bool fallback) {
  // Flush the re-exec banner before TSan can flush stdout under the zero limit.
  ASSERT_EQ(std::fflush(stdout), 0);
  if (fallback) {
    const rlimit zero{};
    ASSERT_EQ(setrlimit(RLIMIT_FSIZE, &zero), 0);
  }
  const long page_size = sysconf(_SC_PAGESIZE);
  ASSERT_GT(page_size, 0);
  const size_t page = static_cast<size_t>(page_size);
  CloseOnScopeExit backing{rocjitsu::create_memory_backing(page)};
  ASSERT_TRUE(backing);
  if (fallback) {
    ASSERT_TRUE(rocjitsu::is_memory_backing_token(backing.get()));
  }
  struct stat identity {};
  ASSERT_EQ(fstat(backing.get(), &identity), 0);
  int server_fd = -1;
  const auto aliases = [&] {
    size_t count = 0;
    for (const auto &entry : std::filesystem::directory_iterator("/proc/self/fd")) {
      struct stat info {};
      const int fd = std::stoi(entry.path().filename().string());
      // The server may close its RPC socket concurrently with this scan.
      if (fd == server_fd) {
        continue;
      }
      if (fstat(fd, &info) == 0 && info.st_dev == identity.st_dev &&
          info.st_ino == identity.st_ino) {
        ++count;
      }
    }
    return count;
  };
  ASSERT_EQ(aliases(), 1);

  int sv[2];
  ASSERT_EQ(socketpair(AF_UNIX, SOCK_STREAM, 0, sv), 0);
  server_fd = sv[1];
  std::jthread server([&] {
    const CloseOnScopeExit closer{server_fd};
    unsigned mmap_count = 0;
    rocjitsu::RpcHeader request{};
    while (rocjitsu::rpc_recv_exact(server_fd, &request, sizeof(request))) {
      std::vector<uint8_t> payload(request.payload_bytes);
      ASSERT_TRUE(rocjitsu::rpc_recv_exact(server_fd, payload.data(), payload.size()));
      int transferred = -1;
      if (request.opcode == rocjitsu::RPC_IOCTL) {
        ASSERT_GE(payload.size(), sizeof(rocjitsu::RpcIoctlRequest));
        rocjitsu::RpcIoctlRequest ioctl_request{};
        std::memcpy(&ioctl_request, payload.data(), sizeof(ioctl_request));
        if (ioctl_request.ioctl_cmd == AMDKFD_IOC_ALLOC_MEMORY_OF_GPU) {
          transferred = backing.get();
        } else {
          ASSERT_EQ(ioctl_request.ioctl_cmd, AMDKFD_IOC_FREE_MEMORY_OF_GPU);
        }
        payload.erase(payload.begin(), payload.begin() + sizeof(ioctl_request));
      } else {
        ASSERT_EQ(request.opcode, rocjitsu::RPC_MMAP);
        // Later replies omit the descriptor, exercising the stored allocation fd.
        if (mmap_count++ < 6) {
          transferred = backing.get();
        }
        payload.assign(sizeof(rocjitsu::RpcMmapResponse), 0);
      }
      rocjitsu::RpcHeader response{};
      response.opcode = request.opcode;
      response.request_id = request.request_id;
      response.payload_bytes = payload.size();
      std::vector<uint8_t> reply(sizeof(response) + payload.size());
      std::memcpy(reply.data(), &response, sizeof(response));
      std::memcpy(reply.data() + sizeof(response), payload.data(), payload.size());
      ASSERT_EQ(rocjitsu::rpc_send_msg(server_fd, reply.data(), reply.size(),
                                       transferred >= 0 ? &transferred : nullptr,
                                       transferred >= 0 ? 1 : 0),
                reply.size());
    }
  });
  {
    rocjitsu::RemoteDriver driver(sv[0]);
    kfd_ioctl_alloc_memory_of_gpu_args allocation{};
    allocation.handle = 1;
    allocation.size = page;
    ASSERT_EQ(driver.ioctl(AMDKFD_IOC_ALLOC_MEMORY_OF_GPU, &allocation), 0);
    ASSERT_EQ(aliases(), 2);
    // Fill the client table while the peer still sends SCM_RIGHTS.
    // Use the retained allocation only for its matching offset.
    if (!fallback) {
      rlimit saved{};
      ASSERT_EQ(getrlimit(RLIMIT_NOFILE, &saved), 0);
      const int first_free = dup(backing.get());
      ASSERT_GE(first_free, 0);
      ASSERT_EQ(close(first_free), 0);
      auto full = saved;
      full.rlim_cur = first_free;
      ASSERT_EQ(setrlimit(RLIMIT_NOFILE, &full), 0);
      auto *view = driver.mmap(nullptr, page, PROT_READ | PROT_WRITE, MAP_SHARED, 1 << 12);
      auto *missing = driver.mmap(nullptr, page, PROT_READ, MAP_SHARED, 2 << 12);
      const int error = errno;
      ASSERT_EQ(setrlimit(RLIMIT_NOFILE, &saved), 0);
      ASSERT_NE(view, MAP_FAILED);
      *static_cast<unsigned char *>(view) = 19;
      unsigned char value{};
      EXPECT_EQ(pread(backing.get(), &value, 1, 0), 1);
      EXPECT_EQ(value, 19);
      EXPECT_EQ(munmap(view, page), 0);
      EXPECT_EQ(missing, MAP_FAILED);
      EXPECT_EQ(error, EMFILE);
    }
    for (unsigned index = 0; index < 12; ++index) {
      SCOPED_TRACE(index);
      const unsigned operation = index % 3;
      const size_t length = operation == 1 ? 2 * page : page;
      void *addr = operation == 2 ? reinterpret_cast<void *>(1) : nullptr;
      const int flags = MAP_SHARED | (addr ? MAP_FIXED : 0);
      auto *view = driver.mmap(addr, length, PROT_READ | PROT_WRITE, flags,
                               static_cast<off_t>(allocation.handle << 12));
      const int mapping_errno = errno;
      if (operation == 0) {
        ASSERT_NE(view, MAP_FAILED);
        *static_cast<unsigned char *>(view) = 0x5A;
        EXPECT_EQ(aliases(), 2);
        ASSERT_EQ(munmap(view, length), 0);
      } else {
        EXPECT_EQ(view, MAP_FAILED);
        EXPECT_EQ(mapping_errno, EINVAL);
      }
      EXPECT_EQ(aliases(), 2);
    }
    kfd_ioctl_free_memory_of_gpu_args freed{};
    freed.handle = allocation.handle;
    ASSERT_EQ(driver.ioctl(AMDKFD_IOC_FREE_MEMORY_OF_GPU, &freed), 0);
    EXPECT_EQ(aliases(), 1);
  }
  server.join();
  EXPECT_EQ(aliases(), 1);
  backing.reset();
  EXPECT_EQ(aliases(), 0);
}

TEST(RemoteDriverMmapDeathTest, ReleasesUnforcedRepliesAndPreservesStoredBacking) {
  ASSERT_EXIT(
      {
        check_mmap_reply_ownership(false);
        _exit(::testing::Test::HasFailure() ? 1 : 0);
      },
      ::testing::ExitedWithCode(0), "");
}

TEST(RemoteDriverMmapDeathTest, ReleasesFallbackRepliesAndPreservesStoredBacking) {
  ASSERT_EXIT(
      {
        check_mmap_reply_ownership(true);
        _exit(::testing::Test::HasFailure() ? 1 : 0);
      },
      ::testing::ExitedWithCode(0), "");
}

TEST(RemoteDriverExportTest, ExportRequiresTransferredDescriptor) {
  constexpr size_t bytes = 4 * 1024 * 1024;
  constexpr uint32_t mapping_flags = KFD_IOC_ALLOC_MEM_FLAGS_GTT;
  const CloseOnScopeExit backing{memfd_create("export", 0)};
  ASSERT_TRUE(backing);
  ASSERT_EQ(ftruncate(backing.get(), bytes), 0);
  const CloseOnScopeExit unrelated{::open("/dev/null", O_RDONLY)};
  ASSERT_TRUE(unrelated);
  for (const bool transfer : {false, true}) {
    SCOPED_TRACE(transfer);
    int sv[2];
    ASSERT_EQ(socketpair(AF_UNIX, SOCK_STREAM, 0, sv), 0);
    const int slot = dup(unrelated.get());
    ASSERT_GE(slot, 0);
    ASSERT_EQ(close(slot), 0);
    std::jthread server([&, server_fd = sv[1]] {
      const CloseOnScopeExit closer{server_fd};
      rocjitsu::RpcHeader header{};
      ASSERT_TRUE(rocjitsu::rpc_recv_exact(server_fd, &header, sizeof(header)));
      std::vector<uint8_t> request(header.payload_bytes);
      ASSERT_TRUE(rocjitsu::rpc_recv_exact(server_fd, request.data(), request.size()));
      kfd_ioctl_export_dmabuf_args exported{};
      // A daemon fd number may happen to identify a valid, unrelated client fd.
      exported.dmabuf_fd = unrelated.get();
      rocjitsu::RpcHeader response{};
      response.opcode = rocjitsu::RPC_IOCTL;
      response.request_id = header.request_id;
      response.payload_bytes = sizeof(exported) + sizeof(mapping_flags);
      if (transfer) {
        const int fd = backing.get();
        ASSERT_EQ(rocjitsu::rpc_send_msg(server_fd, &response, sizeof(response), &fd, 1),
                  sizeof(response));
        // The reply is not complete until we send its payload. Replace
        // the received alias in that interval, before the caller can
        // publish it. The file and policy must travel together.
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
        while (!rocjitsu::PrivateKfdFd::owns(slot) && std::chrono::steady_clock::now() < deadline) {
          std::this_thread::yield();
        }
        ASSERT_TRUE(rocjitsu::PrivateKfdFd::owns(slot));
        EXPECT_EQ(
            rocjitsu::PrivateKfdFd::replace(slot, [&](int) { return dup2(unrelated.get(), slot); }),
            slot);
      } else {
        ASSERT_TRUE(rocjitsu::rpc_send_exact(server_fd, &response, sizeof(response)));
      }
      ASSERT_TRUE(rocjitsu::rpc_send_exact(server_fd, &exported, sizeof(exported)));
      ASSERT_TRUE(rocjitsu::rpc_send_exact(server_fd, &mapping_flags, sizeof(mapping_flags)));
    });
    rocjitsu::RemoteDriver driver(sv[0]);
    kfd_ioctl_export_dmabuf_args exported{};
    rocjitsu::RemoteDriver::ExportedBuffer buffer;
    EXPECT_EQ(driver.ioctl(AMDKFD_IOC_EXPORT_DMABUF, &exported, {}, &buffer),
              transfer ? 0 : -EPROTO);
    if (transfer) {
      EXPECT_EQ(buffer.mapping_flags, mapping_flags);
      const CloseOnScopeExit received{buffer.fd.release()};
      EXPECT_EQ(received.get(), static_cast<int>(exported.dmabuf_fd));
      EXPECT_NE(received.get(), slot);
      EXPECT_EQ(close(slot), 0);
      EXPECT_NE(received.get(), unrelated.get());
      struct stat info {};
      ASSERT_EQ(fstat(received.get(), &info), 0);
      EXPECT_EQ(info.st_size, bytes);
    } else {
      EXPECT_EQ(buffer.mapping_flags, 0u);
      EXPECT_EQ(static_cast<int>(exported.dmabuf_fd), -1);
    }
    EXPECT_GE(fcntl(unrelated.get(), F_GETFD), 0);
    server.join();
  }
}

static void check_refused_allocation(bool vacant_source) {
  int sv[2];
  ASSERT_EQ(socketpair(AF_UNIX, SOCK_STREAM, 0, sv), 0);
  const CloseOnScopeExit backing{memfd_create("busy-reply", MFD_CLOEXEC)};
  ASSERT_TRUE(backing);
  const CloseOnScopeExit slot{dup(backing.get())};
  ASSERT_TRUE(slot);
  std::jthread server([&] {
    const CloseOnScopeExit peer{sv[1]};
    for (unsigned long op : {AMDKFD_IOC_ALLOC_MEMORY_OF_GPU, AMDKFD_IOC_GET_VERSION}) {
      rocjitsu::RpcHeader header{};
      ASSERT_TRUE(rocjitsu::rpc_recv_exact(peer.get(), &header, sizeof(header)));
      rocjitsu::RpcIoctlRequest request{};
      ASSERT_TRUE(rocjitsu::rpc_recv_exact(peer.get(), &request, sizeof(request)));
      ASSERT_EQ(request.ioctl_cmd, op);
      header.payload_bytes -= sizeof(request);
      std::vector<uint8_t> data(header.payload_bytes);
      ASSERT_TRUE(rocjitsu::rpc_recv_exact(peer.get(), data.data(), data.size()));
      const int fd = backing.get();
      const bool alloc = op == AMDKFD_IOC_ALLOC_MEMORY_OF_GPU;
      if (alloc) {
        header.opcode = rocjitsu::RPC_ACCEPT_ALLOCATION;
        kfd_ioctl_alloc_memory_of_gpu_args reply{};
        reply.handle = 42;
        ASSERT_EQ(data.size(), sizeof(reply));
        std::memcpy(data.data(), &reply, sizeof(reply));
      }
      ASSERT_EQ(rocjitsu::rpc_send_msg(peer.get(), &header, sizeof(header), &fd, alloc ? 1 : 0),
                sizeof(header));
      ASSERT_TRUE(rocjitsu::rpc_send_exact(peer.get(), data.data(), data.size()));
      if (alloc) {
        rocjitsu::RpcHeader undo{};
        ASSERT_TRUE(rocjitsu::rpc_recv_exact(peer.get(), &undo, sizeof(undo)));
        ASSERT_EQ(undo.opcode, rocjitsu::RPC_ABORT_ALLOCATION);
        ASSERT_EQ(undo.request_id, header.request_id);
        ASSERT_EQ(undo.payload_bytes, 0u);
        ASSERT_TRUE(rocjitsu::rpc_send_exact(peer.get(), &undo, sizeof(undo)));
      }
    }
  });
  rocjitsu::RemoteDriver driver(sv[0]);
  rocjitsu::PrivateKfdFd::Replacement pending;
  const int source = vacant_source ? dup(slot.get()) : backing.get();
  ASSERT_GE(source, 0);
  ASSERT_TRUE(pending.reserve(source, vacant_source ? -1 : slot.get()));
  // A fixed mapping can pick a pin above the flushing slot even
  // though a new SCM_RIGHTS arrival cannot choose its number.
  EXPECT_EQ(rocjitsu::PrivateKfdFd::close_stream(slot.get(),
                                                 [&] {
                                                   rocjitsu::PrivateKfdFd pin(
                                                       rocjitsu::PrivateKfdFd::Mode::Busy);
                                                   EXPECT_GT(pin.pin(backing.get()), slot.get());
                                                   return 0;
                                                 }),
            0);
  kfd_ioctl_alloc_memory_of_gpu_args alloc{};
  if (vacant_source) {
    // Native dup and F_DUPFD can read this number until the syscall.
    // A daemon reply must not install an alias of the GPU buffer here.
    EXPECT_EQ(close(source), 0);
    EXPECT_EQ(driver.ioctl(AMDKFD_IOC_ALLOC_MEMORY_OF_GPU, &alloc), -EBUSY);
    EXPECT_EQ(dup(source), -1);
    EXPECT_EQ(errno, EBADF);
  } else {
    EXPECT_EQ(rocjitsu::PrivateKfdFd::close_stream(
                  slot.get(), [&] { return driver.ioctl(AMDKFD_IOC_ALLOC_MEMORY_OF_GPU, &alloc); }),
              -EBUSY);
  }
  EXPECT_EQ(alloc.handle, 0u);
  pending.returned();
  pending.complete();
  EXPECT_TRUE(pending.finish());
  kfd_ioctl_get_version_args version{};
  EXPECT_EQ(driver.ioctl(AMDKFD_IOC_GET_VERSION, &version), 0);
}

TEST(RemoteDriverExportTest, BusySlotDrainsReplyAndUndoesRemoteAllocation) {
  check_refused_allocation(false);
  check_refused_allocation(true);
}

TEST(RemoteDriverDisconnectTest, CancellationBeforeSendKeepsConnection) {
  int sv[2];
  ASSERT_EQ(socketpair(AF_UNIX, SOCK_STREAM, 0, sv), 0);
  const util::UniqueHandle peer{sv[1]};
  std::atomic<bool> lost{false};
  rocjitsu::RemoteDriver driver(sv[0], [&] { lost.store(true); });
  std::jthread handshake([fd = sv[1]] { serve_one_handshake(fd, 0); });
  const util::UniqueHandle kfd{driver.open()};
  ASSERT_TRUE(kfd);
  handshake.join();
  auto version = [&] {
    kfd_ioctl_get_version_args args{};
    EXPECT_EQ(driver.ioctl(AMDKFD_IOC_GET_VERSION, &args), 0);
    EXPECT_EQ(args.major_version, 1u);
  };
  for (bool queue : {true, false}) {
    std::jthread first(version);
    rocjitsu::RpcHeader header{};
    ASSERT_TRUE(rocjitsu::rpc_recv_exact(sv[1], &header, sizeof(header)));
    std::vector<uint8_t> body(header.payload_bytes);
    ASSERT_TRUE(rocjitsu::rpc_recv_exact(sv[1], body.data(), body.size()));
    pthread_t second{};
    std::atomic<bool> pending{false};
    auto worker = [&] {
      pthread_cancel(pthread_self());
      pending.store(true);
      version();
    };
    if (queue) {
      ASSERT_EQ(pthread_create(
                    &second, nullptr,
                    +[](void *arg) -> void * {
                      (*static_cast<decltype(worker) *>(arg))();
                      return nullptr;
                    },
                    &worker),
                0);
      while (!pending.load()) {
        std::this_thread::yield();
      }
    }
    kfd_ioctl_get_version_args reply{};
    reply.major_version = 1;
    header.payload_bytes = sizeof(reply);
    ASSERT_TRUE(rocjitsu::rpc_send_exact(sv[1], &header, sizeof(header)));
    ASSERT_TRUE(rocjitsu::rpc_send_exact(sv[1], &reply, sizeof(reply)));
    first.join();
    if (queue) {
      void *result = nullptr;
      ASSERT_EQ(pthread_join(second, &result), 0);
      EXPECT_EQ(result, PTHREAD_CANCELED);
    }
    pollfd pfd{sv[1], POLLIN, 0};
    ASSERT_EQ(poll(&pfd, 1, 0), 0);
    EXPECT_FALSE(lost.load());
  }
}

TEST(RemoteDriverExportTest, CancellationReleasesAReceivedDescriptor) {
#if defined(__clang__)
#if __has_feature(thread_sanitizer)
  GTEST_SKIP() << "Clang TSan misses mutex operations during cancellation of recvmsg";
#endif
#endif
  for (bool debug : {false, true}) {
    int sv[2];
    ASSERT_EQ(socketpair(AF_UNIX, SOCK_STREAM, 0, sv), 0);
    std::promise<void> disconnected;
    auto notified = disconnected.get_future();
    rocjitsu::RemoteDriver driver(sv[0], [&] { disconnected.set_value(); });
    std::jthread handshake([fd = sv[1]] { serve_one_handshake(fd, 0); });
    const util::UniqueHandle kfd{driver.open()};
    ASSERT_TRUE(kfd);
    handshake.join();
    const CloseOnScopeExit server{sv[1]};
    const CloseOnScopeExit file{memfd_create("reply", MFD_CLOEXEC)};
    ASSERT_TRUE(file);
    const int slot = dup(file.get());
    ASSERT_GE(slot, 0);
    ASSERT_EQ(close(slot), 0);
    auto call = [&] {
      if (debug) {
        kfd_ioctl_dbg_trap_args args{};
        args.pid = getpid();
        args.op = KFD_IOC_DBG_TRAP_ENABLE;
        args.enable.dbg_fd = file.get();
        return driver.ioctl(AMDKFD_IOC_DBG_TRAP, &args);
      }
      kfd_ioctl_export_dmabuf_args out{};
      return driver.ioctl(AMDKFD_IOC_EXPORT_DMABUF, &out);
    };
    pthread_t client;
    ASSERT_EQ(pthread_create(
                  &client, nullptr,
                  +[](void *arg) -> void * {
                    (*static_cast<decltype(call) *>(arg))();
                    return nullptr;
                  },
                  &call),
              0);
    rocjitsu::RpcHeader header{};
    int transferred[3];
    size_t n = 3;
    ASSERT_EQ(rocjitsu::rpc_recv_msg(server.get(), &header, sizeof(header), transferred, &n),
              sizeof(header));
    ASSERT_EQ(n, debug ? 3u : 0u);
    for (size_t i = 0; i < n; ++i) {
      EXPECT_EQ(close(transferred[i]), 0);
    }
    std::vector<uint8_t> request(header.payload_bytes);
    ASSERT_TRUE(rocjitsu::rpc_recv_exact(server.get(), request.data(), request.size()));
    if (!debug) {
      const int fd = file.get();
      header.payload_bytes = sizeof(kfd_ioctl_export_dmabuf_args) + sizeof(uint32_t);
      ASSERT_EQ(rocjitsu::rpc_send_msg(server.get(), &header, sizeof(header), &fd, 1),
                sizeof(header));
      const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
      while (!rocjitsu::PrivateKfdFd::owns(slot) && std::chrono::steady_clock::now() < deadline) {
        std::this_thread::yield();
      }
      EXPECT_TRUE(rocjitsu::PrivateKfdFd::owns(slot));
    } else {
      const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
      while (fcntl(slot, F_GETFD) != -1 && std::chrono::steady_clock::now() < deadline) {
        std::this_thread::yield();
      }
      EXPECT_EQ(fcntl(slot, F_GETFD), -1);
    }
    EXPECT_EQ(pthread_cancel(client), 0);
    void *result{};
    ASSERT_EQ(pthread_join(client, &result), 0);
    EXPECT_EQ(result, PTHREAD_CANCELED);
    EXPECT_EQ(notified.wait_for(std::chrono::seconds(2)), std::future_status::ready);
    EXPECT_FALSE(rocjitsu::PrivateKfdFd::owns(slot));
    EXPECT_EQ(fcntl(slot, F_GETFD), -1);
    kfd_ioctl_get_version_args version{};
    EXPECT_EQ(driver.ioctl(AMDKFD_IOC_GET_VERSION, &version), -EPROTO);
  }
}

TEST(RemoteDriverGemVaTest, ReleasesBackingFdUseBeforeWaitingForReply) {
  const CloseOnScopeExit backing{memfd_create("gem-va-map", 0)};
  ASSERT_TRUE(backing);
  ASSERT_EQ(ftruncate(backing.get(), 4096), 0);
  int sockets[2];
  ASSERT_EQ(socketpair(AF_UNIX, SOCK_STREAM, 0, sockets), 0);
  std::promise<void> send_finished;
  auto sent = send_finished.get_future();
  std::timed_mutex relocation_mutex;

  std::jthread server([&, server_fd = sockets[1]] {
    const CloseOnScopeExit closer{server_fd};
    rocjitsu::RpcHeader header{};
    int received_fd = -1;
    size_t received_count = 1;
    ASSERT_EQ(
        rocjitsu::rpc_recv_msg(server_fd, &header, sizeof(header), &received_fd, &received_count),
        sizeof(header));
    const CloseOnScopeExit received{received_fd};
    ASSERT_EQ(received_count, 1u);
    ASSERT_TRUE(received);
    EXPECT_EQ(header.opcode, rocjitsu::RPC_GEM_VA);
    rocjitsu::RpcGemVaRequest request{};
    ASSERT_TRUE(rocjitsu::rpc_recv_exact(server_fd, &request, sizeof(request)));
    EXPECT_EQ(request.operation, rocjitsu::RPC_GEM_VA_MAP);
    struct stat info {};
    ASSERT_EQ(fstat(received.get(), &info), 0);
    EXPECT_EQ(info.st_size, 4096);

    // The daemon can wait for another client action before replying. The
    // relocation lock must already have been released after SCM_RIGHTS send.
    EXPECT_EQ(sent.wait_for(std::chrono::seconds(5)), std::future_status::ready);
    const bool relocation_unlocked = relocation_mutex.try_lock_for(std::chrono::seconds(5));
    EXPECT_TRUE(relocation_unlocked);
    if (relocation_unlocked) {
      relocation_mutex.unlock();
    }
    rocjitsu::RpcHeader response{};
    response.opcode = header.opcode;
    response.request_id = header.request_id;
    response.result = -ENOENT;
    ASSERT_TRUE(rocjitsu::rpc_send_exact(server_fd, &response, sizeof(response)));
  });

  rocjitsu::RemoteDriver driver(sockets[0]);
  std::atomic<bool> reported{false};
  const auto with_backing_fd = [&](const std::function<ssize_t(int)> &send) {
    std::lock_guard lock(relocation_mutex);
    const ssize_t result = send(backing.get());
    if (!reported.exchange(true)) {
      send_finished.set_value();
    }
    return result;
  };
  EXPECT_EQ(driver.gem_va_map(with_backing_fd, 7, 0x200000, 0, 4096, 0, false), -ENOENT);
  server.join();
}

// Inspect the request header and rewrite the arg struct the reply echoes back,
// so one stand-in can model a daemon that reports different outputs than the
// caller requested.
using IoctlReplyPatch =
    std::function<void(const rocjitsu::RpcHeader &request, kfd_ioctl_dbg_trap_args &echoed)>;

// Lay out the reply's inline tail by hand instead of flooding it with `poison`,
// for tests that must tell one returned entry from another.
using IoctlReplyTailFill = std::function<void(uint8_t *tail, size_t bytes)>;

// One-shot daemon stand-in: read a single RPC_IOCTL, then reply with `result`
// and a response whose inline tail (after the echoed arg struct) is
// `extra_bytes` of `poison`. Does not close `server_fd` (caller owns it).
void serve_one_ioctl_reply(int server_fd, int32_t result, size_t arg_struct_size,
                           size_t extra_bytes, uint8_t poison, const IoctlReplyPatch &patch = {},
                           const IoctlReplyTailFill &fill_tail = {}) {
  rocjitsu::RpcHeader hdr{};
  int in_fds[1] = {-1};
  size_t num_in = 1;
  if (rocjitsu::rpc_recv_msg(server_fd, &hdr, sizeof(hdr), in_fds, &num_in) <= 0) {
    return;
  }
  if (in_fds[0] >= 0) {
    ::close(in_fds[0]);
  }
  std::vector<uint8_t> req(hdr.payload_bytes);
  if (!rocjitsu::rpc_recv_exact(server_fd, req.data(), hdr.payload_bytes)) {
    return;
  }

  // Response payload = echoed arg struct + poison tail. The client copies the
  // first arg_struct_size bytes back into its arg and treats the remainder as
  // inline snapshot data to write into the caller's snapshot buffer.
  std::vector<uint8_t> out(arg_struct_size + extra_bytes);
  std::memcpy(out.data(), req.data() + sizeof(rocjitsu::RpcIoctlRequest), arg_struct_size);
  if (fill_tail) {
    fill_tail(out.data() + arg_struct_size, extra_bytes);
  } else {
    std::memset(out.data() + arg_struct_size, poison, extra_bytes);
  }

  if (patch && arg_struct_size >= sizeof(kfd_ioctl_dbg_trap_args)) {
    kfd_ioctl_dbg_trap_args echoed{};
    std::memcpy(&echoed, out.data(), sizeof(echoed));
    patch(hdr, echoed);
    std::memcpy(out.data(), &echoed, sizeof(echoed));
  }

  rocjitsu::RpcHeader resp{};
  resp.opcode = rocjitsu::RPC_IOCTL;
  resp.request_id = hdr.request_id;
  resp.result = result;
  resp.payload_bytes = static_cast<uint32_t>(out.size());
  rocjitsu::rpc_send_exact(server_fd, &resp, sizeof(resp));
  rocjitsu::rpc_send_exact(server_fd, out.data(), out.size());
}

TEST(RemoteDriverDbgQueueControlTest, QueueIdsAndStatusBitsRoundTripInline) {
  int sv[2];
  ASSERT_EQ(::socketpair(AF_UNIX, SOCK_STREAM, 0, sv), 0) << ::strerror(errno);

  constexpr uint32_t kInvalid = uint32_t{1} << KFD_DBG_QUEUE_INVALID_BIT;
  std::array<uint32_t, 2> observed{};
  std::jthread server([&, server_fd = sv[1]] {
    rocjitsu::RpcHeader header{};
    int received_fds[1] = {-1};
    size_t num_fds = 1;
    ASSERT_GT(rocjitsu::rpc_recv_msg(server_fd, &header, sizeof(header), received_fds, &num_fds),
              0);
    std::vector<uint8_t> request(header.payload_bytes);
    ASSERT_TRUE(rocjitsu::rpc_recv_exact(server_fd, request.data(), request.size()));
    ASSERT_GE(request.size(), sizeof(rocjitsu::RpcIoctlRequest) + sizeof(kfd_ioctl_dbg_trap_args) +
                                  sizeof(observed));
    auto *args = request.data() + sizeof(rocjitsu::RpcIoctlRequest);
    std::memcpy(observed.data(), args + sizeof(kfd_ioctl_dbg_trap_args), sizeof(observed));

    std::vector<uint8_t> response(sizeof(kfd_ioctl_dbg_trap_args) + sizeof(observed));
    std::memcpy(response.data(), args, response.size());
    auto *returned_ids =
        reinterpret_cast<uint32_t *>(response.data() + sizeof(kfd_ioctl_dbg_trap_args));
    returned_ids[1] |= kInvalid;
    rocjitsu::RpcHeader response_header{};
    response_header.opcode = rocjitsu::RPC_IOCTL;
    response_header.request_id = header.request_id;
    response_header.payload_bytes = static_cast<uint32_t>(response.size());
    response_header.result = 1;
    ASSERT_TRUE(rocjitsu::rpc_send_exact(server_fd, &response_header, sizeof(response_header)));
    ASSERT_TRUE(rocjitsu::rpc_send_exact(server_fd, response.data(), response.size()));
    ::close(server_fd);
  });

  rocjitsu::RemoteDriver driver(sv[0]);
  std::array<uint32_t, 2> queue_ids{7, 9};
  kfd_ioctl_dbg_trap_args suspend{};
  suspend.pid = 4242;
  suspend.op = KFD_IOC_DBG_TRAP_SUSPEND_QUEUES;
  suspend.suspend_queues.queue_array_ptr = reinterpret_cast<uint64_t>(queue_ids.data());
  suspend.suspend_queues.num_queues = queue_ids.size();
  const uint64_t original_pointer = suspend.suspend_queues.queue_array_ptr;

  EXPECT_EQ(driver.ioctl(AMDKFD_IOC_DBG_TRAP, &suspend), 1);
  EXPECT_EQ(observed, (std::array<uint32_t, 2>{7, 9}));
  EXPECT_EQ(queue_ids, (std::array<uint32_t, 2>{7, 9 | kInvalid}));
  EXPECT_EQ(suspend.suspend_queues.queue_array_ptr, original_pointer);
  server.join();
}

// A GET_DEVICE_SNAPSHOT that the daemon fails (result != 0) must not copy the
// response tail into the caller's snapshot buffer, even though the daemon
// returned inline bytes.
TEST(RemoteDriverDbgSnapshotTest, FailedSnapshotLeavesCallerBufferUntouched) {
  int sv[2];
  ASSERT_EQ(::socketpair(AF_UNIX, SOCK_STREAM, 0, sv), 0) << ::strerror(errno);

  constexpr uint32_t kNumDevices = 4;
  constexpr uint32_t kEntrySize = 16;
  constexpr size_t kCap = static_cast<size_t>(kNumDevices) * kEntrySize;
  constexpr uint8_t kSentinel = 0xAB;
  constexpr uint8_t kPoison = 0xCD;
  const size_t arg_struct_size = sizeof(kfd_ioctl_dbg_trap_args);

  std::vector<uint8_t> caller_buf(kCap, kSentinel);

  std::jthread server([&, server_fd = sv[1]] {
    serve_one_ioctl_reply(server_fd, -ENOSYS, arg_struct_size, kCap, kPoison);
    ::close(server_fd);
  });

  rocjitsu::RemoteDriver rd(sv[0]);

  kfd_ioctl_dbg_trap_args snap{};
  snap.pid = 4242;
  snap.op = KFD_IOC_DBG_TRAP_GET_DEVICE_SNAPSHOT;
  snap.device_snapshot.num_devices = kNumDevices;
  snap.device_snapshot.entry_size = kEntrySize;
  snap.device_snapshot.snapshot_buf_ptr = reinterpret_cast<uint64_t>(caller_buf.data());

  EXPECT_EQ(rd.ioctl(AMDKFD_IOC_DBG_TRAP, &snap), -ENOSYS);
  EXPECT_TRUE(std::ranges::all_of(caller_buf, [](uint8_t b) { return b == kSentinel; }))
      << "failed GET_DEVICE_SNAPSHOT mutated caller memory";

  server.join();
}

// On success the copy is clamped to the caller's original capacity
// (num_devices * entry_size); a daemon returning a larger tail cannot overrun
// the caller's buffer.
TEST(RemoteDriverDbgSnapshotTest, SuccessfulSnapshotClampsCopyToCallerCapacity) {
  int sv[2];
  ASSERT_EQ(::socketpair(AF_UNIX, SOCK_STREAM, 0, sv), 0) << ::strerror(errno);

  constexpr uint32_t kNumDevices = 4;
  constexpr uint32_t kEntrySize = 16;
  constexpr size_t kCap = static_cast<size_t>(kNumDevices) * kEntrySize;
  constexpr size_t kGuard = 32; // tail beyond the declared capacity, must be untouched
  constexpr uint8_t kSentinel = 0xAB;
  constexpr uint8_t kPoison = 0xCD;
  const size_t arg_struct_size = sizeof(kfd_ioctl_dbg_trap_args);

  std::vector<uint8_t> caller_buf(kCap + kGuard, kSentinel);

  std::jthread server([&, server_fd = sv[1]] {
    // Return MORE inline bytes than the caller's capacity to exercise the clamp.
    serve_one_ioctl_reply(server_fd, 0, arg_struct_size, kCap + kGuard, kPoison);
    ::close(server_fd);
  });

  rocjitsu::RemoteDriver rd(sv[0]);

  kfd_ioctl_dbg_trap_args snap{};
  snap.pid = 4242;
  snap.op = KFD_IOC_DBG_TRAP_GET_DEVICE_SNAPSHOT;
  snap.device_snapshot.num_devices = kNumDevices;
  snap.device_snapshot.entry_size = kEntrySize;
  snap.device_snapshot.snapshot_buf_ptr = reinterpret_cast<uint64_t>(caller_buf.data());

  EXPECT_EQ(rd.ioctl(AMDKFD_IOC_DBG_TRAP, &snap), 0);
  EXPECT_TRUE(std::ranges::all_of(caller_buf.begin(), caller_buf.begin() + kCap, [](uint8_t b) {
    return b == kPoison;
  })) << "successful snapshot did not copy the daemon payload";
  EXPECT_TRUE(std::ranges::all_of(caller_buf.begin() + kCap, caller_buf.end(), [](uint8_t b) {
    return b == kSentinel;
  })) << "snapshot copy overran the caller's declared capacity";

  server.join();
}

// Daemon mode must reach the same verdict as the local path when the caller
// supplies no snapshot buffer, and only the client can deliver it: the daemon
// rewrites snapshot_buf_ptr to its own inline tail before replaying the ioctl
// (rj_vm.cpp, reconstruct_embedded_pointers), so SimulatedKfd never sees the
// null and answers with success plus a device total -- the opposite of the
// -EINVAL DbgTrapDeviceSnapshotRejectsNullBufferWithoutWritingOutputs pins for
// the local path. So the request must never reach the wire at all, and the
// caller's num_devices/entry_size must come back exactly as they went in.
TEST(RemoteDriverDbgSnapshotTest, NullSnapshotBufferIsNeverWrittenThrough) {
  constexpr uint32_t kNumDevices = 2;
  constexpr uint32_t kEntryBytes = sizeof(kfd_dbg_device_info_entry);

  int sv[2];
  ASSERT_EQ(::socketpair(AF_UNIX, SOCK_STREAM, 0, sv), 0) << ::strerror(errno);
  const CloseOnScopeExit server_closer{sv[1]};

  rocjitsu::RemoteDriver rd(sv[0]);

  kfd_ioctl_dbg_trap_args snap{};
  snap.pid = 4242;
  snap.op = KFD_IOC_DBG_TRAP_GET_DEVICE_SNAPSHOT;
  snap.device_snapshot.num_devices = kNumDevices;
  snap.device_snapshot.entry_size = kEntryBytes;
  snap.device_snapshot.snapshot_buf_ptr = 0;

  EXPECT_EQ(rd.ioctl(AMDKFD_IOC_DBG_TRAP, &snap), -EINVAL);
  EXPECT_EQ(snap.device_snapshot.snapshot_buf_ptr, 0u);
  EXPECT_EQ(snap.device_snapshot.num_devices, kNumDevices)
      << "a rejected request must not report a device total";
  EXPECT_EQ(snap.device_snapshot.entry_size, kEntryBytes);

  // Nothing was transmitted, so the daemon side of the pair is still empty.
  uint8_t byte = 0;
  EXPECT_EQ(::recv(sv[1], &byte, 1, MSG_DONTWAIT), -1)
      << "a request with no output buffer reached the wire";
  EXPECT_TRUE(errno == EAGAIN || errno == EWOULDBLOCK) << ::strerror(errno);
}

// A zero entry_size reserves no inline tail whatever the device count is, so
// the transmitted num_devices must survive the request clamp untouched.
// num_devices(IN) is what the driver clamps its fill count against, so
// rewriting it to zero would hand the daemon a different request than the
// caller made -- the count-only probe rather than a fill of zero-byte entries.
//
// The stand-in answers the way the driver does, which
// DbgTrapDeviceSnapshotZeroStrideReportsCountAndWritesNothing pins locally:
// success, the device total reported, entry_size(OUT) zero, nothing written.
TEST(RemoteDriverDbgSnapshotTest, ZeroStrideSnapshotKeepsTheRequestedDeviceCount) {
  int sv[2];
  ASSERT_EQ(::socketpair(AF_UNIX, SOCK_STREAM, 0, sv), 0) << ::strerror(errno);

  constexpr uint32_t kRequested = 1;
  constexpr uint32_t kDeviceTotal = 1;
  constexpr uint8_t kSentinel = 0xAB;
  const size_t arg_struct_size = sizeof(kfd_ioctl_dbg_trap_args);

  std::array<uint8_t, sizeof(kfd_dbg_device_info_entry)> caller_buf{};
  caller_buf.fill(kSentinel);
  std::atomic<uint32_t> observed_num_devices{0};

  std::jthread server([&, server_fd = sv[1]] {
    const CloseOnScopeExit closer{server_fd};
    serve_one_ioctl_reply(server_fd, 0, arg_struct_size, 0, 0,
                          [&](const rocjitsu::RpcHeader &, kfd_ioctl_dbg_trap_args &echoed) {
                            observed_num_devices = echoed.device_snapshot.num_devices;
                            echoed.device_snapshot.num_devices = kDeviceTotal;
                            echoed.device_snapshot.entry_size = 0;
                          });
  });

  rocjitsu::RemoteDriver rd(sv[0]);

  kfd_ioctl_dbg_trap_args snap{};
  snap.pid = 4242;
  snap.op = KFD_IOC_DBG_TRAP_GET_DEVICE_SNAPSHOT;
  snap.device_snapshot.num_devices = kRequested;
  snap.device_snapshot.entry_size = 0;
  snap.device_snapshot.snapshot_buf_ptr = reinterpret_cast<uint64_t>(caller_buf.data());

  EXPECT_EQ(rd.ioctl(AMDKFD_IOC_DBG_TRAP, &snap), 0);
  server.join();

  EXPECT_EQ(observed_num_devices.load(), kRequested)
      << "a zero stride was clamped into the count-only probe";
  EXPECT_EQ(snap.device_snapshot.num_devices, kDeviceTotal);
  EXPECT_EQ(snap.device_snapshot.entry_size, 0u);
  EXPECT_TRUE(std::ranges::all_of(caller_buf, [](uint8_t b) { return b == kSentinel; }))
      << "a zero-stride snapshot wrote entry bytes";
}

// Reply patch modelling a daemon that enumerates fewer GPUs than the caller
// asked for: report the true device total and the driver's clamped entry size.
IoctlReplyPatch snapshot_outputs(uint32_t out_num_devices, uint32_t out_entry_size) {
  return [out_num_devices, out_entry_size](const rocjitsu::RpcHeader &,
                                           kfd_ioctl_dbg_trap_args &echoed) {
    echoed.device_snapshot.num_devices = out_num_devices;
    echoed.device_snapshot.entry_size = out_entry_size;
  };
}

// entry_size(IN) is the caller's buffer stride, and the uapi lets it exceed the
// current struct (kfd_ioctl.h), so a caller may legally declare a stride wider
// than the whole RPC payload budget. Transmitting it verbatim left room for no
// entries at all, and the count-only request that produced came back as success
// over an untouched buffer -- where local mode fills the entry. The wire stride
// is the struct instead, and the packed reply is scattered into the caller's
// own slots.
TEST(RemoteDriverDbgSnapshotTest, StrideWiderThanThePayloadLimitStillFillsEntries) {
  int sv[2];
  ASSERT_EQ(::socketpair(AF_UNIX, SOCK_STREAM, 0, sv), 0) << ::strerror(errno);

  constexpr uint32_t kEntryBytes = sizeof(kfd_dbg_device_info_entry);
  // A stride the request could never carry: wider than the payload ceiling.
  constexpr size_t kCallerStride = static_cast<size_t>(rocjitsu::kMaxPayloadBytes) + 4096;
  constexpr uint8_t kSentinel = 0xAB;
  constexpr uint8_t kPoison = 0xCD;
  const size_t arg_struct_size = sizeof(kfd_ioctl_dbg_trap_args);

  std::vector<uint8_t> caller_buf(kCallerStride, kSentinel);
  std::atomic<uint32_t> observed_stride{0};
  std::atomic<uint32_t> observed_devices{0};
  std::atomic<uint32_t> observed_payload{0};

  std::jthread server([&, server_fd = sv[1]] {
    const CloseOnScopeExit closer{server_fd};
    serve_one_ioctl_reply(server_fd, 0, arg_struct_size, kEntryBytes, kPoison,
                          [&](const rocjitsu::RpcHeader &hdr, kfd_ioctl_dbg_trap_args &echoed) {
                            observed_payload = hdr.payload_bytes;
                            observed_stride = echoed.device_snapshot.entry_size;
                            observed_devices = echoed.device_snapshot.num_devices;
                            echoed.device_snapshot.num_devices = 1;
                            echoed.device_snapshot.entry_size = kEntryBytes;
                          });
  });

  rocjitsu::RemoteDriver rd(sv[0]);

  kfd_ioctl_dbg_trap_args snap{};
  snap.pid = 4242;
  snap.op = KFD_IOC_DBG_TRAP_GET_DEVICE_SNAPSHOT;
  snap.device_snapshot.num_devices = 1;
  snap.device_snapshot.entry_size = static_cast<uint32_t>(kCallerStride);
  snap.device_snapshot.snapshot_buf_ptr = reinterpret_cast<uint64_t>(caller_buf.data());

  ASSERT_EQ(rd.ioctl(AMDKFD_IOC_DBG_TRAP, &snap), 0);
  server.join();

  EXPECT_EQ(observed_stride.load(), kEntryBytes) << "caller stride was transmitted verbatim";
  EXPECT_EQ(observed_devices.load(), 1u) << "the fill request degraded to a count-only probe";
  EXPECT_LE(observed_payload.load(), rocjitsu::kMaxPayloadBytes);

  EXPECT_EQ(snap.device_snapshot.num_devices, 1u);
  EXPECT_TRUE(std::ranges::all_of(caller_buf.begin(), caller_buf.begin() + kEntryBytes,
                                  [](uint8_t b) { return b == kPoison; }))
      << "the entry did not reach the caller's buffer";
  EXPECT_TRUE(std::ranges::all_of(caller_buf.begin() + kEntryBytes, caller_buf.end(),
                                  [](uint8_t b) { return b == kSentinel; }))
      << "copy-back wrote past the one entry the daemon returned";
}

// libhsakmt's hsaKmtDbgGetDeviceDataCtx() asks for UINT32_MAX devices and lets
// the driver report the real total. Serialized literally that reserves
// UINT32_MAX * sizeof(kfd_dbg_device_info_entry) (~480 GiB) and kills the
// process on std::bad_alloc. The request must be clamped to what the transport
// can carry, and the reply must still land in the caller's buffer.
// Snapshot requests are clamped to the payload ceiling, but QUERY_EXCEPTION_INFO
// takes info_size straight from the caller and SUSPEND/RESUME derive their tail
// from num_queues. Those three were bounded only by UINT32_MAX, so a malformed
// ioctl could drive a multi-gigabyte resize() and a copy out of the caller's
// buffer before the frame was ever sent -- the daemon's 16 MiB limit is checked
// on receipt, far too late to matter. They must be refused, not clamped: the
// daemon recomputes the expected tail from the echoed args, so a short tail with
// an unclamped count is a protocol mismatch that drops the connection.
TEST(RemoteDriverDbgTrapTest, OversizedInlineTailIsRefusedBeforeAllocating) {
  int sv[2];
  ASSERT_EQ(::socketpair(AF_UNIX, SOCK_STREAM, 0, sv), 0) << ::strerror(errno);
  const CloseOnScopeExit server_closer{sv[1]};
  rocjitsu::RemoteDriver rd(sv[0]);

  // Nothing is served: a request this size must be rejected locally, so the
  // call cannot block waiting for a reply.
  kfd_ioctl_dbg_trap_args info{};
  info.pid = 4242;
  info.op = KFD_IOC_DBG_TRAP_QUERY_EXCEPTION_INFO;
  info.query_exception_info.info_size = 3u * 1024u * 1024u * 1024u; // 3 GiB
  EXPECT_EQ(rd.ioctl(AMDKFD_IOC_DBG_TRAP, &info), -E2BIG);

  kfd_ioctl_dbg_trap_args suspend{};
  suspend.pid = 4242;
  suspend.op = KFD_IOC_DBG_TRAP_SUSPEND_QUEUES;
  suspend.suspend_queues.num_queues = 0x4000'0000u; // * 4 bytes = 4 GiB
  EXPECT_EQ(rd.ioctl(AMDKFD_IOC_DBG_TRAP, &suspend), -E2BIG);

  kfd_ioctl_dbg_trap_args resume{};
  resume.pid = 4242;
  resume.op = KFD_IOC_DBG_TRAP_RESUME_QUEUES;
  resume.resume_queues.num_queues = 0x4000'0000u;
  EXPECT_EQ(rd.ioctl(AMDKFD_IOC_DBG_TRAP, &resume), -E2BIG);
}

TEST(RemoteDriverDbgSnapshotTest, OversizedSnapshotRequestIsClampedToPayloadLimit) {
  int sv[2];
  ASSERT_EQ(::socketpair(AF_UNIX, SOCK_STREAM, 0, sv), 0) << ::strerror(errno);

  constexpr uint32_t kEntryBytes = sizeof(kfd_dbg_device_info_entry);
  constexpr uint32_t kActualDevices = 1;
  constexpr size_t kGuard = 32;
  constexpr uint8_t kSentinel = 0xAB;
  constexpr uint8_t kPoison = 0xCD;
  const size_t arg_struct_size = sizeof(kfd_ioctl_dbg_trap_args);

  std::vector<uint8_t> caller_buf(kEntryBytes + kGuard, kSentinel);
  std::atomic<uint32_t> observed_payload_bytes{0};
  std::atomic<uint32_t> observed_num_devices{0};

  std::jthread server([&, server_fd = sv[1]] {
    // Close unconditionally: an early return that leaves the socket open would
    // hang the client in rpc_recv_msg() instead of failing the test.
    const CloseOnScopeExit closer{server_fd};
    // Report the true device total and return only the entries that exist —
    // exactly what a daemon with one GPU does.
    serve_one_ioctl_reply(server_fd, 0, arg_struct_size, kEntryBytes, kPoison,
                          [&](const rocjitsu::RpcHeader &request, kfd_ioctl_dbg_trap_args &echoed) {
                            observed_payload_bytes = request.payload_bytes;
                            observed_num_devices = echoed.device_snapshot.num_devices;
                            echoed.device_snapshot.num_devices = kActualDevices;
                            echoed.device_snapshot.entry_size = kEntryBytes;
                          });
  });

  rocjitsu::RemoteDriver rd(sv[0]);

  kfd_ioctl_dbg_trap_args snap{};
  snap.pid = 4242;
  snap.op = KFD_IOC_DBG_TRAP_GET_DEVICE_SNAPSHOT;
  snap.device_snapshot.num_devices = std::numeric_limits<uint32_t>::max();
  snap.device_snapshot.entry_size = kEntryBytes;
  snap.device_snapshot.snapshot_buf_ptr = reinterpret_cast<uint64_t>(caller_buf.data());

  ASSERT_EQ(rd.ioctl(AMDKFD_IOC_DBG_TRAP, &snap), 0);
  server.join();

  EXPECT_LE(observed_payload_bytes.load(), rocjitsu::kMaxPayloadBytes)
      << "request exceeded the payload limit the daemon enforces";
  EXPECT_LT(observed_num_devices.load(), std::numeric_limits<uint32_t>::max())
      << "UINT32_MAX device count was transmitted verbatim";
  // The clamp is the transport's capacity, so it must still comfortably exceed
  // any device count a daemon could enumerate.
  EXPECT_GT(observed_num_devices.load(), 1000u);

  EXPECT_EQ(snap.device_snapshot.num_devices, kActualDevices) << "true device total not reported";
  EXPECT_TRUE(std::ranges::all_of(caller_buf.begin(), caller_buf.begin() + kEntryBytes,
                                  [](uint8_t b) { return b == kPoison; }))
      << "the enumerated entry did not reach the caller";
  EXPECT_TRUE(std::ranges::all_of(caller_buf.begin() + kEntryBytes, caller_buf.end(),
                                  [](uint8_t b) { return b == kSentinel; }))
      << "copy-back wrote past the entries the daemon returned";
}

// num_devices and entry_size are inputs the request rewrites to the compact
// wire values, and the daemon echoes back whatever it was sent. On a failed op
// the caller must get its own values back, not those internals: the local path
// validates before writing any output, so it leaves both untouched. Uses the
// production shape -- UINT32_MAX devices at a stride wider than the struct --
// because that is where the mutation is visible: the clamp rewrites the count
// to 4096 and the stride down to the struct size.
TEST(RemoteDriverDbgSnapshotTest, FailedOversizedSnapshotLeavesTheRequestFieldsUntouched) {
  int sv[2];
  ASSERT_EQ(::socketpair(AF_UNIX, SOCK_STREAM, 0, sv), 0) << ::strerror(errno);

  constexpr uint32_t kRequested = std::numeric_limits<uint32_t>::max();
  constexpr uint32_t kStride = sizeof(kfd_dbg_device_info_entry) + 136;
  constexpr uint8_t kSentinel = 0xAB;
  const size_t arg_struct_size = sizeof(kfd_ioctl_dbg_trap_args);

  std::vector<uint8_t> caller_buf(kStride, kSentinel);
  std::atomic<uint32_t> observed_num_devices{0};
  std::atomic<uint32_t> observed_entry_size{0};

  std::jthread server([&, server_fd = sv[1]] {
    const CloseOnScopeExit closer{server_fd};
    // A daemon that fails the op after the clamp has already rewritten the two
    // fields, echoing the wire values back in the reply's arg struct.
    serve_one_ioctl_reply(server_fd, -ENOSYS, arg_struct_size, 0, 0,
                          [&](const rocjitsu::RpcHeader &, kfd_ioctl_dbg_trap_args &echoed) {
                            observed_num_devices = echoed.device_snapshot.num_devices;
                            observed_entry_size = echoed.device_snapshot.entry_size;
                          });
  });

  rocjitsu::RemoteDriver rd(sv[0]);

  kfd_ioctl_dbg_trap_args snap{};
  snap.pid = 4242;
  snap.op = KFD_IOC_DBG_TRAP_GET_DEVICE_SNAPSHOT;
  snap.device_snapshot.num_devices = kRequested;
  snap.device_snapshot.entry_size = kStride;
  snap.device_snapshot.snapshot_buf_ptr = reinterpret_cast<uint64_t>(caller_buf.data());

  EXPECT_EQ(rd.ioctl(AMDKFD_IOC_DBG_TRAP, &snap), -ENOSYS);
  server.join();

  // The rewrite did happen on the wire -- otherwise this test would pass for
  // the wrong reason, having never produced the values it guards against.
  EXPECT_LT(observed_num_devices.load(), kRequested) << "the count was transmitted verbatim";
  EXPECT_EQ(observed_entry_size.load(), sizeof(kfd_dbg_device_info_entry))
      << "the caller's stride was transmitted verbatim";

  EXPECT_EQ(snap.device_snapshot.num_devices, kRequested)
      << "failed snapshot overwrote num_devices(IN) with the clamped wire count";
  EXPECT_EQ(snap.device_snapshot.entry_size, kStride)
      << "failed snapshot overwrote entry_size(IN) with the compact wire stride";
  EXPECT_EQ(snap.device_snapshot.snapshot_buf_ptr, reinterpret_cast<uint64_t>(caller_buf.data()));
  EXPECT_TRUE(std::ranges::all_of(caller_buf, [](uint8_t b) { return b == kSentinel; }))
      << "failed snapshot mutated caller memory";
}

// Daemon mode must reproduce the driver's strided write, not overwrite the
// caller's whole declared capacity: amdkfd fills min(num_devices(IN), total)
// entries of entry_size(OUT) bytes at entry_size(IN) stride, so entries past
// the device total and the padding inside each entry stay as the caller left
// them. This is what SimulatedKfd does on the local path.
TEST(RemoteDriverDbgSnapshotTest, SuccessfulSnapshotLeavesUnfilledEntriesAndPaddingIntact) {
  int sv[2];
  ASSERT_EQ(::socketpair(AF_UNIX, SOCK_STREAM, 0, sv), 0) << ::strerror(errno);

  constexpr uint32_t kRequested = 4;
  constexpr uint32_t kReturned = 2; // daemon enumerates fewer GPUs than asked
  constexpr uint32_t kEntryBytes = sizeof(kfd_dbg_device_info_entry);
  constexpr uint32_t kStride = kEntryBytes + 16; // caller pads each entry
  constexpr size_t kCap = static_cast<size_t>(kRequested) * kStride;
  constexpr uint8_t kSentinel = 0xAB;
  constexpr uint8_t kUnwritten = 0;
  // Distinct per-entry contents, so scattering the packed tail into the
  // caller's wider slots at the wrong pitch shows up as the wrong entry rather
  // than as identical bytes.
  const auto entry_byte = [](uint32_t i) { return static_cast<uint8_t>(0xC0 + i); };
  const size_t arg_struct_size = sizeof(kfd_ioctl_dbg_trap_args);

  std::vector<uint8_t> caller_buf(kCap, kSentinel);

  std::jthread server([&, server_fd = sv[1]] {
    const CloseOnScopeExit closer{server_fd};
    // Mirror what SimulatedKfd writes into the daemon's tail. The client
    // transmits the compact stride, not the caller's, so the daemon lays
    // kReturned entries down back to back at kEntryBytes.
    serve_one_ioctl_reply(
        server_fd, 0, arg_struct_size, kCap, kUnwritten, snapshot_outputs(kReturned, kEntryBytes),
        [&](uint8_t *tail, size_t bytes) {
          std::memset(tail, kUnwritten, bytes);
          for (uint32_t i = 0; i < kReturned; ++i) {
            std::memset(tail + static_cast<size_t>(i) * kEntryBytes, entry_byte(i), kEntryBytes);
          }
        });
  });

  rocjitsu::RemoteDriver rd(sv[0]);

  kfd_ioctl_dbg_trap_args snap{};
  snap.pid = 4242;
  snap.op = KFD_IOC_DBG_TRAP_GET_DEVICE_SNAPSHOT;
  snap.device_snapshot.num_devices = kRequested;
  snap.device_snapshot.entry_size = kStride;
  snap.device_snapshot.snapshot_buf_ptr = reinterpret_cast<uint64_t>(caller_buf.data());

  ASSERT_EQ(rd.ioctl(AMDKFD_IOC_DBG_TRAP, &snap), 0);
  EXPECT_EQ(snap.device_snapshot.num_devices, kReturned);

  for (uint32_t i = 0; i < kRequested; ++i) {
    const auto entry = caller_buf.begin() + static_cast<size_t>(i) * kStride;
    const bool filled = i < kReturned;
    const uint8_t want = filled ? entry_byte(i) : kSentinel;
    EXPECT_TRUE(
        std::ranges::all_of(entry, entry + kEntryBytes, [&](uint8_t b) { return b == want; }))
        << "entry " << i
        << (filled ? " holds the wrong entry's bytes" : " was written past the device total");
    EXPECT_TRUE(std::ranges::all_of(entry + kEntryBytes, entry + kStride,
                                    [](uint8_t b) { return b == kSentinel; }))
        << "entry " << i << " padding was clobbered";
  }

  server.join();
}

// The queue op rides the same request clamp and strided copy-back as the device
// op; these pin the parts where its contract differs.

// A failed op must not touch the caller's buffer, exactly as it must not for
// the device op -- the reply's tail is ignored entirely.
TEST(RemoteDriverDbgQueueSnapshotTest, FailedSnapshotLeavesCallerBufferUntouched) {
  int sv[2];
  ASSERT_EQ(::socketpair(AF_UNIX, SOCK_STREAM, 0, sv), 0) << ::strerror(errno);

  constexpr uint32_t kRequested = 2;
  constexpr uint32_t kEntryBytes = sizeof(kfd_queue_snapshot_entry);
  constexpr size_t kCap = 2 * kEntryBytes;
  constexpr uint8_t kSentinel = 0xAB;

  std::array<uint8_t, kCap> caller_buf;
  caller_buf.fill(kSentinel);
  std::jthread server([&, server_fd = sv[1]] {
    const CloseOnScopeExit closer{server_fd};
    serve_one_ioctl_reply(server_fd, -EFAULT, sizeof(kfd_ioctl_dbg_trap_args), kCap, 0xCD);
  });

  rocjitsu::RemoteDriver rd(sv[0]);
  kfd_ioctl_dbg_trap_args snap{};
  snap.op = KFD_IOC_DBG_TRAP_GET_QUEUE_SNAPSHOT;
  snap.queue_snapshot.num_queues = kRequested;
  snap.queue_snapshot.entry_size = kEntryBytes;
  snap.queue_snapshot.snapshot_buf_ptr = reinterpret_cast<uint64_t>(caller_buf.data());

  EXPECT_EQ(rd.ioctl(AMDKFD_IOC_DBG_TRAP, &snap), -EFAULT);
  EXPECT_TRUE(std::ranges::all_of(caller_buf, [](uint8_t byte) { return byte == kSentinel; }));
  // A failed op leaves the caller's own inputs in place rather than the wire
  // values the request clamp wrote over them.
  EXPECT_EQ(snap.queue_snapshot.num_queues, kRequested);
  EXPECT_EQ(snap.queue_snapshot.entry_size, kEntryBytes);
  server.join();
}

// Unlike the device op, a null output buffer is not rejected on the request
// path: the local path answers it with success when there are no queues to
// report (SimulatedKfd::debug_queue_snapshot), and the client cannot know that
// before it asks. So the request goes out, and the verdict is reconstructed
// from the queue total that comes back.
TEST(RemoteDriverDbgQueueSnapshotTest, SuccessfulReplyWithNullBufferReturnsEfault) {
  int sv[2];
  ASSERT_EQ(::socketpair(AF_UNIX, SOCK_STREAM, 0, sv), 0) << ::strerror(errno);

  constexpr size_t kCap = sizeof(kfd_queue_snapshot_entry);
  std::jthread server([&, server_fd = sv[1]] {
    const CloseOnScopeExit closer{server_fd};
    serve_one_ioctl_reply(server_fd, 0, sizeof(kfd_ioctl_dbg_trap_args), kCap, 0xCD);
  });

  rocjitsu::RemoteDriver rd(sv[0]);
  kfd_ioctl_dbg_trap_args snap{};
  snap.op = KFD_IOC_DBG_TRAP_GET_QUEUE_SNAPSHOT;
  snap.queue_snapshot.num_queues = 1;
  snap.queue_snapshot.entry_size = sizeof(kfd_queue_snapshot_entry);

  EXPECT_EQ(rd.ioctl(AMDKFD_IOC_DBG_TRAP, &snap), -EFAULT);
  EXPECT_EQ(snap.queue_snapshot.snapshot_buf_ptr, 0u);
  server.join();
}

// A null buffer with nothing to report is success, not -EFAULT: that is the
// count-only probe, and it is how a debugger learns how large a buffer to
// allocate. Pinning it alongside the case above is what keeps the -EFAULT
// synthesis conditional on the returned total rather than on the null alone.
TEST(RemoteDriverDbgQueueSnapshotTest, NullBufferWithNoQueuesIsTheCountProbe) {
  int sv[2];
  ASSERT_EQ(::socketpair(AF_UNIX, SOCK_STREAM, 0, sv), 0) << ::strerror(errno);

  std::jthread server([&, server_fd = sv[1]] {
    const CloseOnScopeExit closer{server_fd};
    // A daemon whose process owns no queues: the total comes back zero.
    serve_one_ioctl_reply(server_fd, 0, sizeof(kfd_ioctl_dbg_trap_args), 0, 0,
                          [](const rocjitsu::RpcHeader &, kfd_ioctl_dbg_trap_args &echoed) {
                            echoed.queue_snapshot.num_queues = 0;
                          });
  });

  rocjitsu::RemoteDriver rd(sv[0]);
  kfd_ioctl_dbg_trap_args snap{};
  snap.op = KFD_IOC_DBG_TRAP_GET_QUEUE_SNAPSHOT;
  snap.queue_snapshot.num_queues = 1;
  snap.queue_snapshot.entry_size = sizeof(kfd_queue_snapshot_entry);

  EXPECT_EQ(rd.ioctl(AMDKFD_IOC_DBG_TRAP, &snap), 0);
  EXPECT_EQ(snap.queue_snapshot.num_queues, 0u);
  server.join();
}

// The caller's stride is wider than the entry struct, so the tail arrives packed
// at the struct and has to be scattered into the caller's wider slots. Anything
// past the entries the daemon reported -- including the padding inside the one
// slot that is filled -- stays as the caller left it.
TEST(RemoteDriverDbgQueueSnapshotTest, SuccessfulSnapshotScattersIntoTheCallerStride) {
  int sv[2];
  ASSERT_EQ(::socketpair(AF_UNIX, SOCK_STREAM, 0, sv), 0) << ::strerror(errno);

  constexpr uint32_t kEntryBytes = sizeof(kfd_queue_snapshot_entry);
  constexpr uint32_t kStride = kEntryBytes + 16;
  constexpr size_t kGuard = 32;
  constexpr uint8_t kSentinel = 0xAB;
  constexpr uint8_t kPoison = 0xCD;

  std::array<uint8_t, kStride + kGuard> caller_buf;
  caller_buf.fill(kSentinel);
  std::jthread server([&, server_fd = sv[1]] {
    const CloseOnScopeExit closer{server_fd};
    // The client transmits the compact stride, so the daemon lays its one entry
    // down at kEntryBytes and reports that as entry_size(OUT).
    serve_one_ioctl_reply(server_fd, 0, sizeof(kfd_ioctl_dbg_trap_args), kEntryBytes, kPoison,
                          [](const rocjitsu::RpcHeader &, kfd_ioctl_dbg_trap_args &echoed) {
                            // Spelled out rather than reaching for kEntryBytes: inside the
                            // enclosing [&] lambda that name is a captured reference, which
                            // gcc then demands this lambda capture too and clang rejects as
                            // an unnecessary capture.
                            echoed.queue_snapshot.num_queues = 1;
                            echoed.queue_snapshot.entry_size =
                                static_cast<uint32_t>(sizeof(kfd_queue_snapshot_entry));
                          });
  });

  rocjitsu::RemoteDriver rd(sv[0]);
  kfd_ioctl_dbg_trap_args snap{};
  snap.op = KFD_IOC_DBG_TRAP_GET_QUEUE_SNAPSHOT;
  snap.queue_snapshot.num_queues = 1;
  snap.queue_snapshot.entry_size = kStride;
  snap.queue_snapshot.snapshot_buf_ptr = reinterpret_cast<uint64_t>(caller_buf.data());

  EXPECT_EQ(rd.ioctl(AMDKFD_IOC_DBG_TRAP, &snap), 0);
  EXPECT_TRUE(std::ranges::all_of(caller_buf.begin(), caller_buf.begin() + kEntryBytes,
                                  [](uint8_t byte) { return byte == kPoison; }))
      << "the entry did not reach the caller's buffer";
  EXPECT_TRUE(std::ranges::all_of(caller_buf.begin() + kEntryBytes, caller_buf.end(),
                                  [](uint8_t byte) { return byte == kSentinel; }))
      << "copy-back wrote past the one entry the daemon returned";
  server.join();
}

// rocdbgapi asks for UINT32_MAX queues the same way libhsakmt asks for
// UINT32_MAX devices, and for the same reason: let the driver report the true
// total. The request clamp has to bound the queue op too, or serializing that
// count reserves a tail no allocator will hand out.
TEST(RemoteDriverDbgQueueSnapshotTest, OversizedRequestIsClampedToPayloadLimit) {
  int sv[2];
  ASSERT_EQ(::socketpair(AF_UNIX, SOCK_STREAM, 0, sv), 0) << ::strerror(errno);

  constexpr uint32_t kEntryBytes = sizeof(kfd_queue_snapshot_entry);
  constexpr uint32_t kActualQueues = 1;
  constexpr size_t kGuard = 32;
  constexpr uint8_t kSentinel = 0xAB;
  constexpr uint8_t kPoison = 0xCD;

  std::vector<uint8_t> caller_buf(kEntryBytes + kGuard, kSentinel);
  std::atomic<uint32_t> observed_payload_bytes{0};
  std::atomic<uint32_t> observed_num_queues{0};

  std::jthread server([&, server_fd = sv[1]] {
    const CloseOnScopeExit closer{server_fd};
    serve_one_ioctl_reply(server_fd, 0, sizeof(kfd_ioctl_dbg_trap_args), kEntryBytes, kPoison,
                          [&](const rocjitsu::RpcHeader &request, kfd_ioctl_dbg_trap_args &echoed) {
                            observed_payload_bytes = request.payload_bytes;
                            observed_num_queues = echoed.queue_snapshot.num_queues;
                            echoed.queue_snapshot.num_queues = kActualQueues;
                            echoed.queue_snapshot.entry_size = kEntryBytes;
                          });
  });

  rocjitsu::RemoteDriver rd(sv[0]);
  kfd_ioctl_dbg_trap_args snap{};
  snap.op = KFD_IOC_DBG_TRAP_GET_QUEUE_SNAPSHOT;
  snap.queue_snapshot.num_queues = std::numeric_limits<uint32_t>::max();
  snap.queue_snapshot.entry_size = kEntryBytes;
  snap.queue_snapshot.snapshot_buf_ptr = reinterpret_cast<uint64_t>(caller_buf.data());

  ASSERT_EQ(rd.ioctl(AMDKFD_IOC_DBG_TRAP, &snap), 0);
  server.join();

  EXPECT_LE(observed_payload_bytes.load(), rocjitsu::kMaxPayloadBytes)
      << "request exceeded the payload limit the daemon enforces";
  EXPECT_LT(observed_num_queues.load(), std::numeric_limits<uint32_t>::max())
      << "UINT32_MAX queue count was transmitted verbatim";
  EXPECT_GT(observed_num_queues.load(), 1000u);

  EXPECT_EQ(snap.queue_snapshot.num_queues, kActualQueues) << "true queue total not reported";
  EXPECT_TRUE(std::ranges::all_of(caller_buf.begin(), caller_buf.begin() + kEntryBytes,
                                  [](uint8_t byte) { return byte == kPoison; }))
      << "the enumerated entry did not reach the caller";
  EXPECT_TRUE(std::ranges::all_of(caller_buf.begin() + kEntryBytes, caller_buf.end(),
                                  [](uint8_t byte) { return byte == kSentinel; }))
      << "copy-back wrote past the entries the daemon returned";
}

// A closed but positive notifier fd cannot be transferred over SCM_RIGHTS:
// sendmsg() rejects it with EBADF at the client. send_ioctl() must surface that
// errno so the interposer reports EBADF, not the EPERM a bare -1 becomes
// (-EPERM == -1).
TEST(RemoteDriverDbgNotifierTest, EnableWithClosedNotifierFdPreservesEbadf) {
  int sv[2];
  ASSERT_EQ(::socketpair(AF_UNIX, SOCK_STREAM, 0, sv), 0) << ::strerror(errno);

  rocjitsu::RemoteDriver rd(sv[0]);

  // A positive fd number that is already closed: a valid-looking dbg_fd the
  // SCM_RIGHTS send must reject. Allocated after the driver so its fd number is
  // not reused by the driver's internal eventfd before the send.
  //
  // Park it far above the lowest-free-fd range first. open() hands out the
  // lowest free descriptor, so a plain close() leaves this number first in line:
  // anything else in the process that opens a descriptor between here and the
  // send below takes it, the send then succeeds, and the test stops testing
  // what it is named for -- it reports whatever the daemon path answers instead,
  // and can block waiting for a reply that no one is serving.
  int dead_fd = ::eventfd(0, EFD_CLOEXEC | EFD_NONBLOCK);
  ASSERT_GE(dead_fd, 0);
  constexpr int kParkedFdBase = 4096;
  const int parked_fd = ::fcntl(dead_fd, F_DUPFD_CLOEXEC, kParkedFdBase);
  if (parked_fd >= 0) {
    ASSERT_EQ(::close(dead_fd), 0);
    dead_fd = parked_fd;
  }
  ASSERT_EQ(::close(dead_fd), 0);

  kfd_ioctl_dbg_trap_args en{};
  en.pid = 4242;
  en.op = KFD_IOC_DBG_TRAP_ENABLE;
  en.enable.dbg_fd = static_cast<uint32_t>(dead_fd);

  // The transport rejects the closed fd; the caller must see EBADF, not the bare
  // -1 that would surface as EPERM.
  EXPECT_EQ(rd.ioctl(AMDKFD_IOC_DBG_TRAP, &en), -EBADF);

  ::close(sv[1]);
}

// A daemon-path ENABLE that the daemon fails (result != 0) must not copy the
// response tail into the caller's runtime-info buffer, even though the daemon
// returned inline bytes. Mirrors the GET_DEVICE_SNAPSHOT success gate: a
// rejected notifier fd (-EBADF) leaves caller memory untouched, as local mode does.
TEST(RemoteDriverDbgEnableTest, FailedEnableLeavesCallerRuntimeInfoUntouched) {
  int sv[2];
  ASSERT_EQ(::socketpair(AF_UNIX, SOCK_STREAM, 0, sv), 0) << ::strerror(errno);

  constexpr size_t kRinfoSize = sizeof(kfd_runtime_info);
  constexpr uint8_t kSentinel = 0xAB;
  constexpr uint8_t kPoison = 0xCD;
  const size_t arg_struct_size = sizeof(kfd_ioctl_dbg_trap_args);

  std::vector<uint8_t> caller_buf(kRinfoSize, kSentinel);

  std::jthread server([&, server_fd = sv[1]] {
    serve_one_ioctl_reply(server_fd, -EBADF, arg_struct_size, kRinfoSize, kPoison);
    ::close(server_fd);
  });

  rocjitsu::RemoteDriver rd(sv[0]);

  // A valid notifier fd so the SCM_RIGHTS send succeeds and the request reaches
  // the daemon, which then fails the op with -EBADF. Allocated after the driver
  // so its fd number is not reused by the driver's internal eventfd.
  int notifier_fd = ::eventfd(0, EFD_CLOEXEC | EFD_NONBLOCK);
  ASSERT_GE(notifier_fd, 0);

  kfd_ioctl_dbg_trap_args en{};
  en.pid = static_cast<uint32_t>(getpid());
  en.op = KFD_IOC_DBG_TRAP_ENABLE;
  en.enable.dbg_fd = static_cast<uint32_t>(notifier_fd);
  en.enable.rinfo_size = static_cast<uint32_t>(kRinfoSize);
  en.enable.rinfo_ptr = reinterpret_cast<uint64_t>(caller_buf.data());

  EXPECT_EQ(rd.ioctl(AMDKFD_IOC_DBG_TRAP, &en), -EBADF);
  EXPECT_TRUE(std::ranges::all_of(caller_buf, [](uint8_t b) { return b == kSentinel; }))
      << "failed ENABLE mutated caller runtime-info memory";

  ::close(notifier_fd);
  server.join();
}

// --- RemoteDriver RPC stream poisoning ---
//
// Every exchange on the socket is length-framed, so a request that stops
// mid-write, or a reply that is not consumed whole, leaves the two ends
// disagreeing about where the next frame starts. From then on any call would
// decode its result -- and the bytes it copies into caller memory -- out of some
// other exchange's remains. The client marks the connection terminal instead,
// and every entry point has to honour that mark, not just the one that tripped
// over it: ioctl, mmap and munmap all share the one stream.

// Framed size of an RPC_IOCTL request carrying `arg_bytes` of ioctl args and no
// inline tail.
constexpr size_t framed_ioctl_request_bytes(size_t arg_bytes) {
  return sizeof(rocjitsu::RpcHeader) + sizeof(rocjitsu::RpcIoctlRequest) + arg_bytes;
}

TEST(RemoteDriverSvmTest, HostVmaReplacementReportsEachRangeAfterTheLocalChange) {
  int sockets[2];
  ASSERT_EQ(::socketpair(AF_UNIX, SOCK_STREAM, 0, sockets), 0);
  const timeval timeout{.tv_sec = 5, .tv_usec = 0};
  ASSERT_EQ(::setsockopt(sockets[0], SOL_SOCKET, SO_RCVTIMEO, &timeout, sizeof(timeout)), 0);
  ASSERT_EQ(::setsockopt(sockets[1], SOL_SOCKET, SO_RCVTIMEO, &timeout, sizeof(timeout)), 0);
  const CloseOnScopeExit server_closer{sockets[1]};
  std::array<rocjitsu::RpcHostVmaReplacedRequest, 2> observed{};
  std::atomic<bool> local_change_complete{false};
  bool valid_frames = true;
  std::jthread server([&] {
    serve_one_ioctl_reply(sockets[1], 0,
                          sizeof(kfd_ioctl_svm_args) + sizeof(kfd_ioctl_svm_attribute), 0, 0);
    for (auto &range : observed) {
      rocjitsu::RpcHeader request{};
      if (!rocjitsu::rpc_recv_exact(sockets[1], &request, sizeof(request)) ||
          !rocjitsu::rpc_recv_exact(sockets[1], &range, sizeof(range))) {
        valid_frames = false;
        return;
      }
      valid_frames &= local_change_complete.load() &&
                      request.opcode == rocjitsu::RPC_HOST_VMA_REPLACED &&
                      request.payload_bytes == sizeof(range) && range.preserve_userptr_handle == 0;
      rocjitsu::RpcHeader response{};
      response.opcode = request.opcode;
      response.request_id = request.request_id;
      if (!rocjitsu::rpc_send_exact(sockets[1], &response, sizeof(response))) {
        valid_frames = false;
        return;
      }
    }
  });

  rocjitsu::RemoteDriver driver(sockets[0]);
  const std::array unrelated{std::pair<uint64_t, uint64_t>{0x10000, 4096}};
  driver.run_host_vma_replacement(unrelated, [] { return true; });
  alignas(kfd_ioctl_svm_args)
      std::array<std::byte, sizeof(kfd_ioctl_svm_args) + sizeof(kfd_ioctl_svm_attribute)>
          buffer{};
  auto *svm = reinterpret_cast<kfd_ioctl_svm_args *>(buffer.data());
  auto *attr = reinterpret_cast<kfd_ioctl_svm_attribute *>(svm + 1);
  svm->start_addr = 0x20000;
  svm->size = 0x12000;
  svm->op = KFD_IOCTL_SVM_OP_SET_ATTR;
  svm->nattr = 1;
  attr->type = KFD_IOCTL_SVM_ATTR_NO_ACCESS;
  attr->value = 38144;
  ASSERT_EQ(driver.ioctl(rocjitsu::ioctl_with_size(AMDKFD_IOC_SVM, buffer.size()), svm), 0);
  driver.run_host_vma_replacement(unrelated, [] { return true; });
  const std::array ranges{std::pair<uint64_t, uint64_t>{0x20000, 4096},
                          std::pair<uint64_t, uint64_t>{0x30000, 8192}};
  driver.run_host_vma_replacement(ranges, [&] {
    local_change_complete = true;
    return true;
  });
  server.join();
  EXPECT_TRUE(valid_frames);
  EXPECT_EQ(observed[0].addr, ranges[0].first);
  EXPECT_EQ(observed[0].length, ranges[0].second);
  EXPECT_EQ(observed[1].addr, ranges[1].first);
  EXPECT_EQ(observed[1].length, ranges[1].second);
}

TEST(RemoteDriverSvmTest, KfdFixedMappingAndUnmapNotifyHostVmaReplacement) {
  int sockets[2];
  ASSERT_EQ(::socketpair(AF_UNIX, SOCK_STREAM, 0, sockets), 0);
  const timeval timeout{.tv_sec = 5, .tv_usec = 0};
  ASSERT_EQ(::setsockopt(sockets[0], SOL_SOCKET, SO_RCVTIMEO, &timeout, sizeof(timeout)), 0);
  ASSERT_EQ(::setsockopt(sockets[1], SOL_SOCKET, SO_RCVTIMEO, &timeout, sizeof(timeout)), 0);
  const CloseOnScopeExit server_closer{sockets[1]};
  constexpr size_t kPage = 4096;
  void *page = ::mmap(nullptr, kPage, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
  ASSERT_NE(page, MAP_FAILED);
  bool valid_frames = true;
  std::jthread server([&] {
    rocjitsu::RpcHeader mmap_header{};
    rocjitsu::RpcMmapRequest mmap_request{};
    if (!rocjitsu::rpc_recv_exact(sockets[1], &mmap_header, sizeof(mmap_header)) ||
        !rocjitsu::rpc_recv_exact(sockets[1], &mmap_request, sizeof(mmap_request))) {
      valid_frames = false;
      return;
    }
    valid_frames &= mmap_header.opcode == rocjitsu::RPC_MMAP &&
                    mmap_header.payload_bytes == sizeof(mmap_request) &&
                    mmap_request.addr == reinterpret_cast<uint64_t>(page) &&
                    (mmap_request.flags & MAP_FIXED);
    rocjitsu::RpcHeader mmap_response{};
    mmap_response.opcode = mmap_header.opcode;
    mmap_response.request_id = mmap_header.request_id;
    mmap_response.payload_bytes = sizeof(rocjitsu::RpcMmapResponse);
    const rocjitsu::RpcMmapResponse mapping{.mapped_addr = reinterpret_cast<uint64_t>(page)};
    std::array<std::byte, sizeof(mmap_response) + sizeof(mapping)> frame{};
    std::memcpy(frame.data(), &mmap_response, sizeof(mmap_response));
    std::memcpy(frame.data() + sizeof(mmap_response), &mapping, sizeof(mapping));
    if (!rocjitsu::rpc_send_exact(sockets[1], frame.data(), frame.size())) {
      valid_frames = false;
      return;
    }

    const auto respond = [&](rocjitsu::RpcOpcode expected) {
      rocjitsu::RpcHeader request{};
      if (!rocjitsu::rpc_recv_exact(sockets[1], &request, sizeof(request))) {
        valid_frames = false;
        return false;
      }
      rocjitsu::RpcHostVmaReplacedRequest changed{};
      const size_t expected_bytes =
          expected == rocjitsu::RPC_MUNMAP ? sizeof(rocjitsu::RpcMunmapRequest) : sizeof(changed);
      if (request.payload_bytes != expected_bytes ||
          !rocjitsu::rpc_recv_exact(sockets[1], &changed, expected_bytes)) {
        valid_frames = false;
        return false;
      }
      valid_frames &= request.opcode == expected &&
                      changed.addr == reinterpret_cast<uint64_t>(page) && changed.length == kPage;
      if (expected == rocjitsu::RPC_HOST_VMA_REPLACED) {
        valid_frames &= changed.preserve_userptr_handle == 0;
      }
      rocjitsu::RpcHeader response{};
      response.opcode = request.opcode;
      response.request_id = request.request_id;
      if (!rocjitsu::rpc_send_exact(sockets[1], &response, sizeof(response))) {
        valid_frames = false;
        return false;
      }
      return true;
    };
    if (!respond(rocjitsu::RPC_HOST_VMA_REPLACED) || !respond(rocjitsu::RPC_MUNMAP)) {
      return;
    }
    (void)respond(rocjitsu::RPC_HOST_VMA_REPLACED);
  });

  rocjitsu::RemoteDriver driver(sockets[0]);
  constexpr off_t kEventsOffset = static_cast<off_t>(uint64_t{2} << 62);
  void *mapped =
      driver.mmap(page, kPage, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_FIXED, kEventsOffset);
  EXPECT_EQ(mapped, page);
  if (mapped == page) {
    EXPECT_EQ(driver.munmap(page, kPage), 0);
  } else {
    EXPECT_EQ(::munmap(page, kPage), 0);
  }
  server.join();
  EXPECT_TRUE(valid_frames);
}

TEST(RemoteDriverSvmTest, UserptrPromotionNotifiesAfterClientReplacement) {
  int sockets[2];
  ASSERT_EQ(::socketpair(AF_UNIX, SOCK_STREAM, 0, sockets), 0);
  const timeval timeout{.tv_sec = 5, .tv_usec = 0};
  ASSERT_EQ(::setsockopt(sockets[0], SOL_SOCKET, SO_RCVTIMEO, &timeout, sizeof(timeout)), 0);
  ASSERT_EQ(::setsockopt(sockets[1], SOL_SOCKET, SO_RCVTIMEO, &timeout, sizeof(timeout)), 0);
  const CloseOnScopeExit server_closer{sockets[1]};
  constexpr size_t kPage = 4096;
  void *page = ::mmap(nullptr, kPage, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
  ASSERT_NE(page, MAP_FAILED);
  *static_cast<uint8_t *>(page) = 0x5a;
  const int backing = ::memfd_create("remote_userptr_promotion_test", MFD_CLOEXEC);
  ASSERT_GE(backing, 0);
  const CloseOnScopeExit backing_closer{backing};
  ASSERT_EQ(::ftruncate(backing, kPage), 0);
  bool valid_frames = true;
  std::jthread server([&] {
    rocjitsu::RpcHeader request{};
    if (!rocjitsu::rpc_recv_exact(sockets[1], &request, sizeof(request))) {
      valid_frames = false;
      return;
    }
    std::vector<std::byte> payload(request.payload_bytes);
    if (!rocjitsu::rpc_recv_exact(sockets[1], payload.data(), payload.size())) {
      valid_frames = false;
      return;
    }
    rocjitsu::RpcIoctlRequest ioctl_request{};
    if (payload.size() < sizeof(ioctl_request) + sizeof(kfd_ioctl_alloc_memory_of_gpu_args)) {
      valid_frames = false;
      return;
    }
    std::memcpy(&ioctl_request, payload.data(), sizeof(ioctl_request));
    valid_frames &= request.opcode == rocjitsu::RPC_IOCTL &&
                    ioctl_request.ioctl_cmd == AMDKFD_IOC_ALLOC_MEMORY_OF_GPU;

    kfd_ioctl_alloc_memory_of_gpu_args allocation{};
    std::memcpy(&allocation, payload.data() + sizeof(ioctl_request), sizeof(allocation));
    valid_frames &= allocation.va_addr == reinterpret_cast<uint64_t>(page) &&
                    allocation.mmap_offset == reinterpret_cast<uint64_t>(page) &&
                    allocation.size == kPage &&
                    (allocation.flags & KFD_IOC_ALLOC_MEM_FLAGS_USERPTR);
    allocation.handle = 17;
    allocation.mmap_offset = allocation.handle << 12;
    rocjitsu::RpcHeader response{};
    response.opcode = request.opcode;
    response.request_id = request.request_id;
    response.payload_bytes = sizeof(allocation);
    if (rocjitsu::rpc_send_msg(sockets[1], &response, sizeof(response), &backing, 1) !=
            static_cast<ssize_t>(sizeof(response)) ||
        !rocjitsu::rpc_send_exact(sockets[1], &allocation, sizeof(allocation))) {
      valid_frames = false;
      return;
    }

    rocjitsu::RpcHeader notification{};
    rocjitsu::RpcHostVmaReplacedRequest changed{};
    if (!rocjitsu::rpc_recv_exact(sockets[1], &notification, sizeof(notification)) ||
        !rocjitsu::rpc_recv_exact(sockets[1], &changed, sizeof(changed))) {
      valid_frames = false;
      return;
    }
    valid_frames &= notification.opcode == rocjitsu::RPC_HOST_VMA_REPLACED &&
                    notification.payload_bytes == sizeof(changed) &&
                    changed.addr == reinterpret_cast<uint64_t>(page) && changed.length == kPage &&
                    changed.preserve_userptr_handle == 17;
    rocjitsu::RpcHeader acknowledgement{};
    acknowledgement.opcode = notification.opcode;
    acknowledgement.request_id = notification.request_id;
    if (!rocjitsu::rpc_send_exact(sockets[1], &acknowledgement, sizeof(acknowledgement))) {
      valid_frames = false;
      return;
    }
    rocjitsu::RpcHeader later{};
    changed = {};
    if (!rocjitsu::rpc_recv_exact(sockets[1], &later, sizeof(later)) ||
        !rocjitsu::rpc_recv_exact(sockets[1], &changed, sizeof(changed))) {
      valid_frames = false;
      return;
    }
    valid_frames &= later.opcode == rocjitsu::RPC_HOST_VMA_REPLACED &&
                    changed.addr == reinterpret_cast<uint64_t>(page) && changed.length == kPage &&
                    changed.preserve_userptr_handle == 0;
    acknowledgement.opcode = later.opcode;
    acknowledgement.request_id = later.request_id;
    valid_frames &= rocjitsu::rpc_send_exact(sockets[1], &acknowledgement, sizeof(acknowledgement));
  });

  rocjitsu::RemoteDriver driver(sockets[0]);
  kfd_ioctl_alloc_memory_of_gpu_args allocation{};
  allocation.va_addr = reinterpret_cast<uint64_t>(page);
  allocation.mmap_offset = allocation.va_addr;
  allocation.size = kPage;
  allocation.gpu_id = 38144;
  allocation.flags = KFD_IOC_ALLOC_MEM_FLAGS_USERPTR | KFD_IOC_ALLOC_MEM_FLAGS_WRITABLE;
  EXPECT_EQ(driver.ioctl(AMDKFD_IOC_ALLOC_MEMORY_OF_GPU, &allocation), 0);
  EXPECT_EQ(allocation.handle, 17u);
  EXPECT_EQ(*static_cast<uint8_t *>(page), 0x5a);
  const std::array replaced{
      std::pair{reinterpret_cast<uint64_t>(page), static_cast<uint64_t>(kPage)}};
  driver.run_host_vma_replacement(replaced, [] { return true; });
  server.join();
  EXPECT_TRUE(valid_frames);
  EXPECT_EQ(::munmap(page, kPage), 0);
}

// A reply header cut in half, then EOF on the daemon's write half. The client's
// receive asks for MSG_WAITALL but comes back short — the same desync a
// signal-interrupted wait produces, without having to time a signal. Queued
// before the client sends anything: the two directions are independent, so the
// reply can already be waiting when the request goes out.
TEST(RemoteDriverStreamPoisonTest, TruncatedIoctlReplyMakesEveryLaterCallFailFast) {
  int sv[2];
  ASSERT_EQ(::socketpair(AF_UNIX, SOCK_STREAM, 0, sv), 0) << ::strerror(errno);
  const CloseOnScopeExit server_closer{sv[1]};

  const std::vector<uint8_t> half_header(sizeof(rocjitsu::RpcHeader) / 2, 0xA5);
  ASSERT_TRUE(rocjitsu::rpc_send_exact(sv[1], half_header.data(), half_header.size()));
  ASSERT_EQ(::shutdown(sv[1], SHUT_WR), 0) << ::strerror(errno);

  rocjitsu::RemoteDriver rd(sv[0]);

  kfd_ioctl_get_version_args version{};
  EXPECT_EQ(rd.ioctl(AMDKFD_IOC_GET_VERSION, &version), -EPROTO);

  // Drain the one request that did go out, so anything still readable afterwards
  // is a write the poisoned client should never have made.
  std::vector<uint8_t> request_seen(framed_ioctl_request_bytes(sizeof(version)));
  ASSERT_TRUE(rocjitsu::rpc_recv_exact(sv[1], request_seen.data(), request_seen.size()));

  kfd_ioctl_get_version_args after{};
  EXPECT_EQ(rd.ioctl(AMDKFD_IOC_GET_VERSION, &after), -EPROTO);
  EXPECT_EQ(rd.munmap(reinterpret_cast<void *>(0x1000), 0x1000), -EPROTO);
  errno = 0;
  EXPECT_EQ(rd.mmap(nullptr, 0x1000, PROT_READ | PROT_WRITE, MAP_SHARED, 0), MAP_FAILED);
  EXPECT_EQ(errno, EPROTO);

  // Nothing more on the wire, and the socket is shut down rather than merely
  // idle: recv() reports EOF instead of blocking or handing back another frame.
  uint8_t unexpected = 0;
  EXPECT_EQ(::recv(sv[1], &unexpected, sizeof(unexpected), MSG_DONTWAIT), 0)
      << "a poisoned client kept talking to the daemon";
}

// The daemon frames every mmap reply as header + RpcMmapResponse. A reply that
// stops after the header must be refused: reading result out of it takes the
// value from whatever the client's receive buffer happened to hold, so the
// caller could be handed a mapping — or a failure — decided by stack garbage.
TEST(RemoteDriverStreamPoisonTest, ShortMmapReplyIsRejectedRatherThanReadOffTheStack) {
  int sv[2];
  ASSERT_EQ(::socketpair(AF_UNIX, SOCK_STREAM, 0, sv), 0) << ::strerror(errno);
  const CloseOnScopeExit server_closer{sv[1]};

  rocjitsu::RpcHeader reply{};
  reply.opcode = rocjitsu::RPC_MMAP;
  reply.payload_bytes = sizeof(rocjitsu::RpcMmapResponse);
  ASSERT_TRUE(rocjitsu::rpc_send_exact(sv[1], &reply, sizeof(reply)));
  ASSERT_EQ(::shutdown(sv[1], SHUT_WR), 0) << ::strerror(errno);

  rocjitsu::RemoteDriver rd(sv[0]);

  // This is the call that TRIPS the poison, not one that finds the connection
  // already dead, so it is the one whose errno the documented contract is
  // easiest to break: nothing on the path to MAP_FAILED sets errno as a side
  // effect (the receive succeeded -- it just came back short -- and the
  // shutdown that poisons the stream succeeds too).
  errno = 0;
  EXPECT_EQ(rd.mmap(nullptr, 0x1000, PROT_READ | PROT_WRITE, MAP_SHARED, 0), MAP_FAILED);
  EXPECT_EQ(errno, EPROTO) << "a failed mmap left errno for the caller to guess at";

  // The mmap and ioctl paths share one stream, so a desync noticed by one is
  // terminal for the other.
  kfd_ioctl_get_version_args version{};
  EXPECT_EQ(rd.ioctl(AMDKFD_IOC_GET_VERSION, &version), -EPROTO);
}

// The daemon's own failure has to reach the caller as its errno too, and EPERM
// is the value that tests the encoding rather than the plumbing: EPERM is 1, so
// a daemon result of -EPERM is the bit pattern -1, which the transport used to
// hand back as its "no usable errno" sentinel. Anything that special-cases -1
// on the way out swallows exactly this reply and leaves the caller reading a
// stale errno, which is why the sentinel was removed rather than exempted.
TEST(RemoteDriverStreamPoisonTest, DaemonReportedEpermReachesTheCallerAsEperm) {
  int sv[2];
  ASSERT_EQ(::socketpair(AF_UNIX, SOCK_STREAM, 0, sv), 0) << ::strerror(errno);
  const CloseOnScopeExit server_closer{sv[1]};

  // A complete, well-formed mmap reply -- header plus RpcMmapResponse -- that
  // simply reports failure. Nothing here is a framing error.
  rocjitsu::RpcHeader reply{};
  reply.opcode = rocjitsu::RPC_MMAP;
  reply.payload_bytes = sizeof(rocjitsu::RpcMmapResponse);
  reply.result = -EPERM;
  rocjitsu::RpcMmapResponse body{};
  ASSERT_TRUE(rocjitsu::rpc_send_exact(sv[1], &reply, sizeof(reply)));
  ASSERT_TRUE(rocjitsu::rpc_send_exact(sv[1], &body, sizeof(body)));

  rocjitsu::RemoteDriver rd(sv[0]);

  // A sentinel no errno takes, so "left untouched" is distinguishable from
  // "reported as 0".
  errno = 12345;
  EXPECT_EQ(rd.mmap(nullptr, 0x1000, PROT_READ | PROT_WRITE, MAP_SHARED, 0), MAP_FAILED);
  EXPECT_EQ(errno, EPERM) << "the daemon's EPERM was mistaken for an absent errno";
}

// A sibling may lack the original ALLOC descriptor. A render response
// without the alias must never turn its mapping into anonymous memory.
TEST(RemoteDriverStreamPoisonTest, MissingRenderBackingRejectsWithoutReplacing) {
  int sv[2];
  ASSERT_EQ(::socketpair(AF_UNIX, SOCK_STREAM, 0, sv), 0);
  const CloseOnScopeExit server_closer{sv[1]};
  rocjitsu::RpcHeader reply{};
  reply.opcode = rocjitsu::RPC_MMAP;
  reply.payload_bytes = sizeof(rocjitsu::RpcMmapResponse);
  rocjitsu::RpcMmapResponse body{};
  ASSERT_TRUE(rocjitsu::rpc_send_exact(sv[1], &reply, sizeof(reply)));
  ASSERT_TRUE(rocjitsu::rpc_send_exact(sv[1], &body, sizeof(body)));
  rocjitsu::RemoteDriver driver(sv[0]);
  EXPECT_EQ(driver.mmap(nullptr, 4096, PROT_READ, MAP_SHARED, 4096), MAP_FAILED);
  EXPECT_EQ(errno, EAGAIN);
}

// A munmap whose reply never arrives has already put its request on the wire, so
// the client cannot know where the next frame begins either. It must not unmap
// on the strength of a reply it never read, and must not leave the connection
// looking usable.
TEST(RemoteDriverStreamPoisonTest, UnansweredMunmapPoisonsTheConnection) {
  int sv[2];
  ASSERT_EQ(::socketpair(AF_UNIX, SOCK_STREAM, 0, sv), 0) << ::strerror(errno);
  const CloseOnScopeExit server_closer{sv[1]};

  ASSERT_EQ(::shutdown(sv[1], SHUT_WR), 0) << ::strerror(errno);

  rocjitsu::RemoteDriver rd(sv[0]);
  EXPECT_EQ(rd.munmap(reinterpret_cast<void *>(0x1000), 0x1000), -EPROTO);

  kfd_ioctl_get_version_args version{};
  EXPECT_EQ(rd.ioctl(AMDKFD_IOC_GET_VERSION, &version), -EPROTO);
}

// The other half of the framing contract: a request that stops part way through
// leaves the daemon holding the front of a frame whose tail never comes, and it
// will read the next request as that tail. A send buffer far smaller than the
// request, on a socket that returns instead of blocking once the buffer fills,
// produces exactly that without any timing dependence.
TEST(RemoteDriverStreamPoisonTest, PartiallyWrittenRequestPoisonsTheConnection) {
  int sv[2];
  ASSERT_EQ(::socketpair(AF_UNIX, SOCK_STREAM, 0, sv), 0) << ::strerror(errno);
  const CloseOnScopeExit server_closer{sv[1]};

  int send_buffer_bytes = 4096;
  ASSERT_EQ(
      ::setsockopt(sv[0], SOL_SOCKET, SO_SNDBUF, &send_buffer_bytes, sizeof(send_buffer_bytes)), 0)
      << ::strerror(errno);
  int socket_flags = ::fcntl(sv[0], F_GETFL, 0);
  ASSERT_NE(socket_flags, -1) << ::strerror(errno);
  ASSERT_EQ(::fcntl(sv[0], F_SETFL, socket_flags | O_NONBLOCK), 0) << ::strerror(errno);

  rocjitsu::RemoteDriver rd(sv[0]);

  // Device ids are serialized inline after the arg struct, so this is a request
  // two orders of magnitude larger than the send buffer. Nothing on the daemon
  // side reads, so the buffer cannot drain mid-write.
  std::vector<uint32_t> device_ids(64 * 1024, kGpuId);
  kfd_ioctl_map_memory_to_gpu_args map_args{};
  map_args.handle = 1;
  map_args.n_devices = static_cast<uint32_t>(device_ids.size());
  map_args.device_ids_array_ptr = reinterpret_cast<uint64_t>(device_ids.data());
  EXPECT_EQ(rd.ioctl(AMDKFD_IOC_MAP_MEMORY_TO_GPU, &map_args), -EPROTO);

  kfd_ioctl_get_version_args version{};
  EXPECT_EQ(rd.ioctl(AMDKFD_IOC_GET_VERSION, &version), -EPROTO);
  EXPECT_EQ(rd.munmap(reinterpret_cast<void *>(0x1000), 0x1000), -EPROTO);
}

} // namespace rocjitsu::kfd_test
