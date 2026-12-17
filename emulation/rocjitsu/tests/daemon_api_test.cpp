// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#include "rocjitsu/isa/arch/amdgpu/shared/mtype.h"
#include "rocjitsu/kmd/linux/kfd_ioctl_utils.h"
#include "rocjitsu/kmd/linux/kfd_process.h"
#include "rocjitsu/kmd/linux/linux_kfd.h"
#include "rocjitsu/kmd/linux/memory_backing.h"
#include "rocjitsu/kmd/linux/remote_driver.h"
#include "rocjitsu/kmd/linux/rpc.h"
#include "rocjitsu/kmd/linux/simulated_kfd.h"
#include "rocjitsu/rocjitsu.h"
#include "rocjitsu/vm/rj_vm_impl.h"
#include "rocjitsu/vm/virtual_machine.h"
#include "scoped_temp.h"
#include "syscall_error_filter.h"
#include "util/unique_handle.h"

#include <array>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <csignal>
#include <cstring>
#include <fcntl.h>
#include <filesystem>
#include <fstream>
#include <gtest/gtest.h>
#include <iterator>
#include <poll.h>
#include <string>
#include <sys/mman.h>
#include <sys/resource.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/syscall.h>
#include <sys/uio.h>
#include <sys/un.h>
#include <sys/wait.h>
#include <thread>
#include <unistd.h>
#include <utility>
#include <vector>

namespace {

using namespace rocjitsu;

using rocjitsu::test::initialize_runtime_directory;
using rocjitsu::test::ScopedTempDirectory;

std::string read_daemon_config(const char *file) {
  std::ifstream input(std::filesystem::path(CONFIG_DIR) / file);
  return {std::istreambuf_iterator<char>(input), std::istreambuf_iterator<char>()};
}

const std::string &daemon_json() {
  static const auto config = read_daemon_config("gfx950_mi350x_kmd.json");
  return config;
}

// Armed only by the raw DMA-BUF test, before its client connects. The server
// receives the handshake header first, then the descriptor-bearing ioctl.
std::atomic<int> headers_until_eintr{0};

extern "C" ssize_t __real_recvmsg(int, msghdr *, int);
extern "C" ssize_t __wrap_recvmsg(int fd, msghdr *msg, int flags) {
  if (headers_until_eintr.load() > 0 && flags == (MSG_CMSG_CLOEXEC | MSG_WAITALL) &&
      msg->msg_control && msg->msg_iovlen == 1 && msg->msg_iov[0].iov_len == sizeof(RpcHeader) &&
      headers_until_eintr.fetch_sub(1) == 1) {
    errno = EINTR;
    return -1;
  }
  return __real_recvmsg(fd, msg, flags);
}

class TestDaemon {
public:
  explicit TestDaemon(const std::filesystem::path &socket_path)
      : TestDaemon(daemon_json().c_str(), socket_path.c_str()) {}

  TestDaemon(const char *json, const char *socket_path)
      : start_status_(rj_daemon_start(json, socket_path, &daemon_)) {}

  TestDaemon(const char *json, const char *socket_path, const rj_daemon_options_t &options)
      : start_status_(rj_daemon_start_with_options(json, socket_path, &options, &daemon_)) {}

  ~TestDaemon() { (void)stop(); }

  TestDaemon(const TestDaemon &) = delete;
  TestDaemon &operator=(const TestDaemon &) = delete;
  TestDaemon(TestDaemon &&) = delete;
  TestDaemon &operator=(TestDaemon &&) = delete;

  [[nodiscard]] rj_status_t start_status() const { return start_status_; }
  [[nodiscard]] rj_daemon_t *get() const { return daemon_; }
  [[nodiscard]] rj_daemon_status_t status() const { return rj_daemon_status(daemon_); }

  rj_status_t stop() {
    const rj_status_t status = rj_daemon_stop(daemon_);
    if (status == ROCJITSU_STATUS_SUCCESS) {
      daemon_ = nullptr;
    }
    return status;
  }

private:
  rj_daemon_t *daemon_ = nullptr;
  rj_status_t start_status_ = ROCJITSU_STATUS_ERROR;
};

int connect_to(const std::filesystem::path &socket_path) {
  const std::string path = socket_path.string();
  sockaddr_un address{};
  if (path.size() >= sizeof(address.sun_path)) {
    return -1;
  }
  address.sun_family = AF_UNIX;
  std::memcpy(address.sun_path, path.c_str(), path.size() + 1);

  const int fd = socket(AF_UNIX, SOCK_STREAM | SOCK_CLOEXEC, 0);
  if (fd < 0) {
    return -1;
  }
  const auto length = static_cast<socklen_t>(offsetof(sockaddr_un, sun_path) + path.size() + 1);
  if (connect(fd, reinterpret_cast<const sockaddr *>(&address), length) != 0) {
    close(fd);
    return -1;
  }
  return fd;
}

RpcHandshakeResponse handshake(int fd, uint32_t request_id = 1) {
  RpcHeader request{};
  request.opcode = RPC_HANDSHAKE;
  request.request_id = request_id;
  EXPECT_TRUE(rpc_send_exact(fd, &request, sizeof(request)));

  RpcHeader response{};
  EXPECT_TRUE(rpc_recv_exact(fd, &response, sizeof(response)));
  EXPECT_EQ(response.request_id, request_id);
  EXPECT_EQ(response.result, 0);
  EXPECT_GE(response.payload_bytes, sizeof(RpcHandshakeResponse));

  RpcHandshakeResponse result{};
  EXPECT_TRUE(rpc_recv_exact(fd, &result, sizeof(result)));
  const size_t paths_size = response.payload_bytes - sizeof(result);
  std::string paths(paths_size, '\0');
  if (paths_size > 0) {
    EXPECT_TRUE(rpc_recv_exact(fd, paths.data(), paths.size()));
  }
  return result;
}

void close_session(int fd, uint32_t request_id = 2) {
  RpcHeader request{};
  request.opcode = RPC_CLOSE;
  request.request_id = request_id;
  ASSERT_TRUE(rpc_send_exact(fd, &request, sizeof(request)));
  RpcHeader response{};
  ASSERT_TRUE(rpc_recv_exact(fd, &response, sizeof(response)));
  EXPECT_EQ(response.opcode, RPC_CLOSE);
  EXPECT_EQ(response.request_id, request_id);
  EXPECT_EQ(response.result, 0);
  close(fd);
}

bool send_ioctl_request(int fd, uint32_t request_id, uint32_t command, const void *arguments,
                        size_t argument_size, const void *inline_data = nullptr,
                        size_t inline_size = 0, int backing_fd = -1) {
  constexpr size_t max_arguments = UINT32_MAX - sizeof(RpcIoctlRequest);
  if (argument_size > max_arguments || inline_size > max_arguments - argument_size) {
    return false;
  }

  const auto args_bytes = static_cast<uint32_t>(argument_size + inline_size);
  RpcHeader header{};
  header.opcode = RPC_IOCTL;
  header.request_id = request_id;
  header.payload_bytes = static_cast<uint32_t>(sizeof(RpcIoctlRequest) + args_bytes);
  RpcIoctlRequest request{.ioctl_cmd = command, .args_bytes = args_bytes};
  const bool sent_header =
      backing_fd < 0 ? rpc_send_exact(fd, &header, sizeof(header))
                     : rpc_send_msg(fd, &header, sizeof(header), &backing_fd, 1) == sizeof(header);
  return sent_header && rpc_send_exact(fd, &request, sizeof(request)) &&
         (argument_size == 0 || rpc_send_exact(fd, arguments, argument_size)) &&
         (inline_size == 0 || rpc_send_exact(fd, inline_data, inline_size));
}

void expect_wait_events_payload_rejected(TestDaemon &daemon,
                                         const std::filesystem::path &socket_path,
                                         uint32_t num_events, size_t inline_size) {
  const int client = connect_to(socket_path);
  ASSERT_GE(client, 0);
  ASSERT_EQ(handshake(client).version, kRpcProtocolVersion);

  kfd_ioctl_wait_events_args arguments{};
  arguments.num_events = num_events;
  arguments.timeout = 0;
  std::vector<uint8_t> inline_events(inline_size);
  ASSERT_TRUE(send_ioctl_request(client, 2, AMDKFD_IOC_WAIT_EVENTS, &arguments, sizeof(arguments),
                                 inline_events.data(), inline_events.size()));

  RpcHeader response{};
  EXPECT_FALSE(rpc_recv_exact(client, &response, sizeof(response)));
  EXPECT_EQ(daemon.status(), RJ_DAEMON_STATUS_RUNNING);
  close(client);
}

// Keep the parent and each client on separate control sockets. Every transfer
// has a deadline so a broken RPC path cannot strand the test in a socket read.
class ChildControlSocket {
public:
  ChildControlSocket() { valid_ = socketpair(AF_UNIX, SOCK_STREAM | SOCK_CLOEXEC, 0, fds_) == 0; }
  ~ChildControlSocket() {
    close_parent();
    close_child();
  }

  [[nodiscard]] bool valid() const { return valid_; }
  [[nodiscard]] int parent() const { return fds_[0]; }
  [[nodiscard]] int child() const { return fds_[1]; }
  void close_parent() { close_end(fds_[0]); }
  void close_child() { close_end(fds_[1]); }

private:
  static void close_end(int &fd) {
    if (fd >= 0) {
      close(fd);
      fd = -1;
    }
  }

  int fds_[2] = {-1, -1};
  bool valid_ = false;
};

bool control_transfer(int fd, void *data, size_t size, bool sending) {
  const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(30);
  auto *bytes = static_cast<uint8_t *>(data);
  size_t offset = 0;
  while (offset < size) {
    const auto remaining = std::chrono::duration_cast<std::chrono::milliseconds>(
        deadline - std::chrono::steady_clock::now());
    if (remaining.count() <= 0) {
      return false;
    }
    pollfd ready{fd, static_cast<short>(sending ? POLLOUT : POLLIN), 0};
    const int polled = poll(&ready, 1, static_cast<int>(remaining.count()));
    if (polled < 0 && errno == EINTR) {
      continue;
    }
    if (polled <= 0 || (ready.revents & (POLLERR | POLLNVAL))) {
      return false;
    }
    const ssize_t moved = sending ? send(fd, bytes + offset, size - offset, MSG_NOSIGNAL)
                                  : recv(fd, bytes + offset, size - offset, 0);
    if (moved < 0 && errno == EINTR) {
      continue;
    }
    if (moved <= 0) {
      return false;
    }
    offset += static_cast<size_t>(moved);
  }
  return true;
}

template <typename T> bool send_control(int fd, const T &value) {
  T copy = value;
  return control_transfer(fd, &copy, sizeof(copy), true);
}

template <typename T> bool receive_control(int fd, T &value) {
  return control_transfer(fd, &value, sizeof(value), false);
}

struct PeerRpcReport {
  uint32_t stage = 0;
  int result = 0;
  uint32_t n_success = 0;
  pid_t pid = 0;
  uint64_t va = 0;
  uint32_t share_handle[4]{};
};

constexpr uint32_t kPeerOwnerGpu = 505;
constexpr uint32_t kPeerRequesterGpu = 909;
constexpr size_t kPeerPageBytes = 4096;
constexpr size_t kPeerPayloadOffset = 32;
constexpr size_t kPeerReturnOffset = 128;
constexpr std::array<uint8_t, 16> kOwnerSeed{0xa1, 0xb2, 0xc3, 0xd4, 0xe5, 0xf6, 0x17, 0x28,
                                             0x39, 0x4a, 0x5b, 0x6c, 0x7d, 0x8e, 0x9f, 0x10};
constexpr std::array<uint8_t, 16> kPeerPayload{0x11, 0x22, 0x33, 0x44, 0x55, 0x66, 0x77, 0x88,
                                               0x99, 0xaa, 0xbb, 0xcc, 0xdd, 0xee, 0xf0, 0x0f};

struct SdmaQueueView {
  uint32_t *ring_words;
  uint64_t *queue_pointers;
  uint64_t *doorbell;

  bool copy(uint64_t source, uint64_t destination, size_t word_offset,
            size_t bytes = kPeerPayload.size()) const {
    uint32_t *packet = ring_words + word_offset;
    packet[0] = 1; // SDMA_OP_COPY, linear form.
    packet[1] = bytes - 1;
    packet[2] = 0;
    packet[3] = static_cast<uint32_t>(source);
    packet[4] = static_cast<uint32_t>(source >> 32);
    packet[5] = static_cast<uint32_t>(destination);
    packet[6] = static_cast<uint32_t>(destination >> 32);
    const uint64_t producer = (word_offset + 7) * sizeof(uint32_t);
    std::atomic_ref<uint64_t>(queue_pointers[1]).store(producer, std::memory_order_release);
    std::atomic_ref<uint64_t>(*doorbell).store(producer, std::memory_order_release);
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
    while (std::chrono::steady_clock::now() < deadline) {
      if (std::atomic_ref<uint64_t>(queue_pointers[0]).load(std::memory_order_acquire) ==
          producer) {
        return true;
      }
      std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    return false;
  }
};

int run_peer_owner(const std::filesystem::path &socket, int control) {
  PeerRpcReport report{};
  report.pid = getpid();
  auto fail = [&](uint32_t stage, int result, uint32_t n_success = 0) {
    report.stage = stage;
    report.result = result;
    report.n_success = n_success;
    (void)send_control(control, report);
    return 1;
  };

  char start = 0;
  if (!receive_control(control, start) || start != 'S') {
    return fail(1, -EIO);
  }
  const int connection = connect_to(socket);
  if (connection < 0) {
    return fail(2, -errno);
  }
  RemoteDriver client(connection);
  const int kfd_fd = client.open();
  if (kfd_fd < 0) {
    return fail(3, -EIO);
  }

  kfd_ioctl_alloc_memory_of_gpu_args allocation{};
  allocation.size = kPeerPageBytes;
  allocation.gpu_id = kPeerOwnerGpu;
  allocation.flags = KFD_IOC_ALLOC_MEM_FLAGS_VRAM | KFD_IOC_ALLOC_MEM_FLAGS_WRITABLE;
  int result = client.ioctl(AMDKFD_IOC_ALLOC_MEMORY_OF_GPU, &allocation);
  if (result != 0) {
    return fail(4, result);
  }
  uint32_t owner_id = kPeerOwnerGpu;
  kfd_ioctl_map_memory_to_gpu_args map{};
  map.handle = allocation.handle;
  map.device_ids_array_ptr = reinterpret_cast<uint64_t>(&owner_id);
  map.n_devices = 1;
  result = client.ioctl(AMDKFD_IOC_MAP_MEMORY_TO_GPU, &map);
  if (result != 0 || map.n_success != 1) {
    return fail(5, result, map.n_success);
  }
  auto *owner_bytes = static_cast<uint8_t *>(client.mmap(
      nullptr, kPeerPageBytes, PROT_READ | PROT_WRITE, MAP_SHARED, allocation.mmap_offset));
  if (owner_bytes == MAP_FAILED) {
    return fail(10, -errno);
  }
  std::memcpy(owner_bytes + kPeerPayloadOffset, kOwnerSeed.data(), kOwnerSeed.size());
  kfd_ioctl_ipc_export_handle_args exported{};
  exported.handle = allocation.handle;
  exported.gpu_id = kPeerOwnerGpu;
  result = client.ioctl(AMDKFD_IOC_IPC_EXPORT_HANDLE, &exported);
  if (result != 0) {
    return fail(6, result);
  }

  report.va = allocation.va_addr;
  report.n_success = map.n_success;
  std::memcpy(report.share_handle, exported.share_handle, sizeof(report.share_handle));
  if (!send_control(control, report)) {
    return 1;
  }

  char release = 0;
  if (!receive_control(control, release) || release != 'R') {
    return fail(7, -EIO);
  }
  if (std::memcmp(owner_bytes + kPeerPayloadOffset, kPeerPayload.data(), kPeerPayload.size()) !=
      0) {
    return fail(11, -EIO);
  }
  kfd_ioctl_free_memory_of_gpu_args free{};
  free.handle = allocation.handle;
  result = client.ioctl(AMDKFD_IOC_FREE_MEMORY_OF_GPU, &free);
  if (result != 0) {
    return fail(8, result);
  }
  if (::munmap(owner_bytes, kPeerPageBytes) != 0) {
    return fail(12, -errno);
  }
  result = client.close();
  close(kfd_fd);
  if (result != 0) {
    return fail(9, result);
  }
  report.stage = 0;
  return send_control(control, report) ? 0 : 1;
}

int run_peer_importer(const std::filesystem::path &socket, int control) {
  PeerRpcReport report{};
  report.pid = getpid();
  auto fail = [&](uint32_t stage, int result, uint32_t n_success = 0) {
    report.stage = stage;
    report.result = result;
    report.n_success = n_success;
    (void)send_control(control, report);
    return 1;
  };

  PeerRpcReport owner{};
  if (!receive_control(control, owner) || owner.stage != 0) {
    return fail(1, -EIO);
  }
  const int connection = connect_to(socket);
  if (connection < 0) {
    return fail(2, -errno);
  }
  RemoteDriver client(connection);
  const int kfd_fd = client.open();
  if (kfd_fd < 0) {
    return fail(3, -EIO);
  }

  kfd_ioctl_ipc_import_handle_args imported{};
  std::memcpy(imported.share_handle, owner.share_handle, sizeof(imported.share_handle));
  imported.gpu_id = kPeerOwnerGpu;
  imported.va_addr = owner.va + 0x20000;
  int result = client.ioctl(AMDKFD_IOC_IPC_IMPORT_HANDLE, &imported);
  if (result != 0) {
    return fail(4, result);
  }
  auto *imported_bytes = static_cast<uint8_t *>(client.mmap(
      nullptr, kPeerPageBytes, PROT_READ | PROT_WRITE, MAP_SHARED, imported.mmap_offset));
  if (imported_bytes == MAP_FAILED) {
    return fail(13, -errno);
  }
  if (std::memcmp(imported_bytes + kPeerPayloadOffset, kOwnerSeed.data(), kOwnerSeed.size()) != 0) {
    return fail(14, -EIO);
  }
  std::array<uint32_t, 2> ids{kPeerOwnerGpu, kPeerRequesterGpu};
  kfd_ioctl_map_memory_to_gpu_args map{};
  map.handle = imported.handle;
  map.device_ids_array_ptr = reinterpret_cast<uint64_t>(ids.data());
  map.n_devices = 1;
  result = client.ioctl(AMDKFD_IOC_MAP_MEMORY_TO_GPU, &map);
  if (result != 0 || map.n_success != 1) {
    return fail(5, result, map.n_success);
  }
  map.n_devices = ids.size();
  result = client.ioctl(AMDKFD_IOC_MAP_MEMORY_TO_GPU, &map);
  if (result != 0 || map.n_success != ids.size()) {
    return fail(6, result, map.n_success);
  }

  struct GttBuffer {
    uint64_t gpu_va = 0;
    uint64_t handle = 0;
    uint8_t *host = nullptr;
  } ring, pointers, local;
  auto prepare_gtt = [&](GttBuffer &buffer, uint32_t stage) {
    kfd_ioctl_alloc_memory_of_gpu_args allocation{};
    allocation.size = kPeerPageBytes;
    allocation.gpu_id = kPeerRequesterGpu;
    allocation.flags = KFD_IOC_ALLOC_MEM_FLAGS_GTT | KFD_IOC_ALLOC_MEM_FLAGS_WRITABLE;
    int rc = client.ioctl(AMDKFD_IOC_ALLOC_MEMORY_OF_GPU, &allocation);
    if (rc != 0) {
      (void)fail(stage, rc);
      return false;
    }
    uint32_t gpu_id = kPeerRequesterGpu;
    kfd_ioctl_map_memory_to_gpu_args gtt_map{};
    gtt_map.handle = allocation.handle;
    gtt_map.n_devices = 1;
    gtt_map.device_ids_array_ptr = reinterpret_cast<uint64_t>(&gpu_id);
    rc = client.ioctl(AMDKFD_IOC_MAP_MEMORY_TO_GPU, &gtt_map);
    if (rc != 0 || gtt_map.n_success != 1) {
      (void)fail(stage + 1, rc, gtt_map.n_success);
      return false;
    }
    void *host = client.mmap(nullptr, kPeerPageBytes, PROT_READ | PROT_WRITE, MAP_SHARED,
                             allocation.mmap_offset);
    if (host == MAP_FAILED) {
      (void)fail(stage + 2, -errno);
      return false;
    }
    buffer = {allocation.va_addr, allocation.handle, static_cast<uint8_t *>(host)};
    return true;
  };
  if (!prepare_gtt(ring, 20) || !prepare_gtt(pointers, 23) || !prepare_gtt(local, 26)) {
    return 1;
  }
  std::memcpy(local.host, kPeerPayload.data(), kPeerPayload.size());

  const off_t doorbell_offset =
      static_cast<off_t>(KFD_MMAP_TYPE_DOORBELL | kfd_mmap_gpu_id(kPeerRequesterGpu));
  void *doorbell_page =
      client.mmap(nullptr, kPeerPageBytes, PROT_READ | PROT_WRITE, MAP_SHARED, doorbell_offset);
  if (doorbell_page == MAP_FAILED) {
    return fail(29, -errno);
  }
  kfd_ioctl_create_queue_args queue{};
  queue.gpu_id = kPeerRequesterGpu;
  queue.queue_type = KFD_IOC_QUEUE_TYPE_SDMA;
  queue.ring_base_address = ring.gpu_va;
  queue.ring_size = kPeerPageBytes;
  queue.read_pointer_address = pointers.gpu_va;
  queue.write_pointer_address = pointers.gpu_va + sizeof(uint64_t);
  queue.queue_percentage = 100;
  result = client.ioctl(AMDKFD_IOC_CREATE_QUEUE, &queue);
  if (result != 0) {
    return fail(30, result);
  }
  auto *ring_words = reinterpret_cast<uint32_t *>(ring.host);
  auto *queue_pointers = reinterpret_cast<uint64_t *>(pointers.host);
  auto *doorbell = reinterpret_cast<uint64_t *>(static_cast<uint8_t *>(doorbell_page) +
                                                queue.doorbell_offset % kPeerPageBytes);

  const SdmaQueueView sdma{ring_words, queue_pointers, doorbell};
  if (!sdma.copy(imported.va_addr + kPeerPayloadOffset, local.gpu_va + kPeerReturnOffset, 0)) {
    return fail(31, -ETIMEDOUT);
  }
  if (std::memcmp(local.host + kPeerReturnOffset, kOwnerSeed.data(), kOwnerSeed.size()) != 0) {
    return fail(32, -EIO);
  }
  if (!sdma.copy(local.gpu_va, imported.va_addr + kPeerPayloadOffset, 7)) {
    return fail(33, -ETIMEDOUT);
  }
  if (std::memcmp(imported_bytes + kPeerPayloadOffset, kPeerPayload.data(), kPeerPayload.size()) !=
      0) {
    return fail(34, -EIO);
  }

  kfd_ioctl_destroy_queue_args destroy{};
  destroy.queue_id = queue.queue_id;
  result = client.ioctl(AMDKFD_IOC_DESTROY_QUEUE, &destroy);
  if (result != 0) {
    return fail(35, result);
  }

  kfd_ioctl_unmap_memory_from_gpu_args unmap{};
  unmap.handle = imported.handle;
  unmap.device_ids_array_ptr = map.device_ids_array_ptr;
  unmap.n_devices = 1;
  result = client.ioctl(AMDKFD_IOC_UNMAP_MEMORY_FROM_GPU, &unmap);
  if (result != 0 || unmap.n_success != 1) {
    return fail(7, result, unmap.n_success);
  }
  unmap.n_devices = ids.size();
  result = client.ioctl(AMDKFD_IOC_UNMAP_MEMORY_FROM_GPU, &unmap);
  if (result != 0 || unmap.n_success != ids.size()) {
    return fail(8, result, unmap.n_success);
  }
  kfd_ioctl_free_memory_of_gpu_args free{};
  free.handle = imported.handle;
  result = client.ioctl(AMDKFD_IOC_FREE_MEMORY_OF_GPU, &free);
  if (result != 0) {
    return fail(9, result);
  }
  for (const GttBuffer &buffer : {ring, pointers, local}) {
    free.handle = buffer.handle;
    result = client.ioctl(AMDKFD_IOC_FREE_MEMORY_OF_GPU, &free);
    if (result != 0) {
      return fail(36, result);
    }
    if (::munmap(buffer.host, kPeerPageBytes) != 0) {
      return fail(37, -errno);
    }
  }
  if (::munmap(imported_bytes, kPeerPageBytes) != 0 ||
      ::munmap(doorbell_page, kPeerPageBytes) != 0) {
    return fail(38, -errno);
  }
  result = client.close();
  close(kfd_fd);
  if (result != 0) {
    return fail(10, result);
  }

  report.va = imported.va_addr;
  report.n_success = unmap.n_success;
  return send_control(control, report) ? 0 : 1;
}

class PeerChildProcesses {
public:
  ~PeerChildProcesses() { stop(); }

  pid_t owner = -1;
  pid_t importer = -1;

  void stop() {
    for (pid_t *child : {&owner, &importer}) {
      if (*child <= 0) {
        continue;
      }
      int status = 0;
      pid_t waited;
      do {
        waited = waitpid(*child, &status, WNOHANG);
      } while (waited < 0 && errno == EINTR);
      if (waited == 0) {
        (void)kill(*child, SIGKILL);
        while (waitpid(*child, &status, 0) < 0 && errno == EINTR) {
        }
      }
      *child = -1;
    }
  }
};

bool wait_for_peer_child(pid_t &child, int &status) {
  const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
  while (std::chrono::steady_clock::now() < deadline) {
    const pid_t waited = waitpid(child, &status, WNOHANG);
    if (waited == child) {
      child = -1;
      return true;
    }
    if (waited < 0 && errno != EINTR) {
      return false;
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(10));
  }
  return false;
}

constexpr const char *kPeerManifest = R"({
    "config_version": 3,
    "vm":{"arch":"cdna5","gpu":{"device":{
      "gpu_id":1250,"gfx_target_version":120500,"unique_id":1250,
      "num_sdma_engines":1,"num_sdma_queues_per_engine":8}}},
    "topology":{"root":{"name":"soc","type":"soc","children":[
      {"name":"vram","type":"gpu_memory"},
      {"name":"xcd0","type":"xcd","children":[
        {"name":"l2","type":"l2_cache"},
        {"name":"cp","type":"command_processor"},
        {"name":"se0","type":"shader_engine","children":[
          {"name":"cu[0:16]","type":"compute_unit"}]}]}]}},
    "system":{"advertise_sdma_peer_links":true,
      "endpoints":[{"id":"e5","kind":"gpu","gpu":"g5"},{"id":"e9","kind":"gpu","gpu":"g9"}],
      "links":[{"src":"e5","dst":"e9","link_class":"infinity_fabric"}],
      "nodes":[{"id":"tray7","gpus":[
      {"id":"g5","gpu_id":505,"unique_id":3005,
       "location_id":1024,"drm_render_minor":129},
      {"id":"g9","gpu_id":909,"unique_id":3009,
       "location_id":1280,"drm_render_minor":130}]}]},
    "local_node":"tray7"
  })";

// Exercise the policy advertised by the manifest even when the host
// does not permit writing topology files. The device list is inline.
int map_embedded_peers(rj_vm_t *vm) {
  uint32_t process = 0;
  if (rj_vm_device_open(vm, getpid(), &process) != ROCJITSU_STATUS_SUCCESS) {
    return 5;
  }
  auto execute = [&](unsigned long opcode, auto &args) {
    rj_vm_cmd_t cmd{};
    cmd.cmd = opcode;
    cmd.buf = &args;
    cmd.buf_size = sizeof(args);
    cmd.in_handle = cmd.in_mem_handle = cmd.in_proc_handle = -1;
    return rj_vm_execute_as(vm, process, &cmd) == ROCJITSU_STATUS_SUCCESS && cmd.result == 0;
  };
  kfd_ioctl_alloc_memory_of_gpu_args alloc{};
  alloc.size = 64;
  alloc.gpu_id = 505;
  alloc.flags = KFD_IOC_ALLOC_MEM_FLAGS_VRAM | KFD_IOC_ALLOC_MEM_FLAGS_WRITABLE |
                KFD_IOC_ALLOC_MEM_FLAGS_UNCACHED;
  if (!execute(AMDKFD_IOC_ALLOC_MEMORY_OF_GPU, alloc)) {
    return 6;
  }
  struct {
    kfd_ioctl_map_memory_to_gpu_args args{};
    uint32_t ids[2]{505, 909};
  } map;
  map.args.handle = alloc.handle;
  map.args.n_devices = 2;
  if (!execute(AMDKFD_IOC_MAP_MEMORY_TO_GPU, map) || map.args.n_success != 2) {
    return 7;
  }
  return rj_vm_device_close(vm, process) == ROCJITSU_STATUS_SUCCESS ? 0 : 8;
}

TEST(DaemonApi, OnlyEmbeddingCanUseDeviceMetadataWithoutDiscoveryFiles) {
  ScopedTempDirectory directory;
  ASSERT_TRUE(initialize_runtime_directory(directory, "rj-da-"));
  const auto path = std::filesystem::path(directory.path()) / "daemon.sock";
  for (rlim_t bytes : {rlim_t{0}, rlim_t{128}}) {
    SCOPED_TRACE(bytes);
    // A hard size limit cannot be restored by the test process.
    const rlimit limit{bytes, bytes};
    ASSERT_EXIT(
        {
          if (setrlimit(RLIMIT_FSIZE, &limit) != 0) {
            _exit(1);
          }
          rj_vm_t *vm = nullptr;
          if (rj_vm_create_from_string(kPeerManifest, RJ_VM_MODE_DAEMON, &vm) !=
              ROCJITSU_STATUS_SUCCESS) {
            _exit(2);
          }
          const char *topology = nullptr;
          uint32_t id = 0;
          if (rj_vm_topology_path(vm, &topology) != ROCJITSU_STATUS_SUCCESS || !topology ||
              *topology || rj_vm_gpu_id(vm, &id) != ROCJITSU_STATUS_SUCCESS || id == 0) {
            _exit(3);
          }
          if (bytes) {
            if (const int error = map_embedded_peers(vm)) {
              _exit(error);
            }
          }
          rj_vm_destroy(vm);
          TestDaemon daemon(path);
          _exit(daemon.start_status() == ROCJITSU_STATUS_ERROR && !daemon.get() &&
                        !std::filesystem::exists(path)
                    ? 0
                    : 4);
        },
        ::testing::ExitedWithCode(0), "");
  }
}

TEST(DaemonApi, RejectsInvalidArguments) {
  ScopedTempDirectory directory;
  ASSERT_TRUE(initialize_runtime_directory(directory, "rj-da-"));
  const std::string socket = (std::filesystem::path(directory.path()) / "daemon.sock").string();
  rj_daemon_t *daemon = reinterpret_cast<rj_daemon_t *>(1);

  EXPECT_EQ(rj_daemon_start(nullptr, socket.c_str(), &daemon), ROCJITSU_STATUS_INVALID_ARGUMENT);
  EXPECT_EQ(daemon, nullptr);
  EXPECT_EQ(rj_daemon_start(daemon_json().c_str(), nullptr, &daemon),
            ROCJITSU_STATUS_INVALID_ARGUMENT);
  EXPECT_EQ(daemon, nullptr);
  EXPECT_EQ(rj_daemon_start(daemon_json().c_str(), socket.c_str(), nullptr),
            ROCJITSU_STATUS_INVALID_ARGUMENT);
  EXPECT_EQ(rj_daemon_start(daemon_json().c_str(), "", &daemon), ROCJITSU_STATUS_INVALID_ARGUMENT);
  EXPECT_EQ(daemon, nullptr);
  rj_daemon_options_t options{
      .struct_size = sizeof(rj_daemon_options_t), .flags = 0, .fabric_trace_capacity = 0};
  options.struct_size = 0;
  EXPECT_EQ(rj_daemon_start_with_options(daemon_json().c_str(), socket.c_str(), &options, &daemon),
            ROCJITSU_STATUS_INVALID_ARGUMENT);
  EXPECT_EQ(daemon, nullptr);
  options.struct_size = sizeof(options);
  options.flags = 1u << 1;
  EXPECT_EQ(rj_daemon_start_with_options(daemon_json().c_str(), socket.c_str(), &options, &daemon),
            ROCJITSU_STATUS_INVALID_ARGUMENT);
  EXPECT_EQ(daemon, nullptr);
  EXPECT_EQ(rj_daemon_status(nullptr), RJ_DAEMON_STATUS_STOPPED);
  EXPECT_EQ(rj_daemon_stop(nullptr), ROCJITSU_STATUS_SUCCESS);
}

TEST(DaemonApi, HandshakePublishesEachSelectedRenderMinor) {
  ScopedTempDirectory directory;
  ASSERT_TRUE(initialize_runtime_directory(directory, "rj-da-"));
  const std::filesystem::path socket = std::filesystem::path(directory.path()) / "daemon.sock";
  TestDaemon daemon(kPeerManifest, socket.c_str());
  ASSERT_EQ(daemon.start_status(), ROCJITSU_STATUS_SUCCESS);

  const int connection = connect_to(socket);
  ASSERT_GE(connection, 0);
  RemoteDriver client(connection);
  const int kfd_fd = client.open();
  ASSERT_GE(kfd_fd, 0);
  EXPECT_FALSE(client.handles_drm_render_minor(128));
  EXPECT_TRUE(client.handles_drm_render_minor(129));
  EXPECT_TRUE(client.handles_drm_render_minor(130));
  const auto *first = client.gpu_info_for_render_minor(129);
  const auto *second = client.gpu_info_for_render_minor(130);
  ASSERT_NE(first, nullptr);
  ASSERT_NE(second, nullptr);
  EXPECT_EQ(first->gpu_id, 505u);
  EXPECT_EQ(second->gpu_id, 909u);
  EXPECT_EQ(client.gpu_info_for_render_minor(128), nullptr);
  EXPECT_EQ(client.close(), 0);
  close(kfd_fd);
}

TEST(DaemonApi, LegacyOneGpuHandshakeKeepsRenderMinorCompatibility) {
  std::string json = daemon_json();
  const std::string configured = "\"drm_render_minor\": 128";
  const auto position = json.find(configured);
  ASSERT_NE(position, std::string::npos);
  json.replace(position, configured.size(), "\"drm_render_minor\": 129");

  ScopedTempDirectory directory;
  ASSERT_TRUE(initialize_runtime_directory(directory, "rj-da-"));
  const std::filesystem::path socket = std::filesystem::path(directory.path()) / "daemon.sock";
  TestDaemon daemon(json.c_str(), socket.c_str());
  ASSERT_EQ(daemon.start_status(), ROCJITSU_STATUS_SUCCESS);
  const int connection = connect_to(socket);
  ASSERT_GE(connection, 0);
  RemoteDriver client(connection);
  const int kfd_fd = client.open();
  ASSERT_GE(kfd_fd, 0);
  EXPECT_TRUE(client.handles_drm_render_minor(128));
  EXPECT_TRUE(client.handles_drm_render_minor(129));
  ASSERT_NE(client.gpu_info_for_render_minor(128), nullptr);
  EXPECT_EQ(client.gpu_info_for_render_minor(128)->drm_render_minor, 129u);
  EXPECT_EQ(client.close(), 0);
  close(kfd_fd);
}

void check_sdma_write(RemoteDriver &client, const kfd_ioctl_import_dmabuf_args &imported,
                      uint8_t *owner) {
  // Keep the ring and pointers independent of the mapping under test.
  kfd_ioctl_alloc_memory_of_gpu_args buffer{};
  buffer.size = kPeerPageBytes;
  buffer.gpu_id = imported.gpu_id;
  buffer.flags = KFD_IOC_ALLOC_MEM_FLAGS_GTT | KFD_IOC_ALLOC_MEM_FLAGS_WRITABLE;
  ASSERT_EQ(client.ioctl(AMDKFD_IOC_ALLOC_MEMORY_OF_GPU, &buffer), 0);
  kfd_ioctl_map_memory_to_gpu_args map{};
  map.handle = buffer.handle;
  map.device_ids_array_ptr = reinterpret_cast<uint64_t>(&buffer.gpu_id);
  map.n_devices = 1;
  ASSERT_EQ(client.ioctl(AMDKFD_IOC_MAP_MEMORY_TO_GPU, &map), 0);
  ASSERT_EQ(map.n_success, 1u);
  auto *ring = static_cast<uint8_t *>(
      client.mmap(nullptr, buffer.size, PROT_READ | PROT_WRITE, MAP_SHARED, buffer.mmap_offset));
  ASSERT_NE(ring, MAP_FAILED);
  kfd_ioctl_create_queue_args queue{};
  queue.gpu_id = buffer.gpu_id;
  queue.queue_type = KFD_IOC_QUEUE_TYPE_SDMA;
  queue.ring_base_address = buffer.va_addr;
  queue.ring_size = buffer.size / 2;
  queue.read_pointer_address = buffer.va_addr + queue.ring_size;
  queue.write_pointer_address = queue.read_pointer_address + sizeof(uint64_t);
  queue.queue_percentage = 100;
  ASSERT_EQ(client.ioctl(AMDKFD_IOC_CREATE_QUEUE, &queue), 0);
  const auto offset = queue.doorbell_offset % kPeerPageBytes;
  auto *page = static_cast<uint8_t *>(client.mmap(nullptr, kPeerPageBytes, PROT_READ | PROT_WRITE,
                                                  MAP_SHARED, queue.doorbell_offset - offset));
  ASSERT_NE(page, MAP_FAILED);
  const SdmaQueueView sdma{reinterpret_cast<uint32_t *>(ring),
                           reinterpret_cast<uint64_t *>(ring + queue.ring_size),
                           reinterpret_cast<uint64_t *>(page + offset)};
  std::memcpy(owner + kPeerPayloadOffset, kPeerPayload.data(), kPeerPayload.size());
  std::memcpy(owner + kPeerReturnOffset, kOwnerSeed.data(), kOwnerSeed.size());
  EXPECT_TRUE(
      sdma.copy(imported.va_addr + kPeerPayloadOffset, imported.va_addr + kPeerReturnOffset, 0));
  EXPECT_EQ(std::memcmp(owner + kPeerReturnOffset, kPeerPayload.data(), kPeerPayload.size()), 0);

  kfd_ioctl_destroy_queue_args destroy{};
  destroy.queue_id = queue.queue_id;
  EXPECT_EQ(client.ioctl(AMDKFD_IOC_DESTROY_QUEUE, &destroy), 0);
  kfd_ioctl_free_memory_of_gpu_args freed{};
  freed.handle = buffer.handle;
  EXPECT_EQ(client.ioctl(AMDKFD_IOC_FREE_MEMORY_OF_GPU, &freed), 0);
  EXPECT_EQ(munmap(ring, buffer.size), 0);
  EXPECT_EQ(munmap(page, kPeerPageBytes), 0);
}

void check_dmabuf_import(int access_mode) {
  ScopedTempDirectory directory;
  ASSERT_TRUE(initialize_runtime_directory(directory, "rj-da-"));
  const auto socket_path = std::filesystem::path(directory.path()) / "daemon.sock";
  const auto config = read_daemon_config("gfx950_mi350x_kmd_2gpu.json");
  TestDaemon daemon(config.c_str(), socket_path.c_str());
  ASSERT_EQ(daemon.start_status(), ROCJITSU_STATUS_SUCCESS);
  const int connection = connect_to(socket_path);
  ASSERT_GE(connection, 0);
  RemoteDriver client(connection);
  const int kfd_fd = client.open();
  ASSERT_GE(kfd_fd, 0);
  const auto *importer = client.gpu_info_for_render_minor(128);
  const auto *exporter = client.gpu_info_for_render_minor(129);
  ASSERT_NE(importer, nullptr);
  ASSERT_NE(exporter, nullptr);
  ASSERT_NE(importer->gpu_id, exporter->gpu_id);

  kfd_ioctl_alloc_memory_of_gpu_args alloc{};
  alloc.size = 64 * 1024;
  alloc.gpu_id = exporter->gpu_id;
  alloc.flags = KFD_IOC_ALLOC_MEM_FLAGS_VRAM | KFD_IOC_ALLOC_MEM_FLAGS_WRITABLE;
  ASSERT_EQ(client.ioctl(AMDKFD_IOC_ALLOC_MEMORY_OF_GPU, &alloc), 0);
  kfd_ioctl_export_dmabuf_args exported{};
  exported.handle = alloc.handle;
  ASSERT_EQ(client.ioctl(AMDKFD_IOC_EXPORT_DMABUF, &exported), 0);
  // Retain the original CPU mapping before handing out a public descriptor
  // with the access mode chosen by PRIME_HANDLE_TO_FD.
  auto *owner = static_cast<uint8_t *>(map_memory_backing(
      nullptr, alloc.size, PROT_READ | PROT_WRITE, MAP_SHARED, exported.dmabuf_fd, 0));
  ASSERT_NE(owner, MAP_FAILED);
  const int prime = reopen_memory_backing(exported.dmabuf_fd, access_mode | O_CLOEXEC);
  ASSERT_GE(prime, 0);
  EXPECT_EQ(close(exported.dmabuf_fd), 0);
  exported.dmabuf_fd = prime;
  ASSERT_EQ(fcntl_memory_backing(prime, F_GETFL) & O_ACCMODE, access_mode);
  const int seals = fcntl_memory_backing(prime, F_GET_SEALS);
  ASSERT_GE(seals, 0);
  ASSERT_NE(seals & F_SEAL_SHRINK, 0);
  struct stat source {};
  ASSERT_EQ(stat_memory_backing(prime, &source), 0);

  kfd_ioctl_free_memory_of_gpu_args freed{};
  freed.handle = alloc.handle;
  ASSERT_EQ(client.ioctl(AMDKFD_IOC_FREE_MEMORY_OF_GPU, &freed), 0);

  // libhsakmt supplies capacity even when the backing has no graphics metadata.
  kfd_ioctl_get_dmabuf_info_args info{};
  info.dmabuf_fd = exported.dmabuf_fd;
  info.metadata_ptr = 1;
  info.metadata_size = 64;
  ASSERT_EQ(client.ioctl(AMDKFD_IOC_GET_DMABUF_INFO, &info), 0);
  EXPECT_EQ(info.dmabuf_fd, exported.dmabuf_fd);
  EXPECT_EQ(info.size, alloc.size);
  EXPECT_EQ(info.gpu_id, exporter->gpu_id);
  EXPECT_EQ(info.flags & (KFD_IOC_ALLOC_MEM_FLAGS_VRAM | KFD_IOC_ALLOC_MEM_FLAGS_GTT),
            KFD_IOC_ALLOC_MEM_FLAGS_VRAM);
  EXPECT_EQ(info.metadata_size, 0u);
  EXPECT_EQ(info.metadata_ptr, 1u);

  kfd_ioctl_import_dmabuf_args imported{};
  imported.gpu_id = importer->gpu_id;
  imported.va_addr = 0x500000000ULL;
  const int unsealed = memfd_create("unsealed", MFD_CLOEXEC);
  ASSERT_GE(unsealed, 0);
  ASSERT_EQ(ftruncate(unsealed, alloc.size), 0);
  imported.dmabuf_fd = unsealed;
  EXPECT_EQ(client.ioctl(AMDKFD_IOC_IMPORT_DMABUF, &imported), -EINVAL);
  EXPECT_EQ(close(unsealed), 0);
  imported.dmabuf_fd = exported.dmabuf_fd;
  auto misaligned = imported;
  misaligned.va_addr += 1;
  EXPECT_EQ(client.ioctl(AMDKFD_IOC_IMPORT_DMABUF, &misaligned), -EINVAL);
  ASSERT_EQ(client.ioctl(AMDKFD_IOC_IMPORT_DMABUF, &imported), 0);
  EXPECT_EQ(imported.dmabuf_fd, exported.dmabuf_fd);
  auto duplicate = imported;
  EXPECT_EQ(client.ioctl(AMDKFD_IOC_IMPORT_DMABUF, &duplicate), -EINVAL);
  EXPECT_EQ(close(exported.dmabuf_fd), 0);

  kfd_ioctl_map_memory_to_gpu_args map{};
  map.handle = imported.handle;
  map.device_ids_array_ptr = reinterpret_cast<uint64_t>(&imported.gpu_id);
  map.n_devices = 1;
  ASSERT_EQ(client.ioctl(AMDKFD_IOC_MAP_MEMORY_TO_GPU, &map), 0);
  EXPECT_EQ(map.n_success, 1u);
  EXPECT_EQ(client.query_mtype_for_testing(imported.va_addr), static_cast<int>(amdgpu::Mtype::UC));
  // An inode comparison alone cannot distinguish a private daemon mapping.
  ASSERT_NO_FATAL_FAILURE(check_sdma_write(client, imported, owner));
  EXPECT_EQ(munmap(owner, alloc.size), 0);

  // Sharing this import through legacy IPC must not snapshot the live
  // external backing into a different file or change its UC policy.
  kfd_ioctl_ipc_export_handle_args ipc{};
  ipc.handle = imported.handle;
  ipc.gpu_id = imported.gpu_id;
  ASSERT_EQ(client.ioctl(AMDKFD_IOC_IPC_EXPORT_HANDLE, &ipc), 0);
  EXPECT_EQ(client.query_mtype_for_testing(imported.va_addr), static_cast<int>(amdgpu::Mtype::UC));
  exported.handle = imported.handle;
  ASSERT_EQ(client.ioctl(AMDKFD_IOC_EXPORT_DMABUF, &exported), 0);
  info = {};
  info.dmabuf_fd = exported.dmabuf_fd;
  ASSERT_EQ(client.ioctl(AMDKFD_IOC_GET_DMABUF_INFO, &info), 0);
  EXPECT_EQ(info.gpu_id, exporter->gpu_id);
  EXPECT_EQ(info.flags, KFD_IOC_ALLOC_MEM_FLAGS_VRAM);
  struct stat retained {};
  EXPECT_EQ(fcntl_memory_backing(exported.dmabuf_fd, F_GETFL) & O_ACCMODE, access_mode);
  ASSERT_EQ(stat_memory_backing(exported.dmabuf_fd, &retained), 0);
  EXPECT_EQ(retained.st_dev, source.st_dev);
  EXPECT_EQ(retained.st_ino, source.st_ino);
  EXPECT_EQ(close(exported.dmabuf_fd), 0);
  kfd_ioctl_ipc_import_handle_args alias{};
  std::memcpy(alias.share_handle, ipc.share_handle, sizeof(alias.share_handle));
  alias.gpu_id = imported.gpu_id;
  alias.va_addr = 0x600000000ULL;
  ASSERT_EQ(client.ioctl(AMDKFD_IOC_IPC_IMPORT_HANDLE, &alias), 0);
  exported.handle = alias.handle;
  ASSERT_EQ(client.ioctl(AMDKFD_IOC_EXPORT_DMABUF, &exported), 0);
  EXPECT_EQ(fcntl_memory_backing(exported.dmabuf_fd, F_GETFL) & O_ACCMODE, access_mode);
  EXPECT_EQ(close(exported.dmabuf_fd), 0);
  freed.handle = alias.handle;
  EXPECT_EQ(client.ioctl(AMDKFD_IOC_FREE_MEMORY_OF_GPU, &freed), 0);
  freed.handle = imported.handle;
  EXPECT_EQ(client.ioctl(AMDKFD_IOC_FREE_MEMORY_OF_GPU, &freed), 0);
  EXPECT_EQ(client.close(), 0);
  close(kfd_fd);
}

TEST(DaemonApi, DmabufImportRetainsBackingAtDistinctGpuVa) { check_dmabuf_import(O_RDWR); }

TEST(DaemonApi, ReadOnlyPrimeImportPreservesPublicModeAtDistinctGpuVa) {
  check_dmabuf_import(O_RDONLY);
}

TEST(DaemonApi, DoesNotReopenUntaggedReadOnlyDmabufForWrite) {
  ScopedTempDirectory directory;
  ASSERT_TRUE(initialize_runtime_directory(directory, "rj-da-"));
  const auto socket_path = std::filesystem::path(directory.path()) / "daemon.sock";
  TestDaemon daemon(socket_path);
  ASSERT_EQ(daemon.start_status(), ROCJITSU_STATUS_SUCCESS);
  const int connection = connect_to(socket_path);
  ASSERT_GE(connection, 0);
  RemoteDriver client(connection);
  const int kfd_fd = client.open();
  ASSERT_GE(kfd_fd, 0);
  const auto *gpu = client.gpu_info_for_render_minor(128);
  ASSERT_NE(gpu, nullptr);

  const int fd = memfd_create("untagged", MFD_CLOEXEC | MFD_ALLOW_SEALING);
  ASSERT_GE(fd, 0);
  ASSERT_EQ(ftruncate(fd, KfdProcess::kPageSize), 0);
  ASSERT_EQ(fcntl(fd, F_ADD_SEALS, F_SEAL_SHRINK), 0);
  const int read_only = reopen_memory_backing(fd, O_RDONLY | O_CLOEXEC);
  ASSERT_GE(read_only, 0);
  EXPECT_EQ(close(fd), 0);
  kfd_ioctl_import_dmabuf_args imported{};
  imported.gpu_id = gpu->gpu_id;
  imported.va_addr = 0x500000000ULL;
  imported.dmabuf_fd = read_only;
  EXPECT_EQ(client.ioctl(AMDKFD_IOC_IMPORT_DMABUF, &imported), -EACCES);
  EXPECT_EQ(close(read_only), 0);
  EXPECT_EQ(client.close(), 0);
  EXPECT_EQ(close(kfd_fd), 0);
}

TEST(DaemonApi, DispatchesDmabufIoctlsUsingTheTransferredDescriptor) {
  ScopedTempDirectory directory;
  ASSERT_TRUE(initialize_runtime_directory(directory, "rj-da-"));
  const auto socket_path = std::filesystem::path(directory.path()) / "daemon.sock";
  TestDaemon daemon(socket_path);
  ASSERT_EQ(daemon.start_status(), ROCJITSU_STATUS_SUCCESS);
  constexpr off_t size = 3 * KfdProcess::kPageSize;
  util::UniqueHandle backing(memfd_create("rpc-dmabuf", MFD_CLOEXEC | MFD_ALLOW_SEALING));
  ASSERT_TRUE(backing);
  ASSERT_EQ(ftruncate(backing.get(), size), 0);
  ASSERT_EQ(fcntl(backing.get(), F_ADD_SEALS, F_SEAL_SHRINK), 0);

  headers_until_eintr.store(2);
  util::UniqueHandle client(connect_to(socket_path));
  ASSERT_TRUE(client);
  const auto session = handshake(client.get());
  ASSERT_EQ(session.version, kRpcProtocolVersion);
  auto ioctl = [&](uint32_t id, uint32_t cmd, auto &args, int fd) {
    ASSERT_TRUE(send_ioctl_request(client.get(), id, cmd, &args, sizeof(args), nullptr, 0, fd));
    RpcHeader response{};
    ASSERT_TRUE(rpc_recv_exact(client.get(), &response, sizeof(response)));
    EXPECT_EQ(response.opcode, RPC_IOCTL);
    EXPECT_EQ(response.request_id, id);
    ASSERT_EQ(response.result, 0);
    ASSERT_EQ(response.payload_bytes, sizeof(args));
    ASSERT_TRUE(rpc_recv_exact(client.get(), &args, sizeof(args)));
  };

  kfd_ioctl_get_dmabuf_info_args info{};
  info.dmabuf_fd = UINT32_MAX;
  ASSERT_NO_FATAL_FAILURE(ioctl(2, AMDKFD_IOC_GET_DMABUF_INFO, info, backing.get()));
  EXPECT_EQ(headers_until_eintr.load(), 0);
  EXPECT_EQ(info.dmabuf_fd, UINT32_MAX);
  EXPECT_EQ(info.size, size);
  kfd_ioctl_import_dmabuf_args imported{};
  imported.dmabuf_fd = UINT32_MAX;
  imported.gpu_id = session.gpu_id;
  imported.va_addr = 0x500000000ULL;
  ASSERT_NO_FATAL_FAILURE(ioctl(3, AMDKFD_IOC_IMPORT_DMABUF, imported, backing.get()));
  EXPECT_EQ(imported.dmabuf_fd, UINT32_MAX);
  ASSERT_NE(imported.handle, 0u);
  backing.reset();
  kfd_ioctl_free_memory_of_gpu_args freed{};
  freed.handle = imported.handle;
  ASSERT_NO_FATAL_FAILURE(ioctl(4, AMDKFD_IOC_FREE_MEMORY_OF_GPU, freed, -1));
  close_session(client.release(), 5);
}

TEST(DaemonApi, RejectsDmabufNumberWithoutTransferredDescriptor) {
  ScopedTempDirectory directory;
  ASSERT_TRUE(initialize_runtime_directory(directory, "rj-da-"));
  const auto socket_path = std::filesystem::path(directory.path()) / "daemon.sock";
  TestDaemon daemon(socket_path);
  ASSERT_EQ(daemon.start_status(), ROCJITSU_STATUS_SUCCESS);
  const int client = connect_to(socket_path);
  ASSERT_GE(client, 0);
  ASSERT_EQ(handshake(client).version, kRpcProtocolVersion);
  kfd_ioctl_get_dmabuf_info_args info{};
  info.dmabuf_fd = client;
  ASSERT_TRUE(send_ioctl_request(client, 2, AMDKFD_IOC_GET_DMABUF_INFO, &info, sizeof(info)));
  RpcHeader response{};
  EXPECT_FALSE(rpc_recv_exact(client, &response, sizeof(response)));
  EXPECT_EQ(daemon.status(), RJ_DAEMON_STATUS_RUNNING);
  close(client);
}

TEST(DaemonApi, RemoteUserptrUsesCpuAddressIndependentOfGpuVa) {
  ScopedTempDirectory directory;
  ASSERT_TRUE(initialize_runtime_directory(directory, "rj-da-"));
  const auto socket_path = std::filesystem::path(directory.path()) / "daemon.sock";
  TestDaemon daemon(socket_path);
  ASSERT_EQ(daemon.start_status(), ROCJITSU_STATUS_SUCCESS);
  const int connection = connect_to(socket_path);
  ASSERT_GE(connection, 0);
  RemoteDriver client(connection);
  const int kfd_fd = client.open();
  ASSERT_GE(kfd_fd, 0);
  const auto *gpu = client.gpu_info_for_render_minor(128);
  ASSERT_NE(gpu, nullptr);

  constexpr size_t kPage = KfdProcess::kPageSize;
  void *cpu = ::mmap(nullptr, kPage, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
  ASSERT_NE(cpu, MAP_FAILED);
  *static_cast<uint32_t *>(cpu) = 0x12345678;
  kfd_ioctl_alloc_memory_of_gpu_args alloc{};
  alloc.va_addr = 0x500000000ULL;
  alloc.size = kPage;
  alloc.gpu_id = gpu->gpu_id;
  alloc.flags = KFD_IOC_ALLOC_MEM_FLAGS_USERPTR | KFD_IOC_ALLOC_MEM_FLAGS_WRITABLE;
  EXPECT_EQ(client.ioctl(AMDKFD_IOC_ALLOC_MEMORY_OF_GPU, &alloc), -EINVAL);
  alloc.mmap_offset = reinterpret_cast<uint64_t>(cpu);
  ASSERT_NE(alloc.va_addr, alloc.mmap_offset);
  alignas(kfd_ioctl_svm_args)
      std::array<std::byte, sizeof(kfd_ioctl_svm_args) + sizeof(kfd_ioctl_svm_attribute)>
          buffer{};
  auto *svm = reinterpret_cast<kfd_ioctl_svm_args *>(buffer.data());
  const unsigned long request =
      (AMDKFD_IOC_SVM & ~(_IOC_SIZEMASK << _IOC_SIZESHIFT)) | (buffer.size() << _IOC_SIZESHIFT);
  svm->start_addr = reinterpret_cast<uint64_t>(cpu);
  svm->size = kPage;
  svm->op = KFD_IOCTL_SVM_OP_SET_ATTR;
  svm->nattr = 1;
  svm->attrs[0] = {KFD_IOCTL_SVM_ATTR_NO_ACCESS, gpu->gpu_id};
  ASSERT_EQ(client.ioctl(request, svm), 0);
  // The server can prepare its backing even if the client cannot
  // map a copy or enumerate the resident pages. Neither failure may
  // replace the original bytes or publish a GPU grant.
  for (int call : {SYS_mmap, SYS_mincore, SYS_process_vm_readv}) {
    auto failed = alloc;
    failed.va_addr = svm->start_addr;
    std::thread limited([&] {
      if (call == SYS_process_vm_readv) {
        rocjitsu::test::set_syscall_error(call, EFAULT);
      } else {
        rocjitsu::test::set_syscall_error(call, ENOMEM, kPage);
      }
      if (call == SYS_mmap) {
        rocjitsu::test::set_syscall_error(SYS_mremap, ENOMEM, kPage, 2);
      }
      EXPECT_EQ(client.ioctl(AMDKFD_IOC_ALLOC_MEMORY_OF_GPU, &failed),
                call == SYS_process_vm_readv ? -EFAULT : -ENOMEM);
    });
    limited.join();
    EXPECT_EQ(failed.handle, 0u);
    EXPECT_EQ(failed.mmap_offset, alloc.mmap_offset);
    EXPECT_EQ(*static_cast<uint32_t *>(cpu), 0x12345678u);
    svm->op = KFD_IOCTL_SVM_OP_GET_ATTR;
    svm->attrs[0] = {KFD_IOCTL_SVM_ATTR_ACCESS, gpu->gpu_id};
    ASSERT_EQ(client.ioctl(request, svm), 0);
    EXPECT_EQ(svm->attrs[0].type, KFD_IOCTL_SVM_ATTR_NO_ACCESS);
  }
  // Even a short USERPTR request replaces the entire CPU page.
  static_cast<char *>(cpu)[kPage - 1] = 'Z';
  alloc.size = kPage - 1;
  ASSERT_EQ(client.ioctl(AMDKFD_IOC_ALLOC_MEMORY_OF_GPU, &alloc), 0);
  EXPECT_EQ(static_cast<char *>(cpu)[kPage - 1], 'Z');
  // Acceptance clears the GPU range. Only the subsequent notification
  // of the CPU VMA replacement clears this separate NO_ACCESS range.
  ASSERT_NE(alloc.va_addr, svm->start_addr);
  svm->attrs[0] = {KFD_IOCTL_SVM_ATTR_ACCESS, gpu->gpu_id};
  ASSERT_EQ(client.ioctl(request, svm), 0);
  EXPECT_EQ(svm->attrs[0].type, KFD_IOCTL_SVM_ATTR_ACCESS);

  void *view = client.mmap(nullptr, kPage, PROT_READ | PROT_WRITE, MAP_SHARED,
                           static_cast<off_t>(alloc.mmap_offset));
  ASSERT_NE(view, MAP_FAILED);
  EXPECT_EQ(*static_cast<uint32_t *>(view), 0x12345678u);
  *static_cast<uint32_t *>(cpu) = 0x87654321;
  EXPECT_EQ(*static_cast<uint32_t *>(view), 0x87654321u);

  kfd_ioctl_free_memory_of_gpu_args freed{};
  freed.handle = alloc.handle;
  EXPECT_EQ(client.ioctl(AMDKFD_IOC_FREE_MEMORY_OF_GPU, &freed), 0);
  EXPECT_EQ(::munmap(view, kPage), 0);
  EXPECT_EQ(::munmap(cpu, kPage), 0);
  // Neither a resident guard nor an untouched guard can become RW.
  // Aborting must leave both the bytes and the second VMA intact.
  for (bool resident : {false, true}) {
    auto *area = static_cast<char *>(
        ::mmap(nullptr, 2 * kPage, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0));
    ASSERT_NE(area, MAP_FAILED);
    area[0] = 'A';
    if (resident) {
      area[kPage] = 'G';
    }
    ASSERT_EQ(::mprotect(area + kPage, kPage, PROT_NONE), 0);
    auto guarded = alloc;
    guarded.handle = 0;
    guarded.size = 2 * kPage;
    guarded.mmap_offset = reinterpret_cast<uint64_t>(area);
    ASSERT_EQ(client.ioctl(AMDKFD_IOC_ALLOC_MEMORY_OF_GPU, &guarded), -EFAULT);
    EXPECT_EQ(guarded.handle, 0u);
    EXPECT_EQ(guarded.mmap_offset, reinterpret_cast<uint64_t>(area));
    char byte;
    struct iovec dst {
      &byte, 1
    }, src{area + kPage, 1};
    EXPECT_EQ(process_vm_readv(getpid(), &dst, 1, &src, 1, 0), -1);
    EXPECT_EQ(errno, EFAULT);
    ASSERT_EQ(::mprotect(area + kPage, kPage, PROT_READ | PROT_WRITE), 0);
    EXPECT_EQ(area[0], 'A');
    EXPECT_EQ(area[kPage], resident ? 'G' : 0);
    // A uniform read-only reservation can be promoted without
    // granting the application CPU write access.
    ASSERT_EQ(::mprotect(area, 2 * kPage, PROT_READ), 0);
    guarded.flags = KFD_IOC_ALLOC_MEM_FLAGS_USERPTR;
    ASSERT_EQ(client.ioctl(AMDKFD_IOC_ALLOC_MEMORY_OF_GPU, &guarded), 0);
    EXPECT_EQ(area[0], 'A');
    byte = 'X';
    EXPECT_EQ(process_vm_writev(getpid(), &dst, 1, &src, 1, 0), -1);
    EXPECT_EQ(errno, EFAULT);
    EXPECT_EQ(area[kPage], resident ? 'G' : 0);
    freed.handle = guarded.handle;
    EXPECT_EQ(client.ioctl(AMDKFD_IOC_FREE_MEMORY_OF_GPU, &freed), 0);
    EXPECT_EQ(::munmap(area, 2 * kPage), 0);
  }
  EXPECT_EQ(client.close(), 0);
  close(kfd_fd);
}

TEST(DaemonApi, RejectedRemoteReplacementLeavesBackingAndLocalDoorbellIntact) {
  ScopedTempDirectory directory;
  ASSERT_TRUE(initialize_runtime_directory(directory, "rj-da-"));
  const auto socket_path = std::filesystem::path(directory.path()) / "daemon.sock";
  TestDaemon daemon(socket_path);
  ASSERT_EQ(daemon.start_status(), ROCJITSU_STATUS_SUCCESS);
  const int connection = connect_to(socket_path);
  ASSERT_GE(connection, 0);
  RemoteDriver client(connection);
  const int kfd_fd = client.open();
  ASSERT_GE(kfd_fd, 0);
  const auto *gpu = client.gpu_info_for_render_minor(128);
  ASSERT_NE(gpu, nullptr);

  rj_vm_t *handle = nullptr;
  const auto config = std::filesystem::path(CONFIG_DIR) / "gfx950_mi350x_kmd.json";
  ASSERT_EQ(rj_vm_create(config.c_str(), RJ_VM_MODE_LOCAL, &handle), ROCJITSU_STATUS_SUCCESS);
  std::shared_ptr<rj_vm_t> vm(handle, &rj_vm_destroy);
  std::shared_ptr<LinuxKfd> local(vm, vm->vm->driver());
  const auto current = [&] { return local; };
  constexpr int rw = PROT_READ | PROT_WRITE;
  const auto page = static_cast<size_t>(::getpagesize());
  auto *dst =
      static_cast<char *>(::mmap(nullptr, 2 * page, rw, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0));
  ASSERT_NE(dst, MAP_FAILED);
  const auto offset = static_cast<off_t>((uint64_t{3} << 62) | (uint64_t{gpu->gpu_id} << 46));
  ASSERT_EQ(local->mmap(dst + page, page, rw, MAP_SHARED | MAP_FIXED, offset), dst + page);
  dst[0] = 'Z';
  dst[page] = 'D';

  kfd_ioctl_alloc_memory_of_gpu_args alloc{};
  alloc.va_addr = 0x500000000ULL;
  alloc.size = 2 * page;
  alloc.gpu_id = gpu->gpu_id;
  alloc.flags = KFD_IOC_ALLOC_MEM_FLAGS_GTT | KFD_IOC_ALLOC_MEM_FLAGS_WRITABLE;
  ASSERT_EQ(client.ioctl(AMDKFD_IOC_ALLOC_MEMORY_OF_GPU, &alloc), 0);
  auto *view =
      static_cast<char *>(client.mmap(nullptr, 2 * page, rw, MAP_SHARED, alloc.mmap_offset));
  ASSERT_NE(view, MAP_FAILED);
  view[0] = 'X';
  view[page] = 'Y';
  EXPECT_EQ(client.mmap(dst, 2 * page, rw, MAP_SHARED | MAP_FIXED, alloc.mmap_offset, current),
            MAP_FAILED);
  EXPECT_EQ(errno, EPERM);
  EXPECT_EQ(view[0], 'X');
  EXPECT_EQ(view[page], 'Y');
  // Test an initial copy separately. A BO with a published CPU view
  // must never copy unrelated CPU data over that view.
  kfd_ioctl_free_memory_of_gpu_args freed{};
  freed.handle = alloc.handle;
  ASSERT_EQ(client.ioctl(AMDKFD_IOC_FREE_MEMORY_OF_GPU, &freed), 0);
  alloc.handle = 0;
  auto *old =
      static_cast<char *>(::mmap(nullptr, 2 * page, rw, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0));
  ASSERT_NE(old, MAP_FAILED);
  alloc.va_addr = reinterpret_cast<uint64_t>(old);
  ASSERT_EQ(client.ioctl(AMDKFD_IOC_ALLOC_MEMORY_OF_GPU, &alloc), 0);
  old[0] = 'A';
  old[page] = 'B';
  ASSERT_EQ(mprotect(old, page, PROT_NONE), 0);
  ASSERT_EQ(mprotect(old + page, page, PROT_READ), 0);
  auto permissions = [](void *address) {
    std::ifstream maps("/proc/self/maps");
    std::string line;
    const auto ptr = reinterpret_cast<uintptr_t>(address);
    while (std::getline(maps, line)) {
      unsigned long begin, end;
      char mode[5];
      if (std::sscanf(line.c_str(), "%lx-%lx %4s", &begin, &end, mode) == 3 && begin <= ptr &&
          ptr < end) {
        return std::string(mode);
      }
    }
    return std::string{};
  };
  enum Failure { Scratch, Residency, Replace };
  for (auto failure : {Scratch, Residency, Replace}) {
    std::thread limited([&] {
      if (failure == Replace) {
        // System V tokens install an attached mapping via a fixed move.
        rocjitsu::test::set_syscall_error(SYS_mmap, ENOMEM, MAP_FIXED | MAP_SHARED, 3);
        rocjitsu::test::set_syscall_error(SYS_mremap, ENOMEM, MREMAP_FIXED | MREMAP_MAYMOVE, 3);
      } else {
        rocjitsu::test::set_syscall_error(failure == Scratch ? SYS_mmap : SYS_mincore, ENOMEM,
                                          2 * page);
      }
      EXPECT_EQ(client.mmap(old, 2 * page, rw, MAP_SHARED | MAP_FIXED, alloc.mmap_offset, current),
                MAP_FAILED);
      EXPECT_EQ(errno, ENOMEM);
    });
    limited.join();
    EXPECT_EQ(permissions(old), "---p");
    EXPECT_EQ(permissions(old + page), "r--p");
    EXPECT_EQ(old[page], 'B');
    EXPECT_EQ(view[0], 'X');
    EXPECT_EQ(view[page], 'Y');
  }
  // Another reservation may not supply the yet unexposed tail.
  auto *alias =
      static_cast<char *>(::mmap(nullptr, 2 * page, rw, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0));
  ASSERT_NE(alias, MAP_FAILED);
  alias[page] = 'X';
  ASSERT_EQ(::munmap(alias, page), 0);
  EXPECT_EQ(client.mmap(nullptr, page, PROT_READ, MAP_SHARED, alloc.mmap_offset), MAP_FAILED);
  EXPECT_EQ(errno, EAGAIN);
  auto refuse = [&] {
    EXPECT_EQ(client.mmap(alias, 2 * page, rw, MAP_SHARED | MAP_FIXED, alloc.mmap_offset, current),
              MAP_FAILED);
    EXPECT_EQ(errno, EAGAIN);
    EXPECT_EQ(alias[page], 'X');
  };
  refuse();
  // Extending a short render view must preserve the untouched host tail
  // and the backing bytes already visible through the shorter view.
  ASSERT_EQ(client.mmap(old, page, rw, MAP_SHARED | MAP_FIXED, alloc.mmap_offset, current), old);
  EXPECT_EQ(old[0], 'A');
  void *preview = client.mmap(nullptr, page, PROT_READ, MAP_SHARED, alloc.mmap_offset);
  ASSERT_NE(preview, MAP_FAILED);
  EXPECT_EQ(*static_cast<char *>(preview), 'A');
  ASSERT_EQ(::munmap(preview, page), 0);
  refuse();
  ASSERT_EQ(client.mmap(old, 2 * page, rw, MAP_SHARED | MAP_FIXED, alloc.mmap_offset, current),
            old);
  EXPECT_EQ(old[0], 'A');
  EXPECT_EQ(old[page], 'B');
  EXPECT_EQ(view[page], 'Y');
  ASSERT_EQ(client.mmap(alias, 2 * page, rw, MAP_SHARED | MAP_FIXED, alloc.mmap_offset, current),
            alias);
  EXPECT_EQ(alias[page], 'B');
  EXPECT_EQ(::munmap(alias, 2 * page), 0);
  ASSERT_EQ(::munmap(view, 2 * page), 0);
  view = old;
  for (size_t gap : {size_t{0}, page}) {
    auto *partial =
        static_cast<char *>(::mmap(nullptr, 2 * page, rw, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0));
    ASSERT_NE(partial, MAP_FAILED);
    partial[page - gap] = 'J';
    const char previous = view[gap];
    ASSERT_EQ(::munmap(partial + gap, page), 0);
    ASSERT_EQ(
        client.mmap(partial, 2 * page, rw, MAP_SHARED | MAP_FIXED, alloc.mmap_offset, current),
        partial);
    EXPECT_EQ(partial[0], 'A');
    EXPECT_EQ(partial[page], 'B');
    EXPECT_EQ(view[gap], previous);
    EXPECT_EQ(::munmap(partial, 2 * page), 0);
  }
  freed.handle = alloc.handle;
  EXPECT_EQ(client.ioctl(AMDKFD_IOC_FREE_MEMORY_OF_GPU, &freed), 0);
  EXPECT_EQ(::munmap(view, 2 * page), 0);

  old = static_cast<char *>(::mmap(nullptr, 2 * page, rw, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0));
  ASSERT_NE(old, MAP_FAILED);
  old[page] = 'B';
  alloc.handle = 0;
  alloc.va_addr = reinterpret_cast<uint64_t>(old);
  ASSERT_EQ(client.ioctl(AMDKFD_IOC_ALLOC_MEMORY_OF_GPU, &alloc), 0);
  void *temporary = client.mmap(nullptr, page, rw, MAP_SHARED, alloc.mmap_offset);
  ASSERT_NE(temporary, MAP_FAILED);
  ASSERT_EQ(::munmap(temporary, page), 0);
  alias = static_cast<char *>(::mmap(nullptr, 2 * page, rw, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0));
  ASSERT_NE(alias, MAP_FAILED);
  alias[page] = 'X';
  ASSERT_EQ(::munmap(alias, page), 0);
  refuse();
  ASSERT_EQ(client.mmap(old, page, rw, MAP_SHARED | MAP_FIXED, alloc.mmap_offset), old);
  refuse();
  ASSERT_EQ(client.mmap(old, 2 * page, rw, MAP_SHARED | MAP_FIXED, alloc.mmap_offset), old);
  EXPECT_EQ(old[page], 'B');
  ASSERT_EQ(::munmap(alias + page, page), 0);
  ASSERT_EQ(::munmap(old, 2 * page), 0);
  freed.handle = alloc.handle;
  ASSERT_EQ(client.ioctl(AMDKFD_IOC_FREE_MEMORY_OF_GPU, &freed), 0);

  alignas(kfd_ioctl_svm_args)
      std::array<std::byte, sizeof(kfd_ioctl_svm_args) + sizeof(kfd_ioctl_svm_attribute)>
          buffer{};
  auto *svm = reinterpret_cast<kfd_ioctl_svm_args *>(buffer.data());
  const unsigned long request =
      (AMDKFD_IOC_SVM & ~(_IOC_SIZEMASK << _IOC_SIZESHIFT)) | (buffer.size() << _IOC_SIZESHIFT);
  svm->start_addr = reinterpret_cast<uint64_t>(dst);
  svm->size = page;
  svm->op = KFD_IOCTL_SVM_OP_SET_ATTR;
  svm->nattr = 1;
  svm->attrs[0] = {KFD_IOCTL_SVM_ATTR_NO_ACCESS, gpu->gpu_id};
  ASSERT_EQ(client.ioctl(request, svm), 0);
  alloc.va_addr = svm->start_addr;
  alloc.handle = 0;
  alloc.flags = KFD_IOC_ALLOC_MEM_FLAGS_USERPTR | KFD_IOC_ALLOC_MEM_FLAGS_WRITABLE;
  alloc.mmap_offset = reinterpret_cast<uint64_t>(dst);
  ASSERT_EQ(client.ioctl(AMDKFD_IOC_ALLOC_MEMORY_OF_GPU, &alloc, current), -EPERM);
  EXPECT_EQ(alloc.handle, 0u);
  EXPECT_EQ(alloc.mmap_offset, reinterpret_cast<uint64_t>(dst));
  svm->op = KFD_IOCTL_SVM_OP_GET_ATTR;
  svm->attrs[0] = {KFD_IOCTL_SVM_ATTR_ACCESS, gpu->gpu_id};
  ASSERT_EQ(client.ioctl(request, svm), 0);
  EXPECT_EQ(svm->attrs[0].type, KFD_IOCTL_SVM_ATTR_NO_ACCESS);
  EXPECT_EQ(dst[page], 'D');
  ASSERT_EQ(local->munmap(dst + page, page), 0);
  ASSERT_EQ(::mmap(dst + page, page, rw, MAP_FIXED | MAP_PRIVATE | MAP_ANONYMOUS, -1, 0),
            dst + page);
  ASSERT_EQ(client.ioctl(AMDKFD_IOC_ALLOC_MEMORY_OF_GPU, &alloc, current), 0);
  freed.handle = alloc.handle;
  EXPECT_EQ(client.ioctl(AMDKFD_IOC_FREE_MEMORY_OF_GPU, &freed), 0);
  EXPECT_EQ(::munmap(dst, 2 * page), 0);
  EXPECT_EQ(client.close(), 0);
  close(kfd_fd);
}

TEST(DaemonApi, OneGpuManifestHandshakeMatchesOnlySelectedRenderMinor) {
  constexpr const char *json = R"({
    "config_version": 3,
    "vm":{"arch":"cdna5","gpu":{"device":{
      "gpu_id":1250,"gfx_target_version":120500,"unique_id":1250,
      "num_sdma_engines":0}}},
    "topology":{"root":{"name":"soc","type":"soc","children":[
      {"name":"vram","type":"gpu_memory"},
      {"name":"xcd0","type":"xcd","children":[
        {"name":"l2","type":"l2_cache"},
        {"name":"cp","type":"command_processor"},
        {"name":"se0","type":"shader_engine","children":[
          {"name":"cu[0:4]","type":"compute_unit"}]}]}]}},
    "system":{"nodes":[{"id":"tray7","gpus":[
      {"id":"g5","gpu_id":505,"unique_id":3005,
       "location_id":1024,"drm_render_minor":129}]}]},
    "local_node":"tray7"
  })";
  ScopedTempDirectory directory;
  ASSERT_TRUE(initialize_runtime_directory(directory, "rj-da-"));
  const std::filesystem::path socket = std::filesystem::path(directory.path()) / "daemon.sock";
  TestDaemon daemon(json, socket.c_str());
  ASSERT_EQ(daemon.start_status(), ROCJITSU_STATUS_SUCCESS);

  const int connection = connect_to(socket);
  ASSERT_GE(connection, 0);
  RemoteDriver client(connection);
  const int kfd_fd = client.open();
  ASSERT_GE(kfd_fd, 0);
  EXPECT_FALSE(client.handles_drm_render_minor(128));
  EXPECT_TRUE(client.handles_drm_render_minor(129));
  EXPECT_EQ(client.gpu_info_for_render_minor(128), nullptr);
  const auto *gpu = client.gpu_info_for_render_minor(129);
  ASSERT_NE(gpu, nullptr);
  EXPECT_EQ(gpu->gpu_id, 505u);
  EXPECT_EQ(gpu->drm_render_minor, 129u);
  EXPECT_EQ(client.close(), 0);
  close(kfd_fd);
}

TEST(DaemonApi, PeerIpcMapUnmapAcrossDistinctClientPids) {
  constexpr const char *json = R"({
    "config_version": 3,
    "vm":{"arch":"cdna5","gpu":{"device":{
      "gpu_id":1250,"gfx_target_version":120500,"unique_id":1250,
      "num_sdma_engines":1,"num_sdma_queues_per_engine":1}}},
    "topology":{"root":{"name":"soc","type":"soc","children":[
      {"name":"vram","type":"gpu_memory"},
      {"name":"xcd0","type":"xcd","children":[
        {"name":"l2","type":"l2_cache"},
        {"name":"cp","type":"command_processor"},
        {"name":"se0","type":"shader_engine","children":[
          {"name":"cu[0:4]","type":"compute_unit"}]}]}]}},
    "system":{
      "nodes":[{"id":"tray7","gpus":[
        {"id":"g5","gpu_id":505,"unique_id":3005,
         "location_id":1024,"drm_render_minor":129},
        {"id":"g9","gpu_id":909,"unique_id":3009,
         "location_id":1280,"drm_render_minor":130}]}],
      "endpoints":[
        {"id":"e5","kind":"gpu","gpu":"g5"},
        {"id":"e9","kind":"gpu","gpu":"g9"},
        {"id":"sw","kind":"switch"}],
      "links":[
        {"src":"e5","dst":"sw","link_class":"scale_up"},
        {"src":"e9","dst":"sw","link_class":"scale_up"}],
      "coherence_domains":[{"id":"local7","gpus":["g5","g9"]}]},
    "local_node":"tray7"
  })";

  ScopedTempDirectory directory;
  ASSERT_TRUE(initialize_runtime_directory(directory, "rj-da-"));
  const auto socket = std::filesystem::path(directory.path()) / "daemon.sock";
  ChildControlSocket owner_control;
  ChildControlSocket importer_control;
  ASSERT_TRUE(owner_control.valid());
  ASSERT_TRUE(importer_control.valid());

  // The daemon owns worker threads. Both clients must fork before it starts.
  PeerChildProcesses children;
  children.owner = fork();
  ASSERT_GE(children.owner, 0);
  if (children.owner == 0) {
    owner_control.close_parent();
    importer_control.close_parent();
    importer_control.close_child();
    _exit(run_peer_owner(socket, owner_control.child()));
  }
  children.importer = fork();
  ASSERT_GE(children.importer, 0);
  if (children.importer == 0) {
    importer_control.close_parent();
    owner_control.close_parent();
    owner_control.close_child();
    _exit(run_peer_importer(socket, importer_control.child()));
  }
  owner_control.close_child();
  importer_control.close_child();

  const rj_daemon_options_t trace_options{.struct_size = sizeof(rj_daemon_options_t),
                                          .flags = RJ_DAEMON_OPTION_TRACE_FABRIC_EFFECTS,
                                          .fabric_trace_capacity = 1};
  TestDaemon daemon(json, socket.c_str(), trace_options);
  struct StopClientsBeforeDaemon {
    PeerChildProcesses &children;
    ~StopClientsBeforeDaemon() { children.stop(); }
  } stop_clients{children};
  ASSERT_EQ(daemon.start_status(), ROCJITSU_STATUS_SUCCESS);

  const char start = 'S';
  ASSERT_TRUE(send_control(owner_control.parent(), start));
  PeerRpcReport owner{};
  ASSERT_TRUE(receive_control(owner_control.parent(), owner));
  ASSERT_EQ(owner.stage, 0u) << "owner result=" << owner.result << " n_success=" << owner.n_success;
  EXPECT_EQ(owner.pid, children.owner);
  EXPECT_EQ(owner.n_success, 1u);

  ASSERT_TRUE(send_control(importer_control.parent(), owner));
  PeerRpcReport importer{};
  ASSERT_TRUE(receive_control(importer_control.parent(), importer));
  ASSERT_EQ(importer.stage, 0u) << "importer result=" << importer.result
                                << " n_success=" << importer.n_success;
  EXPECT_EQ(importer.pid, children.importer);
  EXPECT_NE(importer.pid, owner.pid);
  EXPECT_EQ(importer.va, owner.va + 0x20000);
  EXPECT_EQ(importer.n_success, 2u);

  const char release = 'R';
  ASSERT_TRUE(send_control(owner_control.parent(), release));
  PeerRpcReport owner_cleanup{};
  ASSERT_TRUE(receive_control(owner_control.parent(), owner_cleanup));
  EXPECT_EQ(owner_cleanup.stage, 0u) << "owner cleanup result=" << owner_cleanup.result;

  int status = 0;
  ASSERT_TRUE(wait_for_peer_child(children.importer, status));
  ASSERT_TRUE(WIFEXITED(status));
  EXPECT_EQ(WEXITSTATUS(status), 0);
  ASSERT_TRUE(wait_for_peer_child(children.owner, status));
  ASSERT_TRUE(WIFEXITED(status));
  EXPECT_EQ(WEXITSTATUS(status), 0);
  EXPECT_EQ(daemon.status(), RJ_DAEMON_STATUS_RUNNING);
  // Two SDMA peer effects overflow the one-record diagnostic trace. Teardown
  // must still release the handle: only failed VM close is retryable.
  testing::internal::CaptureStderr();
  const rj_status_t stop_status = daemon.stop();
  const std::string shutdown_log = testing::internal::GetCapturedStderr();
  EXPECT_EQ(stop_status, ROCJITSU_STATUS_SUCCESS);
  EXPECT_NE(shutdown_log.find("dropped=1"), std::string::npos);
  EXPECT_EQ(daemon.status(), RJ_DAEMON_STATUS_STOPPED);
  EXPECT_EQ(daemon.stop(), ROCJITSU_STATUS_SUCCESS);
}

TEST(DaemonApi, RejectsInvalidJsonAndLongSocketPath) {
  ScopedTempDirectory directory;
  ASSERT_TRUE(initialize_runtime_directory(directory, "rj-da-"));
  const std::string socket = (std::filesystem::path(directory.path()) / "daemon.sock").string();

  TestDaemon empty_json("", socket.c_str());
  EXPECT_EQ(empty_json.start_status(), ROCJITSU_STATUS_INVALID_ARGUMENT);
  EXPECT_EQ(empty_json.get(), nullptr);
  EXPECT_FALSE(std::filesystem::exists(socket));

  TestDaemon invalid_json("not json", socket.c_str());
  EXPECT_EQ(invalid_json.start_status(), ROCJITSU_STATUS_INVALID_ARGUMENT);
  EXPECT_EQ(invalid_json.get(), nullptr);
  EXPECT_FALSE(std::filesystem::exists(socket));

  TestDaemon path_as_json("/does/not/exist.json", socket.c_str());
  EXPECT_EQ(path_as_json.start_status(), ROCJITSU_STATUS_INVALID_ARGUMENT);
  EXPECT_EQ(path_as_json.get(), nullptr);
  EXPECT_FALSE(std::filesystem::exists(socket));

  const std::string long_socket(sizeof(sockaddr_un::sun_path), 'x');
  TestDaemon invalid_socket(daemon_json().c_str(), long_socket.c_str());
  EXPECT_EQ(invalid_socket.start_status(), ROCJITSU_STATUS_INVALID_ARGUMENT);
  EXPECT_EQ(invalid_socket.get(), nullptr);
}

TEST(DaemonApi, PreservesExistingSocketAndNonSocketEntries) {
  ScopedTempDirectory directory;
  ASSERT_TRUE(initialize_runtime_directory(directory, "rj-da-"));
  const auto socket_path = std::filesystem::path(directory.path()) / "daemon.sock";
  TestDaemon first(socket_path);
  ASSERT_EQ(first.start_status(), ROCJITSU_STATUS_SUCCESS);

  struct stat before {};
  ASSERT_EQ(lstat(socket_path.c_str(), &before), 0);
  TestDaemon second(socket_path);
  EXPECT_EQ(second.start_status(), ROCJITSU_STATUS_ERROR);
  EXPECT_EQ(second.get(), nullptr);
  struct stat after {};
  ASSERT_EQ(lstat(socket_path.c_str(), &after), 0);
  EXPECT_EQ(after.st_dev, before.st_dev);
  EXPECT_EQ(after.st_ino, before.st_ino);
  EXPECT_EQ(first.status(), RJ_DAEMON_STATUS_RUNNING);
  EXPECT_EQ(first.stop(), ROCJITSU_STATUS_SUCCESS);

  std::ofstream(socket_path) << "sentinel";
  TestDaemon non_socket(socket_path);
  EXPECT_EQ(non_socket.start_status(), ROCJITSU_STATUS_ERROR);
  EXPECT_EQ(non_socket.get(), nullptr);
  std::ifstream input(socket_path);
  std::string contents;
  input >> contents;
  EXPECT_EQ(contents, "sentinel");
}

TEST(DaemonApi, RecoversAbandonedSocket) {
  ScopedTempDirectory directory;
  ASSERT_TRUE(initialize_runtime_directory(directory, "rj-da-"));
  const auto socket_path = std::filesystem::path(directory.path()) / "daemon.sock";
  const std::string path = socket_path.string();
  sockaddr_un address{};
  address.sun_family = AF_UNIX;
  std::memcpy(address.sun_path, path.c_str(), path.size() + 1);
  const auto length = static_cast<socklen_t>(offsetof(sockaddr_un, sun_path) + path.size() + 1);

  const int stale = socket(AF_UNIX, SOCK_STREAM | SOCK_CLOEXEC, 0);
  ASSERT_GE(stale, 0);
  ASSERT_EQ(bind(stale, reinterpret_cast<const sockaddr *>(&address), length), 0);
  close(stale);

  {
    TestDaemon daemon(socket_path);
    ASSERT_EQ(daemon.start_status(), ROCJITSU_STATUS_SUCCESS);
    EXPECT_EQ(daemon.status(), RJ_DAEMON_STATUS_RUNNING);
  }
  EXPECT_FALSE(std::filesystem::exists(socket_path));
}

TEST(DaemonApi, FullListenerQueueDoesNotBlockOrRemoveSocket) {
  ScopedTempDirectory directory;
  ASSERT_TRUE(initialize_runtime_directory(directory, "rj-da-"));
  const auto socket_path = std::filesystem::path(directory.path()) / "daemon.sock";
  const std::string path = socket_path.string();
  sockaddr_un address{};
  address.sun_family = AF_UNIX;
  std::memcpy(address.sun_path, path.c_str(), path.size() + 1);
  const auto length = static_cast<socklen_t>(offsetof(sockaddr_un, sun_path) + path.size() + 1);

  const int listener = socket(AF_UNIX, SOCK_STREAM | SOCK_CLOEXEC, 0);
  ASSERT_GE(listener, 0);
  ASSERT_EQ(bind(listener, reinterpret_cast<const sockaddr *>(&address), length), 0);
  ASSERT_EQ(listen(listener, 1), 0);
  const int first = connect_to(socket_path);
  const int second = connect_to(socket_path);
  ASSERT_GE(first, 0);
  ASSERT_GE(second, 0);

  struct stat before {};
  ASSERT_EQ(lstat(socket_path.c_str(), &before), 0);
  const auto start = std::chrono::steady_clock::now();
  TestDaemon daemon(socket_path);
  EXPECT_LT(std::chrono::steady_clock::now() - start, std::chrono::seconds(5));
  EXPECT_EQ(daemon.start_status(), ROCJITSU_STATUS_ERROR);
  EXPECT_EQ(daemon.get(), nullptr);
  struct stat after {};
  ASSERT_EQ(lstat(socket_path.c_str(), &after), 0);
  EXPECT_EQ(after.st_dev, before.st_dev);
  EXPECT_EQ(after.st_ino, before.st_ino);

  close(first);
  close(second);
  close(listener);
}

TEST(DaemonApi, ServesMultipleClientsAndCleansUp) {
  ScopedTempDirectory directory;
  ASSERT_TRUE(initialize_runtime_directory(directory, "rj-da-"));
  const auto socket_path = std::filesystem::path(directory.path()) / "nested" / "daemon.sock";
  {
    TestDaemon daemon(socket_path);
    ASSERT_EQ(daemon.start_status(), ROCJITSU_STATUS_SUCCESS);
    EXPECT_NE(daemon.get(), nullptr);
    EXPECT_EQ(daemon.status(), RJ_DAEMON_STATUS_RUNNING);
    EXPECT_TRUE(std::filesystem::is_socket(socket_path));

    const int first = connect_to(socket_path);
    const int second = connect_to(socket_path);
    ASSERT_GE(first, 0);
    ASSERT_GE(second, 0);
    const auto first_handshake = handshake(first, 10);
    const auto second_handshake = handshake(second, 20);
    EXPECT_EQ(first_handshake.version, kRpcProtocolVersion);
    EXPECT_EQ(second_handshake.version, kRpcProtocolVersion);
    EXPECT_EQ(first_handshake.gpu_id, second_handshake.gpu_id);
    close_session(first, 11);
    close_session(second, 21);
  }
  EXPECT_FALSE(std::filesystem::exists(socket_path));
}

TEST(DaemonApi, MunmapReturnsDriverFailureAndKeepsConnectionUsable) {
  ScopedTempDirectory directory;
  ASSERT_TRUE(initialize_runtime_directory(directory, "rj-da-"));
  const auto socket_path = std::filesystem::path(directory.path()) / "daemon.sock";
  TestDaemon daemon(socket_path);
  ASSERT_EQ(daemon.start_status(), ROCJITSU_STATUS_SUCCESS);

  const int connection = connect_to(socket_path);
  ASSERT_GE(connection, 0);
  RemoteDriver client(connection);
  const int kfd_fd = client.open();
  ASSERT_GE(kfd_fd, 0);

  EXPECT_EQ(client.munmap(reinterpret_cast<void *>(0x12345000), 4096), -ENOENT);
  EXPECT_EQ(client.munmap(reinterpret_cast<void *>(0x12345001), 4096), -EINVAL);
  EXPECT_EQ(client.munmap(reinterpret_cast<void *>(0x12345000), 0), -EINVAL);
  kfd_ioctl_get_version_args version{};
  EXPECT_EQ(client.ioctl(AMDKFD_IOC_GET_VERSION, &version), 0);
  EXPECT_EQ(version.major_version, KFD_IOCTL_MAJOR_VERSION);
  EXPECT_EQ(client.close(), 0);
  close(kfd_fd);
}

void check_undelivered_backing(const std::filesystem::path &socket_path, bool test_sdma) {
  const int connection = connect_to(socket_path);
  ASSERT_GE(connection, 0);
  RemoteDriver client(connection);
  const int fd = client.open();
  ASSERT_GE(fd, 0);
  const auto gpu_id = client.gpu_info()->gpu_id;
  constexpr uint64_t base = 0x1000000000ULL;
  alignas(kfd_ioctl_svm_args)
      std::array<std::byte, sizeof(kfd_ioctl_svm_args) + sizeof(kfd_ioctl_svm_attribute)>
          storage{};
  auto *svm = reinterpret_cast<kfd_ioctl_svm_args *>(storage.data());
  const auto request =
      (AMDKFD_IOC_SVM & ~(_IOC_SIZEMASK << _IOC_SIZESHIFT)) | (storage.size() << _IOC_SIZESHIFT);
  svm->start_addr = base;
  svm->size = 8192;
  svm->op = KFD_IOCTL_SVM_OP_SET_ATTR;
  svm->nattr = 1;
  svm->attrs[0] = {KFD_IOCTL_SVM_ATTR_NO_ACCESS, gpu_id};
  ASSERT_EQ(client.ioctl(request, svm), 0);
  kfd_ioctl_alloc_memory_of_gpu_args alloc{};
  alloc.size = 4096;
  alloc.gpu_id = gpu_id;
  alloc.flags = KFD_IOC_ALLOC_MEM_FLAGS_VRAM | KFD_IOC_ALLOC_MEM_FLAGS_WRITABLE;
  const int second = connect_to(socket_path);
  ASSERT_GE(second, 0);
  RemoteDriver sibling(second);
  const int other_fd = sibling.open();
  ASSERT_GE(other_fd, 0);
  // Two sessions belonging to the same process may even reuse a request ID.
  auto prepare = [&](int socket, kfd_ioctl_alloc_memory_of_gpu_args &out) {
    ASSERT_TRUE(
        send_ioctl_request(socket, 42, AMDKFD_IOC_ALLOC_MEMORY_OF_GPU, &alloc, sizeof(alloc)));
    RpcHeader reply{};
    ASSERT_TRUE(rpc_recv_exact(socket, &reply, sizeof(reply)));
    ASSERT_EQ(reply.opcode, RPC_ACCEPT_ALLOCATION);
    ASSERT_EQ(reply.result, 0);
    ASSERT_EQ(reply.payload_bytes, sizeof(out));
    ASSERT_TRUE(rpc_recv_exact(socket, &out, sizeof(out)));
  };
  auto begin_view = [&](int socket, uint64_t first_page) {
    RpcMmapRequest request{alloc.va_addr, alloc.size, PROT_READ | PROT_WRITE,
                           MAP_SHARED | MAP_FIXED, static_cast<int64_t>(alloc.mmap_offset)};
    RpcHeader offer{};
    offer.opcode = RPC_MMAP;
    offer.request_id = 42;
    offer.payload_bytes = sizeof(request);
    ASSERT_TRUE(rpc_send_exact(socket, &offer, sizeof(offer)));
    ASSERT_TRUE(rpc_send_exact(socket, &request, sizeof(request)));
    RpcMmapResponse response{};
    ASSERT_TRUE(rpc_recv_exact(socket, &offer, sizeof(offer)));
    ASSERT_EQ(offer.result, 0);
    ASSERT_TRUE(rpc_recv_exact(socket, &response, sizeof(response)));
    ASSERT_EQ(response.first_new_page, first_page);
  };
  auto complete = [](int socket, RpcOpcode decision) {
    RpcHeader message{};
    message.opcode = decision;
    message.request_id = 42;
    ASSERT_TRUE(rpc_send_exact(socket, &message, sizeof(message)));
    RpcHeader reply{};
    ASSERT_TRUE(rpc_recv_exact(socket, &reply, sizeof(reply)));
    EXPECT_EQ(reply.opcode, message.opcode);
    EXPECT_EQ(reply.request_id, message.request_id);
    EXPECT_EQ(reply.result, 0);
  };
  kfd_ioctl_alloc_memory_of_gpu_args first{}, other{};
  // Neither decision order should spend any automatic address space.
  for (bool reverse : {false, true}) {
    ASSERT_NO_FATAL_FAILURE(prepare(connection, first));
    ASSERT_NO_FATAL_FAILURE(prepare(second, other));
    EXPECT_EQ(first.va_addr, base);
    EXPECT_EQ(other.va_addr, base + 4096);
    ASSERT_NO_FATAL_FAILURE(complete(reverse ? second : connection, RPC_ABORT_ALLOCATION));
    ASSERT_NO_FATAL_FAILURE(complete(reverse ? connection : second, RPC_ABORT_ALLOCATION));
  }
  const int gem = memfd_create("gem", MFD_CLOEXEC);
  ASSERT_GE(gem, 0);
  ASSERT_EQ(ftruncate(gem, 4096), 0);
  auto map_gem = [&](RemoteDriver &driver, uint64_t address) {
    return driver.gem_va_map([&](const auto &send) { return send(gem); }, 1, address, 0, 4096,
                             KFD_IOC_ALLOC_MEM_FLAGS_WRITABLE, false);
  };
  svm->op = KFD_IOCTL_SVM_OP_GET_ATTR;
  svm->size = 4096;
  for (bool overlap : {false, true}) {
    // Discard the first backing after the daemon has reserved its address.
    ASSERT_NO_FATAL_FAILURE(prepare(connection, first));
    ASSERT_EQ(first.va_addr, base);
    EXPECT_EQ(sibling.gem_va_preflight(1, base, 4096), -EINVAL);
    EXPECT_EQ(map_gem(sibling, base), -EINVAL);
    svm->start_addr = base;
    svm->attrs[0] = {KFD_IOCTL_SVM_ATTR_ACCESS, gpu_id};
    ASSERT_EQ(sibling.ioctl(request, svm), 0);
    EXPECT_EQ(svm->attrs[0].type, KFD_IOCTL_SVM_ATTR_NO_ACCESS);
    if (overlap) {
      kfd_ioctl_free_memory_of_gpu_args premature{};
      // EventState must not retain a pointer that an abort can unmap.
      for (auto key : {first.handle, first.mmap_offset}) {
        kfd_ioctl_create_event_args event{};
        event.event_page_offset = key;
        EXPECT_EQ(sibling.ioctl(AMDKFD_IOC_CREATE_EVENT, &event), -EAGAIN);
      }
      premature.handle = first.handle;
      EXPECT_EQ(sibling.ioctl(AMDKFD_IOC_FREE_MEMORY_OF_GPU, &premature), -EAGAIN);
      ASSERT_NO_FATAL_FAILURE(prepare(second, other));
      EXPECT_EQ(other.va_addr, base + 4096);
    }
    ASSERT_NO_FATAL_FAILURE(complete(connection, RPC_ABORT_ALLOCATION));
    for (unsigned page : {0, 1}) {
      svm->start_addr = base + page * svm->size;
      svm->attrs[0] = {KFD_IOCTL_SVM_ATTR_ACCESS, gpu_id};
      ASSERT_EQ(client.ioctl(request, svm), 0);
      EXPECT_EQ(svm->attrs[0].type, KFD_IOCTL_SVM_ATTR_NO_ACCESS);
    }
  }
  ASSERT_NO_FATAL_FAILURE(complete(second, RPC_ACCEPT_ALLOCATION));
  svm->attrs[0] = {KFD_IOCTL_SVM_ATTR_ACCESS, gpu_id};
  ASSERT_EQ(sibling.ioctl(request, svm), 0);
  EXPECT_EQ(svm->attrs[0].type, KFD_IOCTL_SVM_ATTR_ACCESS);
  EXPECT_EQ(map_gem(client, other.va_addr), -EINVAL);
  EXPECT_EQ(map_gem(client, first.va_addr), 0);
  EXPECT_EQ(client.gem_va_unmap(1, first.va_addr, 4096), 0);
  EXPECT_EQ(close(gem), 0);
  // The cursor must stay past B and also skip a later explicit address.
  auto explicit_va = alloc;
  explicit_va.va_addr = base + 8192;
  ASSERT_EQ(sibling.ioctl(AMDKFD_IOC_ALLOC_MEMORY_OF_GPU, &explicit_va), 0);
  ASSERT_EQ(client.ioctl(AMDKFD_IOC_ALLOC_MEMORY_OF_GPU, &alloc), 0);
  EXPECT_EQ(alloc.va_addr, base + 12288);
  kfd_ioctl_free_memory_of_gpu_args explicit_free{};
  explicit_free.handle = explicit_va.handle;
  ASSERT_EQ(sibling.ioctl(AMDKFD_IOC_FREE_MEMORY_OF_GPU, &explicit_free), 0);
  kfd_ioctl_free_memory_of_gpu_args other_free{};
  other_free.handle = other.handle;
  ASSERT_EQ(sibling.ioctl(AMDKFD_IOC_FREE_MEMORY_OF_GPU, &other_free), 0);
  kfd_ioctl_free_memory_of_gpu_args freed{};
  freed.handle = alloc.handle;
  ASSERT_EQ(client.ioctl(AMDKFD_IOC_FREE_MEMORY_OF_GPU, &freed), 0);

  void *event_view = nullptr;
  if (test_sdma) {
    // Only the client exhausts its slots. A failed descriptor transfer
    // must not commit sharing or forbid a subsequent IPC promotion.
    auto vram = alloc;
    vram.va_addr = 0;
    ASSERT_EQ(client.ioctl(AMDKFD_IOC_ALLOC_MEMORY_OF_GPU, &vram), 0);
    kfd_ioctl_map_memory_to_gpu_args vram_map{};
    vram_map.handle = vram.handle;
    vram_map.device_ids_array_ptr = reinterpret_cast<uint64_t>(&gpu_id);
    vram_map.n_devices = 1;
    ASSERT_EQ(client.ioctl(AMDKFD_IOC_MAP_MEMORY_TO_GPU, &vram_map), 0);
    const int policy = client.query_mtype_for_testing(vram.va_addr);
    ASSERT_GE(policy, 0);
    kfd_ioctl_export_dmabuf_args exported{};
    exported.handle = vram.handle;
    rlimit limit{};
    ASSERT_EQ(getrlimit(RLIMIT_NOFILE, &limit), 0);
    const rlimit full{0, limit.rlim_max};
    ASSERT_EQ(setrlimit(RLIMIT_NOFILE, &full), 0);
    const int rc = client.ioctl(AMDKFD_IOC_EXPORT_DMABUF, &exported);
    ASSERT_EQ(setrlimit(RLIMIT_NOFILE, &limit), 0);
    EXPECT_EQ(rc, -EMFILE);
    EXPECT_EQ(static_cast<int>(exported.dmabuf_fd), -1);
    EXPECT_EQ(client.query_mtype_for_testing(vram.va_addr), policy);
    kfd_ioctl_ipc_export_handle_args ipc{};
    ipc.handle = vram.handle;
    ipc.gpu_id = gpu_id;
    ASSERT_EQ(client.ioctl(AMDKFD_IOC_IPC_EXPORT_HANDLE, &ipc), 0);
    freed.handle = vram.handle;
    ASSERT_EQ(client.ioctl(AMDKFD_IOC_FREE_MEMORY_OF_GPU, &freed), 0);

    // A staged BO must leave ingress and translation of a live pageable
    // address intact. Attribute queries alone cannot detect a queue fault.
    alignas(4096) std::array<uint64_t, 512> page{};
    svm->op = KFD_IOCTL_SVM_OP_SET_ATTR;
    svm->start_addr = reinterpret_cast<uint64_t>(page.data());
    svm->attrs[0] = {KFD_IOCTL_SVM_ATTR_ACCESS, gpu_id};
    ASSERT_EQ(client.ioctl(request, svm), 0);
    kfd_ioctl_alloc_memory_of_gpu_args ring{};
    ring.size = 8192;
    ring.gpu_id = gpu_id;
    ring.flags = KFD_IOC_ALLOC_MEM_FLAGS_GTT | KFD_IOC_ALLOC_MEM_FLAGS_WRITABLE;
    ASSERT_EQ(client.ioctl(AMDKFD_IOC_ALLOC_MEMORY_OF_GPU, &ring), 0);
    kfd_ioctl_map_memory_to_gpu_args map{};
    map.handle = ring.handle;
    map.device_ids_array_ptr = reinterpret_cast<uint64_t>(&gpu_id);
    map.n_devices = 1;
    ASSERT_EQ(client.ioctl(AMDKFD_IOC_MAP_MEMORY_TO_GPU, &map), 0);
    ASSERT_EQ(map.n_success, 1u);
    auto view = [&](off_t offset) {
      return client.mmap(nullptr, 8192, PROT_READ | PROT_WRITE, MAP_SHARED, offset);
    };
    void *mapped = view(ring.mmap_offset);
    ASSERT_NE(mapped, MAP_FAILED);
    void *bells = view(static_cast<off_t>(KFD_MMAP_TYPE_DOORBELL | kfd_mmap_gpu_id(gpu_id)));
    ASSERT_NE(bells, MAP_FAILED);
    kfd_ioctl_create_queue_args queue{};
    queue.gpu_id = gpu_id;
    queue.queue_type = KFD_IOC_QUEUE_TYPE_SDMA;
    queue.ring_base_address = ring.va_addr;
    queue.ring_size = 4096;
    queue.read_pointer_address = ring.va_addr + 4096;
    queue.write_pointer_address = ring.va_addr + 4104;
    queue.queue_percentage = 100;
    ASSERT_EQ(client.ioctl(AMDKFD_IOC_CREATE_QUEUE, &queue), 0);
    auto *pointers = static_cast<uint64_t *>(mapped) + 512;
    auto *bell =
        reinterpret_cast<uint64_t *>(static_cast<uint8_t *>(bells) + queue.doorbell_offset % 8192);
    const SdmaQueueView sdma{static_cast<uint32_t *>(mapped), pointers, bell};
    alloc = {};
    alloc.gpu_id = gpu_id;
    alloc.flags = KFD_IOC_ALLOC_MEM_FLAGS_VRAM | KFD_IOC_ALLOC_MEM_FLAGS_WRITABLE;
    alloc.va_addr = svm->start_addr;
    alloc.size = 4096;
    for (size_t packet = 0; packet < 5; ++packet) {
      if (packet == 3) {
        alloc.flags = KFD_IOC_ALLOC_MEM_FLAGS_GTT | KFD_IOC_ALLOC_MEM_FLAGS_WRITABLE;
      }
      if (packet == 1 || packet == 3) {
        ASSERT_NO_FATAL_FAILURE(prepare(second, first));
      } else if (packet == 2 || packet == 4) {
        ASSERT_NO_FATAL_FAILURE(complete(second, RPC_ABORT_ALLOCATION));
      }
      page[0] = packet + 1;
      ASSERT_TRUE(sdma.copy(alloc.va_addr, ring.va_addr + 4112, 7 * packet, sizeof(page[0])))
          << "packet " << packet << " read " << pointers[0] << " write " << pointers[1] << " dst "
          << pointers[2] << " bell " << *bell;
      EXPECT_EQ(pointers[2], page[0]);
    }
    // Private VRAM and automatically addressed GTT can both contain GPU writes.
    // Neither a stale CPU page nor a hole may seed over those writes.
    size_t packet = 5;
    constexpr uint64_t result = 0x13572468;
    enum View { Private, PrivateStored, Automatic, AutomaticStored, SecondAlias, GrantFirst };
    for (auto kind :
         {Private, PrivateStored, Automatic, AutomaticStored, SecondAlias, GrantFirst}) {
      const bool stored = kind == PrivateStored || kind == AutomaticStored;
      const bool automatic = kind == Automatic || kind == AutomaticStored;
      void *target =
          ::mmap(nullptr, 8192, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
      ASSERT_NE(target, MAP_FAILED);
      *static_cast<uint64_t *>(target) = 0xbad0bad0;
      alloc = {};
      alloc.gpu_id = gpu_id;
      alloc.flags =
          (automatic || kind == SecondAlias || kind == GrantFirst ? KFD_IOC_ALLOC_MEM_FLAGS_GTT
                                                                  : KFD_IOC_ALLOC_MEM_FLAGS_VRAM) |
          KFD_IOC_ALLOC_MEM_FLAGS_WRITABLE;
      alloc.size = 8192;
      alloc.va_addr = automatic ? 0 : reinterpret_cast<uint64_t>(target);
      ASSERT_EQ(client.ioctl(AMDKFD_IOC_ALLOC_MEMORY_OF_GPU, &alloc), 0);
      void *initial = nullptr;
      if (kind == SecondAlias) {
        // A refused anonymous FMM view must not consume initialization.
        auto refused = client.map_anonymous_backing(
            target, 8192, PROT_READ | PROT_WRITE,
            MAP_ANONYMOUS | MAP_PRIVATE | MAP_FIXED | MAP_FIXED_NOREPLACE, {});
        ASSERT_TRUE(refused.has_value());
        EXPECT_EQ(*refused, MAP_FAILED);
        EXPECT_EQ(errno, EEXIST);
        // Hold the actual initial-view offer open. No consumer may
        // publish a write or remove the BO while the client is copying.
        ASSERT_NO_FATAL_FAILURE(begin_view(connection, 1));
        map.handle = alloc.handle;
        map.n_success = 0;
        EXPECT_EQ(sibling.ioctl(AMDKFD_IOC_MAP_MEMORY_TO_GPU, &map), -EAGAIN);
        EXPECT_EQ(map.n_success, 0u);
        EXPECT_EQ(sibling.mmap(nullptr, 8192, PROT_READ, MAP_SHARED, alloc.mmap_offset),
                  MAP_FAILED);
        EXPECT_EQ(errno, EAGAIN);
        kfd_ioctl_create_event_args event{};
        event.event_page_offset = alloc.mmap_offset;
        EXPECT_EQ(sibling.ioctl(AMDKFD_IOC_CREATE_EVENT, &event), -EAGAIN);
        freed.handle = alloc.handle;
        EXPECT_EQ(sibling.ioctl(AMDKFD_IOC_FREE_MEMORY_OF_GPU, &freed), -EAGAIN);
        ASSERT_NO_FATAL_FAILURE(complete(connection, RPC_ABORT_ALLOCATION));
        auto *tail = reinterpret_cast<uint64_t *>(static_cast<char *>(target) + 4096);
        auto partial = client.map_anonymous_backing(tail, 4096, PROT_READ | PROT_WRITE,
                                                    MAP_ANONYMOUS | MAP_PRIVATE | MAP_FIXED, {});
        ASSERT_TRUE(partial.has_value());
        ASSERT_EQ(*partial, tail);
        *tail = 0x24681357;
        ASSERT_EQ(::munmap(tail, 4096), 0);
        ASSERT_EQ(client.mmap(target, 4096, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_FIXED,
                              alloc.mmap_offset),
                  target);
        // A sibling cannot report mremap of a short view to the allocating
        // connection. It must wait until the tail is safe to share.
        EXPECT_EQ(sibling.mmap(nullptr, 4096, PROT_READ, MAP_SHARED, alloc.mmap_offset),
                  MAP_FAILED);
        EXPECT_EQ(errno, EAGAIN);
        EXPECT_EQ(sibling.mmap(target, 8192, PROT_READ, MAP_SHARED | MAP_FIXED, alloc.mmap_offset),
                  MAP_FAILED);
        EXPECT_EQ(errno, EAGAIN);
        initial = client.mmap(target, 8192, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_FIXED,
                              alloc.mmap_offset);
        ASSERT_EQ(initial, target);
        EXPECT_EQ(*static_cast<uint64_t *>(initial), 0xbad0bad0u);
        EXPECT_EQ(*tail, 0x24681357u);
        void *short_view = sibling.mmap(nullptr, 4096, PROT_READ, MAP_SHARED, alloc.mmap_offset);
        ASSERT_NE(short_view, MAP_FAILED);
        EXPECT_EQ(::munmap(short_view, 4096), 0);
        void *other_view = sibling.mmap(nullptr, 8192, PROT_READ, MAP_SHARED, alloc.mmap_offset);
        ASSERT_NE(other_view, MAP_FAILED);
        EXPECT_EQ(*static_cast<uint64_t *>(other_view), 0xbad0bad0u);
        EXPECT_EQ(::munmap(other_view, 8192), 0);
        target = ::mmap(nullptr, 8192, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        ASSERT_NE(target, MAP_FAILED);
        *static_cast<uint64_t *>(target) = 0xbad0bad0;
      }
      if (kind == GrantFirst) {
        ASSERT_EQ(::madvise(target, 8192, MADV_DONTNEED), 0);
        initial = client.mmap(nullptr, 8192, PROT_READ, MAP_SHARED, alloc.mmap_offset);
        ASSERT_NE(initial, MAP_FAILED);
        *static_cast<uint64_t *>(target) = 0xbad0bad0;
      }
      map.handle = alloc.handle;
      map.n_success = 0;
      // A different session can publish the grant without notifying this client.
      auto &mapper = kind == SecondAlias ? sibling : client;
      ASSERT_EQ(mapper.ioctl(AMDKFD_IOC_MAP_MEMORY_TO_GPU, &map), 0);
      ASSERT_EQ(map.n_success, 1u);
      if (kind == GrantFirst) {
        // Neither the device-visible backing nor the reservation can
        // overwrite the other. Protect it even in a sibling session.
        for (auto *viewer : {&client, &sibling}) {
          EXPECT_EQ(
              viewer->mmap(target, 8192, PROT_READ, MAP_SHARED | MAP_FIXED, alloc.mmap_offset),
              MAP_FAILED);
          EXPECT_EQ(errno, EAGAIN);
          EXPECT_EQ(*static_cast<uint64_t *>(target), 0xbad0bad0u);
        }
        ASSERT_EQ(::madvise(target, 8192, MADV_DONTNEED), 0);
        // A residency check cannot revoke an already admitted queue.
        ASSERT_NO_FATAL_FAILURE(begin_view(connection, RpcMmapResponse::kCheckOnly | 1u));
      }
      auto copy = [&](uint64_t src, uint64_t dest) {
        return sdma.copy(src, dest, 7 * packet++, sizeof(result));
      };
      pointers[2] = result;
      ASSERT_TRUE(copy(ring.va_addr + 4112, alloc.va_addr));
      pointers[2] = 0;
      ASSERT_TRUE(copy(alloc.va_addr, ring.va_addr + 4112));
      ASSERT_EQ(pointers[2], result);
      if (kind == GrantFirst) {
        ASSERT_NO_FATAL_FAILURE(complete(connection, RPC_ABORT_ALLOCATION));
      }
      if (!stored) {
        ASSERT_EQ(::munmap(static_cast<char *>(target) + 4096, 4096), 0);
      }
      // With no available fd the client must borrow its accepted backing.
      if (stored) {
        // The keeper still needs poll(nfds=1) on a System V token.
        ASSERT_GE(fcntl(STDIN_FILENO, F_GETFD), 0);
        const rlimit occupied{1, limit.rlim_max};
        ASSERT_EQ(setrlimit(RLIMIT_NOFILE, &occupied), 0);
      }
      void *fixed = client.mmap(target, 8192, PROT_NONE, MAP_SHARED | MAP_FIXED, alloc.mmap_offset);
      if (stored) {
        ASSERT_EQ(setrlimit(RLIMIT_NOFILE, &limit), 0);
      }
      ASSERT_EQ(fixed, target);
      EXPECT_EQ(*static_cast<uint64_t *>(fixed), result);
      if (initial) {
        EXPECT_EQ(*static_cast<uint64_t *>(initial), result);
        EXPECT_EQ(::munmap(initial, 8192), 0);
      }
      pointers[2] = 0;
      ASSERT_TRUE(copy(alloc.va_addr, ring.va_addr + 4112));
      EXPECT_EQ(pointers[2], result);
      freed.handle = alloc.handle;
      ASSERT_EQ(client.ioctl(AMDKFD_IOC_FREE_MEMORY_OF_GPU, &freed), 0);
      ASSERT_EQ(::munmap(target, 8192), 0);
    }
    // An adopted event page already has a writer before any CPU view
    // or GPU grant. An idle scan must still see the unsignaled mailbox.
    auto *mail = static_cast<uint64_t *>(
        ::mmap(nullptr, 8192, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0));
    ASSERT_NE(mail, MAP_FAILED);
    alloc = ring;
    alloc.va_addr = reinterpret_cast<uint64_t>(mail);
    ASSERT_EQ(client.ioctl(AMDKFD_IOC_ALLOC_MEMORY_OF_GPU, &alloc), 0);
    kfd_ioctl_create_event_args event{};
    event.event_type = KFD_IOC_EVENT_SIGNAL;
    event.event_page_offset = alloc.mmap_offset;
    ASSERT_EQ(sibling.ioctl(AMDKFD_IOC_CREATE_EVENT, &event), 0);
    ASSERT_LT(event.event_slot_index, 512u);
    mail[event.event_slot_index] = 0;
    ASSERT_EQ(::munmap(mail + 512, 4096), 0);
    ASSERT_EQ(
        client.mmap(mail, 8192, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_FIXED, alloc.mmap_offset),
        mail);
    EXPECT_EQ(mail[event.event_slot_index], UINT64_MAX);
    ASSERT_TRUE(sdma.copy(ring.va_addr + 4112, ring.va_addr + 4120, 7 * packet, 8));
    kfd_event_data data{};
    data.event_id = event.event_id;
    kfd_ioctl_wait_events_args wait{};
    wait.events_ptr = reinterpret_cast<uint64_t>(&data);
    wait.num_events = 1;
    wait.timeout = 5;
    ASSERT_EQ(client.ioctl(AMDKFD_IOC_WAIT_EVENTS, &wait), 0);
    EXPECT_EQ(wait.wait_result, KFD_IOC_WAIT_RESULT_TIMEOUT);
    kfd_ioctl_destroy_event_args remove{};
    remove.event_id = event.event_id;
    EXPECT_EQ(client.ioctl(AMDKFD_IOC_DESTROY_EVENT, &remove), 0);
    // Keep the CPU range reserved while the event page owns this GPU VA.
    event_view = mail;
    kfd_ioctl_destroy_queue_args destroy{};
    destroy.queue_id = queue.queue_id;
    EXPECT_EQ(client.ioctl(AMDKFD_IOC_DESTROY_QUEUE, &destroy), 0);
    EXPECT_EQ(::munmap(mapped, 8192), 0);
    EXPECT_EQ(::munmap(bells, 8192), 0);
    freed.handle = ring.handle;
    EXPECT_EQ(client.ioctl(AMDKFD_IOC_FREE_MEMORY_OF_GPU, &freed), 0);
  }
  // Sharing a prefix makes backing writes possible on other aliases,
  // without transferring ownership of the still-private host tail.
  for (bool ipc : {false, true}) {
    constexpr int rw = PROT_READ | PROT_WRITE;
    auto *addr = static_cast<char *>(::mmap(nullptr, 8192, rw, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0));
    ASSERT_NE(addr, MAP_FAILED);
    addr[4096] = 'B';
    alloc = {};
    alloc.flags = KFD_IOC_ALLOC_MEM_FLAGS_GTT | KFD_IOC_ALLOC_MEM_FLAGS_WRITABLE;
    alloc.size = 8192;
    alloc.va_addr = reinterpret_cast<uint64_t>(addr);
    alloc.gpu_id = gpu_id;
    ASSERT_EQ(client.ioctl(AMDKFD_IOC_ALLOC_MEMORY_OF_GPU, &alloc), 0);
    // A preview of an initially empty page must not erase a later
    // private write, or overwrite the preview's write after unmap.
    auto *preview =
        static_cast<char *>(client.mmap(nullptr, 4096, rw, MAP_SHARED, alloc.mmap_offset));
    ASSERT_NE(preview, MAP_FAILED);
    preview[0] = 'P';
    ASSERT_EQ(::munmap(preview, 4096), 0);
    addr[0] = 'A';
    EXPECT_EQ(client.mmap(addr, 8192, rw, MAP_SHARED | MAP_FIXED, alloc.mmap_offset), MAP_FAILED);
    EXPECT_EQ(errno, EAGAIN);
    EXPECT_EQ(addr[0], 'A');
    EXPECT_EQ(addr[4096], 'B');
    ASSERT_EQ(::madvise(addr, 4096, MADV_DONTNEED), 0);
    ASSERT_EQ(client.mmap(addr, 4096, rw, MAP_SHARED | MAP_FIXED, alloc.mmap_offset), addr);
    EXPECT_EQ(addr[0], 'P');
    int exported = -1;
    if (ipc) {
      kfd_ioctl_ipc_export_handle_args shared{};
      shared.handle = alloc.handle;
      shared.gpu_id = gpu_id;
      ASSERT_EQ(client.ioctl(AMDKFD_IOC_IPC_EXPORT_HANDLE, &shared), 0);
    } else {
      kfd_ioctl_export_dmabuf_args shared{};
      shared.handle = alloc.handle;
      ASSERT_EQ(client.ioctl(AMDKFD_IOC_EXPORT_DMABUF, &shared), 0);
      exported = shared.dmabuf_fd;
    }
    auto *alias =
        static_cast<char *>(client.mmap(nullptr, 8192, rw, MAP_SHARED, alloc.mmap_offset));
    ASSERT_NE(alias, MAP_FAILED);
    alias[4096] = 'X';
    EXPECT_EQ(client.mmap(addr, 8192, rw, MAP_SHARED | MAP_FIXED, alloc.mmap_offset), MAP_FAILED);
    EXPECT_EQ(errno, EAGAIN);
    EXPECT_EQ(addr[4096], 'B');
    EXPECT_EQ(alias[4096], 'X');
    if (exported >= 0) {
      // Same file but wrong offset must still conflict. With the
      // correct offset its own resident bytes need no copying.
      ASSERT_EQ(map_memory_backing(addr + 4096, 4096, rw, MAP_SHARED | MAP_FIXED, exported, 0),
                addr + 4096);
      EXPECT_EQ(addr[4096], 'P');
      EXPECT_EQ(client.mmap(addr, 8192, rw, MAP_SHARED | MAP_FIXED, alloc.mmap_offset), MAP_FAILED);
      EXPECT_EQ(errno, EAGAIN);
      ASSERT_EQ(map_memory_backing(addr, 8192, rw, MAP_SHARED | MAP_FIXED, exported, 0), addr);
      EXPECT_EQ(close(exported), 0);
      addr[4096] = 'X';
    } else {
      ASSERT_EQ(::madvise(addr + 4096, 4096, MADV_DONTNEED), 0);
    }
    // A client with no spare descriptors must use its stored
    // backing and still recognize a resident alias of the same BO.
    rlimit limit{};
    if (test_sdma) {
      ASSERT_EQ(getrlimit(RLIMIT_NOFILE, &limit), 0);
      const rlimit occupied{1, limit.rlim_max};
      ASSERT_EQ(setrlimit(RLIMIT_NOFILE, &occupied), 0);
    }
    auto *fixed = client.mmap(addr, 8192, rw, MAP_SHARED | MAP_FIXED, alloc.mmap_offset);
    if (test_sdma) {
      ASSERT_EQ(setrlimit(RLIMIT_NOFILE, &limit), 0);
    }
    ASSERT_EQ(fixed, addr);
    EXPECT_EQ(addr[4096], 'X');
    ASSERT_EQ(sibling.mmap(addr, 8192, rw, MAP_SHARED | MAP_FIXED, alloc.mmap_offset), addr);
    freed.handle = alloc.handle;
    EXPECT_EQ(client.ioctl(AMDKFD_IOC_FREE_MEMORY_OF_GPU, &freed), 0);
    EXPECT_EQ(::munmap(addr, 8192), 0);
    EXPECT_EQ(::munmap(alias, 8192), 0);
  }
  // A sibling can retire the handle while the kernel still holds
  // a short shared view. Growing the view no longer needs to
  // initialize the private tail of the original reservation.
  {
    constexpr int rw = PROT_READ | PROT_WRITE;
    auto *origin =
        static_cast<char *>(::mmap(nullptr, 8192, rw, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0));
    ASSERT_NE(origin, MAP_FAILED);
    origin[4096] = 'C';
    alloc = {};
    alloc.flags = KFD_IOC_ALLOC_MEM_FLAGS_GTT | KFD_IOC_ALLOC_MEM_FLAGS_WRITABLE;
    alloc.va_addr = reinterpret_cast<uint64_t>(origin);
    alloc.size = 8192;
    alloc.gpu_id = gpu_id;
    ASSERT_EQ(client.ioctl(AMDKFD_IOC_ALLOC_MEMORY_OF_GPU, &alloc), 0);
    ASSERT_EQ(client.mmap(origin, 4096, rw, MAP_FIXED | MAP_SHARED, alloc.mmap_offset), origin);
    origin[0] = 'A';
    freed.handle = alloc.handle;
    ASSERT_EQ(sibling.ioctl(AMDKFD_IOC_FREE_MEMORY_OF_GPU, &freed), 0);
    RemoteDriver::HostRemap remap{alloc.va_addr, 0, 0, 8192};
    void *clone = MAP_FAILED;
    client.run_host_vma_replacement(
        {},
        [&] {
          clone = ::mremap(origin, 0, 8192, MREMAP_MAYMOVE);
          remap.target = reinterpret_cast<uint64_t>(clone);
          return clone != MAP_FAILED;
        },
        &remap);
    ASSERT_NE(clone, MAP_FAILED);
    EXPECT_EQ(*static_cast<char *>(clone), 'A');
    EXPECT_EQ(origin[4096], 'C');
    ASSERT_EQ(::munmap(clone, 8192), 0);
    ASSERT_EQ(::munmap(origin, 8192), 0);
  }
  // Reuse after a sibling FREE must retire the entire older
  // reservation, even if the new allocation covers only its tail.
  {
    constexpr int rw = PROT_READ | PROT_WRITE;
    constexpr int anon = MAP_PRIVATE | MAP_ANONYMOUS;
    auto *addr = static_cast<char *>(::mmap(nullptr, 8192, rw, anon, -1, 0));
    ASSERT_NE(addr, MAP_FAILED);
    alloc.va_addr = reinterpret_cast<uint64_t>(addr);
    alloc.size = 8192;
    ASSERT_EQ(client.ioctl(AMDKFD_IOC_ALLOC_MEMORY_OF_GPU, &alloc), 0);
    auto *old = static_cast<char *>(client.mmap(nullptr, 8192, rw, MAP_SHARED, alloc.mmap_offset));
    ASSERT_NE(old, MAP_FAILED);
    old[4096] = 'A';
    freed.handle = alloc.handle;
    ASSERT_EQ(sibling.ioctl(AMDKFD_IOC_FREE_MEMORY_OF_GPU, &freed), 0);
    alloc.va_addr += 4096;
    alloc.size = 4096;
    ASSERT_EQ(client.ioctl(AMDKFD_IOC_ALLOC_MEMORY_OF_GPU, &alloc), 0);
    EXPECT_FALSE(client.map_anonymous_backing(addr, 4096, rw, MAP_FIXED | anon, {}));
    auto mapped = client.map_anonymous_backing(addr + 4096, 4096, rw, MAP_FIXED | anon, {});
    ASSERT_TRUE(mapped);
    ASSERT_EQ(*mapped, addr + 4096);
    EXPECT_EQ(addr[4096], 0);
    addr[4096] = 'B';
    auto *view = static_cast<char *>(client.mmap(nullptr, 4096, rw, MAP_SHARED, alloc.mmap_offset));
    ASSERT_NE(view, MAP_FAILED);
    EXPECT_EQ(*view, 'B');
    EXPECT_EQ(old[4096], 'A');
    EXPECT_EQ(::munmap(view, 4096), 0);
    EXPECT_EQ(::munmap(old, 8192), 0);
    EXPECT_EQ(::munmap(addr, 8192), 0);
    freed.handle = alloc.handle;
    EXPECT_EQ(client.ioctl(AMDKFD_IOC_FREE_MEMORY_OF_GPU, &freed), 0);
  }
  // No intervening allocation is required. A dead reservation
  // must leave an ordinary anonymous mapping to the host.
  {
    constexpr int rw = PROT_READ | PROT_WRITE;
    constexpr int anon = MAP_PRIVATE | MAP_ANONYMOUS;
    void *base = ::mmap(nullptr, 4096, rw, anon, -1, 0);
    ASSERT_NE(base, MAP_FAILED);
    alloc.va_addr = reinterpret_cast<uint64_t>(base);
    alloc.size = 4096;
    ASSERT_EQ(client.ioctl(AMDKFD_IOC_ALLOC_MEMORY_OF_GPU, &alloc), 0);
    freed.handle = alloc.handle;
    ASSERT_EQ(sibling.ioctl(AMDKFD_IOC_FREE_MEMORY_OF_GPU, &freed), 0);
    EXPECT_FALSE(client.map_anonymous_backing(base, 4096, rw, MAP_FIXED | anon, {}));
    EXPECT_EQ(::munmap(base, 4096), 0);
  }
  // A shrink-sealed import may grow after IPC export. The extent
  // frozen in the IPC object ends before the live second page.
  {
    constexpr int rw = PROT_READ | PROT_WRITE;
    const auto page = static_cast<size_t>(getpagesize());
    auto *base =
        static_cast<char *>(::mmap(nullptr, page * 2, rw, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0));
    ASSERT_NE(base, MAP_FAILED);
    alloc.va_addr = reinterpret_cast<uint64_t>(base + page);
    alloc.size = page;
    ASSERT_EQ(client.ioctl(AMDKFD_IOC_ALLOC_MEMORY_OF_GPU, &alloc), 0);
    auto *live = static_cast<char *>(client.mmap(nullptr, page, rw, MAP_SHARED, alloc.mmap_offset));
    ASSERT_NE(live, MAP_FAILED);
    *live = 'A';

    util::UniqueHandle file(memfd_create("growable", MFD_CLOEXEC | MFD_ALLOW_SEALING));
    ASSERT_TRUE(file);
    ASSERT_EQ(ftruncate(file.get(), page), 0);
    ASSERT_EQ(fcntl(file.get(), F_ADD_SEALS, F_SEAL_SHRINK), 0);
    kfd_ioctl_import_dmabuf_args imported{};
    imported.gpu_id = gpu_id;
    imported.dmabuf_fd = file.get();
    ASSERT_EQ(client.ioctl(AMDKFD_IOC_IMPORT_DMABUF, &imported), 0);
    kfd_ioctl_ipc_export_handle_args ipc{};
    ipc.gpu_id = gpu_id;
    ipc.handle = imported.handle;
    ASSERT_EQ(client.ioctl(AMDKFD_IOC_IPC_EXPORT_HANDLE, &ipc), 0);
    ASSERT_EQ(ftruncate(file.get(), 2 * page), 0);
    kfd_ioctl_ipc_import_handle_args alias{};
    alias.gpu_id = gpu_id;
    alias.va_addr = reinterpret_cast<uint64_t>(base);
    std::memcpy(alias.share_handle, ipc.share_handle, sizeof(alias.share_handle));
    ASSERT_EQ(client.ioctl(AMDKFD_IOC_IPC_IMPORT_HANDLE, &alias), 0);
    auto mapped = client.map_anonymous_backing(base + page, page, rw,
                                               MAP_FIXED | MAP_PRIVATE | MAP_ANONYMOUS, {});
    ASSERT_TRUE(mapped);
    ASSERT_EQ(*mapped, base + page);
    EXPECT_EQ(base[page], 'A');
    base[page] = 'B';
    EXPECT_EQ(*live, 'B');
    char tail;
    ASSERT_EQ(pread(file.get(), &tail, 1, page), 1);
    EXPECT_EQ(tail, 0);
    for (auto h : {alias.handle, imported.handle, alloc.handle}) {
      freed.handle = h;
      EXPECT_EQ(client.ioctl(AMDKFD_IOC_FREE_MEMORY_OF_GPU, &freed), 0);
    }
    EXPECT_EQ(::munmap(live, page), 0);
    EXPECT_EQ(::munmap(base, 2 * page), 0);
  }
  // Retaining the process after its allocating connection closes does
  // not transfer permission to overwrite the original reservation.
  constexpr int rw = PROT_READ | PROT_WRITE;
  auto *origin = static_cast<char *>(::mmap(nullptr, 8192, rw, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0));
  ASSERT_NE(origin, MAP_FAILED);
  origin[4096] = 'Q';
  alloc = {};
  alloc.flags = KFD_IOC_ALLOC_MEM_FLAGS_GTT | KFD_IOC_ALLOC_MEM_FLAGS_WRITABLE;
  alloc.size = 8192;
  alloc.va_addr = reinterpret_cast<uint64_t>(origin);
  alloc.gpu_id = gpu_id;
  ASSERT_EQ(sibling.ioctl(AMDKFD_IOC_ALLOC_MEMORY_OF_GPU, &alloc), 0);
  ASSERT_EQ(sibling.mmap(origin, 4096, rw, MAP_SHARED | MAP_FIXED, alloc.mmap_offset), origin);
  if (test_sdma) {
    EXPECT_EQ(sibling.close(), 0);
  } else {
    // Lose the connection with a full view on offer, before acceptance.
    ASSERT_NO_FATAL_FAILURE(begin_view(second, 2));
    ASSERT_EQ(shutdown(second, SHUT_WR), 0);
    char end;
    ASSERT_EQ(recv(second, &end, 1, 0), 0);
  }
  close(other_fd);
  EXPECT_EQ(client.mmap(origin, 8192, rw, MAP_SHARED | MAP_FIXED, alloc.mmap_offset), MAP_FAILED);
  EXPECT_EQ(errno, ESTALE);
  EXPECT_EQ(origin[4096], 'Q');
  freed.handle = alloc.handle;
  EXPECT_EQ(client.ioctl(AMDKFD_IOC_FREE_MEMORY_OF_GPU, &freed), 0);
  EXPECT_EQ(::munmap(origin, 8192), 0);
  if (event_view) {
    EXPECT_EQ(::munmap(event_view, 8192), 0);
  }
  EXPECT_EQ(client.close(), 0);
  close(fd);
}

TEST(DaemonApi, UndeliveredBackingRestoresPolicyAndAutomaticAddress) {
  ScopedTempDirectory directory;
  ASSERT_TRUE(initialize_runtime_directory(directory, "rj-da-"));
  const auto socket_path = std::filesystem::path(directory.path()) / "daemon.sock";
  TestDaemon daemon(socket_path);
  ASSERT_EQ(daemon.start_status(), ROCJITSU_STATUS_SUCCESS);
  check_undelivered_backing(socket_path, false);
}

TEST(DaemonApi, UndeliveredBackingPreservesPageableSdma) {
  rocjitsu::test::close_inherited_test_log();
  ScopedTempDirectory directory;
  ASSERT_TRUE(initialize_runtime_directory(directory, "rj-da-"));
  const auto socket_path = std::filesystem::path(directory.path()) / "daemon.sock";
  ChildControlSocket control;
  ASSERT_TRUE(control.valid());
  PeerChildProcesses children;
  // A separate client exercises actual process_vm_readv on pageable memory.
  // Start it before the daemon starts its worker threads.
  children.owner = fork();
  ASSERT_GE(children.owner, 0);
  if (children.owner == 0) {
    control.close_parent();
    char ready{};
    if (!receive_control(control.child(), ready)) {
      _exit(1);
    }
    check_undelivered_backing(socket_path, true);
    _exit(::testing::Test::HasFailure() ? 1 : 0);
  }
  control.close_child();
  TestDaemon daemon(socket_path);
  ASSERT_EQ(daemon.start_status(), ROCJITSU_STATUS_SUCCESS);
  ASSERT_TRUE(send_control(control.parent(), 'S'));
  int status = 0;
  const bool finished = wait_for_peer_child(children.owner, status);
  children.stop();
  ASSERT_TRUE(finished);
  ASSERT_TRUE(WIFEXITED(status));
  EXPECT_EQ(WEXITSTATUS(status), 0);
}

TEST(DaemonApi, ClientMunmapDoesNotClaimDaemonBackingAtTheSameAddress) {
  ScopedTempDirectory directory;
  ASSERT_TRUE(initialize_runtime_directory(directory, "rj-da-"));
  const auto socket_path = std::filesystem::path(directory.path()) / "daemon.sock";
  TestDaemon daemon(socket_path);
  ASSERT_EQ(daemon.start_status(), ROCJITSU_STATUS_SUCCESS);
  const int connection = connect_to(socket_path);
  ASSERT_GE(connection, 0);
  RemoteDriver client(connection);
  const int kfd_fd = client.open();
  ASSERT_GE(kfd_fd, 0);

  kfd_ioctl_alloc_memory_of_gpu_args allocation{};
  allocation.size = 4096;
  allocation.gpu_id = client.gpu_info()->gpu_id;
  allocation.flags = KFD_IOC_ALLOC_MEM_FLAGS_VRAM | KFD_IOC_ALLOC_MEM_FLAGS_WRITABLE;
  ASSERT_EQ(client.ioctl(AMDKFD_IOC_ALLOC_MEMORY_OF_GPU, &allocation), 0);

  // The wire reply names the daemon's view. Use it to make the numeric
  // collision independent of where ASLR placed the two processes' mappings.
  RpcMmapRequest map{.addr = 0,
                     .length = allocation.size,
                     .prot = PROT_READ | PROT_WRITE,
                     .flags = MAP_SHARED,
                     .offset = static_cast<int64_t>(allocation.mmap_offset)};
  RpcHeader header{};
  header.opcode = RPC_MMAP;
  header.payload_bytes = sizeof(map);
  ASSERT_TRUE(rpc_send_exact(connection, &header, sizeof(header)));
  ASSERT_TRUE(rpc_send_exact(connection, &map, sizeof(map)));
  struct {
    RpcHeader header;
    RpcMmapResponse map;
  } reply{};
  ASSERT_TRUE(rpc_recv_exact(connection, &reply, sizeof(reply)));
  ASSERT_EQ(reply.header.result, 0);
  ASSERT_EQ(reply.header.payload_bytes, sizeof(reply.map));
  ASSERT_NE(reply.map.mapped_addr, 0u);
  EXPECT_EQ(client.munmap(reinterpret_cast<void *>(reply.map.mapped_addr), allocation.size),
            -ENOENT);

  kfd_ioctl_free_memory_of_gpu_args freed{};
  freed.handle = allocation.handle;
  EXPECT_EQ(client.ioctl(AMDKFD_IOC_FREE_MEMORY_OF_GPU, &freed), 0);
  EXPECT_EQ(client.close(), 0);
  close(kfd_fd);
}

void check_daemon_export(bool expect_token) {
  ScopedTempDirectory directory;
  ASSERT_TRUE(initialize_runtime_directory(directory, "rj-da-"));
  const auto socket_path = std::filesystem::path(directory.path()) / "daemon.sock";
  TestDaemon daemon(socket_path);
  ASSERT_EQ(daemon.start_status(), ROCJITSU_STATUS_SUCCESS);

  const int connection = connect_to(socket_path);
  ASSERT_GE(connection, 0);
  RemoteDriver client(connection);
  const int kfd_fd = client.open();
  ASSERT_GE(kfd_fd, 0);
  ASSERT_NE(client.gpu_info(), nullptr);

  constexpr size_t kBytes = 4096;
  kfd_ioctl_alloc_memory_of_gpu_args allocation{};
  allocation.size = kBytes;
  allocation.gpu_id = client.gpu_info()->gpu_id;
  allocation.flags = KFD_IOC_ALLOC_MEM_FLAGS_VRAM | KFD_IOC_ALLOC_MEM_FLAGS_WRITABLE;
  ASSERT_EQ(client.ioctl(AMDKFD_IOC_ALLOC_MEMORY_OF_GPU, &allocation), 0);
  auto *source = static_cast<uint8_t *>(
      client.mmap(nullptr, kBytes, PROT_READ | PROT_WRITE, MAP_SHARED, allocation.mmap_offset));
  ASSERT_NE(source, MAP_FAILED);

  kfd_ioctl_map_memory_to_gpu_args map{};
  map.handle = allocation.handle;
  map.device_ids_array_ptr = reinterpret_cast<uint64_t>(&allocation.gpu_id);
  map.n_devices = 1;
  ASSERT_EQ(client.ioctl(AMDKFD_IOC_MAP_MEMORY_TO_GPU, &map), 0);
  using rocjitsu::amdgpu::Mtype;
  ASSERT_EQ(client.query_mtype_for_testing(allocation.va_addr), static_cast<int>(Mtype::RW));
  kfd_ioctl_export_dmabuf_args exported{};
  exported.handle = allocation.handle;
  ASSERT_EQ(client.ioctl(AMDKFD_IOC_EXPORT_DMABUF, &exported), 0);
  EXPECT_EQ(client.query_mtype_for_testing(allocation.va_addr), static_cast<int>(Mtype::CC));
  const int export_fd = static_cast<int>(exported.dmabuf_fd);
  ASSERT_GE(export_fd, 0);
  struct stat backing {};
  if (!expect_token) {
    // Require a native, directly mappable export wherever the host
    // supports it. Older shmem and forced-token runs use the adapter.
    const int probe = create_memory_backing(kBytes);
    ASSERT_GE(probe, 0);
    expect_token = is_memory_backing_token(probe);
    if (!expect_token && set_memory_backing_alloc_flags(probe, 0) != 0) {
      EXPECT_EQ(errno, EOPNOTSUPP);
      expect_token = true;
    }
    EXPECT_EQ(close(probe), 0);
  }
  ASSERT_EQ(is_memory_backing_token(export_fd), expect_token);
  uint32_t flags = 0;
  ASSERT_EQ(get_memory_backing_alloc_flags(export_fd, &flags), 1);
  EXPECT_NE(flags & KFD_IOC_ALLOC_MEM_FLAGS_COHERENT, 0u);
  ASSERT_EQ(expect_token ? stat_memory_backing(export_fd, &backing) : fstat(export_fd, &backing),
            0);
  EXPECT_TRUE(S_ISREG(backing.st_mode));
  EXPECT_EQ(backing.st_size, static_cast<off_t>(kBytes));
  auto *peer = static_cast<uint8_t *>(
      expect_token
          ? map_memory_backing(nullptr, kBytes, PROT_READ | PROT_WRITE, MAP_SHARED, export_fd, 0)
          : mmap(nullptr, kBytes, PROT_READ | PROT_WRITE, MAP_SHARED, export_fd, 0));
  ASSERT_NE(peer, MAP_FAILED);
  source[17] = 0x5a;
  EXPECT_EQ(peer[17], 0x5a);
  peer[29] = 0xa5;
  EXPECT_EQ(source[29], 0xa5);

  EXPECT_EQ(munmap(peer, kBytes), 0);
  EXPECT_EQ(close(export_fd), 0);
  EXPECT_EQ(munmap(source, kBytes), 0);
  kfd_ioctl_free_memory_of_gpu_args free{};
  free.handle = allocation.handle;
  EXPECT_EQ(client.ioctl(AMDKFD_IOC_FREE_MEMORY_OF_GPU, &free), 0);
  EXPECT_EQ(client.close(), 0);
  close(kfd_fd);
}

TEST(DaemonApi, ExportDmabufTransfersSizedBackingFd) { check_daemon_export(false); }

TEST(DaemonApi, ExportDmabufKeepsPolicyWithoutXattrs) {
  // The socket daemon inherits the filter from its creating thread.
  std::jthread([] {
    rocjitsu::test::set_syscall_error(SYS_fsetxattr, EOPNOTSUPP);
    check_daemon_export(true);
    rocjitsu::test::set_syscall_error(SYS_fgetxattr, EOPNOTSUPP);
    check_daemon_export(true);
  }).join();
}

TEST(DaemonApi, RemoteCloseReturnsDaemonFailure) {
  int sockets[2] = {-1, -1};
  ASSERT_EQ(socketpair(AF_UNIX, SOCK_STREAM | SOCK_CLOEXEC, 0, sockets), 0);
  std::jthread server([fd = sockets[1]] {
    RpcHeader request{};
    const bool received = rpc_recv_exact(fd, &request, sizeof(request));
    bool sent = false;
    if (received) {
      RpcHeader response{};
      response.opcode = RPC_CLOSE;
      response.request_id = request.request_id;
      response.result = -EIO;
      sent = rpc_send_exact(fd, &response, sizeof(response));
    }
    close(fd);
    EXPECT_TRUE(received);
    EXPECT_EQ(request.opcode, RPC_CLOSE);
    EXPECT_TRUE(sent);
  });

  RemoteDriver client(sockets[0]);
  EXPECT_EQ(client.close(), -EIO);
  EXPECT_EQ(client.close(), 0);
}

TEST(DaemonApi, StopUnblocksActiveAndPartialClients) {
  ScopedTempDirectory directory;
  ASSERT_TRUE(initialize_runtime_directory(directory, "rj-da-"));
  const auto socket_path = std::filesystem::path(directory.path()) / "daemon.sock";
  TestDaemon daemon(socket_path);
  ASSERT_EQ(daemon.start_status(), ROCJITSU_STATUS_SUCCESS);

  const int active = connect_to(socket_path);
  const int partial = connect_to(socket_path);
  ASSERT_GE(active, 0);
  ASSERT_GE(partial, 0);
  EXPECT_EQ(handshake(active).version, kRpcProtocolVersion);
  const uint8_t truncated_header[] = {static_cast<uint8_t>(RPC_HANDSHAKE)};
  ASSERT_EQ(send(partial, truncated_header, sizeof(truncated_header), MSG_NOSIGNAL),
            static_cast<ssize_t>(sizeof(truncated_header)));

  const auto start = std::chrono::steady_clock::now();
  EXPECT_EQ(daemon.stop(), ROCJITSU_STATUS_SUCCESS);
  EXPECT_LT(std::chrono::steady_clock::now() - start, std::chrono::seconds(5));
  EXPECT_FALSE(std::filesystem::exists(socket_path));

  uint8_t byte = 0;
  EXPECT_LE(recv(active, &byte, sizeof(byte), 0), 0);
  EXPECT_LE(recv(partial, &byte, sizeof(byte), 0), 0);
  close(active);
  close(partial);
}

TEST(DaemonApi, RejectsMalformedMessagesWithoutStoppingServer) {
  ScopedTempDirectory directory;
  ASSERT_TRUE(initialize_runtime_directory(directory, "rj-da-"));
  const auto socket_path = std::filesystem::path(directory.path()) / "daemon.sock";
  {
    TestDaemon daemon(socket_path);
    ASSERT_EQ(daemon.start_status(), ROCJITSU_STATUS_SUCCESS);

    const int malformed = connect_to(socket_path);
    ASSERT_GE(malformed, 0);
    EXPECT_EQ(handshake(malformed).version, kRpcProtocolVersion);
    RpcHeader bad{};
    bad.opcode = RPC_IOCTL;
    bad.request_id = 2;
    bad.payload_bytes = sizeof(RpcIoctlRequest);
    RpcIoctlRequest bad_request{};
    bad_request.ioctl_cmd = AMDKFD_IOC_GET_VERSION;
    bad_request.args_bytes = UINT32_MAX;
    ASSERT_TRUE(rpc_send_exact(malformed, &bad, sizeof(bad)));
    ASSERT_TRUE(rpc_send_exact(malformed, &bad_request, sizeof(bad_request)));
    RpcHeader response{};
    EXPECT_FALSE(rpc_recv_exact(malformed, &response, sizeof(response)));
    close(malformed);

    const int healthy = connect_to(socket_path);
    ASSERT_GE(healthy, 0);
    EXPECT_EQ(handshake(healthy).version, kRpcProtocolVersion);
    close_session(healthy);
    EXPECT_EQ(daemon.status(), RJ_DAEMON_STATUS_RUNNING);
  }
  EXPECT_FALSE(std::filesystem::exists(socket_path));
}

TEST(DaemonApi, AcceptsValidGetVersionIoctlPayload) {
  ScopedTempDirectory directory;
  ASSERT_TRUE(initialize_runtime_directory(directory, "rj-da-"));
  const auto socket_path = std::filesystem::path(directory.path()) / "daemon.sock";
  TestDaemon daemon(socket_path);
  ASSERT_EQ(daemon.start_status(), ROCJITSU_STATUS_SUCCESS);

  const int client = connect_to(socket_path);
  ASSERT_GE(client, 0);
  ASSERT_EQ(handshake(client).version, kRpcProtocolVersion);

  kfd_ioctl_get_version_args arguments{};
  ASSERT_TRUE(send_ioctl_request(client, 2, AMDKFD_IOC_GET_VERSION, &arguments, sizeof(arguments)));

  RpcHeader response{};
  ASSERT_TRUE(rpc_recv_exact(client, &response, sizeof(response)));
  EXPECT_EQ(response.opcode, RPC_IOCTL);
  EXPECT_EQ(response.request_id, 2u);
  EXPECT_EQ(response.result, 0);
  ASSERT_EQ(response.payload_bytes, sizeof(arguments));
  ASSERT_TRUE(rpc_recv_exact(client, &arguments, sizeof(arguments)));
  EXPECT_EQ(arguments.major_version, KFD_IOCTL_MAJOR_VERSION);
  // Metadata-ring queues from KFD 1.19 are not implemented by the simulator.
  EXPECT_EQ(arguments.minor_version, 18u);
  EXPECT_EQ(daemon.status(), RJ_DAEMON_STATUS_RUNNING);
  close_session(client, 3);
}

TEST(DaemonApi, AcceptsCuMaskInlinePayloadAndKeepsConnectionUsable) {
  ScopedTempDirectory directory;
  ASSERT_TRUE(initialize_runtime_directory(directory, "rj-da-"));
  const auto socket_path = std::filesystem::path(directory.path()) / "daemon.sock";
  TestDaemon daemon(socket_path);
  ASSERT_EQ(daemon.start_status(), ROCJITSU_STATUS_SUCCESS);
  const int client = connect_to(socket_path);
  ASSERT_GE(client, 0);
  ASSERT_EQ(handshake(client).version, kRpcProtocolVersion);
  kfd_ioctl_set_cu_mask_args args{};
  args.queue_id = 999;
  args.num_cu_mask = 32;
  args.cu_mask_ptr = 0xDEADBEEF;
  const uint32_t mask = 1;
  ASSERT_TRUE(send_ioctl_request(client, 2, AMDKFD_IOC_SET_CU_MASK, &args, sizeof(args), &mask,
                                 sizeof(mask)));
  RpcHeader response{};
  ASSERT_TRUE(rpc_recv_exact(client, &response, sizeof(response)));
  EXPECT_EQ(response.result, -EFAULT); // Valid payload, missing queue.
  std::vector<uint8_t> payload(response.payload_bytes);
  ASSERT_TRUE(rpc_recv_exact(client, payload.data(), payload.size()));
  kfd_ioctl_get_version_args version{};
  ASSERT_TRUE(send_ioctl_request(client, 3, AMDKFD_IOC_GET_VERSION, &version, sizeof(version)));
  ASSERT_TRUE(rpc_recv_exact(client, &response, sizeof(response)));
  ASSERT_EQ(response.result, 0);
  ASSERT_EQ(response.payload_bytes, sizeof(version));
  ASSERT_TRUE(rpc_recv_exact(client, &version, sizeof(version)));
  close_session(client, 4);
}

TEST(DaemonApi, RejectsMalformedCuMaskPayloadWithoutStoppingServer) {
  ScopedTempDirectory directory;
  ASSERT_TRUE(initialize_runtime_directory(directory, "rj-da-"));
  const auto socket_path = std::filesystem::path(directory.path()) / "daemon.sock";
  TestDaemon daemon(socket_path);
  ASSERT_EQ(daemon.start_status(), ROCJITSU_STATUS_SUCCESS);
  struct MaskPayloadCase {
    uint32_t bits;
    size_t bytes;
    uint64_t pointer = 0xDEADBEEF;
  };
  for (const MaskPayloadCase &test :
       {MaskPayloadCase{0, 0}, MaskPayloadCase{31, sizeof(uint32_t)},
        MaskPayloadCase{32, sizeof(uint32_t) - 1}, MaskPayloadCase{32, sizeof(uint32_t) + 1},
        MaskPayloadCase{32, sizeof(uint32_t), 0}}) {
    const uint32_t bits = test.bits;
    const size_t bytes = test.bytes;
    SCOPED_TRACE(bits);
    SCOPED_TRACE(bytes);
    const int client = connect_to(socket_path);
    ASSERT_GE(client, 0);
    ASSERT_EQ(handshake(client).version, kRpcProtocolVersion);
    kfd_ioctl_set_cu_mask_args args{};
    args.queue_id = 999;
    args.num_cu_mask = bits;
    args.cu_mask_ptr = test.pointer;
    std::vector<uint8_t> mask(bytes);
    ASSERT_TRUE(send_ioctl_request(client, 2, AMDKFD_IOC_SET_CU_MASK, &args, sizeof(args),
                                   mask.data(), mask.size()));
    RpcHeader response{};
    EXPECT_FALSE(rpc_recv_exact(client, &response, sizeof(response)));
    EXPECT_EQ(daemon.status(), RJ_DAEMON_STATUS_RUNNING);
    close(client);
  }
  // A malformed client's disconnect must not prevent a fresh session.
  const int client = connect_to(socket_path);
  ASSERT_GE(client, 0);
  ASSERT_EQ(handshake(client).version, kRpcProtocolVersion);
  close_session(client, 2);
}

TEST(DaemonApi, RejectsWaitEventsInlineArrayOverflowWithoutStoppingServer) {
  ScopedTempDirectory directory;
  ASSERT_TRUE(initialize_runtime_directory(directory, "rj-da-"));
  const auto socket_path = std::filesystem::path(directory.path()) / "daemon.sock";
  TestDaemon daemon(socket_path);
  ASSERT_EQ(daemon.start_status(), ROCJITSU_STATUS_SUCCESS);

  expect_wait_events_payload_rejected(daemon, socket_path, 2, sizeof(kfd_event_data));
}

TEST(DaemonApi, RejectsWaitEventsInlineArrayOneByteShortWithoutStoppingServer) {
  ScopedTempDirectory directory;
  ASSERT_TRUE(initialize_runtime_directory(directory, "rj-da-"));
  const auto socket_path = std::filesystem::path(directory.path()) / "daemon.sock";
  TestDaemon daemon(socket_path);
  ASSERT_EQ(daemon.start_status(), ROCJITSU_STATUS_SUCCESS);

  expect_wait_events_payload_rejected(daemon, socket_path, 1, sizeof(kfd_event_data) - 1);
}

TEST(DaemonApi, RejectsWaitEventsInlineArrayWithTrailingByteWithoutStoppingServer) {
  ScopedTempDirectory directory;
  ASSERT_TRUE(initialize_runtime_directory(directory, "rj-da-"));
  const auto socket_path = std::filesystem::path(directory.path()) / "daemon.sock";
  TestDaemon daemon(socket_path);
  ASSERT_EQ(daemon.start_status(), ROCJITSU_STATUS_SUCCESS);

  expect_wait_events_payload_rejected(daemon, socket_path, 1, sizeof(kfd_event_data) + 1);
}

TEST(DaemonApi, DoesNotRemoveAReplacementSocketEntry) {
  ScopedTempDirectory directory;
  ASSERT_TRUE(initialize_runtime_directory(directory, "rj-da-"));
  const auto socket_path = std::filesystem::path(directory.path()) / "daemon.sock";
  {
    TestDaemon daemon(socket_path);
    ASSERT_EQ(daemon.start_status(), ROCJITSU_STATUS_SUCCESS);

    ASSERT_EQ(unlink(socket_path.c_str()), 0);
    std::ofstream(socket_path) << "replacement";
  }
  EXPECT_TRUE(std::filesystem::is_regular_file(socket_path));
  std::ifstream input(socket_path);
  std::string contents;
  input >> contents;
  EXPECT_EQ(contents, "replacement");
}

} // namespace
