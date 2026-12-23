// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#ifndef ROCJITSU_KMD_LINUX_RPC_H_
#define ROCJITSU_KMD_LINUX_RPC_H_

/// @file rpc.h
/// @brief RPC format for the rocjitsu daemon ↔ client Unix socket protocol.
///
/// @details All messages use a fixed 16-byte RpcHeader followed by an
/// opcode-specific payload. For RPC_IOCTL, the payload contains an
/// RpcIoctlRequest header followed by the raw ioctl args. Embedded pointer
/// arrays are inlined after the args. File descriptors (memfds for GPU
/// memory) are passed via SCM_RIGHTS ancillary messages.

#include "rocjitsu/vm/rj_vm.h"

#include <algorithm>
#include <cassert>
#include <cstdint>
#include <cstring>
#include <optional>
#include <string>
#include <string_view>
#include <sys/socket.h>
#include <sys/types.h>
#include <sys/un.h>
#include <unistd.h>

namespace rocjitsu {

/// @brief RPC operation codes.
enum RpcOpcode : uint16_t {
  RPC_HANDSHAKE,         ///< Initial handshake — response carries topology path.
  RPC_OPEN,              ///< Open the KFD device.
  RPC_CLOSE,             ///< Close the client connection.
  RPC_MMAP,              ///< Map GPU memory — payload is RpcMmapRequest.
  RPC_MUNMAP,            ///< Unmap GPU memory — payload is RpcMunmapRequest.
  RPC_IOCTL,             ///< KFD ioctl passthrough — payload is RpcIoctlRequest + args.
  RPC_HOST_VMA_REPLACED, ///< Update SVM policy and USERPTR VMA lifetime.
  RPC_GEM_VA,            ///< Update a client process's DRM GEM GPU mappings.
  RPC_QUERY_MTYPE,       ///< Inspect this client's PTE policy for a test assertion.
  RPC_ACCEPT_ALLOCATION, ///< Backing reply and matching acknowledgement by request ID.
  RPC_ABORT_ALLOCATION,  ///< Reject the immediately preceding backing reply by request ID.
  RPC_CHECK_ALLOCATION,  ///< Is this process's uint64_t handle still live? Result 0 or 1.
};

/// @brief Unified RPC message header (16 bytes, fixed size).
/// @details Used for both requests and responses. For requests, `result` is 0.
/// For responses, `result` carries the return code from the daemon.
struct RpcHeader {
  uint16_t opcode;        ///< RpcOpcode value.
  uint16_t reserved;      ///< Reserved for future use (must be 0).
  uint32_t request_id;    ///< Correlates request to response.
  uint32_t payload_bytes; ///< Size of the payload in bytes following this header.
  int32_t result; ///< 0 for requests; return code for responses (negative errno on failure).
};

/// @brief RPC protocol version. Increment when making breaking changes.
inline constexpr uint32_t kRpcProtocolVersion = 10;

/// @brief Largest payload the daemon accepts after an RpcHeader.
/// @details The daemon rejects — and disconnects — any client whose header
/// declares more than this, so senders must size their payload against the
/// same bound. Covers the RpcIoctlRequest, the ioctl args, and any inlined
/// pointer array.
inline constexpr uint32_t kMaxPayloadBytes = 16 * 1024 * 1024;

/// @brief Fixed-size GPU metadata sent during daemon handshake.
using RpcGpuInfo = ::rj_vm_gpu_info_t;

/// @brief Handshake response payload (sent after RPC_HANDSHAKE).
struct RpcHandshakeResponse {
  uint32_t version;             ///< Protocol version (kRpcProtocolVersion).
  uint32_t gpu_id;              ///< KFD gpu_id for the simulated device.
  uint32_t topology_path_len;   ///< Length of the topology path string that follows.
  uint32_t drm_path_len;        ///< Length of the DRM sysfs path string that follows.
  uint32_t extra_gpu_infos;     ///< Additional RpcGpuInfo records after both paths.
  uint32_t strict_render_minor; ///< 1 for manifest selection; 0 for legacy routing.
  RpcGpuInfo gpu_info;          ///< First node-local GPU's metadata.
};

/// @brief Ioctl request payload (when opcode == RPC_IOCTL).
/// @details Followed by `args_bytes` of raw ioctl arg data. For ioctls with
/// embedded pointers, the pointed-to arrays are inlined after the args.
struct RpcIoctlRequest {
  uint32_t ioctl_cmd;  ///< AMDKFD_IOC_* ioctl number.
  uint32_t args_bytes; ///< Size in bytes of the ioctl args (and any inlined arrays) that follow.
};

/// @brief mmap request payload (when opcode == RPC_MMAP).
struct RpcMmapRequest {
  uint64_t addr;   ///< Requested address (may be MAP_FIXED).
  uint64_t length; ///< Length in bytes to map.
  int32_t prot;    ///< Memory protection flags (PROT_READ, PROT_WRITE, etc.).
  int32_t flags;   ///< Mapping flags (MAP_SHARED, MAP_FIXED, etc.).
  int64_t offset;  ///< KFD mmap offset encoding (type + gpu_id + handle).
};

/// @brief mmap response payload (when opcode == RPC_MMAP).
struct RpcMmapResponse {
  uint64_t mapped_addr; ///< Address the daemon mapped at (informational).
  // Zero means no check. Otherwise the index is one-based. A published
  // backing can require a check before acceptance without permitting a copy.
  static constexpr uint64_t kCheckOnly = uint64_t{1} << 63;
  uint64_t first_new_page = 0;
};

/// @brief munmap request payload.
struct RpcMunmapRequest {
  uint64_t addr;   ///< Address of the mapping to unmap.
  uint64_t length; ///< Length in bytes to unmap.
};

/// @brief Retire daemon policy for client host VMA bytes changed by a syscall.
/// @details Successful destructive MAP_FIXED, munmap, and mremap operations
/// report ranges that may carry daemon policy; KFD mappings and USERPTR
/// promotion also report their replaced bytes. The daemon clears per-GPU SVM
/// access, host-backed tombstones, and stale USERPTR VMA spans, preserving the
/// promoted USERPTR handle when requested. The client orders the syscall and
/// this notification with SVM and USERPTR ioctls under its RPC lock; the host
/// mapping lock covers only the syscall. Both peers must implement this
/// notification so the daemon cannot retain policy for reused host VAs.
struct RpcHostVmaReplacedRequest {
  uint64_t addr;
  uint64_t length;
  // USERPTR promotion replaces its source VMA with this allocation's shared
  // view. Keep only that handle's lifetime tracking while clearing old policy.
  uint64_t preserve_userptr_handle;
};

enum RpcGemVaOperation : uint32_t {
  RPC_GEM_VA_PREFLIGHT,
  RPC_GEM_VA_MAP,
  RPC_GEM_VA_UNMAP,
  RPC_GEM_VA_REPLACE,
};

/// @brief One GEM page-table operation for the process owning the connection.
/// @details MAP and REPLACE carry the backing descriptor in SCM_RIGHTS. REPLACE
/// installs the new backing before retiring overlapping mappings of the same
/// DRM file. The daemon keeps its own mapping alive until UNMAP or client close;
/// offsets refer to that backing, never to a client virtual address.
struct RpcGemVaRequest {
  uint32_t operation;
  uint32_t alloc_flags;
  uint64_t drm_file_id;
  uint64_t va_address;
  uint64_t map_size;
  uint64_t offset_in_bo;
};

struct RpcQueryMtypeRequest {
  uint64_t va_address;
};

static_assert(sizeof(RpcHeader) == 16);
static_assert(sizeof(RpcGpuInfo) == 328);
static_assert(sizeof(RpcHandshakeResponse) == 352);
static_assert(sizeof(RpcIoctlRequest) == 8);
static_assert(sizeof(RpcMmapRequest) == 32);
static_assert(sizeof(RpcMmapResponse) == 16);
static_assert(sizeof(RpcMunmapRequest) == 16);
static_assert(sizeof(RpcHostVmaReplacedRequest) == 24);
static_assert(sizeof(RpcGemVaRequest) == 40);
static_assert(sizeof(RpcQueryMtypeRequest) == 8);

/// @brief Send a message with optional ancillary file descriptors.
/// @param sock Connected Unix domain socket fd.
/// @param data Pointer to the message data to send.
/// @param data_len Size of the message data in bytes.
/// @param fds Array of file descriptors to pass via SCM_RIGHTS (may be nullptr).
/// @param num_fds Number of file descriptors in the fds array.
/// @retval >0 Number of bytes sent.
/// @retval -1 Send failed; errno is set by sendmsg(2).
inline constexpr size_t kRpcMaxFds = 4;

inline ssize_t rpc_send_msg(int sock, const void *data, size_t data_len, const int *fds = nullptr,
                            size_t num_fds = 0) {
  if (num_fds > kRpcMaxFds) {
    errno = EINVAL;
    return -1;
  }
  iovec iov{const_cast<void *>(data), data_len};
  msghdr msg{};
  msg.msg_iov = &iov;
  msg.msg_iovlen = 1;

  union {
    cmsghdr align;
    char buf[CMSG_SPACE(sizeof(int) * kRpcMaxFds)];
  } cmsg_buf{};

  if (fds && num_fds > 0) {
    msg.msg_control = cmsg_buf.buf;
    msg.msg_controllen = CMSG_SPACE(num_fds * sizeof(int));
    auto *cmsg = CMSG_FIRSTHDR(&msg);
    cmsg->cmsg_level = SOL_SOCKET;
    cmsg->cmsg_type = SCM_RIGHTS;
    cmsg->cmsg_len = CMSG_LEN(num_fds * sizeof(int));
    std::memcpy(CMSG_DATA(cmsg), fds, num_fds * sizeof(int));
  }

  return sendmsg(sock, &msg, MSG_NOSIGNAL);
}

/// @brief Receive a message with optional ancillary file descriptors.
/// @param sock Connected Unix domain socket fd.
/// @param data Buffer to receive the message data into.
/// @param data_len Size of the receive buffer in bytes.
/// @param[out] fds Buffer for received file descriptors (may be nullptr).
/// @param[in,out] num_fds On input: capacity of the fds buffer. On output:
/// number of file descriptors actually received.
/// @retval >0 Number of bytes received.
/// @retval 0 Peer closed the connection.
/// @retval -1 Receive failed; errno is set by recvmsg(2).
inline ssize_t rpc_recv_msg(int sock, void *data, size_t data_len, int *fds = nullptr,
                            size_t *num_fds = nullptr) {
  iovec iov{data, data_len};
  msghdr msg{};
  msg.msg_iov = &iov;
  msg.msg_iovlen = 1;

  union {
    cmsghdr align;
    char buf[CMSG_SPACE(sizeof(int) * kRpcMaxFds)];
  } cmsg_buf{};

  if (fds && num_fds && *num_fds > 0) {
    msg.msg_control = cmsg_buf.buf;
    msg.msg_controllen = sizeof(cmsg_buf.buf);
  }

  ssize_t bytes_received = recvmsg(sock, &msg, MSG_CMSG_CLOEXEC | MSG_WAITALL);
  if (bytes_received <= 0) {
    if (num_fds) {
      *num_fds = 0;
    }
    return bytes_received;
  }

  size_t fd_count = 0;
  if (fds && num_fds) {
    size_t capacity = *num_fds;
    for (auto *cmsg = CMSG_FIRSTHDR(&msg); cmsg; cmsg = CMSG_NXTHDR(&msg, cmsg)) {
      if (cmsg->cmsg_level == SOL_SOCKET && cmsg->cmsg_type == SCM_RIGHTS) {
        size_t ancillary_bytes = cmsg->cmsg_len - CMSG_LEN(0);
        size_t count = ancillary_bytes / sizeof(int);
        auto *received = reinterpret_cast<int *>(CMSG_DATA(cmsg));
        for (size_t i = 0; i < count; ++i) {
          if (fd_count < capacity) {
            fds[fd_count] = received[i];
          } else {
            ::close(received[i]);
          }
          ++fd_count;
        }
      }
    }
    *num_fds = std::min(fd_count, capacity);
  }

  return bytes_received;
}

/// @brief Read exactly `total_bytes` bytes from a socket, handling partial reads.
/// @param sock Connected Unix domain socket fd.
/// @param buffer Buffer to read into.
/// @param total_bytes Number of bytes to read.
/// @retval true All bytes were read successfully.
/// @retval false Incomplete frame (EPROTO) or a recvmsg(2) error (errno is preserved).
/// @note Deliberately reports no byte count, unlike rpc_send_exact(). A sender
/// needs the zero-versus-partial distinction because a frame that never started
/// leaves the stream aligned; a receiver does not, because by the time a reply
/// is read the request is already on the wire, so any failure -- including one
/// at zero bytes -- leaves the peer's answer, or the tail of it, unclaimed and
/// the stream unparseable. Every failure here is terminal.
inline bool rpc_recv_exact(int sock, void *buffer, size_t total_bytes) {
  auto *cursor = static_cast<uint8_t *>(buffer);
  size_t remaining = total_bytes;
  while (remaining > 0) {
    iovec iov{cursor, remaining};
    msghdr msg{};
    msg.msg_iov = &iov;
    msg.msg_iovlen = 1;
    ssize_t bytes_read = recvmsg(sock, &msg, 0);
    if (bytes_read < 0 && errno == EINTR) {
      continue;
    }
    if (bytes_read <= 0) {
      if (bytes_read == 0) {
        errno = EPROTO;
      }
      return false;
    }
    cursor += bytes_read;
    remaining -= static_cast<size_t>(bytes_read);
  }
  return true;
}

/// @brief Send exactly `total_bytes` bytes to a socket, handling partial writes.
/// @param sock Connected Unix domain socket fd.
/// @param buffer Buffer to send from.
/// @param total_bytes Number of bytes to send.
/// @param[out] bytes_sent_out Optional; on return holds the number of bytes
/// actually handed to the socket, which on failure is how much of the frame the
/// peer will see. A caller that has to decide whether the stream is still
/// parseable needs this: a failure at zero bytes puts nothing on the wire, any
/// other failure leaves the peer parsing a truncated frame.
/// @retval true All bytes were sent successfully.
/// @retval false Connection closed or sendmsg(2) returned an error (errno is set).
/// @note Uses the same syscall as descriptor-bearing frames so a transport that
/// permits SCM_RIGHTS traffic does not also require send(2) or sendto(2).
inline bool rpc_send_exact(int sock, const void *buffer, size_t total_bytes,
                           size_t *bytes_sent_out = nullptr) {
  auto *cursor = static_cast<const uint8_t *>(buffer);
  size_t remaining = total_bytes;
  auto report = [&](bool complete) {
    if (bytes_sent_out) {
      *bytes_sent_out = total_bytes - remaining;
    }
    return complete;
  };
  while (remaining > 0) {
    ssize_t bytes_sent = rpc_send_msg(sock, cursor, remaining);
    if (bytes_sent < 0 && errno == EINTR) {
      continue;
    }
    if (bytes_sent <= 0) {
      return report(false);
    }
    cursor += bytes_sent;
    remaining -= static_cast<size_t>(bytes_sent);
  }
  return report(true);
}

/// @brief Per-user runtime directory for rocjitsu state files.
/// @details Checks $ROCJITSU_RUNTIME_DIR first (used by test infrastructure
/// for per-process isolation), then $XDG_RUNTIME_DIR/rocjitsu, falling back
/// to /tmp/rocjitsu-<uid>. An env var that is SET BUT EMPTY is treated as unset:
/// returning "" would root every derived path (socket, config, per-PID dirs) at
/// the filesystem root and make the reapers iterate/delete from "/" or CWD, so we
/// never return an empty string.
inline std::string rpc_default_runtime_dir(std::optional<std::string_view> rocjitsu_runtime_dir,
                                           std::optional<std::string_view> xdg_runtime_dir) {
  if (rocjitsu_runtime_dir && !rocjitsu_runtime_dir->empty()) {
    return std::string(*rocjitsu_runtime_dir);
  }
  if (xdg_runtime_dir && !xdg_runtime_dir->empty()) {
    return std::string(*xdg_runtime_dir) + "/rocjitsu";
  }
  return "/tmp/rocjitsu-" + std::to_string(getuid());
}

inline std::optional<std::string_view> rpc_environment_value(const char *name) {
  const char *value = getenv(name);
  return value == nullptr ? std::nullopt : std::optional<std::string_view>(value);
}

inline std::string rpc_default_runtime_dir() {
  return rpc_default_runtime_dir(rpc_environment_value("ROCJITSU_RUNTIME_DIR"),
                                 rpc_environment_value("XDG_RUNTIME_DIR"));
}

/// @brief Default daemon socket path for the current user.
inline std::string rpc_default_socket_path() { return rpc_default_runtime_dir() + "/daemon.sock"; }

/// @brief Path to the config file written by the CLI for interposer discovery.
inline std::string rpc_default_config_file_path() {
  return rpc_default_runtime_dir() + "/config_path";
}

/// @brief Environment variable carrying the resolved runtime directory.
/// @details The CLI exports this before execvp, so every descendant process
/// (direct children and grandchildren spawned through wrappers like ctest)
/// inherits the exact directory holding config_path/daemon.sock without
/// re-deriving it from its own PID. For attach launches, this names the
/// validated daemon runtime directory instead of a new per-PID directory.
inline constexpr char kRpcInvocationDirEnv[] = "ROCJITSU_INVOCATION_DIR";

/// @brief Environment variable requiring the selected daemon socket.
/// @details The CLI writes this for every application launch. Attach mode writes
/// 1 so a client whose selected daemon disappears before its first KFD open fails
/// instead of falling back to another backend. Local and daemon-created launches
/// write 0 so an inherited attach requirement cannot survive into a nested
/// independent simulation.
inline constexpr char kRpcRequireSelectedDaemonEnv[] = "ROCJITSU_REQUIRE_SELECTED_DAEMON";

/// @brief Environment variable carrying the PID of the daemon the CLI forked.
/// @details Exported beside kRpcInvocationDirEnv, and for the same reason: the
/// CLI knows this PID because it forked the process, then execs the workload
/// over itself, so nothing survives the exec that is not in the environment.
///
/// It exists to name which process a client may authorize to reach into its
/// address space. SO_PEERCRED alone answers "who is on the other end of this
/// socket", which is not the same question: the socket path is well known, so
/// any process of the same user can be listening on it. Only the launcher knows
/// which PID it started, and only a peer matching it is the daemon this client
/// was meant to be served by.
///
/// Absent in attach mode, where no launcher established a daemon and there is
/// therefore nothing to compare a peer against.
inline constexpr char kRpcDaemonPidEnv[] = "ROCJITSU_DAEMON_PID";

/// @brief Per-invocation runtime directory scoped by PID.
/// @details The CLI creates <runtime_dir>/invocations/<pid>/ before execvp and
/// exports its path via $ROCJITSU_INVOCATION_DIR so the interposer locates the
/// correct config/socket without depending on the process-tree shape. All
/// descendants inherit the same directory through the environment.
inline std::string rpc_invocation_runtime_root() {
  return rpc_default_runtime_dir() + "/invocations";
}

inline std::string rpc_invocation_runtime_dir(pid_t pid) {
  return rpc_invocation_runtime_root() + "/" + std::to_string(pid);
}

/// @brief Per-invocation daemon socket path scoped by PID.
inline std::string rpc_invocation_socket_path(pid_t pid) {
  return rpc_invocation_runtime_dir(pid) + "/daemon.sock";
}

/// @brief Per-invocation config-path handoff file scoped by PID.
inline std::string rpc_invocation_config_file_path(pid_t pid) {
  return rpc_invocation_runtime_dir(pid) + "/config_path";
}

} // namespace rocjitsu

#endif // ROCJITSU_KMD_LINUX_RPC_H_
