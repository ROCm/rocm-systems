// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#include "rocjitsu/daemon/rj_daemon.h"

#include "rocjitsu/kmd/linux/host_mapping_lock.h"
#include "rocjitsu/kmd/linux/kfd_ioctl_utils.h"
#include "rocjitsu/kmd/linux/memory_backing.h"
#include "rocjitsu/kmd/linux/rpc.h"
#include "rocjitsu/kmd/linux/simulated_kfd.h"
#include "rocjitsu/vm/peer_memory_fabric.h"
#include "rocjitsu/vm/rj_vm.h"
#include "rocjitsu/vm/rj_vm_impl.h"
#include "rocjitsu/vm/soc.h"
#include "util/log.h"
#include "util/unique_handle.h"

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <format>
#include <iterator>
#include <limits>
#include <memory>
#include <mutex>
#include <new>
#include <optional>
#include <stop_token>
#include <string>
#include <sys/mman.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/syscall.h>
#include <sys/un.h>
#include <thread>
#include <unistd.h>
#include <utility>
#include <vector>

struct rj_daemon_t {
  std::atomic<rj_daemon_status_t> status{RJ_DAEMON_STATUS_STARTING};
  std::atomic<bool> stop_requested{false};
  rj_vm_t *vm = nullptr;
  bool trace_fabric_effects = false;
  int listen_fd = -1;
  std::string socket_path;
  dev_t socket_device = 0;
  ino_t socket_inode = 0;
  std::mutex clients_mutex;
  std::vector<int> client_fds;
  std::jthread engine_thread;
  std::jthread accept_thread;
};

namespace {

using namespace rocjitsu;

bool checked_product(size_t lhs, size_t rhs, size_t *product) {
  if (lhs != 0 && rhs > std::numeric_limits<size_t>::max() / lhs) {
    return false;
  }
  *product = lhs * rhs;
  return true;
}

bool validate_ioctl_payload(uint32_t command, const void *buffer, size_t buffer_size) {
  size_t argument_size = 0;
  if (buffer_size < ioctl_arg_size(command)) {
    return false;
  }
  if (!validate_ioctl_arg_size(command, buffer, argument_size) || buffer_size < argument_size) {
    return false;
  }

  size_t inline_size = 0;
  switch (canonical_ioctl_request(command)) {
  case AMDKFD_IOC_SET_CU_MASK: {
    const kfd_ioctl_set_cu_mask_args *args =
        static_cast<const kfd_ioctl_set_cu_mask_args *>(buffer);
    if (args->num_cu_mask == 0 || args->num_cu_mask % 32 != 0 || args->cu_mask_ptr == 0) {
      return false;
    }
    inline_size = (std::min(args->num_cu_mask, 1024u) / 32) * sizeof(uint32_t);
    break;
  }
  case AMDKFD_IOC_WAIT_EVENTS: {
    const auto *args = static_cast<const kfd_ioctl_wait_events_args *>(buffer);
    if (!checked_product(args->num_events, sizeof(kfd_event_data), &inline_size)) {
      return false;
    }
    break;
  }
  case AMDKFD_IOC_MAP_MEMORY_TO_GPU:
  case AMDKFD_IOC_UNMAP_MEMORY_FROM_GPU: {
    const auto *args = static_cast<const kfd_ioctl_map_memory_to_gpu_args *>(buffer);
    if (!checked_product(args->n_devices, sizeof(uint32_t), &inline_size)) {
      return false;
    }
    break;
  }
  case AMDKFD_IOC_GET_PROCESS_APERTURES_NEW: {
    const auto *args = static_cast<const kfd_ioctl_get_process_apertures_new_args *>(buffer);
    if (!checked_product(args->num_of_nodes, sizeof(kfd_process_device_apertures), &inline_size)) {
      return false;
    }
    break;
  }
  case AMDKFD_IOC_DBG_TRAP: {
    // Every op the client reserves an inline tail for has to appear here, or
    // the exact-length test below rejects a well-formed request and the
    // connection is dropped. Keep this in step with the tail sizes
    // RemoteDriver::send_ioctl() computes and the pointers
    // reconstruct_embedded_pointers() repoints (rj_vm.cpp) -- all three must
    // agree on the same set of ops.
    const auto *args = static_cast<const kfd_ioctl_dbg_trap_args *>(buffer);
    switch (args->op) {
    case KFD_IOC_DBG_TRAP_ENABLE:
      inline_size =
          std::min(static_cast<size_t>(args->enable.rinfo_size), sizeof(kfd_runtime_info));
      break;
    case KFD_IOC_DBG_TRAP_GET_DEVICE_SNAPSHOT:
      if (!checked_product(args->device_snapshot.num_devices, args->device_snapshot.entry_size,
                           &inline_size)) {
        return false;
      }
      break;
    case KFD_IOC_DBG_TRAP_GET_QUEUE_SNAPSHOT:
      if (!checked_product(args->queue_snapshot.num_queues, args->queue_snapshot.entry_size,
                           &inline_size)) {
        return false;
      }
      break;
    case KFD_IOC_DBG_TRAP_QUERY_EXCEPTION_INFO:
      inline_size = args->query_exception_info.info_size;
      break;
    case KFD_IOC_DBG_TRAP_SUSPEND_QUEUES:
      if (!checked_product(args->suspend_queues.num_queues, sizeof(uint32_t), &inline_size)) {
        return false;
      }
      break;
    case KFD_IOC_DBG_TRAP_RESUME_QUEUES:
      if (!checked_product(args->resume_queues.num_queues, sizeof(uint32_t), &inline_size)) {
        return false;
      }
      break;
    default:
      break;
    }
    break;
  }
  default:
    break;
  }

  return inline_size <= buffer_size - argument_size && argument_size + inline_size == buffer_size;
}

bool send_with_fd_exact(int socket, const void *data, size_t size, const util::UniqueHandle &fd) {
  const int raw_fd = fd.get();
  ssize_t sent = 0;
  do {
    sent = rpc_send_msg(socket, data, size, &raw_fd, 1);
  } while (sent < 0 && errno == EINTR);
  if (sent <= 0) {
    return false;
  }
  auto bytes_sent = static_cast<size_t>(sent);
  return bytes_sent == size ||
         rpc_send_exact(socket, static_cast<const uint8_t *>(data) + bytes_sent, size - bytes_sent);
}

/// @brief The SCM_RIGHTS descriptors a client may attach to one request.
///
/// @details DBG_TRAP ENABLE sends three: the debugger's notifier, and the
/// authorization the daemon needs to reach the debuggee's address space --
/// /proc/<pid>/mem, plus the /proc/<pid> directory that pins the identity that
/// fd belongs to. GEM_VA MAP and DMA-BUF requests send their backing in the
/// first slot instead.
/// Ownership is RAII, so descriptors the VM declines to adopt are released
/// with the request rather than leaked for the life of the connection.
struct ReceivedFds {
  util::UniqueHandle notifier;
  util::UniqueHandle target_mem;
  util::UniqueHandle target_proc;
};

bool receive_header_with_fds(int socket, RpcHeader *header, ReceivedFds *fds) {
  int received_fds[3] = {-1, -1, -1};
  size_t received_fd_count;
  ssize_t header_bytes = 0;
  do {
    received_fd_count = std::size(received_fds);
    header_bytes = rpc_recv_msg(socket, header, sizeof(*header), received_fds, &received_fd_count);
  } while (header_bytes < 0 && errno == EINTR);
  if (received_fd_count > 0) {
    fds->notifier.reset(received_fds[0]);
  }
  if (received_fd_count > 1) {
    fds->target_mem.reset(received_fds[1]);
  }
  if (received_fd_count > 2) {
    fds->target_proc.reset(received_fds[2]);
  }
  if (header_bytes <= 0) {
    return false;
  }
  const size_t bytes_received = static_cast<size_t>(header_bytes);
  return bytes_received == sizeof(*header) ||
         rpc_recv_exact(socket, reinterpret_cast<uint8_t *>(header) + bytes_received,
                        sizeof(*header) - bytes_received);
}

rj_client_pid_t peer_pid_for_socket(int fd) {
  struct ucred credentials {};
  socklen_t length = sizeof(credentials);
  if (getsockopt(fd, SOL_SOCKET, SO_PEERCRED, &credentials, &length) == 0 &&
      length == sizeof(credentials) && credentials.pid > 0) {
    return static_cast<rj_client_pid_t>(credentials.pid);
  }
  return 0;
}

void close_client(rj_daemon_t *daemon, int client_fd) {
  std::lock_guard lock(daemon->clients_mutex);
  auto position = std::ranges::find(daemon->client_fds, client_fd);
  if (position != daemon->client_fds.end()) {
    daemon->client_fds.erase(position);
  }
  ::close(client_fd);
}

void interrupt_transport(rj_daemon_t *daemon) {
  daemon->stop_requested.store(true, std::memory_order_release);
  if (daemon->listen_fd >= 0) {
    ::shutdown(daemon->listen_fd, SHUT_RDWR);
  }

  std::lock_guard lock(daemon->clients_mutex);
  for (int fd : daemon->client_fds) {
    ::shutdown(fd, SHUT_RDWR);
  }
}

void mark_error(rj_daemon_t *daemon) {
  auto state = daemon->status.load(std::memory_order_acquire);
  while (state != RJ_DAEMON_STATUS_STOPPING && state != RJ_DAEMON_STATUS_STOPPED &&
         state != RJ_DAEMON_STATUS_ERROR &&
         !daemon->status.compare_exchange_weak(state, RJ_DAEMON_STATUS_ERROR,
                                               std::memory_order_acq_rel)) {
  }
  daemon->status.notify_all();
  if (state == RJ_DAEMON_STATUS_STOPPING || state == RJ_DAEMON_STATUS_STOPPED) {
    return;
  }
  interrupt_transport(daemon);
  rj_vm_request_exit(daemon->vm, "daemon transport failure");
}

enum class RequestDisposition { Continue, Disconnect };

class ClientSession {
public:
  ClientSession(int client_fd, rj_daemon_t *daemon)
      : client_fd_(client_fd), daemon_(daemon), client_pid_(peer_pid_for_socket(client_fd)) {}

  ~ClientSession() { close_device(); }

  ClientSession(const ClientSession &) = delete;
  ClientSession &operator=(const ClientSession &) = delete;

  void run(std::stop_token stop) {
    while (!stop.stop_requested() && !daemon_->stop_requested.load(std::memory_order_acquire)) {
      RpcHeader header{};
      ReceivedFds input_fds;
      if (!receive_header_with_fds(client_fd_, &header, &input_fds)) {
        break;
      }

      if (header.reserved != 0 ||
          handle_request(header, input_fds) == RequestDisposition::Disconnect) {
        break;
      }
    }
    close_device();
  }

private:
  struct GemVaMapping {
    uint64_t drm_file_id;
    uint64_t va_address;
    uint64_t map_size;
    std::shared_ptr<void> backing;
  };

  RequestDisposition handle_request(const RpcHeader &header, ReceivedFds &input_fds) {
    if (delivery_) {
      const bool abort = header.opcode == RPC_ABORT_ALLOCATION;
      if ((!abort && header.opcode != RPC_ACCEPT_ALLOCATION) ||
          delivery_->id != header.request_id || header.payload_bytes != 0 || header.result != 0 ||
          input_fds.notifier || input_fds.target_mem || input_fds.target_proc) {
        return RequestDisposition::Disconnect;
      }
      auto *driver = daemon_->vm->vm->driver();
      RpcHeader reply = header;
      uint32_t flags = 0;
      if (delivery_->render_pages) {
        if (driver->finish_render_view(process_id_, delivery_->handle, delivery_->render_pages,
                                       abort) != 0) {
          return RequestDisposition::Disconnect;
        }
      } else if (delivery_->exported) {
        if (!abort) {
          reply.result = driver->accept_dmabuf_export(process_id_, delivery_->handle,
                                                      delivery_->exported.get(), flags);
          if (reply.result == 0) {
            reply.payload_bytes = sizeof(flags);
          }
        }
      } else if (driver->finish_allocation_delivery(process_id_, delivery_->handle, abort,
                                                    allocation_session_) != 0) {
        return RequestDisposition::Disconnect;
      }
      delivery_.reset();
      const bool sent = rpc_send_exact(client_fd_, &reply, sizeof(reply)) &&
                        (!reply.payload_bytes || rpc_send_exact(client_fd_, &flags, sizeof(flags)));
      return sent ? RequestDisposition::Continue : RequestDisposition::Disconnect;
    }
    switch (header.opcode) {
    case RPC_HANDSHAKE:
      return handle_handshake(header, input_fds);
    case RPC_CLOSE:
      return handle_close(header, input_fds);
    case RPC_MMAP:
      return handle_mmap(header, input_fds);
    case RPC_MUNMAP:
      return handle_munmap(header, input_fds);
    case RPC_HOST_VMA_REPLACED:
      return handle_host_vma_replaced(header, input_fds);
    case RPC_IOCTL:
      return handle_ioctl(header, input_fds);
    case RPC_GEM_VA:
      return handle_gem_va(header, input_fds);
    case RPC_QUERY_MTYPE:
    case RPC_CHECK_ALLOCATION:
      return handle_query(header, input_fds);
    default:
      return RequestDisposition::Disconnect;
    }
  }

  RequestDisposition handle_handshake(const RpcHeader &header, const ReceivedFds &input_fds) {
    if (process_id_ != 0 || header.payload_bytes != 0 || input_fds.notifier) {
      return RequestDisposition::Disconnect;
    }

    if (rj_vm_device_open(daemon_->vm, client_pid_, &process_id_) != ROCJITSU_STATUS_SUCCESS) {
      RpcHeader response{};
      response.opcode = header.opcode;
      response.request_id = header.request_id;
      response.result = -1;
      rpc_send_exact(client_fd_, &response, sizeof(response));
      return RequestDisposition::Disconnect;
    }

    RpcHandshakeResponse handshake{};
    handshake.version = kRpcProtocolVersion;
    handshake.strict_render_minor = daemon_->vm->vm->driver()->strict_render_minor() ? 1u : 0u;
    uint32_t gpu_count = 0;
    if (rj_vm_gpu_id(daemon_->vm, &handshake.gpu_id) != ROCJITSU_STATUS_SUCCESS ||
        rj_vm_gpu_count(daemon_->vm, &gpu_count) != ROCJITSU_STATUS_SUCCESS || gpu_count == 0 ||
        rj_vm_gpu_info(daemon_->vm, &handshake.gpu_info) != ROCJITSU_STATUS_SUCCESS) {
      return RequestDisposition::Disconnect;
    }
    std::vector<RpcGpuInfo> extra_infos(gpu_count - 1);
    for (uint32_t ordinal = 1; ordinal < gpu_count; ++ordinal) {
      if (rj_vm_gpu_info_at(daemon_->vm, ordinal, &extra_infos[ordinal - 1]) !=
          ROCJITSU_STATUS_SUCCESS) {
        return RequestDisposition::Disconnect;
      }
    }
    handshake.extra_gpu_infos = static_cast<uint32_t>(extra_infos.size());

    const char *topology = nullptr;
    const char *drm = nullptr;
    if (rj_vm_topology_path(daemon_->vm, &topology) != ROCJITSU_STATUS_SUCCESS ||
        rj_vm_drm_path(daemon_->vm, &drm) != ROCJITSU_STATUS_SUCCESS) {
      return RequestDisposition::Disconnect;
    }
    const size_t topology_length = topology ? std::strlen(topology) : 0;
    const size_t drm_length = drm ? std::strlen(drm) : 0;
    const uint64_t payload_bytes = sizeof(handshake) + topology_length + drm_length +
                                   uint64_t{extra_infos.size()} * sizeof(RpcGpuInfo);
    if (payload_bytes > kMaxPayloadBytes || payload_bytes > std::numeric_limits<uint32_t>::max()) {
      return RequestDisposition::Disconnect;
    }
    handshake.topology_path_len = static_cast<uint32_t>(topology_length);
    handshake.drm_path_len = static_cast<uint32_t>(drm_length);

    RpcHeader response{};
    response.opcode = header.opcode;
    response.request_id = header.request_id;
    response.payload_bytes = static_cast<uint32_t>(payload_bytes);
    const bool sent =
        rpc_send_exact(client_fd_, &response, sizeof(response)) &&
        rpc_send_exact(client_fd_, &handshake, sizeof(handshake)) &&
        (topology_length == 0 || rpc_send_exact(client_fd_, topology, topology_length)) &&
        (drm_length == 0 || rpc_send_exact(client_fd_, drm, drm_length)) &&
        (extra_infos.empty() ||
         rpc_send_exact(client_fd_, extra_infos.data(), extra_infos.size() * sizeof(RpcGpuInfo)));
    return sent ? RequestDisposition::Continue : RequestDisposition::Disconnect;
  }

  RequestDisposition handle_close(const RpcHeader &header, const ReceivedFds &input_fds) {
    if (process_id_ == 0 || header.payload_bytes != 0 || input_fds.notifier) {
      return RequestDisposition::Disconnect;
    }

    const int close_result = close_device();
    RpcHeader response{};
    response.opcode = header.opcode;
    response.request_id = header.request_id;
    response.result = close_result;
    rpc_send_exact(client_fd_, &response, sizeof(response));
    return RequestDisposition::Disconnect;
  }

  RequestDisposition handle_mmap(const RpcHeader &header, const ReceivedFds &input_fds) {
    if (process_id_ == 0 || header.payload_bytes != sizeof(RpcMmapRequest) || input_fds.notifier) {
      return RequestDisposition::Disconnect;
    }
    RpcMmapRequest request{};
    if (!rpc_recv_exact(client_fd_, &request, sizeof(request))) {
      return RequestDisposition::Disconnect;
    }

    rj_vm_map_t map{};
    map.addr = request.addr;
    map.length = request.length;
    map.prot = static_cast<uint32_t>(request.prot);
    map.flags = static_cast<uint32_t>(request.flags);
    map.offset = request.offset;
    if (rj_vm_device_map_as(daemon_->vm, process_id_, &map) != ROCJITSU_STATUS_SUCCESS) {
      return RequestDisposition::Disconnect;
    }

    RpcHeader response{};
    response.opcode = header.opcode;
    response.request_id = header.request_id;
    response.result = reinterpret_cast<void *>(map.mapped_addr) == MAP_FAILED ? -map.map_errno : 0;
    response.payload_bytes = sizeof(RpcMmapResponse);
    RpcMmapResponse map_response{.mapped_addr = map.mapped_addr};
    rj_handle_t backing_fd = -1;
    if (response.result == 0 && rj_vm_dup_shared_mem_as(daemon_->vm, process_id_, request.offset,
                                                        &backing_fd) != ROCJITSU_STATUS_SUCCESS) {
      return RequestDisposition::Disconnect;
    }
    util::UniqueHandle backing_memory(backing_fd);
    const auto offset = static_cast<uint64_t>(request.offset);
    if (response.result == 0 && (offset >> 62) == 0) {
      const uint64_t handle = offset >> 12;
      const uint64_t pages = request.length ? (request.length - 1) / ::getpagesize() + 1 : 0;
      const int initial = daemon_->vm->vm->driver()->begin_render_view(
          process_id_, handle, pages, (request.flags & MAP_FIXED) ? request.addr : 0,
          map_response.first_new_page, allocation_session_);
      if (initial < 0) {
        response.result = initial;
        backing_memory = {};
      } else if (initial > 0) {
        if (initial == static_cast<int>(RenderOffer::Check)) {
          map_response.first_new_page |= RpcMmapResponse::kCheckOnly;
        }
        delivery_.emplace(header.request_id, handle);
        delivery_->render_pages = pages;
      }
    }
    uint8_t response_buffer[sizeof(response) + sizeof(map_response)];
    std::memcpy(response_buffer, &response, sizeof(response));
    std::memcpy(response_buffer + sizeof(response), &map_response, sizeof(map_response));
    const bool sent = backing_memory
                          ? send_with_fd_exact(client_fd_, response_buffer, sizeof(response_buffer),
                                               backing_memory)
                          : rpc_send_exact(client_fd_, response_buffer, sizeof(response_buffer));
    return sent ? RequestDisposition::Continue : RequestDisposition::Disconnect;
  }

  RequestDisposition handle_munmap(const RpcHeader &header, const ReceivedFds &input_fds) {
    if (process_id_ == 0 || header.payload_bytes != sizeof(RpcMunmapRequest) ||
        input_fds.notifier) {
      return RequestDisposition::Disconnect;
    }
    RpcMunmapRequest request{};
    if (!rpc_recv_exact(client_fd_, &request, sizeof(request))) {
      return RequestDisposition::Disconnect;
    }
    // RPC_MMAP installs independent views in the two processes. A client VA
    // cannot identify a daemon mapping. Let the interposer unmap its local
    // view and report the host VMA change for any affected SVM policy.
    RpcHeader response{};
    response.opcode = header.opcode;
    response.request_id = header.request_id;
    const long page = sysconf(_SC_PAGESIZE);
    const bool valid_range = page > 0 && request.addr % static_cast<uint64_t>(page) == 0 &&
                             request.length != 0 &&
                             request.length <= (UINT64_MAX - request.addr) / page * page;
    response.result = valid_range ? -ENOENT : -EINVAL;
    return rpc_send_exact(client_fd_, &response, sizeof(response)) ? RequestDisposition::Continue
                                                                   : RequestDisposition::Disconnect;
  }

  RequestDisposition handle_host_vma_replaced(const RpcHeader &header,
                                              const ReceivedFds &input_fds) {
    if (process_id_ == 0 || header.payload_bytes != sizeof(RpcHostVmaReplacedRequest) ||
        input_fds.notifier) {
      return RequestDisposition::Disconnect;
    }
    RpcHostVmaReplacedRequest request{};
    if (!rpc_recv_exact(client_fd_, &request, sizeof(request))) {
      return RequestDisposition::Disconnect;
    }
    auto *driver = daemon_->vm->vm->driver();
    RpcHeader response{};
    response.opcode = header.opcode;
    response.request_id = header.request_id;
    response.result = driver
                          ? driver->clear_host_svm_policy(process_id_, request.addr, request.length,
                                                          request.preserve_userptr_handle)
                          : -ENODEV;
    return rpc_send_exact(client_fd_, &response, sizeof(response)) ? RequestDisposition::Continue
                                                                   : RequestDisposition::Disconnect;
  }

  RequestDisposition handle_gem_va(const RpcHeader &header, ReceivedFds &input_fds) {
    if (process_id_ == 0 || header.payload_bytes != sizeof(RpcGemVaRequest) ||
        input_fds.target_mem || input_fds.target_proc) {
      return RequestDisposition::Disconnect;
    }
    RpcGemVaRequest request{};
    if (!rpc_recv_exact(client_fd_, &request, sizeof(request))) {
      return RequestDisposition::Disconnect;
    }
    const bool mapping =
        request.operation == RPC_GEM_VA_MAP || request.operation == RPC_GEM_VA_REPLACE;
    if ((mapping && !input_fds.notifier) || (!mapping && input_fds.notifier) ||
        request.operation > RPC_GEM_VA_REPLACE || request.drm_file_id == 0 ||
        request.map_size == 0 || request.map_size > SIZE_MAX ||
        request.va_address > UINT64_MAX - request.map_size || request.offset_in_bo > INT64_MAX ||
        (request.va_address | request.map_size | request.offset_in_bo) & 4095) {
      return RequestDisposition::Disconnect;
    }

    RpcHeader response{};
    response.opcode = header.opcode;
    response.request_id = header.request_id;
    auto *driver = daemon_->vm->vm->driver();
    if (!driver) {
      response.result = -ENODEV;
    } else if (request.operation == RPC_GEM_VA_PREFLIGHT) {
      auto transaction = driver->begin_gem_va_transaction(process_id_);
      response.result = transaction ? transaction->preflight_map(
                                          request.va_address, request.map_size, request.drm_file_id)
                                    : -ENODEV;
    } else if (mapping) {
      struct stat backing_info {};
      if (stat_memory_backing(input_fds.notifier.get(), &backing_info) != 0 ||
          !S_ISREG(backing_info.st_mode) || backing_info.st_size < 0 ||
          request.offset_in_bo > static_cast<uint64_t>(backing_info.st_size) ||
          request.map_size > static_cast<uint64_t>(backing_info.st_size) - request.offset_in_bo) {
        response.result = -EINVAL;
      } else {
        const uint64_t end = request.va_address + request.map_size;
        const bool replace = request.operation == RPC_GEM_VA_REPLACE;
        const bool forbidden_overlap =
            std::ranges::any_of(gem_va_mappings_, [&](const GemVaMapping &entry) {
              return entry.va_address < end &&
                     request.va_address < entry.va_address + entry.map_size &&
                     (!replace || entry.drm_file_id != request.drm_file_id);
            });
        if (forbidden_overlap) {
          response.result = -EINVAL;
        } else if (const int error = authorize_gem_token(input_fds.notifier.get())) {
          response.result = -error;
        } else {
          // Build the post-replacement intervals before touching PTEs. A
          // failed backing mmap or page-table admission leaves both old
          // intervals and translations live.
          std::vector<GemVaMapping> updated;
          updated.reserve(gem_va_mappings_.size() * 2 + 1);
          for (const auto &entry : gem_va_mappings_) {
            const uint64_t old_end = entry.va_address + entry.map_size;
            if (!replace || entry.va_address >= end || request.va_address >= old_end) {
              updated.push_back(entry);
              continue;
            }
            if (entry.va_address < request.va_address) {
              updated.push_back({entry.drm_file_id, entry.va_address,
                                 request.va_address - entry.va_address, entry.backing});
            }
            if (end < old_end) {
              updated.push_back({entry.drm_file_id, end, old_end - end, entry.backing});
            }
          }
          auto mapping_lock = host_mapping_lock().lock_exclusive();
          void *host =
              map_gem_backing(nullptr, request.map_size, PROT_READ | PROT_WRITE, MAP_SHARED,
                              input_fds.notifier.get(), static_cast<off_t>(request.offset_in_bo));
          mapping_lock.unlock();
          if (host == MAP_FAILED) {
            response.result = -errno;
          } else {
            std::shared_ptr<void> backing(host, [size = request.map_size](void *ptr) {
              auto lock = host_mapping_lock().lock_exclusive();
              ::syscall(SYS_munmap, ptr, size);
            });
            auto transaction = driver->begin_gem_va_transaction(process_id_);
            response.result =
                transaction
                    ? transaction->map_backing(request.va_address, backing, request.map_size,
                                               request.alloc_flags, request.drm_file_id)
                    : -ENODEV;
            if (response.result == 0) {
              updated.push_back(
                  {request.drm_file_id, request.va_address, request.map_size, std::move(backing)});
              gem_va_mappings_.swap(updated);
              for (const auto &old : updated) {
                if (std::ranges::none_of(gem_va_mappings_, [&](const GemVaMapping &current) {
                      return current.backing.get() == old.backing.get();
                    })) {
                  transaction->release_backing(old.backing.get());
                }
              }
            }
          }
        }
      }
    } else {
      gem_va_mappings_.reserve(gem_va_mappings_.size() + 1);
      const auto end = request.va_address + request.map_size;
      auto entry = std::ranges::find_if(gem_va_mappings_, [&](const GemVaMapping &item) {
        return item.drm_file_id == request.drm_file_id && item.va_address <= request.va_address &&
               end <= item.va_address + item.map_size;
      });
      if (entry == gem_va_mappings_.end()) {
        response.result = -ENOENT;
      } else {
        auto transaction = driver->begin_gem_va_transaction(process_id_);
        const bool removed = transaction && transaction->unmap(request.va_address, request.map_size,
                                                               request.drm_file_id);
        if (!removed) {
          response.result = -EINVAL;
        } else {
          const GemVaMapping old = *entry;
          const uint64_t old_end = old.va_address + old.map_size;
          if (old.va_address == request.va_address && old_end == end) {
            gem_va_mappings_.erase(entry);
          } else if (old.va_address == request.va_address) {
            entry->va_address = end;
            entry->map_size = old_end - end;
          } else {
            entry->map_size = request.va_address - old.va_address;
            if (end < old_end) {
              gem_va_mappings_.push_back({old.drm_file_id, end, old_end - end, old.backing});
            }
          }
          if (std::ranges::none_of(gem_va_mappings_, [&](const GemVaMapping &item) {
                return item.backing.get() == old.backing.get();
              })) {
            transaction->release_backing(old.backing.get());
          }
        }
      }
    }
    return rpc_send_exact(client_fd_, &response, sizeof(response)) ? RequestDisposition::Continue
                                                                   : RequestDisposition::Disconnect;
  }

  uint64_t allocation_size(uint64_t handle, bool pending) const {
    auto proc = daemon_->vm->vm->driver()->find_process(process_id_);
    if (!proc) {
      return 0;
    }
    std::lock_guard lock(proc->alloc_mutex_);
    const auto it = proc->allocations_.find(handle);
    if (it == proc->allocations_.end() || it->second.pending_delivery != pending) {
      return 0;
    }
    return it->second.size;
  }

  RequestDisposition handle_query(const RpcHeader &header, const ReceivedFds &input_fds) {
    if (process_id_ == 0 || header.payload_bytes != sizeof(RpcQueryMtypeRequest) ||
        input_fds.notifier || input_fds.target_mem || input_fds.target_proc) {
      return RequestDisposition::Disconnect;
    }
    uint64_t key = 0;
    static_assert(sizeof(key) == sizeof(RpcQueryMtypeRequest));
    if (!rpc_recv_exact(client_fd_, &key, sizeof(key))) {
      return RequestDisposition::Disconnect;
    }
    RpcHeader response{};
    response.opcode = header.opcode;
    response.request_id = header.request_id;
    if (header.opcode == RPC_CHECK_ALLOCATION) {
      response.result = allocation_size(key, false) != 0;
    } else {
      const auto access = daemon_->vm->soc->gpu_vm().snapshot_vmid(process_id_);
      const auto mtype = access ? access->query_mtype(key) : std::nullopt;
      response.result = mtype ? static_cast<int>(*mtype) : -ENOENT;
    }
    return rpc_send_exact(client_fd_, &response, sizeof(response)) ? RequestDisposition::Continue
                                                                   : RequestDisposition::Disconnect;
  }

  RequestDisposition handle_ioctl(const RpcHeader &header, ReceivedFds &input_fds) {
    if (process_id_ == 0 || header.payload_bytes > kMaxPayloadBytes ||
        header.payload_bytes < sizeof(RpcIoctlRequest)) {
      return RequestDisposition::Disconnect;
    }
    std::vector<uint8_t> payload(header.payload_bytes);
    if (!rpc_recv_exact(client_fd_, payload.data(), payload.size())) {
      return RequestDisposition::Disconnect;
    }
    auto *request = reinterpret_cast<RpcIoctlRequest *>(payload.data());
    const size_t available_arguments = payload.size() - sizeof(RpcIoctlRequest);
    void *arguments = payload.data() + sizeof(RpcIoctlRequest);
    if (request->args_bytes != available_arguments ||
        !validate_ioctl_payload(request->ioctl_cmd, arguments, request->args_bytes)) {
      return RequestDisposition::Disconnect;
    }

    // Only the transferred descriptor identifies the backing in this process.
    // IMPORT_DMABUF keeps its own duplicate. Reply with the original input fd.
    auto *dmabuf_fd = ioctl_dmabuf_input_fd(request->ioctl_cmd, arguments);
    uint32_t client_fd = 0;
    if (dmabuf_fd) {
      if (!input_fds.notifier || input_fds.target_mem || input_fds.target_proc) {
        return RequestDisposition::Disconnect;
      }
      client_fd = std::exchange(*dmabuf_fd, static_cast<uint32_t>(input_fds.notifier.get()));
    }

    rj_vm_cmd_t command{};
    command.cmd = request->ioctl_cmd;
    command.buf = arguments;
    command.buf_size = request->args_bytes;
    command.shared_handle = -1;
    command.in_handle = input_fds.notifier.get();
    command.in_mem_handle = input_fds.target_mem.get();
    // Borrowed, not adopted: the driver dups it if the session needs to keep it
    // (rj_vm.cpp passes it by value), so this side always closes its own copy.
    command.in_proc_handle = input_fds.target_proc.get();
    if (rj_vm_execute_as(daemon_->vm, process_id_, &command) != ROCJITSU_STATUS_SUCCESS) {
      return RequestDisposition::Disconnect;
    }
    if (dmabuf_fd) {
      *dmabuf_fd = client_fd;
    }
    // The VM clears each handle it took ownership of; drop ours to match, so
    // RAII does not close a descriptor the debug session now owns.
    if (command.in_handle < 0) {
      static_cast<void>(input_fds.notifier.release());
    }
    if (command.in_mem_handle < 0) {
      static_cast<void>(input_fds.target_mem.release());
    }
    if (command.result == 0) {
      switch (canonical_ioctl_request(command.cmd)) {
      case AMDKFD_IOC_ALLOC_MEMORY_OF_GPU:
        delivery_.emplace(header.request_id,
                          static_cast<kfd_ioctl_alloc_memory_of_gpu_args *>(command.buf)->handle);
        break;
      case AMDKFD_IOC_IPC_IMPORT_HANDLE:
        delivery_.emplace(header.request_id,
                          static_cast<kfd_ioctl_ipc_import_handle_args *>(command.buf)->handle);
        break;
      default:
        break;
      }
      if (delivery_ && command.shared_handle < 0) {
        return RequestDisposition::Disconnect;
      }
    }
    if (canonical_ioctl_request(command.cmd) == AMDKFD_IOC_EXPORT_DMABUF && command.result == 0) {
      const auto *args = static_cast<kfd_ioctl_export_dmabuf_args *>(command.buf);
      // Hold the same open file description through acknowledgement.
      delivery_.emplace(header.request_id, args->handle, util::UniqueHandle(args->dmabuf_fd));
      if (!delivery_->exported) {
        delivery_.reset();
        return RequestDisposition::Disconnect;
      }
    }
    if (command.buf_size > available_arguments) {
      return RequestDisposition::Disconnect;
    }

    RpcHeader response{};
    response.opcode = RPC_IOCTL;
    response.request_id = header.request_id;
    response.result = command.result;
    response.payload_bytes = static_cast<uint32_t>(command.buf_size);

    bool sent = false;
    if (delivery_) {
      response.opcode = RPC_ACCEPT_ALLOCATION;
      util::UniqueHandle owned_shared;
      if (!delivery_->exported) {
        // The offset may be shared by several doorbell allocations.
        const int shared_fd =
            daemon_->vm->vm->driver()->dup_pending_backing(process_id_, delivery_->handle);
        if (shared_fd < 0) {
          return RequestDisposition::Disconnect;
        }
        owned_shared = util::UniqueHandle(shared_fd);
      }
      uint64_t ipc_size = 0;
      if (command.cmd == AMDKFD_IOC_IPC_IMPORT_HANDLE) {
        ipc_size = allocation_size(delivery_->handle, true);
        if (!ipc_size) {
          return RequestDisposition::Disconnect;
        }
        response.payload_bytes += sizeof(ipc_size);
      }
      std::vector<uint8_t> response_buffer(sizeof(response) + response.payload_bytes);
      if (ipc_size) {
        std::memcpy(response_buffer.data() + sizeof(response) + command.buf_size, &ipc_size,
                    sizeof(ipc_size));
      }
      std::memcpy(response_buffer.data(), &response, sizeof(response));
      if (command.buf_size > 0) {
        std::memcpy(response_buffer.data() + sizeof(response), command.buf, command.buf_size);
      }
      sent = send_with_fd_exact(client_fd_, response_buffer.data(), response_buffer.size(),
                                delivery_->exported ? delivery_->exported : owned_shared);
    } else {
      sent = rpc_send_exact(client_fd_, &response, sizeof(response)) &&
             (command.buf_size == 0 || rpc_send_exact(client_fd_, command.buf, command.buf_size));
    }
    return sent ? RequestDisposition::Continue : RequestDisposition::Disconnect;
  }

  int close_device() {
    if (delivery_) {
      // Another session may still own the process after this one disconnects.
      // Only an explicit accept advances the prefix. Session expiry
      // prevents siblings from reinitializing an incomplete view.
      if (delivery_->render_pages) {
        (void)daemon_->vm->vm->driver()->finish_render_view(process_id_, delivery_->handle,
                                                            delivery_->render_pages, true);
      } else if (!delivery_->exported) {
        (void)daemon_->vm->vm->driver()->finish_allocation_delivery(process_id_, delivery_->handle,
                                                                    true);
      }
      delivery_.reset();
    }
    if (process_id_ == 0) {
      return 0;
    }
    if (auto *driver = daemon_->vm->vm->driver()) {
      if (auto transaction = driver->begin_gem_va_transaction(process_id_)) {
        for (size_t index = 0; index < gem_va_mappings_.size();) {
          const auto mapping = gem_va_mappings_[index];
          if (!transaction->unmap(mapping.va_address, mapping.map_size, mapping.drm_file_id)) {
            ++index;
            continue;
          }
          gem_va_mappings_.erase(gem_va_mappings_.begin() + index);
          if (std::ranges::none_of(gem_va_mappings_, [&](const GemVaMapping &entry) {
                return entry.backing.get() == mapping.backing.get();
              })) {
            transaction->release_backing(mapping.backing.get());
          }
        }
      }
    }
    if (rj_vm_device_close(daemon_->vm, process_id_) != ROCJITSU_STATUS_SUCCESS) {
      return -(errno != 0 ? errno : EIO);
    }
    process_id_ = 0;
    allocation_session_.reset();
    // The process retains any view whose explicit unmap failed until its last
    // close has removed the remaining PTEs, including across a close retry.
    gem_va_mappings_.clear();
    return 0;
  }

  const int client_fd_;
  rj_daemon_t *const daemon_;
  const rj_client_pid_t client_pid_;
  uint32_t process_id_ = 0;
  struct Delivery {
    uint32_t id;
    uint64_t handle;
    util::UniqueHandle exported{};
    uint64_t render_pages = 0;
  };
  std::optional<Delivery> delivery_;
  std::shared_ptr<AllocationSession> allocation_session_ = std::make_shared<AllocationSession>();
  std::vector<GemVaMapping> gem_va_mappings_;
};

void handle_client(int client_fd, rj_daemon_t *daemon, std::stop_token stop) {
  ClientSession session(client_fd, daemon);
  session.run(stop);
}

void accept_clients(rj_daemon_t *daemon, std::stop_token stop) {
  // The accept thread starts before rj_daemon_start publishes its handle.
  // Do not admit a client until startup has committed that publication.
  while (daemon->status.load(std::memory_order_acquire) == RJ_DAEMON_STATUS_STARTING) {
    daemon->status.wait(RJ_DAEMON_STATUS_STARTING, std::memory_order_acquire);
  }
  if (daemon->status.load(std::memory_order_acquire) != RJ_DAEMON_STATUS_RUNNING) {
    return;
  }

  struct ClientThread {
    pthread_t thread;
    std::shared_ptr<std::atomic<bool>> complete;
  };
  struct ClientStart {
    rj_daemon_t *daemon;
    int fd;
    std::shared_ptr<std::atomic<bool>> complete;
  };
  std::vector<ClientThread> client_threads;
  while (!stop.stop_requested() && !daemon->stop_requested.load(std::memory_order_acquire)) {
    std::erase_if(client_threads, [](const ClientThread &client) {
      if (!client.complete->load(std::memory_order_acquire)) {
        return false;
      }
      pthread_join(client.thread, nullptr);
      return true;
    });
    const int client_fd = accept4(daemon->listen_fd, nullptr, nullptr, SOCK_CLOEXEC);
    if (client_fd < 0) {
      if (errno == EINTR) {
        continue;
      }
      break;
    }
    {
      std::lock_guard lock(daemon->clients_mutex);
      daemon->client_fds.push_back(client_fd);
    }
    client_threads.reserve(client_threads.size() + 1);
    auto complete = std::make_shared<std::atomic<bool>>(false);
    auto start = std::make_unique<ClientStart>(ClientStart{daemon, client_fd, complete});
    pthread_t thread;
    const int started = pthread_create(
        &thread, nullptr,
        +[](void *argument) -> void * {
          std::unique_ptr<ClientStart> state(static_cast<ClientStart *>(argument));
          handle_client(state->fd, state->daemon, {});
          close_client(state->daemon, state->fd);
          state->complete->store(true, std::memory_order_release);
          return nullptr;
        },
        start.get());
    if (started != 0) {
      close_client(daemon, client_fd);
      break;
    }
    start.release();
    client_threads.push_back({thread, std::move(complete)});
  }
  if (!daemon->stop_requested.load(std::memory_order_acquire)) {
    mark_error(daemon);
  }
  {
    std::lock_guard lock(daemon->clients_mutex);
    for (int fd : daemon->client_fds) {
      ::shutdown(fd, SHUT_RDWR);
    }
  }
  for (const ClientThread &client : client_threads) {
    pthread_join(client.thread, nullptr);
  }
}

void remove_owned_socket(const rj_daemon_t *daemon) {
  struct stat current {};
  if (::lstat(daemon->socket_path.c_str(), &current) == 0 &&
      current.st_dev == daemon->socket_device && current.st_ino == daemon->socket_inode) {
    ::unlink(daemon->socket_path.c_str());
  }
}

rj_status_t teardown(rj_daemon_t *daemon) {
  if (daemon->vm == nullptr) {
    daemon->status.store(RJ_DAEMON_STATUS_STOPPED, std::memory_order_release);
    return ROCJITSU_STATUS_SUCCESS;
  }
  const auto previous =
      daemon->status.exchange(RJ_DAEMON_STATUS_STOPPING, std::memory_order_acq_rel);
  daemon->status.notify_all();
  interrupt_transport(daemon);
  // Wake clients blocked inside an infinite-timeout device operation before
  // joining their threads. Transport shutdown alone only interrupts socket I/O.
  rj_vm_close_all_devices(daemon->vm);
  daemon->accept_thread.request_stop();
  if (daemon->accept_thread.joinable()) {
    daemon->accept_thread.join();
  }

  if (daemon->listen_fd >= 0) {
    ::close(daemon->listen_fd);
    daemon->listen_fd = -1;
  }
  remove_owned_socket(daemon);

  // mark_error() already requested an interrupt. Producers may have stopped.
  if (previous != RJ_DAEMON_STATUS_ERROR) {
    rocjitsu::request_vm_shutdown(daemon->vm, "daemon shutdown");
  }
  daemon->engine_thread.request_stop();
  if (daemon->engine_thread.joinable()) {
    daemon->engine_thread.join();
  }
  if (daemon->trace_fabric_effects) {
    auto *fabric = daemon->vm->vm ? daemon->vm->vm->peer_memory_fabric() : nullptr;
    if (!fabric) {
      util::Logger::warn("kfd: fabric effect trace unavailable during teardown");
    } else {
      const auto diagnostics = fabric->diagnostics();
      for (const auto &route : diagnostics.directed_effects) {
        util::Logger::warn(std::format("kfd: committed fabric effects {} -> {}: reads={}, "
                                       "writes={}, read_bytes={}, write_bytes={}",
                                       route.requester_gpu_id, route.owner_gpu_id, route.reads,
                                       route.writes, route.read_bytes, route.write_bytes));
      }
      for (const auto &effect : diagnostics.committed_effects) {
        util::Logger::warn(std::format("kfd: committed fabric effect request={} {} -> {}: op={}, "
                                       "backing_id={}, offset={}, bytes={}",
                                       effect.request_id, effect.requester_gpu_id,
                                       effect.owner_gpu_id, effect.write ? "write" : "read",
                                       effect.backing_id, effect.backing_offset, effect.bytes));
      }
      for (const auto &domain : diagnostics.scoped_maintenance) {
        util::Logger::warn(std::format("kfd: scoped cache maintenance domain={} gpu_id={} "
                                       "successes={} admission_timeouts={}",
                                       domain.domain_index, domain.gpu_id, domain.successes,
                                       domain.admission_timeouts));
      }
      util::Logger::warn(std::format("kfd: fabric effect trace captured={}, dropped={}",
                                     diagnostics.committed_effects.size(),
                                     diagnostics.effect_trace_dropped));
    }
  }
  // A session can finish closing only after its thread has left the VM. Retry
  // pending final closes now, while the VM still owns their grants and backing.
  if (rj_vm_destroy_checked(daemon->vm) != ROCJITSU_STATUS_SUCCESS) {
    daemon->status.store(RJ_DAEMON_STATUS_ERROR, std::memory_order_release);
    return ROCJITSU_STATUS_ERROR;
  }
  daemon->vm = nullptr;
  daemon->status.store(RJ_DAEMON_STATUS_STOPPED, std::memory_order_release);
  return ROCJITSU_STATUS_SUCCESS;
}

bool remove_stale_socket(const rj_daemon_t *daemon, const sockaddr_un &address,
                         socklen_t address_length) {
  struct stat before {};
  if (::lstat(daemon->socket_path.c_str(), &before) != 0 || !S_ISSOCK(before.st_mode)) {
    return false;
  }

  util::UniqueHandle probe(::socket(AF_UNIX, SOCK_STREAM | SOCK_CLOEXEC | SOCK_NONBLOCK, 0));
  if (probe.get() < 0) {
    return false;
  }
  if (::connect(probe.get(), reinterpret_cast<const sockaddr *>(&address), address_length) == 0) {
    return false;
  }
  if (errno != ECONNREFUSED && errno != ENOENT) {
    return false;
  }

  struct stat current {};
  if (::lstat(daemon->socket_path.c_str(), &current) != 0) {
    return errno == ENOENT;
  }
  if (!S_ISSOCK(current.st_mode) || current.st_dev != before.st_dev ||
      current.st_ino != before.st_ino) {
    return false;
  }
  return ::unlink(daemon->socket_path.c_str()) == 0 || errno == ENOENT;
}

rj_status_t bind_socket(rj_daemon_t *daemon) {
  if (daemon->socket_path.empty()) {
    return ROCJITSU_STATUS_INVALID_ARGUMENT;
  }

  sockaddr_un address{};
  const auto path_length = daemon->socket_path.size();
  if (path_length >= sizeof(address.sun_path)) {
    return ROCJITSU_STATUS_INVALID_ARGUMENT;
  }

  std::filesystem::path path(daemon->socket_path);
  if (const auto parent = path.parent_path(); !parent.empty()) {
    std::error_code error;
    std::filesystem::create_directories(parent, error);
    if (error) {
      return ROCJITSU_STATUS_ERROR;
    }
  }

  util::UniqueHandle socket_fd(::socket(AF_UNIX, SOCK_STREAM | SOCK_CLOEXEC, 0));
  if (socket_fd.get() < 0) {
    return ROCJITSU_STATUS_ERROR;
  }

  address.sun_family = AF_UNIX;
  std::memcpy(address.sun_path, daemon->socket_path.data(), path_length);
  const auto address_length =
      static_cast<socklen_t>(offsetof(sockaddr_un, sun_path) + path_length + 1);
  if (::bind(socket_fd.get(), reinterpret_cast<sockaddr *>(&address), address_length) != 0) {
    if (errno != EADDRINUSE || !remove_stale_socket(daemon, address, address_length) ||
        ::bind(socket_fd.get(), reinterpret_cast<sockaddr *>(&address), address_length) != 0) {
      return ROCJITSU_STATUS_ERROR;
    }
  }

  struct stat socket_stat {};
  if (::lstat(daemon->socket_path.c_str(), &socket_stat) != 0 || !S_ISSOCK(socket_stat.st_mode)) {
    return ROCJITSU_STATUS_ERROR;
  }
  daemon->socket_device = socket_stat.st_dev;
  daemon->socket_inode = socket_stat.st_ino;

  if (::listen(socket_fd.get(), 16) != 0) {
    return ROCJITSU_STATUS_ERROR;
  }
  daemon->listen_fd = socket_fd.release();
  return ROCJITSU_STATUS_SUCCESS;
}

// Fail before unwinding startup can join an engine that has not been stopped.
void start_daemon_threads(rj_daemon_t *state) noexcept {
  state->engine_thread = std::jthread([state] {
    const rj_status_t run_status = rj_vm_run(state->vm, nullptr);
    if (run_status != ROCJITSU_STATUS_SUCCESS ||
        !state->stop_requested.load(std::memory_order_acquire)) {
      mark_error(state);
    }
  });
  state->accept_thread =
      std::jthread([state](std::stop_token stop) { accept_clients(state, stop); });
}

} // namespace

rj_status_t rj_daemon_start_with_options(const char *json, const char *socket_path,
                                         const rj_daemon_options_t *options, rj_daemon_t **daemon) {
  if (daemon) {
    *daemon = nullptr;
  }
  if (!json || !socket_path || !daemon) {
    return ROCJITSU_STATUS_INVALID_ARGUMENT;
  }
  if (options && (options->struct_size != sizeof(*options) ||
                  (options->flags & ~RJ_DAEMON_OPTION_TRACE_FABRIC_EFFECTS) != 0 ||
                  options->fabric_trace_capacity > RJ_DAEMON_FABRIC_TRACE_MAX_CAPACITY ||
                  (options->fabric_trace_capacity != 0 &&
                   (options->flags & RJ_DAEMON_OPTION_TRACE_FABRIC_EFFECTS) == 0))) {
    return ROCJITSU_STATUS_INVALID_ARGUMENT;
  }
  const size_t socket_path_length = std::strlen(socket_path);
  if (socket_path_length == 0 || socket_path_length >= sizeof(sockaddr_un::sun_path)) {
    return ROCJITSU_STATUS_INVALID_ARGUMENT;
  }

  auto created = std::make_unique<rj_daemon_t>();
  created->socket_path = socket_path;

  rj_status_t status = rj_vm_create_from_string(json, RJ_VM_MODE_DAEMON, &created->vm);
  if (status != ROCJITSU_STATUS_SUCCESS) {
    return status;
  }

  // A socket client must never fall through to host GPU discovery
  // while sending KFD commands to this VM.
  const auto &topology = created->vm->vm->driver()->topology();
  if (topology.path().empty() || topology.drm_path().empty()) {
    rj_vm_destroy(created->vm);
    created->vm = nullptr;
    return ROCJITSU_STATUS_ERROR;
  }

  created->vm->vm->driver()->stage_daemon_allocations();

  if (options && (options->flags & RJ_DAEMON_OPTION_TRACE_FABRIC_EFFECTS) != 0) {
    auto *fabric = created->vm->vm ? created->vm->vm->peer_memory_fabric() : nullptr;
    const size_t capacity = options->fabric_trace_capacity == 0
                                ? static_cast<size_t>(RJ_DAEMON_FABRIC_TRACE_MAX_CAPACITY)
                                : options->fabric_trace_capacity;
    if (!fabric || !fabric->enable_effect_trace(capacity)) {
      rj_vm_destroy(created->vm);
      created->vm = nullptr;
      return ROCJITSU_STATUS_INVALID_ARGUMENT;
    }
    created->trace_fabric_effects = true;
  }

  // Daemon callers supply the same configuration as local-mode callers, so
  // install its plugins before any client can submit work. With no explicit
  // directory, the loader discovers modules relative to librocjitsu or the
  // statically linked rocjitsu CLI.
  status = rj_vm_load_plugins(created->vm, json, nullptr);
  if (status != ROCJITSU_STATUS_SUCCESS) {
    rj_vm_destroy(created->vm);
    created->vm = nullptr;
    return status;
  }

  status = bind_socket(created.get());
  if (status != ROCJITSU_STATUS_SUCCESS) {
    rj_vm_destroy(created->vm);
    created->vm = nullptr;
    remove_owned_socket(created.get());
    return status;
  }

  start_daemon_threads(created.get());

  rj_daemon_status_t expected = RJ_DAEMON_STATUS_STARTING;
  if (!created->status.compare_exchange_strong(expected, RJ_DAEMON_STATUS_RUNNING,
                                               std::memory_order_acq_rel)) {
    teardown(created.get());
    return ROCJITSU_STATUS_ERROR;
  }
  created->status.notify_all();

  *daemon = created.release();
  return ROCJITSU_STATUS_SUCCESS;
}

rj_status_t rj_daemon_start(const char *json, const char *socket_path, rj_daemon_t **daemon) {
  return rj_daemon_start_with_options(json, socket_path, nullptr, daemon);
}

rj_status_t rj_daemon_stop(rj_daemon_t *daemon) {
  if (!daemon) {
    return ROCJITSU_STATUS_SUCCESS;
  }
  const rj_status_t status = teardown(daemon);
  if (status != ROCJITSU_STATUS_SUCCESS) {
    return status;
  }
  delete daemon;
  return ROCJITSU_STATUS_SUCCESS;
}

rj_daemon_status_t rj_daemon_status(const rj_daemon_t *daemon) {
  return daemon ? daemon->status.load(std::memory_order_acquire) : RJ_DAEMON_STATUS_STOPPED;
}
