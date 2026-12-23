// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

/// @file remote_driver.cpp
/// @brief Client-side RPC stub for the rocjitsu daemon.

#include "rocjitsu/kmd/linux/remote_driver.h"
#include "rocjitsu/base/procmap_query.h"
#include "rocjitsu/kmd/linux/host_mapping_lock.h"
#include "rocjitsu/kmd/linux/kfd_ioctl_utils.h"
#include "rocjitsu/kmd/linux/libc_passthrough.h"
#include "rocjitsu/kmd/linux/linux_kfd.h"
#include "rocjitsu/kmd/linux/memory_backing.h"
#include "rocjitsu/kmd/linux/private_kfd_fd.h"
#include "rocjitsu/kmd/linux/rpc.h"
#include "rocjitsu/vm/amdgpu/mtype.h"
#include "util/log.h"
#include "util/unique_handle.h"

#include <algorithm>
#include <array>
#include <cassert>
#include <cerrno>
#include <charconv>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <fcntl.h>
#include <format>
#include <linux/mman.h>
#include <new>
#include <optional>
#include <string_view>
#include <utility>
#ifndef MADV_POPULATE_WRITE
#define MADV_POPULATE_WRITE 23
#endif
#include <mutex>
#include <poll.h>
#include <sys/eventfd.h>
#include <sys/mman.h>
#include <sys/prctl.h>
#ifndef PR_SET_PTRACER
// Yama's ptrace-scope exception list. Absent from some libc header sets even
// where the running kernel implements it, so the call below is worth keeping
// unconditional; the kernel answers EINVAL when it is genuinely unsupported.
#define PR_SET_PTRACER 0x59616d61
#endif
#include <sys/resource.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/syscall.h>
#include <sys/un.h>
#include <system_error>
#include <thread>
#include <unistd.h>
#include <vector>

namespace rocjitsu {
namespace {

// Wait for the daemon without holding a descriptor lock. MSG_PEEK
// leaves the rights queued so installation can be retried if a native
// close unexpectedly frees a reserved slot. Consume the message once,
// without requesting a second copy of its descriptor.
ssize_t receive_backing(int socket, void *data, size_t length, PrivateKfdFd &owner,
                        int &allocation_error, PrivateKfdFd *capacity = nullptr,
                        bool public_export = false) {
  iovec iov{data, length};
  msghdr msg{};
  msg.msg_iov = &iov;
  msg.msg_iovlen = 1;
  const auto ready = recvmsg(socket, &msg, MSG_PEEK | MSG_WAITALL);
  if (ready <= 0) {
    return ready;
  }
  if (msg.msg_flags & MSG_CTRUNC) {
    auto peek = [&] {
      alignas(cmsghdr) char control[CMSG_LEN(sizeof(int))];
      msg.msg_control = control;
      msg.msg_controllen = sizeof(control);
      if (recvmsg(socket, &msg, MSG_PEEK | MSG_DONTWAIT | MSG_CMSG_CLOEXEC) <= 0) {
        return -1;
      }
      const auto *cmsg = CMSG_FIRSTHDR(&msg);
      if (!cmsg && (msg.msg_flags & MSG_CTRUNC)) {
        errno = EMFILE;
        return -1;
      }
      if (!cmsg || cmsg->cmsg_level != SOL_SOCKET || cmsg->cmsg_type != SCM_RIGHTS ||
          cmsg->cmsg_len != CMSG_LEN(sizeof(int))) {
        return -1;
      }
      int fd;
      std::memcpy(&fd, CMSG_DATA(cmsg), sizeof(fd));
      return fd;
    };
    const int fd = public_export ? owner.receive_public(peek) : owner.ensure(peek, capacity);
    if (fd < 0) {
      if (errno != EMFILE && errno != ENFILE && errno != EBUSY) {
        return -1;
      }
      // Consume the queued frame. An mmap may already have a usable
      // allocation even when the kernel cannot install its second fd.
      allocation_error = errno;
    }
  }
  return rpc_recv_msg(socket, data, length);
}

constexpr bool has_embedded_pointers(unsigned long request) {
  switch (canonical_ioctl_request(request)) {
  case AMDKFD_IOC_WAIT_EVENTS:
  case AMDKFD_IOC_SET_CU_MASK:
  case AMDKFD_IOC_MAP_MEMORY_TO_GPU:
  case AMDKFD_IOC_UNMAP_MEMORY_FROM_GPU:
  case AMDKFD_IOC_GET_PROCESS_APERTURES_NEW:
  case AMDKFD_IOC_DBG_TRAP:
    return true;
  case AMDKFD_IOC_SVM:
    // SVM's variable-length attribute array is part of the ioctl payload, not a
    // client pointer that the daemon has to rewrite.
    return false;
  default:
    return false;
  }
}

/// @brief Negative errno for a transport call that failed without putting a
/// frame on the wire.
///
/// @details Every such site used to fall back to a bare -1 when errno was
/// unset. That collides with -EPERM: EPERM is 1, so the daemon's own -EPERM --
/// which arrives by exactly the same return path -- became indistinguishable
/// from "no errno available", and any consumer trying to tell them apart got
/// one of the two wrong. Substituting EIO keeps every negative return a real
/// errno, so callers can translate unconditionally and -1 means EPERM and
/// nothing else.
int transport_errno() {
  const int err = errno;
  return err > 0 ? -err : -EIO;
}

/// @brief Permit the daemon on @p socket to read and write this address space.
///
/// @details Host memory that never became a daemon mapping is reachable only by
/// the daemon reaching into this process. Its memory bridge already assumes it
/// can, through process_vm_readv/writev, and GPU access to such memory is
/// serviced no other way -- pageable buffers the runtime pinned through the KFD
/// SVM API, above all, since that registration produces no shared backing the
/// way a USERPTR allocation does. Those calls are nonetheless refused by
/// default: the daemon is forked as this process's child, and Yama's default
/// ptrace_scope admits a ptracer only over its own descendants, never over its
/// own ancestor. Naming the daemon a permitted ptracer restores the access the
/// bridge was written to have; without it every such access fails EPERM and the
/// SDMA copy that needed it never completes.
///
/// The peer PID comes from the kernel rather than from the daemon, so this
/// names exactly the process on the other end of this socket. The grant widens
/// nothing that was not already true: the daemon's own client library is this
/// LD_PRELOAD, and is already executing inside this address space.
///
/// @brief The daemon PID this client's launcher forked, if it had one.
/// @details Read from the environment rather than the socket on purpose: the
/// socket answers who is connected, and this answers who was supposed to be.
std::optional<pid_t> launched_daemon_pid() {
  const char *raw = getenv(kRpcDaemonPidEnv);
  if (raw == nullptr || *raw == '\0') {
    return std::nullopt;
  }
  pid_t parsed = 0;
  const char *end = raw + std::strlen(raw);
  const auto [stop, error] = std::from_chars(raw, end, parsed);
  if (error != std::errc{} || stop != end || parsed <= 0) {
    return std::nullopt;
  }
  return parsed;
}

/// @brief Contents of Yama's ptrace_scope, or nullopt when it does not exist.
std::optional<std::string> read_ptrace_scope() {
  PrivateKfdFd reader(PrivateKfdFd::Mode::Busy);
  if (reader.ensure([] {
        return host_call(libc_passthrough().openat, ::openat, AT_FDCWD,
                         "/proc/sys/kernel/yama/ptrace_scope", O_RDONLY | O_CLOEXEC);
      }) < 0) {
    if (errno == ENOENT || errno == ENOTDIR) {
      return std::nullopt;
    }
    // Capacity or access failures leave policy unknown. The normal peer
    // checks still apply before considering a grant.
    return std::string{};
  }
  std::array<char, 32> text{};
  ssize_t n;
  do {
    n = host_call(libc_passthrough().read, ::read, reader.get(), text.data(), text.size());
  } while (n < 0 && errno == EINTR);
  if (n <= 0 || static_cast<size_t>(n) == text.size()) {
    return std::string{};
  }
  return std::string(text.data(), static_cast<size_t>(n));
}

/// @brief Why a peer was refused, for the log line that reports it.
std::string_view describe(PtracerGrantVerdict verdict) {
  switch (verdict) {
  case PtracerGrantVerdict::Grant:
    return "the peer is the daemon this client's launcher started";
  case PtracerGrantVerdict::GrantUnverifiedPeer:
    return "no launcher named a daemon, so the socket's owner is trusted";
  case PtracerGrantVerdict::RefusedNoPeer:
    return "the socket reports no usable peer credentials";
  case PtracerGrantVerdict::RefusedForeignUser:
    return "the peer belongs to another user";
  case PtracerGrantVerdict::RefusedPeerMismatch:
    return "the peer is not the daemon this client's launcher started";
  }
  return "unrecognized";
}

/// Called only once the handshake has succeeded. Before that this process has
/// no evidence the peer speaks the protocol at all, and a grant is the one step
/// here that outlives the connection.
///
/// @param[in] socket Connected daemon socket.
/// @returns The trust decision, whether or not a syscall followed from it.
PtracerGrantVerdict authorize_daemon_address_space_access(int socket) {
  ucred peer{};
  socklen_t peer_size = sizeof(peer);
  const bool have_peer = getsockopt(socket, SOL_SOCKET, SO_PEERCRED, &peer, &peer_size) == 0 &&
                         peer_size == sizeof(peer) && peer.pid > 0;

  const PtracerGrantVerdict verdict =
      have_peer ? ptracer_grant_verdict(launched_daemon_pid(), peer.pid, peer.uid, geteuid())
                : PtracerGrantVerdict::RefusedNoPeer;
  if (!grants(verdict)) {
    // Reported rather than dropped. A refusal is not a failure in itself, but
    // it decides whether pageable transfers above the pinning threshold can
    // complete, and a caller left wondering why an SDMA copy never retires has
    // no other way to find out.
    util::Logger::warn(
        std::format("daemon: not authorizing peer to read this address space ({}); transfers "
                    "that rely on process_vm_readv/writev will fail",
                    describe(verdict)));
    return verdict;
  }
  if (verdict == PtracerGrantVerdict::GrantUnverifiedPeer) {
    // Attach mode can legitimately lack a launcher-provided PID. Keep this
    // accepted trust decision in opt-in tracing so normal launches stay quiet.
    util::Logger::driver(
        std::format("daemon: authorizing pid {} to read this address space; no launcher named a "
                    "daemon for this client, so nothing here identifies it further",
                    peer.pid));
  }

  const PtraceScopePolicy policy = ptrace_scope_policy_from_text(read_ptrace_scope());
  if (policy == PtraceScopePolicy::Absent || policy == PtraceScopePolicy::Disabled) {
    return verdict; // Already permitted; the grant would be a no-op.
  }
  if (policy == PtraceScopePolicy::AdminOnly || policy == PtraceScopePolicy::NoAttach) {
    util::Logger::warn(
        "daemon: ptrace_scope forbids attaching regardless of a permitted-ptracer grant, so "
        "transfers that rely on process_vm_readv/writev will fail");
    return verdict;
  }

  // Process-wide, single-valued, and unreadable: PR_SET_PTRACER holds one PID
  // with no PR_GET_PTRACER to inspect it, so this necessarily overwrites
  // whatever was there. That is why it is narrowed as far as it is -- issued
  // only for a handshaked peer that the launcher named, and only in the one
  // scope where it changes anything. A reconnect re-issues it for the new
  // daemon, which is correct: the previous one is the process this client is no
  // longer being served by. A debugger or rocSHMEM grant taken beforehand is
  // displaced, and cannot be restored afterwards because it cannot be read.
  if (prctl(PR_SET_PTRACER, static_cast<unsigned long>(peer.pid), 0, 0, 0) != 0) {
    util::Logger::warn(std::format(
        "daemon: could not authorize pid {} to read this address space ({}); transfers that "
        "rely on process_vm_readv/writev will fail",
        peer.pid, std::strerror(errno)));
  }
  return verdict;
}

/// @brief Map driver backing without re-entering the interposer.
void *safe_mmap(void *addr, size_t length, int prot, int flags, int fd, off_t offset) {
  return map_memory_backing(addr, length, prot, flags, fd, offset);
}

// MAP_FIXED replaces whole host pages. Before copying a partial last
// page, check that the entire page fits both the address space and BO.
int round_copy_span(uint64_t base, size_t &length, int fd) {
  const auto page = static_cast<size_t>(::getpagesize());
  if (!length || length > SIZE_MAX - (page - 1)) {
    return -EINVAL;
  }
  const size_t rounded = ((length - 1) / page + 1) * page;
  if (rounded > UINTPTR_MAX - base) {
    return -EINVAL;
  }
  if (rounded != length && check_memory_backing_size(fd, rounded) != 0) {
    return -errno;
  }
  length = rounded;
  return 0;
}

// Both callers replace whole pages. Only render initialization may
// read a protected reservation through procfs.
int snapshot_pages(void *saved, const void *addr, size_t page, std::span<const uint8_t> resident,
                   bool allow_protected) {
  const size_t pages = resident.size();
  size_t next_page = 0;
  auto copy = [&](ProcReader reader) {
    for (size_t i = next_page; i < pages;) {
      if (!(resident[i] & 1)) {
        ++i;
        continue;
      }
      next_page = i;
      const size_t offset = i * page;
      do {
        ++i;
      } while (i < pages && (resident[i] & 1));
      auto *dst = static_cast<uint8_t *>(saved) + offset;
      uintptr_t src = reinterpret_cast<uintptr_t>(addr) + offset;
      size_t bytes = i * page - offset;
      if (reader.fd() < 0) {
        // Keep each read within Linux's single transfer limit.
        while (bytes) {
          const size_t chunk = std::min(bytes, size_t{1} << 30);
          if (copy_ioctl_user_buffer(dst, src, chunk) != 0) {
            return EFAULT;
          }
          dst += chunk;
          src += chunk;
          bytes -= chunk;
        }
        continue;
      }
      while (bytes) {
        const auto count = reader.invoke(SYS_pread64, dst, bytes, src);
        if (count < 0 && errno == EINTR) {
          continue;
        }
        if (count <= 0) {
          return count == 0 ? EFAULT : errno;
        }
        dst += count;
        src += count;
        bytes -= count;
      }
    }
    return 0;
  };
  const int error = copy(ProcReader(-1));
  return error && allow_protected ? read_proc_file("/proc/self/mem", copy) : error;
}

int snapshot_userptr(void *temp, void *va, size_t length) {
  const auto page = static_cast<size_t>(::getpagesize());
  std::vector<uint8_t> resident(length / page);
  if (syscall(SYS_mincore, va, length, resident.data()) != 0) {
    return errno;
  }
  return snapshot_pages(temp, va, page, resident, false);
}

// Caller holds the host mapping lock and has checked for live doorbell views.
int copy_resident_pages_to_backing(void *va, size_t length, int backing_fd) {
  void *temp = safe_mmap(nullptr, length, PROT_WRITE, MAP_SHARED, backing_fd, 0);
  if (temp == MAP_FAILED) {
    return -errno;
  }
  const int error = snapshot_userptr(temp, va, length);
  syscall(SYS_munmap, temp, length);
  return -error;
}

// One MAP_FIXED must preserve the CPU access permissions of every
// VMA, even for untouched pages absent from the residency mask.
int userptr_protection(uint64_t base, size_t length) {
  int prot = 0;
  const int error = read_proc_file("/proc/self/maps", [&](ProcReader maps) {
    for (uint64_t pos = base; pos < base + length;) {
      procmap_query vma{};
      if (!query_mapping(maps, pos, vma) || !(vma.vma_flags & PROCMAP_QUERY_VMA_READABLE)) {
        return EFAULT;
      }
      int access = PROT_READ;
      if (vma.vma_flags & PROCMAP_QUERY_VMA_WRITABLE) {
        access |= PROT_WRITE;
      }
      if (vma.vma_flags & PROCMAP_QUERY_VMA_EXECUTABLE) {
        access |= PROT_EXEC;
      }
      if (prot && prot != access) {
        return EFAULT;
      }
      prot = access;
      pos = vma.vma_end;
    }
    return 0;
  });
  return error ? -error : prot;
}

// An alias from another connection need not appear in our view list.
// System V segment zero has inode zero on a real device.
bool query_shared_file(ProcReader maps, uintptr_t address, procmap_query &vma) {
  return query_mapping(maps, address, vma) && (vma.vma_flags & PROCMAP_QUERY_VMA_SHARED) &&
         (vma.dev_major || vma.dev_minor || vma.inode);
}

size_t matching_shared_pages(int fd, uint64_t reservation, size_t first) {
  const size_t page = ::getpagesize();
  const auto address = reservation + first * page;
  struct stat file {};
  const bool regular =
      host_call(libc_passthrough().fstat_fn, ::fstat, fd, &file) == 0 && S_ISREG(file.st_mode);
  // Tokens can designate a System V segment. Map a reference page
  // in the caller, which owns the token. The reader needs no token.
  void *probe = MAP_FAILED;
  if (!regular) {
    probe = safe_mmap(nullptr, page, PROT_READ, MAP_SHARED, fd, 0);
    if (probe == MAP_FAILED) {
      return 0;
    }
  }
  size_t result = 0;
  read_proc_file("/proc/self/maps", [&](ProcReader maps) {
    procmap_query mapped{}, expected{};
    if (!query_shared_file(maps, address, mapped) || mapped.vma_start < reservation ||
        mapped.vma_start - reservation != mapped.vma_offset) {
      return EAGAIN;
    }
    const bool match =
        regular ? mapped.dev_major == major(file.st_dev) &&
                      mapped.dev_minor == minor(file.st_dev) && mapped.inode == file.st_ino
                : query_shared_file(maps, reinterpret_cast<uintptr_t>(probe), expected) &&
                      mapped.dev_major == expected.dev_major &&
                      mapped.dev_minor == expected.dev_minor && mapped.inode == expected.inode;
    if (match) {
      result = (mapped.vma_end - address) / page;
    }
    return 0;
  });
  if (!regular) {
    syscall(SYS_munmap, probe, page);
  }
  return result;
}

// A preview cannot discard resident bytes from the original reservation.
// Skip exposed offsets even if the corresponding CPU VMA has been replaced.
int check_preview(uint64_t reservation, size_t first, size_t end,
                  std::span<const std::pair<size_t, size_t>> exposed, int shared_fd = -1) {
  const size_t page = ::getpagesize();
  std::array<uint8_t, 512> mask;
  while (first < end) {
    size_t next = end;
    for (auto [lo, hi] : exposed) {
      if (lo <= first && first < hi) {
        first = hi;
        next = first;
        break;
      }
      if (lo > first) {
        next = std::min(next, lo);
      }
    }
    if (next == first) {
      continue;
    }
    const size_t count = std::min(next - first, mask.size());
    const auto base = reservation + first * page;
    if (syscall(SYS_mincore, base, count * page, mask.data()) < 0) {
      if (errno != ENOMEM) {
        return -errno;
      }
      for (size_t i = 0; i < count; ++i) {
        const auto address = base + i * page;
        if (syscall(SYS_mincore, address, page, &mask[i]) == 0) {
          continue;
        }
        const int error = errno;
        if (error != ENOMEM || syscall(SYS_msync, address, page, MS_ASYNC) == 0 ||
            errno != ENOMEM) {
          return -error;
        }
        mask[i] = 0;
      }
    }
    const auto it =
        std::find_if(mask.begin(), mask.begin() + count, [](auto bits) { return bits & 1; });
    first += static_cast<size_t>(it - mask.begin());
    if (it != mask.begin() + count) {
      const size_t matched =
          shared_fd < 0 ? 0 : matching_shared_pages(shared_fd, reservation, first);
      if (!matched) {
        return -EAGAIN;
      }
      first += matched;
    }
  }
  return 0;
}

// A render backing can already have live aliases. Snapshot the resident
// bytes before MAP_FIXED without changing either the backing or the
// old VMA protections. Only a successful replacement may publish bytes.
void *replace_render_mapping(void *addr, size_t length, int flags, int fd, uint64_t reservation,
                             size_t prior_pages,
                             std::span<const std::pair<size_t, size_t>> exposed_pages,
                             std::span<const std::pair<size_t, size_t>> replaced_pages) {
  constexpr int rw = PROT_READ | PROT_WRITE;
  const auto page = static_cast<size_t>(sysconf(_SC_PAGESIZE));
  const bool initialize =
      (flags & MAP_FIXED) && addr && reinterpret_cast<uint64_t>(addr) == reservation;
  auto *origin = reinterpret_cast<void *>(reservation);
  const uintptr_t base = reservation;
  if (!length || base % page || length > SIZE_MAX - (page - 1) || length > UINTPTR_MAX - base) {
    errno = EINVAL;
    return MAP_FAILED;
  }
  const size_t pages = (length - 1) / page + 1;
  if (!initialize) {
    const int rc = check_preview(reservation, prior_pages, pages, exposed_pages);
    if (rc != 0) {
      errno = -rc;
      return MAP_FAILED;
    }
    return safe_mmap(addr, length, rw, flags, fd, 0);
  }
  if (const int rc = round_copy_span(base, length, fd); rc != 0) {
    errno = -rc;
    return MAP_FAILED;
  }
  // An allocator can land in a hole in the requested range.
  auto overlaps = [&](void *data, size_t bytes) {
    const auto p = reinterpret_cast<uintptr_t>(data);
    return p >= base ? p - base < pages * page : base - p < bytes;
  };
  const std::unique_ptr<uint8_t[]> mask(new (std::nothrow) uint8_t[pages]);
  if (!mask || overlaps(mask.get(), pages)) {
    errno = ENOMEM;
    return MAP_FAILED;
  }
  if (syscall(SYS_mincore, origin, length, mask.get()) < 0) {
    if (errno != ENOMEM) {
      return MAP_FAILED;
    }
    // MS_ASYNC checks coverage without changing permissions. Never
    // reinterpret a failed residency query on a mapped page as a hole.
    auto hole = [&](void *p, size_t bytes) {
      return syscall(SYS_msync, p, bytes, MS_ASYNC) < 0 && errno == ENOMEM;
    };
    if (!hole(origin, length)) {
      errno = ENOMEM;
      return MAP_FAILED;
    }
    // A wholly unreserved range needs no snapshot.
    void *mapped = safe_mmap(addr, length, rw, (flags & ~MAP_FIXED) | MAP_FIXED_NOREPLACE, fd, 0);
    if (mapped == addr) {
      return mapped;
    }
    if (mapped != MAP_FAILED) {
      syscall(SYS_munmap, mapped, length);
      errno = ENOMEM;
      return MAP_FAILED;
    }
    if (errno != EEXIST) {
      return MAP_FAILED;
    }
    for (size_t i = 0; i < pages; ++i) {
      auto *p = reinterpret_cast<void *>(base + i * page);
      if (syscall(SYS_mincore, p, page, &mask[i]) == 0) {
        continue;
      }
      const int error = errno;
      if (error != ENOMEM || !hole(p, page)) {
        errno = error;
        return MAP_FAILED;
      }
      mask[i] = 0;
    }
  }
  // Only a mapping at the original reservation retires private CPU
  // bytes. Another alias can have writes even after it is unmapped.
  // If both have data, replacing either would lose the other version.
  std::fill_n(mask.get(), std::min(pages, prior_pages), 0);
  for (auto [first, end] : replaced_pages) {
    if (first < pages) {
      std::fill(mask.get() + first, mask.get() + std::min(end, pages), 0);
    }
  }
  const std::span<const uint8_t> resident(mask.get(), pages);
  for (auto [first, end] : exposed_pages) {
    if (first < pages && std::ranges::any_of(resident.subspan(first, std::min(end, pages) - first),
                                             [](uint8_t bits) { return bits & 1; })) {
      errno = EAGAIN;
      return MAP_FAILED;
    }
  }
  if (std::ranges::none_of(resident, [](uint8_t bits) { return bits & 1; })) {
    return safe_mmap(addr, length, rw, flags, fd, 0);
  }

  auto scratch = [&] { return safe_mmap(nullptr, length, rw, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0); };
  void *saved = scratch();
  // At most two disjoint mappings of equal length can straddle the
  // endpoints. Hold each collision until the kernel chooses a safe slot.
  std::array<void *, 2> collisions{};
  size_t held = 0;
  while (saved != MAP_FAILED && overlaps(saved, pages * page) && held < collisions.size()) {
    collisions[held++] = saved;
    saved = scratch();
  }
  const int map_error = errno;
  while (held) {
    syscall(SYS_munmap, collisions[--held], length);
  }
  if (saved == MAP_FAILED) {
    errno = map_error;
    return MAP_FAILED;
  }
  int error = snapshot_pages(saved, addr, page, resident, true);
  void *result = MAP_FAILED;
  if (!error) {
    result = safe_mmap(addr, length, rw, flags, fd, 0);
    if (result == MAP_FAILED) {
      error = errno;
    } else {
      copy_resident_pages(result, saved, length, page, resident);
    }
  }
  syscall(SYS_munmap, saved, length);
  if (error) {
    errno = error;
  }
  return result;
}

Sysfs::GpuInfo gpu_info_from_rpc(const RpcGpuInfo &src) {
  Sysfs::GpuInfo gpu{};
  gpu.gpu_id = src.gpu_id;
  gpu.gfx_target_version = src.gfx_target_version;
  gpu.vendor_id = src.vendor_id;
  gpu.device_id = src.device_id;
  gpu.family_id = src.family_id;
  gpu.unique_id = src.unique_id;
  gpu.location_id = src.location_id;
  gpu.domain = src.domain;
  gpu.hive_id = src.hive_id;
  gpu.drm_render_minor = src.drm_render_minor;
  gpu.revision_id = src.revision_id;
  gpu.pci_revision_id = src.pci_revision_id;
  gpu.simd_count = src.simd_count;
  gpu.max_waves_per_simd = src.max_waves_per_simd;
  gpu.num_shader_engines = src.num_shader_engines;
  gpu.num_shader_arrays_per_engine = src.num_shader_arrays_per_engine;
  gpu.num_cu_per_sh = src.num_cu_per_sh;
  gpu.simd_per_cu = src.simd_per_cu;
  gpu.wave_front_size = src.wave_front_size;
  gpu.num_xcc = src.num_xcc;
  gpu.max_slots_scratch_cu = src.max_slots_scratch_cu;
  gpu.local_mem_size = src.local_mem_size;
  gpu.visible_vram_size = src.visible_vram_size;
  gpu.control_stack_size = src.control_stack_size;
  gpu.context_save_size = src.context_save_size;
  gpu.vram_type = src.vram_type;
  gpu.lds_size_kb = src.lds_size_kb;
  gpu.mem_width = src.mem_width;
  gpu.mem_clk_max = src.mem_clk_max;
  gpu.l1_size_kb = src.l1_size_kb;
  gpu.l1_line_size = src.l1_line_size;
  gpu.l1_assoc = src.l1_assoc;
  gpu.l2_size_kb = src.l2_size_kb;
  gpu.l2_line_size = src.l2_line_size;
  gpu.l2_assoc = src.l2_assoc;
  gpu.num_sdma_engines = src.num_sdma_engines;
  gpu.num_sdma_xgmi_engines = src.num_sdma_xgmi_engines;
  gpu.num_cp_queues = src.num_cp_queues;
  gpu.max_engine_clk_fcompute = src.max_engine_clk_fcompute;
  gpu.capability = src.capability;
  gpu.capability2 = src.capability2;
  gpu.debug_prop = src.debug_prop;
  gpu.fw_version = src.fw_version;
  gpu.sdma_fw_version = src.sdma_fw_version;

  auto *name_end =
      static_cast<const char *>(std::memchr(src.marketing_name, '\0', sizeof(src.marketing_name)));
  auto name_len =
      name_end ? static_cast<size_t>(name_end - src.marketing_name) : sizeof(src.marketing_name);
  gpu.marketing_name.assign(src.marketing_name, name_len);
  return gpu;
}

/// @brief Ceiling on the entry count a snapshot request may reserve room for.
///
/// @details Two orders of magnitude above anything a KFD enumerates (the
/// driver's own MAX_GPU_INSTANCE and libhsakmt's NUM_OF_SUPPORTED_GPUS are both
/// 64), so it can never truncate a real answer, while keeping the reserved tail
/// at half a megabyte instead of the whole payload budget. The same ceiling
/// bounds the queue snapshot: a process with more than 4096 live queues has
/// exhausted the driver's own doorbell budget long before it gets here.
inline constexpr uint32_t kMaxSnapshotEntries = 4096;

/// @brief The request fields shared by the two DBG_TRAP snapshot ops.
struct SnapshotFields {
  // __u64/__u32 rather than uint64_t/uint32_t: these alias the uapi struct's
  // own fields, and __u64 is unsigned long long where uint64_t is unsigned long.
  __u64 *buf_ptr;
  __u32 *count;
  __u32 *entry_size;
  uint32_t struct_size;
};

/// @brief Bind the snapshot request fields of @p dbg for its op.
///
/// @details GET_DEVICE_SNAPSHOT and GET_QUEUE_SNAPSHOT differ only in which
/// sub-struct of kfd_ioctl_dbg_trap_args carries the caller's buffer, entry
/// count and stride, and in the entry struct the driver fills. Binding them in
/// one place lets the request clamp and the strided copy-back below serve both
/// ops instead of drifting into two divergent copies of the same reasoning.
///
/// @p op is passed separately rather than read from @p dbg because the reply
/// path runs against an arg struct the daemon echoed back; the op that selects
/// the union member has to be the one *we* sent, not one a peer could vary.
///
/// @pre @p op is GET_DEVICE_SNAPSHOT or GET_QUEUE_SNAPSHOT.
SnapshotFields snapshot_fields(kfd_ioctl_dbg_trap_args *dbg, uint32_t op) {
  if (op == KFD_IOC_DBG_TRAP_GET_DEVICE_SNAPSHOT) {
    return {&dbg->device_snapshot.snapshot_buf_ptr, &dbg->device_snapshot.num_devices,
            &dbg->device_snapshot.entry_size, sizeof(kfd_dbg_device_info_entry)};
  }
  return {&dbg->queue_snapshot.snapshot_buf_ptr, &dbg->queue_snapshot.num_queues,
          &dbg->queue_snapshot.entry_size, sizeof(kfd_queue_snapshot_entry)};
}

/// @brief Clamp a DBG_TRAP device-snapshot request to a transmittable size.
///
/// @details The snapshot buffer is pure ioctl output, so the request carries an
/// inline tail of @p count * @p entry_size zero bytes purely to reserve room
/// for the daemon's reply. The count is caller-controlled, and callers are
/// entitled to oversize it: the uapi contract is that KFD fills only the
/// entries that exist and reports the true total back, so libhsakmt's
/// hsaKmtDbgGetDeviceDataCtx() just passes UINT32_MAX. Taken literally that
/// reserves UINT32_MAX * sizeof(kfd_dbg_device_info_entry) bytes (120 B/entry,
/// so ~480 GiB); the resize throws std::bad_alloc out of an interposed ioctl()
/// and takes the process down.
///
/// Clamping the transmitted count keeps the ioctl's semantics rather than
/// failing a request the kernel would have served: the daemon still reports the
/// true total in the count(OUT) field, and the ceiling is far above any device
/// or queue count a KFD can enumerate, so it cannot drop an entry the daemon
/// could have returned.
///
/// The ceiling is @ref kMaxSnapshotEntries rather than the transport's raw
/// capacity. Filling the whole payload budget would be correct but ruinous: at
/// 120 B/entry it reserves ~16 MiB of zeros in the request and makes the daemon
/// echo ~16 MiB back (rj_daemon replies with the buffer it received), i.e. ~32
/// MiB moved under rpc_mutex_ on every debugger attach to describe one GPU.
///
/// A zero return for a non-zero @p count means not even one entry fits; the
/// caller must fail the ioctl rather than transmit the count, because
/// count(IN) == 0 is the count-only probe the daemon answers with success.
///
/// @returns the entry count to transmit, whose tail is guaranteed to fit
/// within @ref kMaxPayloadBytes alongside @p arg_size bytes of ioctl args.
uint32_t clamp_snapshot_entries(uint32_t count, uint32_t entry_size, size_t arg_size) {
  // A zero stride reserves nothing whatever the count is, so pass the caller's
  // count through untouched. The driver does not reject a zero stride: its
  // per-entry copy_to_user() moves entry_size(OUT) == 0 bytes and succeeds, so
  // the call reports the device total and writes nothing
  // (DbgTrapDeviceSnapshotZeroStrideReportsCountAndWritesNothing pins that
  // locally). count(IN) is still what the driver clamps its fill count against,
  // and it is echoed back as part of the request, so rewriting it to zero here
  // would hand the daemon a different request than the caller made.
  if (entry_size == 0) {
    return count;
  }

  const size_t overhead = sizeof(RpcIoctlRequest) + arg_size;
  if (overhead >= kMaxPayloadBytes) {
    return 0;
  }
  const size_t max_entries =
      std::min<size_t>(kMaxSnapshotEntries, (kMaxPayloadBytes - overhead) / entry_size);
  return static_cast<uint32_t>(std::min<size_t>(count, max_entries));
}

} // namespace

PtraceScopePolicy ptrace_scope_policy_from_text(const std::optional<std::string> &contents) {
  if (!contents) {
    return PtraceScopePolicy::Absent;
  }
  std::string_view text = *contents;
  while (!text.empty() && (text.front() == ' ' || text.front() == '\t')) {
    text.remove_prefix(1);
  }
  while (!text.empty() && (text.back() == ' ' || text.back() == '\t' || text.back() == '\n' ||
                           text.back() == '\r')) {
    text.remove_suffix(1);
  }
  int value = 0;
  const auto [stop, error] = std::from_chars(text.data(), text.data() + text.size(), value);
  if (error != std::errc{} || stop != text.data() + text.size()) {
    return PtraceScopePolicy::Unknown;
  }
  switch (value) {
  case 0:
    return PtraceScopePolicy::Disabled;
  case 1:
    return PtraceScopePolicy::Relational;
  case 2:
    return PtraceScopePolicy::AdminOnly;
  case 3:
    return PtraceScopePolicy::NoAttach;
  default:
    // A scope this build does not know is assumed to restrict at least as much
    // as the one it does, so the grant is still attempted rather than skipped.
    return PtraceScopePolicy::Unknown;
  }
}

PtracerGrantVerdict ptracer_grant_verdict(std::optional<pid_t> launched_daemon_pid, pid_t peer_pid,
                                          uid_t peer_uid, uid_t self_uid) {
  if (peer_pid <= 0) {
    return PtracerGrantVerdict::RefusedNoPeer;
  }
  // A cross-user peer could not attach even if named here, because PR_SET_PTRACER
  // relaxes Yama alone and the ordinary ptrace credential check still stands
  // behind it. Refused anyway, so the exception list never holds a process this
  // client did not expect to be served by.
  if (peer_uid != self_uid) {
    return PtracerGrantVerdict::RefusedForeignUser;
  }
  // SO_PEERCRED says who is connected, which is a weaker claim than it appears:
  // the socket path is well known, so any process of this user can be listening
  // on it, and same-user peers are exactly what Yama's relationship check exists
  // to separate. Where a launcher named a process, that name decides.
  if (launched_daemon_pid) {
    return *launched_daemon_pid == peer_pid ? PtracerGrantVerdict::Grant
                                            : PtracerGrantVerdict::RefusedPeerMismatch;
  }
  // No launcher named one: attach mode, or a bare LD_PRELOAD against a running
  // daemon. Nothing here can identify the peer, and no check could be added that
  // would: a secret shared with the daemon authenticates nothing against an
  // attacker of this UID, who reads whatever this client can. The peer is
  // trusted, and each such grant is logged only when DRIVER tracing is enabled.
  return PtracerGrantVerdict::GrantUnverifiedPeer;
}

std::optional<void *> RemoteDriver::map_anonymous_backing(
    void *addr, size_t length, int prot, int flags,
    const std::function<std::shared_ptr<LinuxKfd>()> &current_local_driver) {
  const auto target = reinterpret_cast<uint64_t>(addr);
  const std::array replaced{std::pair{target, static_cast<uint64_t>(length)}};
  std::optional<void *> result;
  // Keep lookup, mapping and recording a successful view under the same
  // RPC lock as render initialization and FREE. No extra descriptor is needed.
  DeferCancellation guard;
  std::lock_guard lock(rpc_mutex_);
  BorrowBacking socket(sock_);
  for (const auto &r : alloc_ranges_) {
    if (target < r.va || length > r.size || target - r.va > r.size - length) {
      continue;
    }
    // A sibling can free this reservation without issuing FREE on
    // our connection. Check before redirecting an ordinary CPU map.
    const int live = query_locked(RPC_CHECK_ALLOCATION, r.handle);
    if (live < 0) {
      errno = -live;
      return MAP_FAILED;
    }
    if (!live) {
      forget_allocation(r.handle);
      return std::nullopt;
    }
    result = MAP_FAILED;
    auto &backing = handle_backings_.at(r.handle);
    if (backing.aliases == Backing::UnknownDestination) {
      errno = EAGAIN;
      return MAP_FAILED;
    }
    BorrowBacking file(backing.file);
    const auto offset = target - r.va;
    if (check_memory_backing_size(file.get(), offset + length) != 0) {
      return MAP_FAILED;
    }
    auto map = [&] {
      auto guard = host_mapping_lock().lock_exclusive();
      result = safe_mmap(addr, length, prot, (flags & ~(MAP_ANONYMOUS | MAP_TYPE)) | MAP_SHARED,
                         file.get(), static_cast<off_t>(offset));
      if (*result == MAP_FAILED) {
        return false;
      }
      syscall(SYS_madvise, *result, length, MADV_POPULATE_WRITE);
      if (rocjitsu::kmd::is_device_memory_backing(file.get())) {
        syscall(SYS_madvise, *result, length, MADV_DONTDUMP);
      }
      return true;
    };
    if (auto local = current_local_driver ? current_local_driver() : nullptr) {
      local->run_host_vma_replacement(replaced, map);
    } else {
      (void)map();
    }
    if (*result != MAP_FAILED) {
      forget_view(target, length);
      const size_t page = ::getpagesize();
      expose_view({target / page, (target + length - 1) / page + 1, offset / page, r.handle});
      if (may_have_host_svm_policy_locked(target, length)) {
        (void)send_host_vma_replaced_locked(target, length);
      }
    }
    return result;
  }
  return std::nullopt;
}

RemoteDriver::RemoteDriver(int sock_fd, std::function<void()> on_disconnect)
    : RemoteDriver(PrivateKfdFd(sock_fd), std::move(on_disconnect)) {}

RemoteDriver::RemoteDriver(PrivateKfdFd &&socket, std::function<void()> on_disconnect)
    : sock_(std::move(socket)), on_disconnect_(std::move(on_disconnect)) {}

RemoteDriver::~RemoteDriver() {
  request_close();
  stop_disconnect_monitor();
  if (kfd_marker_ != nullptr) {
    syscall(SYS_munmap, kfd_marker_, kfd_marker_size_);
  }
}

bool RemoteDriver::confirm_delivery(uint32_t id, RpcOpcode decision, RpcHeader &reply) {
  RpcHeader message{};
  message.opcode = decision;
  message.request_id = id;
  return rpc_send_exact(sock_.get(), &message, sizeof(message)) &&
         rpc_recv_exact(sock_.get(), &reply, sizeof(reply)) && reply.opcode == decision &&
         reply.request_id == id && reply.reserved == 0;
}

int RemoteDriver::poison_stream() {
  protocol_failed_.store(true, std::memory_order_release);
  sock_.shutdown_socket();
  return -EPROTO;
}

void RemoteDriver::watch_disconnect() {
  // Clients can spin on shared-memory signals without issuing another RPC.
  // Observe hangup independently of those waits and of the serialized RPC path.
  while (!closing_.load(std::memory_order_acquire)) {
    if (sock_.poll_disconnect(sock_.get())) {
      break;
    }
  }
  DeferCancellation guard;
  bool expected = false;
  if (closing_.compare_exchange_strong(expected, true, std::memory_order_acq_rel)) {
    protocol_failed_.store(true, std::memory_order_release);
    on_disconnect_();
  }
}

int RemoteDriver::open() {
  if (const int result = open_connection(); result < 0) {
    errno = -result;
    return -1;
  }
  const int fd = reissue_synthetic_kfd_fd();
  if (fd >= 0 && start_disconnect_monitor() < 0) {
    const int error = errno;
    host_close_fd(fd);
    errno = error;
    return -1;
  }
  return fd;
}

int RemoteDriver::open_connection() {
  DeferredSignals signals;
  signals.block();
  const int result = open_connection(signals);
  signals.restore();
  return result;
}

int RemoteDriver::open_connection(DeferredSignals &signals) {
  DeferCancellation guard;
  if (sock_.get() < 0) {
    return -EBADF;
  }
  ptracer_verdict_.reset();
  closing_.store(false, std::memory_order_release);
  gpu_infos_.clear();
  strict_render_minor_ = false;
  topology_path_.clear();
  drm_path_.clear();
  std::unique_lock lock(rpc_mutex_);
  potential_host_svm_ranges_.clear();
  unbounded_host_svm_policy_ = false;

  // Startup is cancellable and the original socket may be displaced.
  // Read every fragment on a protected alias so a short receive can
  // never consume data from the replacement.
  PrivateKfdFd pin(PrivateKfdFd::Mode::Busy);
  if (pin.pin(sock_) < 0) {
    return -errno;
  }
  const int result = guard.allow(
      signals, [&] { return handshake_locked(pin.get()); },
      [&] {
        poison_stream();
        pin = {};
        lock.unlock();
      });
  if (!sock_) {
    return -EBADF;
  }
  if (result != 0) {
    return result;
  }

  // Only here, with the handshake complete. Everything above can fail on a peer
  // that never proved it speaks this protocol, and the grant is the one step in
  // open() whose effect outlives the connection that prompted it.
  ptracer_verdict_ = authorize_daemon_address_space_access(pin.get());
  return 0;
}

int RemoteDriver::start_disconnect_monitor() {
  if (disconnect_monitor_started_) {
    return 0;
  }
  // Startup can abandon its socket. Once a public file is ready, keep
  // the connection alive when an application redirects even fd 0, 1 or 2.
  sock_.set_mode(PrivateKfdFd::Mode::Relocate);
  if (!on_disconnect_) {
    return 0;
  }
  const int started = pthread_create(
      &disconnect_monitor_, nullptr,
      +[](void *argument) -> void * {
        auto *driver = static_cast<RemoteDriver *>(argument);
        driver->watch_disconnect();
        return nullptr;
      },
      this);
  if (started != 0) {
    errno = started;
    return -1;
  }
  disconnect_monitor_started_ = true;
  return 0;
}

void RemoteDriver::stop_disconnect_monitor() {
  if (disconnect_monitor_started_) {
    pthread_cancel(disconnect_monitor_);
    pthread_join(disconnect_monitor_, nullptr);
    disconnect_monitor_started_ = false;
  }
}

int RemoteDriver::handshake_locked(int socket) {
  RpcHeader hdr = {};
  hdr.opcode = RPC_HANDSHAKE;
  hdr.request_id = next_id_++;
  hdr.payload_bytes = 0;

  // The handshake is framed like every other exchange, so it fails the same way:
  // a request that stopped mid-write, or a reply we abandon part-read or leave
  // undrained, desyncs the stream for whatever the caller does next. Poison
  // before returning so a failed handshake cannot be followed by ioctls that
  // decode their replies out of leftover handshake bytes. Return a reason
  // even at EOF or on malformed input, where there is no native errno.
  size_t handshake_bytes = 0;
  errno = 0;
  if (!rpc_send_exact(socket, &hdr, sizeof(hdr), &handshake_bytes)) {
    const int error = errno;
    if (handshake_bytes > 0) {
      poison_stream();
    }
    return error ? -error : -EPIPE;
  }

  auto receive = [&](void *data, size_t bytes) {
    if (rpc_recv_exact(socket, data, bytes)) {
      return 0;
    }
    const int error = errno;
    poison_stream();
    return -error;
  };
  RpcHeader resp = {};
  if (const int error = receive(&resp, sizeof(resp))) {
    return error;
  }

  if (resp.opcode != hdr.opcode || resp.request_id != hdr.request_id || resp.reserved != 0) {
    poison_stream();
    return -EPROTO;
  }

  if (resp.result != 0) {
    if (resp.payload_bytes != 0 || resp.result > 0 || resp.result < -4095) {
      poison_stream();
      return -EPROTO;
    }
    return resp.result;
  }

  if (resp.payload_bytes < sizeof(RpcHandshakeResponse) || resp.payload_bytes > kMaxPayloadBytes) {
    poison_stream();
    return -EPROTO;
  }

  RpcHandshakeResponse hs = {};
  if (const int error = receive(&hs, sizeof(hs))) {
    return error;
  }

  // Every rejection from here on abandons path bytes the reply header already
  // declared, which is the same misalignment as a short read.
  if (hs.version != kRpcProtocolVersion || hs.strict_render_minor > 1) {
    poison_stream();
    return -EPROTO;
  }

  constexpr uint32_t kMaxPathLen = 4096;
  const uint64_t expected_bytes = sizeof(hs) + uint64_t{hs.topology_path_len} + hs.drm_path_len +
                                  uint64_t{hs.extra_gpu_infos} * sizeof(RpcGpuInfo);
  if (hs.topology_path_len > kMaxPathLen || hs.drm_path_len > kMaxPathLen ||
      expected_bytes != resp.payload_bytes ||
      (hs.extra_gpu_infos != 0 && hs.gpu_info.present == 0)) {
    poison_stream();
    return -EPROTO;
  }
  if (hs.gpu_info.present != 0) {
    gpu_infos_.push_back(gpu_info_from_rpc(hs.gpu_info));
  }
  strict_render_minor_ = hs.strict_render_minor != 0;
  if (hs.topology_path_len > 0) {
    topology_path_.resize(hs.topology_path_len);
    if (const int error = receive(topology_path_.data(), hs.topology_path_len)) {
      return error;
    }
  }

  if (hs.drm_path_len > 0) {
    drm_path_.resize(hs.drm_path_len);
    if (const int error = receive(drm_path_.data(), hs.drm_path_len)) {
      return error;
    }
  }
  for (uint32_t i = 0; i < hs.extra_gpu_infos; ++i) {
    RpcGpuInfo extra{};
    if (const int error = receive(&extra, sizeof(extra))) {
      return error;
    }
    if (extra.present == 0 || std::ranges::any_of(gpu_infos_, [&](const Sysfs::GpuInfo &gpu) {
          return gpu.drm_render_minor == extra.drm_render_minor;
        })) {
      poison_stream();
      return -EPROTO;
    }
    gpu_infos_.push_back(gpu_info_from_rpc(extra));
  }

  return 0;
}

const Sysfs::GpuInfo *RemoteDriver::gpu_info_for_render_minor(uint32_t minor) const {
  if (gpu_infos_.empty()) {
    return nullptr;
  }
  if (!strict_render_minor_ && gpu_infos_.size() == 1) {
    return &gpu_infos_.front();
  }
  const auto it = std::ranges::find_if(
      gpu_infos_, [minor](const Sysfs::GpuInfo &gpu) { return gpu.drm_render_minor == minor; });
  return it == gpu_infos_.end() ? nullptr : &*it;
}

bool RemoteDriver::handles_drm_render_minor(uint32_t minor) const {
  return gpu_infos_.empty() || gpu_info_for_render_minor(minor) != nullptr;
}

int RemoteDriver::reissue_synthetic_kfd_fd() {
  // A successful in-flight recv can outlive replacement of the socket.
  // Recheck after the interposer takes its lifecycle lock.
  if (sock_.get() < 0) {
    errno = EBADF;
    return -1;
  }
  // Create a high-numbered synthetic KFD fd to avoid collisions with ROCR's
  // internal fd lifecycle. Prefer the top of the current rlimit range.
  struct rlimit rl {};
  getrlimit(RLIMIT_NOFILE, &rl);
  int fd_min = static_cast<int>(rl.rlim_cur) - 64;
  if (fd_min < 256) {
    fd_min = 256;
  }
  // Keep the proc-maps marker separate from the KFD descriptor. The marker is
  // a mapped backing descriptor because the interposer rewrites its path to /dev/kfd for
  // debugger compatibility; the descriptor itself must be an eventfd so its
  // readiness follows debug notifications rather than regular-file semantics.
  if (kfd_marker_ == nullptr) {
    const int marker_fd = PrivateKfdFd::allocate([] {
      return static_cast<int>(syscall(SYS_memfd_create, "rocjitsu_remote_kfd", MFD_CLOEXEC));
    });
    if (marker_fd < 0) {
      return -1;
    }
    constexpr size_t kMarkerSize = 4096;
    // PROT_NONE is only a pathname marker; mapping beyond EOF needs no file
    // growth and remains valid even when RLIMIT_FSIZE is zero.
    // syscall is variadic. The offset is passed on the stack on x86-64,
    // where an int leaves the high half of the offset unspecified.
    void *marker = reinterpret_cast<void *>(
        syscall(SYS_mmap, nullptr, kMarkerSize, PROT_NONE, MAP_SHARED, marker_fd, 0L));
    const int error = errno;
    syscall(SYS_close, marker_fd);
    if (marker == MAP_FAILED) {
      errno = error;
      return -1;
    }
    kfd_marker_ = marker;
    kfd_marker_size_ = kMarkerSize;
  }
  const int raw_fd = PrivateKfdFd::allocate(
      [] { return static_cast<int>(syscall(SYS_eventfd2, 0, EFD_CLOEXEC | EFD_NONBLOCK)); });
  if (raw_fd < 0) {
    return -1;
  }
  const int fd = PrivateKfdFd::duplicate(raw_fd, fd_min);
  // Independent opens can fill the preferred high range. The original
  // eventfd already carries CLOEXEC and remains usable in that case.
  if (fd < 0 && (errno == EMFILE || errno == EINVAL)) {
    return raw_fd;
  }
  syscall(SYS_close, raw_fd);
  return fd;
}

void RemoteDriver::request_close(bool abandon) {
  std::lock_guard lock(wait_mutex_);
  closing_.store(true, std::memory_order_release);
  wait_closed_.notify_all();
  // An orphan unmap can hold the last driver reference indefinitely.
  // Interrupt only that RPC. An application ioctl still owns its reply.
  if (abandon && retiring_va_) {
    sock_.shutdown_socket();
  }
}

int RemoteDriver::close() {
  DeferredSignals signals;
  signals.block();
  const int result = close(signals);
  signals.restore();
  return result;
}

int RemoteDriver::close(DeferredSignals &signals) {
  DeferCancellation guard;
  request_close();
  // An earlier ioctl may still own the socket. Deliver signals or
  // cancellation between attempts while this thread owns no lock.
  std::unique_lock lock(rpc_mutex_, std::defer_lock);
  while (!lock.try_lock()) {
    guard.allow(
        signals,
        [] {
          std::this_thread::sleep_for(std::chrono::milliseconds(1));
          return 0;
        },
        [] {});
  }
  stop_disconnect_monitor();
  int result = 0;
  if (sock_.set_mode(PrivateKfdFd::Mode::Busy) >= 0) {
    result = guard.allow(
        signals,
        [&] {
          RpcHeader hdr{};
          hdr.opcode = RPC_CLOSE;
          hdr.request_id = next_id_++;
          RpcHeader response{};
          if (!rpc_send_exact(sock_.get(), &hdr, sizeof(hdr)) ||
              !rpc_recv_exact(sock_.get(), &response, sizeof(response)) ||
              response.opcode != RPC_CLOSE || response.request_id != hdr.request_id ||
              response.reserved != 0 || response.payload_bytes != 0 || response.result > 0) {
            return -EIO;
          }
          return response.result;
        },
        [&] {
          disconnect_locked();
          lock.unlock();
        });
  }
  disconnect_locked();
  return result;
}

void RemoteDriver::disconnect_locked() {
  sock_ = {};

  live_views_.clear();
  interrupted_views_ = false;
  handle_backings_.clear();
  alloc_ranges_.clear();
  // Deliberately do NOT clear the handshake metadata (topology_path_,
  // drm_path_, gpu_infos_). It is written once during open() and
  // is immutable for the rest of the object's life. The interposer publishes
  // this RemoteDriver via an atomic shared_ptr and lets lock-free readers take
  // snapshots that call the accessors (topology_path(), drm_path(),
  // gpu_info()); a racing teardown clears the atomic and calls close() while
  // such a snapshot may still be live. Clearing these strings/structs here
  // would be a data race against those readers. Keeping the metadata
  // immutable-after-open makes the reads safe without a lock; the storage is
  // reclaimed when the last shared_ptr drops.
}

int RemoteDriver::ioctl(unsigned long request, void *arg) { return ioctl(request, arg, {}); }

int RemoteDriver::ioctl(unsigned long request, void *arg,
                        const std::function<std::shared_ptr<LinuxKfd>()> &current_local_driver,
                        ExportedBuffer *exported_buffer) {
  assert(arg && "ioctl called with null arg");
  // A driver snapshot can outlive the connection. The locked send path
  // handles a closed or displaced socket.

  // WAIT_EVENTS is handled client-side to avoid rpc_mutex_ contention.
  // Multiple ROCR threads poll WAIT_EVENTS concurrently during init. If each
  // poll goes through RPC, the rpc_mutex_ is held for the round-trip duration,
  // starving the main init thread's ioctls and mmaps.
  //
  // The signal page IS shared via backing descriptor (same inode in both processes). The
  // daemon's signal_interrupt writes to the signal page slot. The client polls
  // the slot directly — no RPC round-trip, no mutex contention.
  //
  // For non-signal events (e.g., queue-inactive notifications), a single RPC
  // poll checks the daemon's EventState.
  if (request == AMDKFD_IOC_WAIT_EVENTS) {
    auto *wait_args = static_cast<kfd_ioctl_wait_events_args *>(arg);
    uint32_t original_timeout = wait_args->timeout;
    // timeout=0: return immediately without RPC. Signal values live in shared
    // memory (backing descriptor) — ROCR reads them directly, so the WAIT_EVENTS ioctl
    // only needs to check for non-signal KFD events. Avoid the RPC round-trip
    // and rpc_mutex_ contention that starves the init thread.
    if (original_timeout == 0) {
      wait_args->wait_result = KFD_IOC_WAIT_RESULT_TIMEOUT;
      return 0;
    }

    // Poll the daemon periodically, waking early when teardown starts.
    auto deadline =
        (original_timeout == kWaitEventsInfiniteMs)
            ? std::chrono::steady_clock::time_point::max()
            : std::chrono::steady_clock::now() + std::chrono::milliseconds(original_timeout);

    while (std::chrono::steady_clock::now() < deadline) {
      if (closing_.load(std::memory_order_acquire)) {
        wait_args->timeout = original_timeout;
        wait_args->wait_result = 1;
        return 0;
      }
      pthread_testcancel();
      wait_args->timeout = 0;
      int rc = send_ioctl(request, arg);
      wait_args->timeout = original_timeout;
      if (rc != 0) {
        return rc;
      }
      if (wait_args->wait_result != KFD_IOC_WAIT_RESULT_TIMEOUT) {
        return 0;
      }
      // No RPC lock is held between polls. Close wakes all event waiters.
      DeferCancellation guard;
      DeferredSignals signals;
      signals.block();
      std::unique_lock lock(wait_mutex_);
      guard.allow(
          signals,
          [&] {
            wait_closed_.wait_for(lock, std::chrono::milliseconds(5),
                                  [&] { return closing_.load(std::memory_order_acquire); });
            return 0;
          },
          [&] { lock.unlock(); });
      lock.unlock();
      signals.restore();
    }
    wait_args->wait_result = 1;
    return 0;
  }

  return send_ioctl(request, arg, current_local_driver, exported_buffer);
}

int RemoteDriver::send_ioctl(unsigned long request, void *arg,
                             const std::function<std::shared_ptr<LinuxKfd>()> &current_local_driver,
                             ExportedBuffer *exported_buffer) {
  DeferCancellation guard;
  std::unique_lock lock(rpc_mutex_);
  BorrowBacking socket(sock_);
  if (request == AMDKFD_IOC_ALLOC_MEMORY_OF_GPU && current_local_driver && arg &&
      !protocol_failed_.load(std::memory_order_acquire)) {
    const auto &alloc = *static_cast<const kfd_ioctl_alloc_memory_of_gpu_args *>(arg);
    if ((alloc.flags & KFD_IOC_ALLOC_MEM_FLAGS_USERPTR) && alloc.mmap_offset) {
      if (auto local = current_local_driver()) {
        // ALLOC changes daemon policy that FREE cannot restore. Admit the
        // CPU replacement first and keep the local locks through promotion.
        const std::array replaced{std::pair{uint64_t{alloc.mmap_offset}, uint64_t{alloc.size}}};
        int result = -EPERM;
        local->run_host_vma_replacement(replaced, [&] {
          bool promoted = false;
          result = send_ioctl_locked(request, arg, exported_buffer, &promoted);
          return promoted;
        });
        return result;
      }
    }
  }
  return guard.allow([&] { return send_ioctl_locked(request, arg, exported_buffer); },
                     [&] {
                       socket.reset();
                       lock.unlock();
                     });
}

int RemoteDriver::send_ioctl_locked(unsigned long request, void *arg,
                                    ExportedBuffer *exported_buffer, bool *promoted) {
  DeferCancellation guard;
  // The stream is misaligned past a rejected reply; every later header would be
  // parsed out of stale bytes. Fail closed instead of returning bogus results.
  // Tested under rpc_mutex_, not before it: a thread that read the flag first
  // and then blocked on the lock would go on to drive a full round trip against
  // a connection another thread poisoned while it waited.
  if (protocol_failed_.load(std::memory_order_acquire)) {
    return -EPROTO;
  }

  size_t arg_size = 0;
  if (!validate_ioctl_arg_size(request, arg, arg_size)) {
    return -EINVAL;
  }

  // The daemon rewrites mmap_offset to the allocation handle in its reply.
  // Preserve the caller's USERPTR CPU address for the client-side promotion.
  uint64_t userptr_cpu_address = 0;
  if (request == AMDKFD_IOC_ALLOC_MEMORY_OF_GPU) {
    const auto *alloc = static_cast<const kfd_ioctl_alloc_memory_of_gpu_args *>(arg);
    if (alloc->flags & KFD_IOC_ALLOC_MEM_FLAGS_USERPTR) {
      userptr_cpu_address = alloc->mmap_offset;
      if (userptr_cpu_address == 0) {
        return -EINVAL;
      }
    }
  }

  std::optional<std::pair<uint64_t, uint64_t>> new_host_svm_range;
  if (is_svm_ioctl(request)) {
    const auto *svm = static_cast<const kfd_ioctl_svm_args *>(arg);
    if (svm->op == KFD_IOCTL_SVM_OP_SET_ATTR &&
        std::ranges::any_of(svm->attrs, svm->attrs + svm->nattr, [](const auto &attr) {
          return attr.type == KFD_IOCTL_SVM_ATTR_ACCESS ||
                 attr.type == KFD_IOCTL_SVM_ATTR_ACCESS_IN_PLACE ||
                 attr.type == KFD_IOCTL_SVM_ATTR_NO_ACCESS;
        })) {
      new_host_svm_range = std::pair{svm->start_addr, svm->size};
    }
  }

  // Save original embedded pointers before serialization. The daemon rewrites
  // these to point at its own buffer; we must restore the client-side originals
  // before copying inline response data back.
  uint64_t saved_events_ptr = 0;
  uint64_t saved_cu_mask_ptr = 0;
  uint64_t saved_apertures_ptr = 0;
  uint64_t saved_device_ids_ptr = 0;
  uint64_t saved_dbg_rinfo_ptr = 0;
  uint32_t saved_dbg_rinfo_size = 0;
  uint32_t saved_dbg_op = 0;
  uint64_t saved_dbg_snapshot_ptr = 0;
  // The response overwrites the count/entry_size pair with the daemon's
  // outputs, so the request's own count and stride have to be kept to reproduce
  // the driver's strided write on copy-back. Together they are also the
  // caller's declared buffer capacity.
  uint32_t saved_dbg_snapshot_count = 0;
  uint32_t saved_dbg_snapshot_stride = 0;
  // The stride actually put on the wire, which is the caller's clamped to the
  // struct the daemon fills. Entries arrive packed at this pitch and are
  // scattered out at the caller's, so the two cannot be conflated.
  uint32_t saved_dbg_snapshot_wire_stride = 0;
  // SUSPEND/RESUME_QUEUES carry an inbound array of queue ids the daemon
  // rewrites to its own tail, and report per-queue status back through it.
  uint64_t saved_dbg_queue_array_ptr = 0;
  uint32_t saved_dbg_queue_count = 0;
  if (has_embedded_pointers(request)) {
    switch (request) {
    case AMDKFD_IOC_SET_CU_MASK: {
      const auto *mask = static_cast<const kfd_ioctl_set_cu_mask_args *>(arg);
      if (mask->num_cu_mask == 0 || mask->num_cu_mask % 32 != 0) {
        return -EINVAL;
      }
      if (mask->cu_mask_ptr == 0) {
        return -EFAULT;
      }
      saved_cu_mask_ptr = mask->cu_mask_ptr;
      break;
    }
    case AMDKFD_IOC_WAIT_EVENTS:
      saved_events_ptr = static_cast<kfd_ioctl_wait_events_args *>(arg)->events_ptr;
      break;
    case AMDKFD_IOC_GET_PROCESS_APERTURES_NEW:
      saved_apertures_ptr = static_cast<kfd_ioctl_get_process_apertures_new_args *>(arg)
                                ->kfd_process_device_apertures_ptr;
      break;
    case AMDKFD_IOC_MAP_MEMORY_TO_GPU:
    case AMDKFD_IOC_UNMAP_MEMORY_FROM_GPU:
      saved_device_ids_ptr =
          static_cast<kfd_ioctl_map_memory_to_gpu_args *>(arg)->device_ids_array_ptr;
      break;
    case AMDKFD_IOC_DBG_TRAP: {
      auto *dbg = static_cast<kfd_ioctl_dbg_trap_args *>(arg);
      saved_dbg_op = dbg->op;
      switch (dbg->op) {
      case KFD_IOC_DBG_TRAP_ENABLE:
        saved_dbg_rinfo_ptr = dbg->enable.rinfo_ptr;
        saved_dbg_rinfo_size = dbg->enable.rinfo_size;
        break;
      case KFD_IOC_DBG_TRAP_GET_DEVICE_SNAPSHOT:
        // Reject a missing output buffer here rather than on the wire. The
        // driver validates it before writing anything (-EINVAL, outputs
        // untouched -- kfd_dbg_trap_device_snapshot(), reproduced by
        // SimulatedKfd::debug_device_snapshot), but the daemon cannot: it
        // rewrites snapshot_buf_ptr to its own inline tail before replaying the
        // ioctl (rj_vm.cpp, reconstruct_embedded_pointers), so the driver never
        // sees the null and answers a malformed request with success and a
        // device total. Failing client-side is what keeps the two transports
        // returning the same verdict.
        if (dbg->device_snapshot.snapshot_buf_ptr == 0) {
          return -EINVAL;
        }
        saved_dbg_snapshot_ptr = dbg->device_snapshot.snapshot_buf_ptr;
        saved_dbg_snapshot_count = dbg->device_snapshot.num_devices;
        saved_dbg_snapshot_stride = dbg->device_snapshot.entry_size;
        break;
      case KFD_IOC_DBG_TRAP_GET_QUEUE_SNAPSHOT:
        // Deliberately no null-buffer rejection here, unlike the device op
        // above. The local path answers a null buffer with success when the
        // process has no queues to report and only -EFAULT when it has some
        // (SimulatedKfd::debug_queue_snapshot), and the client cannot know that
        // count before it asks. The verdict is reconstructed on copy-back
        // instead, from the queue total the daemon reports.
        saved_dbg_snapshot_ptr = dbg->queue_snapshot.snapshot_buf_ptr;
        saved_dbg_snapshot_count = dbg->queue_snapshot.num_queues;
        saved_dbg_snapshot_stride = dbg->queue_snapshot.entry_size;
        break;
      case KFD_IOC_DBG_TRAP_QUERY_EXCEPTION_INFO:
        saved_dbg_snapshot_ptr = dbg->query_exception_info.info_ptr;
        saved_dbg_snapshot_count = 1;
        saved_dbg_snapshot_stride = dbg->query_exception_info.info_size;
        break;
      case KFD_IOC_DBG_TRAP_SUSPEND_QUEUES:
        saved_dbg_queue_array_ptr = dbg->suspend_queues.queue_array_ptr;
        saved_dbg_queue_count = dbg->suspend_queues.num_queues;
        break;
      case KFD_IOC_DBG_TRAP_RESUME_QUEUES:
        saved_dbg_queue_array_ptr = dbg->resume_queues.queue_array_ptr;
        saved_dbg_queue_count = dbg->resume_queues.num_queues;
        break;
      default:
        break;
      }
      break;
    }
    default:
      break;
    }
  }

  constexpr size_t prefix = sizeof(RpcHeader) + sizeof(RpcIoctlRequest);
  std::vector<uint8_t> buf(prefix + arg_size);

  std::memcpy(buf.data() + prefix, arg, arg_size);

  if (has_embedded_pointers(request)) {
    auto *args_base = buf.data() + prefix;
    switch (request) {
    case AMDKFD_IOC_SET_CU_MASK: {
      const auto *mask = reinterpret_cast<const kfd_ioctl_set_cu_mask_args *>(args_base);
      const size_t bytes = (std::min(mask->num_cu_mask, 1024u) / 32) * sizeof(uint32_t);
      const size_t offset = buf.size();
      buf.resize(offset + bytes);
      if (copy_ioctl_user_buffer(buf.data() + offset, saved_cu_mask_ptr, bytes) != 0) {
        return -EFAULT;
      }
      break;
    }
    case AMDKFD_IOC_WAIT_EVENTS: {
      auto *wait_args = reinterpret_cast<kfd_ioctl_wait_events_args *>(args_base);
      const auto *events = reinterpret_cast<const void *>(wait_args->events_ptr);
      const size_t inline_size = wait_args->num_events * sizeof(kfd_event_data);
      size_t inline_offset = buf.size();
      buf.resize(inline_offset + inline_size);
      std::memcpy(buf.data() + inline_offset, events, inline_size);
      break;
    }
    case AMDKFD_IOC_MAP_MEMORY_TO_GPU:
    case AMDKFD_IOC_UNMAP_MEMORY_FROM_GPU: {
      auto *map_args = reinterpret_cast<kfd_ioctl_map_memory_to_gpu_args *>(args_base);
      const size_t payload_so_far = buf.size() - sizeof(RpcHeader);
      if (payload_so_far > kMaxPayloadBytes ||
          map_args->n_devices > (kMaxPayloadBytes - payload_so_far) / sizeof(uint32_t)) {
        return -E2BIG;
      }
      const size_t inline_size = static_cast<size_t>(map_args->n_devices) * sizeof(uint32_t);
      size_t inline_offset = buf.size();
      buf.resize(inline_offset + inline_size);
      if (inline_size != 0 && copy_ioctl_user_buffer(buf.data() + inline_offset,
                                                     saved_device_ids_ptr, inline_size) != 0) {
        return -EFAULT;
      }
      break;
    }
    case AMDKFD_IOC_GET_PROCESS_APERTURES_NEW: {
      auto *aperture_args = reinterpret_cast<kfd_ioctl_get_process_apertures_new_args *>(args_base);
      buf.resize(buf.size() + aperture_args->num_of_nodes * sizeof(kfd_process_device_apertures));
      break;
    }
    case AMDKFD_IOC_DBG_TRAP: {
      auto *dbg = reinterpret_cast<kfd_ioctl_dbg_trap_args *>(args_base);
      size_t inline_size = 0;
      switch (dbg->op) {
      case KFD_IOC_DBG_TRAP_ENABLE:
        inline_size =
            std::min(static_cast<size_t>(dbg->enable.rinfo_size), sizeof(kfd_runtime_info));
        break;
      case KFD_IOC_DBG_TRAP_GET_DEVICE_SNAPSHOT:
      case KFD_IOC_DBG_TRAP_GET_QUEUE_SNAPSHOT: {
        // Rewrite the transmitted count, not just the tail length: the daemon
        // recomputes count * entry_size and disconnects any client whose
        // payload does not match it exactly (validate_ioctl_payload). Only the
        // serialized copy is edited — the caller's args keep the original
        // request until the reply overwrites them with the true total.
        //
        // Transmit a compact stride rather than the caller's. entry_size(IN) is
        // documented as the caller's buffer stride and is allowed to exceed the
        // current struct (kfd_ioctl.h), so a caller with wide padding between
        // entries would otherwise reserve -- and make the daemon return -- that
        // padding as wire bytes. Worse, a stride at or above the payload budget
        // left room for no entries at all, and the count-only request that
        // produced would come back as success over an untouched buffer. The
        // daemon fills at this stride; the copy-back scatters each entry into
        // the caller's own wider slot.
        const SnapshotFields snap = snapshot_fields(dbg, dbg->op);
        const uint32_t wire_stride = std::min(*snap.entry_size, snap.struct_size);
        const uint32_t requested = *snap.count;
        const uint32_t entries = clamp_snapshot_entries(requested, wire_stride, arg_size);
        // A single compact entry not fitting would mean kMaxPayloadBytes is
        // smaller than one struct; fail rather than degrade to the count probe.
        if (entries == 0 && requested != 0 && wire_stride != 0) {
          return -ENOMEM;
        }
        *snap.count = entries;
        *snap.entry_size = wire_stride;
        saved_dbg_snapshot_wire_stride = wire_stride;
        inline_size = static_cast<size_t>(entries) * wire_stride;
        break;
      }
      case KFD_IOC_DBG_TRAP_QUERY_EXCEPTION_INFO:
        inline_size = dbg->query_exception_info.info_size;
        break;
      case KFD_IOC_DBG_TRAP_SUSPEND_QUEUES:
        inline_size = static_cast<size_t>(dbg->suspend_queues.num_queues) * sizeof(uint32_t);
        break;
      case KFD_IOC_DBG_TRAP_RESUME_QUEUES:
        inline_size = static_cast<size_t>(dbg->resume_queues.num_queues) * sizeof(uint32_t);
        break;
      default:
        break;
      }
      // QUERY_EXCEPTION_INFO takes info_size straight from the caller, and
      // SUSPEND/RESUME derive theirs from num_queues; none of the three is
      // clamped the way snapshot requests are. Bound them by the same protocol
      // ceiling the daemon enforces, before resize() and the memcpy above run:
      // UINT32_MAX alone still admits a multi-gigabyte allocation, a
      // std::bad_alloc, or a huge read from the caller's buffer, all of which
      // happen before the daemon ever sees the frame and rejects it.
      //
      // Fail rather than clamp. The daemon recomputes the expected tail from
      // the echoed args, so a clamped tail with an unclamped count is a
      // mismatch and drops the connection.
      const size_t payload_so_far = buf.size() - sizeof(RpcHeader);
      if (payload_so_far >= kMaxPayloadBytes || inline_size > kMaxPayloadBytes - payload_so_far) {
        return -E2BIG;
      }
      if (inline_size > 0) {
        const size_t inline_offset = buf.size();
        buf.resize(buf.size() + inline_size);
        if (saved_dbg_queue_array_ptr != 0) {
          std::memcpy(buf.data() + inline_offset,
                      reinterpret_cast<const void *>(saved_dbg_queue_array_ptr), inline_size);
        }
      }
      break;
    }
    default:
      break;
    }
  }

  auto *hdr = reinterpret_cast<RpcHeader *>(buf.data());
  hdr->opcode = RPC_IOCTL;
  hdr->request_id = next_id_++;
  hdr->payload_bytes = static_cast<uint32_t>(buf.size() - sizeof(RpcHeader));
  hdr->result = 0;

  auto *ireq = reinterpret_cast<RpcIoctlRequest *>(buf.data() + sizeof(RpcHeader));
  ireq->ioctl_cmd = static_cast<uint32_t>(request);
  ireq->args_bytes = static_cast<uint32_t>(buf.size() - prefix);

  RpcHeader header{};
  auto *resp = &header;
  PrivateKfdFd received(PrivateKfdFd::Mode::Relocate);
  std::vector<uint8_t> payload;
  // Every reply byte we decline to read leaves the stream misaligned: the next
  // call would parse its header out of this one's remains, silently returning a
  // bogus result and copying stale bytes into caller memory. Kill the connection
  // instead of returning a recoverable-looking error. Any descriptor that rode
  // in on the doomed reply is dropped here — nothing downstream runs to adopt
  // it.
  auto poison_reply = [&] {
    if (request == AMDKFD_IOC_EXPORT_DMABUF) {
      static_cast<kfd_ioctl_export_dmabuf_args *>(arg)->dmabuf_fd = static_cast<uint32_t>(-1);
    }
    return poison_stream();
  };

  PrivateKfdFd target_mem_fd(PrivateKfdFd::Mode::Busy), target_proc_fd(PrivateKfdFd::Mode::Busy);
  // A successful claim can replace SVM policy that FREE cannot restore.
  // Reserve a client slot before sending such a request. Return it to
  // the allocator only when the descriptor is ready to be installed.
  PrivateKfdFd capacity(PrivateKfdFd::Mode::Busy);
  bool replaces_policy = userptr_cpu_address != 0;
  if (request == AMDKFD_IOC_ALLOC_MEMORY_OF_GPU) {
    const auto &alloc = *static_cast<kfd_ioctl_alloc_memory_of_gpu_args *>(arg);
    replaces_policy |= alloc.va_addr == 0
                           ? !potential_host_svm_ranges_.empty() || unbounded_host_svm_policy_
                           : may_have_host_svm_policy_locked(alloc.va_addr, alloc.size);
  } else if (request == AMDKFD_IOC_IPC_IMPORT_HANDLE) {
    replaces_policy = !potential_host_svm_ranges_.empty() || unbounded_host_svm_policy_;
  }
  if (replaces_policy && capacity.pin(sock_) < 0) {
    return transport_errno();
  }
  int allocation_error = 0;
  bool sending = false;
  auto exchange = [&]() -> int {
    // For DBG_TRAP ENABLE, hand the debugger's notifier pipe write-end to the
    // daemon as an SCM_RIGHTS fd. The daemon substitutes it into the ioctl's
    // dbg_fd so the driver can wake the debugger when a wave stops — the same fd
    // the real kernel would receive through the ioctl. KFD_INVALID_FD (0xffffffff)
    // casts to -1 and is not sent.
    int send_fds[3] = {-1, -1, -1};
    size_t num_send_fds = 0;
    if (const auto *dmabuf_fd = ioctl_dmabuf_input_fd(request, arg)) {
      send_fds[num_send_fds++] = static_cast<int>(*dmabuf_fd);
    } else if (request == AMDKFD_IOC_DBG_TRAP) {
      auto *dbg = static_cast<kfd_ioctl_dbg_trap_args *>(arg);
      if (dbg->op == KFD_IOC_DBG_TRAP_ENABLE && static_cast<int>(dbg->enable.dbg_fd) >= 0) {
        if (::fcntl(static_cast<int>(dbg->enable.dbg_fd), F_GETFD) < 0) {
          return transport_errno();
        }
        // The daemon cannot reach the debuggee's address space on its own: it is
        // not the ptrace parent, so process_vm_readv/writev are refused. We are,
        // so open the target's memory here and transfer the authorization along
        // with the notifier. The directory fd pins the identity, so the daemon
        // can tell a target that exited from one whose pid was reused.
        const std::string proc_path = std::format("/proc/{}", dbg->pid);
        auto open_private = [](PrivateKfdFd &owner, int dir, const char *path, int flags) {
          return owner.ensure([&] {
            return host_call(libc_passthrough().openat, ::openat, dir, path, flags | O_CLOEXEC, 0);
          });
        };
        if (open_private(target_proc_fd, AT_FDCWD, proc_path.c_str(), O_RDONLY | O_DIRECTORY) < 0 ||
            open_private(target_mem_fd, target_proc_fd.get(), "mem", O_RDWR) < 0) {
          return transport_errno();
        }
        send_fds[num_send_fds++] = static_cast<int>(dbg->enable.dbg_fd);
        send_fds[num_send_fds++] = target_mem_fd.get();
        send_fds[num_send_fds++] = target_proc_fd.get();
      }
    }
    // A send that fails without putting a byte on the wire is recoverable: the
    // daemon never saw a frame, so the stream is still aligned and the caller just
    // gets the transport errno. A send that stops part way through is not — the
    // daemon is left waiting on the rest of a frame that will never arrive, and
    // will parse our next request as its tail. Those two have to be told apart,
    // hence the byte counts.
    // Cancellation queued before this frame (including while waiting
    // for rpc_mutex_) must leave a healthy published connection intact.
    pthread_testcancel();
    sending = true;
    if (num_send_fds > 0) {
      // sendmsg() on a stream socket may accept only part of the buffer; the
      // ancillary fds ride on the first byte, so a short send is a truncated frame
      // with the descriptors already handed over.
      const auto sent = rpc_send_msg(sock_.get(), buf.data(), buf.size(), send_fds, num_send_fds);
      target_mem_fd = {};
      target_proc_fd = {};
      if (sent > 0 && static_cast<size_t>(sent) != buf.size()) {
        return poison_stream();
      }
      if (sent <= 0) {
        // Preserve the transport errno — e.g. EBADF when the client handed us a
        // closed notifier fd for SCM_RIGHTS — instead of a bare -1, which the
        // interposer would surface as EPERM (-EPERM == -1).
        return transport_errno();
      }
    } else {
      size_t sent = 0;
      if (!rpc_send_exact(sock_.get(), buf.data(), buf.size(), &sent)) {
        if (sent > 0) {
          return poison_stream();
        }
        return transport_errno();
      }
    }

    // Receive response — may include a backing descriptor via SCM_RIGHTS for ALLOC_MEMORY.
    const bool has_backing = request == AMDKFD_IOC_EXPORT_DMABUF ||
                             request == AMDKFD_IOC_ALLOC_MEMORY_OF_GPU ||
                             request == AMDKFD_IOC_IPC_IMPORT_HANDLE;
    const auto bytes =
        has_backing ? receive_backing(sock_.get(), resp, sizeof(header), received, allocation_error,
                                      &capacity, request == AMDKFD_IOC_EXPORT_DMABUF)
                    : rpc_recv_msg(sock_.get(), resp, sizeof(header));

    // The request is already on the wire, so a reply we cannot take delivery of is
    // not a clean failure: EINTR aborts the receive with the daemon's answer still
    // queued, and the next call would read that answer as its own. Terminal, even
    // though the socket itself may still be healthy.
    if (bytes <= 0) {
      return poison_reply();
    }
    // rpc_recv_msg asks for MSG_WAITALL but can still come back short (a signal
    // interrupts the wait), which would leave the rest of the header in the
    // socket and decode result/payload_bytes out of uninitialized stack.
    if (static_cast<size_t>(bytes) != sizeof(RpcHeader)) {
      return poison_reply();
    }

    // kMaxPayloadBytes bounds both directions of the protocol; the daemon
    // enforces it on receive. Enforce it here too so a desynced or corrupted
    // reply header cannot make an interposed ioctl() attempt a multi-GiB
    // allocation and throw std::bad_alloc out of a C entry point.
    if (resp->payload_bytes > kMaxPayloadBytes) {
      return poison_reply();
    }

    if (resp->payload_bytes > 0) {
      payload.resize(resp->payload_bytes);
      // A partial read consumes part of the declared payload and abandons the
      // rest, which is the same misalignment as refusing it outright.
      if (!rpc_recv_exact(sock_.get(), payload.data(), resp->payload_bytes)) {
        return poison_reply();
      }
    }
    return 0;
  };
  auto cleanup = [&] {
    // A native cancellation may bypass destructors. Unlink the stack
    // owner before the outer cleanup retires the socket and RPC lock.
    // Once transmission starts, the peer may be inside a frame or
    // waiting for a delivery decision. Notify any published monitor.
    if (sending) {
      poison_stream();
    }
    received = {};
    capacity = {};
    target_mem_fd = {};
    target_proc_fd = {};
    decltype(buf){}.swap(buf);
    decltype(payload){}.swap(payload);
  };
  const int exchanged = guard.allow(exchange, cleanup);
  if (exchanged != 0) {
    return exchanged;
  }
  // The socket daemon defers the policy change until the descriptor is
  // installed. Report the decision before any other RPC on this session.
  uint32_t export_flags = 0;
  int export_error = 0;
  auto finish_delivery = [&](RpcOpcode decision) {
    return guard.allow(
        [&] {
          RpcHeader reply{};
          if (!confirm_delivery(hdr->request_id, decision, reply)) {
            return false;
          }
          if (request != AMDKFD_IOC_EXPORT_DMABUF || decision == RPC_ABORT_ALLOCATION) {
            return reply.payload_bytes == 0 && reply.result == 0;
          }
          if (reply.result < 0) {
            export_error = reply.result;
            return reply.payload_bytes == 0;
          }
          return reply.result == 0 && reply.payload_bytes == sizeof(export_flags) &&
                 rpc_recv_exact(sock_.get(), &export_flags, sizeof(export_flags));
        },
        cleanup);
  };
  const bool staged = resp->opcode == RPC_ACCEPT_ALLOCATION;
  uint64_t ipc_size = 0;
  if (request == AMDKFD_IOC_IPC_IMPORT_HANDLE && resp->result == 0) {
    // A shrink-sealed external file can grow after IPC export. Only
    // the daemon's immutable reservation can authorize eviction.
    if (!staged || payload.size() != arg_size + sizeof(ipc_size)) {
      return poison_reply();
    }
    std::memcpy(&ipc_size, payload.data() + arg_size, sizeof(ipc_size));
    const auto *in = static_cast<const kfd_ioctl_ipc_import_handle_args *>(arg);
    if (!ipc_size || ipc_size > UINT64_MAX - in->va_addr) {
      return poison_reply();
    }
    payload.resize(arg_size);
  }
  if (staged && (resp->request_id != hdr->request_id || resp->reserved != 0 || resp->result != 0 ||
                 (request != AMDKFD_IOC_ALLOC_MEMORY_OF_GPU &&
                  request != AMDKFD_IOC_IPC_IMPORT_HANDLE && request != AMDKFD_IOC_EXPORT_DMABUF) ||
                 payload.size() != arg_size || (received.get() < 0 && !allocation_error))) {
    return poison_reply();
  }
  if (allocation_error && resp->result == 0) {
    if (request == AMDKFD_IOC_EXPORT_DMABUF) {
      static_cast<kfd_ioctl_export_dmabuf_args *>(arg)->dmabuf_fd = static_cast<uint32_t>(-1);
    }
    if (!staged || !finish_delivery(RPC_ABORT_ALLOCATION)) {
      return poison_reply();
    }
    return -allocation_error;
  }
  if (request == AMDKFD_IOC_EXPORT_DMABUF && resp->result == 0) {
    if (received.get() < 0) {
      return poison_reply();
    }
    if (staged) {
      if (!finish_delivery(RPC_ACCEPT_ALLOCATION)) {
        return poison_reply();
      }
      if (export_error) {
        static_cast<kfd_ioctl_export_dmabuf_args *>(arg)->dmabuf_fd = static_cast<uint32_t>(-1);
        return export_error;
      }
    } else {
      if (payload.size() != arg_size + sizeof(export_flags)) {
        return poison_reply();
      }
      std::memcpy(&export_flags, payload.data() + arg_size, sizeof(export_flags));
    }
    if (exported_buffer) {
      exported_buffer->mapping_flags = export_flags;
    }
  }
  if (resp->payload_bytes > 0) {
    size_t copy_size = std::min(arg_size, static_cast<size_t>(resp->payload_bytes));
    std::memcpy(arg, payload.data(), copy_size);

    // Restore original client-side pointers that were overwritten by the
    // daemon's response (daemon rewrites them to point at its own buffer).
    if (has_embedded_pointers(request)) {
      switch (request) {
      case AMDKFD_IOC_SET_CU_MASK:
        static_cast<kfd_ioctl_set_cu_mask_args *>(arg)->cu_mask_ptr = saved_cu_mask_ptr;
        break;
      case AMDKFD_IOC_WAIT_EVENTS:
        static_cast<kfd_ioctl_wait_events_args *>(arg)->events_ptr = saved_events_ptr;
        break;
      case AMDKFD_IOC_GET_PROCESS_APERTURES_NEW:
        static_cast<kfd_ioctl_get_process_apertures_new_args *>(arg)
            ->kfd_process_device_apertures_ptr = saved_apertures_ptr;
        break;
      case AMDKFD_IOC_MAP_MEMORY_TO_GPU:
      case AMDKFD_IOC_UNMAP_MEMORY_FROM_GPU:
        static_cast<kfd_ioctl_map_memory_to_gpu_args *>(arg)->device_ids_array_ptr =
            saved_device_ids_ptr;
        break;
      case AMDKFD_IOC_DBG_TRAP: {
        auto *dbg = static_cast<kfd_ioctl_dbg_trap_args *>(arg);
        switch (saved_dbg_op) {
        case KFD_IOC_DBG_TRAP_ENABLE:
          dbg->enable.rinfo_ptr = saved_dbg_rinfo_ptr;
          break;
        case KFD_IOC_DBG_TRAP_GET_DEVICE_SNAPSHOT:
        case KFD_IOC_DBG_TRAP_GET_QUEUE_SNAPSHOT: {
          const SnapshotFields snap = snapshot_fields(dbg, saved_dbg_op);
          *snap.buf_ptr = saved_dbg_snapshot_ptr;
          // The count and entry_size are inputs the request rewrote to the
          // compact wire values, and the daemon echoes back whatever it was
          // sent. On success that echo is the answer (the true total and the
          // bytes filled), but on failure it would hand the caller our internal
          // values instead of leaving the inputs alone: libhsakmt's UINT32_MAX
          // probe comes back as the 4096 clamp and its stride as the struct
          // size. The local path validates before writing any output
          // (SimulatedKfd::debug_device_snapshot), so a failed op leaves both
          // fields exactly as the caller set them; match that.
          if (resp->result != 0) {
            *snap.count = saved_dbg_snapshot_count;
            *snap.entry_size = saved_dbg_snapshot_stride;
            break;
          }
          // The queue op does not reject a null output buffer on the request
          // path, because whether one is required depends on the queue total
          // only the driver knows. Now that the total is back, apply the local
          // path's verdict: entries to report and nowhere to put them is
          // -EFAULT, no entries is success (SimulatedKfd::debug_queue_snapshot).
          if (saved_dbg_op == KFD_IOC_DBG_TRAP_GET_QUEUE_SNAPSHOT && saved_dbg_snapshot_ptr == 0 &&
              saved_dbg_snapshot_count > 0 && *snap.count > 0) {
            resp->result = -EFAULT;
          }
          break;
        }
        case KFD_IOC_DBG_TRAP_QUERY_EXCEPTION_INFO:
          dbg->query_exception_info.info_ptr = saved_dbg_snapshot_ptr;
          break;
        case KFD_IOC_DBG_TRAP_SUSPEND_QUEUES:
          dbg->suspend_queues.queue_array_ptr = saved_dbg_queue_array_ptr;
          break;
        case KFD_IOC_DBG_TRAP_RESUME_QUEUES:
          dbg->resume_queues.queue_array_ptr = saved_dbg_queue_array_ptr;
          break;
        default:
          break;
        }
        break;
      }
      default:
        break;
      }
    }

    if (has_embedded_pointers(request) && resp->payload_bytes > arg_size) {
      size_t extra = resp->payload_bytes - arg_size;
      switch (request) {
      case AMDKFD_IOC_WAIT_EVENTS: {
        auto *wait_args = static_cast<kfd_ioctl_wait_events_args *>(arg);
        std::memcpy(reinterpret_cast<void *>(wait_args->events_ptr), payload.data() + arg_size,
                    std::min(wait_args->num_events * sizeof(kfd_event_data), extra));
        break;
      }
      case AMDKFD_IOC_GET_PROCESS_APERTURES_NEW: {
        auto *aperture_args = static_cast<kfd_ioctl_get_process_apertures_new_args *>(arg);
        std::memcpy(
            reinterpret_cast<void *>(aperture_args->kfd_process_device_apertures_ptr),
            payload.data() + arg_size,
            std::min(aperture_args->num_of_nodes * sizeof(kfd_process_device_apertures), extra));
        break;
      }
      case AMDKFD_IOC_DBG_TRAP: {
        auto *dbg = static_cast<kfd_ioctl_dbg_trap_args *>(arg);
        void *dst = nullptr;
        size_t copy_len = 0;
        switch (saved_dbg_op) {
        case KFD_IOC_DBG_TRAP_ENABLE:
          // Only propagate runtime-info bytes on success; a failed op (e.g.
          // -EBADF from a rejected notifier fd) must not mutate caller memory
          // or dereference the saved output pointer, matching local mode.
          if (resp->result == 0) {
            dst = reinterpret_cast<void *>(saved_dbg_rinfo_ptr);
            copy_len = std::min(static_cast<size_t>(saved_dbg_rinfo_size),
                                std::min(static_cast<size_t>(dbg->enable.rinfo_size), extra));
          }
          break;
        case KFD_IOC_DBG_TRAP_GET_DEVICE_SNAPSHOT:
        case KFD_IOC_DBG_TRAP_GET_QUEUE_SNAPSHOT: {
          // Only propagate snapshot bytes on success; a failed op (e.g. -ENOSYS)
          // must not mutate caller memory or dereference the saved output
          // pointer.
          if (resp->result != 0) {
            break;
          }
          // The device op's request path rejects a null output buffer with
          // -EINVAL, and the queue op's reply path above turns a null with
          // entries to report into -EFAULT. A null that reaches here is
          // therefore a queue snapshot with nothing to report, which writes
          // nothing anyway — but keep the guard so the memcpy below can never
          // run through a null pointer if either check moves.
          if (saved_dbg_snapshot_ptr == 0) {
            break;
          }
          // Replay the driver's write pattern instead of bulk-copying the tail.
          // amdkfd fills min(count(IN), true total) entries, writing
          // entry_size(OUT) bytes at entry_size(IN) stride, and leaves the rest
          // of the caller's buffer alone — both the entries past the total and,
          // when the caller's stride is wider than the current struct, the
          // padding inside each entry. A bulk copy of the declared capacity
          // would instead zero all of that (the request tail is sent empty, so
          // the daemon fills only what it enumerates), diverging from what
          // SimulatedKfd writes on the local path. It would also trust
          // count(IN) as a real allocation size, which callers are entitled to
          // oversize.
          //
          // count(IN) is the caller's declared capacity in entries, so capping
          // the loop at it is the same bound the driver applies; the per-entry
          // `extra` test additionally refuses to read past the tail the daemon
          // actually sent.
          if (saved_dbg_snapshot_stride == 0 || saved_dbg_snapshot_wire_stride == 0) {
            break;
          }
          const SnapshotFields snap = snapshot_fields(dbg, saved_dbg_op);
          const uint32_t entries = std::min(saved_dbg_snapshot_count, *snap.count);
          // Two pitches: the tail is packed at the stride we transmitted, the
          // caller's buffer is laid out at the stride it declared.
          const size_t src_stride = saved_dbg_snapshot_wire_stride;
          const size_t dst_stride = saved_dbg_snapshot_stride;
          // entry_size(OUT) is the daemon's word, not ours. The local path
          // clamps it to the struct it actually fills, so apply the same bound
          // here: an inflated value would pull the neighbouring entries' bytes
          // into the padding the caller's wider stride leaves between entries.
          const size_t written = std::min<size_t>(std::min(*snap.entry_size, snap.struct_size),
                                                  std::min(src_stride, dst_stride));
          // A zero-width entry writes nothing, so the loop has nothing to do —
          // and the `src + written > extra` bound below degenerates into a bare
          // offset test that lets a daemon-reported entry_size(OUT) of 0 spin
          // the loop over the whole tail forming out-of-range destination
          // pointers (UB) for no effect.
          if (written == 0) {
            break;
          }
          auto *snapshot_out = reinterpret_cast<uint8_t *>(saved_dbg_snapshot_ptr);
          for (uint32_t i = 0; i < entries; ++i) {
            const size_t src = static_cast<size_t>(i) * src_stride;
            const size_t dst_offset = static_cast<size_t>(i) * dst_stride;
            if (src + written > extra) {
              break;
            }
            std::memcpy(snapshot_out + dst_offset, payload.data() + arg_size + src, written);
          }
          break;
        }
        case KFD_IOC_DBG_TRAP_QUERY_EXCEPTION_INFO:
          if (resp->result == 0) {
            dst = reinterpret_cast<void *>(saved_dbg_snapshot_ptr);
            copy_len = std::min(static_cast<size_t>(saved_dbg_snapshot_stride), extra);
          }
          break;
        case KFD_IOC_DBG_TRAP_SUSPEND_QUEUES:
        case KFD_IOC_DBG_TRAP_RESUME_QUEUES:
          // KFD returns a non-negative queue count on success and annotates
          // every requested ID with ERROR/INVALID status bits in the same
          // caller-owned array.
          if (resp->result >= 0) {
            dst = reinterpret_cast<void *>(saved_dbg_queue_array_ptr);
            copy_len =
                std::min(static_cast<size_t>(saved_dbg_queue_count) * sizeof(uint32_t), extra);
          }
          break;
        default:
          break;
        }
        if (dst != nullptr && copy_len > 0) {
          std::memcpy(dst, payload.data() + arg_size, copy_len);
        }
        break;
      }
      default:
        break;
      }
    }
  }

  // Daemon reservations exclude each other. After acceptance, an
  // overlap proves that another session already freed the old handle.
  // Retire its whole backing and view history, including aliases.
  auto retire_overlaps = [&](uint64_t va, uint64_t size) {
    if (!va || !size) {
      return;
    }
    const auto overlaps = [=](const AllocRange &old) {
      return va >= old.va ? va - old.va < old.size : old.va - va < size;
    };
    for (;;) {
      auto stale = std::ranges::find_if(alloc_ranges_, overlaps);
      if (stale == alloc_ranges_.end()) {
        break;
      }
      forget_allocation(stale->handle);
    }
  };
  auto register_allocation = [&](uint64_t handle, uint64_t va_addr, uint64_t size) {
    received.set_mode(PrivateKfdFd::Mode::Relocate);
    const size_t pages = size ? (size - 1) / ::getpagesize() + 1 : 0;
    retire_overlaps(va_addr, size);
    forget_allocation(handle);
    handle_backings_.emplace(handle, Backing{std::move(received), pages, va_addr, {}, {}});
    if (va_addr != 0 && size > 0) {
      alloc_ranges_.push_back({va_addr, size, handle});
    }
  };

  auto promote_userptr = [&](uint64_t va_addr, uint64_t size, int backing_fd) {
    auto *va = reinterpret_cast<void *>(va_addr);
    auto length = static_cast<size_t>(size);
    if (const int rc = round_copy_span(va_addr, length, backing_fd); rc != 0) {
      return rc;
    }

    void *mapped = MAP_FAILED;
    {
      auto host_lock = host_mapping_lock().lock_exclusive();
      const int prot = userptr_protection(va_addr, length);
      if (prot < 0) {
        return prot;
      }
      const int copied = copy_resident_pages_to_backing(va, length, backing_fd);
      if (copied != 0) {
        return copied;
      }
      mapped = safe_mmap(va, length, prot, MAP_SHARED | MAP_FIXED, backing_fd, 0);
      if (mapped == MAP_FAILED) {
        return -errno;
      }
    }
    if (promoted) {
      *promoted = true;
    }
    syscall(SYS_madvise, mapped, length, MADV_POPULATE_WRITE);
    return 0;
  };

  // Store backing descriptor received from ALLOC_MEMORY for use in the subsequent mmap().
  // Also register the address range for anonymous MAP_FIXED interception.
  if (request == AMDKFD_IOC_ALLOC_MEMORY_OF_GPU && resp->result == 0) {
    auto *alloc_args = static_cast<kfd_ioctl_alloc_memory_of_gpu_args *>(arg);
    if (const int fd = received.set_mode(PrivateKfdFd::Mode::Busy); fd >= 0) {
      if (alloc_args->flags & KFD_IOC_ALLOC_MEM_FLAGS_USERPTR) {
        const int rc = promote_userptr(userptr_cpu_address, alloc_args->size, fd);
        if (rc != 0) {
          // The daemon already allocated the BO. Undo that allocation before
          // publishing any client state or returning a disconnected snapshot.
          received = {};
          alloc_args->handle = 0;
          alloc_args->mmap_offset = userptr_cpu_address;
          if (!finish_delivery(RPC_ABORT_ALLOCATION)) {
            return poison_stream();
          }
          return rc;
        }
      }
      if (userptr_cpu_address) {
        forget_view(userptr_cpu_address, alloc_args->size);
      }
      if (staged && !finish_delivery(RPC_ACCEPT_ALLOCATION)) {
        alloc_args->handle = 0;
        return poison_reply();
      }
      if (alloc_args->flags & KFD_IOC_ALLOC_MEM_FLAGS_USERPTR) {
        (void)send_host_vma_replaced_locked(userptr_cpu_address, alloc_args->size,
                                            alloc_args->handle);
      }
      register_allocation(alloc_args->handle, alloc_args->va_addr, alloc_args->size);
    }
    // A later FREE may leave a host-backed tombstone. USERPTR's CPU VMA can
    // differ from the GPU VA returned by the daemon.
    remember_host_svm_range_locked(alloc_args->va_addr, alloc_args->size);
    if (alloc_args->flags & KFD_IOC_ALLOC_MEM_FLAGS_USERPTR) {
      remember_host_svm_range_locked(userptr_cpu_address, alloc_args->size);
    }
  }

  if (request == AMDKFD_IOC_IPC_IMPORT_HANDLE && resp->result == 0) {
    auto *import_args = static_cast<kfd_ioctl_ipc_import_handle_args *>(arg);
    if (const int fd = received.set_mode(PrivateKfdFd::Mode::Busy); fd >= 0) {
      if (staged && !finish_delivery(RPC_ACCEPT_ALLOCATION)) {
        import_args->handle = 0;
        return poison_reply();
      }
      // Imported views can also be freed while their client VA remains mapped.
      remember_host_svm_range_locked(import_args->va_addr, ipc_size);
      register_allocation(import_args->handle, import_args->va_addr, ipc_size);
    }
  }

  if (request == AMDKFD_IOC_EXPORT_DMABUF && resp->result == 0) {
    auto *export_args = static_cast<kfd_ioctl_export_dmabuf_args *>(arg);
    if (exported_buffer) {
      exported_buffer->fd = std::move(received);
      export_args->dmabuf_fd = exported_buffer->fd.get();
    } else {
      export_args->dmabuf_fd = received.release();
    }
  }

  if (request == AMDKFD_IOC_FREE_MEMORY_OF_GPU && resp->result == 0) {
    forget_allocation(static_cast<kfd_ioctl_free_memory_of_gpu_args *>(arg)->handle);
  }

  if (new_host_svm_range && resp->result == 0) {
    remember_host_svm_range_locked(new_host_svm_range->first, new_host_svm_range->second);
  }

  return resp->result;
}

void *RemoteDriver::mmap(void *addr, size_t length, int prot, int flags, off_t offset) {
  return mmap(addr, length, prot, flags, offset, {});
}

void *RemoteDriver::mmap(void *addr, size_t length, int prot, int flags, off_t offset,
                         const std::function<std::shared_ptr<LinuxKfd>()> &current_local_driver) {
  DeferCancellation guard;
  std::lock_guard lock(rpc_mutex_);
  BorrowBacking socket(sock_);
  // Same fail-closed contract as send_ioctl(), and for the same reason: a
  // poisoned stream would hand back some other exchange's result. Answering with
  // a local anonymous mapping instead would be worse than failing — the daemon
  // has no matching mapping, so the GPU would fault on memory the client
  // believes is shared. Tested under rpc_mutex_ so a thread that blocked on the
  // lock cannot proceed against a connection poisoned while it waited.
  if (protocol_failed_.load(std::memory_order_acquire)) {
    errno = EPROTO;
    return MAP_FAILED;
  }

  // Send the mmap RPC so the daemon creates its own mapping for GPU simulation.
  PrivateKfdFd reply_fd;
  int allocation_error = 0;
  const uint32_t id = next_id_;
  uint64_t first_new_page = 0;
  int rc = send_mmap(addr, length, prot, flags, offset, reply_fd, allocation_error, first_new_page);
  if (rc != 0) {
    // send_mmap() reports a negative errno, but only its transport failures
    // leave errno set as a side effect; the poison paths and the daemon's own
    // result do not, so without this the caller would read whatever errno this
    // thread last happened to set. The call that TRIPS the poison comes through
    // here, not through the fail-fast check above, so this is the one that has
    // to make -EPROTO visible.
    //
    // Unconditional, with no sentinel to exempt: transport_errno() guarantees
    // every negative return is a real errno, so -1 means EPERM and is
    // translated like any other. A positive rc cannot come from the daemon's
    // reply (its result is 0 or negative), so treat it as the desync it is.
    errno = rc < 0 ? -rc : EPROTO;
    return MAP_FAILED;
  }

  // Settle the initial view before sending a host change or any other
  // request. A failed mapping leaves the backing eligible for a retry.
  const bool check_only = first_new_page & RpcMmapResponse::kCheckOnly;
  first_new_page &= ~RpcMmapResponse::kCheckOnly;
  const auto settle = [&](void *mapped) {
    if (first_new_page) {
      const int saved = errno;
      RpcHeader reply{};
      auto decision = mapped == MAP_FAILED ? RPC_ABORT_ALLOCATION : RPC_ACCEPT_ALLOCATION;
      if (!confirm_delivery(id, decision, reply) || reply.payload_bytes || reply.result) {
        // A completed MAP_FIXED is irreversible. Retain it and close the
        // protocol stream so cleanup never authorizes a second copy.
        poison_stream();
      }
      errno = saved;
    }
    return mapped;
  };
  std::span<const std::pair<size_t, size_t>> exposed_pages, replaced_pages;
  uint64_t reservation = 0;
  const auto map_client = [&](int mapping_flags, int mapping_fd, bool preserve_host_pages) {
    void *mapped = MAP_FAILED;
    const auto bare_mapping_change = [&] {
      auto host_lock = host_mapping_lock().lock_exclusive();
      if (check_only) {
        // Local exposure through other aliases cannot prove that the
        // CPU reservation was replaced. Use only the original pages.
        const int conflict =
            check_preview(reinterpret_cast<uint64_t>(addr), first_new_page - 1,
                          (length - 1) / ::getpagesize() + 1, replaced_pages, mapping_fd);
        if (conflict) {
          errno = -conflict;
          return false;
        }
      }
      if (preserve_host_pages) {
        mapped = replace_render_mapping(addr, length, mapping_flags, mapping_fd, reservation,
                                        first_new_page - 1, exposed_pages, replaced_pages);
      } else {
        mapped = safe_mmap(addr, length, PROT_READ | PROT_WRITE, mapping_flags, mapping_fd, 0);
      }
      return mapped != MAP_FAILED;
    };
    if ((flags & MAP_FIXED) && addr) {
      const std::array replaced{
          std::pair{reinterpret_cast<uint64_t>(addr), static_cast<uint64_t>(length)}};
      if (auto local = current_local_driver ? current_local_driver() : nullptr) {
        local->run_host_vma_replacement(replaced, bare_mapping_change);
      } else {
        (void)bare_mapping_change();
      }
    } else {
      (void)bare_mapping_change();
    }
    if (mapped != MAP_FAILED) {
      const auto target = reinterpret_cast<uint64_t>(mapped);
      forget_view(target, length);
      const uint64_t handle = static_cast<uint64_t>(offset) >> 12;
      if (handle_backings_.contains(handle)) {
        const size_t page = ::getpagesize();
        expose_view({target / page, (target + length - 1) / page + 1, 0, handle});
      }
    }
    settle(mapped);
    if (mapped != MAP_FAILED && (flags & MAP_FIXED) && addr &&
        !protocol_failed_.load(std::memory_order_acquire)) {
      (void)send_host_vma_replaced_locked(reinterpret_cast<uint64_t>(addr), length);
    }
    return mapped;
  };

  // Resolve the memfd for this allocation: prefer the mmap response fd, fall
  // back to the stored ALLOC_MEMORY fd (same underlying file, different fd).
  std::optional<BorrowBacking> stored;
  int mapping_backing = reply_fd.get();
  uint64_t type = static_cast<uint64_t>(offset) & (0x3ULL << 62);
  // The daemon knows whether any session granted device access. Only
  // the session holding the accepted backing can supply initial host bytes.
  bool preserve_host_pages = false;
  if (type == 0) {
    uint64_t handle = static_cast<uint64_t>(offset) >> 12;
    if (auto it = handle_backings_.find(handle); it != handle_backings_.end()) {
      if (it->second.aliases == Backing::UnknownDestination) {
        errno = EAGAIN;
        return settle(MAP_FAILED);
      }
      preserve_host_pages = first_new_page != 0 && !check_only;
      exposed_pages = it->second.exposed_pages;
      replaced_pages = it->second.replaced_pages;
      reservation = it->second.reservation;
      if (mapping_backing < 0 || first_new_page) {
        // A protected snapshot or a file identity check may need
        // the last spare slot. Return the redundant RPC alias first.
        mapping_backing = stored.emplace(it->second.file).get();
        reply_fd = {};
      }
    }
  }
  if (mapping_backing >= 0) {
    if (check_memory_backing_size(mapping_backing, length) != 0) {
      return settle(MAP_FAILED);
    }

    // Map the per-allocation backing through its adapter, then use
    // MADV_POPULATE_WRITE to pre-fault pages. This surfaces any shmem ENOSPC
    // as errno rather than deferred SIGBUS on page fault.
    int mflags = MAP_SHARED;
    if (flags & MAP_FIXED) {
      mflags |= MAP_FIXED;
    }
    auto *mapped = map_client(mflags, mapping_backing, preserve_host_pages);
    if (mapped != MAP_FAILED) {
      syscall(SYS_madvise, mapped, length, MADV_POPULATE_WRITE);
    }
    if (mapped != MAP_FAILED && rocjitsu::kmd::is_device_memory_backing(mapping_backing)) {
      syscall(SYS_madvise, mapped, length, MADV_DONTDUMP);
    }

    return mapped;
  }

  if (allocation_error || type == 0) {
    // An ordinary allocation can never be replaced by unshared memory,
    // even when another session temporarily held its backing unavailable.
    errno = allocation_error ? allocation_error : EAGAIN;
    return settle(MAP_FAILED);
  }
  // No backing descriptor — anonymous fallback for doorbell/event pages.
  int mflags = MAP_ANONYMOUS | MAP_PRIVATE;
  if (flags & MAP_FIXED) {
    mflags |= MAP_FIXED;
  }
  return map_client(mflags, -1, false);
}

int RemoteDriver::munmap(void *addr, size_t length) { return munmap(addr, length, {}); }

int RemoteDriver::munmap(void *addr, size_t length,
                         const std::function<std::shared_ptr<LinuxKfd>()> &current_local_driver) {
  DeferCancellation guard;
  std::lock_guard lock(rpc_mutex_);
  BorrowBacking socket(sock_);
  // Fail closed on a poisoned stream rather than unmapping on the strength of a
  // reply that belongs to some other exchange.
  if (protocol_failed_.load(std::memory_order_acquire)) {
    return -EPROTO;
  }

  RpcMunmapRequest req = {};
  req.addr = reinterpret_cast<uint64_t>(addr);
  req.length = length;

  RpcHeader hdr = {};
  hdr.opcode = RPC_MUNMAP;
  hdr.request_id = next_id_++;
  hdr.payload_bytes = sizeof(req);

  uint8_t send_buffer[sizeof(hdr) + sizeof(req)];
  std::memcpy(send_buffer, &hdr, sizeof(hdr));
  std::memcpy(send_buffer + sizeof(hdr), &req, sizeof(req));

  size_t sent = 0;
  if (!rpc_send_exact(sock_.get(), send_buffer, sizeof(send_buffer), &sent)) {
    // A frame the daemon only half received is terminal; a frame that never
    // started is just a failed call on a still-aligned stream.
    if (sent > 0) {
      return poison_stream();
    }
    return transport_errno();
  }

  RpcHeader resp = {};
  // The request is on the wire, so any reply we do not consume whole — abandoned
  // outright or read part way — leaves the daemon's answer, or the tail of it,
  // waiting to be misparsed as the next call's header.
  if (!rpc_recv_exact(sock_.get(), &resp, sizeof(resp))) {
    return poison_stream();
  }
  if (resp.opcode != hdr.opcode || resp.request_id != hdr.request_id || resp.reserved != 0 ||
      resp.payload_bytes != 0 || resp.result > 0) {
    return poison_stream();
  }

  if (resp.result == 0) {
    // A local doorbell guard can refuse the unmap without invoking the callback.
    int host_result = -EPERM;
    const auto bare_mapping_change = [&] {
      auto host_lock = host_mapping_lock().lock_exclusive();
      host_result = syscall(SYS_munmap, addr, length) == 0 ? 0 : -errno;
      return host_result == 0;
    };
    const std::array replaced{
        std::pair{reinterpret_cast<uint64_t>(addr), static_cast<uint64_t>(length)}};
    if (auto local = current_local_driver ? current_local_driver() : nullptr) {
      local->run_host_vma_replacement(replaced, bare_mapping_change);
    } else {
      (void)bare_mapping_change();
    }
    if (host_result != 0) {
      return host_result;
    }
    forget_view(replaced[0].first, replaced[0].second);
    (void)send_host_vma_replaced_locked(replaced[0].first, replaced[0].second);
  }

  return resp.result;
}

int RemoteDriver::send_host_vma_replaced_locked(uint64_t address, uint64_t length,
                                                uint64_t preserve_userptr_handle) {
  if (protocol_failed_.load(std::memory_order_acquire)) {
    return -EPROTO;
  }
  RpcHostVmaReplacedRequest request{
      .addr = address, .length = length, .preserve_userptr_handle = preserve_userptr_handle};
  RpcHeader header{};
  header.opcode = RPC_HOST_VMA_REPLACED;
  header.request_id = next_id_++;
  header.payload_bytes = sizeof(request);
  uint8_t frame[sizeof(header) + sizeof(request)];
  std::memcpy(frame, &header, sizeof(header));
  std::memcpy(frame + sizeof(header), &request, sizeof(request));
  if (!rpc_send_exact(sock_.get(), frame, sizeof(frame))) {
    return poison_stream();
  }
  RpcHeader response{};
  if (!rpc_recv_exact(sock_.get(), &response, sizeof(response)) ||
      response.opcode != header.opcode || response.request_id != header.request_id ||
      response.reserved != 0 || response.payload_bytes != 0 || response.result != 0) {
    return poison_stream();
  }
  return 0;
}

int RemoteDriver::gem_va_preflight(uint64_t drm_file_id, uint64_t va_address, uint64_t map_size) {
  DeferCancellation guard;
  std::lock_guard lock(rpc_mutex_);
  return send_gem_va_locked(RPC_GEM_VA_PREFLIGHT, nullptr, drm_file_id, va_address, 0, map_size, 0);
}

int RemoteDriver::gem_va_map(const WithBackingFd &with_backing_fd, uint64_t drm_file_id,
                             uint64_t va_address, uint64_t offset_in_bo, uint64_t map_size,
                             uint32_t alloc_flags, bool replace) {
  DeferCancellation guard;
  std::lock_guard lock(rpc_mutex_);
  return send_gem_va_locked(replace ? RPC_GEM_VA_REPLACE : RPC_GEM_VA_MAP, &with_backing_fd,
                            drm_file_id, va_address, offset_in_bo, map_size, alloc_flags);
}

int RemoteDriver::gem_va_unmap(uint64_t drm_file_id, uint64_t va_address, uint64_t map_size) {
  DeferCancellation guard;
  std::lock_guard lock(rpc_mutex_);
  return send_gem_va_locked(RPC_GEM_VA_UNMAP, nullptr, drm_file_id, va_address, 0, map_size, 0);
}

int RemoteDriver::query_mtype_for_testing(uint64_t va_address) {
  DeferCancellation guard;
  std::lock_guard lock(rpc_mutex_);
  BorrowBacking socket(sock_);
  return query_locked(RPC_QUERY_MTYPE, va_address);
}

int RemoteDriver::query_locked(RpcOpcode opcode, uint64_t key) {
  if (protocol_failed_.load(std::memory_order_acquire)) {
    return -EPROTO;
  }
  if (sock_.get() < 0) {
    return -ENODEV;
  }
  static_assert(sizeof(key) == sizeof(RpcQueryMtypeRequest));
  const uint64_t request = key;
  RpcHeader header{};
  header.opcode = opcode;
  header.request_id = next_id_++;
  header.payload_bytes = sizeof(request);
  uint8_t frame[sizeof(header) + sizeof(request)];
  std::memcpy(frame, &header, sizeof(header));
  std::memcpy(frame + sizeof(header), &request, sizeof(request));
  size_t sent = 0;
  if (!rpc_send_exact(sock_.get(), frame, sizeof(frame), &sent)) {
    return sent > 0 ? poison_stream() : transport_errno();
  }
  RpcHeader response{};
  if (!rpc_recv_exact(sock_.get(), &response, sizeof(response)) ||
      response.opcode != header.opcode || response.request_id != header.request_id ||
      response.reserved != 0 || response.payload_bytes != 0 || response.result < -4095 ||
      response.result >
          (opcode == RPC_CHECK_ALLOCATION ? 1 : static_cast<int>(amdgpu::Mtype::NT))) {
    return poison_stream();
  }
  return response.result;
}

void RemoteDriver::retire_gem_va(uint64_t drm_file_id, uint64_t va_address, uint64_t map_size) {
  DeferCancellation guard;
  std::lock_guard rpc(rpc_mutex_);
  {
    std::lock_guard state(wait_mutex_);
    if (closing_.load(std::memory_order_acquire)) {
      return;
    }
    retiring_va_ = true;
  }
  (void)send_gem_va_locked(RPC_GEM_VA_UNMAP, nullptr, drm_file_id, va_address, 0, map_size, 0);
  std::lock_guard state(wait_mutex_);
  retiring_va_ = false;
}

int RemoteDriver::send_gem_va_locked(uint32_t operation, const WithBackingFd *with_backing_fd,
                                     uint64_t drm_file_id, uint64_t va_address,
                                     uint64_t offset_in_bo, uint64_t map_size,
                                     uint32_t alloc_flags) {
  BorrowBacking socket(sock_);
  if (protocol_failed_.load(std::memory_order_acquire)) {
    return -EPROTO;
  }
  if (sock_.get() < 0) {
    return -ENODEV;
  }

  RpcGemVaRequest request{.operation = operation,
                          .alloc_flags = alloc_flags,
                          .drm_file_id = drm_file_id,
                          .va_address = va_address,
                          .map_size = map_size,
                          .offset_in_bo = offset_in_bo};
  RpcHeader header{};
  header.opcode = RPC_GEM_VA;
  header.request_id = next_id_++;
  header.payload_bytes = sizeof(request);
  uint8_t frame[sizeof(header) + sizeof(request)];
  std::memcpy(frame, &header, sizeof(header));
  std::memcpy(frame + sizeof(header), &request, sizeof(request));

  size_t sent = 0;
  if (operation == RPC_GEM_VA_MAP || operation == RPC_GEM_VA_REPLACE) {
    if (with_backing_fd == nullptr || !*with_backing_fd) {
      return -EBADF;
    }
    ssize_t first = -1;
    do {
      first = (*with_backing_fd)([&](int backing_fd) {
        if (backing_fd < 0) {
          errno = EBADF;
          return ssize_t{-1};
        }
        return rpc_send_msg(sock_.get(), frame, sizeof(frame), &backing_fd, 1);
      });
    } while (first < 0 && errno == EINTR);
    if (first <= 0) {
      return transport_errno();
    }
    sent = static_cast<size_t>(first);
    if (sent < sizeof(frame) && !rpc_send_exact(sock_.get(), frame + sent, sizeof(frame) - sent)) {
      return poison_stream();
    }
  } else if (!rpc_send_exact(sock_.get(), frame, sizeof(frame), &sent)) {
    return sent > 0 ? poison_stream() : transport_errno();
  }

  RpcHeader response{};
  if (!rpc_recv_exact(sock_.get(), &response, sizeof(response)) ||
      response.opcode != header.opcode || response.request_id != header.request_id ||
      response.reserved != 0 || response.payload_bytes != 0 || response.result > 0) {
    return poison_stream();
  }
  return response.result;
}

void RemoteDriver::remember_host_svm_range_locked(uint64_t address, uint64_t length) noexcept {
  if (length == 0) {
    return;
  }
  if (length > UINT64_MAX - address) {
    unbounded_host_svm_policy_ = true;
    return;
  }
  uint64_t start = address;
  uint64_t end = address + length;
  auto first =
      std::lower_bound(potential_host_svm_ranges_.begin(), potential_host_svm_ranges_.end(), start,
                       [](const auto &range, uint64_t value) { return range.second < value; });
  auto last = first;
  while (last != potential_host_svm_ranges_.end() && last->first <= end) {
    start = std::min(start, last->first);
    end = std::max(end, last->second);
    ++last;
  }
  first = potential_host_svm_ranges_.erase(first, last);
  potential_host_svm_ranges_.insert(first, {start, end});
}

bool RemoteDriver::may_have_host_svm_policy_locked(uint64_t address, uint64_t length) const {
  if (length == 0) {
    return false;
  }
  if (unbounded_host_svm_policy_) {
    return true;
  }
  static const long page_size = ::sysconf(_SC_PAGESIZE);
  if (page_size <= 0 || length > UINT64_MAX - static_cast<uint64_t>(page_size - 1)) {
    return true;
  }
  const uint64_t page = static_cast<uint64_t>(page_size);
  const uint64_t rounded = ((length + page - 1) / page) * page;
  if (rounded > UINT64_MAX - address) {
    return true;
  }
  const auto it = std::lower_bound(
      potential_host_svm_ranges_.begin(), potential_host_svm_ranges_.end(), address,
      [](const auto &range, uint64_t value) { return range.second <= value; });
  return it != potential_host_svm_ranges_.end() && it->first < address + rounded;
}

void RemoteDriver::expose_view(LiveView view) {
  auto &backing = handle_backings_.at(view.handle);
  const auto record = [&](auto &intervals) {
    size_t first = view.offset;
    size_t end = first + view.end - view.first;
    std::erase_if(intervals, [&](const auto &prior) {
      if (prior.second < first || prior.first > end) {
        return false;
      }
      first = std::min(first, prior.first);
      end = std::max(end, prior.second);
      return true;
    });
    intervals.emplace_back(first, end);
  };
  record(backing.exposed_pages);
  if (view.first == backing.reservation / ::getpagesize() + view.offset) {
    record(backing.replaced_pages);
  }
  // Even a full preview can move to the original reservation. Forget
  // the live addresses only once every page has been replaced there.
  const auto &done = backing.replaced_pages;
  if (!done.empty() && done.front().first == 0 && done.front().second >= backing.pages) {
    std::erase_if(live_views_, [&](const LiveView &v) { return v.handle == view.handle; });
  } else {
    live_views_.push_back(view);
  }
}

void RemoteDriver::forget_view(uint64_t address, uint64_t length) {
  if (!length || live_views_.empty()) {
    return;
  }
  const size_t page = ::getpagesize();
  const size_t first = address / page, end = (address + length - 1) / page + 1;
  // Retire only the replaced host pages. Previously exposed backing
  // bytes remain protected even when the last live alias is gone.
  for (size_t i = live_views_.size(); i-- > 0;) {
    const auto view = live_views_[i];
    if (view.end <= first || end <= view.first) {
      continue;
    }
    live_views_[i] = live_views_.back();
    live_views_.pop_back();
    if (view.first < first) {
      live_views_.push_back({view.first, first, view.offset, view.handle});
    }
    if (end < view.end) {
      live_views_.push_back({end, view.end, view.offset + end - view.first, view.handle});
    }
  }
}

void RemoteDriver::forget_allocation(uint64_t handle) {
  if (!handle_backings_.erase(handle)) {
    return;
  }
  std::erase_if(alloc_ranges_, [handle](const AllocRange &r) { return r.handle == handle; });
  std::erase_if(live_views_, [handle](const LiveView &v) { return v.handle == handle; });
  if (interrupted_views_) {
    interrupted_views_ = std::ranges::any_of(
        handle_backings_, [](const auto &entry) { return entry.second.aliases != Backing::Known; });
  }
}

// A trapped replacement may have left the original alias intact. Verify
// the file and offset before using that alias to publish any new exposure.
int RemoteDriver::check_interrupted_views(const HostRemap &remap) {
  const size_t page = ::getpagesize();
  const size_t source = remap.source / page;
  const bool grows = remap.new_size > remap.old_size;
  for (const auto &view : live_views_) {
    const auto first = std::max(source, view.first);
    const auto end = std::min(source + (grows ? 1 : remap.new_size / page), view.end);
    if (first >= end) {
      continue;
    }
    auto &backing = handle_backings_.at(view.handle);
    if (backing.aliases == Backing::UnknownDestination) {
      return -EAGAIN;
    }
    if (backing.aliases == Backing::VerifySource) {
      BorrowBacking file(backing.file);
      if (view.first < view.offset ||
          matching_shared_pages(file.get(), (view.first - view.offset) * page,
                                view.offset + first - view.first) < end - first) {
        return -EAGAIN;
      }
    }
  }
  // A move or clone may have created an alias at an address absent
  // from live_views_. Permit unrelated growth only if it can be
  // distinguished from every backing with an unknown destination.
  if (!grows) {
    return 0;
  }
  procmap_query vma{};
  for (auto &[handle, backing] : handle_backings_) {
    if (backing.aliases != Backing::UnknownDestination) {
      continue;
    }
    if (!vma.vma_end && read_proc_file("/proc/self/maps", [&](ProcReader maps) {
          return query_mapping(maps, remap.source, vma) ? 0 : EAGAIN;
        })) {
      return -EAGAIN;
    }
    if (!(vma.vma_flags & PROCMAP_QUERY_VMA_SHARED)) {
      return 0;
    }
    BorrowBacking file(backing.file);
    struct stat identity {};
    if (host_call(libc_passthrough().fstat_fn, ::fstat, file.get(), &identity) ||
        !S_ISREG(identity.st_mode) ||
        (vma.dev_major == major(identity.st_dev) && vma.dev_minor == minor(identity.st_dev) &&
         vma.inode == identity.st_ino)) {
      return -EAGAIN;
    }
  }
  return 0;
}

int RemoteDriver::check_growth(const HostRemap &remap) {
  if (remap.new_size <= remap.old_size || protocol_failed_.load(std::memory_order_acquire)) {
    return 0;
  }
  const size_t page = ::getpagesize();
  const size_t source = remap.source / page;
  for (const auto &view : live_views_) {
    if (source < view.first || source >= view.end) {
      continue;
    }
    const auto &backing = handle_backings_.at(view.handle);
    const size_t first = view.offset + source - view.first;
    const size_t end = std::min(first + remap.new_size / page, backing.pages);
    const int conflict = check_preview(backing.reservation, first, end, backing.exposed_pages);
    if (!conflict) {
      return 0;
    }
    // A grant or export by another connection can disable initialization.
    // Consult the same authority as an ordinary view only on a conflict.
    // Always decline the offer: growth need not expose the entire prefix.
    PrivateKfdFd reply_fd;
    int allocation_error = 0;
    uint64_t first_new_page = 0;
    const auto id = next_id_;
    const int rc = send_mmap(nullptr, end * page, PROT_READ, MAP_SHARED, view.handle << 12,
                             reply_fd, allocation_error, first_new_page, true);
    if (rc || !first_new_page) {
      return rc;
    }
    RpcHeader reply{};
    if (!confirm_delivery(id, RPC_ABORT_ALLOCATION, reply) || reply.payload_bytes || reply.result) {
      return poison_stream();
    }
    return conflict;
  }
  return 0;
}

void RemoteDriver::update_views(std::span<const std::pair<uint64_t, uint64_t>> ranges,
                                const HostRemap *remap) {
  if (live_views_.empty()) {
    return;
  }
  std::vector<LiveView> moved;
  if (remap) {
    const size_t page = ::getpagesize();
    const size_t source = remap->source / page, target = remap->target / page;
    const size_t pages = remap->new_size / page;
    for (const auto &view : live_views_) {
      if (remap->new_size > remap->old_size) {
        // Growth and old_size == 0 clones extend the first VMA's file.
        if (view.first <= source && source < view.end) {
          moved.push_back({target, target + pages, view.offset + source - view.first, view.handle});
        }
      } else {
        // A move can carry multiple VMAs. Preserve each file offset.
        const size_t first = std::max(source, view.first), end = std::min(source + pages, view.end);
        if (first < end) {
          moved.push_back({target + first - source, target + end - source,
                           view.offset + first - view.first, view.handle});
        }
      }
    }
    forget_view(remap->target, remap->new_size);
  }
  for (const auto &[address, length] : ranges) {
    forget_view(address, length);
  }
  for (auto view : moved) {
    expose_view(view);
  }
}

void RemoteDriver::run_host_vma_replacement(std::span<const std::pair<uint64_t, uint64_t>> ranges,
                                            const std::function<bool()> &bare_mapping_change,
                                            const HostRemap *remap) {
  // A concurrent SVM ioctl uses this same lock, so it cannot install a new
  // denial between the host syscall and the daemon's cleanup publication.
  DeferCancellation guard;
  std::unique_lock lock(rpc_mutex_);
  BorrowBacking socket(sock_);
  if (remap) {
    if (interrupted_views_ && check_interrupted_views(*remap)) {
      errno = EAGAIN;
      return;
    }
    const int rc = check_growth(*remap);
    if (rc != 0) {
      errno = -rc;
      return;
    }
  }
  // An exiting SIGSYS handler may have trapped the syscall before
  // any mapping changed. Keep the source preview and its growth
  // checks. Only a confirmed result describes which views moved.
  auto abandon = [&] {
    const size_t page = ::getpagesize();
    for (const auto &view : live_views_) {
      for (const auto &[address, length] : ranges) {
        if (!length || address / page >= view.end ||
            (address < view.first * page && length <= view.first * page - address)) {
          continue;
        }
        auto &backing = handle_backings_.at(view.handle);
        interrupted_views_ = true;
        if (remap && address == remap->source &&
            (remap->relocate || remap->new_size > remap->old_size)) {
          backing.aliases = Backing::UnknownDestination;
        } else if (backing.aliases == Backing::Known) {
          backing.aliases = Backing::VerifySource;
        }
      }
    }
    socket.reset();
    lock.unlock();
  };
  bool changed;
  with_exit_cleanup(abandon, [&] { changed = bare_mapping_change(); });
  if (!changed) {
    return;
  }
  update_views(ranges, remap);
  for (const auto &[address, length] : ranges) {
    if (length != 0 && may_have_host_svm_policy_locked(address, length) &&
        send_host_vma_replaced_locked(address, length) != 0) {
      return;
    }
  }
}

int RemoteDriver::send_mmap(void *addr, size_t length, int prot, int flags, off_t offset,
                            PrivateKfdFd &backing_out, int &allocation_error,
                            uint64_t &first_new_page, bool growth) {
  // rpc_mutex_ is already held by the caller (mmap()), which has also already
  // rejected a poisoned stream.
  backing_out = PrivateKfdFd(PrivateKfdFd::Mode::Busy);
  RpcMmapRequest req = {};
  req.addr = reinterpret_cast<uint64_t>(addr);
  req.length = length;
  req.prot = prot;
  req.flags = flags;
  req.offset = offset;

  RpcHeader hdr = {};
  hdr.opcode = RPC_MMAP;
  hdr.request_id = next_id_++;
  hdr.payload_bytes = sizeof(req);

  uint8_t send_buffer[sizeof(hdr) + sizeof(req)];
  std::memcpy(send_buffer, &hdr, sizeof(hdr));
  std::memcpy(send_buffer + sizeof(hdr), &req, sizeof(req));

  size_t sent = 0;
  if (!rpc_send_exact(sock_.get(), send_buffer, sizeof(send_buffer), &sent)) {
    if (sent > 0) {
      return poison_stream();
    }
    return transport_errno();
  }

  struct {
    RpcHeader header;
    RpcMmapResponse body;
  } reply{};
  static_assert(sizeof(reply) == sizeof(RpcHeader) + sizeof(RpcMmapResponse));
  const auto bytes =
      receive_backing(sock_.get(), &reply, sizeof(reply), backing_out, allocation_error);
  const auto first = reply.body.first_new_page & ~RpcMmapResponse::kCheckOnly;
  const bool check = reply.body.first_new_page & RpcMmapResponse::kCheckOnly;
  if (bytes != sizeof(reply) || reply.header.opcode != hdr.opcode ||
      reply.header.request_id != hdr.request_id || reply.header.reserved ||
      reply.header.payload_bytes != sizeof(reply.body) ||
      (check && (!first || !addr || !(flags & MAP_FIXED))) ||
      (first && (reply.header.result || !length || (static_cast<uint64_t>(offset) >> 62) ||
                 first - 1 > (length - 1) / ::getpagesize())) ||
      reply.header.result > 0 || reply.header.result < -4095) {
    return poison_stream();
  }
  first_new_page = reply.body.first_new_page;
  // Growth only queries a known handle's nonempty prefix at offset
  // zero. For this valid request EINVAL in a checked daemon reply
  // means a sibling already freed the handle. Linux still owns the
  // host view, which can grow without initializing any allocation.
  if (growth && reply.header.result == -EINVAL) {
    forget_allocation(static_cast<uint64_t>(offset) >> 12);
    return 0;
  }
  return reply.header.result;
}

} // namespace rocjitsu
