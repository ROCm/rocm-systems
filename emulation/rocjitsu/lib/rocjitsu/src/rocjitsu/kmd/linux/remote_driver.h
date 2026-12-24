// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#ifndef ROCJITSU_KMD_LINUX_REMOTE_DRIVER_H_
#define ROCJITSU_KMD_LINUX_REMOTE_DRIVER_H_

/// @file remote_driver.h
/// @brief Client-side RPC stub that forwards KFD ioctls to the rocjitsu daemon.
///
/// @details Implements the Driver interface by serializing ioctl requests over
/// a Unix domain socket to the daemon process. GPU memory is shared via backings
/// passed through SCM_RIGHTS. The client maps them locally through the backing
/// adapter at the addresses ROCR's FMM expects.

#include "rocjitsu/kmd/linux/private_kfd_fd.h"
#include "rocjitsu/kmd/linux/sysfs.h"
#include "rocjitsu/vm/driver.h"

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <optional>
#include <pthread.h>
#include <span>
#include <string>
#include <sys/types.h>
#include <unordered_map>
#include <utility>
#include <vector>

namespace rocjitsu {

class LinuxKfd;
enum RpcOpcode : uint16_t;
struct RpcHeader;

/// @brief What Yama's ptrace_scope implies for the daemon's cross-process reads.
/// @details Only one of these states makes the grant both necessary and
/// sufficient, and the others are not interchangeable: two of them mean the
/// access already works, and two mean naming a ptracer cannot make it work. The
/// distinction decides whether a failed grant is worth reporting, which is the
/// difference between a diagnosable failure and an SDMA copy that never retires.
enum class PtraceScopePolicy {
  Absent,     ///< Yama is not built in; process_vm_* is already permitted.
  Disabled,   ///< scope 0: unrestricted, so nothing needs restoring.
  Relational, ///< scope 1: descendants only, so the grant is required and works.
  AdminOnly,  ///< scope 2: CAP_SYS_PTRACE only; naming a ptracer changes nothing.
  NoAttach,   ///< scope 3: attaching is off entirely and cannot be re-enabled.
  Unknown,    ///< Unreadable or unparsable. A grant may be needed.
};

/// @brief Classify the contents of /proc/sys/kernel/yama/ptrace_scope.
/// @param[in] contents File contents, or nullopt when the file does not exist.
/// @returns The policy the value denotes.
[[nodiscard]] PtraceScopePolicy
ptrace_scope_policy_from_text(const std::optional<std::string> &contents);

/// @brief Whether a socket peer may be named a permitted ptracer of this process.
/// @details Separated from the syscalls so the policy is testable on its own.
/// This is the whole of the trust decision; everything around it is mechanism.
enum class PtracerGrantVerdict {
  Grant,               ///< The peer is the daemon this client's launcher started.
  GrantUnverifiedPeer, ///< No launcher named one, so the socket's owner is trusted.
  RefusedNoPeer,       ///< SO_PEERCRED gave nothing usable.
  RefusedForeignUser,  ///< The peer belongs to another user.
  RefusedPeerMismatch, ///< Someone other than that daemon is on this socket.
};

/// @brief Whether @p verdict authorizes the peer, however it was reached.
[[nodiscard]] constexpr bool grants(PtracerGrantVerdict verdict) {
  return verdict == PtracerGrantVerdict::Grant ||
         verdict == PtracerGrantVerdict::GrantUnverifiedPeer;
}

/// @brief Decide whether @p peer_pid may reach into this address space.
/// @param[in] launched_daemon_pid PID the launcher forked, or nullopt if none.
/// @param[in] peer_pid PID the kernel reports for the socket peer.
/// @param[in] peer_uid UID the kernel reports for the socket peer.
/// @param[in] self_uid Effective UID of this process.
/// @returns Why the grant is or is not permitted.
/// @details Where a launcher named a daemon, a peer that is not that process is
/// refused -- which is the case a well-known socket makes reachable, since any
/// process of this user can be the one listening on it. Where no launcher named
/// one, there is nothing to check against and the peer is trusted; that grant is
/// distinguished here rather than merged, because it is the weaker of the two
/// and its callers report it differently.
[[nodiscard]] PtracerGrantVerdict ptracer_grant_verdict(std::optional<pid_t> launched_daemon_pid,
                                                        pid_t peer_pid, uid_t peer_uid,
                                                        uid_t self_uid);

/// @brief Client-side driver that forwards ioctls to the rocjitsu daemon.
///
/// @details Connects to the daemon over a Unix domain socket and forwards
/// KFD ioctls via RPC. Owned by InterposerContext, not a global singleton.
class RemoteDriver : public Driver {
public:
  /// @brief Construct from an already-connected Unix socket fd.
  /// @param on_disconnect Optional terminal-error handler, called on a monitor
  /// thread if the peer disconnects after a successful open(). It must not throw,
  /// reenter this driver, or destroy it. Graceful close() does not call it.
  explicit RemoteDriver(int sock_fd, std::function<void()> on_disconnect = {});
  RemoteDriver(PrivateKfdFd &&socket, std::function<void()> on_disconnect);

  ~RemoteDriver() override;

  /// @brief Get the daemon's sysfs topology directory path.
  [[nodiscard]] const std::string &topology_path() const { return topology_path_; }

  /// @brief Get the daemon's DRM sysfs directory path.
  [[nodiscard]] const std::string &drm_path() const { return drm_path_; }

  /// @brief Get GPU metadata received from the daemon handshake.
  [[nodiscard]] const Sysfs::GpuInfo *gpu_info() const {
    return gpu_infos_.empty() ? nullptr : &gpu_infos_.front();
  }
  /// @brief Match a configured minor, except for legacy one-GPU compatibility.
  /// @details Manifest sessions never claim an unrelated host render node.
  [[nodiscard]] const Sysfs::GpuInfo *gpu_info_for_render_minor(uint32_t minor) const;
  [[nodiscard]] bool handles_drm_render_minor(uint32_t minor) const;

  /// @brief What the last open() decided about authorizing its peer.
  /// @details Reported because the decision is otherwise invisible: a refusal
  /// leaves no trace in this object, and the grant itself is process-wide state
  /// no interface can read back -- the kernel offers no PR_GET_PTRACER. Without
  /// this, that a peer was refused, and that a failed handshake never reached
  /// the question at all, are both untestable. nullopt until open() runs.
  [[nodiscard]] std::optional<PtracerGrantVerdict> ptracer_verdict() const {
    return ptracer_verdict_;
  }

  /// Map an anonymous fixed FMM view of a shared allocation. Return
  /// nullopt only for an unmatched address. A failure on a matched range
  /// must not fall through to an ordinary, unshared anonymous mapping.
  std::optional<void *>
  map_anonymous_backing(void *addr, size_t length, int prot, int flags,
                        const std::function<std::shared_ptr<LinuxKfd>()> &current_local_driver);

  /// @brief Perform the RPC handshake with the daemon.
  /// @details Sends RPC_HANDSHAKE, receives the topology path and gpu_id,
  /// and creates a synthetic pollable eventfd to use as the KFD fd.
  /// @retval >=0 Synthetic KFD fd on success.
  /// @retval -1 Handshake failed (socket error or daemon rejected).
  int open() override;

  /// @brief Complete the handshake before taking the descriptor lock.
  /// @return Zero on success or a negative errno on failure.
  [[nodiscard]] int open_connection();
  [[nodiscard]] int open_connection(DeferredSignals &signals);

  /// @brief Allocate a pollable descriptor after the handshake. The
  /// interposer serializes this with replacement and close.
  [[nodiscard]] int reissue_synthetic_kfd_fd();

  /// @brief Arm the callback once the first application fd is secured.
  [[nodiscard]] int start_disconnect_monitor();

  /// @brief Send RPC_CLOSE, receive its result, and release local RPC resources.
  /// @retval 0 Daemon close completed, or this driver was already closed.
  /// @retval -errno Daemon close or RPC transport failed. The socket is still
  /// released; the daemon owns any retryable pending process close.
  int close() override;
  // Restore the caller's signal mask only inside the protected RPC wait.
  int close(DeferredSignals &signals);
  /// Wake outstanding waiters when the last caller exits before close completes.
  void abandon_close() { request_close(true); }
  /// Retire a detached range. The daemon reaps any leftovers on disconnect.
  void retire_gem_va(uint64_t drm_file_id, uint64_t va_address, uint64_t map_size);

  /// @brief Forward a KFD ioctl to the daemon via RPC_IOCTL.
  /// @param request The AMDKFD_IOC_* ioctl number.
  /// @param arg Pointer to the ioctl args struct (read and possibly modified).
  /// @retval 0 Success.
  /// @retval -EPROTO The RPC stream is unusable — this call or an earlier one
  /// failed to frame a request or reply, so the connection is terminal.
  /// @retval negative Negative errno from the daemon's ioctl dispatch, or from
  /// the transport when the request never reached the wire.
  struct ExportedBuffer {
    PrivateKfdFd fd;
    uint32_t mapping_flags = 0;
  };

  int ioctl(unsigned long request, void *arg) override;
  int ioctl(unsigned long request, void *arg,
            const std::function<std::shared_ptr<LinuxKfd>()> &current_local_driver,
            ExportedBuffer *exported_buffer = nullptr);

  /// @brief Install a GEM backing in this connection's daemon GPU page table.
  /// @details The backing fd is transferred through SCM_RIGHTS and retained by
  /// the daemon mapping until an unmap or process close. @p with_backing_fd
  /// must keep the descriptor stable while its sender runs; it is called only
  /// for the sendmsg, after the RPC lock has been acquired.
  using WithBackingFd = std::function<ssize_t(const std::function<ssize_t(int)> &)>;
  int gem_va_preflight(uint64_t drm_file_id, uint64_t va_address, uint64_t map_size);
  int gem_va_map(const WithBackingFd &with_backing_fd, uint64_t drm_file_id, uint64_t va_address,
                 uint64_t offset_in_bo, uint64_t map_size, uint32_t alloc_flags, bool replace);
  int gem_va_unmap(uint64_t drm_file_id, uint64_t va_address, uint64_t map_size);
  /// Return the daemon's PTE MTYPE for this client's VA, or a negative errno.
  int query_mtype_for_testing(uint64_t va_address);

  /// @brief Forward an mmap request to the daemon via RPC_MMAP.
  /// @param addr Requested mapping address (may include MAP_FIXED).
  /// @param length Length in bytes to map.
  /// @param prot Memory protection flags.
  /// @param flags Mapping flags.
  /// @param offset KFD mmap offset encoding.
  /// @retval non-MAP_FAILED Pointer to the locally mapped memory.
  /// @retval MAP_FAILED Mapping failed; errno is set, and is EPROTO when the RPC
  /// stream has been made terminal by a framing failure.
  void *mmap(void *addr, size_t length, int prot, int flags, off_t offset) override;
  /// @brief Also retire a live local simulator policy for a replaced client VMA.
  void *mmap(void *addr, size_t length, int prot, int flags, off_t offset,
             const std::function<std::shared_ptr<LinuxKfd>()> &current_local_driver);

  /// @brief Forward a munmap request to the daemon via RPC_MUNMAP.
  /// @param addr Address of the mapping to unmap.
  /// @param length Length in bytes to unmap.
  /// @retval 0 Success.
  /// @retval -ENOENT Address not found in daemon's mappings.
  /// @retval -EPROTO The RPC stream is unusable — this call or an earlier one
  /// failed to frame a request or reply, so the connection is terminal.
  /// @retval negative Negative transport errno when the request never reached
  /// the wire.
  int munmap(void *addr, size_t length) override;
  int munmap(void *addr, size_t length,
             const std::function<std::shared_ptr<LinuxKfd>()> &current_local_driver);

  struct HostRemap {
    uint64_t source, target, old_size, new_size;
    bool relocate = false; // A move even without growth. MAYMOVE alone cannot move a shrink.
  };

  /// @brief Order a bare client VMA change and its SVM cleanup with KFD ioctls.
  /// @details The callback holds host_mapping_lock only during the syscall.
  /// Report a successful replacement when it overlaps a range that could
  /// still carry daemon SVM policy; the range index is conservative.
  void run_host_vma_replacement(std::span<const std::pair<uint64_t, uint64_t>> ranges,
                                const std::function<bool()> &bare_mapping_change,
                                const HostRemap *remap = nullptr);

private:
  int handshake_locked(int socket);
  void disconnect_locked();
  void stop_disconnect_monitor();
  void watch_disconnect();
  void request_close(bool abandon = false);
  int send_ioctl(unsigned long request, void *arg,
                 const std::function<std::shared_ptr<LinuxKfd>()> &current_local_driver = {},
                 ExportedBuffer *exported_buffer = nullptr);
  int send_ioctl_locked(unsigned long request, void *arg, ExportedBuffer *exported_buffer,
                        bool *promoted = nullptr);
  int query_locked(RpcOpcode opcode, uint64_t key);
  int send_mmap(void *addr, size_t length, int prot, int flags, off_t offset,
                PrivateKfdFd &backing_out, int &allocation_error, uint64_t &first_new_page,
                bool growth = false);
  int send_gem_va_locked(uint32_t operation, const WithBackingFd *with_backing_fd,
                         uint64_t drm_file_id, uint64_t va_address, uint64_t offset_in_bo,
                         uint64_t map_size, uint32_t alloc_flags);
  /// @pre The caller holds rpc_mutex_.
  int send_host_vma_replaced_locked(uint64_t address, uint64_t length,
                                    uint64_t preserve_userptr_handle = 0);
  /// @brief Conservatively remember a host address that can acquire SVM policy.
  /// @pre The caller holds rpc_mutex_.
  void remember_host_svm_range_locked(uint64_t address, uint64_t length) noexcept;
  /// @brief Decide whether a replacement may need daemon SVM cleanup.
  /// @details A true result may reflect a remembered range or the unbounded
  /// fallback after range tracking failed; it does not prove live policy.
  /// @pre The caller holds rpc_mutex_.
  [[nodiscard]] bool may_have_host_svm_policy_locked(uint64_t address, uint64_t length) const;

  /// @brief Mark the RPC stream unusable and make the connection terminal.
  /// @details Called from every framing failure — a half-written request, a
  /// reply we could not claim, a reply we only partly consumed — because all of
  /// them leave the two ends disagreeing about where the next frame starts.
  /// Sets protocol_failed_ so the ioctl/mmap/munmap entry points fail fast, then
  /// shuts the socket down so an in-flight peer write cannot keep feeding a
  /// stream nobody can parse. shutdown() rather than close(): the fd number
  /// stays reserved, so the concurrent readers of sock_ that rpc_mutex_ does not
  /// cover cannot land on a reused fd.
  /// @returns -EPROTO, so callers can `return poison_stream();`.
  /// @note Must be called with rpc_mutex_ held.
  int poison_stream();
  bool confirm_delivery(uint32_t id, RpcOpcode decision, RpcHeader &reply);

  PrivateKfdFd sock_;         ///< Unix socket, registered across connection and handshake.
  uint32_t next_id_ = 0;      ///< Monotonic request ID counter (for debugging).
  std::string topology_path_; ///< Daemon's sysfs topology directory path.
  std::string drm_path_;      ///< Daemon's DRM sysfs directory path.
  std::vector<Sysfs::GpuInfo> gpu_infos_; ///< Node-local metadata from the daemon handshake.
  bool strict_render_minor_ = false;      ///< Manifest minors must match exactly.
  std::optional<PtracerGrantVerdict> ptracer_verdict_; ///< Last open()'s trust decision.
  std::atomic<bool> closing_{false}; ///< Set by close() to break WAIT_EVENTS loops.
  /// @brief Set when the RPC stream is known to be unusable.
  /// @details Any frame that is not written or read in full leaves the stream
  /// misaligned — a reply header we refuse to read the body of, a request that
  /// stopped mid-write, a reply left queued because we could not receive it — so
  /// every later call would parse its header out of the stale bytes. Once this
  /// is set the connection is terminal and further ioctl/mmap/munmap calls fail
  /// with -EPROTO rather than returning bogus results from a poisoned stream.
  std::atomic<bool> protocol_failed_{false};
  std::mutex wait_mutex_;
  bool retiring_va_ = false; ///< The unmap worker owns rpc_mutex_. Guarded by wait_mutex_.
  std::condition_variable wait_closed_; ///< Wake WAIT_EVENTS pollers on close.
  const std::function<void()> on_disconnect_;
  /// Joined before closing the connection. Never consumes RPC bytes.
  pthread_t disconnect_monitor_{};
  bool disconnect_monitor_started_ = false;
  void *kfd_marker_ = nullptr; ///< Non-readable mapping identifying /dev/kfd in proc maps.
  size_t kfd_marker_size_ = 0;

  /// @brief Serializes all RPC send+recv pairs on sock_.
  /// @details ROCR is multithreaded — concurrent ioctl/mmap calls interleave
  /// socket writes without this lock, corrupting the RPC stream.
  std::mutex rpc_mutex_;
  // Sorted, merged end-exclusive ranges. A failed update sets the unbounded
  // fallback so skipping a cleanup RPC can never leave daemon policy stale.
  std::vector<std::pair<uint64_t, uint64_t>> potential_host_svm_ranges_;
  bool unbounded_host_svm_policy_ = false;

  /// @brief Backing descriptors received during ALLOC_MEMORY, keyed by handle.
  struct Backing {
    PrivateKfdFd file;
    size_t pages = 0;
    uint64_t reservation = 0;
    // Half-open backing page intervals that have ever been CPU-visible.
    std::vector<std::pair<size_t, size_t>> exposed_pages;
    // Subset mapped at the corresponding original CPU address.
    std::vector<std::pair<size_t, size_t>> replaced_pages;
    // No result was returned to the thread publishing a host change.
    enum { Known, VerifySource, UnknownDestination } aliases = Known;
  };
  std::unordered_map<uint64_t, Backing> handle_backings_;

  // Keep live aliases until the full reservation has been replaced.
  // All coordinates are in host pages. Protected by rpc_mutex_.
  struct LiveView {
    size_t first, end, offset;
    uint64_t handle;
  };
  std::vector<LiveView> live_views_;
  bool interrupted_views_ = false;
  int check_interrupted_views(const HostRemap &remap);
  void forget_allocation(uint64_t handle);
  int check_growth(const HostRemap &remap);
  void expose_view(LiveView view);
  void forget_view(uint64_t address, uint64_t length);
  void update_views(std::span<const std::pair<uint64_t, uint64_t>> ranges, const HostRemap *remap);

  /// @brief Maps GPUVM addresses to allocation backings for anonymous MAP_FIXED
  /// interception. When ROCR's FMM does anonymous MAP_FIXED at a GPUVM address
  /// that already has daemon-shared memory, we map its backing to preserve
  /// cross-process sharing. Keyed by allocation VA.
  struct AllocRange {
    uint64_t va;
    uint64_t size;
    uint64_t handle;
  };
  std::vector<AllocRange> alloc_ranges_;
};

} // namespace rocjitsu

#endif // ROCJITSU_KMD_LINUX_REMOTE_DRIVER_H_
