// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

/// @file vfio_device_host.h
/// @brief Binds a @ref simdojo::PciDevice to a VMM over the vfio-user protocol.
///
/// @details This is the only part of rocjitsu that knows libvfio-user exists. It
/// reads the bus shape a device declares, programs it into a libvfio-user
/// context, serves the socket a VMM connects to, and turns each protocol message
/// into a call on the device. In the other direction it implements the two sinks
/// a device needs, so the device can raise interrupts and reach guest memory
/// while remaining transport-agnostic.
///
/// libvfio-user is explicitly not thread safe, so every entry point into it is
/// serialized here. That matters because interrupts and guest-memory access
/// originate from whichever thread the device runs work on, while protocol
/// messages are served from the thread that called @ref
/// rocjitsu::VfioDeviceHost::run.
///
/// The serialization is reentrant on purpose. Servicing a protocol message runs
/// device hooks on the serving thread, and a device answering a doorbell write
/// by reading a command buffer and raising a completion is the ordinary case,
/// not an abuse: the library documents scatter-gather access from within a
/// device callback. What must be prevented is two *threads* in the library at
/// once, so the lock excludes other threads while allowing the serving thread to
/// re-enter.
///
/// One kind of work stays out of the library altogether, and so out of that
/// lock. A copy that lies inside a single guest memory window the library has
/// mapped into this process is made directly against the mapping, because
/// device threads reach guest RAM concurrently and the library lock would
/// otherwise serialize them. A separate reader/writer gate keeps a window
/// mapped until every such copy has left it. A function bound to target grants
/// does not do this: its addresses may name a peer's BAR, which only the grant
/// table can tell from guest RAM. With no such copy to wait for, it does not
/// take the gate either.
///
/// Ordinary guest RAM is reachable only when the client shared it mmap-ably. A
/// window that must instead be fetched by sending the client a command is refused,
/// because unless the client negotiated a second socket for those, the command
/// travels on the same connection it may itself be sending on, which the library
/// documents as known to break; whether that socket was negotiated is not
/// exposed, and the peer sends when it likes, so the collision is not confined
/// to any one thread or moment. A window the client shared as a descriptor to be
/// read with file I/O would in fact be safe, but the public API gives no way to
/// tell it apart from one needing protocol traffic, so it is declined too. In
/// practice a VMM shares guest RAM mmap-ably. A descriptorless DMA map whose
/// IOVA resolves uniquely to another live function's PCI BAR is served from
/// that owner's sealed backing through the node-local fabric. This uses the
/// standard VFIO-user map and never sends a DMA request back over the client's
/// socket.
///
/// A device that shares a BAR by descriptor is served to one client only. The
/// mapping outlives the connection and cannot be taken back, so a later client
/// would inherit whatever the first left behind, and the first could keep
/// reading and writing it.
///
/// Teardown has a required order, because the device holds this host through
/// raw sink pointers: stop the serving thread, join it, then destroy the host.
/// @ref rocjitsu::VfioDeviceHost::detach clears the sinks so a device that
/// outlives its transport cannot call into freed state, but it does not wait for
/// a device's own worker threads; a device with workers must quiesce them
/// before its transport is destroyed.

#pragma once

#include "rocjitsu/vm/amdgpu/pci/physical_memory_access.h"
#include "rocjitsu/vmm/vfu/guest_region_map.h"
#include "simdojo/components/pci_bar_address_decoder.h"
#include "simdojo/components/pci_device.h"
#include "util/observable_shared_mutex.h"

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <mutex>
#include <optional>
#include <span>
#include <stop_token>
#include <string>
#include <vector>

struct vfu_ctx;
struct dma_sg;
struct vfu_dma_info;

namespace rocjitsu {

class VfioTargetGrants;
class VfioQuiesceWake;
class PeerMemoryFabric;

namespace test {
class VfioDeviceHostTestAccess;
}

/// @brief Serves one @ref simdojo::PciDevice to a VMM over a vfio-user socket.
class VfioDeviceHost final : public simdojo::IrqSink,
                             public simdojo::DmaEngine,
                             public PciPeerDataProvider {
public:
  /// @brief Construct a host for @p device listening on @p socket_path.
  /// @param[in] socket_path Filesystem path of the AF_UNIX socket to serve.
  /// @param[in] device Device to expose; must outlive this host.
  VfioDeviceHost(std::string socket_path, simdojo::PciDevice &device);
  ~VfioDeviceHost() override;

  /// @brief Build the libvfio-user context from the device's declared bus shape.
  /// @retval true The device is realized and the socket is ready for a client.
  /// @retval false Setup failed; the reason has been logged.
  [[nodiscard]] bool build();

  /// @brief Why serving ended.
  enum class ServeResult {
    Stopped, ///< An orderly end: the stop token was signalled, or the sole
             ///< client of a descriptor-backed device disconnected.
    Failed   ///< The transport broke; the reason has been logged.
  };

  /// @brief Serve the socket until @p stop_token is signalled or serving fails.
  /// @param[in] stop_token Cooperative stop for the serving thread.
  /// @returns Why serving ended.
  /// @details Blocks, and accepts one client at a time. What a disconnect means
  /// depends on the device. One whose BARs all trap can be served again, so this
  /// returns to waiting and a VMM may be restarted against a running server. One
  /// that shares a BAR by descriptor cannot: the mapping outlives the connection
  /// and cannot be reclaimed, so serving ends and this returns @ref
  /// ServeResult::Stopped.
  ///
  /// A caller must observe the result either way: once this returns, the socket
  /// is no longer served, and a process that keeps running is advertising a
  /// device nobody is behind.
  [[nodiscard]] ServeResult run(std::stop_token stop_token);

  /// @brief Connection state observed by the node's serving coordinator.
  struct ClientSnapshot {
    bool attached = false;
    bool disconnect_in_progress = false;
    uint64_t completed_disconnects = 0;
  };

  /// @brief Read attachment, reset progress, and completed disconnects together.
  /// @details Attachment is cleared as soon as a client is lost, to reject
  /// stale DMA and IRQ calls. A disconnect is counted only after its session
  /// has been revoked and drained and the device reset has completed. The
  /// progress flag distinguishes that interval from a completed departure.
  /// Requested serving stop and host detach do not count as disconnects.
  [[nodiscard]] ClientSnapshot client_snapshot() const;

  /// Bind this function to the server-local peer BAR address domain before
  /// build. A standalone host has no peer BAR mappings. The binding is refused
  /// once the host is built and is never undone, so a bound host stays bound
  /// for as long as it can hold a guest memory window.
  [[nodiscard]] bool enable_target_grants(VfioTargetGrants &grants, uint32_t ordinal,
                                          uint32_t gpu_id, PeerMemoryFabric &fabric);

  /// @brief Let this host send a register store to the client as a message.
  /// @details Experimental and off by default. With it, a naturally aligned
  /// store of one, two, four or eight bytes to a window the library does not
  /// report as mmap-backed is sent as VFIO_USER_DMA_WRITE, which is how a
  /// device rings the doorbell of a controller the client emulates. Such a
  /// window is usually one the client announced without a descriptor at all;
  /// nothing available to this host can tell that apart from one it marked
  /// FILE_IO, so the latter takes this path too rather than the fault every
  /// other access to it still gets.
  ///
  /// It is opt-in because that command and its reply travel on the socket the
  /// client sends its own commands on. Until a client negotiates twin_socket,
  /// a client command can cross the store: QEMU performs the write before
  /// replying, so the crossed store may already have been performed although
  /// it is reported as a fault. A crossed command cannot be told from a
  /// client's refusal, so this host ends the connection after any store that
  /// is not reported performed, discarding what the client had queued. A
  /// device that shares a BAR by descriptor is not served again after that:
  /// see @ref run. A client that negotiates a transfer
  /// limit under the width of a store splits it across that many messages
  /// instead of refusing it; this host cannot see that limit and so cannot
  /// detect or prevent the split.
  ///
  /// Call before @ref build. Only a standalone host can enable it.
  /// @retval true Enabled.
  /// @retval false The host is already built or is bound to target grants.
  [[nodiscard]] bool enable_message_stores();

  /// Check the installed fabric route before admitting a descriptorless peer map.
  [[nodiscard]] bool can_route_peer(uint32_t owner_gpu_id) const;

  [[nodiscard]] std::optional<amdgpu::VmTransferToken>
  prepare_peer_read(uint64_t requester_generation, uint64_t iova, std::size_t length,
                    const std::shared_ptr<amdgpu::VmTransferEffectGate> &gate,
                    const amdgpu::GpuVmAccess *executing_access, uint64_t gpu_va,
                    const amdgpu::VmTranslation *selected_translation,
                    const std::optional<amdgpu::MemoryPtEpoch> &pt_epoch) override;
  [[nodiscard]] std::optional<amdgpu::VmTransferToken>
  prepare_peer_write(uint64_t requester_generation, uint64_t iova, std::span<const std::byte> bytes,
                     const std::shared_ptr<amdgpu::VmTransferEffectGate> &gate,
                     const amdgpu::GpuVmAccess *executing_access, uint64_t gpu_va,
                     const amdgpu::VmTranslation *selected_translation,
                     const std::optional<amdgpu::MemoryPtEpoch> &pt_epoch) override;
  [[nodiscard]] std::shared_ptr<VfioQuiesceWake> quiesce_wake() const noexcept {
    return quiesce_wake_;
  }
  /// Called from libvfio-user under the library lock.
  [[nodiscard]] int begin_target_quiesce();

  /// Capture a live server-owned generation for cross-function validation.
  [[nodiscard]] std::shared_ptr<simdojo::PciTransportSession> target_session_snapshot() const;

  /// Classify the standard descriptorless DMA map through this node's PCI
  /// address decoder. No client-specific extension supplies its owner.
  [[nodiscard]] bool register_standard_peer_map(const simdojo::DmaRegion &region);
  void unregister_standard_peer_map(const simdojo::DmaRegion &region);

  /// @brief Whether @ref enable_message_stores was called.
  [[nodiscard]] bool message_stores_enabled() const noexcept { return message_stores_; }

  /// @brief Detach this host from the device.
  /// @details Clears the sinks the device holds, so a device that outlives its
  /// transport cannot call into freed state. Called from the destructor, and
  /// callable earlier during an orderly shutdown.
  ///
  /// If a message store is blocked waiting for a reply from a client that
  /// neither answers nor disconnects, this unblocks it first: see @ref
  /// force_disconnect. Otherwise that wait would hold the transport lease
  /// @ref finish_session_reset drains, and this call would never return.
  void detach();

  /// @brief Device this host serves, for the protocol callbacks to dispatch to.
  [[nodiscard]] simdojo::PciDevice &device() { return device_; }

  /// @brief Record a reset requested from inside libvfio-user dispatch.
  /// @details The serving loop performs the reset after leaving the library and
  /// releasing @ref vfu_mutex_, so draining device work cannot deadlock with a
  /// worker already waiting to enter the transport.
  void request_reset(simdojo::ResetKind kind);

  /// @brief Force the connected client's socket closed, from any thread.
  /// @details A message store blocks the thread that issued it inside a
  /// library call, waiting for the client's reply, while holding @ref
  /// vfu_mutex_. That call takes no lock this needs, so it is safe to call
  /// while one is outstanding: shutting the socket down makes the pending
  /// receive observe an end-of-file immediately, which the library treats as
  /// a lost connection, the same as any other disconnect. A client that was
  /// about to reply normally is unaffected beyond that: the connection ends
  /// either way once this host is torn down.
  ///
  /// This reaches only the socket the client connected on. A client that
  /// negotiated twin_socket receives stores on a second socket the library
  /// does not expose, so a store such a client leaves unanswered is not
  /// interrupted, and stopping the server waits for it.
  ///
  /// Harmless when no client is connected or none is blocked.
  void force_disconnect() noexcept;

  /// Service a libvfio-user BAR callback and retain any completion until its reply.
  int64_t access_bar(int bar, std::span<std::byte> bytes, uint64_t offset, bool write);

  /// @brief Record a guest memory window the client registered.
  /// @param[in] region The window, as the transport reported it.
  /// @param[in] host_address Where this process can address the window's first
  ///            byte, with every byte of the window addressable from there, or
  ///            nullptr to leave the window reachable through the library only.
  ///            Ignored, as if nullptr, unless a client is attached.
  /// @param[in] covered_length How many bytes from the window's first one the
  ///            library's mapping holds. Every guest-memory access that reaches
  ///            a byte past them is refused as faulted before any is moved.
  /// @retval true The window was not already known, so the device should be told.
  /// @retval false An identical window was already recorded.
  /// @details A client may re-register a window it already holds, which the
  /// library accepts and still reports, so insertion is idempotent to keep this
  /// list and the device's view of it from drifting apart.
  ///
  /// A window recorded with a host address is one that @ref read_outcome and
  /// @ref write_outcome may copy directly, without entering the library, until
  /// @ref forget_guest_region, a client disconnect, or @ref detach withdraws it.
  /// A host bound to target grants makes no such copies, so there the address
  /// is dropped, as if nullptr.
  [[nodiscard]] bool record_guest_region(const simdojo::DmaRegion &region,
                                         std::byte *host_address = nullptr,
                                         uint64_t covered_length = GuestRegionMap::kWholeWindow);

  /// @brief Report that a shared window is not one this transport can serve.
  /// @param[in] region The window being declined.
  /// @details Logged once. A guest whose IOMMU shares memory page by page would
  /// otherwise produce one message per page.
  void note_unreachable_region(const simdojo::DmaRegion &region);

  /// @brief Forget a guest memory window that the client withdrew.
  /// @param[in] region The window being withdrawn.
  /// @details Returns only once no copy is still using the window's mapping,
  /// because the library unmaps it as soon as the callback that calls this
  /// returns. Only a standalone host has such copies to wait for. On a host
  /// bound to target grants every user of the mapping holds @ref vfu_mutex_,
  /// which the caller of this also holds.
  void forget_guest_region(const simdojo::DmaRegion &region);

  [[nodiscard]] bool trigger(uint32_t vector) override;
  [[nodiscard]] bool read(uint64_t guest_phys, std::span<std::byte> dst) override;
  [[nodiscard]] bool write(uint64_t guest_phys, std::span<const std::byte> src) override;
  [[nodiscard]] simdojo::DmaAccessOutcome read_outcome(uint64_t guest_phys,
                                                       std::span<std::byte> dst) override;
  [[nodiscard]] simdojo::DmaAccessOutcome write_outcome(uint64_t guest_phys,
                                                        std::span<const std::byte> src) override;
  [[nodiscard]] simdojo::DmaAtomicLoadResult atomic_load(uint64_t guest_phys,
                                                         uint32_t width) override;
  [[nodiscard]] simdojo::DmaAccessOutcome atomic_store(uint64_t guest_phys, uint32_t width,
                                                       uint64_t value) override;
  [[nodiscard]] simdojo::DmaAtomicCompareExchangeResult compare_exchange(uint64_t guest_phys,
                                                                         uint32_t width,
                                                                         uint64_t expected,
                                                                         uint64_t desired) override;

private:
  friend class test::VfioDeviceHostTestAccess;

  simdojo::DmaAccessOutcome copy_guest_memory(uint64_t guest_phys, void *data, std::size_t length,
                                              bool to_guest);
  /// @brief Copy a span lying inside one mmap-backed window without entering
  ///        libvfio-user or taking @ref vfu_mutex_ or @ref state_mutex_.
  /// @retval true The whole span was copied.
  /// @retval false The span is not wholly inside one window recorded with a
  ///         host address and granting the needed access. Nothing was copied
  ///         and nothing is decided: the caller must take the serialized path.
  [[nodiscard]] bool copy_mapped_window(uint64_t guest_phys, void *data, std::size_t length,
                                        bool to_guest) const;
  /// @brief Forget every window, waiting out copies still inside one. The
  ///        caller holds @ref state_mutex_.
  void clear_guest_regions_locked();
  /// @brief Shut out the copies that bypass libvfio-user, where there are any.
  ///        The caller holds @ref state_mutex_.
  /// @returns Exclusive ownership of @ref mapped_gate_ on a standalone host,
  ///          and nothing on a host bound to target grants.
  /// @details Keyed on the binding rather than on @ref mapped_fast_path_. The
  /// binding is settled before the host is built, so before any window exists,
  /// whereas the flag turns true only as build() ends; a standalone host that
  /// is still being built therefore takes the gate, which costs a little and
  /// excludes nothing.
  [[nodiscard]] std::optional<util::ObservableSharedMutex::ExclusiveGuard> exclude_mapped_copies();
  [[nodiscard]] simdojo::DmaAccessOutcome atomic_destination(uint64_t guest_phys, uint32_t width,
                                                             bool to_guest) const;
  [[nodiscard]] bool
  finish_session_reset(simdojo::ResetKind kind,
                       std::shared_ptr<simdojo::PciTransportSession> closing_session);
  /// @brief End a connection whose message stream can no longer be trusted.
  /// @details The caller holds @ref vfu_mutex_ and @ref state_mutex_. Shuts
  /// the socket down and discards everything the client had queued on it, so
  /// the serving thread's next read is an end-of-file, which the library
  /// handles as a lost connection. Until then DMA is refused as unavailable.
  void retire_session_locked();
  [[nodiscard]] bool target_quiesce_drained() const noexcept;
  void end_target_quiesce() noexcept;

  const std::string socket_path_;
  simdojo::PciDevice &device_;

  /// @brief Serializes calls into libvfio-user.
  /// @details A device callback on the serving thread can reach guest memory or
  /// raise an interrupt through this host. Other threads must remain excluded.
  std::recursive_mutex vfu_mutex_;

  /// @brief Guards connection, reset, and guest-region state shared with callbacks.
  /// @details On a standalone host @ref guest_regions_ is changed only with
  /// both this and @ref mapped_gate_ held, so holding either one is enough to
  /// read it. On a host bound to target grants it is changed with this alone,
  /// and nothing there reads it holding only the gate.
  mutable std::mutex state_mutex_;

  vfu_ctx *ctx_ = nullptr;
  /// @brief Whether a *client* is attached to the socket.
  bool attached_ = false;
  /// @brief Revoked connection whose drain and reset have not completed yet.
  bool disconnect_in_progress_ = false;
  /// @brief Completed client disconnects, retained across new attachments.
  uint64_t completed_disconnects_ = 0;
  std::optional<simdojo::ResetKind> pending_reset_;
  std::function<void()> bar_completion_; // Used only by the serving thread.
  /// @brief The sinks this host offers, published to the device as one object.
  ///
  /// @details Lives here so its lifetime is the host's: the device holds a
  /// pointer to it for as long as it is attached.
  simdojo::PciDevice::Transport transport_;
  std::shared_ptr<simdojo::PciTransportSession> client_session_;
  VfioTargetGrants *target_grants_ = nullptr;
  uint32_t target_ordinal_ = 0;
  uint32_t target_gpu_id_ = 0;
  PeerMemoryFabric *fabric_ = nullptr;
  std::shared_ptr<VfioQuiesceWake> quiesce_wake_;
  bool quiescing_ = false;
  bool quiesce_pending_ = false;
  std::vector<std::shared_ptr<amdgpu::VmTransferEffectGate>> quiesce_gates_;
  /// @brief Whether this host is the transport the device is attached to.
  ///
  /// @details Distinct from @ref attached_, which is about the client on the
  /// other end of the socket. This one records whether the constructor won the
  /// device, and a host that did not must neither serve it nor detach it.
  bool owns_device_ = false;

  /// @brief Whether serving ends when the client disconnects.
  ///
  /// @details Set when the device shares a BAR by descriptor. Closing the socket
  /// cannot revoke a mapping the client already holds, so a second client could
  /// neither be isolated from the first nor given clean state; refusing to serve
  /// one is honest, where quietly reattaching is not.
  bool single_client_ = false;

  /// @brief Whether @ref enable_message_stores was called. Fixed once built.
  bool message_stores_ = false;

  /// @brief The connected client's socket, or -1 when none is attached.
  /// @details Independent of @ref vfu_mutex_ and @ref state_mutex_ so @ref
  /// force_disconnect can reach it from any thread, including one blocked
  /// inside the library holding @ref vfu_mutex_. Set after a successful
  /// attach and cleared when the library reports the connection lost, which
  /// is before it closes the socket.
  std::atomic<int> connected_fd_{-1};

  /// @brief Set by @ref retire_session_locked until the connection is gone.
  bool session_retired_ = false;

  /// @brief The windows the client has shared, with the host address of each
  ///        one a copy may reach directly.
  ///
  /// @details One record serves both the serialized callbacks and the copies
  /// that bypass the library, rather than a second table of mapped windows that
  /// every insertion, withdrawal and disconnect would have to mirror.
  ///
  /// A host address is recorded only while a client is attached, which is what
  /// lets a copy that finds one skip the attachment check. @ref
  /// record_guest_region drops the address when no client is attached, and
  /// @ref detach and a client disconnect empty the record in the critical
  /// section that clears @ref attached_. A function-level or bus reset does not
  /// empty it: the client stays attached, and the library keeps its windows
  /// mapped without announcing them again.
  GuestRegionMap guest_regions_;
  /// @brief Excludes window withdrawal from copies that bypass libvfio-user.
  ///
  /// @details Held shared for as long as a copy reads @ref guest_regions_ or
  /// touches a window's mapping, and exclusively while a window is recorded or
  /// forgotten. libvfio-user unmaps a window as soon as its unregister callback
  /// returns, so forgetting one waits here for every copy still inside it. A
  /// shared holder only copies bytes: it never takes @ref vfu_mutex_ or @ref
  /// state_mutex_ and never waits on anything, so the serving thread can take
  /// the exclusive side while holding both. Lock order is @ref vfu_mutex_, @ref
  /// state_mutex_, then this.
  ///
  /// A host bound to target grants never takes it. No copy bypasses the
  /// library there, so there is no shared holder to wait for, and the exclusive
  /// side locks every reader shard: a guest whose IOMMU shares memory page by
  /// page would pay that for each of its windows, twice.
  mutable util::ObservableSharedMutex mapped_gate_;
  /// @brief Whether ordinary copies may bypass libvfio-user.
  ///
  /// @details Decided once in build(). False when this function belongs to a
  /// target-grant group: an address there may name a peer BAR, a failed peer
  /// range, or a quiescing owner, and only the grant table can tell.
  ///
  /// A change to @ref guest_regions_ may skip @ref mapped_gate_ exactly where
  /// this can never become true. Anything that lets it become true on a host
  /// bound to target grants must make @ref exclude_mapped_copies take the gate
  /// there again.
  std::atomic<bool> mapped_fast_path_{false};
  bool warned_unreachable_region_ = false;
  uint64_t declined_regions_ = 0;
  uint64_t declined_bytes_ = 0;
  /// Read and publish only from the serving thread while holding vfu_mutex_.
  void refresh_peer_bar_window();
  std::optional<simdojo::PciBarAddressDecoder::Window> last_published_peer_bar_;
};

/// @brief Stop the threads serving @p hosts and wait for them to finish.
/// @details The order is the point. A message store a client has left
/// unanswered holds the library lock that its host's serving thread takes on
/// every pass, so that thread cannot act on a stop request, and joining it
/// would wait on the client. Each host's connection is therefore shut down
/// between asking the threads to stop and joining them.
/// @param[in] threads Pointers to the objects running @ref VfioDeviceHost::run,
///            each offering request_stop() and join().
/// @param[in] hosts Pointers to the hosts those threads serve.
template <typename Threads, typename Hosts>
void stop_serving(const Threads &threads, const Hosts &hosts) {
  for (const auto &thread : threads) {
    thread->request_stop();
  }
  for (const auto &host : hosts) {
    host->force_disconnect();
  }
  for (const auto &thread : threads) {
    thread->join();
  }
}

} // namespace rocjitsu
