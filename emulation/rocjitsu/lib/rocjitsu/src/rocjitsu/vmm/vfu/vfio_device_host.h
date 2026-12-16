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
/// The one exception is a register-width store, when @ref enable_message_stores
/// asks for it. It is sent to the client by the serving thread, with the
/// library's asynchronous DMA call, and the thread that made it is handed a
/// deferred transfer instead of being made to wait: the serving thread is the
/// only one that reads the socket, and it never waits for an answer, so a client
/// command cannot be mistaken for the reply and no lock is held while the client
/// works.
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
#include "rocjitsu/vmm/vfu/message_store.h"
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
                                          uint32_t gpu_id = 0, PeerMemoryFabric *fabric = nullptr);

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
  /// The store is not waited for. @ref prepare_peer_write returns a deferred
  /// transfer for it: submitting queues the store and wakes the serving loop,
  /// which sends it with vfu_sgl_write_async() between protocol messages, and
  /// polling reports Unavailable until the client has answered. The thread that
  /// issued it holds neither @ref vfu_mutex_ nor a transport lease while it
  /// waits, so the serving thread can always answer the client, and the
  /// client's reply, read by the serving thread, cannot be mistaken for a
  /// command that crossed it. A caller that cannot hold a deferred transfer
  /// (a plain write()) is refused such a store with a fault instead of being
  /// made to wait.
  ///
  /// Needs a libvfio-user with the asynchronous DMA calls, and a client that
  /// has not negotiated twin_socket (the library sends the reply there). A
  /// client that negotiates a transfer limit under the width of a store splits
  /// it across that many messages instead of refusing it; this host cannot see
  /// that limit and so cannot detect or prevent the split.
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

  /// @brief Record a window the client shared without a descriptor to map.
  /// @details Only a message-store host keeps these: it is how a register store
  /// to one is recognised without entering libvfio-user, so a worker thread that
  /// holds a lock the serving thread may wait on never needs the library lock.
  void record_message_window(const simdojo::DmaRegion &region);
  /// @brief Forget a window recorded by @ref record_message_window.
  void forget_message_window(const simdojo::DmaRegion &region);

  /// @brief Fail the message stores still queued inside a window the client
  ///        withdrew. Called from the unregister callback, on the serving thread.
  /// @details A store the library already sent cannot be taken back; it
  /// completes or fails on its own.
  void discard_message_stores(const simdojo::DmaRegion &region);

  /// @brief Detach this host from the device.
  /// @details Clears the sinks the device holds, so a device that outlives its
  /// transport cannot call into freed state. Called from the destructor, and
  /// callable earlier during an orderly shutdown. Message stores still in
  /// progress end as Revoked.
  void detach();

  /// @brief Device this host serves, for the protocol callbacks to dispatch to.
  [[nodiscard]] simdojo::PciDevice &device() { return device_; }

  /// @brief Record a reset requested from inside libvfio-user dispatch.
  /// @details The serving loop performs the reset after leaving the library and
  /// releasing @ref vfu_mutex_, so draining device work cannot deadlock with a
  /// worker already waiting to enter the transport.
  void request_reset(simdojo::ResetKind kind);

  /// @brief Force the connected client's socket closed, from any thread.
  /// @details Shutting the socket down ends the connection immediately, which
  /// the library treats as a lost connection, the same as any other
  /// disconnect. Used by @ref detach so a client that is silent cannot keep the
  /// host alive. Harmless when no client is connected.
  void force_disconnect() noexcept;

  /// @brief Ask for @p work to run on the serving thread, one request at a time.
  ///
  /// @details The device is otherwise touched only by protocol callbacks, which
  /// all arrive on the serving thread. A thread that wants to make the device
  /// act on its own -- to raise an interrupt for something the guest did not
  /// ask for -- hands the work here rather than reaching into the device, so
  /// that invariant holds rather than being widened to a second thread.
  ///
  /// Deliberately not "run it under the transport's lock". That lock is held
  /// across protocol dispatch, which can block reading from a stalled client,
  /// so waiting for it would let one guest make the caller unresponsive -- and
  /// the caller here is the thread that handles shutdown signals.
  ///
  /// This is deliberately NOT a general work queue, and should not become one
  /// without the semantics a producer of completions or faults would need. What
  /// it promises is only what the one-shot request it exists for needs:
  /// - **At most one request is outstanding**, where outstanding means accepted
  ///   but not yet finished -- not merely not yet picked up. A second while one
  ///   is outstanding is REFUSED, so a caller is told rather than having its work
  ///   silently dropped.
  /// - **Latency is bounded by one transport poll**, because the serving thread
  ///   drains before it waits. It is not immediate, and there is no wake-up: a
  ///   caller needing promptness needs a different mechanism.
  /// - **@p work must not throw.** It runs on the serving thread, so an escaping
  ///   exception terminates the process.
  /// - **It may never run.** If serving stops first the request is discarded.
  /// - **State referenced by @p work must stay alive until the request has
  ///   finished or the serving thread has stopped.** The request is one-shot
  ///   but asynchronous: an accepted callback can still be executing while
  ///   the caller moves on, so anything it touches by reference must outlive
  ///   that window.
  ///
  /// @param[in] work What the serving thread should do.
  /// @retval true The request was accepted and will run, unless serving stops.
  /// @retval false A request is already outstanding; @p work was not taken.
  [[nodiscard]] bool ask_serving_thread(std::function<void()> work);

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
  /// @brief A deferred transfer for a register store to a window the client
  ///        shared without mapping it, or nullopt if @p iova is not one.
  [[nodiscard]] std::optional<amdgpu::VmTransferToken>
  prepare_message_store(uint64_t iova, std::span<const std::byte> bytes,
                        const std::shared_ptr<amdgpu::VmTransferEffectGate> &gate,
                        const amdgpu::GpuVmAccess *executing_access,
                        const amdgpu::VmTranslation *selected_translation);
  /// @brief Send the queued message stores. Serving thread only, with @ref
  ///        vfu_mutex_ held.
  void drain_message_stores();
  /// @brief Whether [@p guest_phys, @p guest_phys + @p length) lies inside one
  ///        window recorded by @ref record_message_window that grants writes.
  [[nodiscard]] bool in_message_window(uint64_t guest_phys, std::size_t length) const;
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
  [[nodiscard]] bool target_quiesce_drained() const noexcept;
  void end_target_quiesce() noexcept;

  const std::string socket_path_;
  simdojo::PciDevice &device_;

  /// @brief Serializes calls into libvfio-user.
  /// @details Reentrant because work marshalled onto the serving thread may
  /// call a device hook that reaches guest memory or raises an interrupt through
  /// this host. Other threads must still be excluded from libvfio-user.
  std::recursive_mutex vfu_mutex_;

  /// @brief Guards connection, reset, and guest-region state shared with callbacks.
  /// @details On a standalone host @ref guest_regions_ is changed only with
  /// both this and @ref mapped_gate_ held, so holding either one is enough to
  /// read it. On a host bound to target grants it is changed with this alone,
  /// and nothing there reads it holding only the gate.
  mutable std::mutex state_mutex_;

  /// @brief The single outstanding request, and the lock guarding it.
  ///
  /// @details Its own lock rather than the library and callback-state locks, so handing work over
  /// never waits on protocol dispatch. One slot rather than a queue: see
  /// ask_serving_thread() for why this is not a general work queue.
  std::mutex asked_mutex_;
  std::optional<std::function<void()>> asked_;
  /// @brief Set while the serving thread is running a request it already took.
  bool asked_running_ = false;
  vfu_ctx *ctx_ = nullptr;
  /// @brief Whether a *client* is attached to the socket.
  bool attached_ = false;
  /// @brief Revoked connection whose drain and reset have not completed yet.
  bool disconnect_in_progress_ = false;
  /// @brief Completed client disconnects, retained across new attachments.
  uint64_t completed_disconnects_ = 0;
  std::optional<simdojo::ResetKind> pending_reset_;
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
  /// @brief The queue of message stores waiting for the serving loop; set with
  ///        @ref message_stores_.
  std::shared_ptr<MessageStoreChannel> message_store_;
  /// @brief The windows the client shared without a descriptor to map. A leaf
  ///        lock: nothing is called, and nothing else is taken, while it is held.
  mutable std::mutex message_window_mutex_;
  std::vector<simdojo::DmaRegion> message_windows_;
  /// @brief Whether a plain write to a message window was already reported.
  std::atomic<bool> warned_plain_message_store_{false};

  /// @brief The connected client's socket, or -1 when none is attached.
  /// @details Independent of @ref vfu_mutex_ and @ref state_mutex_ so @ref
  /// force_disconnect can reach it from any thread, including one blocked
  /// inside the library holding @ref vfu_mutex_. Set after a successful
  /// attach and cleared with @ref attached_; a stale value past that point
  /// names a socket this host no longer owns, which @ref force_disconnect
  /// tolerates (shutdown(2) on a closed or reused descriptor either fails
  /// harmlessly or reaches something this host no longer cares about).
  std::atomic<int> connected_fd_{-1};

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

} // namespace rocjitsu
