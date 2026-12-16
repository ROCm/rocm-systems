// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#include "rocjitsu/vmm/vfu/vfio_device_host.h"

#include "rocjitsu/vm/amdgpu/pci/gpu_pci_device.h"
#include "rocjitsu/vm/peer_memory_fabric.h"
#include "rocjitsu/vmm/vfu/bus_plan.h"
#include "rocjitsu/vmm/vfu/message_store.h"
#include "rocjitsu/vmm/vfu/vfio_target_grants.h"

#include "util/log.h"
#include "util/shared_memory.h"

// libvfio-user's headers pull in <stdint.h>, <sys/uio.h> and others before
// opening their own linkage block, so those are included first here, outside the
// wrapper, rather than being dragged into C linkage by it. The C++ spelling is
// used where there is one; the rest are POSIX interfaces with no C++ header.
//
// The wrapper is then only around libvfio-user's own declarations. v0.8 guards
// them itself, which makes this nest harmlessly, but releases before it do not,
// and a consumer building against one of those otherwise has to work around the
// name mangling from outside the project.
#include <cstdint>

#include <sys/queue.h>
#include <sys/uio.h>
#include <syslog.h>
#include <unistd.h>

extern "C" {
#include <libvfio-user.h>
#include <pci_caps/msix.h>
#include <pci_caps/px.h>
}

#include <endian.h>
#include <linux/pci_regs.h>
#include <poll.h>
#include <sys/mman.h>
#include <sys/socket.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <cerrno>
#include <chrono>
#include <cstring>
#include <format>
#include <limits>
#include <memory>
#include <new>
#include <optional>
#include <shared_mutex>
#include <utility>
#include <vector>

namespace rocjitsu {
namespace {

/// @brief Longest a serving thread waits for socket activity before rechecking
/// its stop token.
///
/// @details Two things wait on it, not one: shutdown, and any work handed over
/// by ask_serving_thread(), which the serving thread only picks up when this
/// poll returns. Raising it lengthens both, so a request that looks instant
/// from the caller can sit here for the whole interval.
constexpr int kPollTimeoutMs = 100;

/// @brief Bytes one message-table entry occupies: two address words, a data
/// word and a vector-control word.
constexpr uint64_t kMsixEntryBytes = 16;

/// @brief Bytes one word of the pending-bit array occupies; the array is words
/// of 64 bits rather than a byte per vector.
constexpr uint64_t kMsixPendingWordBytes = 8;

/// @brief Scatter-gather entries a transfer is attempted with before the
/// library is asked how many it actually needs.
constexpr std::size_t kInitialSgEntries = 8;

class TerminalPeerTransfer final : public amdgpu::VmDeferredTransfer {
public:
  explicit TerminalPeerTransfer(amdgpu::VmAccessOutcome outcome) : outcome_(outcome) {}
  void submit(CacheAllocation) override {}
  [[nodiscard]] amdgpu::VmAccessOutcome poll(std::span<std::byte>) override { return outcome_; }
  [[nodiscard]] amdgpu::VmAccessOutcome reconcile_revocation(std::span<std::byte>) override {
    return outcome_;
  }
  void cancel() noexcept override {}

private:
  amdgpu::VmAccessOutcome outcome_;
};

std::optional<amdgpu::VmTransferToken> terminal_peer_token(std::size_t length,
                                                           amdgpu::VmAccessOutcome outcome) {
  return amdgpu::VmTransferToken(std::make_unique<TerminalPeerTransfer>(outcome), length);
}

// Process peer PTEs select the CU cache policy. Until the translated PCI path
// can retain and invalidate those cache tags through the guest's hub/TLB
// invalidation, silently treating a cacheable PTE as uncached would acknowledge
// a memory operation with the wrong visibility semantics. VMID 0 is the GART
// path used by MES and SDMA, which does not issue CU cache fills.
bool unsupported_cacheable_peer_pte(const amdgpu::GpuVmAccess &access,
                                    const amdgpu::VmTranslation &translation) {
  return access.info().vmid != 0 && translation.mtype != amdgpu::Mtype::UC;
}

/// Hold every mmap-backed SG entry until a mixed target/ordinary transfer has
/// validated its complete span. Releasing the entries marks writes dirty.
struct PreparedMappedSpan {
  vfu_ctx_t *ctx = nullptr;
  std::size_t segment_count = 0;
  std::unique_ptr<std::byte[]> sgl_storage;
  std::unique_ptr<iovec[]> segments;

  ~PreparedMappedSpan() {
    if (segments != nullptr) {
      vfu_sgl_put(ctx, reinterpret_cast<dma_sg_t *>(sgl_storage.get()), segments.get(),
                  segment_count);
    }
  }

  void copy(void *data, bool to_guest) const {
    auto *cursor = static_cast<std::byte *>(data);
    for (std::size_t index = 0; index < segment_count; ++index) {
      const iovec &segment = segments[index];
      auto *const guest = static_cast<std::byte *>(segment.iov_base);
      if (to_guest) {
        util::store_once(guest, cursor, segment.iov_len);
      } else {
        util::load_once(cursor, guest, segment.iov_len);
      }
      cursor += segment.iov_len;
    }
  }
};

/// @brief The library's completion of a store sent with vfu_sgl_write_async().
/// @details Runs on the serving thread, inside vfu_run_ctx(), or from the call
/// that finds the connection lost, which reports ENOTCONN for every store still
/// waiting.
void message_store_done(vfu_ctx_t *, void *cb_data, int error) {
  const std::unique_ptr<std::shared_ptr<MessageStoreChannel::Request>> request(
      static_cast<std::shared_ptr<MessageStoreChannel::Request> *>(cb_data));
  if (error == 0) {
    (*request)->complete(amdgpu::VmAccessOutcome::Complete);
    return;
  }
  // A lost connection is reported as ENOTCONN, which a client can also choose
  // for a refusal; the two are told apart by the reset, which has already ended
  // the request by the time the library reports the loss (see request_reset()),
  // so its outcome is Revoked whatever is recorded here.
  if (!(*request)->retired()) {
    util::Logger::warn(std::format("vfu: the client refused a {}-byte store to {:#x}: {}",
                                   (*request)->length(), (*request)->guest_phys(),
                                   std::strerror(error)));
  }
  (*request)->complete(amdgpu::VmAccessOutcome::Faulted);
}

std::unique_ptr<PreparedMappedSpan> prepare_mapped_span(vfu_ctx_t *ctx, uint64_t guest_phys,
                                                        std::size_t length, bool to_guest) {
  const std::size_t sg_entry_size = dma_sg_size();
  if (sg_entry_size == 0 ||
      sg_entry_size > std::numeric_limits<std::size_t>::max() / kInitialSgEntries) {
    return nullptr;
  }
  auto prepared = std::unique_ptr<PreparedMappedSpan>(new (std::nothrow) PreparedMappedSpan{});
  if (prepared == nullptr) {
    return nullptr;
  }
  prepared->ctx = ctx;
  std::size_t capacity = kInitialSgEntries;
  prepared->sgl_storage.reset(new (std::nothrow) std::byte[sg_entry_size * capacity]{});
  if (prepared->sgl_storage == nullptr) {
    return nullptr;
  }

  int nr_sgs = vfu_addr_to_sgl(ctx, reinterpret_cast<vfu_dma_addr_t>(guest_phys), length,
                               reinterpret_cast<dma_sg_t *>(prepared->sgl_storage.get()), capacity,
                               to_guest ? PROT_WRITE : PROT_READ);
  if (nr_sgs < 0) {
    // The library reports an insufficient SG array as -(needed) - 1.
    const std::size_t needed = static_cast<std::size_t>(-nr_sgs - 1);
    if (needed <= capacity || needed > LIBVFIO_USER_MAX_DMA_REGIONS ||
        needed > std::numeric_limits<std::size_t>::max() / sg_entry_size) {
      return nullptr;
    }
    capacity = needed;
    prepared->sgl_storage.reset(new (std::nothrow) std::byte[sg_entry_size * capacity]{});
    if (prepared->sgl_storage == nullptr) {
      return nullptr;
    }
    nr_sgs = vfu_addr_to_sgl(ctx, reinterpret_cast<vfu_dma_addr_t>(guest_phys), length,
                             reinterpret_cast<dma_sg_t *>(prepared->sgl_storage.get()), capacity,
                             to_guest ? PROT_WRITE : PROT_READ);
  }
  if (nr_sgs <= 0) {
    return nullptr;
  }
  prepared->segment_count = static_cast<std::size_t>(nr_sgs);
  for (std::size_t index = 0; index < prepared->segment_count; ++index) {
    auto *segment =
        reinterpret_cast<dma_sg_t *>(prepared->sgl_storage.get() + index * sg_entry_size);
    if (!vfu_sg_is_mappable(ctx, segment)) {
      util::Logger::warn(std::format(
          "vfu: refusing to reach {:#x}+{} because it is outside this transport's mmap-only policy",
          guest_phys, length));
      return nullptr;
    }
  }

  prepared->segments.reset(new (std::nothrow) iovec[prepared->segment_count]{});
  if (prepared->segments == nullptr) {
    return nullptr;
  }
  auto *sgl = reinterpret_cast<dma_sg_t *>(prepared->sgl_storage.get());
  if (vfu_sgl_get(ctx, sgl, prepared->segments.get(), prepared->segment_count, 0) < 0) {
    prepared->segments.reset();
    return nullptr;
  }
  std::size_t mapped_length = 0;
  for (std::size_t index = 0; index < prepared->segment_count; ++index) {
    const iovec &segment = prepared->segments[index];
    if (segment.iov_base == nullptr || segment.iov_len == 0 ||
        segment.iov_len > length - mapped_length) {
      return nullptr;
    }
    mapped_length += segment.iov_len;
  }
  if (mapped_length != length) {
    return nullptr;
  }
  return prepared;
}

VfioDeviceHost &host_of(vfu_ctx_t *ctx) {
  return *static_cast<VfioDeviceHost *>(vfu_get_private(ctx));
}

simdojo::PciDevice &device_of(vfu_ctx_t *ctx) { return host_of(ctx).device(); }

void forward_library_log(vfu_ctx_t * /*ctx*/, int level, const char *message) {
  if (level <= LOG_WARNING) {
    util::Logger::warn(std::format("vfu: {}", message));
  }
}

// libvfio-user identifies a region only by the callback it was registered with,
// so each BAR needs its own function to recover which BAR was accessed.
//
// The library turns a negative return into a protocol error using errno, and a
// device only reports that it rejected the access, so errno is set here rather
// than left holding whatever the last unrelated call put there. C++ exceptions
// must not unwind through the library's C frames either.
template <int Bar>
ssize_t bar_trampoline(vfu_ctx_t *ctx, char *buf, std::size_t count, loff_t offset,
                       const bool is_write) {
  const std::span bytes(reinterpret_cast<std::byte *>(buf), count);
  const int64_t serviced =
      device_of(ctx).bar_access(Bar, bytes, static_cast<uint64_t>(offset), is_write);
  if (serviced < 0) {
    errno = EINVAL;
    return -1;
  }
  return static_cast<ssize_t>(serviced);
}

constexpr std::array<vfu_region_access_cb_t *, 6> kBarTrampolines = {
    &bar_trampoline<0>, &bar_trampoline<1>, &bar_trampoline<2>,
    &bar_trampoline<3>, &bar_trampoline<4>, &bar_trampoline<5>,
};

/// @brief Whether a shared window is backed by a mapping in this process.
///
/// @details The library maps a window in only when the client shared it
/// mmap-ably, so a host address is exactly that signal for ordinary guest RAM.
/// A descriptor-backed window serviced by file I/O and one that must be
/// fetched over the protocol otherwise remain indistinguishable here.
bool is_mmap_backed(const vfu_dma_info_t &info) { return info.vaddr != nullptr; }

/// @brief How many bytes of a shared window, from its first, the library's
///        mapping holds.
///
/// @details The library maps a window's length rounded up to a whole page,
/// starting from its file offset rounded down to one, and reports the window at
/// the offset's remainder inside that mapping. A window whose file offset is
/// not page aligned can therefore have a tail the mapping does not reach, so
/// the window is measured against the mapping the library reports rather than
/// trusted to be addressable for its whole length.
///
/// The library itself does not make that check: it builds the address of any
/// byte of the window from the window's start, so a copy into the tail would
/// land past the mapping, in whatever this process has mapped next.
///
/// This bounds a window by its mapping, not by the client's file. The library
/// maps past the end of a file that is shorter than the window it was shared
/// for, and does not report the descriptor, so such a window still counts as
/// covered here and touching its tail raises SIGBUS.
uint64_t covered_window_bytes(const vfu_dma_info_t &info) {
  if (info.vaddr == nullptr) {
    return 0;
  }
  const auto mapping_base = reinterpret_cast<std::uintptr_t>(info.mapping.iov_base);
  const auto window_base = reinterpret_cast<std::uintptr_t>(info.vaddr);
  if (window_base < mapping_base || window_base - mapping_base >= info.mapping.iov_len) {
    return 0;
  }
  return std::min<uint64_t>(info.iova.iov_len, info.mapping.iov_len - (window_base - mapping_base));
}

/// @brief Where this process can address every byte of a shared window, or
///        nullptr when the library's mapping does not cover all of it.
std::byte *whole_window_address(const vfu_dma_info_t &info) {
  return covered_window_bytes(info) == info.iova.iov_len ? static_cast<std::byte *>(info.vaddr)
                                                         : nullptr;
}

simdojo::DmaRegion to_dma_region(const vfu_dma_info_t &info) {
  return {
      .guest_phys = reinterpret_cast<uint64_t>(info.iova.iov_base),
      .length = info.iova.iov_len,
      .access =
          ((info.prot & PROT_READ) != 0 ? simdojo::DmaAccess::Read : simdojo::DmaAccess::None) |
          ((info.prot & PROT_WRITE) != 0 ? simdojo::DmaAccess::Write : simdojo::DmaAccess::None)};
}

void dma_register_trampoline(vfu_ctx_t *ctx, vfu_dma_info_t *info) {
  const simdojo::DmaRegion region = to_dma_region(*info);
  // Telling the device about a window it could never read would leave it holding
  // a mapping every access fails against. The request itself still succeeds --
  // the protocol offers no way to refuse one window -- so the window is counted
  // and dropped here rather than handed on.
  if (!is_mmap_backed(*info)) {
    if (host_of(ctx).register_standard_peer_map(region)) {
      return;
    }
    // A message-store host sends a register-width store to a window like
    // this one (see prepare_message_store()), so it is not actually
    // unreachable -- counting it here would blame a store that may go on to
    // succeed on the same diagnostic a truly unusable window uses.
    if (!host_of(ctx).message_stores_enabled()) {
      host_of(ctx).note_unreachable_region(region);
    } else {
      host_of(ctx).record_message_window(region);
    }
    return;
  }
  // A client may re-register a window it already holds; the library reports that
  // as a fresh mapping, so the device is told only about genuinely new ones.
  if (host_of(ctx).record_guest_region(region, whole_window_address(*info),
                                       covered_window_bytes(*info))) {
    device_of(ctx).dma_map(region);
  }
}

void dma_unregister_trampoline(vfu_ctx_t *ctx, vfu_dma_info_t *info) {
  if (!is_mmap_backed(*info)) {
    const simdojo::DmaRegion region = to_dma_region(*info);
    host_of(ctx).unregister_standard_peer_map(region);
    host_of(ctx).forget_message_window(region);
    // The window is going away: a store still waiting for the serving loop must
    // not be sent into it after the client has been told it is gone.
    host_of(ctx).discard_message_stores(region);
    return;
  }
  const simdojo::DmaRegion region = to_dma_region(*info);
  // The library drops the window once this returns, so withdraw both records.
  device_of(ctx).dma_unmap(region);
  host_of(ctx).forget_guest_region(region);
}

int quiesce_trampoline(vfu_ctx_t *ctx) { return host_of(ctx).begin_target_quiesce(); }

simdojo::ResetKind to_reset_kind(vfu_reset_type_t type) {
  switch (type) {
  case VFU_RESET_PCI_FLR:
    return simdojo::ResetKind::FunctionLevel;
  case VFU_RESET_LOST_CONN:
    return simdojo::ResetKind::LostConnection;
  case VFU_RESET_DEVICE:
    break;
  }
  return simdojo::ResetKind::Bus;
}

int reset_trampoline(vfu_ctx_t *ctx, vfu_reset_type_t type) {
  host_of(ctx).request_reset(to_reset_kind(type));
  return 0;
}

} // namespace

VfioDeviceHost::VfioDeviceHost(std::string socket_path, simdojo::PciDevice &device)
    : socket_path_(std::move(socket_path)), device_(device) {
  quiesce_wake_ = std::make_shared<VfioQuiesceWake>();
  transport_ = {.irq = this, .dma = this};
  owns_device_ = device_.attach_transport(&transport_);
  // Claiming is a host-lifetime reservation. A guest-facing session begins only
  // after libvfio-user accepts a client, so state cannot accidentally bind to
  // this host before there is a peer to own it.
  if (owns_device_) {
    std::shared_ptr<simdojo::PciTransportSession> idle =
        device_.revoke_transport_session(&transport_);
    if (idle != nullptr) {
      idle->wait_until_drained();
    }
  }
  if (!owns_device_) {
    util::Logger::warn(std::format(
        "vfu: cannot serve {}: the device is already served by another transport", socket_path_));
  }
}

VfioDeviceHost::~VfioDeviceHost() {
  detach();
  // Serialized like every other entry into the library: destruction can invoke
  // device callbacks, and a stray transport call must not overlap it.
  const std::lock_guard lock(vfu_mutex_);
  if (ctx_ != nullptr) {
    vfu_destroy_ctx(ctx_);
    ctx_ = nullptr;
  }
}

void VfioDeviceHost::detach() {
  // Conditional on having attached in the first place. A host that lost the
  // device to another transport never installed itself, and detaching
  // unconditionally would take the winner's sinks away -- turning a refused
  // second transport into a broken first one.
  if (!owns_device_) {
    return;
  }
  if (message_store_ != nullptr) {
    message_store_->retire();
  }
  force_disconnect();
  std::shared_ptr<simdojo::PciTransportSession> closing;
  {
    const std::lock_guard lock(state_mutex_);
    attached_ = false;
    disconnect_in_progress_ = false;
    connected_fd_.store(-1, std::memory_order_release);
    pending_reset_.reset();
    closing = device_.revoke_transport_session(&transport_);
    client_session_.reset();
    clear_guest_regions_locked();
  }
  if (closing != nullptr && target_grants_ != nullptr) {
    target_grants_->revoke_session(target_ordinal_, closing->generation());
  }
  if (closing != nullptr) {
    (void)finish_session_reset(simdojo::ResetKind::LostConnection, std::move(closing));
  }

  // Checked against this host's own record, so a host that never won the device
  // cannot release the one that did. detach_transport also drains a session if
  // a future caller reaches this path without the explicit revoke above.
  owns_device_ = !device_.detach_transport(&transport_);
}

void VfioDeviceHost::force_disconnect() noexcept {
  const int fd = connected_fd_.load(std::memory_order_acquire);
  if (fd >= 0) {
    (void)::shutdown(fd, SHUT_RDWR);
  }
}

VfioDeviceHost::ClientSnapshot VfioDeviceHost::client_snapshot() const {
  const std::lock_guard lock(state_mutex_);
  return {.attached = attached_,
          .disconnect_in_progress = disconnect_in_progress_,
          .completed_disconnects = completed_disconnects_};
}

bool VfioDeviceHost::enable_target_grants(VfioTargetGrants &grants, uint32_t ordinal,
                                          uint32_t gpu_id, PeerMemoryFabric *fabric) {
  // build() creates the context under this lock, so holding it makes the
  // refusal below and build()'s reading of the binding see each other.
  const std::lock_guard vfu_lock(vfu_mutex_);
  const std::lock_guard lock(state_mutex_);
  if (ctx_ != nullptr || target_grants_ != nullptr || message_stores_ || quiesce_wake_->fd() < 0 ||
      !grants.bind(ordinal, *this, gpu_id)) {
    return false;
  }
  target_grants_ = &grants;
  target_ordinal_ = ordinal;
  target_gpu_id_ = gpu_id;
  fabric_ = fabric;
  return true;
}

bool VfioDeviceHost::enable_message_stores() {
  const std::lock_guard vfu_lock(vfu_mutex_);
  const std::lock_guard lock(state_mutex_);
  if (ctx_ != nullptr || target_grants_ != nullptr) {
    return false;
  }
  if (message_store_ == nullptr) {
    message_store_ = MessageStoreChannel::create();
    if (message_store_ == nullptr) {
      return false;
    }
  }
  message_stores_ = true;
  return true;
}

void VfioDeviceHost::record_message_window(const simdojo::DmaRegion &region) {
  const std::lock_guard lock(message_window_mutex_);
  for (const simdojo::DmaRegion &known : message_windows_) {
    if (known.guest_phys == region.guest_phys && known.length == region.length) {
      return;
    }
  }
  message_windows_.push_back(region);
}

void VfioDeviceHost::forget_message_window(const simdojo::DmaRegion &region) {
  const std::lock_guard lock(message_window_mutex_);
  std::erase_if(message_windows_, [&region](const simdojo::DmaRegion &known) {
    return known.guest_phys == region.guest_phys && known.length == region.length;
  });
}

bool VfioDeviceHost::in_message_window(uint64_t guest_phys, std::size_t length) const {
  const std::lock_guard lock(message_window_mutex_);
  return std::ranges::any_of(message_windows_, [&](const simdojo::DmaRegion &window) {
    return simdojo::contains(window.access, simdojo::DmaAccess::Write) &&
           guest_phys >= window.guest_phys && guest_phys - window.guest_phys < window.length &&
           length <= window.length - (guest_phys - window.guest_phys);
  });
}

void VfioDeviceHost::discard_message_stores(const simdojo::DmaRegion &region) {
  if (message_store_ != nullptr) {
    (void)message_store_->discard_queued(region.guest_phys, region.length);
  }
}

bool VfioDeviceHost::can_route_peer(uint32_t owner_gpu_id) const {
  // Standalone grant fixtures can operate without a fabric endpoint. Served
  // peer traffic always installs one and must have an executable route.
  return fabric_ == nullptr || fabric_->can_route(target_gpu_id_, owner_gpu_id);
}

std::optional<amdgpu::VmTransferToken>
VfioDeviceHost::prepare_peer_read(uint64_t requester_generation, uint64_t iova, std::size_t length,
                                  const std::shared_ptr<amdgpu::VmTransferEffectGate> &gate,
                                  const amdgpu::GpuVmAccess *executing_access, uint64_t gpu_va,
                                  const amdgpu::VmTranslation *selected_translation,
                                  const std::optional<amdgpu::MemoryPtEpoch> &pt_epoch) {
  if (target_grants_ == nullptr || length == 0) {
    return std::nullopt;
  }
  auto prepared =
      target_grants_->prepare_peer(target_ordinal_, requester_generation, iova, length, false);
  if (prepared.kind == VfioTargetGrants::PeerKind::OrdinaryRam) {
    return std::nullopt;
  }
  if (prepared.kind != VfioTargetGrants::PeerKind::Ready || fabric_ == nullptr) {
    return terminal_peer_token(length, amdgpu::VmAccessOutcome::Faulted);
  }
  if (executing_access == nullptr || selected_translation == nullptr || !pt_epoch || !*pt_epoch) {
    return terminal_peer_token(length, amdgpu::VmAccessOutcome::Revoked);
  }
  if (executing_access->retain_effect_gate() != gate) {
    return terminal_peer_token(length, amdgpu::VmAccessOutcome::Revoked);
  }
  if (unsupported_cacheable_peer_pte(*executing_access, *selected_translation)) {
    return terminal_peer_token(length, amdgpu::VmAccessOutcome::Faulted);
  }
  auto snapshot = std::move(prepared.snapshot);
  const PeerMemoryFabric::TraceOrigin trace_origin{
      .map_id = snapshot.map_id, .gpu_va = gpu_va, .iova = iova};
  const uint32_t owner_gpu_id = snapshot.owner_gpu_id;
  auto backing = snapshot.retain_backing_range();
  auto captured_admission = target_grants_->capture_admission(snapshot);
  const amdgpu::GpuVmAccess captured_access = *executing_access;
  const amdgpu::VmTranslation selected = *selected_translation;
  auto admission = [captured_admission = std::move(captured_admission), captured_access, selected,
                    gpu_va, iova, length](const amdgpu::GpuBackingRange &, bool write,
                                          amdgpu::MemoryIngressPermit &) {
    if (write) {
      return PeerMemoryFabric::EffectAuthority(
          {.outcome = amdgpu::VmAccessOutcome::Revoked, .permit = {}});
    }
    const amdgpu::VmAccessOutcome outcome = captured_access.validate_deferred_system_span(
        gpu_va, iova, length, amdgpu::VmAccessKind::Read, selected);
    if (outcome != amdgpu::VmAccessOutcome::Complete) {
      return PeerMemoryFabric::EffectAuthority({.outcome = outcome, .permit = {}});
    }
    return PeerMemoryFabric::EffectAuthority(captured_admission());
  };
  PeerMemoryFabric::PreEffectAdmission admit_pt = [captured_access, expected = *pt_epoch] {
    return captured_access.admit_pt_rewalk(expected);
  };
  auto transfer = fabric_->prepare_read(target_gpu_id_, owner_gpu_id, std::move(backing), gate,
                                        std::move(admission), std::move(admit_pt), trace_origin);
  if (!transfer) {
    return terminal_peer_token(length, transfer.outcome);
  }
  return amdgpu::VmTransferToken(std::move(transfer.operation), length);
}

std::optional<amdgpu::VmTransferToken>
VfioDeviceHost::prepare_peer_write(uint64_t requester_generation, uint64_t iova,
                                   std::span<const std::byte> bytes,
                                   const std::shared_ptr<amdgpu::VmTransferEffectGate> &gate,
                                   const amdgpu::GpuVmAccess *executing_access, uint64_t gpu_va,
                                   const amdgpu::VmTranslation *selected_translation,
                                   const std::optional<amdgpu::MemoryPtEpoch> &pt_epoch) {
  if (bytes.empty()) {
    return std::nullopt;
  }
  // A message-store host is standalone: it has no peer BAR table to ask.
  if (message_store_ != nullptr) {
    return prepare_message_store(iova, bytes, gate, executing_access, selected_translation);
  }
  if (target_grants_ == nullptr) {
    return std::nullopt;
  }
  auto prepared =
      target_grants_->prepare_peer(target_ordinal_, requester_generation, iova, bytes.size(), true);
  if (prepared.kind == VfioTargetGrants::PeerKind::OrdinaryRam) {
    return std::nullopt;
  }
  if (prepared.kind != VfioTargetGrants::PeerKind::Ready || fabric_ == nullptr) {
    return terminal_peer_token(bytes.size(), amdgpu::VmAccessOutcome::Faulted);
  }
  if (executing_access == nullptr || selected_translation == nullptr || !pt_epoch || !*pt_epoch) {
    return terminal_peer_token(bytes.size(), amdgpu::VmAccessOutcome::Revoked);
  }
  if (executing_access->retain_effect_gate() != gate) {
    return terminal_peer_token(bytes.size(), amdgpu::VmAccessOutcome::Revoked);
  }
  if (unsupported_cacheable_peer_pte(*executing_access, *selected_translation)) {
    return terminal_peer_token(bytes.size(), amdgpu::VmAccessOutcome::Faulted);
  }
  auto snapshot = std::move(prepared.snapshot);
  const PeerMemoryFabric::TraceOrigin trace_origin{
      .map_id = snapshot.map_id, .gpu_va = gpu_va, .iova = iova};
  const uint32_t owner_gpu_id = snapshot.owner_gpu_id;
  auto backing = snapshot.retain_backing_range();
  auto captured_admission = target_grants_->capture_admission(snapshot);
  const amdgpu::GpuVmAccess captured_access = *executing_access;
  const amdgpu::VmTranslation selected = *selected_translation;
  auto admission = [captured_admission = std::move(captured_admission), captured_access, selected,
                    gpu_va, iova, length = bytes.size()](
                       const amdgpu::GpuBackingRange &, bool write, amdgpu::MemoryIngressPermit &) {
    if (!write) {
      return PeerMemoryFabric::EffectAuthority(
          {.outcome = amdgpu::VmAccessOutcome::Revoked, .permit = {}});
    }
    const amdgpu::VmAccessOutcome outcome = captured_access.validate_deferred_system_span(
        gpu_va, iova, length, amdgpu::VmAccessKind::Write, selected);
    if (outcome != amdgpu::VmAccessOutcome::Complete) {
      return PeerMemoryFabric::EffectAuthority({.outcome = outcome, .permit = {}});
    }
    return PeerMemoryFabric::EffectAuthority(captured_admission());
  };
  PeerMemoryFabric::PreEffectAdmission admit_pt = [captured_access, expected = *pt_epoch] {
    return captured_access.admit_pt_rewalk(expected);
  };
  auto transfer =
      fabric_->prepare_write(target_gpu_id_, owner_gpu_id, std::move(backing), bytes, gate,
                             std::move(admission), std::move(admit_pt), trace_origin);
  if (!transfer) {
    return terminal_peer_token(bytes.size(), transfer.outcome);
  }
  return amdgpu::VmTransferToken(std::move(transfer.operation), bytes.size());
}

std::optional<amdgpu::VmTransferToken>
VfioDeviceHost::prepare_message_store(uint64_t iova, std::span<const std::byte> bytes,
                                      const std::shared_ptr<amdgpu::VmTransferEffectGate> &gate,
                                      const amdgpu::GpuVmAccess *executing_access,
                                      const amdgpu::VmTranslation *selected_translation) {
  // Every tokenized store the GPU makes asks here, nearly all of them to guest
  // RAM. Anything that is not a register-width store, or that lies inside a
  // window the library mapped, is answered without taking the library lock.
  if (bytes.size() > MessageStoreChannel::kMaxBytes || !std::has_single_bit(bytes.size()) ||
      iova % bytes.size() != 0) {
    return std::nullopt;
  }
  if (mapped_fast_path_.load(std::memory_order_acquire)) {
    const std::shared_lock gate = mapped_gate_.lock_shared();
    if (guest_regions_.host_span(iova, bytes.size(), simdojo::DmaAccess::Write) != nullptr) {
      return std::nullopt;
    }
  }
  // Not the library lock: this runs under a lock of the GPU's, and the serving
  // thread holds the library lock while it handles a command that may wait for
  // that one.
  if (!in_message_window(iova, bytes.size())) {
    return std::nullopt;
  }
  {
    const std::lock_guard lock(state_mutex_);
    if (ctx_ == nullptr || !attached_ || quiescing_ ||
        pending_reset_ == simdojo::ResetKind::LostConnection) {
      return std::nullopt;
    }
  }
  if (executing_access != nullptr) {
    if (executing_access->retain_effect_gate() != gate) {
      return terminal_peer_token(bytes.size(), amdgpu::VmAccessOutcome::Revoked);
    }
    if (selected_translation != nullptr &&
        unsupported_cacheable_peer_pte(*executing_access, *selected_translation)) {
      return terminal_peer_token(bytes.size(), amdgpu::VmAccessOutcome::Faulted);
    }
  }
  return message_store_->prepare(iova, bytes, gate);
}

void VfioDeviceHost::drain_message_stores() {
  if (message_store_ == nullptr || ctx_ == nullptr) {
    return;
  }
  std::vector<std::shared_ptr<MessageStoreChannel::Request>> batch = message_store_->take_queued();
  if (batch.empty()) {
    return;
  }
  const std::size_t sg_entry_size = dma_sg_size();
  const std::unique_ptr<std::byte[]> sgl_storage(new (std::nothrow) std::byte[sg_entry_size]{});
  if (sg_entry_size == 0 || sgl_storage == nullptr) {
    for (const auto &request : batch) {
      request->complete(amdgpu::VmAccessOutcome::Faulted);
    }
    return;
  }
  auto *sgl = reinterpret_cast<dma_sg_t *>(sgl_storage.get());
  for (std::size_t index = 0; index < batch.size(); ++index) {
    const std::shared_ptr<MessageStoreChannel::Request> &request = batch[index];
    if (!request->begin_submit()) {
      continue;
    }
    // The gate is entered only around the send, which does not wait: holding it
    // until the client answers would make a hub flush wait here for a reply this
    // thread has to read.
    const std::optional<amdgpu::VmTransferEffectGate::Permit> permit =
        request->gate() != nullptr ? request->gate()->try_acquire()
                                   : std::optional<amdgpu::VmTransferEffectGate::Permit>{};
    if (request->gate() != nullptr && !permit) {
      request->complete(amdgpu::VmAccessOutcome::Revoked);
      continue;
    }
    // Looked up now, not when the store was prepared: the window may have been
    // withdrawn or replaced since.
    if (vfu_addr_to_sgl(ctx_, reinterpret_cast<vfu_dma_addr_t>(request->guest_phys()),
                        request->length(), sgl, 1, PROT_WRITE) != 1 ||
        vfu_sg_is_mappable(ctx_, sgl)) {
      request->complete(amdgpu::VmAccessOutcome::Faulted);
      continue;
    }
    auto *holder = new std::shared_ptr<MessageStoreChannel::Request>(request);
    if (vfu_sgl_write_async(ctx_, sgl, 1, const_cast<std::byte *>(request->data()),
                            &message_store_done, holder) == 0) {
      message_store_->note_sent(request);
      continue;
    }
    const int error = errno;
    delete holder;
    if (error == EAGAIN || error == ENOSPC) {
      // The connection cannot take it yet. Nothing of it was sent: keep this
      // one and the rest, in order, for when the socket is writable or an
      // answer has freed a slot.
      request->unsubmit();
      message_store_->requeue_front({batch.begin() + static_cast<std::ptrdiff_t>(index), batch.end()});
      return;
    }
    if (error == ENOTSUP) {
      util::Logger::warn("vfu: message stores need a client that did not negotiate twin_socket");
    }
    request->complete(error == ENOTCONN ? amdgpu::VmAccessOutcome::Revoked
                                        : amdgpu::VmAccessOutcome::Faulted);
  }
}

int VfioDeviceHost::begin_target_quiesce() {
  if (target_grants_ == nullptr) {
    return 0;
  }
  quiesce_gates_ = target_grants_->begin_quiesce(target_ordinal_);
  quiescing_ = true;
  quiesce_wake_->set_waiting(true);
  quiesce_pending_ = !target_quiesce_drained();
  if (!quiesce_pending_) {
    return 0;
  }
  errno = EBUSY;
  return -1;
}

bool VfioDeviceHost::target_quiesce_drained() const noexcept {
  return VfioTargetGrants::drained(quiesce_gates_);
}

void VfioDeviceHost::end_target_quiesce() noexcept {
  if (!quiescing_) {
    return;
  }
  quiesce_wake_->set_waiting(false);
  target_grants_->end_quiesce(target_ordinal_);
  quiesce_gates_.clear();
  quiesce_pending_ = false;
  quiescing_ = false;
}

std::shared_ptr<simdojo::PciTransportSession> VfioDeviceHost::target_session_snapshot() const {
  const std::lock_guard lock(state_mutex_);
  return attached_ ? client_session_ : nullptr;
}

bool VfioDeviceHost::register_standard_peer_map(const simdojo::DmaRegion &region) {
  return target_grants_ != nullptr &&
         target_grants_->register_standard_map(target_ordinal_, region).has_value();
}

void VfioDeviceHost::unregister_standard_peer_map(const simdojo::DmaRegion &region) {
  if (target_grants_ == nullptr) {
    return;
  }
  const auto session = target_session_snapshot();
  if (session != nullptr) {
    target_grants_->unregister_standard_map(target_ordinal_, session->generation(),
                                            region.guest_phys, region.length);
  }
}

void VfioDeviceHost::refresh_peer_bar_window() {
  if (target_grants_ == nullptr || ctx_ == nullptr) {
    return;
  }
  std::optional<simdojo::PciBarAddressDecoder::Window> window;
  const auto session = target_session_snapshot();
  // The reset callback closes this generation before its reply. Its grants
  // are drained after vfu_run_ctx releases the library lock, so do not retire
  // the BAR window here: publication can wait on an admitted peer effect.
  if (session != nullptr && session->state() != simdojo::PciTransportSession::State::Open) {
    return;
  }
  if (session != nullptr && session->state() == simdojo::PciTransportSession::State::Open) {
    const auto *config = reinterpret_cast<const std::byte *>(vfu_pci_get_config_space(ctx_));
    const auto read16 = [config](std::size_t offset) {
      uint16_t raw = 0;
      std::memcpy(&raw, config + offset, sizeof(raw));
      return le16toh(raw);
    };
    const auto read32 = [config](std::size_t offset) {
      uint32_t raw = 0;
      std::memcpy(&raw, config + offset, sizeof(raw));
      return le32toh(raw);
    };
    constexpr std::size_t kVramBarConfigOffset =
        PCI_BASE_ADDRESS_0 + GpuPciDevice::kVramBar * sizeof(uint32_t);
    const uint32_t low = read32(kVramBarConfigOffset);
    const bool memory_enabled = (read16(PCI_COMMAND) & PCI_COMMAND_MEMORY) != 0;
    for (const simdojo::BarSpec &bar : device_.bars()) {
      if (bar.index != GpuPciDevice::kVramBar || !bar.mem || bar.backing_fd < 0 ||
          bar.mmap_areas.empty() || !memory_enabled || (low & PCI_BASE_ADDRESS_SPACE_IO) != 0) {
        continue;
      }
      const bool configured_64bit =
          (low & PCI_BASE_ADDRESS_MEM_TYPE_MASK) == PCI_BASE_ADDRESS_MEM_TYPE_64;
      if (configured_64bit != bar.is_64bit) {
        continue;
      }
      uint64_t base = low & PCI_BASE_ADDRESS_MEM_MASK;
      if (configured_64bit) {
        base |= static_cast<uint64_t>(read32(kVramBarConfigOffset + sizeof(uint32_t))) << 32;
      }
      window = simdojo::PciBarAddressDecoder::Window{.function = target_ordinal_,
                                                     .bar = GpuPciDevice::kVramBar,
                                                     .base = base,
                                                     .size = bar.size,
                                                     .rights = simdojo::DmaAccess::Read |
                                                               simdojo::DmaAccess::Write,
                                                     .generation = session->generation()};
      break;
    }
  }
  if (window == last_published_peer_bar_) {
    return;
  }
  target_grants_->publish_bar_window(target_ordinal_, window);
  last_published_peer_bar_ = window;
}

void VfioDeviceHost::request_reset(simdojo::ResetKind kind) {
  // Every message store still in progress ends here, whichever thread the
  // library reset on: the device that asked for it is being reset. Nothing waits
  // for the library's own completions, which are ignored from now on.
  if (message_store_ != nullptr) {
    message_store_->retire();
  }
  const std::lock_guard lock(state_mutex_);
  if (!pending_reset_.has_value() || kind == simdojo::ResetKind::LostConnection) {
    pending_reset_ = kind;
  }
  // A VFIO-user reset reply can be observed before the serving loop has left
  // vfu_run_ctx. Refuse fresh peer leases at the callback boundary; the loop
  // drains admitted effects and retires the generation outside its locks.
  if (client_session_ != nullptr) {
    (void)client_session_->begin_revoke();
  }
}

bool VfioDeviceHost::finish_session_reset(
    simdojo::ResetKind kind, std::shared_ptr<simdojo::PciTransportSession> closing_session) {
  // Never called with either host mutex held. Revocation prevents new leases;
  // drain the admitted operations before reset tears down the routes and
  // storage they can reach.
  if (closing_session != nullptr) {
    closing_session->wait_until_drained();
  }
  util::StringDiagnostic diagnostic;
  if (device_.reset(kind, diagnostic.emitter()).failed()) {
    util::Logger::warn("vfu: deferred device reset failed: ", diagnostic.message());
    return false;
  }
  return true;
}

bool VfioDeviceHost::ask_serving_thread(std::function<void()> work) {
  // Reject an empty callback before it occupies the single outstanding slot.
  if (!work) {
    return false;
  }
  const std::lock_guard lock(asked_mutex_);
  // One slot, and a refusal rather than a drop. The serving thread can be parked
  // reading from a stalled client while requests keep arriving, so something has
  // to give; telling the caller lets it decide, where silently discarding the
  // 65th of a backlog only looked like it had a policy.
  // Outstanding means accepted but not yet FINISHED, not merely not yet picked
  // up. Freeing the slot the moment the serving thread takes the work would let
  // a second request be accepted while the first is still running, which is not
  // the one-at-a-time contract this promises.
  if (asked_.has_value() || asked_running_) {
    return false;
  }
  asked_ = std::move(work);
  return true;
}

bool VfioDeviceHost::build() {
  const std::lock_guard lock(vfu_mutex_);

  // A host that never won the device would serve a function it cannot raise an
  // interrupt through and cannot reach guest memory with. Refusing here is what
  // turns that into a reported failure rather than a device that answers reads
  // and never completes anything.
  if (!owns_device_) {
    return false;
  }

  // This host is the callback context: dispatching a protocol message needs both
  // the device and the transport's own record of what the client has mapped.
  ctx_ = vfu_create_ctx(VFU_TRANS_SOCK, socket_path_.c_str(), LIBVFIO_USER_FLAG_ATTACH_NB, this,
                        VFU_DEV_TYPE_PCI);
  if (ctx_ == nullptr) {
    util::Logger::warn(std::format("vfu: cannot serve {}: {}", socket_path_, std::strerror(errno)));
    return false;
  }
  vfu_setup_log(ctx_, &forward_library_log, LOG_WARNING);

  const simdojo::PciId id = device_.pci_id();
  if (vfu_pci_init(ctx_, VFU_PCI_TYPE_EXPRESS, PCI_HEADER_TYPE_NORMAL, id.revision) < 0) {
    util::Logger::warn(std::format("vfu: vfu_pci_init failed: {}", std::strerror(errno)));
    return false;
  }

  vfu_pci_set_id(ctx_, id.vendor, id.device, id.subsys_vendor, id.subsys);
  vfu_pci_set_class(ctx_, id.cls, id.subcls, id.prog_if);
  // The revision argument to vfu_pci_init is accepted and ignored by the pinned
  // library, so the byte is written directly or the guest sees revision zero.
  vfu_pci_get_config_space(ctx_)->hdr.rid = id.revision;

  // vfu_pci_init selects the size and kind of configuration space but does not
  // add the PCI Express capability. Without the capability Linux treats the
  // function as conventional PCI, cannot read Device Capabilities 2, and will
  // not enable AtomicOp requests even when the device implements them.
  const simdojo::PcieSpec pcie_spec = device_.pcie();
  const auto supported_width = [](uint8_t width) {
    return width == 1 || width == 2 || width == 4 || width == 8 || width == 12 || width == 16 ||
           width == 32;
  };
  if (pcie_spec.max_link_speed < 1 || pcie_spec.max_link_speed > 5 ||
      pcie_spec.current_link_speed < 1 || pcie_spec.current_link_speed > pcie_spec.max_link_speed ||
      !supported_width(pcie_spec.max_link_width) ||
      !supported_width(pcie_spec.current_link_width) ||
      pcie_spec.current_link_width > pcie_spec.max_link_width) {
    util::Logger::warn("vfu: invalid PCIe link speed or width");
    return false;
  }
  pxcap pcie{};
  pcie.hdr.id = PCI_CAP_ID_EXP;
  pcie.pxcaps.ver = 2;
  pcie.pxcaps.dpt = PCI_EXP_TYPE_ENDPOINT;
  pcie.pxdcap.flrc = 1;
  pcie.pxlcap.stuff = pcie_spec.max_link_speed | (uint32_t{pcie_spec.max_link_width} << 4);
  pcie.pxls.stuff = pcie_spec.current_link_speed | (uint16_t{pcie_spec.current_link_width} << 4);
  pcie.pxlcap2.stuff = (uint32_t{1} << (pcie_spec.max_link_speed + 1)) - 2;
  pcie.pxdcap2.aocs32 = pcie_spec.atomic_completer_32;
  pcie.pxdcap2.aocs64 = pcie_spec.atomic_completer_64;
  if (vfu_pci_add_capability(ctx_, 0, 0, &pcie) < 0) {
    util::Logger::warn(
        std::format("vfu: cannot publish PCI Express capabilities: {}", std::strerror(errno)));
    return false;
  }

  std::array<uint64_t, 6> bar_sizes{};
  for (const simdojo::BarSpec &bar : device_.bars()) {
    const BarRegionPlan plan = plan_bar_region(bar);
    single_client_ = single_client_ || !plan.mmap_areas.empty();
    if (!plan.valid) {
      util::Logger::warn(
          std::format("vfu: device {} declared an unusable BAR{}", device_.name(), bar.index));
      return false;
    }

    int flags = VFU_REGION_FLAG_RW;
    if (bar.mem) {
      flags |= VFU_REGION_FLAG_MEM;
    }
    if (bar.is_64bit) {
      flags |= VFU_REGION_FLAG_64_BITS;
    }
    if (bar.prefetch) {
      flags |= VFU_REGION_FLAG_PREFETCH;
    }

    std::vector<iovec> mmap_areas;
    mmap_areas.reserve(plan.mmap_areas.size());
    for (const simdojo::MmapArea &area : plan.mmap_areas) {
      mmap_areas.push_back({.iov_base = reinterpret_cast<void *>(area.offset),
                            .iov_len = static_cast<std::size_t>(area.length)});
    }

    if (vfu_setup_region(ctx_, VFU_PCI_DEV_BAR0_REGION_IDX + bar.index, bar.size,
                         kBarTrampolines[static_cast<std::size_t>(bar.index)], flags,
                         mmap_areas.empty() ? nullptr : mmap_areas.data(),
                         static_cast<uint32_t>(mmap_areas.size()), plan.backing_fd,
                         plan.fd_offset) < 0) {
      util::Logger::warn(
          std::format("vfu: cannot set up BAR{}: {}", bar.index, std::strerror(errno)));
      return false;
    }
    bar_sizes[static_cast<std::size_t>(bar.index)] = bar.size;
  }

  const InterruptPlan interrupts = plan_interrupts(device_.interrupts());
  if (!interrupts.supported) {
    util::Logger::warn(
        std::format("vfu: device {} declared interrupts this transport cannot advertise, either a "
                    "kind it does not implement or one described in terms a capability cannot "
                    "express",
                    device_.name()));
    return false;
  }
  // Both of these must happen before the device is realized: the interrupt
  // count decides whether a pin is published in configuration space, and a
  // capability added afterwards is not published at all. Neither call reports
  // being too late, so the ordering is the only thing enforcing it.
  if (interrupts.intx_count != 0 &&
      vfu_setup_device_nr_irqs(ctx_, VFU_DEV_INTX_IRQ, interrupts.intx_count) < 0) {
    util::Logger::warn(std::format("vfu: cannot set up interrupts: {}", std::strerror(errno)));
    return false;
  }
  if (interrupts.msix_count != 0) {
    // The capability names a BAR and two offsets, and nothing downstream
    // checks that they describe somewhere the device actually answers. A
    // client refuses a table that runs past its BAR or that overlaps the
    // pending bits, but it does so at the guest's realization and in terms of
    // the guest's own layout, naming none of the offsets involved.
    //
    // plan_interrupts has already bounded the index, so this indexes safely.
    const auto table_bar = static_cast<std::size_t>(interrupts.table_bar);
    const uint64_t table_end = interrupts.table_offset + interrupts.msix_count * kMsixEntryBytes;
    // The pending bits are an array of 64-bit words, not a byte per vector.
    const uint64_t pending_end =
        interrupts.pending_offset + ((interrupts.msix_count + 63) / 64) * kMsixPendingWordBytes;
    const bool overlap =
        interrupts.table_offset < pending_end && interrupts.pending_offset < table_end;
    if (table_end > bar_sizes[table_bar] || pending_end > bar_sizes[table_bar] || overlap) {
      util::Logger::warn(std::format(
          "vfu: device {} puts its message table at {:#x}..{:#x} and its pending bits at "
          "{:#x}..{:#x} of BAR{}, which is {} bytes",
          device_.name(), interrupts.table_offset, table_end, interrupts.pending_offset,
          pending_end, interrupts.table_bar, bar_sizes[table_bar]));
      return false;
    }
    if (vfu_setup_device_nr_irqs(ctx_, VFU_DEV_MSIX_IRQ, interrupts.msix_count) < 0) {
      util::Logger::warn(
          std::format("vfu: cannot set up message interrupts: {}", std::strerror(errno)));
      return false;
    }
    // The table and pending-bit offsets are recorded in units of eight bytes,
    // and the low three bits of each field carry the BAR index instead.
    msixcap msix{};
    msix.hdr.id = PCI_CAP_ID_MSIX;
    msix.mxc.ts = static_cast<uint16_t>(interrupts.msix_count - 1);
    msix.mtab.tbir = static_cast<uint32_t>(interrupts.table_bar);
    msix.mtab.to = static_cast<uint32_t>(interrupts.table_offset >> 3);
    msix.mpba.pbir = static_cast<uint32_t>(interrupts.table_bar);
    msix.mpba.pbao = static_cast<uint32_t>(interrupts.pending_offset >> 3);
    if (vfu_pci_add_capability(ctx_, 0, 0, &msix) < 0) {
      util::Logger::warn(
          std::format("vfu: cannot publish the message table: {}", std::strerror(errno)));
      return false;
    }
  }

  if (vfu_setup_device_dma(ctx_, LIBVFIO_USER_MAX_DMA_REGIONS, &dma_register_trampoline,
                           &dma_unregister_trampoline) < 0) {
    util::Logger::warn(std::format("vfu: cannot set up DMA: {}", std::strerror(errno)));
    return false;
  }
  if (target_grants_ != nullptr) {
    vfu_setup_device_quiesce_cb(ctx_, &quiesce_trampoline);
  }

  if (vfu_setup_device_reset_cb(ctx_, &reset_trampoline) < 0) {
    util::Logger::warn(std::format("vfu: cannot set up reset: {}", std::strerror(errno)));
    return false;
  }

  if (vfu_realize_ctx(ctx_) < 0) {
    util::Logger::warn(std::format("vfu: cannot realize device: {}", std::strerror(errno)));
    return false;
  }

  // A copy that bypasses the library also bypasses its dirty-page log. That is
  // sound only because this host registers no migration callbacks, and the
  // library offers DMA logging only to a context that has them. Registering
  // them must turn this off, or route writes through the library again.
  //
  // The binding is read under the lock that guards it. It cannot change from
  // here on, because enable_target_grants() refuses a host that has a context.
  const std::lock_guard state_lock(state_mutex_);
  mapped_fast_path_.store(target_grants_ == nullptr, std::memory_order_release);
  return true;
}

VfioDeviceHost::ServeResult VfioDeviceHost::run(std::stop_token stop_token) {
  {
    const std::lock_guard lock(vfu_mutex_);
    if (ctx_ != nullptr) {
      // Keep the check serialized with destruction, then leave the library
      // lock before entering the serve loop.
    } else {
      util::Logger::warn("vfu: run() called before a successful build()");
      return ServeResult::Failed;
    }
  }

  // A message store the client has not answered for this long is stuck; the loop
  // says so rather than leave the worker waiting unexplained.
  constexpr std::chrono::seconds kStoreCheckInterval{5};
  constexpr std::chrono::seconds kStoreStuckAfter{10};
  auto next_store_check = std::chrono::steady_clock::now() + kStoreCheckInterval;

  while (!stop_token.stop_requested()) {
    int poll_fd = -1;
    bool tx_pending = false;
    bool needs_attach = false;
    bool reset_waiting = false;
    {
      const std::lock_guard lock(state_mutex_);
      needs_attach = !attached_;
      // Only sending a message store leaves a reset here: the library resets a
      // lost connection when a send finds it gone. The socket that would have
      // reported the loss is closed by then, so nothing below would wake for it.
      reset_waiting = pending_reset_ == simdojo::ResetKind::LostConnection;
    }
    {
      const std::lock_guard lock(vfu_mutex_);
      poll_fd = vfu_get_poll_fd(ctx_);
      // Part of a message the library could not send in one go: the socket must
      // be writable before it can be finished.
      tx_pending = message_store_ != nullptr && vfu_tx_pending(ctx_);
    }
    if (poll_fd < 0) {
      util::Logger::warn("vfu: transport has no descriptor to wait on");
      return ServeResult::Failed;
    }

    // Anything another thread handed over runs here, on the serving thread and
    // between protocol messages, so it sees the device the way a callback does.
    // Drained before the wait rather than after it, which bounds the delay at
    // one poll timeout rather than leaving a request until the next message.
    std::optional<std::function<void()>> asked;
    {
      const std::lock_guard asked_lock(asked_mutex_);
      asked.swap(asked_);
      asked_running_ = asked.has_value();
    }
    if (asked.has_value()) {
      const std::lock_guard lock(vfu_mutex_);
      (*asked)();

      const std::lock_guard asked_lock(asked_mutex_);
      asked_running_ = false;
    }

    // A message store queued by another thread wakes the loop through its own
    // descriptor; a negative one is ignored by poll() on a host without them.
    const int store_wake_fd = message_store_ != nullptr ? message_store_->wake_fd() : -1;
    std::array<pollfd, 3> waits{
        {{.fd = poll_fd, .events = static_cast<short>(POLLIN | (tx_pending ? POLLOUT : 0)),
          .revents = 0},
         {.fd = quiesce_wake_->fd(), .events = POLLIN, .revents = 0},
         {.fd = store_wake_fd, .events = POLLIN, .revents = 0}}};
    const int ready = poll(waits.data(), waits.size(), kPollTimeoutMs);
    if (ready < 0 && errno != EINTR) {
      util::Logger::warn(std::format("vfu: poll failed: {}", std::strerror(errno)));
      return ServeResult::Failed;
    }
    if ((waits[1].revents & POLLIN) != 0) {
      uint64_t completed = 0;
      const ssize_t got = ::read(quiesce_wake_->fd(), &completed, sizeof(completed));
      (void)got;
    }
    if ((waits[2].revents & POLLIN) != 0) {
      message_store_->drain_wake();
    }
    if (message_store_ != nullptr && std::chrono::steady_clock::now() >= next_store_check) {
      next_store_check = std::chrono::steady_clock::now() + kStoreCheckInterval;
      const MessageStoreChannel::Outstanding outstanding = message_store_->outstanding();
      if (outstanding.sent != 0 && outstanding.oldest_sent >= kStoreStuckAfter) {
        util::Logger::warn(std::format(
            "vfu: {} message store(s) sent to the client have had no answer, the oldest for {} s",
            outstanding.sent,
            std::chrono::duration_cast<std::chrono::seconds>(outstanding.oldest_sent).count()));
      }
    }
    if (ready <= 0 && !quiesce_pending_ && !reset_waiting) {
      continue;
    }

    // A pending command has no new socket traffic to read. The fabric owner
    // keeps running while this thread waits for its final grant permit; the
    // eventfd wakes us as soon as that permit leaves its effect body.
    if (quiesce_pending_ && !target_quiesce_drained()) {
      continue;
    }

    if (needs_attach) {
      int attach_result = 0;
      int attach_error = 0;
      {
        const std::lock_guard lock(vfu_mutex_);
        attach_result = vfu_attach_ctx(ctx_);
        attach_error = errno;
      }
      if (attach_result < 0) {
        if (attach_error != EAGAIN && attach_error != EWOULDBLOCK && attach_error != EINTR) {
          util::Logger::warn(
              std::format("vfu: client failed to attach: {}", std::strerror(attach_error)));
        }
        continue;
      }
      std::shared_ptr<simdojo::PciTransportSession> session =
          device_.activate_transport_session(&transport_);
      if (session == nullptr) {
        util::Logger::warn("vfu: client attached but no fresh PCI transport session was available");
        return ServeResult::Failed;
      }
      {
        const std::lock_guard lock(state_mutex_);
        client_session_ = std::move(session);
        attached_ = true;
        // Each client gets its own diagnostics: one that shares everything
        // mmap-ably must not be silently denied an explanation because a previous
        // client already used up the warning.
        warned_unreachable_region_ = false;
        declined_regions_ = 0;
        declined_bytes_ = 0;
      }
      {
        const std::lock_guard lock(vfu_mutex_);
        connected_fd_.store(vfu_get_poll_fd(ctx_), std::memory_order_release);
        refresh_peer_bar_window();
      }
      continue;
    }

    int run_result = 0;
    int run_error = 0;
    bool disconnected = false;
    bool stop_after_disconnect = false;
    uint64_t declined_regions = 0;
    uint64_t declined_bytes = 0;
    std::optional<simdojo::ResetKind> reset;
    std::shared_ptr<simdojo::PciTransportSession> closing_session;
    {
      const std::lock_guard lock(vfu_mutex_);
      bool already_reset = false;
      {
        const std::lock_guard state_lock(state_mutex_);
        already_reset = pending_reset_ == simdojo::ResetKind::LostConnection;
      }
      if (already_reset) {
        // The library detached the client while a message store was being sent.
        // There is no connection to run; finish the reset below.
      } else if (quiesce_pending_) {
        run_result = vfu_device_quiesced(ctx_, 0);
        end_target_quiesce();
      } else {
        run_result = vfu_run_ctx(ctx_);
        const int saved_errno = errno;
        if (quiescing_ && !quiesce_pending_) {
          end_target_quiesce();
        }
        // Send what other threads queued, and finish a message the socket could
        // not take whole. Not on a lost connection: those stores ended with it.
        if (!(run_result < 0 && saved_errno == ENOTCONN)) {
          drain_message_stores();
        }
        errno = saved_errno;
      }
      run_error = errno;
      refresh_peer_bar_window();
    }
    if (run_result < 0 && run_error == EBUSY && quiesce_pending_) {
      continue;
    }
    {
      const std::lock_guard lock(state_mutex_);
      reset = std::exchange(pending_reset_, std::nullopt);

      disconnected = run_result < 0 && run_error == ENOTCONN;
      if (reset == simdojo::ResetKind::LostConnection) {
        disconnected = true;
      }
      // ENOTCONN can arrive without a reset callback. Revoke the old session
      // before resetting the device or accepting another client in that case.
      if (disconnected) {
        reset = simdojo::ResetKind::LostConnection;
      }

      if (reset.has_value()) {
        // Refuse fresh leases before reset. Draining and device teardown happen
        // below, after the callback-state lock and the library-call lock are
        // both released.
        if (disconnected) {
          attached_ = false;
          disconnect_in_progress_ = true;
          connected_fd_.store(-1, std::memory_order_release);
        }
        closing_session = device_.revoke_transport_session(&transport_);
        client_session_.reset();
        if (message_store_ != nullptr) {
          message_store_->retire();
        }
      }
      if (disconnected) {
        clear_guest_regions_locked();
        declined_regions = declined_regions_;
        declined_bytes = declined_bytes_;
        stop_after_disconnect = single_client_;
      }
    }

    if (closing_session != nullptr && target_grants_ != nullptr) {
      target_grants_->revoke_session(target_ordinal_, closing_session->generation());
    }

    if (reset.has_value() && !finish_session_reset(*reset, std::move(closing_session))) {
      return ServeResult::Failed;
    }

    if (disconnected) {
      // Publish completion only after reset and admitted transport work are
      // complete. The early attached_ clear continues to reject stale DMA/IRQ
      // calls while the node coordinator sees the reset as in progress.
      const std::lock_guard lock(state_mutex_);
      ++completed_disconnects_;
      disconnect_in_progress_ = false;
    }

    if (reset.has_value() && !disconnected) {
      std::shared_ptr<simdojo::PciTransportSession> session =
          device_.activate_transport_session(&transport_);
      if (session == nullptr) {
        util::Logger::warn("vfu: reset completed but no fresh PCI transport session was available");
        return ServeResult::Failed;
      }
      const std::lock_guard lock(state_mutex_);
      client_session_ = std::move(session);
    }

    if (disconnected) {
      if (stop_after_disconnect) {
        util::Logger::warn("vfu: client disconnected; this device shares memory by descriptor, "
                           "which cannot be reclaimed, so serving ends here");
        return ServeResult::Stopped;
      }
      // The client went away and had nothing mapped, so wait for a new one rather
      // than tearing the server down: a VMM may be restarted against a server
      // that keeps running. The next attach receives a new session generation.
      if (declined_regions != 0) {
        util::Logger::warn(std::format(
            "vfu: declined {} guest window(s) totalling {} bytes during that connection "
            "because they could not be admitted",
            declined_regions, declined_bytes));
      }
      continue;
    }

    if (run_result < 0 && run_error != EAGAIN && run_error != EINTR) {
      util::Logger::warn(std::format("vfu: serving failed: {}", std::strerror(run_error)));
      return ServeResult::Failed;
    }
  }
  return ServeResult::Stopped;
}

void VfioDeviceHost::note_unreachable_region(const simdojo::DmaRegion &region) {
  const std::lock_guard lock(state_mutex_);
  ++declined_regions_;
  declined_bytes_ += region.length;
  if (warned_unreachable_region_) {
    return;
  }
  warned_unreachable_region_ = true;
  util::Logger::warn(
      std::format("vfu: ignoring the guest window at {:#x}+{} and any others like it: no usable "
                  "shared mapping or peer route, and a count follows when the client disconnects",
                  region.guest_phys, region.length));
}

bool VfioDeviceHost::record_guest_region(const simdojo::DmaRegion &region, std::byte *host_address,
                                         uint64_t covered_length) {
  const std::lock_guard lock(state_mutex_);
  const auto gate = exclude_mapped_copies();
  // An address recorded with no client attached would outlive the check that a
  // copy finding it relies on, so such a window stays on the library path. So
  // does every window of a host bound to target grants: nothing there waits
  // for a copy to leave a window, so nothing may find an address to copy to.
  const bool bypassable = attached_ && target_grants_ == nullptr;
  return guest_regions_.insert(region, bypassable ? host_address : nullptr, covered_length);
}

void VfioDeviceHost::forget_guest_region(const simdojo::DmaRegion &region) {
  const std::lock_guard lock(state_mutex_);
  // Taking the gate exclusively waits out every copy still inside the window.
  // This is what stands in for vfu_mutex_ on the mapped path: the library
  // unmaps the window as soon as the unregister callback that called this
  // returns.
  const auto gate = exclude_mapped_copies();
  guest_regions_.erase(region);
}

void VfioDeviceHost::clear_guest_regions_locked() {
  const auto gate = exclude_mapped_copies();
  guest_regions_.clear();
}

std::optional<util::ObservableSharedMutex::ExclusiveGuard> VfioDeviceHost::exclude_mapped_copies() {
  // The exclusive side locks every reader shard. A host bound to target grants
  // has no reader to shut out: guest memory is reached there only under
  // vfu_mutex_, which the callbacks that withdraw a window also hold.
  if (target_grants_ != nullptr) {
    return std::nullopt;
  }
  return std::optional<util::ObservableSharedMutex::ExclusiveGuard>(std::in_place, mapped_gate_);
}

bool VfioDeviceHost::copy_mapped_window(uint64_t guest_phys, void *data, std::size_t length,
                                        bool to_guest) const {
  const std::shared_lock gate = mapped_gate_.lock_shared();
  // A span that leaves its window, or an access the window does not grant, is
  // not refused here: the library path decides it.
  std::byte *const host = guest_regions_.host_span(
      guest_phys, length, to_guest ? simdojo::DmaAccess::Write : simdojo::DmaAccess::Read);
  if (host == nullptr) {
    return false;
  }
  if (to_guest) {
    // Another thread, or the guest itself, may complete a compare/exchange on
    // these bytes while they are written, and a store repeated by memcpy would
    // undo it.
    util::store_once(host, static_cast<const std::byte *>(data), length);
  } else {
    util::load_once(static_cast<std::byte *>(data), host, length);
  }
  return true;
}

bool VfioDeviceHost::trigger(uint32_t vector) {
  const std::lock_guard lock(vfu_mutex_);
  const std::lock_guard state_lock(state_mutex_);
  if (ctx_ == nullptr || !attached_) {
    return false;
  }
  return vfu_irq_trigger(ctx_, vector) == 0;
}

bool VfioDeviceHost::read(uint64_t guest_phys, std::span<std::byte> dst) {
  return read_outcome(guest_phys, dst) == simdojo::DmaAccessOutcome::Complete;
}

bool VfioDeviceHost::write(uint64_t guest_phys, std::span<const std::byte> src) {
  return write_outcome(guest_phys, src) == simdojo::DmaAccessOutcome::Complete;
}

simdojo::DmaAccessOutcome VfioDeviceHost::read_outcome(uint64_t guest_phys,
                                                       std::span<std::byte> dst) {
  return copy_guest_memory(guest_phys, dst.data(), dst.size(), /*to_guest=*/false);
}

simdojo::DmaAccessOutcome VfioDeviceHost::write_outcome(uint64_t guest_phys,
                                                        std::span<const std::byte> src) {
  // vfu_sgl_write does not modify the source, but takes it as void*.
  const simdojo::DmaAccessOutcome outcome =
      copy_guest_memory(guest_phys, const_cast<std::byte *>(src.data()), src.size(),
                        /*to_guest=*/true);
  if (outcome != simdojo::DmaAccessOutcome::Complete) {
    return outcome;
  }
  // DmaEngine::write() promises the bytes are guest-visible on return, and that
  // writes become visible in the order they return. The copy above lands in
  // memory the guest has mapped, so completeness is already met; this is what
  // makes the ORDER hold, and it belongs here because this is the code that owns
  // the transfer -- a caller cannot order stores on its behalf.
  std::atomic_thread_fence(std::memory_order_release);
  return simdojo::DmaAccessOutcome::Complete;
}

simdojo::DmaAccessOutcome VfioDeviceHost::atomic_destination(uint64_t guest_phys, uint32_t width,
                                                             bool to_guest) const {
  if (target_grants_ == nullptr || client_session_ == nullptr) {
    return simdojo::DmaAccessOutcome::Complete;
  }
  const auto peer = target_grants_->prepare_peer(target_ordinal_, client_session_->generation(),
                                                 guest_phys, width, to_guest);
  if (peer.kind == VfioTargetGrants::PeerKind::OrdinaryRam) {
    return simdojo::DmaAccessOutcome::Complete;
  }
  // The peer endpoint does not advertise AtomicOp completion. A peer BAR's
  // shared bytes are mappable, but that alone cannot authorize a peer atomic.
  return peer.kind == VfioTargetGrants::PeerKind::Rejected ? peer.outcome
                                                           : simdojo::DmaAccessOutcome::Faulted;
}

simdojo::DmaAtomicLoadResult VfioDeviceHost::atomic_load(uint64_t guest_phys, uint32_t width) {
  if ((width != sizeof(uint16_t) && width != sizeof(uint32_t) && width != sizeof(uint64_t)) ||
      guest_phys % width != 0 || width > std::numeric_limits<uint64_t>::max() - guest_phys) {
    return {.outcome = simdojo::DmaAccessOutcome::Malformed};
  }

  const std::lock_guard lock(vfu_mutex_);
  const std::lock_guard state_lock(state_mutex_);
  if (ctx_ == nullptr || !attached_ || quiescing_) {
    return {.outcome = simdojo::DmaAccessOutcome::Unavailable};
  }
  if (const auto outcome = atomic_destination(guest_phys, width, false);
      outcome != simdojo::DmaAccessOutcome::Complete) {
    return {.outcome = outcome};
  }
  if (guest_regions_.reaches_uncovered(guest_phys, width)) {
    return {.outcome = simdojo::DmaAccessOutcome::Faulted};
  }

  std::vector<std::byte> sgl_storage(dma_sg_size());
  auto *sgl = reinterpret_cast<dma_sg_t *>(sgl_storage.data());
  if (vfu_addr_to_sgl(ctx_, reinterpret_cast<vfu_dma_addr_t>(guest_phys), width, sgl, 1,
                      PROT_READ) != 1 ||
      !vfu_sg_is_mappable(ctx_, sgl)) {
    return {.outcome = simdojo::DmaAccessOutcome::Faulted};
  }

  iovec segment{};
  if (vfu_sgl_get(ctx_, sgl, &segment, 1, 0) < 0) {
    return {.outcome = simdojo::DmaAccessOutcome::Faulted};
  }
  if (segment.iov_base == nullptr || segment.iov_len < width ||
      reinterpret_cast<uintptr_t>(segment.iov_base) % width != 0) {
    vfu_sgl_put(ctx_, sgl, &segment, 1);
    return {.outcome = simdojo::DmaAccessOutcome::Faulted};
  }

  const uint64_t value =
      util::shared_load_word(static_cast<const std::byte *>(segment.iov_base), width);
  vfu_sgl_put(ctx_, sgl, &segment, 1);
  return {.outcome = simdojo::DmaAccessOutcome::Complete, .value = value};
}

simdojo::DmaAccessOutcome VfioDeviceHost::atomic_store(uint64_t guest_phys, uint32_t width,
                                                       uint64_t value) {
  if ((width != sizeof(uint32_t) && width != sizeof(uint64_t)) || guest_phys % width != 0 ||
      width > std::numeric_limits<uint64_t>::max() - guest_phys) {
    return simdojo::DmaAccessOutcome::Malformed;
  }

  const std::lock_guard lock(vfu_mutex_);
  const std::lock_guard state_lock(state_mutex_);
  if (ctx_ == nullptr || !attached_ || quiescing_) {
    return simdojo::DmaAccessOutcome::Unavailable;
  }
  if (const auto outcome = atomic_destination(guest_phys, width, true);
      outcome != simdojo::DmaAccessOutcome::Complete) {
    return outcome;
  }
  if (guest_regions_.reaches_uncovered(guest_phys, width)) {
    return simdojo::DmaAccessOutcome::Faulted;
  }

  std::vector<std::byte> sgl_storage(dma_sg_size());
  auto *sgl = reinterpret_cast<dma_sg_t *>(sgl_storage.data());
  if (vfu_addr_to_sgl(ctx_, reinterpret_cast<vfu_dma_addr_t>(guest_phys), width, sgl, 1,
                      PROT_WRITE) != 1 ||
      !vfu_sg_is_mappable(ctx_, sgl)) {
    return simdojo::DmaAccessOutcome::Faulted;
  }

  iovec segment{};
  if (vfu_sgl_get(ctx_, sgl, &segment, 1, 0) < 0) {
    return simdojo::DmaAccessOutcome::Faulted;
  }
  if (segment.iov_base == nullptr || segment.iov_len < width ||
      reinterpret_cast<uintptr_t>(segment.iov_base) % width != 0) {
    vfu_sgl_put(ctx_, sgl, &segment, 1);
    return simdojo::DmaAccessOutcome::Faulted;
  }

  util::shared_store_word(static_cast<std::byte *>(segment.iov_base), width, value);
  vfu_sgl_put(ctx_, sgl, &segment, 1);
  return simdojo::DmaAccessOutcome::Complete;
}

simdojo::DmaAtomicCompareExchangeResult VfioDeviceHost::compare_exchange(uint64_t guest_phys,
                                                                         uint32_t width,
                                                                         uint64_t expected,
                                                                         uint64_t desired) {
  if ((width != sizeof(uint32_t) && width != sizeof(uint64_t)) || guest_phys % width != 0 ||
      width > std::numeric_limits<uint64_t>::max() - guest_phys) {
    return {.outcome = simdojo::DmaAccessOutcome::Malformed};
  }

  const std::lock_guard lock(vfu_mutex_);
  const std::lock_guard state_lock(state_mutex_);
  if (ctx_ == nullptr || !attached_ || quiescing_) {
    return {.outcome = simdojo::DmaAccessOutcome::Unavailable};
  }
  if (const auto outcome = atomic_destination(guest_phys, width, true);
      outcome != simdojo::DmaAccessOutcome::Complete) {
    return {.outcome = outcome};
  }
  if (guest_regions_.reaches_uncovered(guest_phys, width)) {
    return {.outcome = simdojo::DmaAccessOutcome::Faulted};
  }

  std::vector<std::byte> sgl_storage(dma_sg_size());
  auto *sgl = reinterpret_cast<dma_sg_t *>(sgl_storage.data());
  if (vfu_addr_to_sgl(ctx_, reinterpret_cast<vfu_dma_addr_t>(guest_phys), width, sgl, 1,
                      PROT_READ | PROT_WRITE) != 1 ||
      !vfu_sg_is_mappable(ctx_, sgl)) {
    return {.outcome = simdojo::DmaAccessOutcome::Faulted};
  }

  iovec segment{};
  if (vfu_sgl_get(ctx_, sgl, &segment, 1, 0) < 0) {
    return {.outcome = simdojo::DmaAccessOutcome::Faulted};
  }
  if (segment.iov_base == nullptr || segment.iov_len < width ||
      reinterpret_cast<uintptr_t>(segment.iov_base) % width != 0) {
    vfu_sgl_put(ctx_, sgl, &segment, 1);
    return {.outcome = simdojo::DmaAccessOutcome::Faulted};
  }

  simdojo::DmaAtomicCompareExchangeResult result{
      .outcome = simdojo::DmaAccessOutcome::Complete,
      .observed = expected,
      .exchanged = false,
  };
  result.exchanged = util::shared_compare_exchange_word(static_cast<std::byte *>(segment.iov_base),
                                                        width, result.observed, desired);
  vfu_sgl_put(ctx_, sgl, &segment, 1);
  return result;
}

simdojo::DmaAccessOutcome VfioDeviceHost::copy_guest_memory(uint64_t guest_phys, void *data,
                                                            std::size_t length, bool to_guest) {
  if (length == 0) {
    return simdojo::DmaAccessOutcome::Complete;
  }
  if (length > std::numeric_limits<uint64_t>::max() - guest_phys) {
    return simdojo::DmaAccessOutcome::Malformed;
  }

  // A host address is recorded only while a client is attached, so a hit
  // needs no attachment check; quiesce exists only with target grants, where
  // this is off. A miss decides nothing and falls through to the checks below.
  if (mapped_fast_path_.load(std::memory_order_acquire) &&
      copy_mapped_window(guest_phys, data, length, to_guest)) {
    return simdojo::DmaAccessOutcome::Complete;
  }

  const std::lock_guard lock(vfu_mutex_);
  std::unique_lock state_lock(state_mutex_);
  // A connection lost during a message store stays attached_ until the serving
  // loop finishes its reset, but the library has already let the client go.
  if (ctx_ == nullptr || !attached_ || quiescing_ ||
      pending_reset_ == simdojo::ResetKind::LostConnection) {
    return simdojo::DmaAccessOutcome::Unavailable;
  }

  // The library would build an address for every byte of a window, mapped or
  // not, so a transfer reaching past a short mapping is refused whole here.
  if (guest_regions_.reaches_uncovered(guest_phys, length)) {
    return simdojo::DmaAccessOutcome::Faulted;
  }

  // A register store to a window the client did not map can only be done by
  // asking the client, and a plain write returns only when the store is done: it
  // would have to wait here for an answer only the serving thread can read. A
  // caller that can hold a deferred transfer is given one by prepare_peer_write(),
  // so what reaches this point is one that cannot, and it is refused rather than
  // made to wait. Off unless asked for: see enable_message_stores().
  if (to_guest && message_stores_ && std::has_single_bit(length) &&
      length <= MessageStoreChannel::kMaxBytes && guest_phys % length == 0 &&
      in_message_window(guest_phys, length)) {
    if (!warned_plain_message_store_.exchange(true)) {
      util::Logger::warn(std::format(
          "vfu: refused a {}-byte store to {:#x}: the window is not mapped, and this caller "
          "cannot wait for the client to perform it",
          length, guest_phys));
    }
    return simdojo::DmaAccessOutcome::Faulted;
  }

  VfioTargetGrants::PrepareResult targets;
  if (target_grants_ != nullptr && client_session_ != nullptr) {
    targets = target_grants_->prepare(target_ordinal_, client_session_->generation(), guest_phys,
                                      length, to_guest);
    if (targets.outcome != simdojo::DmaAccessOutcome::Complete) {
      return targets.outcome;
    }
  }

  // Any gaps between target intervals must be ordinary mmap-backed guest RAM.
  // Acquire every owner lease and ordinary SG mapping before moving any bytes.
  const uint64_t end = guest_phys + length;
  struct OrdinaryGap {
    uint64_t iova;
    std::unique_ptr<PreparedMappedSpan> mapping;
  };
  std::vector<OrdinaryGap> ordinary;
  const auto prepare_gap = [&](uint64_t start, uint64_t stop) {
    auto mapping =
        prepare_mapped_span(ctx_, start, static_cast<std::size_t>(stop - start), to_guest);
    if (mapping == nullptr) {
      return false;
    }
    ordinary.push_back({start, std::move(mapping)});
    return true;
  };
  uint64_t cursor = guest_phys;
  for (const auto &target : targets.segments) {
    if (cursor < target.iova && !prepare_gap(cursor, target.iova)) {
      return simdojo::DmaAccessOutcome::Faulted;
    }
    cursor = target.iova + target.length;
  }
  if (cursor < end && !prepare_gap(cursor, end)) {
    return simdojo::DmaAccessOutcome::Faulted;
  }

  // Every remaining copy uses a retained local mapping and cannot report a
  // short BAR read or write after an earlier segment has moved.
  auto *bytes = static_cast<std::byte *>(data);
  std::size_t ordinary_index = 0;
  cursor = guest_phys;
  for (const auto &target : targets.segments) {
    if (cursor < target.iova) {
      const OrdinaryGap &gap = ordinary[ordinary_index++];
      gap.mapping->copy(bytes + (gap.iova - guest_phys), to_guest);
    }
    const auto target_bytes = std::span(bytes + (target.iova - guest_phys), target.length);
    target.copy(target_bytes, to_guest);
    cursor = target.iova + target.length;
  }
  if (cursor < end) {
    const OrdinaryGap &gap = ordinary[ordinary_index];
    gap.mapping->copy(bytes + (gap.iova - guest_phys), to_guest);
  }
  return simdojo::DmaAccessOutcome::Complete;
}

} // namespace rocjitsu
