// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

/// @file message_store.h
/// @brief A register-width store sent to the client as a message, reported as
///        "in progress" until the client answers.
///
/// @details A device store to a window the client shared without a descriptor
/// (another device's BAR) can only be done by asking the client to perform it:
/// VFIO_USER_DMA_WRITE. The reply is read by the serving thread, so the thread
/// that issued the store must not wait for it while holding anything the serving
/// thread needs.
///
/// The store is therefore a @ref amdgpu::VmDeferredTransfer. Issuing it queues a
/// request and wakes the serving loop; polling it reports Unavailable ("issued,
/// not published yet, ask again") until the loop has sent it with
/// vfu_sgl_write_async() and the completion callback has recorded the client's
/// answer. The token identifies the request, so asking again collects the answer
/// and never sends the store twice. A device reset, a lost connection or a
/// detach ends every outstanding request as Revoked.

#pragma once

#include "rocjitsu/vm/amdgpu/gpu_vm_access.h"

#include <array>
#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <vector>

namespace rocjitsu {

/// @brief Queue, wake descriptor and reset generation shared by every message
///        store of one host.
class MessageStoreChannel : public std::enable_shared_from_this<MessageStoreChannel> {
public:
  /// @brief The widest store the channel carries.
  static constexpr std::size_t kMaxBytes = sizeof(uint64_t);

  /// @brief What the channel and its requests share.
  struct Shared {
    std::atomic<uint64_t> epoch{0}; ///< Bumped by every reset, lost connection and detach.
  };

  /// @brief One queued store and what became of it.
  class Request {
  public:
    enum class State : uint8_t {
      Queued,    ///< Waiting for the serving loop; nothing has been sent.
      Submitted, ///< Handed to the library; the answer has not arrived.
      Done       ///< @ref outcome is final.
    };

    Request(uint64_t guest_phys, std::span<const std::byte> bytes,
            std::shared_ptr<amdgpu::VmTransferEffectGate> gate,
            std::shared_ptr<Shared> shared);

    [[nodiscard]] uint64_t guest_phys() const noexcept { return guest_phys_; }
    [[nodiscard]] std::size_t length() const noexcept { return length_; }
    [[nodiscard]] const std::byte *data() const noexcept { return bytes_.data(); }
    [[nodiscard]] const std::shared_ptr<amdgpu::VmTransferEffectGate> &gate() const noexcept {
      return gate_;
    }

    /// @brief Take the request for sending.
    /// @retval true The caller must send it, then call @ref complete or
    ///         @ref unsubmit.
    /// @retval false It was cancelled, finished, or belongs to an ended
    ///         connection; nothing is left to do.
    [[nodiscard]] bool begin_submit();
    /// @brief The connection could not take it yet; it is queued again.
    void unsubmit();
    /// @brief Record the final outcome. Only the first call counts.
    void complete(amdgpu::VmAccessOutcome outcome);

    [[nodiscard]] amdgpu::VmAccessOutcome poll();
    [[nodiscard]] amdgpu::VmAccessOutcome reconcile_revocation();
    void cancel() noexcept;

    /// @brief How long ago it was handed to the library, if it still has no answer.
    [[nodiscard]] std::optional<std::chrono::steady_clock::duration> sent_for() const;

    /// @brief Whether a reset, lost connection or detach ended it.
    [[nodiscard]] bool retired() const noexcept {
      return shared_->epoch.load(std::memory_order_acquire) != epoch_;
    }

    /// @brief Whether the request is still waiting and lies within
    ///        [@p base, @p base + @p length).
    [[nodiscard]] bool queued_inside(uint64_t base, uint64_t length) const;

  private:
    const uint64_t guest_phys_;
    std::size_t length_ = 0;
    std::array<std::byte, kMaxBytes> bytes_{};
    const std::shared_ptr<amdgpu::VmTransferEffectGate> gate_;
    /// Shared with the channel, not the channel itself: the channel holds the
    /// queued requests, and a request holding the channel back would be a cycle.
    const std::shared_ptr<Shared> shared_;
    const uint64_t epoch_;

    mutable std::mutex mutex_;
    std::chrono::steady_clock::time_point sent_at_{};
    State state_ = State::Queued;
    amdgpu::VmAccessOutcome outcome_ = amdgpu::VmAccessOutcome::Unavailable;
  };

  /// @brief Create the channel and its wake descriptor.
  /// @returns nullptr if the descriptor could not be created.
  [[nodiscard]] static std::shared_ptr<MessageStoreChannel> create();
  ~MessageStoreChannel();
  MessageStoreChannel(const MessageStoreChannel &) = delete;
  MessageStoreChannel &operator=(const MessageStoreChannel &) = delete;

  /// @brief Descriptor that becomes readable when a request is queued.
  [[nodiscard]] int wake_fd() const noexcept { return wake_fd_; }
  /// @brief Clear the wake descriptor.
  void drain_wake() noexcept;

  /// @brief Make a request for a store, capturing the current reset generation.
  /// @param[in] guest_phys Address of the register in the client's window.
  /// @param[in] bytes The bytes to store, at most @ref kMaxBytes.
  /// @param[in] gate Gate of the address space the store was translated in, or
  ///            null for none.
  [[nodiscard]] std::shared_ptr<Request>
  make_request(uint64_t guest_phys, std::span<const std::byte> bytes,
               std::shared_ptr<amdgpu::VmTransferEffectGate> gate) const;
  /// @brief The deferred transfer for @p request: submitting it queues the
  ///        request here, polling it reports what became of it.
  [[nodiscard]] std::unique_ptr<amdgpu::VmDeferredTransfer>
  make_transfer(std::shared_ptr<Request> request);
  /// @brief Make the request and the token that identifies it.
  [[nodiscard]] amdgpu::VmTransferToken prepare(uint64_t guest_phys,
                                                std::span<const std::byte> bytes,
                                                std::shared_ptr<amdgpu::VmTransferEffectGate> gate);

  /// @brief Take every queued request, oldest first.
  [[nodiscard]] std::vector<std::shared_ptr<Request>> take_queued();
  /// @brief Put requests the connection could not take back at the front, in order.
  void requeue_front(std::vector<std::shared_ptr<Request>> requests);

  /// @brief End every outstanding request: a reset, a lost connection or a
  ///        detach. Each is reported Revoked from now on, including ones the
  ///        library has already sent.
  void retire() noexcept;
  /// @brief The generation a request captured when it was queued.
  [[nodiscard]] uint64_t epoch() const noexcept {
    return state_->epoch.load(std::memory_order_acquire);
  }
  /// @brief What is still waiting, for a diagnostic: a store that stays in either
  ///        for long is stuck.
  struct Outstanding {
    std::size_t queued = 0;                          ///< Waiting for the serving loop to send them.
    std::size_t sent = 0;                            ///< Sent, with no answer yet.
    std::chrono::steady_clock::duration oldest_sent{}; ///< How long the oldest of those has waited.
  };
  /// @brief Note a request the library accepted, so @ref outstanding can see it.
  void note_sent(const std::shared_ptr<Request> &request);
  [[nodiscard]] Outstanding outstanding();

  /// @brief Fail the queued requests inside a window the client withdrew.
  /// @returns How many were failed.
  std::size_t discard_queued(uint64_t base, uint64_t length);

private:
  MessageStoreChannel() = default;
  void enqueue(std::shared_ptr<Request> request);
  void wake() noexcept;

  class Transfer;

  int wake_fd_ = -1;
  std::shared_ptr<Shared> state_ = std::make_shared<Shared>();
  std::mutex queue_mutex_;
  std::deque<std::shared_ptr<Request>> queue_;
  std::vector<std::weak_ptr<Request>> sent_;
};

} // namespace rocjitsu
