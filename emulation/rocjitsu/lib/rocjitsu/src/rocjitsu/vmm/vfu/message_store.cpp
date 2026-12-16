// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#include "rocjitsu/vmm/vfu/message_store.h"

#include <algorithm>
#include <cerrno>
#include <cstring>
#include <utility>

#include <sys/eventfd.h>
#include <unistd.h>

namespace rocjitsu {

namespace {

using amdgpu::VmAccessOutcome;

} // namespace

/// @brief The deferred transfer a device holds while a store is in progress.
class MessageStoreChannel::Transfer final : public amdgpu::VmDeferredTransfer {
public:
  Transfer(std::shared_ptr<MessageStoreChannel> channel, std::shared_ptr<Request> request)
      : channel_(std::move(channel)), request_(std::move(request)) {}

  void submit(CacheAllocation) override { channel_->enqueue(request_); }
  [[nodiscard]] VmAccessOutcome poll(std::span<std::byte>) override { return request_->poll(); }
  [[nodiscard]] VmAccessOutcome reconcile_revocation(std::span<std::byte>) override {
    return request_->reconcile_revocation();
  }
  void cancel() noexcept override { request_->cancel(); }

private:
  std::shared_ptr<MessageStoreChannel> channel_;
  std::shared_ptr<Request> request_;
};

MessageStoreChannel::Request::Request(uint64_t guest_phys, std::span<const std::byte> bytes,
                                      std::shared_ptr<amdgpu::VmTransferEffectGate> gate,
                                      std::shared_ptr<Shared> shared)
    : guest_phys_(guest_phys), length_(std::min(bytes.size(), kMaxBytes)), gate_(std::move(gate)),
      shared_(std::move(shared)), epoch_(shared_->epoch.load(std::memory_order_acquire)) {
  std::memcpy(bytes_.data(), bytes.data(), length_);
}

bool MessageStoreChannel::Request::begin_submit() {
  const std::lock_guard lock(mutex_);
  if (state_ != State::Queued) {
    return false;
  }
  if (shared_->epoch.load(std::memory_order_acquire) != epoch_) {
    state_ = State::Done;
    outcome_ = VmAccessOutcome::Revoked;
    return false;
  }
  state_ = State::Submitted;
  sent_at_ = std::chrono::steady_clock::now();
  return true;
}

void MessageStoreChannel::Request::unsubmit() {
  const std::lock_guard lock(mutex_);
  if (state_ == State::Submitted) {
    state_ = State::Queued;
  }
}

void MessageStoreChannel::Request::complete(VmAccessOutcome outcome) {
  const std::lock_guard lock(mutex_);
  if (state_ != State::Done) {
    state_ = State::Done;
    outcome_ = outcome;
  }
}

VmAccessOutcome MessageStoreChannel::Request::poll() {
  const std::lock_guard lock(mutex_);
  // A reset or a lost connection ends the request even if the client answered
  // it first: the device that asked has been reset, and what it asked for no
  // longer has a meaning.
  if (shared_->epoch.load(std::memory_order_acquire) != epoch_) {
    return VmAccessOutcome::Revoked;
  }
  return state_ == State::Done ? outcome_ : VmAccessOutcome::Unavailable;
}

VmAccessOutcome MessageStoreChannel::Request::reconcile_revocation() {
  const std::lock_guard lock(mutex_);
  if (state_ == State::Queued) {
    // Not sent, and now never will be: the owner never entered the effect.
    state_ = State::Done;
    outcome_ = VmAccessOutcome::Revoked;
    return VmAccessOutcome::Revoked;
  }
  return state_ == State::Done ? outcome_ : VmAccessOutcome::Unavailable;
}

void MessageStoreChannel::Request::cancel() noexcept {
  const std::lock_guard lock(mutex_);
  // A request already sent cannot be taken back; its answer is simply not
  // looked at. One still queued is never sent.
  if (state_ == State::Queued) {
    state_ = State::Done;
    outcome_ = VmAccessOutcome::Revoked;
  }
}

std::optional<std::chrono::steady_clock::duration>
MessageStoreChannel::Request::sent_for() const {
  const std::lock_guard lock(mutex_);
  if (state_ != State::Submitted) {
    return std::nullopt;
  }
  return std::chrono::steady_clock::now() - sent_at_;
}

bool MessageStoreChannel::Request::queued_inside(uint64_t base, uint64_t length) const {
  const std::lock_guard lock(mutex_);
  return state_ == State::Queued && guest_phys_ >= base && guest_phys_ - base < length;
}

std::shared_ptr<MessageStoreChannel> MessageStoreChannel::create() {
  std::shared_ptr<MessageStoreChannel> channel(new MessageStoreChannel());
  channel->wake_fd_ = ::eventfd(0, EFD_NONBLOCK | EFD_CLOEXEC);
  if (channel->wake_fd_ < 0) {
    return nullptr;
  }
  return channel;
}

MessageStoreChannel::~MessageStoreChannel() {
  if (wake_fd_ >= 0) {
    ::close(wake_fd_);
  }
}

void MessageStoreChannel::drain_wake() noexcept {
  uint64_t count = 0;
  // A nonblocking eventfd with nothing in it fails with EAGAIN, which is fine. The
  // result is kept, not cast away, because glibc marks read() warn_unused_result and
  // a (void) cast does not silence that under -D_FORTIFY_SOURCE.
  const ssize_t got = ::read(wake_fd_, &count, sizeof(count));
  (void)got;
}

void MessageStoreChannel::wake() noexcept {
  const uint64_t one = 1;
  // A full counter (EAGAIN) means a wake is already pending.
  const ssize_t put = ::write(wake_fd_, &one, sizeof(one));
  (void)put;
}

std::shared_ptr<MessageStoreChannel::Request>
MessageStoreChannel::make_request(uint64_t guest_phys, std::span<const std::byte> bytes,
                                  std::shared_ptr<amdgpu::VmTransferEffectGate> gate) const {
  return std::make_shared<Request>(guest_phys, bytes, std::move(gate), state_);
}

std::unique_ptr<amdgpu::VmDeferredTransfer>
MessageStoreChannel::make_transfer(std::shared_ptr<Request> request) {
  return std::make_unique<Transfer>(shared_from_this(), std::move(request));
}

amdgpu::VmTransferToken
MessageStoreChannel::prepare(uint64_t guest_phys, std::span<const std::byte> bytes,
                             std::shared_ptr<amdgpu::VmTransferEffectGate> gate) {
  return amdgpu::VmTransferToken(make_transfer(make_request(guest_phys, bytes, std::move(gate))),
                                 bytes.size());
}

void MessageStoreChannel::enqueue(std::shared_ptr<Request> request) {
  {
    const std::lock_guard lock(queue_mutex_);
    queue_.push_back(std::move(request));
  }
  wake();
}

std::vector<std::shared_ptr<MessageStoreChannel::Request>> MessageStoreChannel::take_queued() {
  const std::lock_guard lock(queue_mutex_);
  std::vector<std::shared_ptr<Request>> taken(std::make_move_iterator(queue_.begin()),
                                              std::make_move_iterator(queue_.end()));
  queue_.clear();
  return taken;
}

void MessageStoreChannel::requeue_front(std::vector<std::shared_ptr<Request>> requests) {
  const std::lock_guard lock(queue_mutex_);
  queue_.insert(queue_.begin(), std::make_move_iterator(requests.begin()),
                std::make_move_iterator(requests.end()));
}

void MessageStoreChannel::retire() noexcept {
  state_->epoch.fetch_add(1, std::memory_order_acq_rel);
}

void MessageStoreChannel::note_sent(const std::shared_ptr<Request> &request) {
  const std::lock_guard lock(queue_mutex_);
  sent_.push_back(request);
}

MessageStoreChannel::Outstanding MessageStoreChannel::outstanding() {
  const std::lock_guard lock(queue_mutex_);
  Outstanding result{.queued = queue_.size()};
  std::erase_if(sent_, [&result](const std::weak_ptr<Request> &weak) {
    const std::shared_ptr<Request> request = weak.lock();
    const auto age = request != nullptr ? request->sent_for() : std::nullopt;
    if (!age) {
      return true; // answered, ended or gone
    }
    ++result.sent;
    result.oldest_sent = std::max(result.oldest_sent, *age);
    return false;
  });
  return result;
}

std::size_t MessageStoreChannel::discard_queued(uint64_t base, uint64_t length) {
  const std::lock_guard lock(queue_mutex_);
  std::size_t failed = 0;
  for (const std::shared_ptr<Request> &request : queue_) {
    if (request->queued_inside(base, length)) {
      request->complete(VmAccessOutcome::Faulted);
      ++failed;
    }
  }
  return failed;
}

} // namespace rocjitsu
