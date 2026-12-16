// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#include "rocjitsu/vmm/vfu/message_store.h"

#include <gtest/gtest.h>

#include <poll.h>

#include <array>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <memory>

namespace {

using rocjitsu::MessageStoreChannel;
using rocjitsu::amdgpu::VmAccessOutcome;
using rocjitsu::amdgpu::VmDeferredTransfer;

constexpr uint64_t kRegister = 0x280001008;

std::array<std::byte, 4> value() {
  return {std::byte{0xef}, std::byte{0xbe}, std::byte{0xad}, std::byte{0xde}};
}

bool readable(int fd) {
  pollfd wait{.fd = fd, .events = POLLIN, .revents = 0};
  return ::poll(&wait, 1, 0) == 1;
}

class MessageStoreChannelTest : public testing::Test {
protected:
  void SetUp() override {
    channel_ = MessageStoreChannel::create();
    ASSERT_NE(channel_, nullptr);
  }

  /// A transfer for a store to @p guest_phys, not yet submitted.
  struct Issued {
    std::shared_ptr<MessageStoreChannel::Request> request;
    std::unique_ptr<VmDeferredTransfer> transfer;
  };
  Issued issue(uint64_t guest_phys = kRegister) {
    const auto bytes = value();
    auto request = channel_->make_request(guest_phys, bytes, nullptr);
    return {request, channel_->make_transfer(request)};
  }

  std::shared_ptr<MessageStoreChannel> channel_;
};

// Submitting only queues the store and wakes the serving loop; nothing is sent,
// and the store reports "in progress" until the loop has an answer for it.
TEST_F(MessageStoreChannelTest, ASubmittedStoreIsQueuedAndInProgress) {
  Issued store = issue();
  EXPECT_EQ(store.transfer->poll({}), VmAccessOutcome::Unavailable);
  EXPECT_FALSE(readable(channel_->wake_fd()));

  store.transfer->submit();
  EXPECT_TRUE(readable(channel_->wake_fd()));
  EXPECT_EQ(store.transfer->poll({}), VmAccessOutcome::Unavailable);

  const auto queued = channel_->take_queued();
  ASSERT_EQ(queued.size(), 1u);
  EXPECT_EQ(queued[0]->guest_phys(), kRegister);
  ASSERT_EQ(queued[0]->length(), 4u);
  EXPECT_EQ(queued[0]->data()[0], std::byte{0xef});
  EXPECT_TRUE(channel_->take_queued().empty());
}

// The answer is collected by asking again; asking never sends the store a second time.
TEST_F(MessageStoreChannelTest, TheAnswerIsCollectedByPollingAndOnlyOnceSent) {
  Issued store = issue();
  store.transfer->submit();
  auto queued = channel_->take_queued();
  ASSERT_EQ(queued.size(), 1u);
  ASSERT_TRUE(queued[0]->begin_submit());
  EXPECT_EQ(store.transfer->poll({}), VmAccessOutcome::Unavailable);
  EXPECT_EQ(store.transfer->poll({}), VmAccessOutcome::Unavailable);
  EXPECT_TRUE(channel_->take_queued().empty());

  queued[0]->complete(VmAccessOutcome::Complete);
  EXPECT_EQ(store.transfer->poll({}), VmAccessOutcome::Complete);
  EXPECT_EQ(store.transfer->poll({}), VmAccessOutcome::Complete);
  // Only the first answer counts.
  queued[0]->complete(VmAccessOutcome::Faulted);
  EXPECT_EQ(store.transfer->poll({}), VmAccessOutcome::Complete);
}

TEST_F(MessageStoreChannelTest, AClientRefusalIsReportedAsAFault) {
  Issued store = issue();
  store.transfer->submit();
  auto queued = channel_->take_queued();
  ASSERT_TRUE(queued[0]->begin_submit());
  queued[0]->complete(VmAccessOutcome::Faulted);
  EXPECT_EQ(store.transfer->poll({}), VmAccessOutcome::Faulted);
}

// A store the connection could not take goes back, ahead of those queued since, in order.
TEST_F(MessageStoreChannelTest, StoresTheConnectionCouldNotTakeKeepTheirPlace) {
  Issued first = issue(kRegister);
  Issued second = issue(kRegister + 8);
  first.transfer->submit();
  second.transfer->submit();

  auto queued = channel_->take_queued();
  ASSERT_EQ(queued.size(), 2u);
  ASSERT_TRUE(queued[0]->begin_submit());
  queued[0]->unsubmit();

  Issued third = issue(kRegister + 16);
  third.transfer->submit();
  channel_->requeue_front(queued);

  const auto again = channel_->take_queued();
  ASSERT_EQ(again.size(), 3u);
  EXPECT_EQ(again[0]->guest_phys(), kRegister);
  EXPECT_EQ(again[1]->guest_phys(), kRegister + 8);
  EXPECT_EQ(again[2]->guest_phys(), kRegister + 16);
  EXPECT_TRUE(again[0]->begin_submit());
}

// Cancelling a store that is still queued means it is never sent.
TEST_F(MessageStoreChannelTest, ACancelledQueuedStoreIsNeverSent) {
  Issued store = issue();
  store.transfer->submit();
  store.transfer->cancel();
  const auto queued = channel_->take_queued();
  ASSERT_EQ(queued.size(), 1u);
  EXPECT_FALSE(queued[0]->begin_submit());
}

// One already sent cannot be taken back; cancelling only stops anyone looking at its answer.
TEST_F(MessageStoreChannelTest, ASentStoreCannotBeCancelled) {
  Issued store = issue();
  store.transfer->submit();
  auto queued = channel_->take_queued();
  ASSERT_TRUE(queued[0]->begin_submit());
  store.transfer->cancel();
  EXPECT_EQ(store.transfer->poll({}), VmAccessOutcome::Unavailable);
  queued[0]->complete(VmAccessOutcome::Complete);
  EXPECT_EQ(store.transfer->poll({}), VmAccessOutcome::Complete);
}

// When the address space is retired the owner proves whether it ever entered the effect.
TEST_F(MessageStoreChannelTest, RevocationProvesWhetherTheStoreWasEverSent) {
  Issued unsent = issue();
  unsent.transfer->submit();
  EXPECT_EQ(unsent.transfer->reconcile_revocation({}), VmAccessOutcome::Revoked);
  const auto queued = channel_->take_queued();
  ASSERT_EQ(queued.size(), 1u);
  EXPECT_FALSE(queued[0]->begin_submit()) << "a store proved never sent must not be sent later";

  Issued sent = issue();
  sent.transfer->submit();
  auto in_flight = channel_->take_queued();
  ASSERT_TRUE(in_flight[0]->begin_submit());
  EXPECT_EQ(sent.transfer->reconcile_revocation({}), VmAccessOutcome::Unavailable);
  in_flight[0]->complete(VmAccessOutcome::Complete);
  EXPECT_EQ(sent.transfer->reconcile_revocation({}), VmAccessOutcome::Complete);
}

// A reset, a lost connection or a detach ends every store, including one the
// client answered first and one the library has already sent.
TEST_F(MessageStoreChannelTest, RetiringEndsEveryStoreInProgress) {
  Issued queued_store = issue();
  Issued sent_store = issue(kRegister + 8);
  Issued answered_store = issue(kRegister + 16);
  queued_store.transfer->submit();
  sent_store.transfer->submit();
  answered_store.transfer->submit();
  auto queued = channel_->take_queued();
  ASSERT_EQ(queued.size(), 3u);
  ASSERT_TRUE(queued[1]->begin_submit());
  ASSERT_TRUE(queued[2]->begin_submit());
  queued[2]->complete(VmAccessOutcome::Complete);

  channel_->retire();

  EXPECT_EQ(queued_store.transfer->poll({}), VmAccessOutcome::Revoked);
  EXPECT_EQ(sent_store.transfer->poll({}), VmAccessOutcome::Revoked);
  EXPECT_EQ(answered_store.transfer->poll({}), VmAccessOutcome::Revoked);
  EXPECT_FALSE(queued[0]->begin_submit());
  // Answers that arrive later change nothing.
  queued[1]->complete(VmAccessOutcome::Complete);
  EXPECT_EQ(sent_store.transfer->poll({}), VmAccessOutcome::Revoked);

  // A store made after the reset belongs to the new connection.
  Issued fresh = issue();
  EXPECT_EQ(fresh.transfer->poll({}), VmAccessOutcome::Unavailable);
}

// A window the client withdrew fails the stores still waiting inside it.
TEST_F(MessageStoreChannelTest, AWithdrawnWindowFailsTheStoresStillQueuedInsideIt) {
  Issued inside = issue(kRegister);
  Issued outside = issue(kRegister + 0x10000);
  Issued sent = issue(kRegister + 8);
  inside.transfer->submit();
  outside.transfer->submit();
  sent.transfer->submit();
  auto queued = channel_->take_queued();
  ASSERT_TRUE(queued[2]->begin_submit());
  channel_->requeue_front(queued);

  EXPECT_EQ(channel_->discard_queued(0x280000000, 0x4000), 1u);

  EXPECT_EQ(inside.transfer->poll({}), VmAccessOutcome::Faulted);
  EXPECT_EQ(outside.transfer->poll({}), VmAccessOutcome::Unavailable);
  // Already sent: it finishes or fails on its own.
  EXPECT_EQ(sent.transfer->poll({}), VmAccessOutcome::Unavailable);
}

// What is waiting can be seen, so a store the client never answers can be noticed.
TEST_F(MessageStoreChannelTest, OutstandingStoresAreCountedUntilTheyAreAnswered) {
  Issued queued_store = issue();
  Issued sent_store = issue(kRegister + 8);
  queued_store.transfer->submit();
  sent_store.transfer->submit();
  auto queued = channel_->take_queued();
  ASSERT_EQ(queued.size(), 2u);
  ASSERT_TRUE(queued[1]->begin_submit());
  channel_->note_sent(queued[1]);
  channel_->requeue_front({queued[0]});

  auto outstanding = channel_->outstanding();
  EXPECT_EQ(outstanding.queued, 1u);
  EXPECT_EQ(outstanding.sent, 1u);
  EXPECT_GE(outstanding.oldest_sent, std::chrono::steady_clock::duration::zero());

  queued[1]->complete(VmAccessOutcome::Complete);
  outstanding = channel_->outstanding();
  EXPECT_EQ(outstanding.sent, 0u);
  EXPECT_EQ(outstanding.queued, 1u);
}

// Dropping the token cancels it without waiting for anything.
TEST_F(MessageStoreChannelTest, ATokenCancelsItsStoreWhenDropped) {
  const auto bytes = value();
  {
    rocjitsu::amdgpu::VmTransferToken token = channel_->prepare(kRegister, bytes, nullptr);
    EXPECT_TRUE(token.pending());
  }
  // Prepared but never submitted: nothing was queued.
  EXPECT_TRUE(channel_->take_queued().empty());
}

} // namespace
