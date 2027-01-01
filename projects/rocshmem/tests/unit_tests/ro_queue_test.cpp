/******************************************************************************
 * Copyright (c) Advanced Micro Devices, Inc. All rights reserved.
 *
 * SPDX-License-Identifier: MIT
 *
 * Permission is hereby granted, free of charge, to any person obtaining a copy
 * of this software and associated documentation files (the "Software"), to
 * deal in the Software without restriction, including without limitation the
 * rights to use, copy, modify, merge, publish, distribute, sublicense, and/or
 * sell copies of the Software, and to permit persons to whom the Software is
 * furnished to do so, subject to the following conditions:
 *
 * The above copyright notice and this permission notice shall be included in
 * all copies or substantial portions of the Software.
 *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
 * IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
 * FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
 * AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
 * LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING
 * FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS
 * IN THE SOFTWARE.
 *****************************************************************************/

#include <atomic>
#include <cstdint>
#include <mutex>
#include <thread>
#include <vector>

#include "gtest/gtest.h"

#include "../src/memory/hip_allocator.hpp"
#include "../src/mpi_instance.hpp"
#include "../src/reverse_offload/mpi_transport.hpp"
#include "../src/reverse_offload/queue.hpp"

namespace rocshmem {

namespace {

class RecordingTransport : public MPITransport {
 public:
  struct Captured {
    Captured(int qid, uint64_t ridx, const queue_element_t& e)
        : queue_id{qid}, read_index_at_insert{ridx}, elem{e} {}

    int queue_id;
    uint64_t read_index_at_insert;
    queue_element_t elem;
  };

  explicit RecordingTransport(Queue* q) : MPITransport(MPI_COMM_SELF, q), queue_{q} {}

  void insertRequest(const queue_element_t* element, int queue_id) override {
    uint64_t read_idx = __atomic_load_n(
        &queue_->descriptor(static_cast<uint64_t>(queue_id))->read_index, __ATOMIC_RELAXED);
    std::lock_guard<std::mutex> lock(mu_);
    captured_.emplace_back(queue_id, read_idx, *element);
  }

  size_t count() const {
    std::lock_guard<std::mutex> lock(mu_);
    return captured_.size();
  }

  std::vector<Captured> captured() const {
    std::lock_guard<std::mutex> lock(mu_);
    return captured_;
  }

 private:
  Queue* queue_{nullptr};
  mutable std::mutex mu_{};
  std::vector<Captured> captured_{};
};

class ROQueueTestFixture : public ::testing::Test {
 protected:
  ROQueueTestFixture() : mpi_instance_(MPI_COMM_WORLD) {}

  MPIInstance mpi_instance_;
};

TEST_F(ROQueueTestFixture, EmptyQueueReturnsFalseWithoutAdvancingReadIndex) {
  constexpr size_t kNumQueues = 2;
  constexpr size_t kQueueSize = 4;
  Queue queue(kNumQueues, kQueueSize, HIPHostAllocator());
  RecordingTransport transport(&queue);

  EXPECT_EQ(queue.size(), kQueueSize);
  EXPECT_EQ(queue.get_read_index(0), uint64_t{0});
  EXPECT_EQ(__atomic_load_n(&queue.descriptor(0)->read_index, __ATOMIC_RELAXED), uint64_t{0});

  // Write non-zero payload fields without setting notify_cpu.valid; process()
  // must return false and leave read_index unchanged.
  queue_element_t* slot = &queue.elements(0)[0];
  slot->type            = RO_NET_PUT;
  slot->PE              = 7;
  slot->ol1.size        = 128;
  __atomic_store_n(&slot->notify_cpu.valid, static_cast<char>(0), __ATOMIC_RELEASE);

  EXPECT_FALSE(queue.process(0, &transport));
  EXPECT_EQ(transport.count(), size_t{0});
  EXPECT_EQ(__atomic_load_n(&queue.descriptor(0)->read_index, __ATOMIC_RELAXED), uint64_t{0});
  EXPECT_EQ(queue.get_read_index(0), uint64_t{0});
}

TEST_F(ROQueueTestFixture, ProcessClearsValidBeforePublishingReadIndexAndWrapsAround) {
  constexpr size_t kNumQueues   = 2;
  constexpr size_t kQueueSize   = 4;
  constexpr uint64_t kNumCycles = kQueueSize * 3;
  Queue queue(kNumQueues, kQueueSize, HIPHostAllocator());
  RecordingTransport transport(&queue);

  for (uint64_t i = 0; i < kNumCycles; ++i) {
    uint64_t slot_idx     = i % kQueueSize;
    queue_element_t* slot = &queue.elements(0)[slot_idx];

    slot->type          = RO_NET_PUT;
    slot->PE            = static_cast<int>(i + 1);
    slot->ro_net_win_id = static_cast<int>(i & 0xF);
    slot->ol1.size      = (i + 1) * 64;
    __atomic_store_n(&slot->notify_cpu.valid, static_cast<char>(1), __ATOMIC_RELEASE);

    ASSERT_TRUE(queue.process(0, &transport));

    // Slot must be cleared and read_index published via release store after insertRequest().
    EXPECT_EQ(__atomic_load_n(&slot->notify_cpu.valid, __ATOMIC_ACQUIRE), 0);
    EXPECT_EQ(__atomic_load_n(&queue.descriptor(0)->read_index, __ATOMIC_ACQUIRE), i + 1);
    EXPECT_EQ(queue.get_read_index(0), (i + 1) % kQueueSize);

    // Polling again with no new valid command must return false.
    EXPECT_FALSE(queue.process(0, &transport));
  }

  auto captured = transport.captured();
  ASSERT_EQ(captured.size(), static_cast<size_t>(kNumCycles));
  for (uint64_t i = 0; i < kNumCycles; ++i) {
    EXPECT_EQ(captured[i].queue_id, 0);
    EXPECT_EQ(captured[i].read_index_at_insert, i);
    EXPECT_EQ(captured[i].elem.type, RO_NET_PUT);
    EXPECT_EQ(captured[i].elem.PE, static_cast<int>(i + 1));
    EXPECT_EQ(captured[i].elem.ro_net_win_id, static_cast<int>(i & 0xF));
    EXPECT_EQ(captured[i].elem.ol1.size, (i + 1) * 64);
  }
}

TEST_F(ROQueueTestFixture, ConcurrentProducerConsumerHandoffPreservesOrdering) {
  constexpr size_t kNumQueues     = 1;
  constexpr size_t kQueueSize     = 8;
  constexpr uint64_t kNumMessages = 4096;

  Queue queue(kNumQueues, kQueueSize, HIPHostAllocator());
  RecordingTransport transport(&queue);

  std::atomic<uint64_t> reused_valid_nonzero{0};

  // Producer emulates GPU-side enqueue: waits for read_index release store to
  // free a slot, writes payload fields, and publishes notify_cpu.valid with
  // release ordering.
  std::thread producer([&]() {
    auto* desc  = queue.descriptor(0);
    auto* elems = queue.elements(0);
    for (uint64_t i = 0; i < kNumMessages; ++i) {
      while (i - __atomic_load_n(&desc->read_index, __ATOMIC_ACQUIRE) >= kQueueSize) {
        std::this_thread::yield();
      }
      queue_element_t* slot = &elems[i % kQueueSize];
      if (__atomic_load_n(&slot->notify_cpu.valid, __ATOMIC_RELAXED) != 0) {
        reused_valid_nonzero.fetch_add(1, std::memory_order_relaxed);
      }
      slot->type          = RO_NET_PUT;
      slot->PE            = static_cast<int>(i);
      slot->ro_net_win_id = static_cast<int>(i & 0xFF);
      slot->ol1.size      = (i * 1315423911ULL) ^ 0xA5A5A5A5ULL;
      __atomic_store_n(&slot->notify_cpu.valid, static_cast<char>(1), __ATOMIC_RELEASE);
    }
  });

  uint64_t consumed = 0;
  while (consumed < kNumMessages) {
    if (queue.process(0, &transport)) {
      ++consumed;
    } else {
      std::this_thread::yield();
    }
  }

  producer.join();

  EXPECT_EQ(reused_valid_nonzero.load(std::memory_order_relaxed), uint64_t{0});
  EXPECT_EQ(__atomic_load_n(&queue.descriptor(0)->read_index, __ATOMIC_ACQUIRE), kNumMessages);

  auto captured = transport.captured();
  ASSERT_EQ(captured.size(), static_cast<size_t>(kNumMessages));
  for (uint64_t i = 0; i < kNumMessages; ++i) {
    EXPECT_EQ(captured[i].queue_id, 0);
    EXPECT_EQ(captured[i].read_index_at_insert, i);
    EXPECT_EQ(captured[i].elem.type, RO_NET_PUT);
    EXPECT_EQ(captured[i].elem.PE, static_cast<int>(i));
    EXPECT_EQ(captured[i].elem.ro_net_win_id, static_cast<int>(i & 0xFF));
    EXPECT_EQ(captured[i].elem.ol1.size, (i * 1315423911ULL) ^ 0xA5A5A5A5ULL);
  }
}

}  // namespace

}  // namespace rocshmem
