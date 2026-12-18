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

#ifndef LIBRARY_SRC_REVERSE_OFFLOAD_QUEUE_HPP_
#define LIBRARY_SRC_REVERSE_OFFLOAD_QUEUE_HPP_

#include "hdp_proxy.hpp"
#include "queue_proxy.hpp"
#include "queue_desc_proxy.hpp"

namespace rocshmem {

#ifdef USE_RO
class MPITransport;
#endif

class Queue {
 public:
  Queue();

  Queue(size_t max_queues, size_t queue_size,
        const MemoryAllocator& desc_alloc = HIPAllocatorFinegrained());

#ifdef USE_RO
  bool process(uint64_t queue_index, MPITransport* transport);
#endif

  template <typename InsertFn>
  bool process(uint64_t queue_index, InsertFn&& insert_fn) {
    auto next_elem{next_element(queue_index)};
    if (next_elem->notify_cpu.valid) {
      insert_fn(next_elem, static_cast<int>(queue_index));
      auto queues{queue_proxy_.get()};
      queues[queue_index][get_read_index(queue_index)].notify_cpu.valid = 0;
      increment_read_index(queue_index);
      return true;
    }
    return false;
  }

  uint64_t get_read_index(uint64_t queue_index);

  void increment_read_index(uint64_t queue_index);

  void flush_hdp();

  void sfence_flush_hdp();

  void notify(volatile char* status);

  uint64_t size();

  __host__ __device__ queue_desc_t* descriptor(uint64_t index);

  queue_element_t* elements(uint64_t index);

 private:
  queue_element* next_element(uint64_t queue_index);

  void copy_element_to_cache(uint64_t queue_index);

  QueueProxy queue_proxy_{};

  QueueDescProxy queue_desc_proxy_{};

  QueueElementProxy queue_element_cache_proxy_{};

  HdpProxy hdp_proxy_{};

  [[maybe_unused]] size_t max_queues_{};

  size_t queue_size_{};
};

}  // namespace rocshmem

#endif  // LIBRARY_SRC_REVERSE_OFFLOAD_QUEUE_HPP_
