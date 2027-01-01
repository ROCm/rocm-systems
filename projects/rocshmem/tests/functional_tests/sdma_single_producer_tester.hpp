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

#ifndef _SDMA_SINGLE_PRODUCER_TESTER_HPP_
#define _SDMA_SINGLE_PRODUCER_TESTER_HPP_

#include "tester.hpp"

namespace sdma_anvil {
class SdmaQueue;
}

// Copies PE 0 -> PE 1 with sdma_anvil's single-producer queue handle on a real SDMA queue. rocSHMEM
// itself only uses the shared handle, so the test creates a queue of its own.
class SdmaSingleProducerTester : public Tester {
 public:
  explicit SdmaSingleProducerTester(TesterArguments args);
  virtual ~SdmaSingleProducerTester();

 protected:
  virtual void resetBuffers(size_t size) override;
  virtual void launchKernel(dim3 gridSize, dim3 blockSize, int loop, size_t size) override;
  virtual void verifyResults(size_t size) override;

 private:
  // Copies until the ring has wrapped kWraps more times. If wait_each_round, every kSlots copies
  // use new data and are waited for and checked; otherwise one kernel submits them all at once.
  void run(const char* what, size_t size, bool with_signal, bool wait_each_round);
  uint64_t hwWptr() const;
  // Waits for the stream, or fails the test if the queue makes no progress.
  void waitForStream(const char* what, size_t size);

  char* s_buf{nullptr};
  char* r_buf{nullptr};
  char* remote_r_buf{nullptr};  // PE 1's r_buf, as seen from PE 0
  uint64_t* signal{nullptr};
  uint64_t signaled{0};
  int round{0};
  sdma_anvil::SdmaQueue* queue{nullptr};
  // True if SDMA failed to connect on this topology.
  bool sdma_unavailable{false};
};

#endif
