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

#ifndef _SDMA_PING_PONG_TESTER_HPP_
#define _SDMA_PING_PONG_TESTER_HPP_

#include "tester.hpp"

class SdmaPingPongTester : public Tester {
 public:
  explicit SdmaPingPongTester(TesterArguments args);
  virtual ~SdmaPingPongTester();

 protected:
  virtual void resetBuffers(size_t size) override;
  virtual void launchKernel(dim3 gridSize, dim3 blockSize, int loop, size_t size) override;
  virtual void verifyResults(size_t size) override;

  char* s_buf;
  char* r_buf;
  uint64_t* sig_addr;
  // Local counter cells for putSignalCounter (op_type 3), one per workgroup.
  uint64_t* cnt_addr;
  // Kernel signaling method (see SdmaPingPongTest): args.op_type, or 3 for SdmaPingPongSignal.
  unsigned op_type;
  // True if SDMA failed to connect on this topology.
  bool sdma_unavailable;
};

#endif
