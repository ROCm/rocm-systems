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

#include "sdma_single_producer_tester.hpp"

#include <chrono>
#include <thread>

#include <rocshmem/rocshmem.hpp>
#include "backend_bc.hpp"
#include "ipc_policy.hpp"
#include "sdma/anvil.hpp"

using namespace rocshmem;

namespace rocshmem {
extern Backend* backend;
}

using sdma_anvil::SDMA_QUEUE_SIZE;
using sdma_anvil::SdmaQueueDeviceHandle;
using sdma_anvil::SdmaQueueSingleProducerDeviceHandle;

namespace {

constexpr int kSlots = 1024;  // copies per round, each to its own slot of r_buf
constexpr int kWraps = 2;
constexpr std::chrono::seconds kStallTimeout{30};
// Largest size without -s: two buffers of kSlots copies must fit the default 1 GiB heap, and
// copies of 128 KiB or more can hit the ROCM-37570 queue stall on gfx942 and gfx950.
constexpr size_t kDefaultMaxMsgSize = 64 * 1024;
// Names this test's queue in Anvil's remote-peer map, which keeps it apart from rocSHMEM's queues.
constexpr uint64_t kQueueKey = 0x53444D4153505154ull;

/******************************************************************************
 * DEVICE TEST KERNELS
 *****************************************************************************/
// Consecutive rounds differ in every byte, so a copy that never lands is always seen.
__global__ void SdmaSingleProducerFill(char* buf, size_t bytes, int round) {
  const size_t threads = static_cast<size_t>(gridDim.x) * blockDim.x;
  for (size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < bytes;
       i += threads) {
    buf[i] = static_cast<char>(i * 131 + (i >> 8) * 7 + round * 37);
  }
  atomic::threadfence<atomic::memory_scope::system, atomic::memory_order::release>();
}

// Runs on one thread: the handle allows only one producer.
__global__ void SdmaSingleProducerSubmit(SdmaQueueSingleProducerDeviceHandle* handle, char* dest,
                                         char* source, size_t size, int copies, uint64_t* signal,
                                         uint64_t signaled) {
  for (int i = 0; i < copies; i++) {
    const size_t offset = (i % kSlots) * size;
    if (signal != nullptr) {
      sdma_anvil::putSignal(*handle, dest + offset, source + offset, size, signal);
    } else {
      sdma_anvil::put(*handle, dest + offset, source + offset, size);
    }
  }
  sdma_anvil::quiet(*handle);
  if (signal != nullptr) {
    sdma_anvil::waitSignal(signal, signaled);
  }
}

__global__ void SdmaSingleProducerCheck(const char* dest, const char* source, size_t bytes,
                                        bool* error) {
  atomic::threadfence<atomic::memory_scope::system, atomic::memory_order::acquire>();
  const size_t threads = static_cast<size_t>(gridDim.x) * blockDim.x;
  for (size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < bytes;
       i += threads) {
    if (dest[i] != source[i]) {
      *error = true;
    }
  }
}

}  // namespace

/******************************************************************************
 * HOST TESTER CLASS METHODS
 *****************************************************************************/
SdmaSingleProducerTester::SdmaSingleProducerTester(TesterArguments args) : Tester(args) {
  if (!args.max_msg_size_set) {
    max_msg_size = std::min(max_msg_size, kDefaultMaxMsgSize);
  }
  s_buf  = (char*)alloc_test_buffer(max_msg_size * kSlots);
  r_buf  = (char*)alloc_test_buffer(max_msg_size * kSlots);
  signal = (uint64_t*)alloc_test_buffer(sizeof(uint64_t));
  CHECK_HIP(hipMemset(signal, 0, sizeof(uint64_t)));

  // This test checks data, it does not measure anything.
  _print_results = false;

  // False if SDMA failed to connect (e.g. no xGMI) and fell back to IPC.
  sdma_unavailable = !backend->ipcImpl.sdmaImpl_.sdmaEnabled;
  if (sdma_unavailable) {
    if (args.myid == 0) {
      std::cout << "sdma_single_producer: SKIPPED (SDMA did not connect on this "
                   "topology; fell back to IPC memcpy)\n";
    }
    return;
  }
  if (args.myid != 0)
    return;

  // rocSHMEM's SDMA init has already enabled peer access to PE 1's device.
  remote_r_buf = (char*)rocshmem_ptr(r_buf, 1);
  if (remote_r_buf != nullptr && sdma_anvil::anvil.connectRemotePeer(device_id, kQueueKey)) {
    queue = sdma_anvil::anvil.getRemotePeerQueue(kQueueKey);
  }
  if (queue == nullptr) {
    fprintf(stderr, "FAIL: could not create an SDMA queue to PE 1\n");
    rocshmem_global_exit(1);
  }
}

SdmaSingleProducerTester::~SdmaSingleProducerTester() {
  if (queue != nullptr) {
    sdma_anvil::anvil.disconnectRemotePeer(kQueueKey);
  }
  free_test_buffer(signal);
  free_test_buffer(s_buf);
  free_test_buffer(r_buf);
}

void SdmaSingleProducerTester::resetBuffers(size_t size) {
  CHECK_HIP(hipMemset(r_buf, 0, size * kSlots));
}

uint64_t SdmaSingleProducerTester::hwWptr() const {
  SdmaQueueDeviceHandle h;
  CHECK_HIP(hipMemcpy(&h, queue->deviceHandle(), sizeof(h), hipMemcpyDeviceToHost));
  return __atomic_load_n(h.wptr, __ATOMIC_ACQUIRE);
}

void SdmaSingleProducerTester::waitForStream(const char* what, size_t size) {
  const auto deadline = std::chrono::steady_clock::now() + kStallTimeout;
  while (hipStreamQuery(stream) == hipErrorNotReady) {
    if (std::chrono::steady_clock::now() > deadline) {
      fprintf(stderr, "FAIL: %s at size=%zu did not finish, the SDMA queue is stuck\n", what, size);
      rocshmem_global_exit(1);
    }
    std::this_thread::sleep_for(std::chrono::microseconds(50));
  }
  CHECK_HIP(hipStreamSynchronize(stream));
}

void SdmaSingleProducerTester::run(const char* what, size_t size, bool with_signal,
                                   bool wait_each_round) {
  // The smallest packets a copy can use, so the ring wraps at least kWraps times.
  const size_t packet_bytes =
      sizeof(SDMA_PKT_COPY_LINEAR) + (with_signal ? sizeof(SDMA_PKT_ATOMIC) : 0);
  const int rounds       = kWraps * SDMA_QUEUE_SIZE / (packet_bytes * kSlots) + 1;
  const int kernels      = wait_each_round ? rounds : 1;
  const int copies       = kSlots * rounds / kernels;
  const size_t bytes     = size * kSlots;
  const uint64_t start   = hwWptr() / SDMA_QUEUE_SIZE;
  constexpr size_t block = 256;
  const size_t grid      = std::min<size_t>((bytes + block - 1) / block, 256);

  for (int k = 0; k < kernels; k++) {
    round++;
    signaled += with_signal ? copies : 0;
    hipLaunchKernelGGL(SdmaSingleProducerFill, grid, block, 0, stream, s_buf, bytes, round);
    hipLaunchKernelGGL(SdmaSingleProducerSubmit, 1, 1, 0, stream,
                       queue->singleProducerDeviceHandle(), remote_r_buf, s_buf, size, copies,
                       with_signal ? signal : nullptr, signaled);
    if (args.verif) {
      hipLaunchKernelGGL(SdmaSingleProducerCheck, grid, block, 0, stream, remote_r_buf, s_buf,
                         bytes, verification_error);
    }
  }
  waitForStream(what, size);

  const uint64_t wraps = hwWptr() / SDMA_QUEUE_SIZE - start;
  if (wraps < kWraps) {
    fprintf(stderr, "FAIL: %s at size=%zu wrapped the ring %lu times, expected %d\n", what, size,
            static_cast<unsigned long>(wraps), kWraps);
    rocshmem_global_exit(1);
  }
  if (*verification_error) {
    fprintf(stderr, "FAIL: %s data mismatch at size=%zu\n", what, size);
    rocshmem_global_exit(1);
  }
  num_msgs += static_cast<size_t>(copies) * kernels;
}

void SdmaSingleProducerTester::launchKernel([[maybe_unused]] dim3 gridSize,
                                            [[maybe_unused]] dim3 blockSize,
                                            [[maybe_unused]] int loop, size_t size) {
  if (sdma_unavailable)
    return;

  num_msgs = 0;
  run("put", size, false, true);
  run("putSignal", size, true, true);
  // Without waits the ring also fills up, so the wrap has to wait for the engine.
  run("put without waits", size, false, false);
  num_timed_msgs = num_msgs;
  printf("sdma_single_producer: size=%zu, %zu copies OK\n", size, num_msgs);
}

// PE 0 checks PE 1's buffer after every round, in run().
void SdmaSingleProducerTester::verifyResults([[maybe_unused]] size_t size) {}
