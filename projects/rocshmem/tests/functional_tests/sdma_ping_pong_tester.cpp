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

#include "sdma_ping_pong_tester.hpp"

#include <rocshmem/rocshmem.hpp>
#include "backend_bc.hpp"
#include "context.hpp"
#include "ipc_policy.hpp"
#include "sdma/anvil_device.hpp"
#include "assembly.hpp"
#include "verify_results_kernels.hpp"

using namespace rocshmem;

namespace rocshmem {
extern Backend* backend;
}

/******************************************************************************
 * DEVICE TEST KERNEL
 *
 * Bypass the rocSHMEM API and use anvil directly on the SDMA queue.
 *
 * op_type selects the signaling method:
 *   0,1 — sdma_anvil::put (no quiet), spin on data value
 *   2   — sdma_anvil::put + quiet + GPU shader atomic (separate signal)
 *   3   — the engine adds to the peer's signal after the copy (one fused
 *         COPY_LINEAR_WAIT_SIGNAL packet on gfx1250, COPY_LINEAR + ATOMIC before).
 *         Iterations cycle through sdma_anvil::putSignal, putCounter with the peer's
 *         signal as the counter (gfx1250 routes it into the fused slot) and
 *         putSignalCounter with a local counter (fused packet + ATOMIC). Used by the
 *         SdmaPingPongSignal test type. Sets *check_failed if a payload is not
 *         visible when its signal is, or if the local counter ends wrong.
 *
 * Only thread 0 is active (single-producer handle).
 *****************************************************************************/
__global__ void SdmaPingPongTest(int loop, int skip, long long int* start_time,
                                 long long int* end_time, char* s_buf, char* r_buf,
                                 uint64_t* sig_addr, uint64_t* cnt_addr, size_t size,
                                 unsigned op_type, bool* check_failed, ShmemContextType ctx_type) {
  __shared__ rocshmem_ctx_t ctx;
  rocshmem_wg_ctx_create(ctx_type, &ctx);

  if (threadIdx.x == 0) {
    Context* base_ctx = reinterpret_cast<Context*>(ctx.ctx_opaque);
    auto& ipc         = base_ctx->ipcImpl_;
    auto& sdma        = ipc.sdmaImpl_;

    int pe           = rocshmem_ctx_my_pe(ctx);
    int my_local     = ipc.shm_rank;
    int target_local = 1 - my_local;

    sdma_anvil::SdmaQueueDeviceHandle* handle =
        sdma.deviceHandles_d[target_local * sdma.numChannels + sdma.sdmaChannel];

    int wg_id = hipBlockIdx_x;

    char* my_base     = ipc.ipc_bases[my_local];
    char* remote_base = ipc.ipc_bases[target_local];

    char* my_s         = s_buf + size * wg_id;
    char* my_r         = r_buf + size * wg_id;
    uint64_t r_offset  = my_r - my_base;
    void* remote_r_buf = remote_base + r_offset;

    uint64_t* my_sig          = &sig_addr[wg_id];
    uint64_t sig_offset_bytes = reinterpret_cast<char*>(my_sig) - my_base;
    uint64_t* remote_sig      = reinterpret_cast<uint64_t*>(remote_base + sig_offset_bytes);
    uint64_t* my_cnt          = &cnt_addr[wg_id];

    int* r_int = reinterpret_cast<int*>(my_r);
    int* s_int = reinterpret_cast<int*>(my_s);

    // Drain all setup loads from HBM before entering the timed loop.
#if defined(__GFX9__) || defined(__GFX10__) || defined(__GFX11__)
    __builtin_amdgcn_s_waitcnt(0);
#else
    asm volatile("s_wait_loadcnt 0x0\n s_wait_storecnt 0x0" ::: "memory");
#endif

    for (int i = 0; i < loop + skip; i++) {
      if (i == skip) {
        start_time[wg_id] = wall_clock64();
      }

      if (op_type <= 1) {
        int val = i + 1;
        if (pe == 0) {
          *s_int = val;
          atomic::threadfence<atomic::memory_scope::device, atomic::memory_order::release>();
          sdma_anvil::put(*handle, remote_r_buf, my_s, sizeof(int));
          while (uncached_load(r_int) != val) {
          }
        } else {
          while (uncached_load(r_int) != val) {
          }
          *s_int = val;
          atomic::threadfence<atomic::memory_scope::device, atomic::memory_order::release>();
          sdma_anvil::put(*handle, remote_r_buf, my_s, sizeof(int));
        }
      } else if (op_type == 3) {
        // Byte 0 carries a per-iteration stamp, checked once the signal arrives. The last stamp
        // is 'a', so verifyResults still sees an all-'a' buffer. The engine is not an L2 client,
        // so the stamp is released at system scope before the engine reads it.
        char stamp        = static_cast<char>('a' + (loop + skip - 1 - i));
        uint64_t expected = static_cast<uint64_t>(i + 1);
        auto send         = [&] {
          *my_s = stamp;
          atomic::threadfence<atomic::memory_scope::system, atomic::memory_order::release>();
          switch (i % 3) {
          case 0:
            sdma_anvil::putSignal(*handle, remote_r_buf, my_s, size, remote_sig);
            break;
          case 1:
            sdma_anvil::putCounter(*handle, remote_r_buf, my_s, size, remote_sig);
            break;
          default:
            sdma_anvil::putSignalCounter(*handle, remote_r_buf, my_s, size, remote_sig, my_cnt);
            break;
          }
        };
        if (pe == 0) {
          send();
          sdma_anvil::waitSignal(my_sig, expected);
          if (uncached_load(my_r) != stamp) {
            *check_failed = true;
          }
        } else {
          sdma_anvil::waitSignal(my_sig, expected);
          if (uncached_load(my_r) != stamp) {
            *check_failed = true;
          }
          send();
        }
      } else {
        uint64_t expected = static_cast<uint64_t>(i + 1);
        if (pe == 0) {
          sdma_anvil::put(*handle, remote_r_buf, my_s, size);
          sdma_anvil::quiet(*handle);
          atomic::fetch_add<atomic::memory_scope::system, atomic::memory_order::relaxed>(remote_sig,
                                                                                         1ULL);
          sdma_anvil::waitSignal(my_sig, expected);
        } else {
          sdma_anvil::waitSignal(my_sig, expected);
          sdma_anvil::put(*handle, remote_r_buf, my_s, size);
          sdma_anvil::quiet(*handle);
          atomic::fetch_add<atomic::memory_scope::system, atomic::memory_order::relaxed>(remote_sig,
                                                                                         1ULL);
        }
      }
    }
    end_time[wg_id] = wall_clock64();

    sdma_anvil::quiet(*handle);

    if (op_type == 3) {
      // One local counter increment per putSignalCounter (every third iteration). Bounded wait
      // for the last ATOMIC, so a lost increment fails instead of hanging.
      const uint64_t want = static_cast<uint64_t>(loop + skip) / 3;
      for (int spin = 0; spin < (1 << 24) && uncached_load(my_cnt) < want; spin++) {
      }
      if (uncached_load(my_cnt) != want) {
        *check_failed = true;
      }
    }
  }

  rocshmem_wg_ctx_destroy(&ctx);
}

/******************************************************************************
 * HOST TESTER CLASS METHODS
 *****************************************************************************/
SdmaPingPongTester::SdmaPingPongTester(TesterArguments args) : Tester(args) {
  s_buf      = (char*)alloc_test_buffer(max_msg_size * args.num_wgs);
  r_buf      = (char*)alloc_test_buffer(max_msg_size * args.num_wgs);
  sig_addr   = (uint64_t*)alloc_test_buffer(sizeof(uint64_t) * args.num_wgs);
  cnt_addr   = (uint64_t*)alloc_test_buffer(sizeof(uint64_t) * args.num_wgs);
  rtt_factor = 2;
  bw_factor  = 2;
  op_type    = (_type == SdmaPingPongSignalTestType) ? 3 : args.op_type;

  // False if SDMA failed to connect (e.g. no xGMI) and fell back to IPC.
  sdma_unavailable = !backend->ipcImpl.sdmaImpl_.sdmaEnabled;
  if (sdma_unavailable && args.myid == 0) {
    std::cout << "sdma_pingpong: SKIPPED (SDMA did not connect on this "
                 "topology; fell back to IPC memcpy)\n";
  }
}

SdmaPingPongTester::~SdmaPingPongTester() {
  free_test_buffer(s_buf);
  free_test_buffer(r_buf);
  free_test_buffer(sig_addr);
  free_test_buffer(cnt_addr);
}

void SdmaPingPongTester::resetBuffers(size_t size) {
  CHECK_HIP(hipMemset(s_buf, 'a', size * args.num_wgs));
  CHECK_HIP(hipMemset(r_buf, 0, size * args.num_wgs));
  CHECK_HIP(hipMemset(sig_addr, 0, sizeof(uint64_t) * args.num_wgs));
  CHECK_HIP(hipMemset(cnt_addr, 0, sizeof(uint64_t) * args.num_wgs));
  *verification_error = false;  // the kernel's check_failed flag
}

void SdmaPingPongTester::launchKernel(dim3 gridSize, dim3 blockSize, int loop, size_t size) {
  if (sdma_unavailable)
    return;

  size_t shared_bytes = 0;

  hipLaunchKernelGGL(SdmaPingPongTest, gridSize, blockSize, shared_bytes, stream, loop, args.skip,
                     start_time, end_time, s_buf, r_buf, sig_addr, cnt_addr, size, op_type,
                     verification_error, _shmem_context);

  num_msgs       = (loop + args.skip) * gridSize.x;
  num_timed_msgs = loop * gridSize.x;
}

void SdmaPingPongTester::verifyResults(size_t size) {
  if (sdma_unavailable) {
    _print_results = false;
    return;
  }

  if (op_type <= 1)
    return;

  if (*verification_error) {
    fprintf(stderr,
            "FAIL: a payload was not visible when its signal arrived, or the putSignalCounter "
            "counter is wrong, at size=%zu rank=%d\n",
            size, args.myid);
    rocshmem_global_exit(1);
  }

  size_t check_bytes  = size * args.num_wgs;
  *verification_error = false;
  size_t block        = std::min((size_t)1024, check_bytes);
  size_t grid         = (check_bytes + block - 1) / block;
  hipLaunchKernelGGL(rocshmem::verify_results_kernel_char, grid, block, 0, stream, r_buf,
                     check_bytes, check_bytes, 1, 1, 0, 1, verification_error);
  CHECK_HIP(hipStreamSynchronize(stream));

  if (*verification_error) {
    fprintf(stderr, "FAIL: r_buf data mismatch (expected 'a') at size=%zu rank=%d\n", size,
            args.myid);
    rocshmem_global_exit(1);
  }
}
