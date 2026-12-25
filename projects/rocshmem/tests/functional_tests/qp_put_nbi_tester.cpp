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

#include "qp_put_nbi_tester.hpp"

#include <rocshmem/rocshmem.hpp>
#include "gda/context_gda_device.hpp"
#include "gda/queue_pair_provider.hpp"
#include "verify_results_kernels.hpp"

using namespace rocshmem;

/******************************************************************************
 * DEVICE TEST KERNEL
 *
 * One-way non-blocking put using QP internals directly.  Pipelines multiple
 * put_nbi calls and quiets only at batch boundaries.  With poll set,
 * each quiet spins on the non-blocking poll_cq_once() instead, first
 * on a target taken mid-batch and then on everything posted.
 *****************************************************************************/
static __device__ void QpPutNbiQuiet(QueuePair& qp, PostGroup<WFCollectivity::Fanout> post_group,
                                     bool poll) {
  if (!poll) {
    qp.quiet(post_group);
    return;
  }
  uint64_t target = qp.cq_target();
  while (!qp.poll_cq_once(target)) {
  }
}

__global__ void QpPutNbiTest(int loop, int skip, long long int* start_time, long long int* end_time,
                             char* source, char* dest, size_t size, int batch,
                             ShmemContextType ctx_type, bool poll) {
  __shared__ rocshmem_ctx_t ctx;
  rocshmem_wg_ctx_create(ctx_type, &ctx);

  if (threadIdx.x == 0) {
    GDAContext* gda_ctx = reinterpret_cast<GDAContext*>(ctx.ctx_opaque);
    int pe              = rocshmem_ctx_my_pe(ctx);
    int target          = 1 - pe;

    QueuePair& qp = gda_ctx->qps[target];
    // Only thread 0 of each block is active, so it owns the QP: Fanout
    PostGroup<WFCollectivity::Fanout> post_group{target};

    int wg_id      = hipBlockIdx_x;
    int start_slot = (batch - (skip % batch)) % batch;

    // Drain all setup loads from HBM before entering the timed loop.
#if defined(__GFX9__) || defined(__GFX10__) || defined(__GFX11__)
    __builtin_amdgcn_s_waitcnt(0);
#else
    asm volatile("s_wait_loadcnt 0x0\n s_wait_storecnt 0x0" ::: "memory");
#endif

    uint64_t mid_target = 0;

    for (int i = 0; i < loop + skip; i++) {
      int slot = (start_slot + i) % batch;

      if (slot == 0) {
        // Poll the older target while the WQEs posted after it may still be in flight
        if (poll && mid_target != 0) {
          while (!qp.poll_cq_once(mid_target)) {
          }
        }
        QpPutNbiQuiet(qp, post_group, poll);
        if (i == skip) {
          start_time[wg_id] = wall_clock64();
        }
      }

      qp.put_nbi(&dest[slot * size], source, size, post_group);
      if (poll && slot == batch / 2) {
        mid_target = qp.cq_target();
      }
    }

    QpPutNbiQuiet(qp, post_group, poll);
    end_time[wg_id] = wall_clock64();
  }

  rocshmem_wg_ctx_destroy(&ctx);
}

/******************************************************************************
 * HOST TESTER CLASS METHODS
 *****************************************************************************/
QpPutNbiTester::QpPutNbiTester(TesterArguments args) : Tester(args) {
  if (rocshmem_query_backend_type() != BackendType::GDA_BACKEND) {
    if (args.myid == 0) {
      std::cerr << "QpPutNbi requires GDA backend (ROCSHMEM_BACKEND=gda)\n";
    }
    exit(1);
  }
  s_buf = (char*)alloc_test_buffer(max_msg_size);
  r_buf = (char*)alloc_test_buffer(max_msg_size * batch_size);
}

QpPutNbiTester::~QpPutNbiTester() {
  free_test_buffer(s_buf);
  free_test_buffer(r_buf);
}

void QpPutNbiTester::resetBuffers(size_t size) {
  CHECK_HIP(hipMemset(s_buf, 'a', size));
  CHECK_HIP(hipMemset(r_buf, 0, size * batch_size));
}

void QpPutNbiTester::launchKernel(dim3 gridSize, dim3 blockSize, int loop, size_t size) {
  size_t shared_bytes = 0;

  hipLaunchKernelGGL(QpPutNbiTest, gridSize, blockSize, shared_bytes, stream, loop, args.skip,
                     start_time, end_time, s_buf, r_buf, size, batch_size, _shmem_context,
                     _type == QpPutNbiPollTestType);

  num_msgs       = (loop + args.skip) * gridSize.x;
  num_timed_msgs = loop * gridSize.x;
}

void QpPutNbiTester::verifyResults(size_t size) {
  if (args.myid != 1)
    return;

  size_t check_bytes  = size * batch_size;
  *verification_error = false;
  size_t block        = std::min((size_t)1024, check_bytes);
  size_t grid         = (check_bytes + block - 1) / block;
  hipLaunchKernelGGL(rocshmem::verify_results_kernel_char, grid, block, 0, stream, r_buf,
                     check_bytes, check_bytes, 1, 1, 0, 1, verification_error);
  CHECK_HIP(hipStreamSynchronize(stream));

  if (*verification_error) {
    fprintf(stderr, "FAIL: r_buf data mismatch (expected 'a') at size=%zu\n", size);
    rocshmem_global_exit(1);
  }
}
