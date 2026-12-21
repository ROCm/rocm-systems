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

#ifndef LIBRARY_SRC_GDA_CONTEXT_TMPL_DEVICE_HPP_
#define LIBRARY_SRC_GDA_CONTEXT_TMPL_DEVICE_HPP_

#include "rocshmem/rocshmem_config.h"  // NOLINT(build/include_subdir)
#include "rocshmem/rocshmem.hpp"
#include "constmem.hpp"
#include "log.hpp"
#include "util.hpp"
#include "tile_layout.hpp"
#include "tile_memcpy_device.hpp"
#include "context_gda_device.hpp"
#include "gda_team.hpp"
#include "queue_pair_provider.hpp"
#include "rocshmem_calc.hpp"
#include "backend_gda.hpp"

#include <cassert>
#include <hip/hip_runtime.h>

namespace rocshmem {

/******************************************************************************
 ************************** TEMPLATE SPECIALIZATIONS **************************
 *****************************************************************************/
template <typename T>
__device__ void GDAContext::p(T* dest, T value, int pe) {
  int local_pe{-1};
  char* remote{nullptr};
  if (ipcImpl_.isIpcAvailable(constmem.my_pe, pe, &local_pe) &&
      (remote = ipcImpl_.ipcPeerPtr(dest, local_pe)) != nullptr) {
    ipcImpl_.ipcCopy<MemcpyKind::Put>(remote, reinterpret_cast<void*>(&value), sizeof(T), local_pe);
    return;
  }
  putmem_nbi(dest, &value, sizeof(T), pe);
}

template <typename T>
__device__ void GDAContext::put(T* dest, const T* source, size_t nelems, int pe) {
  putmem(dest, source, nelems * sizeof(T), pe);
}

template <typename T>
__device__ void GDAContext::put_nbi(T* dest, const T* source, size_t nelems, int pe) {
  putmem_nbi(dest, source, sizeof(T) * nelems, pe);
}

template <typename T>
__device__ T GDAContext::g(const T* source, int pe) {
  T ret{};
  int local_pe{-1};
  char* remote{nullptr};
  if (ipcImpl_.isIpcAvailable(constmem.my_pe, pe, &local_pe) &&
      (remote = ipcImpl_.ipcPeerPtr(source, local_pe)) != nullptr) {
    ipcImpl_.ipcCopy<MemcpyKind::Get>(&ret, remote, sizeof(T), local_pe);
    return ret;
  }
  LOGD_ERROR_ABORT("gda::g not implemented");
  // TODO the following is incorrect because ret is not ibv registered memory
  // getmem(&ret, source, sizeof(T), pe);
  return ret;
}

template <typename T>
__device__ void GDAContext::get(T* dest, const T* source, size_t nelems, int pe) {
  getmem(dest, source, sizeof(T) * nelems, pe);
}

template <typename T>
__device__ void GDAContext::get_nbi(T* dest, const T* source, size_t nelems, int pe) {
  getmem_nbi(dest, source, sizeof(T) * nelems, pe);
}

// Atomics
template <typename T>
__device__ void GDAContext::amo_add(void* dst, T value, int pe) {
  if constexpr (sizeof(T) != 8) {
    LOGD_ERROR_ABORT("gda::amo_add not implemented for non-64bit types");
  }  // TODO:support for non-uint64t
  auto [post_group, qp_index] = select_qp<WFCollectivity::Thread>(pe);
  qps[qp_index].atomic_add(dst, value, post_group);
}

template <typename T>
__device__ void GDAContext::amo_set(void* dst, T value, int pe) {
  amo_swap(dst, value, pe);
}

template <typename T>
__device__ T GDAContext::amo_swap(void* dst, T value, int pe) {
  if constexpr (sizeof(T) != 8) {
    LOGD_ERROR_ABORT("gda::amo_set not implemented for non-64bit types");
  }  // TODO:support for non-uint64t
  auto [post_group, qp_index] = select_qp<WFCollectivity::Thread>(pe);
  /**
   * Guess that the remote memory is zero by setting condition to zero.
   * The compare-and-swap loop will execute at least twice if wrong.
   * It may run additional times if contention on memory location.
   */
  T prior   = 0;
  T ret_val = qps[qp_index].atomic_compare_swap(dst, prior, value, post_group);
  while (ret_val != prior) {
    prior   = ret_val;
    ret_val = qps[qp_index].atomic_compare_swap(dst, prior, value, post_group.reconverge());
  }
  return ret_val;
}

template <typename T>
__device__ T GDAContext::amo_fetch_and(void* dst, T value, int pe) {
  if constexpr (sizeof(T) != 8) {
    LOGD_ERROR_ABORT("gda::amo_fetch_and not implemented for non-64bit types");
  }  // TODO:support for non-uint64t
  auto [post_group, qp_index] = select_qp<WFCollectivity::Thread>(pe);
  T prior                     = 0;
  T ret_val = qps[qp_index].atomic_compare_swap(dst, prior, prior & value, post_group);
  while (ret_val != prior) {
    prior   = ret_val;
    ret_val = qps[qp_index].atomic_compare_swap(dst, prior, prior & value, post_group.reconverge());
  }
  return ret_val;
}

template <typename T>
__device__ void GDAContext::amo_and(void* dst, T value, int pe) {
  amo_fetch_and(dst, value, pe);
}

template <typename T>
__device__ T GDAContext::amo_fetch_or(void* dst, T value, int pe) {
  if constexpr (sizeof(T) != 8) {
    LOGD_ERROR_ABORT("gda::amo_fetch_or not implemented for non-64bit types");
  }  // TODO:support for non-uint64t
  auto [post_group, qp_index] = select_qp<WFCollectivity::Thread>(pe);
  T prior                     = 0;
  T ret_val = qps[qp_index].atomic_compare_swap(dst, prior, prior | value, post_group);
  while (ret_val != prior) {
    prior   = ret_val;
    ret_val = qps[qp_index].atomic_compare_swap(dst, prior, prior | value, post_group.reconverge());
  }
  return ret_val;
}

template <typename T>
__device__ void GDAContext::amo_or(void* dst, T value, int pe) {
  amo_fetch_or(dst, value, pe);
}

template <typename T>
__device__ T GDAContext::amo_fetch_xor(void* dst, T value, int pe) {
  if constexpr (sizeof(T) != 8) {
    LOGD_ERROR_ABORT("gda::amo_fetch_xor not implemented for non-64bit types");
  }  // TODO:support for non-uint64t
  auto [post_group, qp_index] = select_qp<WFCollectivity::Thread>(pe);
  T prior                     = 0;
  T ret_val = qps[qp_index].atomic_compare_swap(dst, prior, prior ^ value, post_group);
  while (ret_val != prior) {
    prior   = ret_val;
    ret_val = qps[qp_index].atomic_compare_swap(dst, prior, prior ^ value, post_group.reconverge());
  }
  return ret_val;
}

template <typename T>
__device__ void GDAContext::amo_xor(void* dst, T value, int pe) {
  amo_fetch_xor(dst, value, pe);
}

template <typename T>
__device__ void GDAContext::amo_cas(void* dst, T value, T cond, int pe) {
  if constexpr (sizeof(T) != 8) {
    LOGD_ERROR_ABORT("gda::amo_cas not implemented for non-64bit types");
  }  // TODO:support for non-uint64t
  auto [post_group, qp_index] = select_qp<WFCollectivity::Thread>(pe);
  qps[qp_index].atomic_compare_swap_nofetch(dst, cond, value, post_group);
}

template <typename T>
__device__ T GDAContext::amo_fetch_add(void* dst, T value, int pe) {
  if constexpr (sizeof(T) != 8) {
    LOGD_ERROR_ABORT("gda::amo_fadd not implemented for non-64bit types");
  }  // TODO:support for non-uint64t
  auto [post_group, qp_index] = select_qp<WFCollectivity::Thread>(pe);
  return qps[qp_index].atomic_fetch_add(dst, value, post_group);
}

template <typename T>
__device__ T GDAContext::amo_fetch_cas(void* dst, T value, T cond, int pe) {
  if constexpr (sizeof(T) != 8) {
    LOGD_ERROR_ABORT("gda::amo_fcas not implemented for non-64bit types");
  }  // TODO:support for non-uint64t
  auto [post_group, qp_index] = select_qp<WFCollectivity::Thread>(pe);
  return qps[qp_index].atomic_compare_swap(dst, cond, value, post_group);
}

// Collectives TODO: loosely adapted from IPC, needs review
template <typename T, ROCSHMEM_OP Op>
__device__ void gda_compute_reduce(T* src, T* dst, int size, int wg_id, int wg_size) {
  for (int i = wg_id; i < size; i += wg_size) {
    OpWrap<Op>::Calc(src, dst, i);
  }
  __syncthreads();
}

template <typename T, ROCSHMEM_OP Op>
__device__ void GDAContext::internal_direct_allreduce_wg(
    T* dst, const T* src, int nelems, GDATeam* team_obj) {  // NOLINT(runtime/int)

  // Uniform by API contract; reloading them through team_obj would make them
  // divergent again for the compiler (see wave_uniform).
  nelems       = wave_uniform(nelems);
  int stride   = wave_uniform(team_obj->tinfo_wrt_world->stride);
  int PE_start = wave_uniform(team_obj->tinfo_wrt_world->pe_start);
  int PE_size  = wave_uniform(team_obj->tinfo_wrt_world->size);
  long* pSync  = wave_uniform(team_obj->reduce_pSync);
  T* pWrk      = wave_uniform(reinterpret_cast<T*>(team_obj->pWrk));

  int finish = PE_start + stride * PE_size;
  int pe     = constmem.my_pe;

  int wg_id        = get_flat_block_id();
  int wg_size      = get_flat_block_size();
  int64_t flag_val = 1;
  static_assert(QueuePair::can_inline<QueuePair::OpCode::RDMA_WRITE>(sizeof(flag_val)),
                "internal_direct_allreduce_wg flag value must be posted inline");

  for (int i = wg_id; i < nelems; i += wg_size) {
    dst[i] = src[i];
  }
  __syncthreads();

  for (int i = PE_start; i < finish; i += stride) {
    if (i != pe) {
      internal_putmem_wg(&pWrk[pe * nelems], reinterpret_cast<const void*>(src), nelems * sizeof(T),
                         i, i);

      if (is_scope_leader<APIScope::Workgroup>()) {
        fence();
        internal_putmem(&pSync[pe], &flag_val, sizeof(*pSync), i, i,
                        PostGroup<WFCollectivity::Fanout>{i});
      }
    }
  }
  threadfence_system();
  __syncthreads();

  // Do the compute and pSync reset in parallel.
  for (int i = PE_start; i < finish; i += stride) {
    if (i != pe) {
      // Wait for leader thread to see that the buffer is ready.
      if (is_scope_leader<APIScope::Workgroup>()) {
        wait_until(&pSync[i], ROCSHMEM_CMP_EQ, flag_val);
      }
      __syncthreads();

      T* ptr = &pWrk[i * nelems];
      gda_compute_reduce<T, Op>(ptr, dst, nelems, wg_id, wg_size);
      threadfence_system();
    }
  }

  __syncthreads();

  for (int i = wg_id; i < constmem.num_pes; i += wg_size) {
    pSync[i] = ROCSHMEM_SYNC_VALUE;
  }
  threadfence_system();
  __syncthreads();
}

template <typename T, ROCSHMEM_OP Op>
__device__ void GDAContext::internal_direct_allreduce_wave(
    T* dst, const T* src, int nelems, GDATeam* team_obj) {  // NOLINT(runtime/int)

  // Uniform by API contract; reloading them through team_obj would make them
  // divergent again for the compiler (see wave_uniform).
  nelems       = wave_uniform(nelems);
  int stride   = wave_uniform(team_obj->tinfo_wrt_world->stride);
  int PE_start = wave_uniform(team_obj->tinfo_wrt_world->pe_start);
  int PE_size  = wave_uniform(team_obj->tinfo_wrt_world->size);
  long* pSync  = wave_uniform(team_obj->reduce_pSync);
  T* pWrk      = wave_uniform(reinterpret_cast<T*>(team_obj->pWrk));

  int finish       = PE_start + stride * PE_size;
  int pe           = constmem.my_pe;
  int wf_tid       = get_flat_block_id() % WF_SIZE;
  int64_t flag_val = 1;
  static_assert(QueuePair::can_inline<QueuePair::OpCode::RDMA_WRITE>(sizeof(flag_val)),
                "internal_direct_allreduce_wave flag value must be posted inline");

  // Initialize local dst from src
  for (int i = wf_tid; i < nelems; i += WF_SIZE) {
    dst[i] = src[i];
  }

  // Put src to pWrk on all other PEs and signal via pSync
  for (int i = PE_start; i < finish; i += stride) {
    if (i != pe) {
      internal_putmem_nbi_wave(&pWrk[pe * nelems], reinterpret_cast<const void*>(src),
                               nelems * sizeof(T), i, i);
      if (is_scope_leader<APIScope::Wavefront>()) {
        PostGroup<WFCollectivity::Fanout> post_group{i};
        qps[i].quiet(post_group);
        internal_putmem(&pSync[pe], &flag_val, sizeof(*pSync), i, i, post_group);
      }
    }
  }

  // Reduce contributions from all other PEs into dst
  for (int i = PE_start; i < finish; i += stride) {
    if (i != pe) {
      if (is_scope_leader<APIScope::Wavefront>()) {
        wait_until(&pSync[i], ROCSHMEM_CMP_EQ, flag_val);
      }
      T* ptr = &pWrk[i * nelems];
      for (int j = wf_tid; j < nelems; j += WF_SIZE) {
        OpWrap<Op>::Calc(ptr, dst, j);
      }
    }
  }

  // Reset pSync entries
  if (is_scope_leader<APIScope::Wavefront>()) {
    for (int i = 0; i < constmem.num_pes; i++) {
      pSync[i] = ROCSHMEM_SYNC_VALUE;
    }
    __threadfence_system();
  }
}

template <typename T, ROCSHMEM_OP Op>
__device__ int GDAContext::reduce_wave(rocshmem_team_t team, T* dest, const T* source,
                                       int nreduce) {
  GDATeam* team_obj = reinterpret_cast<GDATeam*>(team);

  // nreduce and the team size are uniform by API contract. Same fix as
  // IPCContext::reduce_wg: makes the path selection below scalar branches
  // instead of exec-mask regions.
  nreduce     = wave_uniform(nreduce);
  int PE_size = wave_uniform(team_obj->tinfo_wrt_world->size);

  size_t direct_pWrk    = PE_size * nreduce;
  size_t direct_pSync   = PE_size;
  size_t provided_pWrk  = max(nreduce / 2 + 1, ROCSHMEM_REDUCE_MIN_WRKDATA_SIZE);
  size_t provided_pSync = ROCSHMEM_REDUCE_SYNC_SIZE;

  size_t ring_pSync = 2 * PE_size;

  if (provided_pWrk >= direct_pWrk && provided_pSync >= direct_pSync) {
    internal_direct_allreduce_wave<T, Op>(dest, source, nreduce, team_obj);
  } else {
    if (ring_pSync <= ROCSHMEM_REDUCE_SYNC_SIZE) {
      size_t ring_pWrk = ROCSHMEM_REDUCE_MIN_WRKDATA_SIZE;
      int chunk_size   = ring_pWrk / PE_size;
      int seg_size     = chunk_size * PE_size;

      int n_seg    = nreduce / seg_size;
      int n_seg_up = (nreduce - 1) / seg_size + 1;

      if (n_seg > 0) {
        internal_ring_allreduce_wave<T, Op>(dest, source, nreduce, team_obj, n_seg, seg_size,
                                            chunk_size);
      }
      if (n_seg_up > n_seg) {
        T* p_dst       = (dest + (n_seg * seg_size));
        const T* p_src = (source + (n_seg * seg_size));
        int p_count    = nreduce - (n_seg * seg_size);
        int p_chunk    = p_count / PE_size;

        if (p_chunk > 0) {
          internal_ring_allreduce_wave<T, Op>(p_dst, p_src, (p_chunk * PE_size), team_obj, 1,
                                              (p_chunk * PE_size), p_chunk);
        }

        if ((p_chunk * PE_size) < p_count) {
          p_count -= (p_chunk * PE_size);
          p_dst += (p_chunk * PE_size);
          const T* p_src2 = p_src + (p_chunk * PE_size);
          internal_direct_allreduce_wave<T, Op>(p_dst, p_src2, p_count, team_obj);
        }
      }
    } else {
      LOGD_WARN("Unsupported reduction size for GDA wave backend.");
      return ROCSHMEM_ERROR;
    }
  }
  barrier_wave(team);
  return ROCSHMEM_SUCCESS;
}

/*
 * Visual representation of the ring_allreduce algorithm below
 * assuming 4 PEs and a single segment.
 *
 *         Initial state
 *  PE#     0              1             2              3
 *        [00]           [10]          [20]           [30]
 *        [01]           [11]          [21]           [31]
 *        [02]           [12]          [22]           [32]
 *        [03]           [13]          [23]           [33]
 *
 * Loop 1:
 *        iter 0
 *  PE#     0              1             2              3
 *        [00+30]        [10]          [20]           [30]
 *        [01]           [01+11]       [21]           [31]
 *        [02]           [12]          [12+22]        [32]
 *        [03]           [13]          [23]           [23+33]
 *
 *        iter 1
 *  PE#     0              1             2              3
 *        [00+30]        [00+10+30]    [20]           [30]
 *        [01]           [01+11]       [01+11+21]     [31]
 *        [02]           [12]          [12+22]        [12+22+32]
 *        [03+23+33]     [13]          [23]           [23+33]
 *
 *        iter 2
 *  PE#     0              1             2              3
 *        [00+30]        [00+10+30]    [00+10+20+30]  [30]
 *        [01]           [01+11]       [01+11+21]     [01+11+21+31]
 *        [02+12+22+32]  [12]          [12+22]        [12+22+32]
 *        [03+23+33]     [03+13+23+33] [23]           [23+33]
 *
 * Loop 2:
 *
 *       iter 3
 *  PE#     0              1             2              3
 *        [00+30]        [00+10+30]    [00+10+20+30]  [00+10+20+30]
 *        [01+11+21+31]  [01+11]       [01+11+21]     [01+11+21+31]
 *        [02+12+22+32]  [02+12+22+32] [12+22]        [12+22+32]
 *        [03+23+33]     [03+13+23+33] [03+13+23+33]  [23+33]
 *
 *       iter 4
 *  PE#     0              1             2              3
 *        [00+10+20+30]  [00+10+30]    [00+10+20+30]  [00+10+20+30]
 *        [01+11+21+31]  [01+11+21+31] [01+11+21]     [01+11+21+31]
 *        [02+12+22+32]  [02+12+22+32] [02+12+22+32]  [12+22+32]
 *        [03+23+33]     [03+13+23+33] [03+13+23+33]  [03+13+23+33]
 *
 *        iter 5
 *  PE#     0              1             2              3
 *        [00+10+20+30]  [00+10+20+30] [00+10+20+30]  [00+10+20+30]
 *        [01+11+21+31]  [01+11+21+31] [01+11+21+31]  [01+11+21+31]
 *        [02+12+22+32]  [02+12+22+32] [02+12+22+32]  [02+12+22+32]
 *        [03+13+23+33]  [03+13+23+33] [03+13+23+33]  [03+13+23+33]
 */
template <typename T, ROCSHMEM_OP Op>
__device__ void GDAContext::internal_ring_allreduce_wg(T* dst, const T* src, int nelems,
                                                       GDATeam* team_obj,  // NOLINT(runtime/int)
                                                       int n_seg, int seg_size, int chunk_size) {
  // Uniform by API contract; see internal_direct_allreduce_wg.
  nelems            = wave_uniform(nelems);
  n_seg             = wave_uniform(n_seg);
  seg_size          = wave_uniform(seg_size);
  chunk_size        = wave_uniform(chunk_size);
  int PE_size       = wave_uniform(team_obj->tinfo_wrt_world->size);
  long* pSync       = wave_uniform(team_obj->reduce_pSync);
  T* pWrk           = wave_uniform(reinterpret_cast<T*>(team_obj->pWrk));
  int my_pe_in_team = wave_uniform(team_obj->my_pe);

  int off_seg, off_send, off_recv;
  // convert send_pe so it is relative to team world
  int send_pe = wave_uniform(team_obj->get_pe_in_world((my_pe_in_team + 1) % PE_size));
  long wait_val;  // NOLINT(runtime/int)
  static_assert(QueuePair::can_inline<QueuePair::OpCode::RDMA_WRITE>(sizeof(wait_val)),
                "internal_ring_allreduce_wg wait value must be posted inline");

  int wg_size = get_flat_block_size();
  int wg_id   = get_flat_block_id();

  for (int i = wg_id; i < nelems; i += wg_size) {
    dst[i] = src[i];
  }
  __syncthreads();

  for (int seg = 0; seg < n_seg; seg++) {
    off_seg = seg * seg_size;
    // Loop 2 in the algorithm above
    for (int iter = 0; iter < PE_size - 1; iter++) {
      off_send = (((my_pe_in_team + 1 - iter + 2 * PE_size) % PE_size) * chunk_size);
      off_recv = (((my_pe_in_team - iter + 2 * PE_size) % PE_size) * chunk_size);

      internal_putmem_wg(reinterpret_cast<void*>(&pWrk[off_send]),
                         reinterpret_cast<void*>(&dst[off_send + off_seg]), chunk_size * sizeof(T),
                         send_pe, send_pe);
      fence();
      if (is_scope_leader<APIScope::Workgroup>()) {
        PostGroup<WFCollectivity::Fanout> post_group{send_pe};
        wait_val = seg + 100;
        internal_putmem(&pSync[iter], &wait_val, sizeof(*pSync), send_pe, send_pe, post_group);
#if defined(__gfx90a__)
        __threadfence_system();
#endif /* __gfx90a__ */
        wait_until(&pSync[iter], ROCSHMEM_CMP_EQ, wait_val);
      }
      fence();
      __syncthreads();
      gda_compute_reduce<T, Op>(&pWrk[off_recv], &dst[off_seg + off_recv], chunk_size, wg_id,
                                wg_size);
    }

    // Loop 2 in the example above
    for (int iter = PE_size - 1; iter < 2 * PE_size - 2; iter++) {
      off_send = (((my_pe_in_team + 1 - iter + 2 * PE_size) % PE_size) * chunk_size);
      internal_putmem_nbi_wg(reinterpret_cast<void*>(&dst[off_send + off_seg]),
                             reinterpret_cast<void*>(&dst[off_send + off_seg]),
                             chunk_size * sizeof(T), send_pe, send_pe);
      fence();
      if (is_scope_leader<APIScope::Workgroup>()) {
        PostGroup<WFCollectivity::Fanout> post_group{send_pe};
        wait_val = seg + 10;
        internal_putmem(&pSync[iter], &wait_val, sizeof(*pSync), send_pe, send_pe, post_group);
#if defined(__gfx90a__)
        __threadfence_system();
#endif /* __gfx90a__ */
        wait_until(&pSync[iter], ROCSHMEM_CMP_EQ, wait_val);
      }
      fence();
      __syncthreads();
    }
  }
  __syncthreads();

  for (int i = wg_id; i < 2 * constmem.num_pes - 2; i += wg_size) {
    pSync[i] = ROCSHMEM_SYNC_VALUE;
  }
  __syncthreads();
}

template <typename T, ROCSHMEM_OP Op>
__device__ void GDAContext::internal_ring_allreduce_wave(T* dst, const T* src, int nelems,
                                                         GDATeam* team_obj,  // NOLINT(runtime/int)
                                                         int n_seg, int seg_size, int chunk_size) {
  // Uniform by API contract; see internal_direct_allreduce_wg.
  nelems            = wave_uniform(nelems);
  n_seg             = wave_uniform(n_seg);
  seg_size          = wave_uniform(seg_size);
  chunk_size        = wave_uniform(chunk_size);
  int PE_size       = wave_uniform(team_obj->tinfo_wrt_world->size);
  long* pSync       = wave_uniform(team_obj->reduce_pSync);
  T* pWrk           = wave_uniform(reinterpret_cast<T*>(team_obj->pWrk));
  int my_pe_in_team = wave_uniform(team_obj->my_pe);

  int off_seg, off_send, off_recv;
  // convert send_pe so it is relative to team world
  int send_pe = wave_uniform(team_obj->get_pe_in_world((my_pe_in_team + 1) % PE_size));
  long wait_val;  // NOLINT(runtime/int)
  static_assert(QueuePair::can_inline<QueuePair::OpCode::RDMA_WRITE>(sizeof(wait_val)),
                "internal_ring_allreduce_wave wait value must be posted inline");

  int wf_tid = get_flat_block_id() % WF_SIZE;

  for (int i = wf_tid; i < nelems; i += WF_SIZE) {
    dst[i] = src[i];
  }

  for (int seg = 0; seg < n_seg; seg++) {
    off_seg = seg * seg_size;
    // Loop 1: reduce-scatter
    for (int iter = 0; iter < PE_size - 1; iter++) {
      off_send = (((my_pe_in_team + 1 - iter + 2 * PE_size) % PE_size) * chunk_size);
      off_recv = (((my_pe_in_team - iter + 2 * PE_size) % PE_size) * chunk_size);

      internal_putmem_wave(reinterpret_cast<void*>(&pWrk[off_send]),
                           reinterpret_cast<void*>(&dst[off_send + off_seg]),
                           chunk_size * sizeof(T), send_pe, send_pe);
      fence();
      if (is_scope_leader<APIScope::Wavefront>()) {
        PostGroup<WFCollectivity::Fanout> post_group{send_pe};
        qps[send_pe].quiet(post_group);
        wait_val = seg + 100;
        internal_putmem(&pSync[iter], &wait_val, sizeof(*pSync), send_pe, send_pe, post_group);
#if defined(__gfx90a__)
        __threadfence_system();
#endif /* __gfx90a__ */
        wait_until(&pSync[iter], ROCSHMEM_CMP_EQ, wait_val);
      }
      fence();
      for (int j = wf_tid; j < chunk_size; j += WF_SIZE) {
        OpWrap<Op>::Calc(&pWrk[off_recv], &dst[off_seg + off_recv], j);
      }
    }

    // Loop 2: all-gather
    for (int iter = PE_size - 1; iter < 2 * PE_size - 2; iter++) {
      off_send = (((my_pe_in_team + 1 - iter + 2 * PE_size) % PE_size) * chunk_size);
      internal_putmem_nbi_wave(reinterpret_cast<void*>(&dst[off_send + off_seg]),
                               reinterpret_cast<void*>(&dst[off_send + off_seg]),
                               chunk_size * sizeof(T), send_pe, send_pe);
      fence();
      if (is_scope_leader<APIScope::Wavefront>()) {
        PostGroup<WFCollectivity::Fanout> post_group{send_pe};
        qps[send_pe].quiet(post_group);
        wait_val = seg + 10;
        internal_putmem(&pSync[iter], &wait_val, sizeof(*pSync), send_pe, send_pe, post_group);
#if defined(__gfx90a__)
        __threadfence_system();
#endif /* __gfx90a__ */
        wait_until(&pSync[iter], ROCSHMEM_CMP_EQ, wait_val);
      }
    }
  }

  if (is_scope_leader<APIScope::Wavefront>()) {
    for (int i = 0; i < 2 * constmem.num_pes - 2; i++) {
      pSync[i] = ROCSHMEM_SYNC_VALUE;
    }
    __threadfence_system();
  }
}

template <typename T, ROCSHMEM_OP Op>
__device__ int GDAContext::reduce_wg(rocshmem_team_t team, T* dest, const T* source, int nreduce) {
  GDATeam* team_obj = reinterpret_cast<GDATeam*>(team);

  // nreduce and the team size are uniform by API contract. Same fix as
  // IPCContext::reduce_wg: makes the path selection below scalar branches
  // instead of exec-mask regions.
  nreduce     = wave_uniform(nreduce);
  int PE_size = wave_uniform(team_obj->tinfo_wrt_world->size);

  size_t direct_pWrk    = PE_size * nreduce;
  size_t direct_pSync   = PE_size;
  size_t ring_pSync     = 2 * PE_size;
  size_t provided_pWrk  = max(nreduce / 2 + 1, ROCSHMEM_REDUCE_MIN_WRKDATA_SIZE);
  size_t provided_pSync = ROCSHMEM_REDUCE_SYNC_SIZE;

  if (provided_pWrk >= direct_pWrk && provided_pSync >= direct_pSync) {
    internal_direct_allreduce_wg<T, Op>(dest, source, nreduce, team_obj);
  } else {
    if (ring_pSync <= ROCSHMEM_REDUCE_SYNC_SIZE) {
      size_t ring_pWrk = ROCSHMEM_REDUCE_MIN_WRKDATA_SIZE;
      // integer division truncating value
      int chunk_size = ring_pWrk / PE_size;
      int seg_size   = chunk_size * PE_size;

      // integer division truncating value
      int n_seg = nreduce / seg_size;
      // integer division rounding up
      int n_seg_up = (nreduce - 1) / seg_size + 1;

      if (n_seg > 0) {
        internal_ring_allreduce_wg<T, Op>(dest, source, nreduce, team_obj, n_seg, seg_size,
                                          chunk_size);
      }
      if (n_seg_up > n_seg) {
        T* p_dst       = (dest + (n_seg * seg_size));
        const T* p_src = (source + (n_seg * seg_size));
        int p_count    = nreduce - (n_seg * seg_size);
        int p_chunk    = p_count / PE_size;

        if (p_chunk > 0) {
          internal_ring_allreduce_wg<T, Op>(p_dst, p_src, (p_chunk * PE_size), team_obj, 1,
                                            (p_chunk * PE_size), p_chunk);
        }

        if ((p_chunk * PE_size) < p_count) {
          // Final elements need to use direct_allreduce
          p_count -= (p_chunk * PE_size);
          p_dst += (p_chunk * PE_size);
          const T* p_src2 = p_src + (p_chunk * PE_size);

          internal_direct_allreduce_wg<T, Op>(p_dst, p_src2, p_count, team_obj);
        }
      }
    } else {
      LOGD_WARN("Unsupported reduction size for GDA backend.");
      return ROCSHMEM_ERROR;
    }
  }
  barrier_wg(team);
  return ROCSHMEM_SUCCESS;
}

/*
 * Reduce-scatter: PE r receives the element-wise reduction of
 * source[r*nreduce .. (r+1)*nreduce - 1] across all PEs into dest[0..nreduce-1].
 *
 * Only workgroup 0 (is_block_zero_in_grid) runs the reduction algorithm;
 * all workgroups participate in the per-chunk barrier_wg so the barrier
 * call counts match.  This prevents concurrent accumulation races when
 * multiple workgroups share the same team pSync/pWrk/dest buffers.
 */
template <typename T, ROCSHMEM_OP Op>
__device__ int GDAContext::reduce_scatter_wg(rocshmem_team_t team, T* dest, const T* source,
                                             int nreduce) {
  GDATeam* team_obj = reinterpret_cast<GDATeam*>(team);

  // Uniform by API contract; makes the chunk loop (which contains barriers)
  // a scalar loop. See wave_uniform.
  nreduce       = wave_uniform(nreduce);
  int PE_size   = wave_uniform(team_obj->tinfo_wrt_world->size);
  int PE_start  = wave_uniform(team_obj->tinfo_wrt_world->pe_start);
  int stride    = wave_uniform(team_obj->tinfo_wrt_world->stride);
  int me        = wave_uniform(my_pe);
  int team_rank = (me - PE_start) / stride;

  long* pSync = wave_uniform(team_obj->reduce_pSync);
  T* pWrk     = wave_uniform(reinterpret_cast<T*>(team_obj->pWrk));

  int finish  = PE_start + stride * PE_size;
  int wg_id   = get_flat_block_id();
  int wg_size = get_flat_block_size();

  int pWrk_elems   = (int)(ROCSHMEM_REDUCE_MIN_WRKDATA_SIZE * sizeof(double) / sizeof(T));
  int chunk_size   = max(1, pWrk_elems / PE_size);
  int n_chunks     = (nreduce + chunk_size - 1) / chunk_size;
  int64_t flag_val = 1;
  static_assert(QueuePair::can_inline<QueuePair::OpCode::RDMA_WRITE>(sizeof(flag_val)),
                "reduce_scatter_wg flag value must be posted inline");

  for (int c = 0; c < n_chunks; c++) {
    if (is_block_zero_in_grid()) {
      int offset = c * chunk_size;
      int count  = min(chunk_size, nreduce - offset);

      // Seed dest[offset..offset+count) from my own contribution.
      for (int j = wg_id; j < count; j += wg_size) {
        dest[offset + j] = source[team_rank * nreduce + offset + j];
      }
      __syncthreads();

      // Send my contribution for each remote PE's output block, then signal.
      for (int i = PE_start; i < finish; i += stride) {
        if (i != me) {
          int remote_rank = (i - PE_start) / stride;
          internal_putmem_wg(&pWrk[team_rank * chunk_size],
                             reinterpret_cast<const void*>(source + remote_rank * nreduce + offset),
                             count * sizeof(T), i, i);
          if (is_scope_leader<APIScope::Workgroup>()) {
            fence();
            internal_putmem(&pSync[team_rank], &flag_val, sizeof(*pSync), i, i,
                            PostGroup<WFCollectivity::Fanout>{i});
          }
        }
      }
      threadfence_system();
      __syncthreads();

      // Wait for each remote PE s, then accumulate into dest.
      for (int i = PE_start; i < finish; i += stride) {
        if (i != me) {
          int remote_rank = (i - PE_start) / stride;
          if (is_scope_leader<APIScope::Workgroup>()) {
            wait_until(&pSync[remote_rank], ROCSHMEM_CMP_EQ, flag_val);
          }
          __syncthreads();
          gda_compute_reduce<T, Op>(&pWrk[remote_rank * chunk_size], dest + offset, count, wg_id,
                                    wg_size);
          threadfence_system();
        }
      }
      __syncthreads();

      // Reset pSync before reuse.
      for (int j = wg_id; j < PE_size; j += wg_size) {
        pSync[j] = ROCSHMEM_SYNC_VALUE;
      }
      threadfence_system();
      __syncthreads();
      // Sync with workgroup 0 of other PEs
      barrier_wg(team);
    }
  }

  return ROCSHMEM_SUCCESS;
}

template <typename T, ROCSHMEM_OP Op>
__device__ int GDAContext::reduce_scatter_wave(rocshmem_team_t team, T* dest, const T* source,
                                               int nreduce) {
  GDATeam* team_obj = reinterpret_cast<GDATeam*>(team);

  // Uniform by API contract; makes the chunk loop (which contains barriers)
  // a scalar loop. See wave_uniform.
  nreduce       = wave_uniform(nreduce);
  int PE_size   = wave_uniform(team_obj->tinfo_wrt_world->size);
  int PE_start  = wave_uniform(team_obj->tinfo_wrt_world->pe_start);
  int stride    = wave_uniform(team_obj->tinfo_wrt_world->stride);
  int me        = wave_uniform(my_pe);
  int team_rank = (me - PE_start) / stride;

  long* pSync = wave_uniform(team_obj->reduce_pSync);
  T* pWrk     = wave_uniform(reinterpret_cast<T*>(team_obj->pWrk));

  int finish   = PE_start + stride * PE_size;
  int wave_tid = get_flat_block_id() % WF_SIZE;

  int pWrk_elems   = (int)(ROCSHMEM_REDUCE_MIN_WRKDATA_SIZE * sizeof(double) / sizeof(T));
  int chunk_size   = max(1, pWrk_elems / PE_size);
  int n_chunks     = (nreduce + chunk_size - 1) / chunk_size;
  int64_t flag_val = 1;
  static_assert(QueuePair::can_inline<QueuePair::OpCode::RDMA_WRITE>(sizeof(flag_val)),
                "reduce_scatter_wave flag value must be posted inline");

  for (int c = 0; c < n_chunks; c++) {
    int offset = c * chunk_size;
    int count  = min(chunk_size, nreduce - offset);

    // Seed dest[offset..offset+count) from my own contribution.
    for (int j = wave_tid; j < count; j += WF_SIZE) {
      dest[offset + j] = source[team_rank * nreduce + offset + j];
    }
    __builtin_amdgcn_wave_barrier();

    // Send my contribution for each remote PE's output block, then signal.
    for (int i = PE_start; i < finish; i += stride) {
      if (i != me) {
        int remote_rank = (i - PE_start) / stride;
        internal_putmem_wave(&pWrk[team_rank * chunk_size],
                             reinterpret_cast<const void*>(source + remote_rank * nreduce + offset),
                             count * sizeof(T), i, i);
        if (is_scope_leader<APIScope::Wavefront>()) {
          fence();
          internal_putmem(&pSync[team_rank], &flag_val, sizeof(*pSync), i, i,
                          PostGroup<WFCollectivity::Fanout>{i});
        }
      }
    }
    threadfence_system();
    __builtin_amdgcn_wave_barrier();

    // Wait for each remote PE's signal, then accumulate into dest.
    for (int i = PE_start; i < finish; i += stride) {
      if (i != me) {
        int remote_rank = (i - PE_start) / stride;
        if (is_scope_leader<APIScope::Wavefront>()) {
          wait_until(&pSync[remote_rank], ROCSHMEM_CMP_EQ, flag_val);
        }
        T* src_chunk = &pWrk[remote_rank * chunk_size];
        T* dst_chunk = dest + offset;
        for (int j = wave_tid; j < count; j += WF_SIZE) {
          OpWrap<Op>::Calc(src_chunk, dst_chunk, j);
        }
        threadfence_system();
      }
    }
    __builtin_amdgcn_wave_barrier();

    // Reset pSync before reuse.
    for (int j = wave_tid; j < PE_size; j += WF_SIZE) {
      pSync[j] = ROCSHMEM_SYNC_VALUE;
    }
    threadfence_system();
    // Quiet all QPs used this chunk, then sync with wave 0 of other PEs.
    if (is_scope_leader<APIScope::Wavefront>()) {
      for (int i = PE_start; i < finish; i += stride) {
        if (i != me) {
          qps[i].quiet(PostGroup<WFCollectivity::Fanout>{i});
        }
      }
      sync(team);
    }
  }

  return ROCSHMEM_SUCCESS;
}

template <typename T>
__device__ int GDAContext::broadcast_wave(rocshmem_team_t team, T* dest, const T* source,
                                          int nelems, int PE_root) {
  if (dest == nullptr || source == nullptr || team == ROCSHMEM_TEAM_INVALID)
    return ROCSHMEM_ERROR;

  internal_broadcastmem_wave(team, dest, source, nelems * sizeof(T), PE_root);
  return ROCSHMEM_SUCCESS;
}

template <typename T>
__device__ void GDAContext::broadcast_wg(rocshmem_team_t team, T* dst, const T* src, int nelems,
                                         int pe_root) {
  internal_broadcastmem_wg(team, dst, src, nelems * sizeof(T), pe_root);
}

template <typename T>
__device__ void GDAContext::alltoall_wg(rocshmem_team_t team, T* dst, const T* src, int nelems) {
  alltoallmem_linear_thread_puts_wg(team, dst, src, nelems * sizeof(T));
}

template <typename T>
__device__ void GDAContext::alltoallv(rocshmem_team_t team, T* dest, const size_t dest_nelems[],
                                      const size_t dest_displs[], T* source,
                                      const size_t source_nelems[], const size_t source_displs[]) {
  if (constmem.alltoall_wg_algo == gda::ALLTOALLV_WG_ALGO_COPY) {
    alltoallv_copy(team, dest, dest_nelems, dest_displs, source, source_nelems, source_displs);
  } else {
    alltoallv_get(team, dest, dest_nelems, dest_displs, source, source_nelems, source_displs);
  }
}

template <typename T>
__device__ void GDAContext::alltoallv_copy(rocshmem_team_t team, T* dest,
                                           const size_t dest_nelems[], const size_t dest_displs[],
                                           T* source, const size_t source_nelems[],
                                           const size_t source_displs[]) {
  GDATeam* team_obj              = reinterpret_cast<GDATeam*>(team);
  int pe_size                    = team_obj->num_pes;
  long* pSync                    = team_obj->alltoall_pSync;
  int my_pe_in_team              = team_obj->my_pe;
  uint64_t alltoall_pSync_offset = (team_obj->alltoall_sequence_number % 2) * pe_size;
  T* tmp_buf                     = reinterpret_cast<T*>(team_obj->pWrk);
  int tmp_buf_off = (ROCSHMEM_REDUCE_MIN_WRKDATA_SIZE * sizeof(double)) / (pe_size * sizeof(T));

  int tid       = get_flat_block_id();
  int step_size = min(get_flat_block_size(), WF_SIZE);

  // Have each PE put their designated data to the other PEs
  for (int j = tid; j < pe_size; j += step_size) {
    int dest_pe   = team_obj->get_pe_in_world(j);
    size_t nelems = source_nelems[j] * sizeof(T);
    long* amo_dst = &pSync[alltoall_pSync_offset + my_pe_in_team];
    PostGroup<WFCollectivity::Fanout> post_group{dest_pe};

    if (nelems != 0) {
      T* src = &source[source_displs[j]];
      T* dst = &tmp_buf[my_pe_in_team * tmp_buf_off];
      qps[dest_pe].put_nbi(dst, src, nelems, post_group, PostOpt{RingDB<false>});
    }

    qps[dest_pe].atomic_add(amo_dst, 1, post_group);
  }

  // wait until everyone has obtained their designated data
  for (int j = tid; j < pe_size; j += step_size) {
    int dest_pe = team_obj->get_pe_in_world(j);

    long* sync_flags = &pSync[alltoall_pSync_offset + j];
    while (uncached_load(sync_flags) != 1) {
    }

    qps[dest_pe].quiet(PostGroup<WFCollectivity::Fanout>{dest_pe});

    pSync[alltoall_pSync_offset + j] = ROCSHMEM_SYNC_VALUE;
  }

  // Copy out of staging buffer
  __syncthreads();

  for (int j = 0; j < pe_size; j++) {
    size_t nelems = dest_nelems[j] * sizeof(T);

    if (nelems != 0) {
      T* dst = &dest[dest_displs[j]];
      T* src = &tmp_buf[j * tmp_buf_off];
      memcpy_wg<MemcpyKind::Put>(dst, src, nelems);
    }
  }

  __syncthreads();

  if (is_scope_leader<APIScope::Workgroup>()) {
    team_obj->alltoall_sequence_number++;
  }
}

template <typename T>
__device__ void GDAContext::alltoallv_get(rocshmem_team_t team, T* dest,
                                          [[maybe_unused]] const size_t dest_nelems[],
                                          const size_t dest_displs[], T* source,
                                          [[maybe_unused]] const size_t source_nelems[],
                                          const size_t source_displs[]) {
  GDATeam* team_obj              = reinterpret_cast<GDATeam*>(team);
  int pe_size                    = team_obj->num_pes;
  long* pSync                    = team_obj->alltoall_pSync;
  int my_pe_in_team              = team_obj->my_pe;
  uint64_t a2a_sn                = team_obj->alltoall_sequence_number;
  uint64_t alltoall_pSync_offset = (a2a_sn % 2) * pe_size;
  uint64_t* tmp_buf              = reinterpret_cast<uint64_t*>(team_obj->pWrk);

  static constexpr uint64_t displs_mask = 0x0000'FFFF'FFFF'FFFF;
  static constexpr uint64_t seq_mask    = 0xFFFF;
  static constexpr uint64_t seq_shift   = 48;

  int tid       = get_flat_block_id();
  int step_size = min(get_flat_block_size(), WF_SIZE);

  /* Put Ctrl Message */
  for (int j = tid; j < pe_size; j += step_size) {
    int dest_pe = team_obj->get_pe_in_world(j);
    PostGroup<WFCollectivity::Fanout> post_group{dest_pe};

    /* Pack Ctrl Message * 16 bits seq | 48bit displ */
    uint64_t seq_bits   = (seq_mask & (a2a_sn + 1)) << seq_shift;
    uint64_t displ_bits = (displs_mask & source_displs[j]);
    uint64_t ctrl_msg   = seq_bits | displ_bits;
    static_assert(QueuePair::can_inline<QueuePair::OpCode::RDMA_WRITE>(sizeof(ctrl_msg)),
                  "alltoallv_get control message must be posted inline");

    /* Prepare Ctrl Message */
    uint64_t* ctrl_src = &ctrl_msg;
    uint64_t* ctrl_dst = &tmp_buf[my_pe_in_team];

    qps[dest_pe].put_nbi(ctrl_dst, ctrl_src, sizeof(ctrl_msg), post_group, PostOpt{RingDB<true>});

    /* Wait for Ctrl Message */
    uint64_t ctrl_value;
    uint64_t* vol_ctrl = &tmp_buf[j];

    do {
      ctrl_value = uncached_load(vol_ctrl);
      seq_bits   = (ctrl_value >> seq_shift) & seq_mask;
      displ_bits = ctrl_value & displs_mask;
    } while (seq_bits != ((a2a_sn + 1) & seq_mask));

    /* Get data */
    size_t nelems = dest_nelems[j] * sizeof(T);
    T* src        = &source[displ_bits];
    T* dst        = &dest[dest_displs[j]];

    qps[dest_pe].get_nbi(dst, src, nelems, post_group, PostOpt{RingDB<true>});

    /* Put Completion */
    long* amo_dst = &pSync[alltoall_pSync_offset + my_pe_in_team];
    qps[dest_pe].atomic_add(amo_dst, 1, post_group);

    long* sync_flags = &pSync[alltoall_pSync_offset + j];
    while (uncached_load(sync_flags) != 1) {
    }

    qps[dest_pe].quiet(post_group);

    pSync[alltoall_pSync_offset + j] = ROCSHMEM_SYNC_VALUE;
  }

  if (is_scope_leader<APIScope::Workgroup>()) {
    team_obj->alltoall_sequence_number++;
  }

  __syncthreads();
}

template <typename T>
__device__ void GDAContext::alltoall_linear_wg(rocshmem_team_t team, T* dst, const T* src,
                                               int nelems) {
  GDATeam* team_obj = reinterpret_cast<GDATeam*>(team);

  int pe_start      = team_obj->tinfo_wrt_world->pe_start;
  int pe_size       = team_obj->num_pes;
  int stride        = team_obj->tinfo_wrt_world->stride;
  long* pSync       = team_obj->alltoall_pSync;
  int my_pe_in_team = team_obj->my_pe;

  int wf_id    = get_flat_block_id() / WF_SIZE;
  int wf_count = (int)ceil((double)get_flat_block_size() / (double)WF_SIZE);

  // Have each PE put their designated data to the other PEs
  for (int j = wf_id; j < pe_size; j += wf_count) {
    int dest_pe = team_obj->get_pe_in_world(j);
    internal_putmem_nbi_wave(&dst[my_pe_in_team * nelems], &src[j * nelems], nelems * sizeof(T),
                             dest_pe, dest_pe);
  }

  if (is_scope_leader<APIScope::Wavefront>()) {
    for (int j = wf_id; j < pe_size; j += wf_count) {
      int dest_pe = team_obj->get_pe_in_world(j);
      qps[dest_pe].quiet(PostGroup<WFCollectivity::Fanout>{dest_pe});
    }
  }

  // wait until everyone has obtained their designated data
  internal_sync_wg(constmem.my_pe, pe_start, stride, pe_size, pSync);
}

template <typename T>
__device__ int GDAContext::alltoall_wave(rocshmem_team_t team, T* dest, const T* source,
                                         int nelems) {
  if (dest == nullptr || source == nullptr)
    return ROCSHMEM_ERROR;

  alltoallmem_linear_thread_puts_wave(team, dest, source, nelems * sizeof(T));

  return ROCSHMEM_SUCCESS;
}

template <typename T>
__device__ void GDAContext::fcollect_wg(rocshmem_team_t team, T* dst, const T* src, int nelems) {
  fcollectmem_wg(team, dst, src, nelems * sizeof(T));
}

template <typename T>
__device__ int GDAContext::fcollect_wave(rocshmem_team_t team, T* dst, const T* src, int nelems) {
  if (dst == nullptr || src == nullptr || team == ROCSHMEM_TEAM_INVALID)
    return ROCSHMEM_ERROR;
  fcollectmem_wave(team, dst, src, nelems * sizeof(T));

  return ROCSHMEM_SUCCESS;
}

// Block/wave functions
template <typename T>
__device__ void GDAContext::put_wg(T* dest, const T* source, size_t nelems, int pe) {
  putmem_wg(dest, source, nelems * sizeof(T), pe);
}

template <typename T>
__device__ void GDAContext::put_nbi_wg(T* dest, const T* source, size_t nelems, int pe) {
  putmem_nbi_wg(dest, source, nelems * sizeof(T), pe);
}

template <typename T>
__device__ void GDAContext::put_wave(T* dest, const T* source, size_t nelems, int pe) {
  putmem_wave(dest, source, nelems * sizeof(T), pe);
}

template <typename T>
__device__ void GDAContext::put_nbi_wave(T* dest, const T* source, size_t nelems, int pe) {
  putmem_nbi_wave(dest, source, nelems * sizeof(T), pe);
}

template <typename T>
__device__ void GDAContext::get_wg(T* dest, const T* source, size_t nelems, int pe) {
  getmem_wg(dest, source, nelems * sizeof(T), pe);
}

template <typename T>
__device__ void GDAContext::get_nbi_wg(T* dest, const T* source, size_t nelems, int pe) {
  getmem_nbi_wg(dest, source, nelems * sizeof(T), pe);
}

template <typename T>
__device__ void GDAContext::get_wave(T* dest, const T* source, size_t nelems, int pe) {
  getmem_wave(dest, source, nelems * sizeof(T), pe);
}

template <typename T>
__device__ void GDAContext::get_nbi_wave(T* dest, const T* source, size_t nelems, int pe) {
  getmem_nbi_wave(dest, source, nelems * sizeof(T), pe);
}

#define GDA_CONTEXT_PUT_SIGNAL_DEF(SUFFIX)                                                        \
  template <typename T>                                                                           \
  __device__ void GDAContext::put_signal##SUFFIX(T* dest, const T* source, size_t nelems,         \
                                                 uint64_t* sig_addr, uint64_t signal, int sig_op, \
                                                 int pe) {                                        \
    putmem_signal##SUFFIX(dest, source, nelems * sizeof(T), sig_addr, signal, sig_op, pe);        \
  }                                                                                               \
                                                                                                  \
  template <typename T>                                                                           \
  __device__ void GDAContext::put_signal_nbi##SUFFIX(T* dest, const T* source, size_t nelems,     \
                                                     uint64_t* sig_addr, uint64_t signal,         \
                                                     int sig_op, int pe) {                        \
    putmem_signal##SUFFIX(dest, source, nelems * sizeof(T), sig_addr, signal, sig_op, pe);        \
  }

GDA_CONTEXT_PUT_SIGNAL_DEF()
GDA_CONTEXT_PUT_SIGNAL_DEF(_wg)
GDA_CONTEXT_PUT_SIGNAL_DEF(_wave)

// Internal functions used by collective and signal operations
template <WFCollectivity C>
__device__ void GDAContext::internal_quiet(PostGroup<C> dist_group) {
  for (uint32_t i = dist_group.thread_id(); i < num_qps; i += dist_group.size()) {
    // All threads in the wave are quieting different QPs => Fanout
    PostGroup<WFCollectivity::Fanout> post_group{i};
    qps[i].quiet(post_group);
  }
  ipcImpl_.ipcQuiet();
}

template <WFCollectivity C>
__device__ void GDAContext::internal_putmem(void* dest, const void* source, size_t nelems, int pe,
                                            int qp_index, PostGroup<C> post_group) {
  int local_pe{-1};
  if (ipcImpl_.isIpcAvailable(constmem.my_pe, pe, &local_pe)) {
    uint64_t L_offset = reinterpret_cast<char*>(dest) - ipcImpl_.ipc_bases[ipcImpl_.shm_rank];
    ipcImpl_.ipcCopy<MemcpyKind::PutBlocking>(ipcImpl_.ipc_bases[local_pe] + L_offset,
                                              const_cast<void*>(source), nelems, local_pe);
    return;
  }
  qps[qp_index].put_nbi(dest, source, nelems, post_group);
  qps[qp_index].quiet(post_group);
}

template <WFCollectivity C>
__device__ void GDAContext::internal_getmem(void* dest, const void* source, size_t nelems, int pe,
                                            int qp_index, PostGroup<C> post_group) {
  const char* src_typed = reinterpret_cast<const char*>(source);
  int local_pe{-1};
  if (ipcImpl_.isIpcAvailable(constmem.my_pe, pe, &local_pe)) {
    uint64_t L_offset = const_cast<char*>(src_typed) - ipcImpl_.ipc_bases[ipcImpl_.shm_rank];
    ipcImpl_.ipcCopy<MemcpyKind::GetBlocking>(dest, ipcImpl_.ipc_bases[local_pe] + L_offset, nelems,
                                              local_pe);
    return;
  }
  qps[qp_index].get_nbi(dest, source, nelems, post_group);
  qps[qp_index].quiet(post_group);
}

template <WFCollectivity C>
__device__ void GDAContext::internal_putmem_nbi(void* dest, const void* source, size_t nelems,
                                                int pe, int qp_index, PostGroup<C> post_group) {
  int local_pe{-1};
  if (ipcImpl_.isIpcAvailable(constmem.my_pe, pe, &local_pe)) {
    uint64_t L_offset = reinterpret_cast<char*>(dest) - ipcImpl_.ipc_bases[ipcImpl_.shm_rank];
    ipcImpl_.ipcCopy<MemcpyKind::Put>(ipcImpl_.ipc_bases[local_pe] + L_offset,
                                      const_cast<void*>(source), nelems, local_pe);
    return;
  }
  qps[qp_index].put_nbi(dest, source, nelems, post_group);
}

template <WFCollectivity C>
__device__ void GDAContext::internal_getmem_nbi(void* dest, const void* source, size_t nelems,
                                                int pe, int qp_index, PostGroup<C> post_group) {
  const char* src_typed = reinterpret_cast<const char*>(source);
  int local_pe{-1};
  if (ipcImpl_.isIpcAvailable(constmem.my_pe, pe, &local_pe)) {
    uint64_t L_offset = const_cast<char*>(src_typed) - ipcImpl_.ipc_bases[ipcImpl_.shm_rank];
    ipcImpl_.ipcCopy<MemcpyKind::Get>(dest, ipcImpl_.ipc_bases[local_pe] + L_offset, nelems,
                                      local_pe);
    return;
  }
  qps[qp_index].get_nbi(dest, source, nelems, post_group);
}

template <typename T, WFCollectivity C>
__device__ void GDAContext::internal_amo_add(void* dst, T value, int pe, int qp_index,
                                             PostGroup<C> post_group) {
  if constexpr (sizeof(T) != 8) {
    LOGD_ERROR_ABORT("gda::amo_add not implemented for non-64bit types");
  }  // TODO:support for non-uint64t
  qps[qp_index].atomic_add(dst, value, post_group);
}

template <typename T, WFCollectivity C>
__device__ T GDAContext::internal_amo_fetch_add(void* dst, T value, int pe, int qp_index,
                                                PostGroup<C> post_group) {
  if constexpr (sizeof(T) != 8) {
    LOGD_ERROR_ABORT("gda::amo_fadd not implemented for non-64bit types");
  }  // TODO:support for non-uint64t
  return qps[qp_index].atomic_fetch_add(dst, value, post_group);
}

template <typename T, WFCollectivity C>
__device__ T GDAContext::internal_amo_swap(void* dst, T value, int pe, int qp_index,
                                           PostGroup<C> post_group) {
  if constexpr (sizeof(T) != 8) {
    LOGD_ERROR_ABORT("gda::amo_set not implemented for non-64bit types");
  }  // TODO:support for non-uint64t
  /**
   * Guess that the remote memory is zero by setting condition to zero.
   * The compare-and-swap loop will execute at least twice if wrong.
   * It may run additional times if contention on memory location.
   */
  T prior   = 0;
  T ret_val = qps[qp_index].atomic_compare_swap(dst, prior, value, post_group);
  while (ret_val != prior) {
    prior   = ret_val;
    ret_val = qps[qp_index].atomic_compare_swap(dst, prior, value, post_group.reconverge());
  }
  return ret_val;
}

/******************************************************************************
 ****************************** INLINE FUNCTIONS ******************************
 *****************************************************************************/

template <GDAContext::APIScope Scope>
__device__ __forceinline__ bool GDAContext::is_scope_leader() {
  if constexpr (Scope == APIScope::Thread) {
    return true;
  } else if constexpr (Scope == APIScope::Wavefront) {
    return is_thread_zero_in_wave();
  } else if constexpr (Scope == APIScope::Workgroup) {
    return is_thread_zero_in_block();
  }
}

/**
 * @brief Get the Queue Pair index for a given PE based on a atomic counter
 *        This ensures even distribution of requests across multiple QPs
 *        allocated per PE.
 * @param pe The target PE
 * @return The Queue Pair index
 *
 * Explanation of QP indexing scheme:
 *  num_qps_per_pe = 4
 *  num_pes        = 3
 *
 *  Layout of QPs per PE:
 *
 *             PE0          PE1          PE2
 *           ───────      ───────      ───────
 *  QP0  ─> [ QP0,0 ]    [ QP0,1 ]    [ QP0,2 ]
 *  QP1  ─> [ QP1,0 ]    [ QP1,1 ]    [ QP1,2 ]
 *  QP2  ─> [ QP2,0 ]    [ QP2,1 ]  **[ QP2,2 ]** <-- highlighted (3rd QP of PE2)
 *  QP3  ─> [ QP3,0 ]    [ QP3,1 ]    [ QP3,2 ]
 *
 *  Legend:
 *    - num_qps_per_pe = 4  →  Four Queue Pairs per PE
 *    - num_pes = 3         →  Three Processing Elements (PE0–PE2)
 *    - QP[i,j]             →  i-th QP of PE j
 *    - **[ QP2,2 ]**       →  The 3rd QP (QP index 2) of PE2
 */
template <WFCollectivity C>
__device__ __forceinline__ uint32_t GDAContext::get_qp_index(int pe, PostGroup<C> post_group) {
  if (num_qps_per_pe == 1) {
    // Early out: when there is one QP per PE, QP index *is* the PE rank
    return pe;
  }
  // Only the leader lane updates the counter
  uint32_t qp_index = post_group.invoke_from_first([pe, this] {
    uint32_t counter_val =
        atomic::fetch_add<atomic::memory_scope::device, atomic::memory_order::relaxed>(
            &qp_counter[pe], 1);
    return (counter_val % num_qps_per_pe) * constmem.num_pes + pe;
  });
  // Broadcast the qp_index value to other lanes in the wavefront that are targeting the same PE
  return post_group.broadcast_first(qp_index);
}

template <WFCollectivity C>
__device__ __forceinline__ GDAContext::QPSelection<C> GDAContext::select_qp(int pe) {
  PostGroup<C> post_group{pe};
  uint32_t qp_index = get_qp_index(pe, post_group);
  // in debug builds, validates that all threads communicating with a PE use the same QP
  assert(__match_any(qp_index) == post_group.mask());
  return {post_group, qp_index};
}

__device__ __forceinline__ uint32_t GDAContext::get_qp_index(int pe, ActiveWFInfo wf_info) {
  uint32_t qp_index{0};

  if (wf_info.pe_group_logical_lane_id == 0) {
    // Only the leader lane updates the counter (Does it require atomics?)
    // uint32_t local_qp_counter =
    //     atomic::fetch_add<atomic::memory_scope::device,
    //                       atomic::memory_order::relaxed>(&qp_counter[pe], 1);
    // local_qp_counter %= num_qps_per_pe;
    // qp_index = (local_qp_counter * num_pes) + pe;
    qp_index = (qp_counter[pe]++ % num_qps_per_pe) * constmem.num_pes + pe;
  }

  // Broadcast the qp_index value to other lanes in the wavefront
  // that are targeting the same PE
  qp_index = __shfl_sync(wf_info.pe_group_mask, qp_index, wf_info.pe_group_first_phys_lane_id);

  return qp_index;
}

/******************************************************************************
 ******************** TILE API RMA IMPLEMENTATIONS ****************************
 *****************************************************************************/

// Whether it is worth striping the chunks across workers. Below one chunk per
// worker, callers fall back to a leader-sequential path rather than leave most
// workers idle. Unequal per-worker chunk counts are safe either way: each
// posting round is a collective over whichever lanes are still in the loop.
__device__ __forceinline__ bool gda_tile_use_multi_wqe(size_t num_chunks, int worker_count) {
  return worker_count > 1 && num_chunks >= static_cast<size_t>(worker_count);
}

// Synchronize outstanding tile PUT operations (IPC quiet or GDA QP quiet)
template <WFCollectivity C>
__device__ __forceinline__ void GDAContext::tile_finish_put(int pe, int qp_index,
                                                            PostGroup<C> post_group) {
  int local_pe{-1};
  if (ipcImpl_.isIpcAvailable(constmem.my_pe, pe, &local_pe)) {
    ipcImpl_.ipcQuiet();
  } else {
    qps[qp_index].quiet(post_group);
  }
}

// GET completion uses the same quiet path as PUT
template <WFCollectivity C>
__device__ __forceinline__ void GDAContext::tile_finish_get(int pe, int qp_index,
                                                            PostGroup<C> post_group) {
  tile_finish_put(pe, qp_index, post_group);
}

template <WFCollectivity C>
__device__ inline void GDAContext::tile_put_chunk_nbi(char* dst, const char* src, size_t bytes,
                                                      int qp_index, PostGroup<C> post_group) {
  /*
   * Reconverged here rather than by the caller: in a striped loop the set of lanes
   * still posting shrinks on the final round, and the group must match the
   * execution mask at the point the WQEs are written.
   */
  qps[qp_index].put_nbi(dst, src, bytes, post_group.reconverge());
}

template <WFCollectivity C>
__device__ inline void GDAContext::tile_get_chunk_nbi(char* dst, const char* src, size_t bytes,
                                                      int qp_index, PostGroup<C> post_group) {
  qps[qp_index].get_nbi(dst, src, bytes, post_group.reconverge());
}

/*
 * Selects the QP used by the workers of a tile operation, together with the PostGroup describing
 * how the active lanes of each wavefront share it (see tile_worker_collectivity):
 *  - Thread, Wavefront, or a single-wavefront Workgroup: the QP is chosen by select_qp.
 *  - Multi-wavefront Workgroup: a deterministic QP per wavefront.
 */
template <GDAContext::APIScope S>
__device__ inline auto GDAContext::tile_select_qp(int pe, int worker_id, int worker_count)
    -> QPSelection<tile_worker_collectivity<S>> {
  // 1, WF_SIZE or the block size at every call site, so uniform for all
  // callers (unlike worker_id); see wave_uniform.
  worker_count               = wave_uniform(worker_count);
  constexpr WFCollectivity C = tile_worker_collectivity<S>;
  if (S != APIScope::Workgroup || worker_count <= WF_SIZE) {
    return select_qp<C>(pe);
  }
  // Same for every lane of a wave (WF_SIZE is the hardware wave size), which makes qp_index scalar.
  const int wave_id       = wave_uniform(worker_id / WF_SIZE);
  const uint32_t qp_index = (wave_id % static_cast<int>(num_qps_per_pe)) * constmem.num_pes + pe;
  return {PostGroup<C>{qp_index}, qp_index};
}

template <WFCollectivity C>
__device__ inline void GDAContext::tile_put_contig_slices_nbi(char* dst, const char* src,
                                                              size_t bytes, int qp_index,
                                                              PostGroup<C> post_group,
                                                              int worker_id,
                                                              [[maybe_unused]] int worker_count) {
  if (worker_id == 0 && bytes != 0) {
    tile_put_chunk_nbi(dst, src, bytes, qp_index, post_group);
  }
}

template <WFCollectivity C>
__device__ inline void GDAContext::tile_get_contig_slices_nbi(char* dst, const char* src,
                                                              size_t bytes, int qp_index,
                                                              PostGroup<C> post_group,
                                                              int worker_id,
                                                              [[maybe_unused]] int worker_count) {
  if (worker_id == 0 && bytes != 0) {
    tile_get_chunk_nbi(dst, src, bytes, qp_index, post_group);
  }
}

template <WFCollectivity C>
__device__ inline void GDAContext::tile_put_rows_nbi(char* dst_base, const char* src_base,
                                                     size_t dst_row_stride_bytes,
                                                     size_t src_row_stride_bytes, size_t num_rows,
                                                     size_t row_bytes, int qp_index,
                                                     PostGroup<C> post_group, int worker_id,
                                                     int worker_count) {
  for (size_t i = static_cast<size_t>(worker_id); i < num_rows;
       i += static_cast<size_t>(worker_count)) {
    tile_put_chunk_nbi(dst_base + i * dst_row_stride_bytes, src_base + i * src_row_stride_bytes,
                       row_bytes, qp_index, post_group);
  }
}

template <WFCollectivity C>
__device__ inline void GDAContext::tile_put_cols_nbi(char* dst_base, const char* src_base,
                                                     size_t dst_col_stride_bytes,
                                                     size_t src_col_stride_bytes, size_t num_cols,
                                                     size_t col_bytes, int qp_index,
                                                     PostGroup<C> post_group, int worker_id,
                                                     int worker_count) {
  for (size_t j = static_cast<size_t>(worker_id); j < num_cols;
       j += static_cast<size_t>(worker_count)) {
    tile_put_chunk_nbi(dst_base + j * dst_col_stride_bytes, src_base + j * src_col_stride_bytes,
                       col_bytes, qp_index, post_group);
  }
}

template <WFCollectivity C>
__device__ inline void GDAContext::tile_get_rows_nbi(char* dst_base, const char* src_base,
                                                     size_t dst_row_stride_bytes,
                                                     size_t src_row_stride_bytes, size_t num_rows,
                                                     size_t row_bytes, int qp_index,
                                                     PostGroup<C> post_group, int worker_id,
                                                     int worker_count) {
  for (size_t i = static_cast<size_t>(worker_id); i < num_rows;
       i += static_cast<size_t>(worker_count)) {
    tile_get_chunk_nbi(dst_base + i * dst_row_stride_bytes, src_base + i * src_row_stride_bytes,
                       row_bytes, qp_index, post_group);
  }
}

template <WFCollectivity C>
__device__ inline void GDAContext::tile_get_cols_nbi(char* dst_base, const char* src_base,
                                                     size_t dst_col_stride_bytes,
                                                     size_t src_col_stride_bytes, size_t num_cols,
                                                     size_t col_bytes, int qp_index,
                                                     PostGroup<C> post_group, int worker_id,
                                                     int worker_count) {
  for (size_t j = static_cast<size_t>(worker_id); j < num_cols;
       j += static_cast<size_t>(worker_count)) {
    tile_get_chunk_nbi(dst_base + j * dst_col_stride_bytes, src_base + j * src_col_stride_bytes,
                       col_bytes, qp_index, post_group);
  }
}

template <WFCollectivity C>
__device__ inline void GDAContext::tile_put_strided_2d_nbi(
    char* dst_base, const char* src_base, size_t dst_s0, size_t dst_s1, size_t src_s0,
    size_t src_s1, size_t extent0, size_t extent1, size_t element_size, int qp_index,
    PostGroup<C> post_group, int worker_id, int worker_count) {
  const size_t n = extent0 * extent1;
  for (size_t idx = static_cast<size_t>(worker_id); idx < n;
       idx += static_cast<size_t>(worker_count)) {
    const size_t i = idx / extent1;
    const size_t j = idx % extent1;
    tile_put_chunk_nbi(dst_base + (i * dst_s0 + j * dst_s1) * element_size,
                       src_base + (i * src_s0 + j * src_s1) * element_size, element_size, qp_index,
                       post_group);
  }
}

template <WFCollectivity C>
__device__ inline void GDAContext::tile_get_strided_2d_nbi(
    char* dst_base, const char* src_base, size_t dst_s0, size_t dst_s1, size_t src_s0,
    size_t src_s1, size_t extent0, size_t extent1, size_t element_size, int qp_index,
    PostGroup<C> post_group, int worker_id, int worker_count) {
  const size_t n = extent0 * extent1;
  for (size_t idx = static_cast<size_t>(worker_id); idx < n;
       idx += static_cast<size_t>(worker_count)) {
    const size_t i = idx / extent1;
    const size_t j = idx % extent1;
    tile_get_chunk_nbi(dst_base + (i * dst_s0 + j * dst_s1) * element_size,
                       src_base + (i * src_s0 + j * src_s1) * element_size, element_size, qp_index,
                       post_group);
  }
}

// Shape of the per-WQE decomposition of an N-D strided tile: the number of
// leading dimensions iterated over, the bytes per chunk, and the chunk count.
struct GdaTileNdChunks {
  int outer_ndim;
  size_t chunk_bytes;
  size_t num_chunks;
};

__device__ __forceinline__ GdaTileNdChunks gda_tile_nd_chunks(const TileView& view) {
  const int last          = view.ndim - 1;
  const bool inner_contig = view.src_s[last] == 1 && view.dst_s[last] == 1;
  GdaTileNdChunks c;
  c.outer_ndim  = inner_contig ? last : view.ndim;
  c.chunk_bytes = (inner_contig ? view.ext[last] : 1) * view.element_size;
  c.num_chunks  = 1;
  for (int d = 0; d < c.outer_ndim; d++)
    c.num_chunks *= view.ext[d];
  if (c.chunk_bytes == 0)
    c.num_chunks = 0;
  return c;
}

__device__ __forceinline__ void gda_tile_nd_chunk_offsets(const TileView& view, int outer_ndim,
                                                          size_t idx, size_t* dst_off,
                                                          size_t* src_off) {
  size_t s = 0, d_off = 0, rem = idx;
  for (int d = outer_ndim - 1; d >= 0; d--) {
    const size_t coord = rem % view.ext[d];
    rem /= view.ext[d];
    s += coord * view.src_s[d];
    d_off += coord * view.dst_s[d];
  }
  *dst_off = d_off * view.element_size;
  *src_off = s * view.element_size;
}

template <WFCollectivity C>
__device__ inline void GDAContext::tile_put_strided_nd_nbi(const TileView& view, int qp_index,
                                                           PostGroup<C> post_group, int worker_id,
                                                           int worker_count) {
  const GdaTileNdChunks c = gda_tile_nd_chunks(view);
  for (size_t idx = static_cast<size_t>(worker_id); idx < c.num_chunks;
       idx += static_cast<size_t>(worker_count)) {
    size_t dst_off, src_off;
    gda_tile_nd_chunk_offsets(view, c.outer_ndim, idx, &dst_off, &src_off);
    tile_put_chunk_nbi(view.dst_base + dst_off, view.src_base + src_off, c.chunk_bytes, qp_index,
                       post_group);
  }
}

template <WFCollectivity C>
__device__ inline void GDAContext::tile_get_strided_nd_nbi(const TileView& view, int qp_index,
                                                           PostGroup<C> post_group, int worker_id,
                                                           int worker_count) {
  const GdaTileNdChunks c = gda_tile_nd_chunks(view);
  for (size_t idx = static_cast<size_t>(worker_id); idx < c.num_chunks;
       idx += static_cast<size_t>(worker_count)) {
    size_t dst_off, src_off;
    gda_tile_nd_chunk_offsets(view, c.outer_ndim, idx, &dst_off, &src_off);
    tile_get_chunk_nbi(view.dst_base + dst_off, view.src_base + src_off, c.chunk_bytes, qp_index,
                       post_group);
  }
}

// Only reached from tile_put_wave/_wg: ndim, element_size and pe are uniform
// by API contract there (see wave_uniform).
template <GDAContext::APIScope S>
__device__ inline void GDAContext::tile_put_gda_workers(
    void* dst_data, const void* src_data, const size_t* dst_strides, const size_t* src_strides,
    const size_t* start_coord, const size_t* boundary, int ndim, size_t element_size, int pe,
    int worker_id, int worker_count) {
  ndim                        = wave_uniform(ndim);
  element_size                = wave_uniform(element_size);
  pe                          = wave_uniform(pe);
  auto [post_group, qp_index] = tile_select_qp<S>(pe, worker_id, worker_count);

  const TileView view = tile_make_view(dst_data, src_data, dst_strides, src_strides, start_coord,
                                       boundary, ndim, element_size);
  char* src_base      = view.src_base;
  char* dst_base      = view.dst_base;

  if (ndim == 2) {
    const size_t ext0 = view.ext[0], ext1 = view.ext[1];
    const size_t src_s0 = view.src_s[0], src_s1 = view.src_s[1];
    const size_t dst_s0 = view.dst_s[0], dst_s1 = view.dst_s[1];
    const TileLayout layout = tile_classify(view);

    switch (layout) {
    case TileLayout::Contiguous:
      tile_put_contig_slices_nbi(dst_base, src_base, ext0 * ext1 * element_size, qp_index,
                                 post_group, worker_id, worker_count);
      break;
    case TileLayout::RowContig:
      {
        const size_t row_bytes = ext1 * element_size;
        if (gda_tile_use_multi_wqe(ext0, worker_count)) {
          tile_put_rows_nbi(dst_base, src_base, dst_s0 * element_size, src_s0 * element_size, ext0,
                            row_bytes, qp_index, post_group, worker_id, worker_count);
        } else if (worker_id == 0) {
          for (size_t i = 0; i < ext0; i++) {
            tile_put_chunk_nbi(dst_base + i * dst_s0 * element_size,
                               src_base + i * src_s0 * element_size, row_bytes, qp_index,
                               post_group);
          }
        }
        break;
      }
    case TileLayout::ColContig:
      {
        const size_t col_bytes = ext0 * element_size;
        if (gda_tile_use_multi_wqe(ext1, worker_count)) {
          tile_put_cols_nbi(dst_base, src_base, dst_s1 * element_size, src_s1 * element_size, ext1,
                            col_bytes, qp_index, post_group, worker_id, worker_count);
        } else if (worker_id == 0) {
          for (size_t j = 0; j < ext1; j++) {
            tile_put_chunk_nbi(dst_base + j * dst_s1 * element_size,
                               src_base + j * src_s1 * element_size, col_bytes, qp_index,
                               post_group);
          }
        }
        break;
      }
    case TileLayout::Strided:
    default:
      {
        const size_t n = ext0 * ext1;
        if (gda_tile_use_multi_wqe(n, worker_count)) {
          tile_put_strided_2d_nbi(dst_base, src_base, dst_s0, dst_s1, src_s0, src_s1, ext0, ext1,
                                  element_size, qp_index, post_group, worker_id, worker_count);
        } else if (worker_id == 0) {
          tile_put_strided_2d_nbi(dst_base, src_base, dst_s0, dst_s1, src_s0, src_s1, ext0, ext1,
                                  element_size, qp_index, post_group, 0, 1);
        }
        break;
      }
    }
  } else if (ndim == 1) {
    const size_t ext = view.ext[0];
    if (view.src_s[0] == 1 && view.dst_s[0] == 1) {
      tile_put_contig_slices_nbi(dst_base, src_base, ext * element_size, qp_index, post_group,
                                 worker_id, worker_count);
    } else if (gda_tile_use_multi_wqe(ext, worker_count)) {
      tile_put_rows_nbi(dst_base, src_base, view.dst_s[0] * element_size,
                        view.src_s[0] * element_size, ext, element_size, qp_index, post_group,
                        worker_id, worker_count);
    } else if (worker_id == 0) {
      tile_put_rows_nbi(dst_base, src_base, view.dst_s[0] * element_size,
                        view.src_s[0] * element_size, ext, element_size, qp_index, post_group, 0,
                        1);
    }
  } else {
    if (tile_classify(view) == TileLayout::Contiguous) {
      size_t total = 1;
      for (int d = 0; d < view.ndim; d++)
        total *= view.ext[d];
      tile_put_contig_slices_nbi(dst_base, src_base, total * element_size, qp_index, post_group,
                                 worker_id, worker_count);
    } else {
      tile_put_strided_nd_nbi(view, qp_index, post_group, worker_id, worker_count);
    }
  }

  qps[qp_index].quiet(post_group);
}

// Only reached from tile_get_wave/_wg: ndim, element_size and pe are uniform
// by API contract there (see wave_uniform).
template <GDAContext::APIScope S>
__device__ inline void GDAContext::tile_get_gda_workers(
    void* dst_data, const void* src_data, const size_t* dst_strides, const size_t* src_strides,
    const size_t* start_coord, const size_t* boundary, int ndim, size_t element_size, int pe,
    int worker_id, int worker_count) {
  ndim                        = wave_uniform(ndim);
  element_size                = wave_uniform(element_size);
  pe                          = wave_uniform(pe);
  auto [post_group, qp_index] = tile_select_qp<S>(pe, worker_id, worker_count);

  const TileView view = tile_make_view(dst_data, src_data, dst_strides, src_strides, start_coord,
                                       boundary, ndim, element_size);
  char* src_base      = view.src_base;
  char* dst_base      = view.dst_base;

  if (ndim == 2) {
    const size_t ext0 = view.ext[0], ext1 = view.ext[1];
    const size_t src_s0 = view.src_s[0], src_s1 = view.src_s[1];
    const size_t dst_s0 = view.dst_s[0], dst_s1 = view.dst_s[1];
    const TileLayout layout = tile_classify(view);

    switch (layout) {
    case TileLayout::Contiguous:
      tile_get_contig_slices_nbi(dst_base, src_base, ext0 * ext1 * element_size, qp_index,
                                 post_group, worker_id, worker_count);
      break;
    case TileLayout::RowContig:
      {
        const size_t row_bytes = ext1 * element_size;
        if (gda_tile_use_multi_wqe(ext0, worker_count)) {
          tile_get_rows_nbi(dst_base, src_base, dst_s0 * element_size, src_s0 * element_size, ext0,
                            row_bytes, qp_index, post_group, worker_id, worker_count);
        } else if (worker_id == 0) {
          for (size_t i = 0; i < ext0; i++) {
            tile_get_chunk_nbi(dst_base + i * dst_s0 * element_size,
                               src_base + i * src_s0 * element_size, row_bytes, qp_index,
                               post_group);
          }
        }
        break;
      }
    case TileLayout::ColContig:
      {
        const size_t col_bytes = ext0 * element_size;
        if (gda_tile_use_multi_wqe(ext1, worker_count)) {
          tile_get_cols_nbi(dst_base, src_base, dst_s1 * element_size, src_s1 * element_size, ext1,
                            col_bytes, qp_index, post_group, worker_id, worker_count);
        } else if (worker_id == 0) {
          for (size_t j = 0; j < ext1; j++) {
            tile_get_chunk_nbi(dst_base + j * dst_s1 * element_size,
                               src_base + j * src_s1 * element_size, col_bytes, qp_index,
                               post_group);
          }
        }
        break;
      }
    case TileLayout::Strided:
    default:
      {
        const size_t n = ext0 * ext1;
        if (gda_tile_use_multi_wqe(n, worker_count)) {
          tile_get_strided_2d_nbi(dst_base, src_base, dst_s0, dst_s1, src_s0, src_s1, ext0, ext1,
                                  element_size, qp_index, post_group, worker_id, worker_count);
        } else if (worker_id == 0) {
          tile_get_strided_2d_nbi(dst_base, src_base, dst_s0, dst_s1, src_s0, src_s1, ext0, ext1,
                                  element_size, qp_index, post_group, 0, 1);
        }
        break;
      }
    }
  } else if (ndim == 1) {
    const size_t ext = view.ext[0];
    if (view.src_s[0] == 1 && view.dst_s[0] == 1) {
      tile_get_contig_slices_nbi(dst_base, src_base, ext * element_size, qp_index, post_group,
                                 worker_id, worker_count);
    } else if (gda_tile_use_multi_wqe(ext, worker_count)) {
      tile_get_rows_nbi(dst_base, src_base, view.dst_s[0] * element_size,
                        view.src_s[0] * element_size, ext, element_size, qp_index, post_group,
                        worker_id, worker_count);
    } else if (worker_id == 0) {
      tile_get_rows_nbi(dst_base, src_base, view.dst_s[0] * element_size,
                        view.src_s[0] * element_size, ext, element_size, qp_index, post_group, 0,
                        1);
    }
  } else {
    if (tile_classify(view) == TileLayout::Contiguous) {
      size_t total = 1;
      for (int d = 0; d < view.ndim; d++)
        total *= view.ext[d];
      tile_get_contig_slices_nbi(dst_base, src_base, total * element_size, qp_index, post_group,
                                 worker_id, worker_count);
    } else {
      tile_get_strided_nd_nbi(view, qp_index, post_group, worker_id, worker_count);
    }
  }

  qps[qp_index].quiet(post_group);
}

// RMA Operations - Type-erased implementations
__device__ inline int GDAContext::tile_put(void* dst_data, const void* src_data,
                                           const size_t* dst_strides, const size_t* src_strides,
                                           const size_t* start_coord, const size_t* boundary,
                                           int ndim, size_t element_size, int pe,
                                           [[maybe_unused]] uint64_t flags) {
  if (ndim < 1 || ndim > TileView::MAX_NDIM)
    return ROCSHMEM_ERROR;
  auto [post_group, qp_index] = select_qp<WFCollectivity::Thread>(pe);
  const TileView view = tile_make_view(dst_data, src_data, dst_strides, src_strides, start_coord,
                                       boundary, ndim, element_size);

  if (view.ndim == 2) {
    switch (tile_classify(view)) {
    case TileLayout::Contiguous:
      internal_putmem_nbi(view.dst_base, view.src_base,
                          view.ext[0] * view.ext[1] * view.element_size, pe, qp_index,
                          post_group.reconverge());
      break;
    case TileLayout::RowContig:
      for (size_t i = 0; i < view.ext[0]; i++) {
        internal_putmem_nbi(view.dst_base + i * view.dst_s[0] * view.element_size,
                            view.src_base + i * view.src_s[0] * view.element_size,
                            view.ext[1] * view.element_size, pe, qp_index, post_group.reconverge());
      }
      break;
    case TileLayout::ColContig:
      for (size_t j = 0; j < view.ext[1]; j++) {
        internal_putmem_nbi(view.dst_base + j * view.dst_s[1] * view.element_size,
                            view.src_base + j * view.src_s[1] * view.element_size,
                            view.ext[0] * view.element_size, pe, qp_index, post_group.reconverge());
      }
      break;
    case TileLayout::Strided:
    default:
      for (size_t i = 0; i < view.ext[0]; i++) {
        for (size_t j = 0; j < view.ext[1]; j++) {
          internal_putmem_nbi(
              view.dst_base + (i * view.dst_s[0] + j * view.dst_s[1]) * view.element_size,
              view.src_base + (i * view.src_s[0] + j * view.src_s[1]) * view.element_size,
              view.element_size, pe, qp_index, post_group.reconverge());
        }
      }
      break;
    }
  } else if (view.ndim == 1) {
    if (tile_classify(view) == TileLayout::Contiguous) {
      internal_putmem_nbi(view.dst_base, view.src_base, view.ext[0] * view.element_size, pe,
                          qp_index, post_group.reconverge());
    } else {
      for (size_t i = 0; i < view.ext[0]; i++) {
        internal_putmem_nbi(view.dst_base + i * view.dst_s[0] * view.element_size,
                            view.src_base + i * view.src_s[0] * view.element_size,
                            view.element_size, pe, qp_index, post_group.reconverge());
      }
    }
  } else {
    // N-D (ndim > 2): flatten all dimensions into a linear element index.
    size_t total = 1;
    for (int d = 0; d < view.ndim; d++)
      total *= view.ext[d];
    if (tile_classify(view) == TileLayout::Contiguous) {
      internal_putmem_nbi(view.dst_base, view.src_base, total * view.element_size, pe, qp_index,
                          post_group.reconverge());
    } else {
      for (size_t idx = 0; idx < total; idx++) {
        size_t src_off = 0, dst_off = 0, rem = idx;
        for (int d = view.ndim - 1; d >= 0; d--) {
          const size_t coord = rem % view.ext[d];
          rem /= view.ext[d];
          src_off += coord * view.src_s[d];
          dst_off += coord * view.dst_s[d];
        }
        internal_putmem_nbi(view.dst_base + dst_off * view.element_size,
                            view.src_base + src_off * view.element_size, view.element_size, pe,
                            qp_index, post_group.reconverge());
      }
    }
  }

  tile_finish_put(pe, qp_index, post_group);
  return ROCSHMEM_SUCCESS;
}

__device__ inline int GDAContext::tile_put_wave(void* dst_data, const void* src_data,
                                                const size_t* dst_strides,
                                                const size_t* src_strides,
                                                const size_t* start_coord, const size_t* boundary,
                                                int ndim, size_t element_size, int pe,
                                                [[maybe_unused]] uint64_t flags) {
  // Uniform by API contract (see wave_uniform): keeps the ndim check scalar.
  ndim = wave_uniform(ndim);
  if (ndim < 1 || ndim > TileView::MAX_NDIM)
    return ROCSHMEM_ERROR;
  int local_pe{-1};
  const bool ipc_avail = ipcImpl_.isIpcAvailable_uniform(constmem.my_pe, pe, &local_pe);

  // IPC fast path: direct peer access via shmem_ptr
  if (ipc_avail) {
    void* remote_base = shmem_ptr(dst_data, pe);
    if (wave_uniform(remote_base == nullptr)) {
      return ROCSHMEM_ERROR;
    }

    tile_memcpy_rma<MemcpyKind::Put, TileScope::Wave>(
        remote_base, src_data, dst_strides, src_strides, start_coord, boundary, ndim, element_size);
    if (is_scope_leader<APIScope::Wavefront>()) {
      ipcImpl_.ipcQuiet();
    }
  } else {
    const int wave_tid = get_flat_block_id() % WF_SIZE;
    tile_put_gda_workers<APIScope::Wavefront>(dst_data, src_data, dst_strides, src_strides,
                                              start_coord, boundary, ndim, element_size, pe,
                                              wave_tid, WF_SIZE);
  }

  return ROCSHMEM_SUCCESS;
}

__device__ inline int GDAContext::tile_put_wg(void* dst_data, const void* src_data,
                                              const size_t* dst_strides, const size_t* src_strides,
                                              const size_t* start_coord, const size_t* boundary,
                                              int ndim, size_t element_size, int pe,
                                              [[maybe_unused]] uint64_t flags) {
  // Uniform by API contract (see wave_uniform): the early returns below are ahead of a barrier.
  ndim = wave_uniform(ndim);
  if (ndim < 1 || ndim > TileView::MAX_NDIM)
    return ROCSHMEM_ERROR;
  int local_pe{-1};
  const bool ipc_avail = ipcImpl_.isIpcAvailable_uniform(constmem.my_pe, pe, &local_pe);

  // IPC fast path: direct peer access via shmem_ptr
  if (ipc_avail) {
    void* remote_base = shmem_ptr(dst_data, pe);
    if (wave_uniform(remote_base == nullptr)) {
      return ROCSHMEM_ERROR;
    }

    tile_memcpy_rma<MemcpyKind::Put, TileScope::Wg>(remote_base, src_data, dst_strides, src_strides,
                                                    start_coord, boundary, ndim, element_size);
    if (is_scope_leader<APIScope::Workgroup>()) {
      ipcImpl_.ipcQuiet();
    }
    __builtin_amdgcn_s_barrier();
  } else {
    tile_put_gda_workers<APIScope::Workgroup>(dst_data, src_data, dst_strides, src_strides,
                                              start_coord, boundary, ndim, element_size, pe,
                                              get_flat_block_id(), get_flat_block_size());
    __builtin_amdgcn_s_barrier();
  }

  return ROCSHMEM_SUCCESS;
}

// RMA GET operations - Type-erased implementations
__device__ inline int GDAContext::tile_get(void* dst_data, const void* src_data,
                                           const size_t* dst_strides, const size_t* src_strides,
                                           const size_t* start_coord, const size_t* boundary,
                                           int ndim, size_t element_size, int pe,
                                           [[maybe_unused]] uint64_t flags) {
  if (ndim < 1 || ndim > TileView::MAX_NDIM)
    return ROCSHMEM_ERROR;
  auto [post_group, qp_index] = select_qp<WFCollectivity::Thread>(pe);
  const TileView view = tile_make_view(dst_data, src_data, dst_strides, src_strides, start_coord,
                                       boundary, ndim, element_size);

  if (view.ndim == 2) {
    switch (tile_classify(view)) {
    case TileLayout::Contiguous:
      internal_getmem_nbi(view.dst_base, view.src_base,
                          view.ext[0] * view.ext[1] * view.element_size, pe, qp_index,
                          post_group.reconverge());
      break;
    case TileLayout::RowContig:
      for (size_t i = 0; i < view.ext[0]; i++) {
        internal_getmem_nbi(view.dst_base + i * view.dst_s[0] * view.element_size,
                            view.src_base + i * view.src_s[0] * view.element_size,
                            view.ext[1] * view.element_size, pe, qp_index, post_group.reconverge());
      }
      break;
    case TileLayout::ColContig:
      for (size_t j = 0; j < view.ext[1]; j++) {
        internal_getmem_nbi(view.dst_base + j * view.dst_s[1] * view.element_size,
                            view.src_base + j * view.src_s[1] * view.element_size,
                            view.ext[0] * view.element_size, pe, qp_index, post_group.reconverge());
      }
      break;
    case TileLayout::Strided:
    default:
      for (size_t i = 0; i < view.ext[0]; i++) {
        for (size_t j = 0; j < view.ext[1]; j++) {
          internal_getmem_nbi(
              view.dst_base + (i * view.dst_s[0] + j * view.dst_s[1]) * view.element_size,
              view.src_base + (i * view.src_s[0] + j * view.src_s[1]) * view.element_size,
              view.element_size, pe, qp_index, post_group.reconverge());
        }
      }
      break;
    }
  } else if (view.ndim == 1) {
    if (tile_classify(view) == TileLayout::Contiguous) {
      internal_getmem_nbi(view.dst_base, view.src_base, view.ext[0] * view.element_size, pe,
                          qp_index, post_group.reconverge());
    } else {
      for (size_t i = 0; i < view.ext[0]; i++) {
        internal_getmem_nbi(view.dst_base + i * view.dst_s[0] * view.element_size,
                            view.src_base + i * view.src_s[0] * view.element_size,
                            view.element_size, pe, qp_index, post_group.reconverge());
      }
    }
  } else {
    // N-D (ndim > 2): flatten all dimensions into a linear element index.
    size_t total = 1;
    for (int d = 0; d < view.ndim; d++)
      total *= view.ext[d];
    if (tile_classify(view) == TileLayout::Contiguous) {
      internal_getmem_nbi(view.dst_base, view.src_base, total * view.element_size, pe, qp_index,
                          post_group.reconverge());
    } else {
      for (size_t idx = 0; idx < total; idx++) {
        size_t src_off = 0, dst_off = 0, rem = idx;
        for (int d = view.ndim - 1; d >= 0; d--) {
          const size_t coord = rem % view.ext[d];
          rem /= view.ext[d];
          src_off += coord * view.src_s[d];
          dst_off += coord * view.dst_s[d];
        }
        internal_getmem_nbi(view.dst_base + dst_off * view.element_size,
                            view.src_base + src_off * view.element_size, view.element_size, pe,
                            qp_index, post_group.reconverge());
      }
    }
  }

  tile_finish_get(pe, qp_index, post_group);
  return ROCSHMEM_SUCCESS;
}

__device__ inline int GDAContext::tile_get_wave(void* dst_data, const void* src_data,
                                                const size_t* dst_strides,
                                                const size_t* src_strides,
                                                const size_t* start_coord, const size_t* boundary,
                                                int ndim, size_t element_size, int pe,
                                                [[maybe_unused]] uint64_t flags) {
  // Uniform by API contract (see wave_uniform): keeps the ndim check scalar.
  ndim = wave_uniform(ndim);
  if (ndim < 1 || ndim > TileView::MAX_NDIM)
    return ROCSHMEM_ERROR;
  int local_pe{-1};
  const bool ipc_avail = ipcImpl_.isIpcAvailable_uniform(constmem.my_pe, pe, &local_pe);

  // IPC fast path: direct peer access via shmem_ptr
  if (ipc_avail) {
    void* remote_base = shmem_ptr(const_cast<void*>(src_data), pe);
    if (wave_uniform(remote_base == nullptr)) {
      return ROCSHMEM_ERROR;
    }

    tile_memcpy_rma<MemcpyKind::Get, TileScope::Wave>(
        dst_data, remote_base, dst_strides, src_strides, start_coord, boundary, ndim, element_size);
    if (is_scope_leader<APIScope::Wavefront>()) {
      ipcImpl_.ipcQuiet();
    }
  } else {
    const int wave_tid = get_flat_block_id() % WF_SIZE;
    tile_get_gda_workers<APIScope::Wavefront>(dst_data, src_data, dst_strides, src_strides,
                                              start_coord, boundary, ndim, element_size, pe,
                                              wave_tid, WF_SIZE);
  }

  return ROCSHMEM_SUCCESS;
}

__device__ inline int GDAContext::tile_get_wg(void* dst_data, const void* src_data,
                                              const size_t* dst_strides, const size_t* src_strides,
                                              const size_t* start_coord, const size_t* boundary,
                                              int ndim, size_t element_size, int pe,
                                              [[maybe_unused]] uint64_t flags) {
  // Uniform by API contract (see wave_uniform): the early returns below are ahead of a barrier.
  ndim = wave_uniform(ndim);
  if (ndim < 1 || ndim > TileView::MAX_NDIM)
    return ROCSHMEM_ERROR;
  int local_pe{-1};
  const bool ipc_avail = ipcImpl_.isIpcAvailable_uniform(constmem.my_pe, pe, &local_pe);

  // IPC fast path: direct peer access via shmem_ptr
  if (ipc_avail) {
    void* remote_base = shmem_ptr(const_cast<void*>(src_data), pe);
    if (wave_uniform(remote_base == nullptr)) {
      return ROCSHMEM_ERROR;
    }

    tile_memcpy_rma<MemcpyKind::Get, TileScope::Wg>(dst_data, remote_base, dst_strides, src_strides,
                                                    start_coord, boundary, ndim, element_size);
    if (is_scope_leader<APIScope::Workgroup>()) {
      ipcImpl_.ipcQuiet();
    }
    __builtin_amdgcn_s_barrier();
  } else {
    tile_get_gda_workers<APIScope::Workgroup>(dst_data, src_data, dst_strides, src_strides,
                                              start_coord, boundary, ndim, element_size, pe,
                                              get_flat_block_id(), get_flat_block_size());
    __builtin_amdgcn_s_barrier();
  }

  return ROCSHMEM_SUCCESS;
}

// Collective Allgather - Type-erased implementations
__device__ inline int GDAContext::tile_allgather(rocshmem_team_t team, void* dst_data,
                                                 const void* src_data, const size_t* dst_strides,
                                                 const size_t* src_strides,
                                                 const size_t* start_coord, const size_t* boundary,
                                                 int ndim, size_t element_size, uint64_t flags) {
  if (ndim < 1 || ndim > TileView::MAX_NDIM)
    return ROCSHMEM_ERROR;
  GDATeam* team_obj = reinterpret_cast<GDATeam*>(team);
  int team_size     = team_obj->num_pes;

  // Calculate tile extent along dimension 0
  size_t tile_extent_dim0 = boundary[0] - start_coord[0];

  // Each PE gathers tiles from all PEs in the team
  for (int src_pe_in_team = 0; src_pe_in_team < team_size; src_pe_in_team++) {
    int src_pe_world = team_obj->get_pe_in_world(src_pe_in_team);

    // Compute destination offset for this PE's tile using dst_strides[0]
    // Stack tiles along dimension 0: each PE's tile is offset by tile_extent_dim0 * dst_strides[0]
    // Destination layout: [PE0's tile][PE1's tile]...[PEn's tile]
    char* dst_offset = static_cast<char*>(dst_data) +
                       src_pe_in_team * tile_extent_dim0 * dst_strides[0] * element_size;

    // Use tile_get to fetch this PE's tile into the appropriate destination slot
    int result = tile_get(dst_offset, src_data, dst_strides, src_strides, start_coord, boundary,
                          ndim, element_size, src_pe_world, flags);
    if (result != ROCSHMEM_SUCCESS) {
      return result;
    }
  }

  // Synchronize to ensure all PEs complete before any can modify buffers
  sync(team);

  return ROCSHMEM_SUCCESS;
}

__device__ inline int GDAContext::tile_allgather_wave(
    rocshmem_team_t team, void* dst_data, const void* src_data, const size_t* dst_strides,
    const size_t* src_strides, const size_t* start_coord, const size_t* boundary, int ndim,
    size_t element_size, uint64_t flags) {
  // Uniform by API contract (see wave_uniform): the ndim check and the loop of
  // tile_get_wave calls.
  ndim = wave_uniform(ndim);
  if (ndim < 1 || ndim > TileView::MAX_NDIM)
    return ROCSHMEM_ERROR;
  GDATeam* team_obj = reinterpret_cast<GDATeam*>(team);
  int team_size     = wave_uniform(team_obj->num_pes);

  // Calculate tile extent along dimension 0
  size_t tile_extent_dim0 = boundary[0] - start_coord[0];

  // Each PE gathers tiles from all PEs in the team (wave-collective)
  for (int src_pe_in_team = 0; src_pe_in_team < team_size; src_pe_in_team++) {
    int src_pe_world = team_obj->get_pe_in_world(src_pe_in_team);

    // Compute destination offset for this PE's tile using dst_strides[0]
    // Stack tiles along dimension 0: each PE's tile is offset by tile_extent_dim0 * dst_strides[0]
    char* dst_offset = static_cast<char*>(dst_data) +
                       src_pe_in_team * tile_extent_dim0 * dst_strides[0] * element_size;

    // Use tile_get_wave to fetch this PE's tile
    int result = tile_get_wave(dst_offset, src_data, dst_strides, src_strides, start_coord,
                               boundary, ndim, element_size, src_pe_world, flags);
    if (result != ROCSHMEM_SUCCESS) {
      return result;
    }
  }

  // Synchronize to ensure all PEs complete
  sync_wave(team);

  return ROCSHMEM_SUCCESS;
}

__device__ inline int GDAContext::tile_allgather_wg(rocshmem_team_t team, void* dst_data,
                                                    const void* src_data, const size_t* dst_strides,
                                                    const size_t* src_strides,
                                                    const size_t* start_coord,
                                                    const size_t* boundary, int ndim,
                                                    size_t element_size, uint64_t flags) {
  // Uniform by API contract (see wave_uniform): the ndim check and the loop of
  // tile_get_wg calls.
  ndim = wave_uniform(ndim);
  if (ndim < 1 || ndim > TileView::MAX_NDIM)
    return ROCSHMEM_ERROR;
  GDATeam* team_obj = reinterpret_cast<GDATeam*>(team);
  int team_size     = wave_uniform(team_obj->num_pes);

  // Calculate tile extent along dimension 0
  size_t tile_extent_dim0 = boundary[0] - start_coord[0];

  // Each PE gathers tiles from all PEs in the team (workgroup-collective)
  for (int src_pe_in_team = 0; src_pe_in_team < team_size; src_pe_in_team++) {
    int src_pe_world = team_obj->get_pe_in_world(src_pe_in_team);

    // Compute destination offset for this PE's tile using dst_strides[0]
    // Stack tiles along dimension 0: each PE's tile is offset by tile_extent_dim0 * dst_strides[0]
    char* dst_offset = static_cast<char*>(dst_data) +
                       src_pe_in_team * tile_extent_dim0 * dst_strides[0] * element_size;

    // Use tile_get_wg to fetch this PE's tile
    int result = tile_get_wg(dst_offset, src_data, dst_strides, src_strides, start_coord, boundary,
                             ndim, element_size, src_pe_world, flags);
    if (result != ROCSHMEM_SUCCESS) {
      return result;
    }
  }

  // Synchronize to ensure all PEs complete
  sync_wg(team);

  return ROCSHMEM_SUCCESS;
}

// Collective Broadcast - Type-erased implementations
__device__ inline int GDAContext::tile_broadcast(rocshmem_team_t team, void* dst_data,
                                                 const void* src_data, const size_t* dst_strides,
                                                 const size_t* src_strides,
                                                 const size_t* start_coord, const size_t* boundary,
                                                 int ndim, size_t element_size, int pe_root,
                                                 uint64_t flags) {
  if (ndim < 1 || ndim > TileView::MAX_NDIM)
    return ROCSHMEM_ERROR;
  GDATeam* team_obj = reinterpret_cast<GDATeam*>(team);
  int my_pe_in_team = team_obj->my_pe;
  int root_pe_world = team_obj->get_pe_in_world(pe_root);

  if (my_pe_in_team != pe_root) {
    // Non-root PEs fetch the tile from the root using a GET.
    int result = tile_get(dst_data, src_data, dst_strides, src_strides, start_coord, boundary, ndim,
                          element_size, root_pe_world, flags);
    if (result != ROCSHMEM_SUCCESS) {
      return result;
    }
  } else if (dst_data != src_data) {
    // Root PE: copy src tile into dst locally when they are different buffers.
    // Non-root PEs receive via tile_get above; the root must populate its own
    // dst explicitly — the GET path does not write to the root's dst.
    tile_memcpy_rma<MemcpyKind::Put, TileScope::Lane>(dst_data, src_data, dst_strides, src_strides,
                                                      start_coord, boundary, ndim, element_size);
  }

  // Synchronize to ensure all PEs complete before root can modify buffer
  sync(team);

  return ROCSHMEM_SUCCESS;
}

__device__ inline int GDAContext::tile_broadcast_wave(
    rocshmem_team_t team, void* dst_data, const void* src_data, const size_t* dst_strides,
    const size_t* src_strides, const size_t* start_coord, const size_t* boundary, int ndim,
    size_t element_size, int pe_root, uint64_t flags) {
  // Uniform by API contract (see wave_uniform): root selection.
  ndim    = wave_uniform(ndim);
  pe_root = wave_uniform(pe_root);
  if (ndim < 1 || ndim > TileView::MAX_NDIM)
    return ROCSHMEM_ERROR;
  GDATeam* team_obj = reinterpret_cast<GDATeam*>(team);
  int my_pe_in_team = wave_uniform(team_obj->my_pe);
  int root_pe_world = team_obj->get_pe_in_world(pe_root);

  if (my_pe_in_team != pe_root) {
    // Non-root PEs fetch the tile from the root using a wave-collective GET.
    int result = tile_get_wave(dst_data, src_data, dst_strides, src_strides, start_coord, boundary,
                               ndim, element_size, root_pe_world, flags);
    if (result != ROCSHMEM_SUCCESS) {
      return result;
    }
  } else if (wave_uniform(dst_data != src_data)) {
    // Root PE: copy src tile into dst locally when they are different buffers.
    tile_memcpy_rma<MemcpyKind::Put, TileScope::Wave>(dst_data, src_data, dst_strides, src_strides,
                                                      start_coord, boundary, ndim, element_size);
  }

  // Synchronize to ensure all PEs complete before root can modify buffer
  sync_wave(team);

  return ROCSHMEM_SUCCESS;
}

__device__ inline int GDAContext::tile_broadcast_wg(
    rocshmem_team_t team, void* dst_data, const void* src_data, const size_t* dst_strides,
    const size_t* src_strides, const size_t* start_coord, const size_t* boundary, int ndim,
    size_t element_size, int pe_root, uint64_t flags) {
  // Uniform by API contract (see wave_uniform): root selection.
  ndim    = wave_uniform(ndim);
  pe_root = wave_uniform(pe_root);
  if (ndim < 1 || ndim > TileView::MAX_NDIM)
    return ROCSHMEM_ERROR;
  GDATeam* team_obj = reinterpret_cast<GDATeam*>(team);
  int my_pe_in_team = wave_uniform(team_obj->my_pe);
  int root_pe_world = team_obj->get_pe_in_world(pe_root);

  if (my_pe_in_team != pe_root) {
    // Non-root PEs fetch the tile from the root using a workgroup-collective GET.
    int result = tile_get_wg(dst_data, src_data, dst_strides, src_strides, start_coord, boundary,
                             ndim, element_size, root_pe_world, flags);
    if (result != ROCSHMEM_SUCCESS) {
      return result;
    }
  } else if (wave_uniform(dst_data != src_data)) {
    // Root PE: copy src tile into dst locally when they are different buffers.
    tile_memcpy_rma<MemcpyKind::Put, TileScope::Wg>(dst_data, src_data, dst_strides, src_strides,
                                                    start_coord, boundary, ndim, element_size);
  }

  // Synchronize to ensure all PEs complete before root can modify buffer
  sync_wg(team);

  return ROCSHMEM_SUCCESS;
}

// Returns 0 if any dimension has boundary < start_coord (underflow guard) or
// if the product overflows size_t (overflow guard).
__device__ inline size_t gda_tile_num_elements(const size_t* start_coord, const size_t* boundary,
                                               int ndim) {
  size_t total = 1;
  for (int dim = 0; dim < ndim; dim++) {
    if (boundary[dim] < start_coord[dim]) {
      return 0;
    }
    const size_t extent = boundary[dim] - start_coord[dim];
    if (extent != 0 && total > SIZE_MAX / extent) {
      return 0;
    }
    total *= extent;
  }
  return total;
}

__device__ inline size_t gda_tile_dst_offset(size_t flat_idx, const size_t* dst_strides,
                                             const size_t* start_coord, const size_t* boundary,
                                             int ndim) {
  size_t offset = 0;
  for (int dim = ndim - 1; dim >= 0; dim--) {
    const size_t extent = boundary[dim] - start_coord[dim];
    const size_t coord  = flat_idx % extent;
    flat_idx /= extent;
    offset += (start_coord[dim] + coord) * dst_strides[dim];
  }
  return offset;
}

__device__ inline size_t gda_tile_src_offset(size_t flat_idx, const size_t* src_strides,
                                             const size_t* start_coord, const size_t* boundary,
                                             int ndim) {
  size_t offset = 0;
  for (int dim = ndim - 1; dim >= 0; dim--) {
    const size_t extent = boundary[dim] - start_coord[dim];
    const size_t coord  = flat_idx % extent;
    flat_idx /= extent;
    offset += (start_coord[dim] + coord) * src_strides[dim];
  }
  return offset;
}

__device__ inline bool gda_tile_is_contiguous(const size_t* strides, const size_t* start_coord,
                                              const size_t* boundary, int ndim) {
  size_t expected_stride = 1;
  for (int dim = ndim - 1; dim >= 0; dim--) {
    if (strides[dim] != expected_stride) {
      return false;
    }
    expected_stride *= boundary[dim] - start_coord[dim];
  }
  return true;
}

template <typename T, ROCSHMEM_OP Op, GDAContext::APIScope S>
__device__ inline int GDAContext::tile_reduce_typed_impl(
    rocshmem_team_t team, const void* src_data, const size_t* src_strides,
    const size_t* start_coord, const size_t* boundary, int ndim, int root, size_t segment_start,
    size_t segment_elems, size_t segment_capacity, int worker_id, int worker_count) {
  // 1, WF_SIZE or the block size at every call site, so uniform for all
  // callers (unlike worker_id); see tile_select_qp.
  worker_count            = wave_uniform(worker_count);
  GDATeam* team_obj       = reinterpret_cast<GDATeam*>(team);
  const int team_size     = team_obj->num_pes;
  const int my_pe_in_team = team_obj->my_pe;
  const int root_pe_world = team_obj->get_pe_in_world(root);

  if (root < 0 || root >= team_size || ndim < 1 || ndim > TileView::MAX_NDIM) {
    LOGD_WARN("Invalid tile reduce arguments for GDA backend");
    return ROCSHMEM_ERROR;
  }

  T* pWrk    = reinterpret_cast<T*>(team_obj->pWrk);
  T* my_pWrk = &pWrk[my_pe_in_team * segment_capacity];

  const bool src_contiguous = gda_tile_is_contiguous(src_strides, start_coord, boundary, ndim);
  const size_t first_src_offset =
      gda_tile_src_offset(segment_start, src_strides, start_coord, boundary, ndim);
  const char* src_base = static_cast<const char*>(src_data) + first_src_offset * sizeof(T);

  // All workers must participate (the wavefront elects one lane to select the QP).
  auto [post_group, qp_index] = tile_select_qp<S>(root_pe_world, worker_id, worker_count);
  const size_t segment_bytes  = segment_elems * sizeof(T);

  if (src_contiguous && my_pe_in_team != root) {
    tile_put_contig_slices_nbi(reinterpret_cast<char*>(my_pWrk), src_base, segment_bytes, qp_index,
                               post_group, worker_id, worker_count);
    qps[qp_index].quiet(post_group);
  } else if (src_contiguous && my_pe_in_team == root) {
    const T* src_typed = reinterpret_cast<const T*>(src_base);
    if (worker_count == 1) {
      __builtin_memcpy(my_pWrk, src_typed, segment_bytes);
    } else {
      for (size_t elem = worker_id; elem < segment_elems; elem += worker_count)
        my_pWrk[elem] = src_typed[elem];
    }
  } else {
    // Pack strided source into the contiguous PE slot, then bulk-put to root.
    for (size_t elem = worker_id; elem < segment_elems; elem += worker_count) {
      const size_t tile_elem = segment_start + elem;
      const size_t src_offset =
          gda_tile_src_offset(tile_elem, src_strides, start_coord, boundary, ndim);
      my_pWrk[elem] =
          *reinterpret_cast<const T*>(static_cast<const char*>(src_data) + src_offset * sizeof(T));
    }

    if (my_pe_in_team != root) {
      // The leader posts the slot that every worker just packed.
      if constexpr (S == APIScope::Wavefront) {
        __builtin_amdgcn_wave_barrier();
      } else if constexpr (S == APIScope::Workgroup) {
        __syncthreads();
      }
      tile_put_contig_slices_nbi(reinterpret_cast<char*>(my_pWrk),
                                 reinterpret_cast<const char*>(my_pWrk), segment_bytes, qp_index,
                                 post_group, worker_id, worker_count);
      qps[qp_index].quiet(post_group);
    }
  }

  return ROCSHMEM_SUCCESS;
}

template <typename T, ROCSHMEM_OP Op>
__device__ inline void gda_tile_reduce_root_compute(
    rocshmem_team_t team, void* dst_data, const size_t* dst_strides, const size_t* start_coord,
    const size_t* boundary, int ndim, int root, size_t segment_start, size_t segment_elems,
    size_t segment_capacity, int worker_id, int worker_count) {
  GDATeam* team_obj   = reinterpret_cast<GDATeam*>(team);
  const int team_size = team_obj->num_pes;
  if (team_obj->my_pe != root) {
    return;
  }

  T* pWrk = reinterpret_cast<T*>(team_obj->pWrk);

  for (size_t elem = worker_id; elem < segment_elems; elem += worker_count) {
    T reduced_value = pWrk[elem];
    for (int src_pe_in_team = 1; src_pe_in_team < team_size; src_pe_in_team++) {
      T src_value = pWrk[src_pe_in_team * segment_capacity + elem];
      OpWrap<Op>::Calc(&src_value, &reduced_value, 0);
    }

    const size_t tile_elem = segment_start + elem;
    const size_t dst_offset =
        gda_tile_dst_offset(tile_elem, dst_strides, start_coord, boundary, ndim);
    char* dst_base                                           = static_cast<char*>(dst_data);
    *reinterpret_cast<T*>(dst_base + dst_offset * sizeof(T)) = reduced_value;
  }
}

__device__ inline void gda_tile_reduce_reset_psync(rocshmem_team_t team, int root, int worker_id,
                                                   int worker_count) {
  GDATeam* team_obj = reinterpret_cast<GDATeam*>(team);
  if (team_obj->my_pe != root) {
    return;
  }

  long* pSync = team_obj->reduce_pSync;
  for (int i = worker_id; i < team_obj->num_pes; i += worker_count) {
    pSync[i] = ROCSHMEM_SYNC_VALUE;
  }
}

template <typename T, ROCSHMEM_OP Op>
__device__ inline int GDAContext::tile_reduce_typed(rocshmem_team_t team, void* dst_data,
                                                    const void* src_data, const size_t* dst_strides,
                                                    const size_t* src_strides,
                                                    const size_t* start_coord,
                                                    const size_t* boundary, int ndim, int root) {
  assert_single_thread_caller();
  GDATeam* team_obj             = reinterpret_cast<GDATeam*>(team);
  long* pSync                   = team_obj->reduce_pSync;
  const int root_pe_world       = team_obj->get_pe_in_world(root);
  const size_t tile_elements    = gda_tile_num_elements(start_coord, boundary, ndim);
  const size_t pwrk_capacity    = (ROCSHMEM_REDUCE_MIN_WRKDATA_SIZE * sizeof(double)) / sizeof(T);
  const size_t segment_capacity = pwrk_capacity / team_obj->num_pes;

  if (tile_elements == 0) {
    LOGD_WARN("Tile reduce: invalid coordinate range (underflow or overflow)");
    return ROCSHMEM_ERROR;
  }

  if (segment_capacity == 0) {
    LOGD_WARN("Tile reduce type exceeds GDA pWrk capacity");
    return ROCSHMEM_ERROR;
  }

  if (team_obj->num_pes > static_cast<int>(ROCSHMEM_REDUCE_SYNC_SIZE)) {
    LOGD_WARN("Tile reduce team size exceeds GDA reduce_pSync capacity");
    return ROCSHMEM_ERROR;
  }

  const int qp_index = root_pe_world;

  long flag_val = 1;
  static_assert(QueuePair::can_inline<QueuePair::OpCode::RDMA_WRITE>(sizeof(flag_val)),
                "tile_reduce_typed flag value must be posted inline");

  for (size_t segment_start = 0; segment_start < tile_elements;
       segment_start += segment_capacity, flag_val++) {
    const size_t segment_elems = min(segment_capacity, tile_elements - segment_start);

    int result = tile_reduce_typed_impl<T, Op, APIScope::Thread>(
        team, src_data, src_strides, start_coord, boundary, ndim, root, segment_start,
        segment_elems, segment_capacity, 0, 1);
    if (result != ROCSHMEM_SUCCESS) {
      return result;
    }

    if (team_obj->my_pe == root) {
      pSync[team_obj->my_pe] = flag_val;
      for (int i = 0; i < team_obj->num_pes; i++) {
        wait_until(&pSync[i], ROCSHMEM_CMP_EQ, flag_val);
      }
      threadfence_system();
    } else {
      fence(root_pe_world);
      internal_putmem(&pSync[team_obj->my_pe], &flag_val, sizeof(flag_val), root_pe_world, qp_index,
                      PostGroup<WFCollectivity::Fanout>{root_pe_world});
    }

    gda_tile_reduce_root_compute<T, Op>(team, dst_data, dst_strides, start_coord, boundary, ndim,
                                        root, segment_start, segment_elems, segment_capacity, 0, 1);
    sync(team);
  }

  gda_tile_reduce_reset_psync(team, root, 0, 1);
  sync(team);
  return ROCSHMEM_SUCCESS;
}

template <typename T, ROCSHMEM_OP Op>
__device__ inline int GDAContext::tile_reduce_typed_wave(
    rocshmem_team_t team, void* dst_data, const void* src_data, const size_t* dst_strides,
    const size_t* src_strides, const size_t* start_coord, const size_t* boundary, int ndim,
    int root) {
  const int wave_id             = get_flat_block_id() % WF_SIZE;
  GDATeam* team_obj             = reinterpret_cast<GDATeam*>(team);
  long* pSync                   = team_obj->reduce_pSync;
  const int root_pe_world       = team_obj->get_pe_in_world(root);
  const size_t tile_elements    = gda_tile_num_elements(start_coord, boundary, ndim);
  const size_t pwrk_capacity    = (ROCSHMEM_REDUCE_MIN_WRKDATA_SIZE * sizeof(double)) / sizeof(T);
  const size_t segment_capacity = pwrk_capacity / team_obj->num_pes;

  if (tile_elements == 0) {
    LOGD_WARN("Tile reduce: invalid coordinate range (underflow or overflow)");
    return ROCSHMEM_ERROR;
  }

  if (segment_capacity == 0) {
    LOGD_WARN("Tile reduce type exceeds GDA pWrk capacity");
    return ROCSHMEM_ERROR;
  }

  if (team_obj->num_pes > static_cast<int>(ROCSHMEM_REDUCE_SYNC_SIZE)) {
    LOGD_WARN("Tile reduce team size exceeds GDA reduce_pSync capacity");
    return ROCSHMEM_ERROR;
  }

  const int qp_index = root_pe_world;

  long flag_val = 1;
  static_assert(QueuePair::can_inline<QueuePair::OpCode::RDMA_WRITE>(sizeof(flag_val)),
                "tile_reduce_typed_wave flag value must be posted inline");

  for (size_t segment_start = 0; segment_start < tile_elements;
       segment_start += segment_capacity, flag_val++) {
    const size_t segment_elems = min(segment_capacity, tile_elements - segment_start);

    int result = tile_reduce_typed_impl<T, Op, APIScope::Wavefront>(
        team, src_data, src_strides, start_coord, boundary, ndim, root, segment_start,
        segment_elems, segment_capacity, wave_id, WF_SIZE);
    if (result != ROCSHMEM_SUCCESS) {
      return result;
    }

    __builtin_amdgcn_wave_barrier();
    if (is_scope_leader<APIScope::Wavefront>()) {
      if (team_obj->my_pe == root) {
        pSync[team_obj->my_pe] = flag_val;
        for (int i = 0; i < team_obj->num_pes; i++) {
          wait_until(&pSync[i], ROCSHMEM_CMP_EQ, flag_val);
        }
        threadfence_system();
      } else {
        fence(root_pe_world);
        internal_putmem(&pSync[team_obj->my_pe], &flag_val, sizeof(flag_val), root_pe_world,
                        qp_index, PostGroup<WFCollectivity::Fanout>{root_pe_world});
      }
    }

    __builtin_amdgcn_wave_barrier();
    gda_tile_reduce_root_compute<T, Op>(team, dst_data, dst_strides, start_coord, boundary, ndim,
                                        root, segment_start, segment_elems, segment_capacity,
                                        wave_id, WF_SIZE);
    sync_wave(team);
  }

  gda_tile_reduce_reset_psync(team, root, wave_id, WF_SIZE);
  sync_wave(team);
  return ROCSHMEM_SUCCESS;
}

template <typename T, ROCSHMEM_OP Op>
__device__ inline int GDAContext::tile_reduce_typed_wg(rocshmem_team_t team, void* dst_data,
                                                       const void* src_data,
                                                       const size_t* dst_strides,
                                                       const size_t* src_strides,
                                                       const size_t* start_coord,
                                                       const size_t* boundary, int ndim, int root) {
  const int thread_id           = get_flat_block_id();
  const int block_size          = get_flat_block_size();
  GDATeam* team_obj             = reinterpret_cast<GDATeam*>(team);
  long* pSync                   = team_obj->reduce_pSync;
  const int root_pe_world       = team_obj->get_pe_in_world(root);
  const size_t tile_elements    = gda_tile_num_elements(start_coord, boundary, ndim);
  const size_t pwrk_capacity    = (ROCSHMEM_REDUCE_MIN_WRKDATA_SIZE * sizeof(double)) / sizeof(T);
  const size_t segment_capacity = pwrk_capacity / team_obj->num_pes;

  if (tile_elements == 0) {
    LOGD_WARN("Tile reduce: invalid coordinate range (underflow or overflow)");
    return ROCSHMEM_ERROR;
  }

  if (segment_capacity == 0) {
    LOGD_WARN("Tile reduce type exceeds GDA pWrk capacity");
    return ROCSHMEM_ERROR;
  }

  if (team_obj->num_pes > static_cast<int>(ROCSHMEM_REDUCE_SYNC_SIZE)) {
    LOGD_WARN("Tile reduce team size exceeds GDA reduce_pSync capacity");
    return ROCSHMEM_ERROR;
  }

  const int qp_index = root_pe_world;

  long flag_val = 1;
  static_assert(QueuePair::can_inline<QueuePair::OpCode::RDMA_WRITE>(sizeof(flag_val)),
                "tile_reduce_typed_wg flag value must be posted inline");

  for (size_t segment_start = 0; segment_start < tile_elements;
       segment_start += segment_capacity, flag_val++) {
    const size_t segment_elems = min(segment_capacity, tile_elements - segment_start);

    int result = tile_reduce_typed_impl<T, Op, APIScope::Workgroup>(
        team, src_data, src_strides, start_coord, boundary, ndim, root, segment_start,
        segment_elems, segment_capacity, thread_id, block_size);
    if (result != ROCSHMEM_SUCCESS) {
      return result;
    }

    __syncthreads();
    if (is_scope_leader<APIScope::Workgroup>()) {
      if (team_obj->my_pe == root) {
        pSync[team_obj->my_pe] = flag_val;
        for (int i = 0; i < team_obj->num_pes; i++) {
          wait_until(&pSync[i], ROCSHMEM_CMP_EQ, flag_val);
        }
        threadfence_system();
      } else {
        fence(root_pe_world);
        internal_putmem(&pSync[team_obj->my_pe], &flag_val, sizeof(flag_val), root_pe_world,
                        qp_index, PostGroup<WFCollectivity::Fanout>{root_pe_world});
      }
    }

    __syncthreads();
    gda_tile_reduce_root_compute<T, Op>(team, dst_data, dst_strides, start_coord, boundary, ndim,
                                        root, segment_start, segment_elems, segment_capacity,
                                        thread_id, block_size);
    sync_wg(team);
  }

  gda_tile_reduce_reset_psync(team, root, thread_id, block_size);
  sync_wg(team);
  return ROCSHMEM_SUCCESS;
}

template <typename T, ROCSHMEM_OP Op>
__device__ inline int gda_tile_reduce_typed(GDAContext* ctx, rocshmem_team_t team, void* dst_data,
                                            const void* src_data, const size_t* dst_strides,
                                            const size_t* src_strides, const size_t* start_coord,
                                            const size_t* boundary, int ndim, int root) {
  return ctx->tile_reduce_typed<T, Op>(team, dst_data, src_data, dst_strides, src_strides,
                                       start_coord, boundary, ndim, root);
}

template <typename T, ROCSHMEM_OP Op>
__device__ inline int gda_tile_reduce_typed_wave(GDAContext* ctx, rocshmem_team_t team,
                                                 void* dst_data, const void* src_data,
                                                 const size_t* dst_strides,
                                                 const size_t* src_strides,
                                                 const size_t* start_coord, const size_t* boundary,
                                                 int ndim, int root) {
  return ctx->tile_reduce_typed_wave<T, Op>(team, dst_data, src_data, dst_strides, src_strides,
                                            start_coord, boundary, ndim, root);
}

template <typename T, ROCSHMEM_OP Op>
__device__ inline int gda_tile_reduce_typed_wg(GDAContext* ctx, rocshmem_team_t team,
                                               void* dst_data, const void* src_data,
                                               const size_t* dst_strides, const size_t* src_strides,
                                               const size_t* start_coord, const size_t* boundary,
                                               int ndim, int root) {
  return ctx->tile_reduce_typed_wg<T, Op>(team, dst_data, src_data, dst_strides, src_strides,
                                          start_coord, boundary, ndim, root);
}

#define GDA_TILE_REDUCE_DISPATCH_CASES(TYPED_FN)                                                   \
  case ROCSHMEM_TILE_ELEMENT_INT8:                                                                 \
    return TYPED_FN<signed char, Op>(ctx, team, dst_data, src_data, dst_strides, src_strides,      \
                                     start_coord, boundary, ndim, root);                           \
  case ROCSHMEM_TILE_ELEMENT_UINT8:                                                                \
    return TYPED_FN<unsigned char, Op>(ctx, team, dst_data, src_data, dst_strides, src_strides,    \
                                       start_coord, boundary, ndim, root);                         \
  case ROCSHMEM_TILE_ELEMENT_INT16:                                                                \
  case ROCSHMEM_TILE_ELEMENT_SHORT:                                                                \
    return TYPED_FN<short, Op>(ctx, team, dst_data, src_data, dst_strides, src_strides,            \
                               start_coord, boundary, ndim, root);                                 \
  case ROCSHMEM_TILE_ELEMENT_UINT16:                                                               \
  case ROCSHMEM_TILE_ELEMENT_USHORT:                                                               \
    return TYPED_FN<unsigned short, Op>(ctx, team, dst_data, src_data, dst_strides, src_strides,   \
                                        start_coord, boundary, ndim, root);                        \
  case ROCSHMEM_TILE_ELEMENT_INT32:                                                                \
  case ROCSHMEM_TILE_ELEMENT_INT:                                                                  \
    return TYPED_FN<int, Op>(ctx, team, dst_data, src_data, dst_strides, src_strides, start_coord, \
                             boundary, ndim, root);                                                \
  case ROCSHMEM_TILE_ELEMENT_UINT32:                                                               \
  case ROCSHMEM_TILE_ELEMENT_UINT:                                                                 \
    return TYPED_FN<unsigned int, Op>(ctx, team, dst_data, src_data, dst_strides, src_strides,     \
                                      start_coord, boundary, ndim, root);                          \
  case ROCSHMEM_TILE_ELEMENT_LONG:                                                                 \
    return TYPED_FN<long, Op>(ctx, team, dst_data, src_data, dst_strides, src_strides,             \
                              start_coord, boundary, ndim, root);                                  \
  case ROCSHMEM_TILE_ELEMENT_ULONG:                                                                \
    return TYPED_FN<unsigned long, Op>(ctx, team, dst_data, src_data, dst_strides, src_strides,    \
                                       start_coord, boundary, ndim, root);                         \
  case ROCSHMEM_TILE_ELEMENT_INT64:                                                                \
  case ROCSHMEM_TILE_ELEMENT_LONGLONG:                                                             \
    return TYPED_FN<long long, Op>(ctx, team, dst_data, src_data, dst_strides, src_strides,        \
                                   start_coord, boundary, ndim, root);                             \
  case ROCSHMEM_TILE_ELEMENT_UINT64:                                                               \
  case ROCSHMEM_TILE_ELEMENT_ULONGLONG:                                                            \
    return TYPED_FN<unsigned long long, Op>(ctx, team, dst_data, src_data, dst_strides,            \
                                            src_strides, start_coord, boundary, ndim, root);       \
  case ROCSHMEM_TILE_ELEMENT_FLOAT:                                                                \
    return TYPED_FN<float, Op>(ctx, team, dst_data, src_data, dst_strides, src_strides,            \
                               start_coord, boundary, ndim, root);                                 \
  case ROCSHMEM_TILE_ELEMENT_DOUBLE:                                                               \
    return TYPED_FN<double, Op>(ctx, team, dst_data, src_data, dst_strides, src_strides,           \
                                start_coord, boundary, ndim, root)

#define GDA_TILE_REDUCE_DISPATCH_DEF(DISPATCH_FN, TYPED_FN)                             \
  template <ROCSHMEM_OP Op>                                                             \
  __device__ inline int DISPATCH_FN(                                                    \
      GDAContext* ctx, rocshmem_team_t team, void* dst_data, const void* src_data,      \
      const size_t* dst_strides, const size_t* src_strides, const size_t* start_coord,  \
      const size_t* boundary, int ndim, [[maybe_unused]] size_t element_size, int root, \
      uint64_t flags) {                                                                 \
    const auto element_type = static_cast<ROCSHMEM_TILE_ELEMENT_TYPE>(                  \
        (flags & ROCSHMEM_TILE_ELEMENT_TYPE_MASK) >> ROCSHMEM_TILE_ELEMENT_TYPE_SHIFT); \
                                                                                        \
    switch (element_type) {                                                             \
      GDA_TILE_REDUCE_DISPATCH_CASES(TYPED_FN);                                         \
    default:                                                                            \
      LOGD_WARN("Tile reduce element type not specified for GDA backend");              \
      return ROCSHMEM_ERROR;                                                            \
    }                                                                                   \
  }

GDA_TILE_REDUCE_DISPATCH_DEF(gda_tile_reduce_dispatch, gda_tile_reduce_typed)
GDA_TILE_REDUCE_DISPATCH_DEF(gda_tile_reduce_wave_dispatch, gda_tile_reduce_typed_wave)
GDA_TILE_REDUCE_DISPATCH_DEF(gda_tile_reduce_wg_dispatch, gda_tile_reduce_typed_wg)

#undef GDA_TILE_REDUCE_DISPATCH_DEF
#undef GDA_TILE_REDUCE_DISPATCH_CASES

// SUM Reductions - Type-erased implementations
__device__ inline int GDAContext::tile_sum_reduce(rocshmem_team_t team, void* dst_data,
                                                  const void* src_data, const size_t* dst_strides,
                                                  const size_t* src_strides,
                                                  const size_t* start_coord, const size_t* boundary,
                                                  int ndim, size_t element_size, int root,
                                                  uint64_t flags) {
  return gda_tile_reduce_dispatch<ROCSHMEM_SUM>(this, team, dst_data, src_data, dst_strides,
                                                src_strides, start_coord, boundary, ndim,
                                                element_size, root, flags);
}

__device__ inline int GDAContext::tile_sum_reduce_wave(
    rocshmem_team_t team, void* dst_data, const void* src_data, const size_t* dst_strides,
    const size_t* src_strides, const size_t* start_coord, const size_t* boundary, int ndim,
    size_t element_size, int root, uint64_t flags) {
  return gda_tile_reduce_wave_dispatch<ROCSHMEM_SUM>(this, team, dst_data, src_data, dst_strides,
                                                     src_strides, start_coord, boundary, ndim,
                                                     element_size, root, flags);
}

__device__ inline int GDAContext::tile_sum_reduce_wg(
    rocshmem_team_t team, void* dst_data, const void* src_data, const size_t* dst_strides,
    const size_t* src_strides, const size_t* start_coord, const size_t* boundary, int ndim,
    size_t element_size, int root, uint64_t flags) {
  return gda_tile_reduce_wg_dispatch<ROCSHMEM_SUM>(this, team, dst_data, src_data, dst_strides,
                                                   src_strides, start_coord, boundary, ndim,
                                                   element_size, root, flags);
}

// MAX Reductions - Type-erased interface
__device__ inline int GDAContext::tile_max_reduce(rocshmem_team_t team, void* dst_data,
                                                  const void* src_data, const size_t* dst_strides,
                                                  const size_t* src_strides,
                                                  const size_t* start_coord, const size_t* boundary,
                                                  int ndim, size_t element_size, int root,
                                                  uint64_t flags) {
  return gda_tile_reduce_dispatch<ROCSHMEM_MAX>(this, team, dst_data, src_data, dst_strides,
                                                src_strides, start_coord, boundary, ndim,
                                                element_size, root, flags);
}

__device__ inline int GDAContext::tile_max_reduce_wave(
    rocshmem_team_t team, void* dst_data, const void* src_data, const size_t* dst_strides,
    const size_t* src_strides, const size_t* start_coord, const size_t* boundary, int ndim,
    size_t element_size, int root, uint64_t flags) {
  return gda_tile_reduce_wave_dispatch<ROCSHMEM_MAX>(this, team, dst_data, src_data, dst_strides,
                                                     src_strides, start_coord, boundary, ndim,
                                                     element_size, root, flags);
}

__device__ inline int GDAContext::tile_max_reduce_wg(
    rocshmem_team_t team, void* dst_data, const void* src_data, const size_t* dst_strides,
    const size_t* src_strides, const size_t* start_coord, const size_t* boundary, int ndim,
    size_t element_size, int root, uint64_t flags) {
  return gda_tile_reduce_wg_dispatch<ROCSHMEM_MAX>(this, team, dst_data, src_data, dst_strides,
                                                   src_strides, start_coord, boundary, ndim,
                                                   element_size, root, flags);
}

// MIN Reductions - Type-erased interface
__device__ inline int GDAContext::tile_min_reduce(rocshmem_team_t team, void* dst_data,
                                                  const void* src_data, const size_t* dst_strides,
                                                  const size_t* src_strides,
                                                  const size_t* start_coord, const size_t* boundary,
                                                  int ndim, size_t element_size, int root,
                                                  uint64_t flags) {
  return gda_tile_reduce_dispatch<ROCSHMEM_MIN>(this, team, dst_data, src_data, dst_strides,
                                                src_strides, start_coord, boundary, ndim,
                                                element_size, root, flags);
}

__device__ inline int GDAContext::tile_min_reduce_wave(
    rocshmem_team_t team, void* dst_data, const void* src_data, const size_t* dst_strides,
    const size_t* src_strides, const size_t* start_coord, const size_t* boundary, int ndim,
    size_t element_size, int root, uint64_t flags) {
  return gda_tile_reduce_wave_dispatch<ROCSHMEM_MIN>(this, team, dst_data, src_data, dst_strides,
                                                     src_strides, start_coord, boundary, ndim,
                                                     element_size, root, flags);
}

__device__ inline int GDAContext::tile_min_reduce_wg(
    rocshmem_team_t team, void* dst_data, const void* src_data, const size_t* dst_strides,
    const size_t* src_strides, const size_t* start_coord, const size_t* boundary, int ndim,
    size_t element_size, int root, uint64_t flags) {
  return gda_tile_reduce_wg_dispatch<ROCSHMEM_MIN>(this, team, dst_data, src_data, dst_strides,
                                                   src_strides, start_coord, boundary, ndim,
                                                   element_size, root, flags);
}

// Rooted SUM Reduction operations
// Rooted MAX Reduction operations
// Rooted MIN Reduction operations
}  // namespace rocshmem

#endif  // LIBRARY_SRC_GDA_CONTEXT_TMPL_DEVICE_HPP_
