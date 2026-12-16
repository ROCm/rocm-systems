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

#include "rocshmem/rocshmem.hpp"
#include "context_incl.hpp"
#include "context_gda_tmpl_device.hpp"
#include "util.hpp"
#include "gda_team.hpp"

namespace rocshmem {

/**
 * Thread-level collectives (sync, barrier, ...) are single-thread calls by contract. Checks, in
 * debug builds only, that at most one lane of the calling wavefront is active.
 */
[[maybe_unused]] static __device__ __forceinline__ void assert_single_thread_caller() {
  assert(get_active_lane_count() == 1);
}

__device__ void GDAContext::internal_direct_barrier(int pe, int PE_start, int stride, int n_pes,
                                                    int64_t* pSync) {
  int64_t flag_val{1};
  if (pe == PE_start) {
    // Go through all PE offsets (except current offset = 0)
    // and wait until they all reach
#if defined(__gfx90a__)
    __threadfence_system();
#endif /* __gfx90a__ */
    for (int i = 1; i < n_pes; i++) {
      wait_until(&pSync[i], ROCSHMEM_CMP_EQ, flag_val);
      pSync[i] = ROCSHMEM_SYNC_VALUE;
    }
    __threadfence_system();

    // Announce to other PEs that all have reached
    for (int i = 1, j = PE_start + stride; i < n_pes; ++i, j += stride) {
      pSync[0] = flag_val;
      PostGroup<WFCollectivity::Fanout> post_group{j};
      internal_putmem(&pSync[0], &pSync[0], sizeof(*pSync), j, j, post_group);
#if defined(__gfx90a__)
      __threadfence_system();
#endif /* __gfx90a__ */
    }
    pSync[0] = ROCSHMEM_SYNC_VALUE;
  } else {
    // Mark current PE offset as reached
    size_t pe_offset = (pe - PE_start) / stride;
    pSync[pe_offset] = flag_val;
    PostGroup<WFCollectivity::Fanout> post_group{PE_start};
    internal_putmem(&pSync[pe_offset], &pSync[pe_offset], sizeof(*pSync), PE_start, PE_start,
                    post_group);
#if defined(__gfx90a__)
    __threadfence_system();
#endif /* __gfx90a__ */
    wait_until(&pSync[0], ROCSHMEM_CMP_EQ, flag_val);
    pSync[0]         = ROCSHMEM_SYNC_VALUE;
    pSync[pe_offset] = ROCSHMEM_SYNC_VALUE;
    __threadfence_system();
  }
}

__device__ void GDAContext::internal_direct_barrier_wg(int pe, int PE_start, int stride, int n_pes,
                                                       int64_t* pSync) {
  // Uniform by API contract (see wave_uniform): the root/non-root split
  // contains barriers, and n_pes/stride bound the cooperative announce
  // loops, which stay scalar loops only if their bounds are uniform.
  pe       = wave_uniform(pe);
  PE_start = wave_uniform(PE_start);
  stride   = wave_uniform(stride);
  n_pes    = wave_uniform(n_pes);
  int64_t flag_val{1};
  static_assert(QueuePair::can_inline<QueuePair::OpCode::RDMA_WRITE>(sizeof(flag_val)),
                "internal_direct_barrier_wg flag value must be posted inline");

  if (pe == PE_start) {
    int tid        = get_flat_block_id();
    int block_size = get_flat_block_size();

    // Go through all PE offsets (except current offset = 0) and wait until they all reach
    for (int j = tid + 1; j < n_pes; j += block_size) {
      wait_until(&pSync[j], ROCSHMEM_CMP_EQ, flag_val);
      pSync[j] = ROCSHMEM_SYNC_VALUE;
    }

    __syncthreads();

    // Announce to other PEs that all have reached
    for (int i = tid + 1; i < n_pes; i += block_size) {
      int j = PE_start + i * stride;
      PostGroup<WFCollectivity::Fanout> post_group{j};
      internal_putmem_nbi(&pSync[0], &flag_val, sizeof(*pSync), j, j, post_group);
    }

    /* Quiet QPs, when they're used. No need for IPC quiet: sizeof(flag_val) too small for SDMA
     * and callers (only internal_sync_wg) use __threadfence_system() anyway */
    for (int i = tid + 1; i < n_pes; i += block_size) {
      int j = PE_start + i * stride;
      qps[j].quiet(PostGroup<WFCollectivity::Fanout>{j});
    }

    __syncthreads();

    if (is_scope_leader<APIScope::Workgroup>()) {
      pSync[0] = ROCSHMEM_SYNC_VALUE;
    }
  } else {
    if (is_scope_leader<APIScope::Workgroup>()) {
      // Mark current PE offset as reached
      size_t pe_offset = (pe - PE_start) / stride;
      PostGroup<WFCollectivity::Fanout> post_group{PE_start};
      internal_putmem(&pSync[pe_offset], &flag_val, sizeof(*pSync), PE_start, PE_start, post_group);
      wait_until(&pSync[0], ROCSHMEM_CMP_EQ, flag_val);
      pSync[0] = ROCSHMEM_SYNC_VALUE;
      __threadfence_system();
    }
  }
}

__device__ void GDAContext::internal_atomic_barrier(int pe, int PE_start, int stride, int n_pes,
                                                    int64_t* pSync) {
  int64_t flag_val{1};
  if (pe == PE_start) {
    wait_until(&pSync[0], ROCSHMEM_CMP_EQ, (int64_t)(n_pes - 1));
    pSync[0] = ROCSHMEM_SYNC_VALUE;
    __threadfence_system();

    pSync[0] = flag_val;
    for (int i = 1, j = PE_start + stride; i < n_pes; ++i, j += stride) {
      PostGroup<WFCollectivity::Fanout> post_group{j};
      internal_putmem_nbi(&pSync[0], &pSync[0], sizeof(*pSync), j, j, post_group);
    }
    quiet();
    pSync[0] = ROCSHMEM_SYNC_VALUE;
  } else {
    PostGroup<WFCollectivity::Fanout> post_group{PE_start};
    internal_amo_add<int64_t>(&pSync[0], flag_val, PE_start, PE_start, post_group);
    wait_until(&pSync[0], ROCSHMEM_CMP_EQ, flag_val);
    pSync[0] = ROCSHMEM_SYNC_VALUE;
    __threadfence_system();
  }
}

__device__ void GDAContext::internal_sync(int pe, int PE_start, int stride, int PE_size,
                                          int64_t* pSync) {
  if (PE_size < 64) {
    internal_direct_barrier(pe, PE_start, stride, PE_size, pSync);
  } else {
    internal_atomic_barrier(pe, PE_start, stride, PE_size, pSync);
  }
}

__device__ void GDAContext::internal_sync_wave(int pe, int PE_start, int stride, int PE_size,
                                               int64_t* pSync) {
  // Uniform by API contract: polled by the barrier's wait_until loops, which
  // otherwise run with a vector address and an exec-mask loop exit. pSync is
  // a symmetric-heap (global) buffer, as wave_uniform requires for pointers.
  pSync = wave_uniform(pSync);
  if (is_scope_leader<APIScope::Wavefront>()) {
    internal_sync(pe, PE_start, stride, PE_size, pSync);
  }
}

__device__ void GDAContext::internal_sync_wg(int pe, int PE_start, int stride, int PE_size,
                                             int64_t* pSync) {
  // Uniform by API contract: PE_size picks between paths that contain
  // barriers; pSync as in internal_sync_wave.
  PE_size = wave_uniform(PE_size);
  pSync   = wave_uniform(pSync);
  __syncthreads();
  if (PE_size < 64) {
    internal_direct_barrier_wg(pe, PE_start, stride, PE_size, pSync);
  } else {
    if (is_scope_leader<APIScope::Workgroup>()) {
      internal_atomic_barrier(pe, PE_start, stride, PE_size, pSync);
    }
  }
  __threadfence_system();
  __syncthreads();
}

__device__ void GDAContext::sync(rocshmem_team_t team) {
  assert_single_thread_caller();
  GDATeam* team_obj = reinterpret_cast<GDATeam*>(team);

  int pe        = team_obj->my_pe_in_world;
  int pe_start  = team_obj->tinfo_wrt_world->pe_start;
  int pe_stride = team_obj->tinfo_wrt_world->stride;
  int pe_size   = team_obj->num_pes;
  long* p_sync  = team_obj->barrier_pSync;

  internal_sync(pe, pe_start, pe_stride, pe_size, p_sync);
}

__device__ void GDAContext::sync_wave(rocshmem_team_t team) {
  GDATeam* team_obj = reinterpret_cast<GDATeam*>(team);

  int pe        = team_obj->my_pe_in_world;
  int pe_start  = team_obj->tinfo_wrt_world->pe_start;
  int pe_stride = team_obj->tinfo_wrt_world->stride;
  int pe_size   = team_obj->num_pes;
  long* p_sync  = team_obj->barrier_pSync;

  internal_sync_wave(pe, pe_start, pe_stride, pe_size, p_sync);
}

__device__ void GDAContext::sync_wg(rocshmem_team_t team) {
  GDATeam* team_obj = reinterpret_cast<GDATeam*>(team);

  int pe        = team_obj->my_pe_in_world;
  int pe_start  = team_obj->tinfo_wrt_world->pe_start;
  int pe_stride = team_obj->tinfo_wrt_world->stride;
  int pe_size   = team_obj->num_pes;
  long* p_sync  = team_obj->barrier_pSync;

  internal_sync_wg(pe, pe_start, pe_stride, pe_size, p_sync);
}

__device__ void GDAContext::sync_all() {
  assert_single_thread_caller();
  internal_sync(constmem.my_pe, 0, 1, constmem.num_pes, barrier_sync);
}

__device__ void GDAContext::sync_all_wave() {
  internal_sync_wave(constmem.my_pe, 0, 1, constmem.num_pes, barrier_sync);
}

__device__ void GDAContext::sync_all_wg() {
  internal_sync_wg(constmem.my_pe, 0, 1, constmem.num_pes, barrier_sync);
}

__device__ void GDAContext::barrier_all() {
  assert_single_thread_caller();
  quiet();
  sync_all();
}

__device__ void GDAContext::barrier_all_wave() {
  quiet();
  sync_all_wave();
}

__device__ void GDAContext::barrier_all_wg() {
  if (is_wave_zero_in_block()) {
    quiet();
  }
  sync_all_wg();
  __syncthreads();
}

__device__ void GDAContext::barrier(rocshmem_team_t team) {
  assert_single_thread_caller();
  GDATeam* team_obj = reinterpret_cast<GDATeam*>(team);

  int pe        = team_obj->my_pe_in_world;
  int pe_start  = team_obj->tinfo_wrt_world->pe_start;
  int pe_stride = team_obj->tinfo_wrt_world->stride;
  int pe_size   = team_obj->num_pes;
  long* p_sync  = team_obj->barrier_pSync;

  quiet();
  internal_sync(pe, pe_start, pe_stride, pe_size, p_sync);
}

__device__ void GDAContext::barrier_wave(rocshmem_team_t team) {
  GDATeam* team_obj = reinterpret_cast<GDATeam*>(team);

  int pe        = team_obj->my_pe_in_world;
  int pe_start  = team_obj->tinfo_wrt_world->pe_start;
  int pe_stride = team_obj->tinfo_wrt_world->stride;
  int pe_size   = team_obj->num_pes;
  long* p_sync  = team_obj->barrier_pSync;

  quiet();
  internal_sync_wave(pe, pe_start, pe_stride, pe_size, p_sync);
}

__device__ void GDAContext::barrier_wg(rocshmem_team_t team) {
  GDATeam* team_obj = reinterpret_cast<GDATeam*>(team);

  int pe        = team_obj->my_pe_in_world;
  int pe_start  = team_obj->tinfo_wrt_world->pe_start;
  int pe_stride = team_obj->tinfo_wrt_world->stride;
  int pe_size   = team_obj->num_pes;
  long* p_sync  = team_obj->barrier_pSync;

  if (is_wave_zero_in_block()) {
    quiet();
  }
  internal_sync_wg(pe, pe_start, pe_stride, pe_size, p_sync);
  __syncthreads();
}

__device__ void GDAContext::internal_put_broadcastmem_wave(void* dst, const void* src, int nelems,
                                                           int pe_root, int pe_start, int stride,
                                                           int pe_size) {  // NOLINT(runtime/int)
  // Uniform by API contract: root selection and a loop of putmem_nbi_wave calls.
  pe_root  = wave_uniform(pe_root);
  pe_start = wave_uniform(pe_start);
  stride   = wave_uniform(stride);
  pe_size  = wave_uniform(pe_size);
  if (constmem.my_pe == pe_root) {
    int finish = pe_start + stride * pe_size;
    for (int i = pe_start; i < finish; i += stride) {
      if (i != constmem.my_pe) {
        internal_putmem_nbi_wave(dst, src, nelems, i, i);
      }
    }
    memcpy_wave<MemcpyKind::Put>(dst, const_cast<void*>(src), nelems);
  }
}

__device__ void GDAContext::internal_get_broadcastmem_wave(void* dst, const void* src, int nelems,
                                                           int pe_root) {  // NOLINT(runtime/int)
  // Uniform by API contract: root selection.
  pe_root = wave_uniform(pe_root);
  if (constmem.my_pe != pe_root) {
    internal_getmem_wave(dst, src, nelems, pe_root, pe_root);
  } else {
    memcpy_wave<MemcpyKind::Get>(dst, const_cast<void*>(src), nelems);
  }
}

__device__ int GDAContext::broadcastmem_wave(rocshmem_team_t team, void* dest, const void* source,
                                             int nelems, int PE_root) {
  if (dest == nullptr || source == nullptr || team == ROCSHMEM_TEAM_INVALID)
    return ROCSHMEM_ERROR;

  internal_broadcastmem_wave(team, dest, source, nelems, PE_root);
  return ROCSHMEM_SUCCESS;
}

__device__ void GDAContext::internal_broadcastmem_wave(rocshmem_team_t team, void* dst,
                                                       const void* src, int nelems, int pe_root) {
  // Uniform by API contract: picks between paths that contain barriers.
  nelems = wave_uniform(nelems);
  if (nelems < 512) {
    broadcastmem_linear_thread_puts_wave(team, dst, src, nelems, pe_root);
    return;
  }

  GDATeam* team_obj = reinterpret_cast<GDATeam*>(team);
  int stride        = wave_uniform(team_obj->tinfo_wrt_world->stride);
  int pe_start      = wave_uniform(team_obj->tinfo_wrt_world->pe_start);
  int pe_size       = wave_uniform(team_obj->tinfo_wrt_world->size);
  long* p_sync      = team_obj->bcast_pSync;
  // Passed pe_root is relative to team, convert to world root
  int pe_root_world = team_obj->get_pe_in_world(pe_root);

  if (constmem.num_pes < 4) {  // TODO: optimized for IPC
    internal_put_broadcastmem_wave(dst, src, nelems, pe_root_world, pe_start, stride, pe_size);
  } else {
    internal_get_broadcastmem_wave(dst, src, nelems, pe_root_world);
  }

  // Synchronize on completion of broadcast
  internal_sync_wave(constmem.my_pe, pe_start, stride, pe_size, p_sync);
}

__device__ void GDAContext::internal_put_broadcastmem_wg(void* dst, const void* src, int nelems,
                                                         int pe_root, int pe_start, int stride,
                                                         int pe_size) {  // NOLINT(runtime/int)
  // Uniform by API contract: root selection and a loop of putmem_nbi_wg calls.
  pe_root  = wave_uniform(pe_root);
  pe_start = wave_uniform(pe_start);
  stride   = wave_uniform(stride);
  pe_size  = wave_uniform(pe_size);
  if (constmem.my_pe == pe_root) {
    int finish = pe_start + stride * pe_size;
    for (int i = pe_start; i < finish; i += stride) {
      if (constmem.my_pe != i)
        internal_putmem_nbi_wg(dst, src, nelems, i, i);
    }
    memcpy_wg<MemcpyKind::Put>(dst, const_cast<void*>(src), nelems);
  }
}

__device__ void GDAContext::internal_get_broadcastmem_wg(void* dst, const void* src, int nelems,
                                                         int pe_root) {
  // Uniform by API contract: root selection (getmem_wg can contain a barrier).
  pe_root = wave_uniform(pe_root);
  if (constmem.my_pe == pe_root) {
    memcpy_wg<MemcpyKind::Put>(dst, const_cast<void*>(src), nelems);
  } else {
    internal_getmem_wg(dst, src, nelems, pe_root, pe_root);
  }
}

__device__ void GDAContext::broadcastmem_wg(rocshmem_team_t team, void* dst, const void* src,
                                            int nelems, int pe_root) {
  internal_broadcastmem_wg(team, dst, src, nelems, pe_root);
}

__device__ void GDAContext::internal_broadcastmem_wg(rocshmem_team_t team, void* dst,
                                                     const void* src, int nelems, int pe_root) {
  // Uniform by API contract: picks between paths that contain barriers.
  nelems = wave_uniform(nelems);
  if (nelems < 512) {
    broadcastmem_linear_thread_puts_wg(team, dst, src, nelems, pe_root);
    return;
  }

  GDATeam* team_obj = reinterpret_cast<GDATeam*>(team);
  int stride        = wave_uniform(team_obj->tinfo_wrt_world->stride);
  int pe_start      = wave_uniform(team_obj->tinfo_wrt_world->pe_start);
  int pe_size       = wave_uniform(team_obj->tinfo_wrt_world->size);
  long* p_sync      = team_obj->bcast_pSync;
  // Passed pe_root is relative to team, convert to world root
  int pe_root_world = team_obj->get_pe_in_world(pe_root);

  if (constmem.num_pes < 4) {  // TODO: optimized for IPC
    internal_put_broadcastmem_wg(dst, src, nelems, pe_root_world, pe_start, stride, pe_size);
  } else {
    internal_get_broadcastmem_wg(dst, src, nelems, pe_root_world);
  }

  // Synchronize on completion of broadcast
  internal_sync_wg(constmem.my_pe, pe_start, stride, pe_size, p_sync);
}

__device__ void GDAContext::broadcastmem_linear_thread_puts_wave(rocshmem_team_t team, void* dst,
                                                                 const void* src, int nelems,
                                                                 int PE_root) {
  GDATeam* team_obj = reinterpret_cast<GDATeam*>(team);

  int pe_size       = team_obj->num_pes;
  long* pSync       = team_obj->bcast_pSync;
  int pe_root_world = team_obj->get_pe_in_world(PE_root);
  // Monotonic and never reset, so a fast root cannot outrun a slow poller.
  long expected = static_cast<long>(team_obj->bcast_sequence_number + 1);

  // Lane id within the calling wave, so waves other than wave 0 also work.
  int tid       = get_flat_block_id() % WF_SIZE;
  int step_size = get_flat_block_size() < WF_SIZE ? get_flat_block_size() : WF_SIZE;

  // Root: each lane puts src to its assigned subset of dest PEs, then
  // signals slot pe_size on that PE - the single counter every PE polls.
  if (constmem.my_pe == pe_root_world) {
    for (int j = tid; j < pe_size; j += step_size) {
      int dest_pe = team_obj->get_pe_in_world(j);
      PostGroup<WFCollectivity::Fanout> post_group{dest_pe};
      qps[dest_pe].put_nbi(dst, src, nelems, post_group, PostOpt{RingDB<false>});
      qps[dest_pe].atomic_add(&pSync[ROCSHMEM_BCAST_SYNC_SIZE - 1], 1, post_group);
    }
    // Belt and suspenders with the sync_wave(team) below, matching the
    // _wg variant and the alltoall/fcollect _wave variants.
    for (int j = tid; j < pe_size; j += step_size) {
      int dest_pe = team_obj->get_pe_in_world(j);
      qps[dest_pe].quiet(PostGroup<WFCollectivity::Fanout>{dest_pe});
    }
  }

  // All PEs (including root, which signals itself) poll that slot.
  // BCAST_SYNC_SIZE - 1 is used instead of pe_size because the
  // barrier algorithms never touch it, unlike pe_size, which a
  // >=BCAST_SYNC_SIZE-PE team would alias into the next pool
  // index's slot 0.
  long* sync_flag = &pSync[ROCSHMEM_BCAST_SYNC_SIZE - 1];
  while (uncached_load(sync_flag) < expected) {
  }

  if (is_scope_leader<APIScope::Wavefront>()) {
    team_obj->bcast_sequence_number++;
  }

  sync_wave(team);
}

__device__ void GDAContext::broadcastmem_linear_thread_puts_wg(rocshmem_team_t team, void* dst,
                                                               const void* src, int nelems,
                                                               int PE_root) {
  GDATeam* team_obj = reinterpret_cast<GDATeam*>(team);

  int pe_size       = team_obj->num_pes;
  long* pSync       = team_obj->bcast_pSync;
  int pe_root_world = team_obj->get_pe_in_world(PE_root);
  long expected     = static_cast<long>(team_obj->bcast_sequence_number + 1);

  int tid = get_flat_block_id();
  // Workgroup variant: every thread in the block takes a distinct dest PE.
  int step_size = get_flat_block_size();

  if (constmem.my_pe == pe_root_world) {
    for (int j = tid; j < pe_size; j += step_size) {
      int dest_pe = team_obj->get_pe_in_world(j);
      PostGroup<WFCollectivity::Fanout> post_group{dest_pe};
      qps[dest_pe].put_nbi(dst, src, nelems, post_group, PostOpt{RingDB<false>});
      qps[dest_pe].atomic_add(&pSync[ROCSHMEM_BCAST_SYNC_SIZE - 1], 1, post_group);
    }
    // Belt and suspenders with the sync_wg(team) below: quiet each dest
    // PE's QP explicitly here rather than relying solely on sync_wg's own
    // internal completion fence, until that's been evaluated further.
    for (int j = tid; j < pe_size; j += step_size) {
      int dest_pe = team_obj->get_pe_in_world(j);
      qps[dest_pe].quiet(PostGroup<WFCollectivity::Fanout>{dest_pe});
    }
  }

  __syncthreads();
  if (is_scope_leader<APIScope::Workgroup>()) {
    long* sync_flag = &pSync[ROCSHMEM_BCAST_SYNC_SIZE - 1];
    while (uncached_load(sync_flag) < expected) {
    }
    team_obj->bcast_sequence_number++;
  }

  sync_wg(team);
}

__device__ void GDAContext::alltoallmem_wg(rocshmem_team_t team, void* dst, const void* src,
                                           int nelems) {
  alltoallmem_linear_thread_puts_wg(team, dst, src, nelems);
}

__device__ void GDAContext::alltoallmem_linear_thread_puts_wg(rocshmem_team_t team, void* dst,
                                                              const void* src, int nelems) {
  GDATeam* team_obj = reinterpret_cast<GDATeam*>(team);

  int pe_size                    = team_obj->num_pes;
  long* pSync                    = team_obj->alltoall_pSync;
  int my_pe_in_team              = team_obj->my_pe;
  uint64_t alltoall_pSync_offset = (team_obj->alltoall_sequence_number % 2) * pe_size;

  int tid = get_flat_block_id();
  // Workgroup variant: every thread in the block takes a distinct dest PE.
  int step_size = get_flat_block_size();

  // Have each PE put their designated data to the other PEs
  for (int j = tid; j < pe_size; j += step_size) {
    int dest_pe           = team_obj->get_pe_in_world(j);
    char* dst_local       = reinterpret_cast<char*>(dst) + my_pe_in_team * nelems;
    const char* src_local = reinterpret_cast<const char*>(src) + j * nelems;
    PostGroup<WFCollectivity::Fanout> post_group{dest_pe};
    qps[dest_pe].put_nbi(dst_local, src_local, nelems, post_group, PostOpt{RingDB<false>});
    qps[dest_pe].atomic_add(&pSync[alltoall_pSync_offset + my_pe_in_team], 1, post_group);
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

  __syncthreads();
  if (is_scope_leader<APIScope::Workgroup>()) {
    team_obj->alltoall_sequence_number++;
  }

  sync_wg(team);
}

__device__ int GDAContext::alltoallmem_wave(rocshmem_team_t team, void* dest, const void* source,
                                            int nelems) {
  if (dest == nullptr || source == nullptr)
    return ROCSHMEM_ERROR;

  alltoallmem_linear_thread_puts_wave(team, dest, source, nelems);

  return ROCSHMEM_SUCCESS;
}

__device__ void GDAContext::alltoallmem_linear_wave(rocshmem_team_t team, void* dst,
                                                    const void* src, int nelems) {
  GDATeam* team_obj = reinterpret_cast<GDATeam*>(team);

  int pe_start      = team_obj->tinfo_wrt_world->pe_start;
  int pe_size       = team_obj->num_pes;
  int stride        = team_obj->tinfo_wrt_world->stride;
  long* pSync       = team_obj->barrier_pSync;
  int my_pe_in_team = team_obj->my_pe;

  int wf_id    = get_flat_block_id() / WF_SIZE;
  int wf_count = (int)ceil((double)get_flat_block_size() / (double)WF_SIZE);

  // Have each PE put their designated data to the other PEs
  for (int j = wf_id; j < pe_size; j += wf_count) {
    int dest_pe = team_obj->get_pe_in_world(j);
    internal_putmem_nbi_wave(reinterpret_cast<char*>(dst) + my_pe_in_team * nelems,
                             reinterpret_cast<const char*>(src) + j * nelems, nelems, dest_pe,
                             dest_pe);
  }

  if (is_scope_leader<APIScope::Wavefront>()) {
    for (int j = wf_id; j < pe_size; j += wf_count) {
      int dest_pe = team_obj->get_pe_in_world(j);
      qps[dest_pe].quiet(PostGroup<WFCollectivity::Fanout>{dest_pe});
    }
  }

  // wait until everyone has obtained their designated data
  internal_sync_wave(constmem.my_pe, pe_start, stride, pe_size, pSync);
}

__device__ void GDAContext::alltoallmem_linear_thread_puts_wave(rocshmem_team_t team, void* dst,
                                                                const void* src, int nelems) {
  GDATeam* team_obj = reinterpret_cast<GDATeam*>(team);

  int pe_size                    = team_obj->num_pes;
  long* pSync                    = team_obj->alltoall_pSync;
  int my_pe_in_team              = team_obj->my_pe;
  uint64_t alltoall_pSync_offset = (team_obj->alltoall_sequence_number % 2) * pe_size;

  // Lane id within the calling wave, so waves other than wave 0 also work.
  int tid       = get_flat_block_id() % WF_SIZE;
  int step_size = get_flat_block_size() < WF_SIZE ? get_flat_block_size() : WF_SIZE;

  // Have each PE put their designated data to the other PEs
  for (int j = tid; j < pe_size; j += step_size) {
    int dest_pe           = team_obj->get_pe_in_world(j);
    char* dst_local       = reinterpret_cast<char*>(dst) + my_pe_in_team * nelems;
    const char* src_local = reinterpret_cast<const char*>(src) + j * nelems;
    PostGroup<WFCollectivity::Fanout> post_group{dest_pe};
    qps[dest_pe].put_nbi(dst_local, src_local, nelems, post_group, PostOpt{RingDB<false>});
    qps[dest_pe].atomic_add(&pSync[alltoall_pSync_offset + my_pe_in_team], 1, post_group);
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

  if (is_scope_leader<APIScope::Wavefront>()) {
    team_obj->alltoall_sequence_number++;
  }

  sync_wave(team);
}

__device__ void GDAContext::fcollectmem_wg(rocshmem_team_t team, void* dst, const void* src,
                                           int nelems) {
  GDATeam* team_obj_dispatch = reinterpret_cast<GDATeam*>(team);
  // Uniform by API contract: picks between paths that contain barriers.
  nelems = wave_uniform(nelems);
  // Size the fast path needs: 2 double-buffered slots per PE.
  size_t fcollect_pSync_slots_needed = 2 * wave_uniform(team_obj_dispatch->num_pes);
  if (nelems < 512 && fcollect_pSync_slots_needed <= ROCSHMEM_ALLTOALL_SYNC_SIZE)
    fcollectmem_linear_thread_puts_wg(team, dst, src, nelems);
  else
    fcollectmem_linear_wg(team, dst, src, nelems);
}

__device__ void GDAContext::fcollectmem_linear_wg(rocshmem_team_t team, void* dst, const void* src,
                                                  int nelems) {
  GDATeam* team_obj = reinterpret_cast<GDATeam*>(team);

  int pe_start = team_obj->tinfo_wrt_world->pe_start;
  // Uniform by API contract: bounds a loop of putmem_nbi_wg calls.
  int pe_size       = wave_uniform(team_obj->num_pes);
  int stride        = team_obj->tinfo_wrt_world->stride;
  long* pSync       = team_obj->barrier_pSync;
  int my_pe_in_team = team_obj->my_pe;

  // Have each PE put their designated data to the other PEs
  for (int j = 0; j < pe_size; j++) {
    int dest_pe = team_obj->get_pe_in_world(j);
    internal_putmem_nbi_wg(reinterpret_cast<char*>(dst) + my_pe_in_team * nelems, src, nelems,
                           dest_pe, dest_pe);
  }

  if (is_scope_leader<APIScope::Workgroup>()) {
    // Iterate through 0th qp of each PE
    for (int j = 0; j < pe_size; j++) {
      int dest_pe = team_obj->get_pe_in_world(j);
      qps[dest_pe].quiet(PostGroup<WFCollectivity::Fanout>{dest_pe});
    }
  }
  // wait until everyone has obtained their designated data
  internal_sync_wg(constmem.my_pe, pe_start, stride, pe_size, pSync);
}

__device__ int GDAContext::fcollectmem_wave(rocshmem_team_t team, void* dst, const void* src,
                                            int nelems) {
  if (dst == nullptr || src == nullptr || team == ROCSHMEM_TEAM_INVALID)
    return ROCSHMEM_ERROR;

  GDATeam* team_obj_dispatch = reinterpret_cast<GDATeam*>(team);
  // Uniform by API contract: picks between paths that contain barriers.
  nelems = wave_uniform(nelems);
  // Size the fast path needs: 2 double-buffered slots per PE.
  size_t fcollect_pSync_slots_needed = 2 * wave_uniform(team_obj_dispatch->num_pes);
  if (nelems < 512 && fcollect_pSync_slots_needed <= ROCSHMEM_ALLTOALL_SYNC_SIZE)
    fcollectmem_linear_thread_puts_wave(team, dst, src, nelems);
  else
    fcollectmem_linear_wave(team, dst, src, nelems);

  return ROCSHMEM_SUCCESS;
}

__device__ void GDAContext::fcollectmem_linear_wave(rocshmem_team_t team, void* dst,
                                                    const void* src, int nelems) {
  GDATeam* team_obj = reinterpret_cast<GDATeam*>(team);

  int pe_start = team_obj->tinfo_wrt_world->pe_start;
  // Uniform by API contract: bounds a loop of putmem_nbi_wave calls.
  int pe_size       = wave_uniform(team_obj->num_pes);
  int stride        = team_obj->tinfo_wrt_world->stride;
  long* pSync       = team_obj->barrier_pSync;
  int my_pe_in_team = team_obj->my_pe;

  // Have each PE put their designated data to the other PEs
  for (int j = 0; j < pe_size; j++) {
    int dest_pe = team_obj->get_pe_in_world(j);
    internal_putmem_nbi_wave(reinterpret_cast<char*>(dst) + my_pe_in_team * nelems, src, nelems,
                             dest_pe, dest_pe);
  }

  if (is_scope_leader<APIScope::Wavefront>()) {
    // Iterate through 0th qp of each PE
    for (int j = 0; j < pe_size; j++) {
      int dest_pe = team_obj->get_pe_in_world(j);
      qps[dest_pe].quiet(PostGroup<WFCollectivity::Fanout>{dest_pe});
    }
  }
  // wait until everyone has obtained their designated data
  internal_sync_wave(constmem.my_pe, pe_start, stride, pe_size, pSync);
}

__device__ void GDAContext::fcollectmem_linear_thread_puts_wave(rocshmem_team_t team, void* dst,
                                                                const void* src, int nelems) {
  GDATeam* team_obj = reinterpret_cast<GDATeam*>(team);

  int pe_size                    = team_obj->num_pes;
  long* pSync                    = team_obj->alltoall_pSync;
  int my_pe_in_team              = team_obj->my_pe;
  uint64_t alltoall_pSync_offset = (team_obj->alltoall_sequence_number % 2) * pe_size;

  // Lane id within the calling wave, so waves other than wave 0 also work.
  int tid       = get_flat_block_id() % WF_SIZE;
  int step_size = get_flat_block_size() < WF_SIZE ? get_flat_block_size() : WF_SIZE;

  // Have each PE put their designated data to the other PEs
  for (int j = tid; j < pe_size; j += step_size) {
    int dest_pe           = team_obj->get_pe_in_world(j);
    char* dst_local       = reinterpret_cast<char*>(dst) + my_pe_in_team * nelems;
    const char* src_local = reinterpret_cast<const char*>(src);
    PostGroup<WFCollectivity::Fanout> post_group{dest_pe};
    qps[dest_pe].put_nbi(dst_local, src_local, nelems, post_group, PostOpt{RingDB<false>});
    qps[dest_pe].atomic_add(&pSync[alltoall_pSync_offset + my_pe_in_team], 1, post_group);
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

  if (is_scope_leader<APIScope::Wavefront>()) {
    team_obj->alltoall_sequence_number++;
  }

  sync_wave(team);
}

__device__ void GDAContext::fcollectmem_linear_thread_puts_wg(rocshmem_team_t team, void* dst,
                                                              const void* src, int nelems) {
  GDATeam* team_obj = reinterpret_cast<GDATeam*>(team);

  int pe_size                    = team_obj->num_pes;
  long* pSync                    = team_obj->alltoall_pSync;
  int my_pe_in_team              = team_obj->my_pe;
  uint64_t alltoall_pSync_offset = (team_obj->alltoall_sequence_number % 2) * pe_size;

  int tid = get_flat_block_id();
  // Workgroup variant: every thread in the block takes a distinct dest PE.
  int step_size = get_flat_block_size();

  // Have each PE put their designated data to the other PEs
  for (int j = tid; j < pe_size; j += step_size) {
    int dest_pe           = team_obj->get_pe_in_world(j);
    char* dst_local       = reinterpret_cast<char*>(dst) + my_pe_in_team * nelems;
    const char* src_local = reinterpret_cast<const char*>(src);
    PostGroup<WFCollectivity::Fanout> post_group{dest_pe};
    qps[dest_pe].put_nbi(dst_local, src_local, nelems, post_group, PostOpt{RingDB<false>});
    qps[dest_pe].atomic_add(&pSync[alltoall_pSync_offset + my_pe_in_team], 1, post_group);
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

  __syncthreads();
  if (is_scope_leader<APIScope::Workgroup>()) {
    team_obj->alltoall_sequence_number++;
  }

  sync_wg(team);
}
}  // namespace rocshmem
