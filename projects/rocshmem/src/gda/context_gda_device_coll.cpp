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

__device__ void GDAContext::internal_direct_barrier(int pe, int PE_start,
    int stride, int n_pes, int64_t *pSync, ActiveWFInfo &wf_info) {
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
      internal_putmem(&pSync[0], &pSync[0], sizeof(*pSync), j, j, wf_info);
#if defined(__gfx90a__)
      __threadfence_system();
#endif /* __gfx90a__ */
    }
    pSync[0] = ROCSHMEM_SYNC_VALUE;
  } else {
    // Mark current PE offset as reached
    size_t pe_offset = (pe - PE_start) / stride;
    pSync[pe_offset] = flag_val;
    internal_putmem(&pSync[pe_offset], &pSync[pe_offset], sizeof(*pSync),
      PE_start, PE_start, wf_info);
#if defined(__gfx90a__)
    __threadfence_system();
#endif /* __gfx90a__ */
    wait_until(&pSync[0], ROCSHMEM_CMP_EQ, flag_val);
    pSync[0] = ROCSHMEM_SYNC_VALUE;
    pSync[pe_offset] = ROCSHMEM_SYNC_VALUE;
    __threadfence_system();
  }
}

__device__ void GDAContext::internal_direct_barrier_wg(int pe, int PE_start,
    int stride, int n_pes, int64_t *pSync, ActiveWFInfo &wf_info) {
  int64_t flag_val{1};

  if (pe == PE_start) {
    int wf_id = get_flat_block_id() / WF_SIZE;
    int wf_count = (int) ceil((double)get_flat_block_size() / (double)WF_SIZE);
    bool wf_leader = is_first_active_lane();

    // Go through all PE offsets (except current offset = 0)
    // and wait until they all reach
    if (wf_leader) {
      for (int j = wf_id + 1; j < n_pes; j+= wf_count) {
        wait_until(&pSync[j], ROCSHMEM_CMP_EQ, flag_val);
        pSync[j] = ROCSHMEM_SYNC_VALUE;
      }
    }

    __syncthreads();

    // Announce to other PEs that all have reached
    for (int i = wf_id + 1, j = PE_start + stride * (wf_id + 1);
             i < n_pes;
             i+= wf_count, j += (wf_count * stride)) {
      internal_putmem_nbi_wave(&pSync[0], &flag_val, sizeof(*pSync), j,
        j, wf_info);
    }

    for (int i = wf_id + 1, j = PE_start + stride * (wf_id + 1);
             i < n_pes;
             i+= wf_count, j += (wf_count * stride)) {
      qps[j].quiet(wf_info);
    }

    __syncthreads();

    if (is_thread_zero_in_block()) {
      pSync[0] = ROCSHMEM_SYNC_VALUE;
    }
  } else {
    if (is_thread_zero_in_block()) {
      // Mark current PE offset as reached
      size_t pe_offset = (pe - PE_start) / stride;
      internal_putmem(&pSync[pe_offset], &flag_val, sizeof(*pSync), PE_start,
        PE_start, wf_info);
      wait_until(&pSync[0], ROCSHMEM_CMP_EQ, flag_val);
      pSync[0] = ROCSHMEM_SYNC_VALUE;
      __threadfence_system();
    }
  }
}

__device__ void GDAContext::internal_atomic_barrier(int pe, int PE_start,
    int stride, int n_pes, int64_t *pSync, ActiveWFInfo &wf_info) {
  int64_t flag_val{1};
  if (pe == PE_start) {
    wait_until(&pSync[0], ROCSHMEM_CMP_EQ, (int64_t)(n_pes - 1));
    pSync[0] = ROCSHMEM_SYNC_VALUE;
    __threadfence_system();

    pSync[0] = flag_val;
    for (int i = 1, j = PE_start + stride; i < n_pes; ++i, j += stride) {
      internal_putmem_nbi(&pSync[0], &pSync[0], sizeof(*pSync), j, j, wf_info);
    }
    quiet();
    pSync[0] = ROCSHMEM_SYNC_VALUE;
  } else {
    internal_amo_add<int64_t>(&pSync[0], flag_val, PE_start,
      PE_start, wf_info);
    wait_until(&pSync[0], ROCSHMEM_CMP_EQ, flag_val);
    pSync[0] = ROCSHMEM_SYNC_VALUE;
    __threadfence_system();
  }
}

__device__ void GDAContext::internal_sync(int pe, int PE_start, int stride,
    int PE_size, int64_t *pSync, ActiveWFInfo &wf_info) {
  if (PE_size < 64) {
    internal_direct_barrier(pe, PE_start, stride, PE_size, pSync, wf_info);
  } else {
    internal_atomic_barrier(pe, PE_start, stride, PE_size, pSync, wf_info);
  }
}

__device__ void GDAContext::internal_sync_wave(int pe, int PE_start,
    int stride, int PE_size, int64_t *pSync, ActiveWFInfo &wf_info) {
  if (is_thread_zero_in_wave()) {
    if (PE_size < 64) {
      internal_direct_barrier(pe, PE_start, stride, PE_size, pSync, wf_info);
    } else {
      internal_atomic_barrier(pe, PE_start, stride, PE_size, pSync, wf_info);
    }
  }
}

__device__ void GDAContext::internal_sync_wg(int pe, int PE_start, int stride,
    int PE_size, int64_t *pSync, ActiveWFInfo &wf_info) {
  __syncthreads();
  if (PE_size < 64) {
    internal_direct_barrier_wg(pe, PE_start, stride, PE_size, pSync, wf_info);
  } else {
    if (is_thread_zero_in_block()) {
      internal_atomic_barrier(pe, PE_start, stride, PE_size, pSync, wf_info);
    }
  }
  __threadfence_system();
  __syncthreads();
}

// Completion barrier of broadcast, alltoall and fcollect. With GDA_METAROCE it is always the direct barrier:
// the barrier used for 64 or more PEs is built on RDMA atomics, which the AINIC in Meta-RoCE mode rejects
// (pSync needs one slot per PE, the pSync arrays of the collectives have 256 or more). Other builds keep the
// regular barrier.
__device__ void GDAContext::internal_coll_sync_wave(int pe, int PE_start,
    int stride, int PE_size, int64_t *pSync, ActiveWFInfo &wf_info) {
#if defined(GDA_METAROCE)
  if (is_thread_zero_in_wave()) {
    internal_direct_barrier(pe, PE_start, stride, PE_size, pSync, wf_info);
  }
#else
  internal_sync_wave(pe, PE_start, stride, PE_size, pSync, wf_info);
#endif
}

__device__ void GDAContext::internal_coll_sync_wg(int pe, int PE_start,
    int stride, int PE_size, int64_t *pSync, ActiveWFInfo &wf_info) {
#if defined(GDA_METAROCE)
  __syncthreads();
  internal_direct_barrier_wg(pe, PE_start, stride, PE_size, pSync, wf_info);
  __threadfence_system();
  __syncthreads();
#else
  internal_sync_wg(pe, PE_start, stride, PE_size, pSync, wf_info);
#endif
}

__device__ void GDAContext::sync(rocshmem_team_t team) {
  GDATeam *team_obj = reinterpret_cast<GDATeam *>(team);

  int pe = team_obj->my_pe_in_world;
  int pe_start = team_obj->tinfo_wrt_world->pe_start;
  int pe_stride = team_obj->tinfo_wrt_world->stride;
  int pe_size = team_obj->num_pes;
  long *p_sync = team_obj->barrier_pSync;

  ActiveWFInfo wf_info(ctx_id_);
  internal_sync(pe, pe_start, pe_stride, pe_size, p_sync, wf_info);
}

__device__ void GDAContext::sync_wave(rocshmem_team_t team) {
  GDATeam *team_obj = reinterpret_cast<GDATeam *>(team);

  int pe = team_obj->my_pe_in_world;
  int pe_start = team_obj->tinfo_wrt_world->pe_start;
  int pe_stride = team_obj->tinfo_wrt_world->stride;
  int pe_size = team_obj->num_pes;
  long *p_sync = team_obj->barrier_pSync;

  ActiveWFInfo wf_info(ctx_id_, ThreadScope::wave);
  internal_sync_wave(pe, pe_start, pe_stride, pe_size, p_sync, wf_info);
}

__device__ void GDAContext::sync_wg(rocshmem_team_t team) {
  GDATeam *team_obj = reinterpret_cast<GDATeam *>(team);

  int pe = team_obj->my_pe_in_world;
  int pe_start = team_obj->tinfo_wrt_world->pe_start;
  int pe_stride = team_obj->tinfo_wrt_world->stride;
  int pe_size = team_obj->num_pes;
  long *p_sync = team_obj->barrier_pSync;

  ActiveWFInfo wf_info(ctx_id_, ThreadScope::wg);
  internal_sync_wg(pe, pe_start, pe_stride, pe_size, p_sync, wf_info);
}

__device__ void GDAContext::sync_all() {
  ActiveWFInfo wf_info(ctx_id_);
  internal_sync(constmem.my_pe, 0, 1, constmem.num_pes, barrier_sync, wf_info);
}

__device__ void GDAContext::sync_all_wave() {
  ActiveWFInfo wf_info(ctx_id_, ThreadScope::wave);
  internal_sync_wave(constmem.my_pe, 0, 1, constmem.num_pes, barrier_sync, wf_info);
}

__device__ void GDAContext::sync_all_wg() {
  ActiveWFInfo wf_info(ctx_id_, ThreadScope::wg);
  internal_sync_wg(constmem.my_pe, 0, 1, constmem.num_pes, barrier_sync, wf_info);
}

__device__ void GDAContext::barrier_all() {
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
  GDATeam *team_obj = reinterpret_cast<GDATeam *>(team);

  int pe = team_obj->my_pe_in_world;
  int pe_start = team_obj->tinfo_wrt_world->pe_start;
  int pe_stride = team_obj->tinfo_wrt_world->stride;
  int pe_size = team_obj->num_pes;
  long *p_sync = team_obj->barrier_pSync;

  ActiveWFInfo wf_info(ctx_id_);
  internal_quiet(wf_info);
  internal_sync(pe, pe_start, pe_stride, pe_size, p_sync, wf_info);
}

__device__ void GDAContext::barrier_wave(rocshmem_team_t team) {
  GDATeam *team_obj = reinterpret_cast<GDATeam *>(team);

  int pe = team_obj->my_pe_in_world;
  int pe_start = team_obj->tinfo_wrt_world->pe_start;
  int pe_stride = team_obj->tinfo_wrt_world->stride;
  int pe_size = team_obj->num_pes;
  long *p_sync = team_obj->barrier_pSync;

  ActiveWFInfo wf_info(ctx_id_, ThreadScope::wave);
  internal_quiet(wf_info);
  internal_sync_wave(pe, pe_start, pe_stride, pe_size, p_sync, wf_info);
}

__device__ void GDAContext::barrier_wg(rocshmem_team_t team) {
  GDATeam *team_obj = reinterpret_cast<GDATeam *>(team);

  int pe = team_obj->my_pe_in_world;
  int pe_start = team_obj->tinfo_wrt_world->pe_start;
  int pe_stride = team_obj->tinfo_wrt_world->stride;
  int pe_size = team_obj->num_pes;
  long *p_sync = team_obj->barrier_pSync;

  ActiveWFInfo wf_info(ctx_id_, ThreadScope::wg);
  if (is_wave_zero_in_block()) {
    internal_quiet(wf_info);
  }
  internal_sync_wg(pe, pe_start, pe_stride, pe_size, p_sync, wf_info);
  __syncthreads();
}

__device__ void GDAContext::internal_put_broadcastmem_wave(void *dst, const void *src,
    int nelems, int pe_root, int pe_start, int stride, int pe_size,
    ActiveWFInfo &wf_info) {  // NOLINT(runtime/int)
  if (constmem.my_pe == pe_root) {
    int finish = pe_start + stride * pe_size;
    for (int i = pe_start; i < finish; i += stride) {
      if (i != constmem.my_pe) {
        internal_putmem_nbi_wave(dst, src, nelems, i, i, wf_info);
      }
    }
    memcpy_wave<MemcpyKind::Put>(dst, const_cast<void *>(src), nelems);
#if defined(GDA_METAROCE)
    // the data must have landed before the barrier tells the others to read it
    if (is_thread_zero_in_wave()) {
      for (int i = pe_start; i < finish; i += stride) {
        if (i != constmem.my_pe) qps[i].quiet(wf_info);
      }
      ipcImpl_.ipcQuiet();
    }
#endif
  }
}

__device__ void GDAContext::internal_get_broadcastmem_wave(void *dst, const void *src,
    int nelems, int pe_root, ActiveWFInfo &wf_info) {  // NOLINT(runtime/int)
  if (constmem.my_pe != pe_root) {
    internal_getmem_wave(dst, src, nelems, pe_root, pe_root, wf_info);
  } else {
    memcpy_wave<MemcpyKind::Get>(dst, const_cast<void *>(src), nelems);
  }
}

__device__ int GDAContext::broadcastmem_wave(rocshmem_team_t team, void *dest,
    const void* source, int nelems, int PE_root) {
  if (dest == nullptr ||
    source == nullptr ||
    team == ROCSHMEM_TEAM_INVALID)
    return ROCSHMEM_ERROR;

  internal_broadcastmem_wave(team, dest, source, nelems, PE_root);
  return ROCSHMEM_SUCCESS;
}

__device__ void GDAContext::internal_broadcastmem_wave(rocshmem_team_t team, void *dst,
    const void *src, int nelems, int pe_root) {
#if !defined(GDA_METAROCE)
  // not with GDA_METAROCE: the linear small-message path signals with an RDMA atomic add, which the Meta-RoCE AINIC rejects
  if (nelems < 512) {
    broadcastmem_linear_thread_puts_wave(team, dst, src, nelems, pe_root);
    return;
  }
#endif

  GDATeam *team_obj = reinterpret_cast<GDATeam *>(team);
  int stride = team_obj->tinfo_wrt_world->stride;
  int pe_start = team_obj->tinfo_wrt_world->pe_start;
  int pe_size = team_obj->tinfo_wrt_world->size;
  long *p_sync = team_obj->bcast_pSync;
  // Passed pe_root is relative to team, convert to world root
  int pe_root_world = team_obj->get_pe_in_world(pe_root);

  ActiveWFInfo wf_info(ctx_id_, ThreadScope::wg);
#if defined(GDA_METAROCE)
  if (true) {  // put-based fan-out: the get-based one needs RDMA READ, which the Meta-RoCE AINIC rejects
#else
  if (constmem.num_pes < 4) { //TODO: optimized for IPC
#endif
    internal_put_broadcastmem_wave(dst, src, nelems, pe_root_world, pe_start, stride,
      pe_size, wf_info);
  } else {
    internal_get_broadcastmem_wave(dst, src, nelems, pe_root_world, wf_info);
  }

  // Synchronize on completion of broadcast
  internal_coll_sync_wave(constmem.my_pe, pe_start, stride, pe_size, p_sync, wf_info);
}

__device__ void GDAContext::internal_put_broadcastmem_wg(void *dst, const void *src,
    int nelems, int pe_root, int pe_start, int stride, int pe_size,
    ActiveWFInfo &wf_info) {  // NOLINT(runtime/int)
  if (constmem.my_pe == pe_root) {
    int finish = pe_start + stride * pe_size;
    for (int i = pe_start; i < finish; i += stride) {
      if (constmem.my_pe != i)
        internal_putmem_nbi_wg(dst, src, nelems, i, i, wf_info);
    }
    memcpy_wg<MemcpyKind::Put>(dst, const_cast<void *>(src), nelems);
#if defined(GDA_METAROCE)
    // the data must have landed before the barrier tells the others to read it
    if (is_thread_zero_in_block()) {
      for (int i = pe_start; i < finish; i += stride) {
        if (constmem.my_pe != i) qps[i].quiet(wf_info);
      }
      ipcImpl_.ipcQuiet();
    }
#endif
  }
}

__device__ void GDAContext::internal_get_broadcastmem_wg(void *dst, const void *src, int nelems,
    int pe_root, ActiveWFInfo &wf_info){
  if (constmem.my_pe == pe_root) {
    memcpy_wg<MemcpyKind::Put>(dst, const_cast<void *>(src), nelems);
  } else {
    internal_getmem_wg(dst, src, nelems, pe_root, pe_root, wf_info);
  }
}

__device__ void GDAContext::broadcastmem_wg(rocshmem_team_t team, void *dst,
    const void *src, int nelems, int pe_root) {
  internal_broadcastmem_wg(team, dst, src, nelems, pe_root);
}

__device__ void GDAContext::internal_broadcastmem_wg(rocshmem_team_t team, void *dst,
    const void *src, int nelems, int pe_root) {
#if !defined(GDA_METAROCE)
  // not with GDA_METAROCE: the linear small-message path signals with an RDMA atomic add, which the Meta-RoCE AINIC rejects
  if (nelems < 512) {
    broadcastmem_linear_thread_puts_wg(team, dst, src, nelems, pe_root);
    return;
  }
#endif

  GDATeam *team_obj = reinterpret_cast<GDATeam *>(team);
  int stride = team_obj->tinfo_wrt_world->stride;
  int pe_start = team_obj->tinfo_wrt_world->pe_start;
  int pe_size = team_obj->tinfo_wrt_world->size;
  long *p_sync = team_obj->bcast_pSync;
  // Passed pe_root is relative to team, convert to world root
  int pe_root_world = team_obj->get_pe_in_world(pe_root);

  ActiveWFInfo wf_info(ctx_id_, ThreadScope::wg);
#if defined(GDA_METAROCE)
  if (true) {  // put-based fan-out: the get-based one needs RDMA READ, which the Meta-RoCE AINIC rejects
#else
  if (constmem.num_pes < 4) { //TODO: optimized for IPC
#endif
    internal_put_broadcastmem_wg(dst, src, nelems, pe_root_world, pe_start, stride,
      pe_size, wf_info);
  } else {
    internal_get_broadcastmem_wg(dst, src, nelems, pe_root_world, wf_info);
  }

  // Synchronize on completion of broadcast
  internal_coll_sync_wg(constmem.my_pe, pe_start, stride, pe_size, p_sync, wf_info);
}

__device__ void GDAContext::broadcastmem_linear_thread_puts_wave(rocshmem_team_t team,
    void *dst, const void *src, int nelems, int PE_root) {
  GDATeam *team_obj = reinterpret_cast<GDATeam *>(team);

  int pe_size = team_obj->num_pes;
  long *pSync = team_obj->bcast_pSync;
  int pe_root_world = team_obj->get_pe_in_world(PE_root);
  // Monotonic and never reset, so a fast root cannot outrun a slow poller.
  long expected = static_cast<long>(team_obj->bcast_sequence_number + 1);

  // Lane id within the calling wave, so waves other than wave 0 also work.
  int tid = get_flat_block_id() % WF_SIZE;
  int step_size = get_flat_block_size() < WF_SIZE ? get_flat_block_size() : WF_SIZE;

  // Root: each lane puts src to its assigned subset of dest PEs, then
  // signals slot pe_size on that PE - the single counter every PE polls.
  if (constmem.my_pe == pe_root_world) {
    for (int j = tid; j < pe_size; j += step_size) {
      int dest_pe = team_obj->get_pe_in_world(j);
      qps[dest_pe].put_nbi_single(dst, src, nelems, PostOpt{RingDB<false>});
      qps[dest_pe].atomic_add_single(&pSync[ROCSHMEM_BCAST_SYNC_SIZE - 1], 1);
    }
    // Belt and suspenders with the sync_wave(team) below, matching the
    // _wg variant and the alltoall/fcollect _wave variants.
    for (int j = tid; j < pe_size; j += step_size) {
      int dest_pe = team_obj->get_pe_in_world(j);
      qps[dest_pe].quiet_single();
    }
  }

  // All PEs (including root, which signals itself) poll that slot.
  // BCAST_SYNC_SIZE - 1 is used instead of pe_size because the
  // barrier algorithms never touch it, unlike pe_size, which a
  // >=BCAST_SYNC_SIZE-PE team would alias into the next pool
  // index's slot 0.
  long *sync_flag = &pSync[ROCSHMEM_BCAST_SYNC_SIZE - 1];
  while (uncached_load(sync_flag) < expected) { }

  if (is_thread_zero_in_wave()) {
    team_obj->bcast_sequence_number++;
  }

  sync_wave(team);
}

__device__ void GDAContext::broadcastmem_linear_thread_puts_wg(rocshmem_team_t team,
    void *dst, const void *src, int nelems, int PE_root) {
  GDATeam *team_obj = reinterpret_cast<GDATeam *>(team);

  int pe_size = team_obj->num_pes;
  long *pSync = team_obj->bcast_pSync;
  int pe_root_world = team_obj->get_pe_in_world(PE_root);
  long expected = static_cast<long>(team_obj->bcast_sequence_number + 1);

  int tid = get_flat_block_id();
  // Workgroup variant: every thread in the block takes a distinct dest PE.
  int step_size = get_flat_block_size();

  if (constmem.my_pe == pe_root_world) {
    for (int j = tid; j < pe_size; j += step_size) {
      int dest_pe = team_obj->get_pe_in_world(j);
      qps[dest_pe].put_nbi_single(dst, src, nelems, PostOpt{RingDB<false>});
      qps[dest_pe].atomic_add_single(&pSync[ROCSHMEM_BCAST_SYNC_SIZE - 1], 1);
    }
    // Belt and suspenders with the sync_wg(team) below: quiet each dest
    // PE's QP explicitly here rather than relying solely on sync_wg's own
    // internal completion fence, until that's been evaluated further.
    for (int j = tid; j < pe_size; j += step_size) {
      int dest_pe = team_obj->get_pe_in_world(j);
      qps[dest_pe].quiet_single();
    }
  }

  __syncthreads();
  if (is_thread_zero_in_block()) {
    long *sync_flag = &pSync[ROCSHMEM_BCAST_SYNC_SIZE - 1];
    while (uncached_load(sync_flag) < expected) { }
    team_obj->bcast_sequence_number++;
  }

  sync_wg(team);
}

__device__ void GDAContext::alltoallmem_wg(rocshmem_team_t team, void *dst,
                                     const void *src, int nelems) {
  alltoallmem_linear_thread_puts_wg(team, dst, src, nelems);
}

__device__ void GDAContext::alltoallmem_linear_thread_puts_wg(rocshmem_team_t team,
    void *dst, const void *src, int nelems) {
#if !defined(GDA_METAROCE)
  GDATeam *team_obj = reinterpret_cast<GDATeam *>(team);

  int pe_size = team_obj->num_pes;
  long *pSync = team_obj->alltoall_pSync;
  int my_pe_in_team = team_obj->my_pe;
  uint64_t alltoall_pSync_offset = (team_obj->alltoall_sequence_number % 2) * pe_size;

  int tid = get_flat_block_id();
  // Workgroup variant: every thread in the block takes a distinct dest PE.
  int step_size = get_flat_block_size();

  // Have each PE put their designated data to the other PEs
  for (int j = tid; j < pe_size; j += step_size) {
    int dest_pe = team_obj->get_pe_in_world(j);
    char *dst_local = reinterpret_cast<char *>(dst) + my_pe_in_team * nelems;
    const char *src_local = reinterpret_cast<const char *>(src) + j * nelems;
    qps[dest_pe].put_nbi_single(dst_local, src_local, nelems, PostOpt{RingDB<false>});
    qps[dest_pe].atomic_add_single(&pSync[alltoall_pSync_offset + my_pe_in_team], 1);
  }

  // wait until everyone has obtained their designated data
  for (int j = tid; j < pe_size; j += step_size) {
    int dest_pe = team_obj->get_pe_in_world(j);

    long *sync_flags = &pSync[alltoall_pSync_offset + j];
    while (uncached_load(sync_flags) != 1) { }

    qps[dest_pe].quiet_single();

    pSync[alltoall_pSync_offset + j] = ROCSHMEM_SYNC_VALUE;
  }

  __syncthreads();
  if (is_thread_zero_in_block()) {
    team_obj->alltoall_sequence_number++;
  }

  sync_wg(team);
#else
  GDATeam *team_obj = reinterpret_cast<GDATeam *>(team);
  int pe_size = team_obj->num_pes;
  int my_pe_in_team = team_obj->my_pe;
  int pe_start = team_obj->tinfo_wrt_world->pe_start;
  int stride = team_obj->tinfo_wrt_world->stride;
  long *pSync = team_obj->alltoall_pSync;
  int tid = get_flat_block_id();
  int step_size = get_flat_block_size() < WF_SIZE ? get_flat_block_size() : WF_SIZE;
  ActiveWFInfo wf_info(ctx_id_, ThreadScope::wg);
  // GDA_METAROCE: puts only (no RDMA atomics, which the Meta-RoCE AINIC rejects): each PE writes its blocks, waits for
  // its own puts to complete, then a put-based barrier tells everyone that all data has landed.
  for (int j = tid; j < pe_size; j += step_size) {
    int dest_pe = team_obj->get_pe_in_world(j);
    char *dst_local = reinterpret_cast<char *>(dst) + my_pe_in_team * nelems;
    const char *src_local = reinterpret_cast<const char *>(src) + j * nelems;
    qps[dest_pe].put_nbi_single(dst_local, src_local, nelems, PostOpt{RingDB<true>});
  }
  for (int j = tid; j < pe_size; j += step_size) {
    qps[team_obj->get_pe_in_world(j)].quiet_single();
  }
  internal_coll_sync_wg(constmem.my_pe, pe_start, stride, pe_size, pSync, wf_info);
#endif
}

__device__ int GDAContext::alltoallmem_wave(rocshmem_team_t team,
                                            void* dest,
                                            const void* source,
                                            int nelems) {
  if (dest == nullptr || source == nullptr)
    return ROCSHMEM_ERROR;

  alltoallmem_linear_thread_puts_wave(team, dest, source, nelems);

  return ROCSHMEM_SUCCESS;
}

__device__ void GDAContext::alltoallmem_linear_wave(rocshmem_team_t team, void *dst,
                                            const void *src, int nelems) {
  GDATeam *team_obj = reinterpret_cast<GDATeam *>(team);

  int pe_start = team_obj->tinfo_wrt_world->pe_start;
  int pe_size = team_obj->num_pes;
  int stride = team_obj->tinfo_wrt_world->stride;
  long *pSync = team_obj->barrier_pSync;
  int my_pe_in_team = team_obj->my_pe;

  int wf_id = get_flat_block_id() / WF_SIZE;
  int wf_count = (int) ceil((double)get_flat_block_size() / (double)WF_SIZE);

  ActiveWFInfo wf_info(ctx_id_, ThreadScope::wave);
  // Have each PE put their designated data to the other PEs
  for (int j = wf_id; j < pe_size; j+= wf_count) {
    int dest_pe = team_obj->get_pe_in_world(j);
    internal_putmem_nbi_wave(reinterpret_cast<char *>(dst) + my_pe_in_team * nelems, reinterpret_cast<const char *>(src) + j * nelems,
      nelems, dest_pe, dest_pe, wf_info);
  }

  for (int j = wf_id; j < pe_size; j+= wf_count) {
    int dest_pe = team_obj->get_pe_in_world(j);
    qps[dest_pe].quiet(wf_info);
  }

  // wait until everyone has obtained their designated data
  internal_sync_wave(constmem.my_pe, pe_start, stride, pe_size, pSync, wf_info);
}

__device__ void GDAContext::alltoallmem_linear_thread_puts_wave(rocshmem_team_t team,
    void *dst, const void *src, int nelems) {
#if !defined(GDA_METAROCE)
  GDATeam *team_obj = reinterpret_cast<GDATeam *>(team);

  int pe_size = team_obj->num_pes;
  long *pSync = team_obj->alltoall_pSync;
  int my_pe_in_team = team_obj->my_pe;
  uint64_t alltoall_pSync_offset = (team_obj->alltoall_sequence_number % 2) * pe_size;

  // Lane id within the calling wave, so waves other than wave 0 also work.
  int tid = get_flat_block_id() % WF_SIZE;
  int step_size = get_flat_block_size() < WF_SIZE ? get_flat_block_size() : WF_SIZE;

  // Have each PE put their designated data to the other PEs
  for (int j = tid; j < pe_size; j += step_size) {
    int dest_pe = team_obj->get_pe_in_world(j);
    char *dst_local = reinterpret_cast<char *>(dst) + my_pe_in_team * nelems;
    const char *src_local = reinterpret_cast<const char *>(src) + j * nelems;
    qps[dest_pe].put_nbi_single(dst_local, src_local, nelems, PostOpt{RingDB<false>});
    qps[dest_pe].atomic_add_single(&pSync[alltoall_pSync_offset + my_pe_in_team], 1);
  }

  // wait until everyone has obtained their designated data
  for (int j = tid; j < pe_size; j += step_size) {
    int dest_pe = team_obj->get_pe_in_world(j);

    long *sync_flags = &pSync[alltoall_pSync_offset + j];
    while (uncached_load(sync_flags) != 1) { }

    qps[dest_pe].quiet_single();

    pSync[alltoall_pSync_offset + j] = ROCSHMEM_SYNC_VALUE;
  }

  if (is_thread_zero_in_wave()) {
    team_obj->alltoall_sequence_number++;
  }

  sync_wave(team);
#else
  GDATeam *team_obj = reinterpret_cast<GDATeam *>(team);
  int pe_size = team_obj->num_pes;
  int my_pe_in_team = team_obj->my_pe;
  int pe_start = team_obj->tinfo_wrt_world->pe_start;
  int stride = team_obj->tinfo_wrt_world->stride;
  long *pSync = team_obj->alltoall_pSync;
  int tid = get_flat_block_id() % WF_SIZE;
  int step_size = get_flat_block_size() < WF_SIZE ? get_flat_block_size() : WF_SIZE;
  ActiveWFInfo wf_info(ctx_id_, ThreadScope::wave);
  // GDA_METAROCE: puts only (no RDMA atomics, which the Meta-RoCE AINIC rejects): each PE writes its blocks, waits for
  // its own puts to complete, then a put-based barrier tells everyone that all data has landed.
  for (int j = tid; j < pe_size; j += step_size) {
    int dest_pe = team_obj->get_pe_in_world(j);
    char *dst_local = reinterpret_cast<char *>(dst) + my_pe_in_team * nelems;
    const char *src_local = reinterpret_cast<const char *>(src) + j * nelems;
    qps[dest_pe].put_nbi_single(dst_local, src_local, nelems, PostOpt{RingDB<true>});
  }
  for (int j = tid; j < pe_size; j += step_size) {
    qps[team_obj->get_pe_in_world(j)].quiet_single();
  }
  __builtin_amdgcn_wave_barrier();
  internal_coll_sync_wave(constmem.my_pe, pe_start, stride, pe_size, pSync, wf_info);
#endif
}

__device__ void GDAContext::fcollectmem_wg(rocshmem_team_t team, void *dst,
                                     const void *src, int nelems) {
  GDATeam *team_obj_dispatch = reinterpret_cast<GDATeam *>(team);
  // Size the fast path needs: 2 double-buffered slots per PE.
  size_t fcollect_pSync_slots_needed = 2 * team_obj_dispatch->num_pes;
#if !defined(GDA_METAROCE)
  // not with GDA_METAROCE: the small-message fast path signals with RDMA atomic adds, which the Meta-RoCE AINIC rejects
  if (nelems < 512 && fcollect_pSync_slots_needed <= ROCSHMEM_ALLTOALL_SYNC_SIZE)
    fcollectmem_linear_thread_puts_wg(team, dst, src, nelems);
  else
    fcollectmem_linear_wg(team, dst, src, nelems);
#else
  (void)fcollect_pSync_slots_needed;
  fcollectmem_linear_wg(team, dst, src, nelems);
#endif
}

__device__ void GDAContext::fcollectmem_linear_wg(rocshmem_team_t team, void *dst,
    const void *src, int nelems) {
  GDATeam *team_obj = reinterpret_cast<GDATeam *>(team);

  int pe_start = team_obj->tinfo_wrt_world->pe_start;
  int pe_size = team_obj->num_pes;
  int stride = team_obj->tinfo_wrt_world->stride;
  long *pSync = team_obj->barrier_pSync;
  int my_pe_in_team = team_obj->my_pe;

  ActiveWFInfo wf_info(ctx_id_, ThreadScope::wg);
  // Have each PE put their designated data to the other PEs
  for (int j = 0; j < pe_size; j++) {
    int dest_pe = team_obj->get_pe_in_world(j);
    internal_putmem_nbi_wg(reinterpret_cast<char *>(dst) + my_pe_in_team * nelems, src,
      nelems, dest_pe, dest_pe, wf_info);
  }

  if (is_thread_zero_in_block()) {
    // Iterate through 0th qp of each PE
    for (int j = 0; j < pe_size; j++) {
      int dest_pe = team_obj->get_pe_in_world(j);
      qps[dest_pe].quiet(wf_info);
    }
  }
  // wait until everyone has obtained their designated data
  internal_coll_sync_wg(constmem.my_pe, pe_start, stride, pe_size, pSync, wf_info);
}

__device__ int GDAContext::fcollectmem_wave(rocshmem_team_t team, void *dst,
                                     const void *src, int nelems) {
  if (dst == nullptr || src == nullptr || team == ROCSHMEM_TEAM_INVALID)
    return ROCSHMEM_ERROR;

  GDATeam *team_obj_dispatch = reinterpret_cast<GDATeam *>(team);
  // Size the fast path needs: 2 double-buffered slots per PE.
  size_t fcollect_pSync_slots_needed = 2 * team_obj_dispatch->num_pes;
#if !defined(GDA_METAROCE)
  // not with GDA_METAROCE: the small-message fast path signals with RDMA atomic adds, which the Meta-RoCE AINIC rejects
  if (nelems < 512 && fcollect_pSync_slots_needed <= ROCSHMEM_ALLTOALL_SYNC_SIZE)
    fcollectmem_linear_thread_puts_wave(team, dst, src, nelems);
  else
    fcollectmem_linear_wave(team, dst, src, nelems);
#else
  (void)fcollect_pSync_slots_needed;
  fcollectmem_linear_wave(team, dst, src, nelems);
#endif

  return ROCSHMEM_SUCCESS;
}

__device__ void GDAContext::fcollectmem_linear_wave(rocshmem_team_t team, void *dst,
    const void *src, int nelems) {
  GDATeam *team_obj = reinterpret_cast<GDATeam *>(team);

  int pe_start = team_obj->tinfo_wrt_world->pe_start;
  int pe_size = team_obj->num_pes;
  int stride = team_obj->tinfo_wrt_world->stride;
  long *pSync = team_obj->barrier_pSync;
  int my_pe_in_team = team_obj->my_pe;

  ActiveWFInfo wf_info(ctx_id_, ThreadScope::wave);
  // Have each PE put their designated data to the other PEs
  for (int j = 0; j < pe_size; j++) {
    int dest_pe = team_obj->get_pe_in_world(j);
    internal_putmem_nbi_wave(reinterpret_cast<char *>(dst) + my_pe_in_team * nelems, src,
      nelems, dest_pe, dest_pe, wf_info);
  }

  if (is_thread_zero_in_wave()) {
    // Iterate through 0th qp of each PE
    for (int j = 0; j < pe_size; j++) {
      int dest_pe = team_obj->get_pe_in_world(j);
      qps[dest_pe].quiet(wf_info);
    }
  }
  // wait until everyone has obtained their designated data
  internal_coll_sync_wave(constmem.my_pe, pe_start, stride, pe_size, pSync, wf_info);
}


__device__ void GDAContext::fcollectmem_linear_thread_puts_wave(rocshmem_team_t team,
    void *dst, const void *src, int nelems) {
  GDATeam *team_obj = reinterpret_cast<GDATeam *>(team);

  int pe_size = team_obj->num_pes;
  long *pSync = team_obj->alltoall_pSync;
  int my_pe_in_team = team_obj->my_pe;
  uint64_t alltoall_pSync_offset = (team_obj->alltoall_sequence_number % 2) * pe_size;

  // Lane id within the calling wave, so waves other than wave 0 also work.
  int tid = get_flat_block_id() % WF_SIZE;
  int step_size = get_flat_block_size() < WF_SIZE ? get_flat_block_size() : WF_SIZE;

  // Have each PE put their designated data to the other PEs
  for (int j = tid; j < pe_size; j += step_size) {
    int dest_pe = team_obj->get_pe_in_world(j);
    char *dst_local = reinterpret_cast<char *>(dst) + my_pe_in_team * nelems;
    const char *src_local = reinterpret_cast<const char *>(src);
    qps[dest_pe].put_nbi_single(dst_local, src_local, nelems, PostOpt{RingDB<false>});
    qps[dest_pe].atomic_add_single(&pSync[alltoall_pSync_offset + my_pe_in_team], 1);
  }

  // wait until everyone has obtained their designated data
  for (int j = tid; j < pe_size; j += step_size) {
    int dest_pe = team_obj->get_pe_in_world(j);

    long *sync_flags = &pSync[alltoall_pSync_offset + j];
    while (uncached_load(sync_flags) != 1) { }

    qps[dest_pe].quiet_single();

    pSync[alltoall_pSync_offset + j] = ROCSHMEM_SYNC_VALUE;
  }

  if (is_thread_zero_in_wave()) {
    team_obj->alltoall_sequence_number++;
  }

  sync_wave(team);
}

__device__ void GDAContext::fcollectmem_linear_thread_puts_wg(rocshmem_team_t team,
    void *dst, const void *src, int nelems) {
  GDATeam *team_obj = reinterpret_cast<GDATeam *>(team);

  int pe_size = team_obj->num_pes;
  long *pSync = team_obj->alltoall_pSync;
  int my_pe_in_team = team_obj->my_pe;
  uint64_t alltoall_pSync_offset = (team_obj->alltoall_sequence_number % 2) * pe_size;

  int tid = get_flat_block_id();
  // Workgroup variant: every thread in the block takes a distinct dest PE.
  int step_size = get_flat_block_size();

  // Have each PE put their designated data to the other PEs
  for (int j = tid; j < pe_size; j += step_size) {
    int dest_pe = team_obj->get_pe_in_world(j);
    char *dst_local = reinterpret_cast<char *>(dst) + my_pe_in_team * nelems;
    const char *src_local = reinterpret_cast<const char *>(src);
    qps[dest_pe].put_nbi_single(dst_local, src_local, nelems, PostOpt{RingDB<false>});
    qps[dest_pe].atomic_add_single(&pSync[alltoall_pSync_offset + my_pe_in_team], 1);
  }

  // wait until everyone has obtained their designated data
  for (int j = tid; j < pe_size; j += step_size) {
    int dest_pe = team_obj->get_pe_in_world(j);

    long *sync_flags = &pSync[alltoall_pSync_offset + j];
    while (uncached_load(sync_flags) != 1) { }

    qps[dest_pe].quiet_single();

    pSync[alltoall_pSync_offset + j] = ROCSHMEM_SYNC_VALUE;
  }

  __syncthreads();
  if (is_thread_zero_in_block()) {
    team_obj->alltoall_sequence_number++;
  }

  sync_wg(team);
}
}  // namespace rocshmem
