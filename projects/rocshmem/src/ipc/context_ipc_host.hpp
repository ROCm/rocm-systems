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

#ifndef LIBRARY_SRC_IPC_CONTEXT_HOST_HPP_
#define LIBRARY_SRC_IPC_CONTEXT_HOST_HPP_

#include "context.hpp"
#include "memory/window_info.hpp"

namespace rocshmem {

class IPCHostContext : public Context {
 public:
  __host__ IPCHostContext(Backend *b, int64_t options);

  __host__ ~IPCHostContext();

  template <typename T>
  __host__ void p(T *dest, T value, int pe);

  template <typename T>
  __host__ T g(const T *source, int pe);

  template <typename T>
  __host__ void put(T *dest, const T *source, size_t nelems, int pe);

  template <typename T>
  __host__ void get(T *dest, const T *source, size_t nelems, int pe);

  template <typename T>
  __host__ void put_nbi(T *dest, const T *source, size_t nelems, int pe);

  template <typename T>
  __host__ void get_nbi(T *dest, const T *source, size_t nelems, int pe);

  __host__ void putmem(void *dest, const void *source, size_t nelems, int pe);

  __host__ void getmem(void *dest, const void *source, size_t nelems, int pe);

  __host__ void putmem_nbi(void *dest, const void *source, size_t nelems,
                           int pe);

  __host__ void getmem_nbi(void *dest, const void *source, size_t nelems, int pe);

  // Blocking host signal ops: supported only on the verbs host transport (GDA);
  // on IPC these forward to HostInterface, which aborts for non-verbs windows.
  __host__ void putmem_signal(void *dest, const void *source, size_t nelems,
                              uint64_t *sig_addr, uint64_t signal, int sig_op,
                              int pe);

  __host__ uint64_t signal_fetch(const uint64_t *sig_addr);

  __host__ void signal_wait_until(uint64_t *sig_addr, int cmp,
                                  uint64_t cmp_value);

  template <typename T>
  __host__ void amo_add(void *dst, T value, int pe);

  template <typename T>
  __host__ void amo_cas(void *dst, T value, T cond, int pe);

  template <typename T>
  __host__ T amo_fetch_add(void *dst, T value, int pe);

  template <typename T>
  __host__ T amo_fetch_cas(void *dst, T value, T cond, int pe);

  __host__ void fence();

  __host__ void quiet();

  __host__ void *shmem_ptr(const void *dest, int pe);

  __host__ void barrier_all();

  __host__ void barrier_all_on_stream(hipStream_t stream);

  __host__ void barrier_on_stream(rocshmem_team_t team, hipStream_t stream);

  __host__ void quiet_on_stream(hipStream_t stream);

  __host__ void sync_all_on_stream(hipStream_t stream);

  __host__ void sync_on_stream(rocshmem_team_t team, hipStream_t stream);

  __host__ void alltoallmem_on_stream(rocshmem_team_t team, void *dest,
                                      const void *source, size_t nelems,
                                      hipStream_t stream);

  __host__ void broadcastmem_on_stream(rocshmem_team_t team, void *dest,
                                       const void *source, size_t nelems,
                                       int pe_root, hipStream_t stream);

  __host__ void getmem_on_stream(void *dest, const void *source, size_t nelems,
                                 int pe, hipStream_t stream);

  __host__ void putmem_on_stream(void *dest, const void *source, size_t nelems,
                                 int pe, hipStream_t stream);

  __host__ void putmem_signal_on_stream(void *dest, const void *source,
                                        size_t nelems, uint64_t *sig_addr,
                                        uint64_t signal, int sig_op, int pe,
                                        hipStream_t stream);

  __host__ void signal_add_on_stream(uint64_t *sig_addr, uint64_t signal,
                                     int pe, hipStream_t stream);

  __host__ void signal_set_on_stream(uint64_t *sig_addr, uint64_t signal,
                                     int pe, hipStream_t stream);

  __host__ void signal_wait_until_on_stream(uint64_t *sig_addr, int cmp,
                                            uint64_t cmp_value,
                                            hipStream_t stream);

  __host__ void sync_all();

  __host__ void sync(rocshmem_team_t team);

  __host__ void barrier(rocshmem_team_t team);

  template <typename T>
  __host__ void broadcast(T *dest, const T *source, int nelems, int pe_root,
                          int pe_start, int log_pe_stride, int pe_size,
                          long *p_sync);

  template <typename T>
  __host__ void broadcast(rocshmem_team_t team, T *dest, const T *source,
                          int nelems, int pe_root);

  template <typename T, ROCSHMEM_OP Op>
  __host__ void to_all(T *dest, const T *source, int nreduce, int pe_start,
                       int log_pe_stride, int pe_size, T *p_wrk,
                       long *p_sync);

  template <typename T, ROCSHMEM_OP Op>
  __host__ int reduce(rocshmem_team_t team, T *dest, const T *source, int nreduce);

  template <typename T, ROCSHMEM_OP Op>
  __host__ int reduce_scatter(rocshmem_team_t team, T *dest, const T *source,
                              int nreduce);

  template <typename T, ROCSHMEM_OP Op>
  __host__ int reduce_on_stream(rocshmem_team_t team, T *dest, const T *source,
                                int nreduce, hipStream_t stream);

  template <typename T>
  __host__ void wait_until(T *ivars, int cmp, T val);

  template <typename T>
  __host__ size_t wait_until_any(T *ivars, size_t nelems,
                                 const int *status,
                                 int cmp, T val);

  template <typename T>
  __host__ void wait_until_all(T *ivars, size_t nelems,
                               const int *status,
                               int cmp, T val);

  template <typename T>
  __host__ size_t wait_until_some(T *ivars, size_t nelems,
                                  size_t* indices,
                                  const int *status,
                                  int cmp, T val);

  template <typename T>
  __host__ void wait_until_all_vector(T *ivars, size_t nelems,
                                      const int *status,
                                      int cmp, T* vals);

  template <typename T>
  __host__ size_t wait_until_any_vector(T *ivars, size_t nelems,
                                        const int *status,
                                        int cmp, T* vals);

  template <typename T>
  __host__ size_t wait_until_some_vector(T *ivars, size_t nelems,
                                         size_t* indices,
                                         const int *status,
                                         int cmp, T* vals);

  template <typename T>
  __host__ int test(T *ivars, int cmp, T val);

 public:
  /* Shared pointer to the backend's host interface */
  std::shared_ptr<HostInterface> host_interface{nullptr};

  Backend *backend_{nullptr};

  /* An MPI Window implements a context */
  WindowInfo *context_window_info{nullptr};

  /* Per-context HIP stream for non-MPI IPC host ops (nullptr on MPI path) */
  hipStream_t ctx_stream_{nullptr};

  /* ipc_amo_fadd: fetch=true (default) syncs the stream and returns the old
   * value via ipc_staging_buf_.  fetch=false enqueues the kernel without
   * syncing; the caller is responsible for ordering via quiet/fence.
   * ipc_amo_fcas: always syncs and returns the old value.
   */
  template <typename T>
  __host__ T ipc_amo_fadd(T *dst, T val, bool fetch = true);
  template <typename T>
  __host__ T ipc_amo_fcas(T *dst, T cond, T val);

  /* Fine-grained staging buffer for AMO kernel result readback (non-MPI only) */
  uint64_t *ipc_staging_buf_{nullptr};

  /* Returns true when running on the non-MPI IPC path */
  bool is_ipc_non_mpi() const {
    return dynamic_cast<WindowInfoMPI *>(context_window_info) == nullptr;
  }
};

}  // namespace rocshmem

#endif  // LIBRARY_SRC_IPC_CONTEXT_HOST_HPP_
