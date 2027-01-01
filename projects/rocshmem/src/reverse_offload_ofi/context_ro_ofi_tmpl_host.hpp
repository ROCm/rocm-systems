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

#ifndef LIBRARY_SRC_REVERSE_OFFLOAD_OFI_CONTEXT_RO_OFI_TMPL_HOST_HPP_
#define LIBRARY_SRC_REVERSE_OFFLOAD_OFI_CONTEXT_RO_OFI_TMPL_HOST_HPP_

#include <cstring>

#include "context_ro_ofi_host.hpp"
#include "reverse_offload/context_ro_tmpl_device.hpp"  // GetROType<T>
#include "reverse_offload/commands_types.hpp"
#include "reverse_offload/queue_proxy.hpp"
#include "log.hpp"
#include "rocshmem/rocshmem.hpp"

namespace rocshmem {

template <typename T>
__host__ void ROOFIHostContext::p(T* dest, T value, int pe) {
  putmem(dest, &value, sizeof(T), pe);
}

template <typename T>
__host__ T ROOFIHostContext::g(const T* source, int pe) {
  T dest{};
  getmem(&dest, source, sizeof(T), pe);
  return dest;
}

template <typename T>
__host__ void ROOFIHostContext::put(T* dest, const T* source, size_t nelems, int pe) {
  putmem(dest, source, sizeof(T) * nelems, pe);
}

template <typename T>
__host__ void ROOFIHostContext::get(T* dest, const T* source, size_t nelems, int pe) {
  getmem(dest, source, sizeof(T) * nelems, pe);
}

template <typename T>
__host__ void ROOFIHostContext::put_nbi(T* dest, const T* source, size_t nelems, int pe) {
  putmem_nbi(dest, source, sizeof(T) * nelems, pe);
}

template <typename T>
__host__ void ROOFIHostContext::get_nbi(T* dest, const T* source, size_t nelems, int pe) {
  getmem_nbi(dest, source, sizeof(T) * nelems, pe);
}

template <typename T>
__host__ void ROOFIHostContext::amo_add(void* dst, T value, int pe) {
  queue_element_t elem{};
  elem.type = RO_NET_AMO_FOP;
  elem.PE   = pe;
  elem.dst  = dst;
  elem.src  = reinterpret_cast<void*>(&return_buf_);
  static_assert(sizeof(T) <= sizeof(unsigned long long));
  unsigned long long v{};
  memcpy(&v, &value, sizeof(T));
  elem.ol1.atomic_value = v;
  elem.op               = ROCSHMEM_SUM;
  elem.datatype         = GetROType<T>::Type;
  elem.ro_net_win_id    = ctx_id_;
  submit_blocking(&elem);
}

template <typename T>
__host__ void ROOFIHostContext::amo_cas(void* dst, T value, T cond, int pe) {
  queue_element_t elem{};
  elem.type = RO_NET_AMO_FCAS;
  elem.PE   = pe;
  elem.dst  = dst;
  elem.src  = reinterpret_cast<void*>(&return_buf_);
  static_assert(sizeof(T) <= sizeof(unsigned long long));
  unsigned long long v{};
  memcpy(&v, &value, sizeof(T));
  unsigned long long c{};
  memcpy(&c, &cond, sizeof(T));
  elem.ol1.atomic_value = v;
  elem.ol2.atomic_cond  = c;
  elem.datatype         = GetROType<T>::Type;
  elem.ro_net_win_id    = ctx_id_;
  submit_blocking(&elem);
}

template <typename T>
__host__ T ROOFIHostContext::amo_fetch_add(void* dst, T value, int pe) {
  queue_element_t elem{};
  elem.type = RO_NET_AMO_FOP;
  elem.PE   = pe;
  elem.dst  = dst;
  elem.src  = reinterpret_cast<void*>(&return_buf_);
  static_assert(sizeof(T) <= sizeof(unsigned long long));
  unsigned long long v{};
  memcpy(&v, &value, sizeof(T));
  elem.ol1.atomic_value = v;
  elem.op               = ROCSHMEM_SUM;
  elem.datatype         = GetROType<T>::Type;
  elem.ro_net_win_id    = ctx_id_;
  submit_blocking(&elem);
  T ret{};
  memcpy(&ret, &return_buf_, sizeof(T));
  return ret;
}

template <typename T>
__host__ T ROOFIHostContext::amo_fetch_cas(void* dst, T value, T cond, int pe) {
  queue_element_t elem{};
  elem.type = RO_NET_AMO_FCAS;
  elem.PE   = pe;
  elem.dst  = dst;
  elem.src  = reinterpret_cast<void*>(&return_buf_);
  static_assert(sizeof(T) <= sizeof(unsigned long long));
  unsigned long long v{};
  memcpy(&v, &value, sizeof(T));
  unsigned long long c{};
  memcpy(&c, &cond, sizeof(T));
  elem.ol1.atomic_value = v;
  elem.ol2.atomic_cond  = c;
  elem.datatype         = GetROType<T>::Type;
  elem.ro_net_win_id    = ctx_id_;
  submit_blocking(&elem);
  T ret{};
  memcpy(&ret, &return_buf_, sizeof(T));
  return ret;
}

template <typename T, ROCSHMEM_OP Op>
__host__ int ROOFIHostContext::reduce_scatter(rocshmem_team_t team, T* dest, const T* source,
                                              int nreduce) {
  queue_element_t elem{};
  elem.type          = RO_NET_TEAM_REDUCE_SCATTER;
  elem.team_comm     = reinterpret_cast<intptr_t>(team);
  elem.dst           = dest;
  elem.src           = const_cast<T*>(source);
  elem.ol1.size      = static_cast<size_t>(nreduce);
  elem.op            = static_cast<int>(Op);
  elem.datatype      = GetROType<T>::Type;
  elem.ro_net_win_id = ctx_id_;
  submit_blocking(&elem);
  return ROCSHMEM_SUCCESS;
}

template <typename T, ROCSHMEM_OP Op>
__host__ int ROOFIHostContext::reduce_on_stream(rocshmem_team_t team, T* dest, const T* source,
                                                int nreduce, [[maybe_unused]] hipStream_t stream) {
  queue_element_t elem{};
  elem.type          = RO_NET_TEAM_REDUCE;
  elem.team_comm     = reinterpret_cast<intptr_t>(team);
  elem.dst           = dest;
  elem.src           = const_cast<T*>(source);
  elem.ol1.size      = static_cast<size_t>(nreduce);
  elem.op            = static_cast<int>(Op);
  elem.datatype      = GetROType<T>::Type;
  elem.ro_net_win_id = ctx_id_;
  submit_blocking(&elem);
  return ROCSHMEM_SUCCESS;
}

template <typename T>
__host__ void ROOFIHostContext::broadcast(T* dest, const T* source, int nelems, int pe_root,
                                          [[maybe_unused]] int pe_start,
                                          [[maybe_unused]] int log_pe_stride,
                                          [[maybe_unused]] int pe_size,
                                          [[maybe_unused]] long* p_sync) {
  // Legacy active-set broadcast: treat as a team broadcast on TEAM_WORLD
  queue_element_t elem{};
  elem.type          = RO_NET_TEAM_BROADCAST;
  elem.team_comm     = 0;  // world team
  elem.dst           = dest;
  elem.src           = const_cast<T*>(source);
  elem.ol1.size      = static_cast<size_t>(nelems) * sizeof(T);
  elem.PE_root       = pe_root;
  elem.ro_net_win_id = ctx_id_;
  submit_blocking(&elem);
}

template <typename T>
__host__ void ROOFIHostContext::broadcast(rocshmem_team_t team, T* dest, const T* source,
                                          int nelems, int pe_root) {
  queue_element_t elem{};
  elem.type          = RO_NET_TEAM_BROADCAST;
  elem.team_comm     = reinterpret_cast<intptr_t>(team);
  elem.dst           = dest;
  elem.src           = const_cast<T*>(source);
  elem.ol1.size      = static_cast<size_t>(nelems) * sizeof(T);
  elem.PE_root       = pe_root;
  elem.ro_net_win_id = ctx_id_;
  submit_blocking(&elem);
}

// wait_until variants: poll local memory — no transport involvement
template <typename T>
__host__ void ROOFIHostContext::wait_until(T* ivars, int cmp, T val) {
  while (true) {
    T cur     = __atomic_load_n(ivars, __ATOMIC_ACQUIRE);
    bool done = false;
    switch (cmp) {
    case ROCSHMEM_CMP_EQ:
      done = (cur == val);
      break;
    case ROCSHMEM_CMP_NE:
      done = (cur != val);
      break;
    case ROCSHMEM_CMP_GT:
      done = (cur > val);
      break;
    case ROCSHMEM_CMP_GE:
      done = (cur >= val);
      break;
    case ROCSHMEM_CMP_LT:
      done = (cur < val);
      break;
    case ROCSHMEM_CMP_LE:
      done = (cur <= val);
      break;
    default:
      return;
    }
    if (done)
      return;
  }
}

template <typename T>
__host__ void ROOFIHostContext::wait_until_all(T* ivars, size_t nelems, const int* status, int cmp,
                                               T val) {
  for (size_t i = 0; i < nelems; i++) {
    if (status && status[i] != 0)
      continue;
    wait_until(&ivars[i], cmp, val);
  }
}

template <typename T>
__host__ size_t ROOFIHostContext::wait_until_any(T* ivars, size_t nelems, const int* status,
                                                 int cmp, T val) {
  if (!nelems)
    return SIZE_MAX;
  while (true) {
    for (size_t i = 0; i < nelems; i++) {
      if (status && status[i] != 0)
        continue;
      T cur     = __atomic_load_n(&ivars[i], __ATOMIC_ACQUIRE);
      bool done = false;
      switch (cmp) {
      case ROCSHMEM_CMP_EQ:
        done = (cur == val);
        break;
      case ROCSHMEM_CMP_NE:
        done = (cur != val);
        break;
      case ROCSHMEM_CMP_GT:
        done = (cur > val);
        break;
      case ROCSHMEM_CMP_GE:
        done = (cur >= val);
        break;
      case ROCSHMEM_CMP_LT:
        done = (cur < val);
        break;
      case ROCSHMEM_CMP_LE:
        done = (cur <= val);
        break;
      default:
        break;
      }
      if (done)
        return i;
    }
  }
}

template <typename T>
__host__ size_t ROOFIHostContext::wait_until_some(T* ivars, size_t nelems, size_t* indices,
                                                  const int* status, int cmp, T val) {
  size_t count = 0;
  while (count == 0) {
    for (size_t i = 0; i < nelems; i++) {
      if (status && status[i] != 0)
        continue;
      T cur     = __atomic_load_n(&ivars[i], __ATOMIC_ACQUIRE);
      bool done = false;
      switch (cmp) {
      case ROCSHMEM_CMP_EQ:
        done = (cur == val);
        break;
      case ROCSHMEM_CMP_NE:
        done = (cur != val);
        break;
      case ROCSHMEM_CMP_GT:
        done = (cur > val);
        break;
      case ROCSHMEM_CMP_GE:
        done = (cur >= val);
        break;
      case ROCSHMEM_CMP_LT:
        done = (cur < val);
        break;
      case ROCSHMEM_CMP_LE:
        done = (cur <= val);
        break;
      default:
        break;
      }
      if (done) {
        if (indices)
          indices[count] = i;
        count++;
      }
    }
  }
  return count;
}

template <typename T>
__host__ void ROOFIHostContext::wait_until_all_vector(T* ivars, size_t nelems, const int* status,
                                                      int cmp, T* vals) {
  for (size_t i = 0; i < nelems; i++) {
    if (status && status[i] != 0)
      continue;
    wait_until(&ivars[i], cmp, vals[i]);
  }
}

template <typename T>
__host__ size_t ROOFIHostContext::wait_until_any_vector(T* ivars, size_t nelems, const int* status,
                                                        int cmp, T* vals) {
  if (!nelems)
    return SIZE_MAX;
  while (true) {
    for (size_t i = 0; i < nelems; i++) {
      if (status && status[i] != 0)
        continue;
      T cur     = __atomic_load_n(&ivars[i], __ATOMIC_ACQUIRE);
      bool done = false;
      switch (cmp) {
      case ROCSHMEM_CMP_EQ:
        done = (cur == vals[i]);
        break;
      case ROCSHMEM_CMP_NE:
        done = (cur != vals[i]);
        break;
      case ROCSHMEM_CMP_GT:
        done = (cur > vals[i]);
        break;
      case ROCSHMEM_CMP_GE:
        done = (cur >= vals[i]);
        break;
      case ROCSHMEM_CMP_LT:
        done = (cur < vals[i]);
        break;
      case ROCSHMEM_CMP_LE:
        done = (cur <= vals[i]);
        break;
      default:
        break;
      }
      if (done)
        return i;
    }
  }
}

template <typename T>
__host__ size_t ROOFIHostContext::wait_until_some_vector(T* ivars, size_t nelems, size_t* indices,
                                                         const int* status, int cmp, T* vals) {
  size_t count = 0;
  while (count == 0) {
    for (size_t i = 0; i < nelems; i++) {
      if (status && status[i] != 0)
        continue;
      T cur     = __atomic_load_n(&ivars[i], __ATOMIC_ACQUIRE);
      bool done = false;
      switch (cmp) {
      case ROCSHMEM_CMP_EQ:
        done = (cur == vals[i]);
        break;
      case ROCSHMEM_CMP_NE:
        done = (cur != vals[i]);
        break;
      case ROCSHMEM_CMP_GT:
        done = (cur > vals[i]);
        break;
      case ROCSHMEM_CMP_GE:
        done = (cur >= vals[i]);
        break;
      case ROCSHMEM_CMP_LT:
        done = (cur < vals[i]);
        break;
      case ROCSHMEM_CMP_LE:
        done = (cur <= vals[i]);
        break;
      default:
        break;
      }
      if (done) {
        if (indices)
          indices[count] = i;
        count++;
      }
    }
  }
  return count;
}

template <typename T>
__host__ int ROOFIHostContext::test(T* ivars, int cmp, T val) {
  T cur = __atomic_load_n(ivars, __ATOMIC_ACQUIRE);
  switch (cmp) {
  case ROCSHMEM_CMP_EQ:
    return (cur == val) ? 1 : 0;
  case ROCSHMEM_CMP_NE:
    return (cur != val) ? 1 : 0;
  case ROCSHMEM_CMP_GT:
    return (cur > val) ? 1 : 0;
  case ROCSHMEM_CMP_GE:
    return (cur >= val) ? 1 : 0;
  case ROCSHMEM_CMP_LT:
    return (cur < val) ? 1 : 0;
  case ROCSHMEM_CMP_LE:
    return (cur <= val) ? 1 : 0;
  default:
    return 0;
  }
}

}  // namespace rocshmem

#endif  // LIBRARY_SRC_REVERSE_OFFLOAD_OFI_CONTEXT_RO_OFI_TMPL_HOST_HPP_
