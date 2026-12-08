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

#ifndef LIBRARY_SRC_REVERSE_OFFLOAD_OFI_CONTEXT_RO_OFI_PROXY_HPP_
#define LIBRARY_SRC_REVERSE_OFFLOAD_OFI_CONTEXT_RO_OFI_PROXY_HPP_

#include "device_proxy.hpp"
#include "memory/hip_allocator.hpp"
#include "rocshmem/rocshmem_common.hpp"
#include "context_ro_ofi_device.hpp"

namespace rocshmem {

class DefaultROOFIContextProxy {
  using ProxyT = DeviceProxy<ROOFIContext>;

 public:
  DefaultROOFIContextProxy() = default;

  explicit DefaultROOFIContextProxy(Backend *backend,
                                    HIPAllocator alloc = HIPAllocator(),
                                    size_t num_elems = 1)
  : alloc_{alloc}, proxy_{num_elems, alloc_}, constructed_{true} {
    auto ctx{proxy_.get()};
    new (ctx) ROOFIContext(backend, 0, true);
    rocshmem_ctx_t local{ctx, nullptr};
    set_internal_ctx(&local);
  }

  ~DefaultROOFIContextProxy() {
    if (constructed_) {
      proxy_.get()->~ROOFIContext();
    }
  }

  DefaultROOFIContextProxy(const DefaultROOFIContextProxy &) = delete;
  DefaultROOFIContextProxy &operator=(const DefaultROOFIContextProxy &) = delete;
  DefaultROOFIContextProxy(DefaultROOFIContextProxy &&) = default;
  DefaultROOFIContextProxy &operator=(DefaultROOFIContextProxy &&) = default;

  __host__ __device__ Context *get() { return proxy_.get(); }

 private:
  HIPAllocator alloc_{};
  ProxyT proxy_{};
  bool constructed_{false};
};

}  // namespace rocshmem

#endif  // LIBRARY_SRC_REVERSE_OFFLOAD_OFI_CONTEXT_RO_OFI_PROXY_HPP_
