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

#include "ofi_wrapper.hpp"

#include <dlfcn.h>
#include <stdio.h>

namespace rocshmem {

OFIWrapper ofi;

OFIWrapper::OFIWrapper() {
  handle_ = dlopen("libfabric.so.1", RTLD_NOW | RTLD_GLOBAL);
  if (!handle_) {
    fprintf(stderr, "OFIWrapper: cannot dlopen libfabric.so.1: %s\n", dlerror());
    return;
  }

#define LOAD(sym)                                                                     \
  do {                                                                                \
    void* _p = dlsym(handle_, #sym);                                                  \
    if (!_p) {                                                                        \
      fprintf(stderr, "OFIWrapper: cannot resolve " #sym ": %s\n", dlerror());       \
      dlclose(handle_);                                                               \
      handle_ = nullptr;                                                               \
      return;                                                                         \
    }                                                                                 \
    __extension__(*(void**)(&sym) = _p);                                              \
  } while (0)

  LOAD(fi_getinfo);
  LOAD(fi_freeinfo);
  LOAD(fi_dupinfo);
  LOAD(fi_fabric);
  LOAD(fi_strerror);

#undef LOAD

  is_initialized = true;
}

OFIWrapper::~OFIWrapper() {
  if (handle_) {
    dlclose(handle_);
    handle_ = nullptr;
  }
}

}  // namespace rocshmem
