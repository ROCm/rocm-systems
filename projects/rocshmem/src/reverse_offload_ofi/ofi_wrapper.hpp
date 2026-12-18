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

#ifndef LIBRARY_SRC_REVERSE_OFFLOAD_OFI_OFI_WRAPPER_HPP_
#define LIBRARY_SRC_REVERSE_OFFLOAD_OFI_OFI_WRAPPER_HPP_

#include "ofi_core.hpp"

namespace rocshmem {

/**
 * @brief dlopen wrapper for the five real exported symbols in libfabric.so.1.
 *
 * All other fi_* "functions" used by the backend are static inlines that
 * dispatch through ops tables embedded in the fid_* structs, so they need no
 * dlsym.  Only these five have actual symbol table entries:
 *
 *   fi_getinfo   – query provider list
 *   fi_freeinfo  – release fi_info chain
 *   fi_dupinfo   – deep-copy fi_info (also called by fi_allocinfo)
 *   fi_fabric    – open fabric handle
 *   fi_strerror  – map error code to string
 */
class OFIWrapper {
 public:
  OFIWrapper();
  ~OFIWrapper();

  bool is_initialized{false};

  /* Wrapped exported symbols */
  int (*fi_getinfo)(uint32_t version, const char* node, const char* service, uint64_t flags,
                    const struct fi_info* hints, struct fi_info** info){nullptr};

  void (*fi_freeinfo)(struct fi_info* info){nullptr};

  struct fi_info* (*fi_dupinfo)(const struct fi_info* info){nullptr};

  int (*fi_fabric)(struct fi_fabric_attr* attr, struct fid_fabric** fabric, void* context){nullptr};

  const char* (*fi_strerror)(int errnum){nullptr};

 private:
  void* handle_{nullptr};
};

extern OFIWrapper ofi;

}  // namespace rocshmem

#endif /* LIBRARY_SRC_REVERSE_OFFLOAD_OFI_OFI_WRAPPER_HPP_ */
