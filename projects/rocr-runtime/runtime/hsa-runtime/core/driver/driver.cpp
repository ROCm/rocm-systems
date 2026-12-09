////////////////////////////////////////////////////////////////////////////////
//
// The University of Illinois/NCSA
// Open Source License (NCSA)
//
// Copyright (c) 2023, Advanced Micro Devices, Inc. All rights reserved.
//
// Developed by:
//
//                 AMD Research and AMD HSA Software Development
//
//                 Advanced Micro Devices, Inc.
//
//                 www.amd.com
//
// Permission is hereby granted, free of charge, to any person obtaining a copy
// of this software and associated documentation files (the "Software"), to
// deal with the Software without restriction, including without limitation
// the rights to use, copy, modify, merge, publish, distribute, sublicense,
// and/or sell copies of the Software, and to permit persons to whom the
// Software is furnished to do so, subject to the following conditions:
//
//  - Redistributions of source code must retain the above copyright notice,
//    this list of conditions and the following disclaimers.
//  - Redistributions in binary form must reproduce the above copyright
//    notice, this list of conditions and the following disclaimers in
//    the documentation and/or other materials provided with the distribution.
//  - Neither the names of Advanced Micro Devices, Inc,
//    nor the names of its contributors may be used to endorse or promote
//    products derived from this Software without specific prior written
//    permission.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL
// THE CONTRIBUTORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR
// OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE,
// ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER
// DEALINGS WITH THE SOFTWARE.
//
////////////////////////////////////////////////////////////////////////////////

#include "core/inc/driver.h"

#include "core/util/memory.h"
#include "core/util/os.h"
#include "inc/hsa.h"

namespace rocr {
namespace core {

Driver::Driver(DriverType kernel_driver_type, std::string devnode_name)
    : kernel_driver_type_(std::move(kernel_driver_type)),
      devnode_name_(std::move(devnode_name)) {}

hsa_status_t Driver::MapHostMemory(const core::DriverMemoryHandle& handle, uint32_t node_id,
                                   void* va, size_t offset, size_t size,
                                   hsa_access_permission_t perms) {
  int mmap_fd = -1;
  hsa_status_t status = GetDeviceFd(node_id, &mmap_fd);
  if (status != HSA_STATUS_SUCCESS) return status;

  /* mmap_offset addresses the whole allocation; a sub-range view is carved out by size. */
  if (!rocr::os::MapMemory(va, size, PermissionsToMemProt(perms), mmap_fd, handle.mmap_offset))
    return HSA_STATUS_ERROR;

  return HSA_STATUS_SUCCESS;
}

hsa_status_t Driver::ProtectHostMemory(const core::DriverMemoryHandle& handle, void* va,
                                       size_t size, hsa_access_permission_t perms,
                                       bool* view_retained) {
  if (!rocr::os::ProtectMemory(va, size, PermissionsToMemProt(perms))) return HSA_STATUS_ERROR;

  if (view_retained) {
    /* POSIX mprotect(PROT_NONE) keeps the mapping; the Win32 path decommits, leaving no view
       to unmap. Reporting it retained would strand host_mapped true on a dead mapping. */
#if defined(_WIN32)
    *view_retained = (perms != HSA_ACCESS_PERMISSION_NONE);
#else
    *view_retained = true;
#endif
  }
  return HSA_STATUS_SUCCESS;
}

hsa_status_t Driver::UnmapHostMemory(const core::DriverMemoryHandle& handle, void* va,
                                     size_t size) {
  /* Remap back to anonymous, freeing the device fd but keeping the VA reservation. */
  if (!rocr::os::UncommitMemory(va, size)) return HSA_STATUS_ERROR;

  return HSA_STATUS_SUCCESS;
}

} // namespace core
} // namespace rocr
