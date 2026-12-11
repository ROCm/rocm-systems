/*
 * =============================================================================
 *   ROC Runtime Conformance Release License
 * =============================================================================
 * The University of Illinois/NCSA
 * Open Source License (NCSA)
 *
 * Copyright (c) 2017, Advanced Micro Devices, Inc.
 * All rights reserved.
 *
 * Developed by:
 *
 *                 AMD Research and AMD ROC Software Development
 *
 *                 Advanced Micro Devices, Inc.
 *
 *                 www.amd.com
 *
 * Permission is hereby granted, free of charge, to any person obtaining a copy
 * of this software and associated documentation files (the "Software"), to
 * deal with the Software without restriction, including without limitation
 * the rights to use, copy, modify, merge, publish, distribute, sublicense,
 * and/or sell copies of the Software, and to permit persons to whom the
 * Software is furnished to do so, subject to the following conditions:
 *
 *  - Redistributions of source code must retain the above copyright notice,
 *    this list of conditions and the following disclaimers.
 *  - Redistributions in binary form must reproduce the above copyright
 *    notice, this list of conditions and the following disclaimers in
 *    the documentation and/or other materials provided with the distribution.
 *  - Neither the names of <Name of Development Group, Name of Institution>,
 *    nor the names of its contributors may be used to endorse or promote
 *    products derived from this Software without specific prior written
 *    permission.
 *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
 * IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
 * FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL
 * THE CONTRIBUTORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR
 * OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE,
 * ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER
 * DEALINGS WITH THE SOFTWARE.
 *
 */

#include "common/base_rocr.h"
#include "common/base_rocr_utils.h"
#include "common/os.h"

namespace rocrtst {

BaseRocR::BaseRocR(void) {
  num_iteration_ = 1;
  duration_seconds_ = 0;
  seed_ = 0;
  cpu_device_.handle = -1;
  gpu_device1_.handle = -1;
  device_pool_.handle = 0;
  kern_arg_pool_.handle = 0;
  main_queue_ = nullptr;
  kernarg_buffer_ = nullptr;
  kernel_object_ = 0;
  memset(&aql_, 0, sizeof(aql_));
  memset(&metadata_prefetch_, 0, sizeof(metadata_prefetch_));
  set_requires_profile(-1);
  set_enable_interrupt(false);
  orig_hsa_enable_interrupt_ = GetEnv("HSA_ENABLE_INTERRUPT");
  set_kernel_file_name("");
  set_verbosity(0);
  set_monitor_verbosity(0);
  set_title("unset_title");
}

BaseRocR::~BaseRocR() {
}

}  // namespace rocrtst
