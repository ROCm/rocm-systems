/*
Copyright (c) 2020 - present Advanced Micro Devices, Inc. All rights reserved.

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in
all copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT.  IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
THE SOFTWARE.
*/
#ifndef INCLUDE_RDC_LIB_RDCMETRICFETCHER_H_
#define INCLUDE_RDC_LIB_RDCMETRICFETCHER_H_

#include <memory>
#include <vector>

#include "rdc/rdc.h"
#include "rdc_lib/RdcTelemetryLibInterface.h"
#include "rdc_lib/rdc_common.h"

namespace amd {
namespace rdc {

class RdcMetricFetcher {
 public:
  virtual rdc_status_t acquire_smi_handle(RdcFieldKey fk) = 0;
  virtual rdc_status_t delete_smi_handle(RdcFieldKey fk) = 0;

  virtual rdc_status_t fetch_smi_field(uint32_t gpu_index, rdc_field_t field_id,
                                       rdc_field_value* value) = 0;

  virtual rdc_status_t bulk_fetch_smi_fields(
      rdc_gpu_field_t* fields, uint32_t fields_count,
      std::vector<rdc_gpu_field_value_t>& results) = 0;  // NOLINT

  //!< Whether the process pid uses one of the GPUs gpu_indexes (GPU or partition instance
  //!< indexes), as AMD SMI's process list places it, by its queues or memory: RDC_ST_OK and
  //!< *uses, RDC_ST_NOT_FOUND if AMD SMI does not know the process, or another status if AMD SMI
  //!< cannot tell, as for GPUs it does not have or in a container with a PID namespace of its own.
  //!< Safe to call from any thread.
  virtual rdc_status_t process_uses_gpus(uint32_t pid, const std::vector<uint32_t>& gpu_indexes,
                                         bool* uses) {
    (void)pid;
    (void)gpu_indexes;
    (void)uses;
    return RDC_ST_NOT_SUPPORTED;
  }
  //!< The process that the thread id runs in, or id where it cannot tell. KFD's process events
  //!< name a process by the thread that opened the GPU, which AMD SMI does not know.
  //!< Safe to call from any thread.
  virtual uint32_t process_of_thread(uint32_t id) { return id; }

  //!< From begin_pass() to end_pass(), the throttle health fields that the calling thread reads
  //!< with fetch_smi_field() share one read of each GPU's violation status, so their values can be
  //!< as old as the pass. A pass belongs to the calling thread: begin_pass() replaces the thread's
  //!< pass, also one that another fetcher began, and logs that at debug level. end_pass() ends a
  //!< pass only for the fetcher that began it.
  virtual void begin_pass() {}
  virtual void end_pass() {}

  virtual ~RdcMetricFetcher() {}
};

typedef std::shared_ptr<RdcMetricFetcher> RdcMetricFetcherPtr;

}  // namespace rdc
}  // namespace amd

#endif  // INCLUDE_RDC_LIB_RDCMETRICFETCHER_H_
