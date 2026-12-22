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

  //!< From begin_pass() to end_pass(), the throttle health fields that the calling thread reads
  //!< with fetch_smi_field() share one read of each GPU's violation status, so their values can be
  //!< as old as the pass. A pass belongs to the calling thread: begin_pass() replaces the thread's
  //!< pass, also one that another fetcher began, and logs that at debug level. end_pass() ends a
  //!< pass only for the fetcher that began it.
  virtual void begin_pass() {}
  virtual void end_pass() {}

  //!< Resets the GPU of the entity index, and returns once AMD SMI has; the caller waits for the
  //!< GPU to settle. A fetcher that cannot reset GPUs returns RDC_ST_NOT_SUPPORTED.
  virtual rdc_status_t reset_gpu(uint32_t /*gpu_index*/) { return RDC_ST_NOT_SUPPORTED; }
  //!< Whether a reset of the GPU of the entity index reset_index also resets the GPU of gpu_index;
  //!< false for a GPU that cannot be found, even with itself. A fetcher that cannot tell takes each
  //!< GPU to reset with itself only.
  virtual bool resets_with(uint32_t reset_index, uint32_t gpu_index) {
    return reset_index == gpu_index;
  }
  virtual ~RdcMetricFetcher() {}
};

typedef std::shared_ptr<RdcMetricFetcher> RdcMetricFetcherPtr;

}  // namespace rdc
}  // namespace amd

#endif  // INCLUDE_RDC_LIB_RDCMETRICFETCHER_H_
