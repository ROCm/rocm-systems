/*
Copyright (c) 2026 - present Advanced Micro Devices, Inc. All rights reserved.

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

#ifndef RDC_MODULES_RDC_ROCP_RDCROCPHELPERCLIENT_H_
#define RDC_MODULES_RDC_ROCP_RDCROCPHELPERCLIENT_H_

#include <sys/types.h>

#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

#include "rdc/rdc.h"

namespace amd {
namespace rdc {

// The profiler module's side of its helper process (rdc_rocp_helper), which runs the profiler: a
// process that has opened the GPUs' compute driver keeps them until it exits, which would keep
// the GPU partition mode from changing, so the profiler runs only while profiling fields are
// watched. The handles of the process share one client (RdcTelemetryLib.cc).
//
// A handle that starts watching profiling fields adds a watcher, which starts the helper; one that
// stops watching the last of them removes it, and after the last watcher the helper is stopped and
// gives the GPUs back when it exits. Reads go to the helper one at a time. The helper also exits
// when the module's process ends, as its end of the socket then closes (unless a child that the
// process forked without exec still holds it). Such a child leaves the helper alone: in it, the
// client reads nothing, starts nothing and stops nothing.
//
// A helper that dies, sends a bad answer, does not answer in time or says that its profiler cannot
// start fails the read with a status, and the next read starts a new helper after a delay that
// doubles with each failure in a row (Timeouts::retry to Timeouts::retry_max): a start can fail
// while the GPUs or their driver are not ready. After the last watcher, the next watch starts
// afresh.
class RdcRocpHelperClient {
 public:
  // The watch table's update thread waits for each read, and with it the reads of every other
  // field: a helper that hangs holds them back until `start` or `reply` runs out.
  struct Timeouts {
    std::chrono::milliseconds start{30000};       // from the start of the helper to its Hello
    std::chrono::milliseconds reply{30000};       // for one Sample: windows of 100 or 500 ms
    std::chrono::milliseconds exit{5000};         // for a stopped helper to exit, then killed
    std::chrono::milliseconds retry{5000};        // the first delay before a new start
    std::chrono::milliseconds retry_max{300000};  // the longest one
  };

  // helper: the absolute path of rdc_rocp_helper. device: the GPUs' compute driver, which the
  // helper's profiler opens.
  RdcRocpHelperClient(std::string helper, std::string device, Timeouts timeouts);
  RdcRocpHelperClient(const RdcRocpHelperClient&) = delete;
  RdcRocpHelperClient& operator=(const RdcRocpHelperClient&) = delete;
  ~RdcRocpHelperClient();

  // Stops the helper for good and waits for it, and for the helpers stopped before, to exit: each
  // is killed after Timeouts::exit, and one that the kill does not end within another
  // Timeouts::exit is left to a thread of its own. A read in flight ends at once; later reads read
  // nothing, and later watches start nothing.
  void stop();

  // A handle starts watching profiling fields: the first starts the helper, which starts its
  // profiler while the first read is on its way. Does not wait for the helper.
  void add_watcher();
  // A handle stops watching its last profiling field: after the last watcher the helper is stopped.
  // Waits neither for a read nor for the helper (unless no thread can start to reap it): the watch
  // table calls it under its lock. Both this and add_watcher() wait for the client's lock, which a
  // helper's start holds until its exec has begun.
  void remove_watcher();

  // Reads fields of one RDC GPU (an entity index) through the helper, into one value, type and
  // status per field. False when no handle watches profiling fields, as for a read that the
  // watch table began before the last unwatch: nothing is read, and no helper is started for it.
  bool read(uint32_t gpu_index, const std::vector<rdc_field_t>& fields,
            std::vector<rdc_field_value_data>* values, std::vector<rdc_field_type_t>* types,
            std::vector<rdc_status_t>* statuses);

  // The process id of the running helper, or -1. For tests.
  pid_t helper_pid() const;

 private:
  struct Helper {
    pid_t pid = -1;
    int fd = -1;           // the module's end of the socket pair; -1 once closed
    bool started = false;  // its Hello has arrived and was good
  };

  // Each _locked function needs mutex_.
  void spawn_locked();
  // Shuts the helper's socket down, which ends its session and any read on it, and moves it to
  // stopped_: its descriptor is closed by the holder of read_mutex_, never under a read on it.
  void stop_locked();
  // Records a failure of the running helper of `generation` and stops it: the reads fail with
  // `status` until the delay before the next start has passed. Nothing if a release stopped that
  // helper meanwhile.
  void fail(uint64_t generation, rdc_status_t status, const std::string& why);
  // Sets the delay before the next start after a failure in a row: needs mutex_.
  void delay_next_start_locked();
  // Needs read_mutex_: closes the descriptors of stopped helpers and reaps them, waiting for them
  // or on threads of their own (or here, when no thread can start).
  void finish_stopped(bool wait);
  // finish_stopped() on threads of their own, unless a read holds read_mutex_, which does it
  // when it ends.
  void finish_stopped_unless_reading();
  bool read_locked(uint32_t gpu_index, const std::vector<rdc_field_t>& fields,
                   std::vector<rdc_field_value_data>* values, std::vector<rdc_field_type_t>* types,
                   std::vector<rdc_status_t>* statuses);
  rdc_status_t await_hello(int fd, uint64_t generation);

  const std::string helper_path_;
  const std::string device_path_;
  const Timeouts timeouts_;
  const pid_t owner_;  // the process that made the client, whose children the helpers are

  mutable std::mutex mutex_;  // everything below except read_mutex_
  bool ended_ = false;        // stop() was called
  uint32_t watchers_ = 0;
  std::unique_ptr<Helper> helper_;
  std::vector<std::unique_ptr<Helper>> stopped_;
  uint32_t reaping_ = 0;  // stopped helpers that threads of their own reap
  std::condition_variable reaped_;
  uint64_t generation_ = 0;                    // counts the stops of the running helper
  std::map<uint32_t, uint32_t> agent_of_gpu_;  // RDC GPU index -> profiler agent index
  rdc_status_t failure_ = RDC_ST_OK;  // why the last helper failed, until a start is due again
  std::chrono::steady_clock::time_point retry_at_;
  std::chrono::milliseconds backoff_{0};

  // One read at a time. The descriptors of stopped helpers are closed under it.
  std::mutex read_mutex_;
};

// Where the module finds its helper, the device the helper's profiler opens, and how long the
// module waits for the helper (RdcRocpHelperPath.cc, a file of its own, so that a test that
// compiles the module's sources can define its own). The path is "" when the helper is not
// installed.
std::string rocp_helper_path();
std::string rocp_helper_device();
RdcRocpHelperClient::Timeouts rocp_helper_timeouts();

}  // namespace rdc
}  // namespace amd

#endif  // RDC_MODULES_RDC_ROCP_RDCROCPHELPERCLIENT_H_
