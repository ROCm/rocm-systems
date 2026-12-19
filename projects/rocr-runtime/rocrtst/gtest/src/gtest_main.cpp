// Copyright 2006, Google Inc.
// All rights reserved.
//
// Redistribution and use in source and binary forms, with or without
// modification, are permitted provided that the following conditions are
// met:
//
//     * Redistributions of source code must retain the above copyright
// notice, this list of conditions and the following disclaimer.
//     * Redistributions in binary form must reproduce the above
// copyright notice, this list of conditions and the following disclaimer
// in the documentation and/or other materials provided with the
// distribution.
//     * Neither the name of Google Inc. nor the names of its
// contributors may be used to endorse or promote products derived from
// this software without specific prior written permission.
//
// THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS
// "AS IS" AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT
// LIMITED TO, THE IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR
// A PARTICULAR PURPOSE ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT
// OWNER OR CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL,
// SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT
// LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE,
// DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY
// THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT
// (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
// OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.

#include <stdio.h>

int hsa_arg_cnt;
char* hsa_arg_list[32];

#include "gtest/gtest.h"

// AILIROCR-620 HANG PROBE - DO NOT MERGE. Temporary CI-side diagnostic watchdog for one
// instrumented experiment chasing the intermittent gfx94X PC sampling CI hang. Fires well
// before the 15-minute GitHub Actions step timeout, dumps every thread's user-space stack
// (via gdb if present, else /proc fallback) plus KFD topology/proc state, then aborts so the
// hang is diagnosable instead of only timing out silently. Silent unless it fires. The runtime
// side (core/inc/ailirocr620_stall_probe.h) reports a stalled wait site much earlier, at 30 s.
// Not present on develop.
#include <unistd.h>
#include <sys/prctl.h>
#include <sys/types.h>
#include <cstdlib>
#include <cstdio>
#include <ctime>
#include <thread>
#include <atomic>
#include <chrono>
#include <string>

static std::atomic<bool> g_ailirocr620_watchdog_done{false};

static void Ailirocr620DumpDiagnostics() {
  pid_t pid = getpid();
  time_t t = time(nullptr);
  fprintf(stderr, "[AILIROCR620-WATCHDOG] firing at %s pid=%d\n", ctime(&t), (int)pid);
  fflush(stderr);

  char cmd[512];

  // Let the gdb child attach even under Yama ptrace_scope=1.
  prctl(PR_SET_PTRACER, PR_SET_PTRACER_ANY, 0, 0, 0);

  // Prefer gdb for a real all-thread backtrace.
  snprintf(cmd, sizeof(cmd),
           "timeout 180 gdb -p %d -batch -ex 'set pagination off' -ex 'thread apply all bt' "
           "-ex detach -ex quit 2>&1 | tee /tmp/ailirocr620_gdb_stacks_%d.txt >&2",
           (int)pid, (int)pid);
  int gdb_rc = system(cmd);
  fprintf(stderr, "[AILIROCR620-WATCHDOG] gdb attach rc=%d (0 usually means gdb ran; "
                  "nonzero/127 means gdb unavailable, see /proc fallback below)\n", gdb_rc);
  fflush(stderr);

  // /proc fallback: per-thread wchan, state and stack are readable without ptrace.
  snprintf(cmd, sizeof(cmd),
           "for t in /proc/%d/task/*; do "
           "echo ---tid $(basename $t)---; "
           "cat $t/status 2>/dev/null | grep -E '^(State|Pid|Tgid)'; "
           "echo wchan:; cat $t/wchan 2>/dev/null; echo; "
           "echo stack:; cat $t/stack 2>/dev/null; "
           "done >&2",
           (int)pid);
  system(cmd);

  // KFD-side state readable without root.
  system("echo '[AILIROCR620-WATCHDOG] /sys/class/kfd/kfd/proc:' >&2; "
         "ls -la /sys/class/kfd/kfd/proc/ >&2 2>&1");
  system("echo '[AILIROCR620-WATCHDOG] dmesg tail (may fail without root):' >&2; "
         "dmesg 2>&1 | tail -n 100 >&2");

  fflush(stderr);
}

static void Ailirocr620WatchdogThread() {
  // Fire at 6 minutes: comfortably inside the 15-minute GitHub Actions step timeout, so
  // the diagnostics are captured in the job log before the step itself is killed.
  const int timeout_s = 6 * 60;
  for (int waited = 0; waited < timeout_s; waited += 1) {
    if (g_ailirocr620_watchdog_done.load(std::memory_order_relaxed)) return;
    std::this_thread::sleep_for(std::chrono::seconds(1));
  }
  if (g_ailirocr620_watchdog_done.load(std::memory_order_relaxed)) return;
  Ailirocr620DumpDiagnostics();
  // Abort rather than silently let the step time out, so the log clearly shows this
  // watchdog (not the 15-minute step killer) ended the run, with diagnostics already
  // flushed above it.
  fprintf(stderr, "[AILIROCR620-WATCHDOG] aborting process after dumping diagnostics\n");
  fflush(stderr);
  std::abort();
}

GTEST_API_ int main(int argc, char** argv) {

  printf("Running main() from gtest_main.cc\n");
  std::thread(Ailirocr620WatchdogThread).detach();
  testing::InitGoogleTest(&argc, argv);

  // Copy cmdline args for Hsa into a globally visible symbol
  hsa_arg_cnt = argc;

  for (int jdx = 0; jdx < argc; jdx++) {
    hsa_arg_list[jdx] = argv[jdx];
  }

  int ret = RUN_ALL_TESTS();
  g_ailirocr620_watchdog_done.store(true, std::memory_order_relaxed);
  return ret;
}
