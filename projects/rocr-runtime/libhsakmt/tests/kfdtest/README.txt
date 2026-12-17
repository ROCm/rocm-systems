1. Note on building kfdtest

To build this kfdtest application, the following libraries should be already
installed on the building machine:
libdrm libdrm_amdgpu libhsakmt

If libhsakmt is not installed, but the headers and libraries are present
locally, you can specify its directory by
export LIBHSAKMT_PATH=/path/to/libhsakmt.a
With that, CMake/make will look for the lib at LIBHSAKMT_PATH/libhsakmt.a
Note that this assumes that you will be building kfdtest from the same thunk found in ../..

2. How to run kfdtest

Just run "./run_kfdtest.sh" under the building output folder. You may need
to specify library path through:
export LD_LIBRARY_PATH=/path/to/libhsakmt.a

Note: you can use "run_kfdtest.sh -h" to see more options.

3. Reset and recovery test lane

The KFDReset* tests hang queues and reset the GPU on purpose, and KFDRASTest.*
injects RAS errors. They are excluded from every ASIC filter in kfdtest.exclude
and only run through the profiles below, on a machine set aside for them.

Prerequisites:
- KFDTEST_RESET_LANE=1 in the environment. run_kfdtest.sh sets it for the reset*
  profiles; for a direct kfdtest run set it yourself (sudo env KFDTEST_RESET_LANE=1 ...).
  Without it every KFDReset* test FAILS before touching the device with "reset lane
  misconfigured: KFDTEST_RESET_LANE=1 not set", so a bare ./kfdtest run cannot reset
  a GPU by accident;
- run as root, with debugfs mounted (/sys/kernel/debug/kfd/hqds readable) and
  kernel lockdown off;
- no other KFD processes on the system (checked: the test fails otherwise),
  since a full reset can take down every KFD user. Other DRM clients such as
  a display can be disrupted by a full reset too, so use an otherwise idle box;
- the HWS or MES scheduler: amdgpu.sched_policy=2 (no HWS) cannot reset
  queues, and every test FAILS on it as misconfigured;
- amdgpu.gpu_recovery=-1 (default) or 1, amdgpu.halt_if_hws_hang=0;
- firmware with per-queue reset support for the per-queue reset tests
  (which also need GPU recovery enabled);
- amdgpu.cwsr_enable=0 on the kernel command line for the *_NoCwsr tests
  (boot a separate configuration for that profile);
- a kfdtest built with an LLVM that supports the GPU target, for the
  shader-based (endless kernel) reset tests.
The "workqueue: kfd_sdma_activity_worker [amdgpu] hogged CPU" warning that can
follow a queue preemption timeout is expected and allowlisted; hog warnings from
any other worker still fail the test.

Profiles (always put an outer timeout around the run):

  Profile       Runs                                            Command
  reset         per-queue resets and tests that do not reset;   sudo timeout 60m ./run_kfdtest.sh -p reset -n <node>
                HWS or MES
  reset_hws     reset, plus the *_HwsOnly per-queue and         sudo timeout 60m ./run_kfdtest.sh -p reset_hws -n <node>
                no-reset tests; HWS only
  reset_nocwsr  *_NoCwsr tests; needs cwsr_enable=0             sudo timeout 60m ./run_kfdtest.sh -p reset_nocwsr -n <node>
  ras           RAS injection (the tests are DISABLED_, add      sudo timeout 30m ./run_kfdtest.sh -p ras -n <node>
                --gtest_also_run_disabled_tests to run them)

reset and reset_hws include KFDResetRaceTest.RaceDestroy and KFDResetRaceTest.RaceEvict (see
"Race tests" below), reset_nocwsr their _NoCwsr variants. RaceEvict is strict and is
currently expected to fail: restoring an evicted process maps its reset queue again.
The race tests take about 16 s (RaceDestroy) to 29 s (RaceEvict) per iteration with the
default preemption timeout, which is why the outer timeouts above are 60 minutes.

or directly:

  sudo env KFDTEST_RESET_LANE=1 timeout 60m ./kfdtest --node=<node> --gtest_filter='KFDReset*-*_HwsOnly*:*_NoCwsr*:*FullReset*'

Today reset_hws selects the same tests as reset: its only extra test, the
_HwsOnly one, is a full-reset test, and those are left out of every profile.

Full-reset tests (named *FullReset*) are not part of any profile. Run each in
its own kfdtest invocation, on an otherwise idle box:

  sudo env KFDTEST_RESET_LANE=1 timeout 30m ./kfdtest --node=<N> --gtest_filter=KFDResetTest.SmokeGpuRecoverFullReset
  sudo env KFDTEST_RESET_LANE=1 timeout 30m ./kfdtest --node=<N> --gtest_filter=KFDResetTest.SmokeHangHwsFullReset_HwsOnly   (HWS only)
  sudo env KFDTEST_RESET_LANE=1 timeout 30m ./kfdtest --node=<N> --gtest_filter=KFDResetRaceTest.RaceDestroyDuringFullReset
  sudo env KFDTEST_RESET_LANE=1 timeout 30m ./kfdtest --node=<N> --gtest_filter=KFDResetRaceTest.RaceDestroyDuringFullReset_NoCwsr   (needs cwsr_enable=0)

RaceDestroyDuringFullReset does one iteration per invocation (a full reset ends the
kfdtest process's use of the device, see below) and ignores the value of
KFDTEST_RESET_RACE_ITERATIONS (an invalid value still fails the test, as it does for
RaceDestroy and RaceEvict). To repeat it, loop in the shell with a different seed
each time, under an exclusive lock so nothing else uses the GPU, and stop at the first
failure:

  for i in $(seq 1 50); do
      seed=$RANDOM$RANDOM
      echo "run $i seed $seed"
      sudo flock /tmp/kfdtest-gpu.lock env KFDTEST_RESET_LANE=1 KFDTEST_RESET_RACE_SEED=$seed \
          timeout 30m ./kfdtest --node=<N> --gtest_filter=KFDResetRaceTest.RaceDestroyDuringFullReset \
          || { echo "FAILED, seed $seed"; break; }
  done

Not every run races: the log of each one has a line "destroy of qh [..] vs reset [..]:
destroy overlapped the reset: yes|no". Grep the "overlapped the reset: yes" lines
(for example, tee each run's output to a file and grep them) to count the runs that actually
raced; a "no" run passes but did not exercise the race.

After a full reset the kfdtest process's own KFD process (tied to its mm)
has crossed the reset and cannot be re-opened in-process. The parent's KFD
process and VM went through the reset, so every later KFDReset* test (including
a second full reset) in the same process fails at once, by design, before it
touches the device.

The same happens when a test sees a full reset it did not expect in the kernel
log ("GPU reset(N) succeeded!" or "VRAM is lost due to GPU reset!" without
ExpectReset(ResetScope::Full)), or calls MarkRunUntrustworthy() for a condition
the log cannot show (e.g. an XCC desync): every later KFDReset* test in that
kfdtest process fails in SetUp with "this kfdtest process can no longer be
trusted: <reason> in <Suite.Test>", naming the test that caused it. Start a new
kfdtest invocation to continue.

Unmet preconditions are not skipped: such a test FAILS with
"reset lane misconfigured: <reason>" (e.g. any test with sched_policy=2, a
*_HwsOnly test on a MES GPU, or a *_NoCwsr test with CWSR enabled).

Every test also checks, at the end:
- the kernel log since the test started: crash markers (WARNING/BUG/Oops/
  lockdep/hung task) always fail; warnings and errors from this GPU fail unless
  the test expects them; messages the expected reset must print must be there.
  If the log wrapped during the test (/dev/kmsg EPIPE) the test fails;
- for leaks against the state at the start of the test: no forked child may
  keep a KFD process or queues, nor, mid-test only (TearDown reaps the children
  first), a DRM file; queue counts, active CP HQDs and
  VRAM use must be back to where they were. Active CP HQDs are only compared
  with HWS: MES maps queues itself and kfd/hqds does not show them.

Messages such as "queue ... is reset" or "Queues reset on process ..." are
expected in the kernel log while these tests run.

After a full reset the device is checked from a newly forked process, as the
test's own process went through the reset. If a reset does not complete, the
device is not usable afterwards, MES stops responding, or a child does not
exit in time, the test fails with "device wedged; reboot required" and every
later test in the run fails at once: the GPU is unusable until the machine is
rebooted, which is why the outer timeout is mandatory.

Naming: tests in this lane are named KFDReset*; add the suffix _HwsOnly to a
test that needs the HWS scheduler and _NoCwsr to one that needs
cwsr_enable=0, and include FullReset in the name of any test that does a
full reset, so the profiles above pick them up correctly. A test that detects
a state later tests must not run on, but that the kernel log does not show,
calls MarkRunUntrustworthy("<reason>") from the parent (a child reports the
condition to the parent over its ResetPeer). The GPU-free ResetLaneLogicTest.*
tests check this logic and run in the default per-ASIC filters.

Race tests

KFDResetRaceTest.RaceDestroy and RaceEvict (and the _NoCwsr variants, which hang the queue
with an endless kernel and need cwsr_enable=0) race a queue reset against another path
that takes the queue manager lock. A forked victim hangs a queue so that preempting it
fails; a bystander process with a PM4 and an SDMA loop must see no event and keep
making progress.
- RaceDestroy: a thread evicts the victim in a loop while the victim destroys its hung
  queue. The eviction trigger is mprotect() of a registered SVM range flagged
  GPU_ALWAYS_MAPPED: each CPU invalidation (either direction, populated pages) calls
  svm_range_evict() -> kgd2kfd_quiesce_mm() synchronously; the restore is queued about 1 ms
  later and succeeds even while the range is read-only. (Without the flag an xnack-on node
  only unmaps the range and evicts no queue.) The hung queue is wedged with a packet whose
  count is one dword too high; its sentinel is placed but not submitted until after the
  reset, so nothing un-wedges the queue before the destroy/eviction. The
  queue must be reset exactly once, the destroy must succeed and free it, the process
  must be restored and its other queue must work, and the reset queue must never run.
- RaceEvict: the victim evicts itself while its queue hangs, so the eviction resets the
  queue. Strict, and expected to fail on kernels where restoring the process maps the
  reset queue again (restore_process_queues_cpsch() treats it as active); the failure is
  the finding. RaceDestroy can expose the same driver issue in its eviction-first
  iterations (the restore may map the reset queue again, giving a second reset event).
- RaceDestroyDuringFullReset: the victim destroys its hung queue and a healthy queue
  while the parent resets the whole GPU (see the full-reset list above). The destroys may
  return success or EIO; every process gets the full-reset event and no queue survives.
RaceDestroy and RaceEvict FAIL with "cannot run on a node in recoverable-fault mode
(StallOnRetryFault)" on a node that stalls on retry faults (KFD refuses
HSA_SVM_FLAG_GPU_ALWAYS_MAPPED there, and the tests have no other eviction trigger).
On HWS the tests count active CP HQDs (kfd/hqds) to see whether a queue is mapped: a user
compute queue counts as one HQD, as the fixture's kfd/hqds parser counts (CP_HQD_ACTIVE
bit 0 only, so one per queue also on a multi-XCC partition). The bystander's PM4 queue is
one (its SDMA queue is not a CP HQD); the tests measure that first and fail with "reset
lane misconfigured" if it is not exactly 1 above the baseline.

On gfx950 with HWS, the bad-header hang escalates to a MEC pipe reset every time (kernel log
"Attempting pipe reset on XCC 0 pipe id 0" about 4 s after "Queue preemption failed"; it is a
pr_debug, so visible only with dynamic debug for amdgpu_amdkfd_gfx_v9.c, otherwise the tests
count resets by the time from "Queue preemption failed" to "is reset"), and repeated resets
can desync the per-XCC HW schedulers (an HIQ stays inside a runlist IB). RaceDestroy and
RaceEvict then fail with "XCC scheduler desync" and a per-XCC HQD summary (driver finding;
on XCC1-7 it is silent: queues are lost, nothing in dmesg). After such a failure, or "device
wedged", recover with KFDResetTest.SmokeGpuRecoverFullReset in its own kfdtest invocation, or
reboot. After an "unplanned full GPU reset" or an "XCC scheduler desync" failure the tests
also call MarkRunUntrustworthy(), so every later KFDReset test of that kfdtest invocation
fails at SetUp instead of running on the reset or wedged device.

Environment (checked, anything else FAILS the test):
  KFDTEST_RESET_RACE_ITERATIONS  iterations of RaceDestroy / RaceEvict, a plain decimal
                                 number from 1 to 10000; default 20
  KFDTEST_RESET_RACE_SEED        seed of the random jitter (0..50 ms) and of the
                                 destroy/evict lead, a plain decimal number from 0 to
                                 4294967295; default taken from the clock
The seed is always printed ("seed S (replay: KFDTEST_RESET_RACE_SEED=S)"). Run again
with the same value on the same build to replay the delays; the race itself is not
deterministic, so a failure may need several runs to reproduce.

Each iteration forks a fresh victim (KFD never clears a process's reset state). Measured
on gfx950 with queue_preemption_timeout_ms=9000: RaceDestroy takes about 15.7 s per
iteration, so about 5 minutes at the default 20 iterations and about 52 minutes at 200
(R=200). RaceEvict takes about 29 s per iteration (it stops at the first failure on
kernels with the re-add issue), so about 10 minutes at 20 and about 1 h 40 min at 200 when
it passes:

  sudo env KFDTEST_RESET_LANE=1 KFDTEST_RESET_RACE_ITERATIONS=200 timeout 3h ./kfdtest --node=<N> --gtest_filter=KFDResetRaceTest.RaceDestroy

/sys/module/amdgpu/parameters/queue_preemption_timeout_ms is writable at runtime (0644,
default 9000) and can be lowered for soak runs to cut the wait of every reset. The tests
never change it. Check a lowered value with KFDResetTest.SmokePreemptFail first, and
restore 9000 afterwards.
