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
  reset         per-queue resets and tests that do not reset;   sudo timeout 30m ./run_kfdtest.sh -p reset -n <node>
                HWS or MES
  reset_hws     reset, plus the *_HwsOnly per-queue and         sudo timeout 30m ./run_kfdtest.sh -p reset_hws -n <node>
                no-reset tests; HWS only
  reset_nocwsr  *_NoCwsr tests; needs cwsr_enable=0             sudo timeout 30m ./run_kfdtest.sh -p reset_nocwsr -n <node>
  ras           RAS injection (the tests are DISABLED_, add      sudo timeout 30m ./run_kfdtest.sh -p ras -n <node>
                --gtest_also_run_disabled_tests to run them)
  reset_full_cycle  CycleNoLeakFullReset, once per kfdtest      sudo timeout 60m ./run_kfdtest.sh -p reset_full_cycle -n <node>
                process, KFDTEST_FULL_RESET_RUNS times
                (default 10); the first failure stops
                the whole profile (no later run or
                node); HWS or MES

or directly:

  sudo env KFDTEST_RESET_LANE=1 timeout 30m ./kfdtest --node=<node> --gtest_filter='KFDReset*-*_HwsOnly*:*_NoCwsr*:*FullReset*'

Today reset_hws selects the same tests as reset: its only extra test, the
_HwsOnly one, is a full-reset test, and those are left out of the multi-test
profiles.

KFDResetTest.CycleNoLeak (in reset and reset_hws) runs KFDTEST_RESET_CYCLES
per-queue reset cycles: default 50, minimum 20 (the test fails on a smaller
value or anything that is not a number). Expect about 9 s per cycle with
the default 9 s preemption timeout (measured: 50 cycles and 6 probes took 442 s
on a gfx950), so the default 50 cycles adds about 8 minutes to the profile; the
30m timeout above covers it. Raise the outer timeout when you raise
KFDTEST_RESET_CYCLES (allow about 9 s per cycle with the default preemption
timeout).

Both cycle tests probe the device from a fresh process: the probe creates
SDMA queues (up to 256) and then compute queues (up to 128) until creation
fails (the per-process queue limit, 127 on most parts, is shared by all queue
types, so the compute count is whatever remains), completes a packet on each and
destroys them. The reference probe must create at least one SDMA queue. CycleNoLeak probes once
before the first reset and after every 10 cycles; CycleNoLeakFullReset probes
before and after its full reset. Every later probe must reach the same compute
and SDMA queue counts as the probe taken before any reset. The SDMA pool size
the topology implies is logged for reference only. CycleNoLeak also checks the
kernel log after every cycle, so a long run does not overflow the log ring.

sudo's env_reset drops variables set in your shell, so pass them through env:

  sudo env KFDTEST_RESET_CYCLES=100 timeout 60m ./run_kfdtest.sh -p reset -n <node>
  sudo env KFDTEST_FULL_RESET_RUNS=20 timeout 120m ./run_kfdtest.sh -p reset_full_cycle -n <node>

The outer timeout must grow with the count (more cycles or more full-reset runs).
Without -n, run_kfdtest.sh repeats the reset_full_cycle runs on every GPU node in
turn (each node gets its own full resets).

Known issue: on gfx1200 with MES, reset_full_cycle has taken the GPU off the
bus. After three full resets in a row (about 10 s apart), the fourth run logged
"MES(1) failed to respond to msg=INVALIDATE_TLBS" and "device lost from bus!"
before its own reset, and the host stopped responding until it was reset.
Seen twice, including from a fresh boot. Run reset_full_cycle on such a GPU
only on a box you can afford to lose until it reboots; gfx950 (HWS) passes it.

Full-reset tests (named *FullReset*) are not part of the multi-test profiles.
reset_full_cycle runs KFDResetTest.CycleNoLeakFullReset repeatedly, one
kfdtest process per run (with -d, -c or -t it runs once). Each test checks the
kernel log only while it runs, but part of the GPU teardown finishes after its
kfdtest process exits. So before every run after the first, and
KFDTEST_FULL_RESET_SETTLE_S seconds (default 15) after the last one, the profile
also fails on GPU or kernel errors logged since the previous run started (bus
loss, a failed reset, MES timeouts other than REMOVE_QUEUE/SUSPEND, kernel
warnings, oopses, lockups), naming that run. It needs root to read the log. Run
any other full-reset test in its own kfdtest invocation, on an otherwise idle box:

  sudo env KFDTEST_RESET_LANE=1 timeout 30m ./kfdtest --node=<N> --gtest_filter=KFDResetTest.SmokeGpuRecoverFullReset
  sudo env KFDTEST_RESET_LANE=1 timeout 30m ./kfdtest --node=<N> --gtest_filter=KFDResetTest.SmokeHangHwsFullReset_HwsOnly   (HWS only)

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
