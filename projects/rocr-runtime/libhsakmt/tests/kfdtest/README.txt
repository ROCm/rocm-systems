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
  KFDResetTest.KnobRecoveryDefault needs gpu_recovery=-1 exactly;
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

or directly:

  sudo env KFDTEST_RESET_LANE=1 timeout 30m ./kfdtest --node=<node> --gtest_filter='KFDReset*-*_HwsOnly*:*_NoCwsr*:*FullReset*:*_Reload*'

reset_hws adds KFDResetTest.KnobHaltOnQueueReset_HwsOnly to the tests of
reset; the other _HwsOnly tests do a full reset or need a module reload
(*_Reload), and those are left out of every profile.

KFDResetTest.KnobHaltOnQueueReset_HwsOnly sets amdgpu.halt_if_hws_hang=0x4 at
runtime to check that the driver halts before resetting a hung queue, then sets
it back to 0 and checks that the queue reset follows:
- halt_if_hws_hang is an unsafe module parameter: writing it taints the kernel
  ('U' in /proc/sys/kernel/tainted), which persists until the next reboot;
- the test restores 0 when it ends, passes or fails, on exit(), after a watchdog
  (60 s, or half of kernel.hung_task_timeout_secs if that is shorter), and on
  SIGTERM (as sent by timeout), SIGINT, SIGHUP, SIGQUIT and the crash signals
  (SIGABRT, SIGSEGV, SIGBUS, SIGILL, SIGFPE) delivered to kfdtest. timeout runs
  kfdtest in its own process group, so a terminal Ctrl-C may not reach it: send
  signals to the kfdtest process directly.
  A restore on a signal or at exit prints "kfdtest: restored amdgpu.halt_if_hws_hang=0"
  to stderr.
  SIGKILL cannot be caught, so use timeout without a short -k (the default
  SIGTERM is handled), and after a kfdtest killed with SIGKILL restore it by hand:
    echo 0 | sudo tee /sys/module/amdgpu/parameters/halt_if_hws_hang
  Every reset-lane test FAILS as misconfigured while it is not 0;
- the test checks that a non-zero 0x4 halts before the per-queue reset. It fails
  with "HIQ unmap timed out (fence timeout)" if the HIQ unmap itself times out
  ("qcm fence wait loop timeout expired"), because the halt point under test was
  never reached; that does not identify the driver type (a driver that treats
  halt_if_hws_hang as on/off halts at the same point and passes). Proving that the
  bitmask is selective needs a separate full-reset test (left as a follow-up);
- loading amdgpu with gpu_recovery, debug_mask or reset_method set (all unsafe
  module parameters) taints the kernel too.

Full-reset tests (named *FullReset*) are not part of any profile. Run each in
its own kfdtest invocation, on an otherwise idle box:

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
cwsr_enable=0, include FullReset in the name of any test that does a
full reset, and end the name with _Reload if the test needs amdgpu loaded
with module parameters that are fixed at load time (gpu_recovery and
debug_mask are read-only, 0444; reset_method is 0644 but the test needs it set at load),
so the profiles above pick them up correctly. *_Reload* tests are left out of
every profile; run them by hand in a maintenance window, see "Module-parameter
tests" below. A test that detects
a state later tests must not run on, but that the kernel log does not show,
calls MarkRunUntrustworthy("<reason>") from the parent (a child reports the
condition to the parent over its ResetPeer). The GPU-free ResetLaneLogicTest.*
tests check this logic and run in the default per-ASIC filters.

Module-parameter tests (*_Reload) - maintenance window

Some tests need amdgpu loaded with specific module parameters (gpu_recovery and
debug_mask are read-only, 0444; reset_method is 0644 but must be set at load
for these tests). Each such test checks the parameters it needs and
FAILS with "reset lane misconfigured: requires amdgpu.<param>==<value>
(currently <value>)" on a box that is not loaded that way, before it touches
the device. Run them by hand, one test per kfdtest invocation, on an otherwise
idle box whose amdgpu can be unloaded (no display or other DRM clients). Each
run is one critical section under a lock shared with anything else that uses
the GPU: reload amdgpu with the test's parameters, run the test, reload amdgpu
with the defaults:

  sudo flock /tmp/gpu.lock sh -c 'modprobe -r amdgpu && modprobe amdgpu <params> &&
      env KFDTEST_RESET_LANE=1 timeout 30m ./kfdtest --node=<N> --gtest_filter=KFDResetTest.<test>;
      rc=$?; modprobe -r amdgpu && modprobe amdgpu; exit $rc'

The reload with the defaults runs whatever the test result, so the box leaves
the window in its normal configuration, and the exit status is the test's.
Use the same lock file for every run on that box.

  Test (KFDResetTest.)                       <params>                         Also needs
  KnobRecoveryOff_HwsOnly_Reload             gpu_recovery=0                   HWS
  KnobRecoveryMode2FullReset_Reload          gpu_recovery=4 reset_method=-1   GFX 9.4.2 or later GFX9
  KnobRingResetOffFullReset_HwsOnly_Reload   debug_mask=0x40                  HWS, per-queue reset
                                                                              support

KnobRecoveryOff_HwsOnly_Reload hangs a queue with GPU recovery disabled. It
asserts only that nothing is reset (no queue or GPU reset message) and that the
kernel log has no crash marker; the destroy result, the processes' events and
exit, the bystander's progress and whether the device is still usable are
logged. Its expected behaviour beyond that is to be confirmed by reviewers. The
hung scheduler is not recovered, so the device is unusable until amdgpu is
reloaded, which the window does.

KnobRecoveryMode2FullReset_Reload forces a full reset and checks that it
succeeds without a MODE1 reset. The MODE2 handler of these parts logs at debug
level only, so the test cannot see MODE2 itself; it logs a "MODE2 reset" line if
there is one. To get those messages into the log, enable amdgpu dynamic debug in
the critical section, after loading amdgpu and before running the test (the
test does not do it):

  echo 'module amdgpu +p' > /sys/kernel/debug/dynamic_debug/control

KnobRingResetOffFullReset_HwsOnly_Reload disables queue reset (debug_mask bit
0x40) and checks that a hung queue makes the driver reset the whole GPU, with
no per-queue reset. Like every full-reset test it must run in its own kfdtest
invocation.
