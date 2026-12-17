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

or directly:

  sudo env KFDTEST_RESET_LANE=1 timeout 30m ./kfdtest --node=<node> --gtest_filter='KFDReset*-*_HwsOnly*:*_NoCwsr*:*FullReset*'

Today reset_hws selects the same tests as reset: its only extra test, the
_HwsOnly one, is a full-reset test, and those are left out of every profile.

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
cwsr_enable=0, and include FullReset in the name of any test that does a
full reset, so the profiles above pick them up correctly. A test that detects
a state later tests must not run on, but that the kernel log does not show,
calls MarkRunUntrustworthy("<reason>") from the parent (a child reports the
condition to the parent over its ResetPeer). The GPU-free ResetLaneLogicTest.*
tests check this logic and run in the default per-ASIC filters.

Full reset across compute partition modes

KFDResetPartitionTest.GpuRecoverFullReset (amdgpu_gpu_recover) and
KFDResetPartitionTest.HangHwsFullReset_HwsOnly (kfd/hang_hws, HWS only) check
that a full reset leaves every compute partition of the device intact, in
whatever compute partition mode the device is in:
- before the reset, the device's KFD nodes match the mode (SPX 1, DPX 2,
  TPX 3, QPX 4, CPX one per XCC), with equal XCC counts and SDMA engines on
  each; one victim process per partition keeps a dispatch and a copy loop
  busy into the reset;
- every process (the victims and kfdtest itself) gets at least 1 and at most
  one reset event per partition (plus one per GPU node of the same XGMI hive)
  (exactly 1 with one partition and no hive peers; peers are counted from
  amdgpu's xgmi_hive_info, as KFD's hive_id matches it only with
  amdgpu.use_xgmi_p2p=1), each saying
  GPU_HANG, whole-GPU reset and memory lost;
- the kernel log shows the expected reset method and no other;
- the compute and memory partition modes, the topology generation_id and every
  GPU node's ids, XCC count and render minor are unchanged;
- a new process on each partition creates a PM4 and an SDMA queue, completes
  a dispatch and a copy within 10 s of being forked, gets no reset event and
  destroys its queues cleanly.

--node must be the device's first partition node: the lowest-numbered of its
nodes, whose location_id ends in 0 in DPX/TPX/QPX/CPX. The test fails as
misconfigured otherwise; with a later partition node it fails earlier, in SetUp,
with "PCI device ... of node N does not exist". Use the first partition node
(run_reset_partitions.sh resolves it). Mode switches renumber the
nodes, so look the node up again after one (run_kfdtest.sh -l lists them).

The expected reset method comes from KFDTEST_RESET_METHOD=mode1|mode2, or else
from amdgpu.reset_method when it is 2 (MODE1) or 3 (MODE2). With neither (the
default reset_method=-1) the test fails as misconfigured, as it has nothing to
check the log against. Direct runs, each in its own kfdtest invocation:

  sudo env KFDTEST_RESET_LANE=1 KFDTEST_RESET_METHOD=mode1 timeout 30m ./kfdtest --node=<first node> --gtest_filter=KFDResetPartitionTest.GpuRecoverFullReset
  sudo env KFDTEST_RESET_LANE=1 KFDTEST_RESET_METHOD=mode1 timeout 30m ./kfdtest --node=<first node> --gtest_filter=KFDResetPartitionTest.HangHwsFullReset_HwsOnly   (HWS only)

run_reset_partitions.sh runs both tests -k times each (default 3, one kfdtest
process per run) in each requested mode, switches the mode between runs, and
supplies KFDTEST_RESET_METHOD (-x; by default MODE2 with -r mode2 or
reset_method=3 or gpu_recovery=4/5, else MODE2 on an APU or CPU-attached
GPU, MODE1 on a dGPU; an APU running with a VRAM carveout does not report the
capability bit used to detect an APU, so pass -x mode2 there). It stops at the first failure
and restores the original mode only after a clean run; otherwise it prints the
command that restores it. --dry-run prints its checks and plan and changes
nothing. Examples (-n takes any node of the GPU):

  sudo ./run_reset_partitions.sh -n <node> --dry-run
  sudo timeout 30m ./run_reset_partitions.sh -n <node>                        current mode, default method
  sudo timeout 120m ./run_reset_partitions.sh -n <node> -m all                every available mode
  sudo timeout 120m ./run_reset_partitions.sh -n <node> -m SPX,CPX -r mode2   forced MODE2

Allow about 30 minutes for the current mode and 120 for all modes; more with
a larger -k.

These runs need a maintenance window on a dedicated box:
- a compute partition mode can be switched only while no KFD process exists
  (the script checks), and the switch renumbers the KFD nodes;
- only NPS1 is supported (the script checks the memory partition mode);
- -r mode2 writes amdgpu.reset_method=3 at runtime: the parameter is marked
  unsafe, so this taints the kernel, and it applies to every GPU in the box
  until the script restores it on exit. The alternative is booting or
  reloading amdgpu with gpu_recovery=4 or 5 (MODE2 on GPUs that support it),
  which needs a module reload;
- some GPUs name MODE2 in the kernel log only in the dynamic-debug message
  "Getting reset handler for method 3". The script enables it for the run
  (format "Getting reset handler" in /sys/kernel/debug/dynamic_debug/control)
  and disables it again on exit; a direct mode2 run needs it enabled by hand.
