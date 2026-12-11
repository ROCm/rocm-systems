#!/usr/bin/env python3
# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Cycle a GPU through every NPS mode: set -> driver reload -> verify -> restore.

Laid out in phases, mirroring example/amd_smi_partition_example.py:

  Phase 1  Report the current mode and the modes the device advertises.
  Phase 2  For each mode: stage it, reload amdgpu, re-enumerate, verify.
  Phase 3  Put the device back on the mode the run started with.

Every call is issued against every handle amdsmi enumerates, and a mode counts as
applied only once all handles that can report one agree on it. In a partitioned
layout the sub-partition handles return NOT_SUPPORTED for the memory partition
APIs; those are skipped rather than counted as a mismatch.

The driver is only reloaded when a reload can actually change something -- a
mode the device does not list and rejects, or a mode that is already active, is
reported and skipped. Every external wait (modprobe, device re-enumeration) is bounded by a
timeout so a stuck reload fails the test instead of hanging the suite.

NOTE: Partition changes alter device topology -- AMD SMI must re-initialize.
AMD SMI builds its device table at amdsmi_init() and does not update it live, so
every processor handle is valid only inside the session that produced it. Each
phase below therefore opens its own AmdsmiSession rather than caching a handle.

Requirements
------------
- Root privileges with CAP_SYS_MODULE  (modprobe loads and unloads amdgpu)
- kmod installed   (modprobe in /usr/sbin or /sbin)
- amdgpu loaded as a module, not built into the kernel
- No other process holding amdgpu (GPU workloads, display servers, agents)
- AMDSMI_ALLOW_DESTRUCTIVE_TESTS=1  (both tests skip without it: released amdgpu
  drivers ignore a request for the active mode, so a staged mode cannot be
  cancelled, only applied by the next driver reload, and staging one without
  reloading leaves it for whoever reloads next)

With the flag set, an unmet requirement fails the test before any mode is staged.
Each test reloads amdgpu at least twice, so the two take about four minutes on an
eight-GPU node. Do not interrupt a reload; if one is interrupted, run
``modprobe amdgpu``.

Usage
-----
  1. Install amd-smi-lib & amd-smi-lib-test packages
  2. sudo AMDSMI_ALLOW_DESTRUCTIVE_TESTS=1 \
         /opt/rocm/share/amd_smi/tests/python_unittest/integration_test.py \
         -k test_memory_partition_cycle -v
"""

import os
import shutil
import subprocess
import time
import unittest

import common.common as common
from common.common import amdsmi

# modprobe is slow on large hives and the devices then come back asynchronously,
# so the unload/load call and the re-enumeration poll get separate bounds.
_MODPROBE_TIMEOUT_SEC = 300
_DEVICE_READY_TIMEOUT_SEC = 60
_DEVICE_POLL_SEC = 2
# A modprobe stuck in the driver stays in uninterruptible sleep and ignores
# SIGKILL, so the reap after a timeout needs its own bound.
_REAP_TIMEOUT_SEC = 10
# Rounds the accelerator profile restore makes; BUSY is retried.
_PROFILE_ATTEMPTS = 10
_PROFILE_RETRY_SEC = 2

# Fixed path and environment, so the caller's PATH and MODPROBE_OPTIONS don't apply.
_MODPROBE_DIRS = "/usr/sbin:/sbin"
_MODPROBE_ENV = {"PATH": "/usr/sbin:/usr/bin:/sbin:/bin"}
_CAP_SYS_MODULE = 16
_AMDGPU_REFCNT = "/sys/module/amdgpu/refcnt"
_AMDGPU_INITSTATE = "/sys/module/amdgpu/initstate"
_MODULES_DISABLED = "/proc/sys/kernel/modules_disabled"

# Debug: reload even when the mode was rejected or already active. Only takes
# effect alongside AMDSMI_ALLOW_DESTRUCTIVE_TESTS=1 below -- without that gate
# every test here skips, so this alone never touches modprobe.
_ALWAYS_RELOAD = os.environ.get("AMDSMI_TEST_ALWAYS_RELOAD") == "1"

# Opt-in: every test here stages modes and reloads amdgpu on live hardware.
_ALLOW_DESTRUCTIVE_TESTS = os.environ.get("AMDSMI_ALLOW_DESTRUCTIVE_TESTS") == "1"

_BANNER_WIDTH = 70

# name -> enum. UNKNOWN is a reporting sentinel, not settable. The shared table's
# status column is not used: _stage_mode states what it accepts itself.
_NPS_MODES = {
    name: partition_type
    for name, partition_type, _ in common.MEMORY_PARTITION_TYPES
    if name != "UNKNOWN"
}


def _modprobe_path():
    """modprobe in /usr/sbin or /sbin, or None when kmod is not installed there."""
    return shutil.which("modprobe", path=_MODPROBE_DIRS)


def _run_modprobe(*args):
    """Start ``modprobe *args``; the only process this module launches."""
    return subprocess.Popen([_modprobe_path(), *args], env=_MODPROBE_ENV)


def _read_first_line(path):
    """First line of *path*, or "" when it cannot be read."""
    try:
        with open(path, encoding="ascii") as f:
            return f.readline().strip()
    except OSError:
        return ""


def _amdgpu_refcount():
    """amdgpu's module refcount, or -1 when it is built in, not loaded, or unreadable."""
    value = _read_first_line(_AMDGPU_REFCNT)
    return int(value) if value.isdigit() else -1


def _amdgpu_resolvable():
    """True when ``modprobe -n amdgpu`` finds the module for the running kernel."""
    proc = _run_modprobe("-n", "amdgpu")
    try:
        return proc.wait(timeout=_REAP_TIMEOUT_SEC) == 0
    except subprocess.TimeoutExpired:
        proc.kill()
        return False


def _can_load_modules():
    """True when this process holds CAP_SYS_MODULE."""
    try:
        with open("/proc/self/status", encoding="ascii") as f:
            for line in f:
                if line.startswith("CapEff:"):
                    return bool(int(line.split()[1], 16) >> _CAP_SYS_MODULE & 1)
    except (OSError, ValueError, IndexError):
        pass
    return False


class AmdsmiSession:
    """Scoped amdsmi_init / amdsmi_shut_down pair yielding the handle list."""

    def __enter__(self):
        amdsmi.amdsmi_init()
        try:
            return amdsmi.amdsmi_get_processor_handles()
        except amdsmi.AmdSmiException:
            # __exit__ never runs when __enter__ raises, so unwind the init here.
            amdsmi.amdsmi_shut_down()
            raise

    def __exit__(self, *_):
        try:
            amdsmi.amdsmi_shut_down()
        except amdsmi.AmdSmiLibraryException:
            pass


class TestGpuMemoryPartitionCycle(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if os.geteuid() != 0:
            raise unittest.SkipTest("Memory partition tests need root/admin")
        cls.common = common.Common(common.verbose)

    def setUp(self):
        # The mode that may be staged for the next reload, or None; only a reload clears it.
        self._staged_mode = None
        # Profiles are restored only after the memory partition.
        self._memory_restored = False

    def tearDown(self):
        try:
            amdsmi.amdsmi_shut_down()
        except amdsmi.AmdSmiLibraryException:
            pass

    # -- output -------------------------------------------------------------

    def _separator(self, title):
        header = f"--- {title} "
        self.common.print(f"\n{header}{'-' * (_BANNER_WIDTH - len(header))}")

    # -- queries ------------------------------------------------------------

    def _physical_gpu_count(self):
        """Physical GPUs in the system. Caller must hold an open session.

        A socket is keyed on the BD of the BDF, so every logical partition of a
        GPU folds into one socket. The processor handle list does not: a reload
        resets the accelerator partition to the default for the new NPS mode, so
        the handle count legitimately changes (SPX -> CPX multiplies it).
        """
        return len(amdsmi.amdsmi_get_socket_handles())

    def _for_each_gpu(self, call_name, api, accept, params=""):
        """Run *api* on every handle in one session; return ``{index: result}``.

        Only handles that answered appear in the result. In a partitioned layout
        amdsmi enumerates one handle per logical partition, and the sub-partition
        handles report NOT_SUPPORTED for the memory partition APIs -- they drop
        out here rather than counting as a mismatch when modes are compared.
        """
        answered = {}
        with AmdsmiSession() as gpus:
            # Printed before the ### marker so the api_summary parser still sees
            # the status line as the one following it.
            self.common.print(
                f"  >> Device Count: {self._physical_gpu_count()} physical GPUs, "
                f"{len(gpus)} (processor) partition handles"
            )
            self.assertTrue(gpus, "No GPU handles returned after amdsmi_init()")
            # One sweep per call so a device that reports an unaccepted status
            # cannot hide the devices after it.
            with self.common.status_sweep():
                for i, gpu in enumerate(gpus):
                    msg = f"\t### {call_name}(gpu={i}{params}):"
                    with self.common.expect_status(msg, accept):
                        answered[i] = api(gpu)
                    # Setters return nothing; only a getter has a result to show.
                    if answered.get(i) is not None:
                        self.common.print(f"\t\t{answered[i]}")
        return answered

    def _read_modes(self):
        """``{index: NPS mode}`` for every handle that reports one."""
        return self._for_each_gpu(
            "amdsmi_get_gpu_memory_partition",
            amdsmi.amdsmi_get_gpu_memory_partition,
            accept=[amdsmi.AmdSmiStatus.SUCCESS, amdsmi.AmdSmiStatus.NOT_SUPPORTED],
        )

    @staticmethod
    def _agreed_mode(modes):
        """The mode every readable handle agrees on, or None when they differ."""
        distinct = set(modes.values())
        return distinct.pop() if len(distinct) == 1 else None

    def _read_configs(self):
        """``{index: memory partition config}`` for every handle that reports one."""
        return self._for_each_gpu(
            "amdsmi_get_gpu_memory_partition_config",
            amdsmi.amdsmi_get_gpu_memory_partition_config,
            accept=[amdsmi.AmdSmiStatus.SUCCESS, amdsmi.AmdSmiStatus.NOT_SUPPORTED],
        )

    def _read_caps(self):
        """Modes to attempt: the advertised caps, else every known NPS mode.

        Memory partition is hive-wide, so the first handle that answers speaks
        for the system. A device that reports no caps still gets each mode
        attempted, and may answer INVAL.
        """
        for config in self._read_configs().values():
            caps = [c for c in config.get("partition_caps", []) if c in _NPS_MODES]
            if caps:
                return caps
        return list(_NPS_MODES)

    @staticmethod
    def _profile_of(profile):
        """``(index, name)`` for a handle that owns an accelerator profile, else None.

        This getter reports NOT_SUPPORTED in-band as "N/A" instead of raising, so
        sub-partition handles have to be filtered on the value rather than dropping
        out of _for_each_gpu the way the memory partition getters do.
        """
        partition = profile["partition_profile"]
        index = partition["profile_index"]
        return (index, partition["profile_type"]) if isinstance(index, int) else None

    @staticmethod
    def _describe_profiles(profiles):
        """One-line summary, e.g. ``SPX (index 0) on 8 GPUs``."""
        if not profiles:
            return "none reported"
        distinct = sorted({f"{name} (index {index})" for index, name in profiles})
        return f"{', '.join(distinct)} on {len(profiles)} GPUs"

    def _read_accelerator_profiles(self):
        """``[(index, name), ...]``, one entry per physical GPU, in handle order."""
        profiles = self._for_each_gpu(
            "amdsmi_get_gpu_accelerator_partition_profile",
            amdsmi.amdsmi_get_gpu_accelerator_partition_profile,
            accept=[amdsmi.AmdSmiStatus.SUCCESS, amdsmi.AmdSmiStatus.NOT_SUPPORTED],
        )
        return [p for p in map(self._profile_of, profiles.values()) if p is not None]

    # -- policy -------------------------------------------------------------

    @staticmethod
    def _reload_blocker():
        """Why amdgpu cannot be reloaded, or None. Callers must hold no open session."""
        if not _modprobe_path():
            return "modprobe not found in /usr/sbin or /sbin (install kmod)"
        if not _can_load_modules():
            return "this process cannot load kernel modules (needs root with CAP_SYS_MODULE)"
        if _read_first_line(_MODULES_DISABLED) == "1":
            return "kernel module loading is disabled (kernel.modules_disabled=1)"
        if _read_first_line(_AMDGPU_INITSTATE) != "live":
            return (
                "amdgpu is not a loaded module (it may be built into the kernel), "
                "so it cannot be reloaded"
            )
        # A container without /lib/modules of the host could unload amdgpu but not load it.
        if not _amdgpu_resolvable():
            return "modprobe cannot find the amdgpu module for this kernel"
        refcount = _amdgpu_refcount()
        if refcount < 0:
            return "amdgpu refcnt is unreadable"
        if refcount:
            return (
                f"amdgpu is in use by another process (refcnt {refcount}); "
                "the NPS cycle needs the GPUs idle"
            )
        return None

    def _require_destructive(self):
        """Skip without the flag; with it, fail before staging if amdgpu cannot be reloaded."""
        if not _ALLOW_DESTRUCTIVE_TESTS:
            self.skipTest(
                "AMDSMI_ALLOW_DESTRUCTIVE_TESTS not set; a staged mode would wait for the "
                "next driver reload by anyone"
            )
        blocker = self._reload_blocker()
        if blocker:
            self.fail(f"{blocker}; nothing was staged")

    @staticmethod
    def _reload_skip_reason(mode, staged, current):
        """Why a reload would change nothing, or None when one is needed."""
        if _ALWAYS_RELOAD:
            return None
        if not staged:
            return f"{mode} rejected; skipping driver reload"
        if mode == current:
            return f"{mode} already active; skipping driver reload"
        return None

    # -- mutations ----------------------------------------------------------

    def _stage_mode(self, mode, active):
        """Stage *mode* on every device. False when no device accepted it.

        *active* is the mode the devices run now. A handle whose capabilities list
        *mode* must accept it, the rule TestMemoryPartitionCycle applies in amdsmitst.
        """
        listing = {
            i for i, config in self._read_configs().items() if mode in config["partition_caps"]
        }
        # Every handle is asked, so two rejections are expected: INVAL from a handle that
        # does not list the mode, and NOT_SUPPORTED from a sub-partition handle.
        accept = [
            amdsmi.AmdSmiStatus.SUCCESS,
            amdsmi.AmdSmiStatus.INVAL,
            amdsmi.AmdSmiStatus.NOT_SUPPORTED,
        ]
        was_staged = self._staged_mode
        # Any mode but the active one may stay staged, even if the sweep fails.
        if mode != active:
            self._staged_mode = mode
        successfully_set = self._for_each_gpu(
            "amdsmi_set_gpu_memory_partition_mode",
            lambda gpu: amdsmi.amdsmi_set_gpu_memory_partition_mode(gpu, _NPS_MODES[mode]),
            accept=accept,
            params=f", memory_partition_type={mode}",
        )
        if not successfully_set:
            self._staged_mode = was_staged
        rejected = sorted(listing - set(successfully_set))
        self.assertFalse(
            rejected, f"{mode} rejected by handles {rejected}, whose capabilities list it"
        )
        return bool(successfully_set)

    def _staged_warning(self):
        """What a failed reload leaves behind, for the failure message."""
        if self._staged_mode is None:
            return ""
        return f"; {self._staged_mode} is still staged, and the next amdgpu load applies it"

    def _reload_driver(self):
        """Unload then reload amdgpu. shell=False, so there is no injection surface.

        Mandatory for a staged memory partition to take effect. Callers must hold no
        open session, and the baseline count below is read in a scoped one -- amdsmi
        may hold /dev/dri descriptors that would make ``modprobe -r`` fail with
        "module in use".
        """
        self.assertTrue(
            _ALLOW_DESTRUCTIVE_TESTS, "reloading amdgpu needs AMDSMI_ALLOW_DESTRUCTIVE_TESTS=1"
        )
        self._separator("Reload driver")
        with AmdsmiSession():
            expected = self._physical_gpu_count()
        blocker = self._reload_blocker()
        if blocker:
            self.fail(f"{blocker}{self._staged_warning()}")
        self.common.print("  Reloading driver, this may take some time...")
        started = time.monotonic()
        error = self._modprobe("-r", "amdgpu")
        if error and ("SIGKILL" in error or _read_first_line(_AMDGPU_INITSTATE) == "live"):
            self.fail(f"{error}{self._staged_warning()}")
        # Never leave the driver unloaded, even when the unload reported a failure: try the
        # load twice, unless modprobe is stuck.
        error = self._modprobe("amdgpu")
        if error and "SIGKILL" not in error:
            error = self._modprobe("amdgpu")
        if error:
            staged = f" up in {self._staged_mode}" if self._staged_mode else ""
            self.fail(
                f"{error}; amdgpu is not loaded, and its next load may bring the GPUs{staged}"
            )
        probe_started = time.monotonic()
        self._wait_for_devices(expected)
        self._staged_mode = None
        self.common.print(
            f"  {expected} physical GPUs re-enumerated in {time.monotonic() - probe_started:.1f}s"
        )
        self.common.print(f"  Driver reloaded in {time.monotonic() - started:.1f}s total")

    def _modprobe(self, *args):
        """Run ``modprobe *args`` to completion; return an error message, or None."""
        command = " ".join(("modprobe", *args))  # log text only; never handed to a shell
        self.common.print(f"  {command} (timeout {_MODPROBE_TIMEOUT_SEC}s)")
        leg_started = time.monotonic()
        proc = _run_modprobe(*args)
        try:
            returncode = proc.wait(timeout=_MODPROBE_TIMEOUT_SEC)
        except subprocess.TimeoutExpired:
            proc.kill()
            try:
                proc.wait(timeout=_REAP_TIMEOUT_SEC)
            except subprocess.TimeoutExpired:
                return (
                    f"{command} timed out after {_MODPROBE_TIMEOUT_SEC}s and ignored SIGKILL: "
                    "it is stuck inside the driver and cannot be cancelled, so the node needs "
                    f"a reboot. See dmesg and {_AMDGPU_INITSTATE}"
                )
            return f"{command} timed out after {_MODPROBE_TIMEOUT_SEC}s"
        if returncode != 0:
            return f"{command} exited {returncode}; check dmesg"
        self.common.print(f"    took {time.monotonic() - leg_started:.1f}s")
        return None

    def _wait_for_devices(self, expected):
        """Block until *expected* physical GPUs (sockets) re-enumerate after a reload.

        modprobe returns once the module is inserted; the devices then probe
        asynchronously and one at a time, so poll rather than assume a fixed
        settle time. We used socket count as a check, since the partitioned
        devices can fluctuate based on the NPS mode.
        """
        deadline = time.monotonic() + _DEVICE_READY_TIMEOUT_SEC
        found = 0
        while True:
            time.sleep(_DEVICE_POLL_SEC)
            try:
                with AmdsmiSession():
                    found = self._physical_gpu_count()
                    if found >= expected:
                        return
            except amdsmi.AmdSmiException:
                pass
            if time.monotonic() >= deadline:
                self.fail(
                    f"Only {found} of {expected} physical GPUs enumerated within "
                    f"{_DEVICE_READY_TIMEOUT_SEC}s of reloading amdgpu"
                )

    def _restore_memory_partition(self, mode):
        """Put the device back on the memory partition mode the run started with."""
        self._separator(f"Restore memory partition ({mode})")
        if not self.common.check_amdgpu_driver():
            if self._staged_mode is not None:
                self.fail(
                    f"amdgpu is not loaded; its next load may apply {self._staged_mode}, not {mode}"
                )
            self.common.print(f"  amdgpu is not loaded; cannot restore {mode} -- node left as-is")
            return
        if self._staged_mode is not None:
            # Released drivers ignore a request for the active mode, so apply it first.
            self._reload_driver()
        active = self._agreed_mode(self._read_modes())
        if active == mode and not _ALWAYS_RELOAD:
            self.common.print(f"  already on {mode}; nothing to restore")
        else:
            if not self._stage_mode(mode, active):
                self.fail(f"could not stage restore back to {mode}")
            self._reload_driver()
            self._assert_all_on(self._read_modes(), mode, "restore failed")
        self._memory_restored = True

    def _restore_accelerator_profiles(self, profiles):
        """Re-apply the accelerator profiles captured before the cycle.

        A memory partition reload resets the accelerator profile to the new mode's
        default, and profile_index only means anything against that mode's config
        table -- so this runs after the memory partition is back on the original.
        """
        if not profiles:
            return
        self._separator("Restore accelerator partition")
        if not self._memory_restored:
            self.common.print(
                "  memory partition was not restored; the accelerator profile is not restored"
            )
            return
        self.common.print(f"  Restoring : {self._describe_profiles(profiles)}")
        # Read every GPU, set those that differ, then wait; a new session per round.
        current = []
        rejected = {}  # GPUs whose restore failed with anything but BUSY
        for attempt in range(1, _PROFILE_ATTEMPTS + 1):
            with AmdsmiSession() as gpus:
                owners = []  # (handle, profile) for each handle that owns a profile
                for gpu in gpus:
                    profile = self._profile_of(
                        amdsmi.amdsmi_get_gpu_accelerator_partition_profile(gpu)
                    )
                    if profile is not None:
                        owners.append((gpu, profile))
                current = [profile for _, profile in owners]
                if current == profiles or attempt == _PROFILE_ATTEMPTS:
                    break
                pending = False
                for i, ((gpu, profile), (index, name)) in enumerate(zip(owners, profiles)):
                    if profile[0] == index or i in rejected:
                        continue
                    pending = True
                    self.common.print(
                        "\t### amdsmi_set_gpu_accelerator_partition_profile("
                        f"gpu={i}, profile={name}, index={index}): attempt {attempt}"
                    )
                    try:
                        amdsmi.amdsmi_set_gpu_accelerator_partition_profile(gpu, index)
                    except amdsmi.AmdSmiLibraryException as e:
                        if e.get_error_code() != amdsmi.AmdSmiStatus.BUSY:
                            rejected[i] = f"{name}: {e}"
                if not pending:
                    break
            time.sleep(_PROFILE_RETRY_SEC)
        self.assertFalse(rejected, f"restoring accelerator profiles failed: {rejected}")
        self.assertEqual(
            current, profiles, f"accelerator profiles not restored after {_PROFILE_ATTEMPTS} rounds"
        )

    def _assert_all_on(self, modes, mode, context):
        """Fail unless every handle that reported a mode reports *mode*."""
        self.assertTrue(modes, f"{context}: no device reported a memory partition mode")
        mismatched = {i: m for i, m in modes.items() if m != mode}
        self.assertFalse(
            mismatched,
            f"{context}: expected all {len(modes)} readable devices on {mode}, "
            f"but {len(mismatched)} differ: {mismatched}",
        )

    # -- tests ---------------------------------------------------------------

    def test_applying_memory_partition_needs_reload(self):
        """Staging a mode must not change the active mode until the driver reloads.

        Documented in docs/conceptual/partition.md: the set call alone does not apply
        the change, and the system keeps the old configuration until the next driver
        load. Nothing here reloads, so nothing should change until the restore.
        """
        self.common.print_func_name("")
        self._require_destructive()
        self._separator("Set without reload")

        before = self._read_modes()
        original = self._agreed_mode(before)
        if original not in _NPS_MODES:
            self.skipTest(f"No settable memory partition mode to restore: {before}")
        accelerator = self._read_accelerator_profiles()
        # Registered before any set so a failure below cannot leave a mode staged.
        # LIFO: the reload resets the accelerator profile, so it is restored last.
        self.addCleanup(self._restore_accelerator_profiles, accelerator)
        self.addCleanup(self._restore_memory_partition, original)

        for mode in _NPS_MODES:
            with self.subTest(mode=mode):
                staged = self._stage_mode(mode, original)
                self.assertEqual(
                    self._read_modes(),
                    before,
                    f"{mode} was staged without a driver reload; the reported mode must not change",
                )
                if staged:
                    self.common.print(f"  [PASS] {mode} staged; reported mode unchanged")
                else:
                    self.common.print(f"  [INFO] {mode} was rejected; reported mode unchanged")

    def test_cycle_memory_partition_modes(self):
        self.common.print_func_name("")
        self._require_destructive()

        # -- Phase 1: what the device reports today -------------------------
        self._separator("Current memory partition")
        modes = self._read_modes()
        original = self._agreed_mode(modes)
        if original not in _NPS_MODES:
            self.skipTest(f"No settable memory partition mode to restore: {modes}")
        caps = self._read_caps()
        accelerator = self._read_accelerator_profiles()

        # Every advertised mode in order, then the starting mode once more so the
        # run ends where it began. The leading pass over the starting mode is
        # already active, so it stages without a reload.
        candidates = list(caps)
        if original in caps:
            candidates.append(original)

        self.common.print(f"  Current mode : {original} (on {len(modes)} sockets)")
        self.common.print(f"  Accelerator  : {self._describe_profiles(accelerator)}")
        self.common.print(f"  Attempting   : {', '.join(candidates)}")

        # Cleanups run LIFO, so registering the accelerator profile first runs
        # it last -- the memory reload resets it to the new mode's default.
        self.addCleanup(self._restore_accelerator_profiles, accelerator)
        # A no-op when nothing changed, so a device that rejects every mode
        # is never reloaded on the way out.
        self.addCleanup(self._restore_memory_partition, original)

        # -- Phase 2: stage / reload / verify, once per mode ----------------
        current = original
        applied = []
        for mode in candidates:
            self._separator(f"Set memory partition -> {mode}")
            staged = self._stage_mode(mode, current)

            skipped = self._reload_skip_reason(mode, staged, current)
            if skipped:
                self.common.print(f"  {skipped}")
                continue

            # Outside the subTest below: subTest swallows failures, and continuing
            # the cycle after a broken reload only buries the real cause.
            self._reload_driver()
            modes = self._read_modes()
            current = self._agreed_mode(modes)

            with self.subTest(mode=mode):
                if not staged:
                    self.common.print(f"  [INFO] {mode} was rejected; active mode is {current}")
                else:
                    self._assert_all_on(modes, mode, f"after reload to {mode}")
                    applied.append(mode)
                    self.common.print(
                        f"  [PASS] {mode} applied and verified on {len(modes)} devices"
                    )

        # -- Phase 3: leave the device as the run found it ------------------
        self._separator("Summary")
        if applied:
            self.common.print(f"  Modes applied : {', '.join(applied)}")
        else:
            self.common.print("  No mode was settable; validated the reported status instead")
