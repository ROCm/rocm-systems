#!/usr/bin/env python3
# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Reports the BIOS, GPU and CPU state of an LSTT CI host.

Run it by hand on the host and in CI (.github/workflows/lstt-hw-health.yml)
with the same arguments, and the two results are the same.

This repository is public, so the output is kept minimal: a generic id for the
host, the BIOS version, and pass or fail for the module and GPU checks. The real
host name is never printed. When running by hand, set EXPECT_HOSTNAME to the
machine's short host name to check that you are on the machine you mean; the
check is skipped when it is not set, as in CI, where the runner labels pick the
host. The amdgpu version and the output of rocminfo and docker are never read
into the output.

With --bmc it also checks that the host's BMC answers over IPMI. Only
reachability is reported: the BMC firmware version is never read into the output.

With --cpu-only it checks the host's CPU instead, from /proc and /sys: the socket
count, that no CPU is offline, and that no OS frequency limit holds a CPU under half
of its own maximum. A limit set in firmware (such as an HSMP boost limit) is not
visible there and is not checked. Give the expected --cpu-sockets and --min-cpus;
--hsmp also requires /dev/hsmp. No CPU model or frequency is read into the output,
only counts and pass or fail.
"""

import argparse
import glob
import os
import shutil
import socket
import subprocess
import sys

DEFAULT_IMAGE = "rocm/dev-ubuntu-22.04:7.2"
BIOS_FILE = "/sys/class/dmi/id/bios_version"
CHECKS = ("host", "bios", "driver", "gpu")


class Report:
    def __init__(self):
        self.failed = False
        summary = os.environ.get("GITHUB_STEP_SUMMARY")
        self._summary = open(summary, "a") if summary else None
        self._annotate = os.environ.get("GITHUB_ACTIONS") == "true"

    def line(self, text):
        print(text, flush=True)
        if self._summary:
            self._summary.write(text + "\n")
            self._summary.flush()

    def fail(self, line, error):
        self.failed = True
        self.line(line)
        print(f"::error::{error}" if self._annotate else f"ERROR: {error}", flush=True)


def check_host(report):
    expected = os.environ.get("EXPECT_HOSTNAME", "").strip()
    if not expected:
        return True
    if socket.gethostname().split(".")[0] != expected:
        report.fail(
            "- host identity: not the expected machine",
            "The job ran on a different machine than this row expects. Check the "
            "runner labels.",
        )
        return False
    report.line("- host identity: matches")
    return True


def check_bios(report):
    with open(BIOS_FILE) as f:
        report.line(f"- BIOS: {f.read().strip()}")


def check_driver(report):
    # Test the module's directory, not its version file: only the DKMS driver
    # exports a version, so the inbox driver would otherwise look not loaded.
    if not os.path.isdir("/sys/module/amdgpu"):
        report.fail(
            "- amdgpu: not loaded",
            "The amdgpu module is not loaded, so no GPU test can run on this host.",
        )
        return
    report.line("- amdgpu: loaded")


def check_bmc(report):
    def fail(msg):
        report.fail(f"- BMC: {msg}", msg)

    if not any(
        os.path.exists(d) for d in ("/dev/ipmi0", "/dev/ipmi/0", "/dev/ipmidev/0")
    ):
        return fail(
            "no IPMI device on the host (/dev/ipmi0), so it cannot reach its BMC in-band"
        )
    try:
        proc = subprocess.run(
            ["sudo", "-n", "ipmitool", "mc", "info"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=60,
        )
    except FileNotFoundError:
        return fail("sudo or ipmitool is not installed on the host")
    except subprocess.TimeoutExpired:
        return fail(
            "ipmitool did not answer within 60 seconds: the BMC is not responding"
        )
    if proc.returncode != 0:
        return fail(
            f"`sudo -n ipmitool mc info` failed (exit {proc.returncode}): no passwordless "
            "sudo rule for the runner user, or the BMC is not responding"
        )
    report.line("- BMC: reachable")


CPUINFO = "/proc/cpuinfo"
CPU_SYSFS = "/sys/devices/system/cpu"
HSMP_DEVICE = "/dev/hsmp"
# An OS frequency limit below this share of the CPU's own maximum counts as a limit.
MIN_CEILING_PERCENT = 50


def count_cpu_list(text):
    """Number of CPUs in a sysfs list such as "0-31,33"; 0 for an empty list."""
    total = 0
    for part in text.strip().split(","):
        if not part:
            continue
        low, _, high = part.partition("-")
        total += int(high or low) - int(low) + 1
    return total


def count_sockets(cpuinfo_text):
    """Number of distinct physical packages in /proc/cpuinfo, or None if not listed."""
    ids = {
        line.split(":", 1)[1].strip()
        for line in cpuinfo_text.splitlines()
        if line.startswith("physical id")
    }
    return len(ids) or None


def limited_cpus(cpu_dir):
    """(CPUs that report a frequency limit, how many of them have an OS limit under the share).

    scaling_max_freq is the cpufreq policy limit: it moves only for limits set through
    Linux (cpupower, thermal cooling, ACPI _PPC), not for a limit set in firmware.
    """
    checked = limited = 0
    for freq_dir in sorted(glob.glob(os.path.join(cpu_dir, "cpu[0-9]*", "cpufreq"))):
        try:
            values = {}
            for name in ("cpuinfo_max_freq", "scaling_max_freq"):
                with open(os.path.join(freq_dir, name)) as f:
                    values[name] = int(f.read().strip())
        except (OSError, ValueError):
            continue
        checked += 1
        if (
            values["scaling_max_freq"] * 100
            < values["cpuinfo_max_freq"] * MIN_CEILING_PERCENT
        ):
            limited += 1
    return checked, limited


def check_cpu(
    report,
    sockets=None,
    min_cpus=None,
    hsmp=False,
    cpuinfo=CPUINFO,
    cpu_dir=CPU_SYSFS,
    hsmp_device=HSMP_DEVICE,
):
    def fail(label, msg):
        report.fail(f"- CPU {label}: {msg}", msg)

    if sockets is not None:
        try:
            with open(cpuinfo) as f:
                found = count_sockets(f.read())
        except OSError:
            found = None
        if found is None:
            fail("sockets", f"could not read the socket count from {cpuinfo}")
        elif found != sockets:
            fail("sockets", f"found {found} socket(s), expected {sockets}")
        else:
            report.line(f"- CPU sockets: {found}")

    online = None
    try:
        with open(os.path.join(cpu_dir, "online")) as f:
            online_count = count_cpu_list(f.read())
        with open(os.path.join(cpu_dir, "present")) as f:
            present = count_cpu_list(f.read())
    except (OSError, ValueError):
        fail("count", f"could not read the online CPU list under {cpu_dir}")
    else:
        online = online_count
        if online < present:
            fail("count", f"only {online} of {present} CPUs are online")
        elif min_cpus is not None and online < min_cpus:
            fail("count", f"{online} CPUs online, expected at least {min_cpus}")
        else:
            report.line(f"- CPU count: {online} of {present} online")

    checked, limited = limited_cpus(cpu_dir)
    # Name the online count only when it was read, so a failed read is not contradicted here.
    where = (
        f"{checked} of {online} online CPUs"
        if online is not None
        else f"{checked} CPUs"
    )
    if not checked:
        report.line("- CPU frequency: not reported by this system, skipped")
    elif limited:
        fail(
            "frequency",
            f"{limited} of {checked} CPUs have an OS frequency limit under "
            f"{MIN_CEILING_PERCENT}% of their maximum",
        )
    else:
        report.line(f"- CPU frequency: no OS frequency limit on {where}")
    if hsmp:
        if os.path.exists(hsmp_device):
            report.line("- CPU HSMP: device present")
        else:
            fail(
                "HSMP",
                f"{hsmp_device} is missing, so the CPU monitoring tests cannot run",
            )


def check_gpu(report, gfx, image):
    def fail(msg):
        report.fail(f"- GPU: {msg}", msg)

    if not os.path.exists("/dev/kfd"):
        return fail("/dev/kfd is missing, so the GPU is not reachable")
    if not os.path.isdir("/dev/dri"):
        return fail("/dev/dri is missing")
    # In CI the job already runs in the ROCm container, so rocminfo is on PATH.
    # Locally on a host without it, run it in the same image through docker.
    if shutil.which("rocminfo"):
        cmd = ["rocminfo"]
    else:
        cmd = [
            "docker",
            "run",
            "--rm",
            "--device=/dev/kfd",
            "--device=/dev/dri",
            "--group-add",
            "video",
            image,
            "rocminfo",
        ]
    try:
        proc = subprocess.run(
            cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True
        )
    except FileNotFoundError:
        return fail("neither rocminfo nor docker is installed")
    rc = proc.returncode
    if rc == 125:
        return fail(
            "docker could not start the container (daemon down, or the image could not be pulled)"
        )
    if rc in (126, 127):
        return fail(f"rocminfo could not run (exit {rc})")
    if rc != 0:
        return fail(f"rocminfo failed (exit {rc}): a broken ROCm stack or driver")
    if gfx not in proc.stdout:
        return fail(
            f"rocminfo ran but did not report {gfx}: a different ASIC, or the GPU is not visible"
        )
    report.line(f"- GPU: {gfx} visible")


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument(
        "--id", required=True, help="generic id of the host, used in the output"
    )
    p.add_argument("--gfx", help="expected GPU target, e.g. gfx1151")
    p.add_argument(
        "--image", default=DEFAULT_IMAGE, help="container image used to run rocminfo"
    )
    p.add_argument(
        "--bmc", action="store_true", help="also check that the BMC answers over IPMI"
    )
    p.add_argument(
        "--bmc-only",
        action="store_true",
        help="check only the BMC (it needs the host, not the ROCm container)",
    )
    p.add_argument(
        "--cpu-only",
        action="store_true",
        help="check only the CPU: sockets, online CPUs, OS frequency limit (and HSMP)",
    )
    p.add_argument("--cpu-sockets", type=int, help="expected number of CPU sockets")
    p.add_argument(
        "--min-cpus", type=int, help="expected minimum number of online CPUs"
    )
    p.add_argument(
        "--hsmp",
        action="store_true",
        help="with --cpu-only, also require the HSMP device (/dev/hsmp)",
    )
    args = p.parse_args()
    if args.bmc_only and args.cpu_only:
        p.error("--bmc-only and --cpu-only cannot be combined")
    if not (args.bmc_only or args.cpu_only) and not args.gfx:
        p.error("--gfx is required unless --bmc-only or --cpu-only is given")
    if not args.cpu_only and (
        args.hsmp or args.cpu_sockets is not None or args.min_cpus is not None
    ):
        p.error("--hsmp, --cpu-sockets and --min-cpus need --cpu-only")

    report = Report()
    report.line(f"### {args.id}")
    host_ok = check_host(report)
    # A run reports every layer, but not on the wrong host: its values would
    # be attributed to another machine.
    if host_ok and args.bmc_only:
        check_bmc(report)
    elif host_ok and args.cpu_only:
        check_cpu(report, args.cpu_sockets, args.min_cpus, args.hsmp)
    elif host_ok:
        check_bios(report)
        check_driver(report)
        if args.bmc:
            check_bmc(report)
        check_gpu(report, args.gfx, args.image)
    return 1 if report.failed else 0


if __name__ == "__main__":
    sys.exit(main())
