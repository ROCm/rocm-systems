#!/usr/bin/env python3
# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""
run_amdsmi_build.py - Local runner for the AMDSMI build and install workflow.

This script mirrors the build and install steps from
.github/workflows/amdsmi-build.yml so that you can reproduce builds and
installs directly on a local machine
(or inside a Docker container) without GitHub Actions.  Every command is logged to
--log-dir, failures surface immediately with the path to the log file, and test
results are written to --test-results-dir with well-known filenames for CI upload.

Prerequisites
=============
* Python 3.7+
* CMake >= 3.20
* gcc/g++, plus clang (installed when CMake would find no amdclang++/clang++)
* Root / sudo privileges (package install touches /opt/rocm)
* For Debian/Ubuntu: apt
* For RHEL/AlmaLinux/Fedora: dnf
* For SLES: zypper

Quick Start (Local)
===================
Clone the repo, cd into it, and run the script.  It will auto-detect the project
root, package manager, and CPU count.

    sudo python3 projects/amdsmi/tests/amdsmi_build/run_amdsmi_build.py

Per-OS Examples
===============

Ubuntu 20.04 / 22.04 / 24.04 (Debian-based, apt)
--------------------------------------------------
    sudo python3 run_amdsmi_build.py \
        --package-manager apt \
        --os-label Ubuntu22

Debian 12 / 13 (apt)
------------------------------------
    sudo python3 run_amdsmi_build.py \
        --package-manager apt \
        --os-label Debian13

RHEL 8 / 9 (dnf)
-----------------
    sudo python3 run_amdsmi_build.py \
        --package-manager dnf \
        --package-format rpm \
        --os-label RHEL9

RHEL 10 / AlmaLinux 8 (dnf - needs QA_RPATHS)
----------------------------------------------
    sudo python3 run_amdsmi_build.py \
        --package-manager dnf \
        --package-format rpm \
        --qa-rpaths \
        --os-label RHEL10

SLES (zypper)
-------------
    sudo python3 run_amdsmi_build.py \
        --package-manager zypper \
        --package-format rpm \
        --os-label SLES

AzureLinux 3 (dnf - skip setuptools upgrade, install more_itertools)
--------------------------------------------------------------------
    sudo python3 run_amdsmi_build.py \
        --package-manager dnf \
        --package-format rpm \
        --skip-setuptools-upgrade \
        --install-more-itertools \
        --os-label AzureLinux3

Skipping Stages
===============
Use --skip-build or --skip-install to skip
individual stages.  For example, to re-run only the tests against an existing
build directory:

    sudo python3 run_amdsmi_build.py --skip-build

Verification
============
--verify-mode picks how the install is verified. The checks that need no driver always run:
the library's dependencies, `amd-smi --help` and the module import. "full" adds `amd-smi
version` and amdsmi_init(), which need the amdgpu driver; "no-gpu" stops before them; "auto"
(default) is full when an AMD GPU is on the PCI bus and not bound to another driver (such as
vfio-pci), otherwise no-gpu. Without the driver,
`amd-smi --help` exits with code 206 ("Drivers not loaded"), which no-gpu accepts; the CLI uses
the same code when the library fails to initialize, so 206 does not tell the two apart. CI passes
"full" so a runner that loses its GPU fails instead of passing as no-gpu.

Output
======
* Logs:         --log-dir   (default: logs/amdsmi/)
* Test results: --test-results-dir (default: /tmp/test-results-<os-label>/)

Run with --help for the full list of options.
"""


# ---------------------------------------------------------------------------
# Bootstrap: ensure Python 3.7+ (required for dataclasses & type annotations).
# On SLES the default python3 may be 3.6; this block auto-installs a newer
# interpreter via zypper and re-execs.  The code below intentionally avoids
# any 3.7+ syntax so it can run on Python 3.6.
# ---------------------------------------------------------------------------
def _bootstrap_python():
    import os
    import shutil
    import subprocess
    import sys

    if sys.version_info >= (3, 7):
        return

    pkg_mgr = None
    install_cmd = None
    pkg_candidates = None
    if shutil.which("zypper"):
        pkg_mgr = "zypper"
        install_cmd = ["zypper", "--non-interactive", "install"]
        pkg_candidates = [
            ["python311", "python311-pip"],
            ["python310", "python310-pip"],
            ["python39", "python39-pip"],
            ["python38", "python38-pip"],
        ]
    elif shutil.which("dnf"):
        pkg_mgr = "dnf"
        install_cmd = ["dnf", "install", "-y"]
        pkg_candidates = [
            ["python3.11", "python3.11-pip"],
            ["python3.9", "python3.9-pip"],
            ["python39", "python39-pip"],
            ["python3", "python3-pip"],
        ]
    elif shutil.which("apt"):
        pkg_mgr = "apt"
        install_cmd = ["apt-get", "install", "-y", "--no-install-recommends"]
        pkg_candidates = [
            ["python3.11", "python3-pip"],
            ["python3.10", "python3-pip"],
            ["python3.9", "python3-pip"],
            ["python3", "python3-pip"],
        ]
    else:
        sys.exit(
            "ERROR: Python 3.7+ is required (have %d.%d). "
            "Install a newer interpreter or use a newer base image."
            % (sys.version_info[0], sys.version_info[1])
        )
    print(
        "Python %d.%d is too old - upgrading via %s..."
        % (sys.version_info[0], sys.version_info[1], pkg_mgr)
    )
    if pkg_mgr == "apt":
        try:
            # Keep stdout quiet but let stderr surface install diagnostics.
            subprocess.check_call(["apt-get", "update"], stdout=subprocess.DEVNULL)
        except subprocess.CalledProcessError:
            pass
    for pkgs in pkg_candidates:
        try:
            # Surface stderr so an operator can see *why* every candidate
            # failed if we fall through the loop with no interpreter installed.
            subprocess.check_call(install_cmd + pkgs, stdout=subprocess.DEVNULL)
            break
        except subprocess.CalledProcessError:
            continue
    new_py = None
    for name in ["python3.11", "python3.10", "python3.9", "python3.8"]:
        p = shutil.which(name)
        if p:
            new_py = p
            break
    if new_py is None:
        sys.exit("ERROR: could not find a Python 3.7+ interpreter after install")
    try:
        subprocess.check_call(
            ["alternatives", "--set", "python3", new_py], stdout=subprocess.DEVNULL
        )
    except (subprocess.CalledProcessError, FileNotFoundError, OSError):
        link = "/usr/bin/python3"
        if os.path.exists(link) or os.path.islink(link):
            os.unlink(link)
        os.symlink(new_py, link)
    print("Re-executing under %s ..." % new_py)
    os.execvp(new_py, [new_py] + sys.argv)


_bootstrap_python()
# ---------------------------------------------------------------------------

import argparse
import datetime as _dt
import json
import os
import shutil
import subprocess
import sys
import sysconfig
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, List, NoReturn, Optional, Pattern, Tuple

DEFAULT_LOG_DIR = Path("logs") / "amdsmi"


class CommandError(RuntimeError):
    def __init__(self, name: str, cmd: List[str], code: int, log_path: Path):
        super().__init__(f"{name} failed with exit code {code}; see {log_path}")
        self.name = name
        self.cmd = cmd
        self.code = code
        self.log_path = log_path


def _timestamp() -> str:
    return _dt.datetime.now(_dt.timezone.utc).strftime("%Y%m%d-%H%M%S")


# Exit code reported when a command could not be started at all (the shell uses 127 for this).
COMMAND_NOT_STARTED_EXIT = 127


def run_command(
    cmd: Iterable[str],
    *,
    name: str,
    cwd: Optional[Path] = None,
    env: Optional[dict] = None,
    retries: int = 1,
    log_dir: Path = DEFAULT_LOG_DIR,
    result_file: Optional[Path] = None,
) -> Path:
    """Run a command, streaming output to stdout and a log file.

    If *result_file* is given the full output is also written there (using a
    well-known filename that the CI workflow can display later).
    """
    log_dir.mkdir(parents=True, exist_ok=True)
    log_path = log_dir / f"{_timestamp()}-{name}.log"
    cmd_list = [str(part) for part in cmd]
    attempt = 0

    while attempt < retries:
        attempt += 1
        prefix = f"[{name}] attempt {attempt}/{retries}"
        print(f"{prefix}: {' '.join(cmd_list)}")

        outputs = [log_path]
        if result_file is not None:
            result_file.parent.mkdir(parents=True, exist_ok=True)
            outputs.append(result_file)

        handles = [p.open("a", encoding="utf-8") for p in outputs]
        try:
            for fh in handles:
                fh.write(f"{prefix}\n")
            try:
                proc = subprocess.Popen(
                    cmd_list,
                    cwd=str(cwd) if cwd else None,
                    env=env,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    text=True,
                    bufsize=1,
                )
            except OSError as exc:
                # The command could not be started (for example, not installed): the shell's
                # exit code for that, so it reads like any failed command.
                message = f"could not run {cmd_list[0]}: {exc}\n"
                sys.stdout.write(message)
                for fh in handles:
                    fh.write(message)
                raise CommandError(name, cmd_list, COMMAND_NOT_STARTED_EXIT, log_path) from exc
            # proc.stdout is guaranteed non-None because stdout=PIPE above.
            for line in proc.stdout:
                sys.stdout.write(line)
                for fh in handles:
                    fh.write(line)
            code = proc.wait()
        finally:
            for fh in handles:
                fh.close()

        if code == 0:
            return log_path

        if attempt >= retries:
            raise CommandError(name, cmd_list, code, log_path)

        print(f"{prefix} failed with exit code {code}; retrying...")

    return log_path


def tail_log(log_path: Path, max_lines: int = 40) -> str:
    """Return the last max_lines from a log file for quick context."""
    try:
        with log_path.open("r", encoding="utf-8", errors="replace") as fh:
            tail = deque(fh, maxlen=max_lines)
        return "".join(tail)
    except OSError as exc:
        return f"(could not read log {log_path}: {exc})"


def read_log(log_path: Path) -> str:
    """Return the full contents of a log file."""
    try:
        return log_path.read_text(encoding="utf-8", errors="replace")
    except OSError as exc:
        return f"(could not read log {log_path}: {exc})"


def report_and_raise(stage: str, err: CommandError) -> None:
    print(f"\nAMDSMI failed to {stage}: step '{err.name}' exited with {err.code}")
    print(f"Log: {err.log_path}")
    print("Log tail (last ~40 lines):")
    print("----------------------------------------")
    print(tail_log(err.log_path))
    print("----------------------------------------\n")
    raise err


def find_project_dir(explicit: Optional[Path]) -> Path:
    if explicit:
        return explicit.resolve()

    def _repo_root(start: Path) -> Path:
        for ancestor in [start] + list(start.parents):
            if (ancestor / ".git").exists():
                return ancestor
        return start.parents[1]

    repo_root = _repo_root(Path(__file__).resolve())
    primary = repo_root / "projects" / "amdsmi" / "CMakeLists.txt"
    if primary.exists():
        return primary.parent

    for candidate in repo_root.rglob("CMakeLists.txt"):
        return candidate.parent

    raise FileNotFoundError(f"Could not find CMakeLists.txt under {repo_root}")


def detect_package_manager(explicit: Optional[str]) -> str:
    if explicit:
        return explicit
    for candidate in ("apt", "dnf", "zypper"):
        if shutil.which(candidate):
            return candidate
    raise RuntimeError("Could not detect a package manager (apt, dnf, zypper)")


def detect_package_format(pkg_manager: str, explicit: Optional[str]) -> str:
    if explicit:
        return explicit
    if pkg_manager == "apt":
        return "deb"
    if pkg_manager in ("dnf", "zypper"):
        return "rpm"
    raise ValueError(f"Unsupported package manager {pkg_manager}")


def detect_os_profile(os_release: Optional[Path] = None) -> dict:
    """Parse /etc/os-release and return a dict of derived runner settings.

    Returned keys:
      os_label, package_manager, package_format, qa_rpaths,
      skip_setuptools_upgrade, install_more_itertools
    Returns an empty dict if /etc/os-release is missing/unrecognized.

    *os_release* may be overridden in tests.
    """
    osr = os_release if os_release is not None else Path("/etc/os-release")
    if not osr.exists():
        return {}
    fields = {}
    for line in osr.read_text(encoding="utf-8", errors="replace").splitlines():
        if "=" not in line:
            continue
        k, v = line.split("=", 1)
        fields[k.strip()] = v.strip().strip('"').strip("'")

    os_id = fields.get("ID", "").lower()
    id_like = fields.get("ID_LIKE", "").lower()
    version_id = fields.get("VERSION_ID", "")
    major = version_id.split(".", 1)[0] if version_id else ""

    profile = {
        "qa_rpaths": False,
        "skip_setuptools_upgrade": False,
        "install_more_itertools": False,
    }

    # Debian/Ubuntu family --------------------------------------------------
    if os_id == "ubuntu":
        profile["package_manager"] = "apt"
        profile["package_format"] = "deb"
        profile["os_label"] = f"Ubuntu{major}" if major else "Ubuntu"
    elif os_id == "debian":
        profile["package_manager"] = "apt"
        profile["package_format"] = "deb"
        profile["os_label"] = f"Debian{major}" if major else "Debian"
    # RHEL family -----------------------------------------------------------
    elif os_id in ("rhel", "redhat", "redhatenterpriseserver"):
        profile["package_manager"] = "dnf"
        profile["package_format"] = "rpm"
        profile["os_label"] = f"RHEL{major}" if major else "RHEL"
        if major in ("10",):
            profile["qa_rpaths"] = True
    elif os_id == "almalinux":
        profile["package_manager"] = "dnf"
        profile["package_format"] = "rpm"
        profile["os_label"] = f"AlmaLinux{major}" if major else "AlmaLinux"
        if major == "8":
            profile["qa_rpaths"] = True
    elif os_id in ("rocky", "centos"):
        profile["package_manager"] = "dnf"
        profile["package_format"] = "rpm"
        label_prefix = os_id.capitalize()
        profile["os_label"] = f"{label_prefix}{major}" if major else label_prefix
    elif os_id in ("mariner", "azurelinux"):
        profile["package_manager"] = "dnf"
        profile["package_format"] = "rpm"
        prefix = "AzureLinux" if os_id == "azurelinux" else "Mariner"
        profile["os_label"] = f"{prefix}{major}" if major else prefix
        profile["skip_setuptools_upgrade"] = True
        profile["install_more_itertools"] = True
    # SUSE family -----------------------------------------------------------
    elif os_id in ("sles", "sled", "opensuse-leap", "opensuse-tumbleweed") or "suse" in id_like:
        profile["package_manager"] = "zypper"
        profile["package_format"] = "rpm"
        profile["os_label"] = "SLES" if os_id.startswith("sles") else os_id

    return profile


def package_glob(package_format: str) -> str:
    if package_format == "deb":
        return "amd-smi-lib*99999-local_amd64.deb"
    return "amd-smi-lib-*99999-local*.rpm"


# ---------------------------------------------------------------------------
# Pre-build helpers
# ---------------------------------------------------------------------------


def build_prereqs_present() -> bool:
    """True if every tool the build needs is already on the image.

    cmake/make/gcc alone are not enough: a missing pkg-config, git, libdrm
    header or rpmbuild only surfaces much later, at cmake configure, at
    FetchContent's clone, or inside `make package`. The Clang compiler is
    checked separately by install_clang().
    """
    if not all(shutil.which(t) for t in ("cmake", "make", "pkg-config", "git", "rpmbuild")):
        return False
    if not (shutil.which("gcc") or shutil.which("cc")):
        return False
    return (
        subprocess.call(
            ["pkg-config", "--exists", "libdrm"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        == 0
    )


def install_build_prereqs(cfg: "RunnerConfig") -> None:
    """Install the build toolchain when the image does not already carry it.

    Several ROCm base images (notably rhel-9.x-bld, rhel-10.x-bld) do not
    ship cmake on PATH, and the official Debian images ship none of it.
    """
    if build_prereqs_present():
        return

    print("Installing build prerequisites...")
    if cfg.package_manager == "apt":
        run_command(
            ["apt-get", "update"],
            name="apt-update-prereqs",
            retries=cfg.retries,
            log_dir=cfg.log_dir,
        )
        run_command(
            [
                "apt-get",
                "install",
                "-y",
                "--no-install-recommends",
                "cmake",
                "build-essential",
                "git",
                "pkg-config",
                # libdrm: pkg_check_modules in CMakeLists.txt. rpm: cpack runs
                # its RPM generator even on a deb distro. ca-certificates:
                # FetchContent clones esmi_ib_library over https. libgtest-dev:
                # without it the tests link a FetchContent-built libgtest.so
                # that the tests package does not ship.
                "libdrm-dev",
                "rpm",
                "ca-certificates",
                "libgtest-dev",
            ],
            name="apt-install-prereqs",
            retries=cfg.retries,
            log_dir=cfg.log_dir,
        )
    elif cfg.package_manager == "dnf":
        # gcc-c++ + make are provided via "Development Tools" group; install the
        # individual packages explicitly so this works on minimal images too.
        run_command(
            [
                "dnf",
                "install",
                "-y",
                "--setopt=skip_if_unavailable=True",
                "cmake",
                "gcc",
                "gcc-c++",
                "make",
                "git",
            ],
            name="dnf-install-prereqs",
            retries=cfg.retries,
            log_dir=cfg.log_dir,
        )
    elif cfg.package_manager == "zypper":
        run_command(
            ["zypper", "--non-interactive", "install", "cmake", "gcc", "gcc-c++", "make", "git"],
            name="zypper-install-prereqs",
            retries=cfg.retries,
            log_dir=cfg.log_dir,
        )


def _compiler_runs(path: Optional[str]) -> bool:
    """True if *path* is set and answers `--version`, as CMake checks it."""
    if not path:
        return False
    try:
        return (
            subprocess.call(
                [path, "--version"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL
            )
            == 0
        )
    except OSError:
        return False


def _hipconfig_rocm_path() -> str:
    """ROCm path from `hipconfig --path`, as CMakeLists.txt finds it; "" if none.

    Like CMake, ignore a path that is not a directory (a stale HIP_PATH).
    """
    hipconfig = shutil.which("hipconfig")
    if not hipconfig:
        return ""
    try:
        path = subprocess.run(
            [hipconfig, "--path"],
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            universal_newlines=True,
        ).stdout.rstrip()
    except OSError:
        return ""
    return path if os.path.isdir(path) else ""


def clang_toolchain_present() -> bool:
    """True if the compiler search in CMakeLists.txt finds a working pair.

    Mirrors that search: non-empty CC/CXX skip it; with hipconfig only the
    ROCm LLVM directories are searched (amdclang, then clang); otherwise
    clang and clang++ must both be on PATH. A name on PATH is not enough:
    ROCm base images carry ccache links such as /usr/local/bin/amdclang++
    -> ccache with no compiler behind them.
    """
    if os.environ.get("CC") or os.environ.get("CXX"):
        return True
    search_path = None
    pairs = [("clang++", "clang")]
    rocm_path = _hipconfig_rocm_path()
    if rocm_path:
        search_path = os.pathsep.join(
            os.path.join(rocm_path, sub, "bin") for sub in ("lib/llvm", "llvm")
        )
        pairs.insert(0, ("amdclang++", "amdclang"))
    return any(
        all(_compiler_runs(shutil.which(name, path=search_path)) for name in pair) for pair in pairs
    )


def install_clang(cfg: "RunnerConfig") -> None:
    """Install the distro clang when CMake would find no Clang compiler.

    CMakeLists.txt auto-selects amdclang++ or clang++, never GCC, so an
    image that only has GCC needs clang before configure.
    """
    if clang_toolchain_present():
        return
    rocm_path = _hipconfig_rocm_path()
    if rocm_path:
        # CMake then searches only ROCm's LLVM, so a distro clang would go unused.
        print(f"No working amdclang++/clang++ under {rocm_path}; install ROCm's LLVM component")
        return

    print("Installing clang (CMake would find no working amdclang++ or clang++)...")
    if cfg.package_manager == "apt":
        if cfg.refresh_apt:
            run_command(
                ["apt-get", "update"],
                name="apt-update-clang",
                retries=cfg.retries,
                log_dir=cfg.log_dir,
            )
        run_command(
            ["apt-get", "install", "-y", "--no-install-recommends", "clang"],
            name="apt-install-clang",
            retries=cfg.retries,
            log_dir=cfg.log_dir,
        )
    elif cfg.package_manager == "dnf":
        cmd = dnf_install_command() + ["clang"]
        run_command(cmd, name=f"{cmd[0]}-install-clang", retries=cfg.retries, log_dir=cfg.log_dir)
    elif cfg.package_manager == "zypper":
        run_command(
            ["zypper", "--non-interactive", "install", "clang"],
            name="zypper-install-clang",
            retries=cfg.retries,
            log_dir=cfg.log_dir,
        )


def dnf_install_command() -> List[str]:
    """Return the dnf (or AzureLinux 3 tdnf) install command prefix."""
    # AzureLinux 3 ships tdnf; prefer it when present, fall back to dnf.
    if not shutil.which("tdnf"):
        return ["dnf", "install", "-y", "--setopt=skip_if_unavailable=True"]
    # AzureLinux 3 CI containers ship a tdnfrepogpgcheck plugin that
    # rejects all repo metadata when the Azure Linux GPG keys are
    # missing/expired, which disables every repo before install can run.
    # --noplugins skips that check; --nogpgcheck covers package-level
    # signing if that also trips.
    return [
        "tdnf",
        "install",
        "-y",
        "--setopt=skip_if_unavailable=True",
        "--noplugins",
        "--nogpgcheck",
    ]


def install_netlink_deps(cfg: "RunnerConfig") -> None:
    """Install libnl-3 / libmnl development headers used by amdsmi's CMake.

    CMakeLists.txt requires libnl-3.0 and libmnl via pkg_check_modules. Most
    base container images do not ship these, so install them here. No-op if
    pkg-config can already locate both modules.
    """
    pkg_config = shutil.which("pkg-config")
    if pkg_config:
        try:
            subprocess.check_call(
                [pkg_config, "--exists", "libnl-3.0", "libmnl"],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            return
        except subprocess.CalledProcessError:
            pass

    print("Installing netlink development headers (libnl-3, libmnl)...")
    if cfg.package_manager == "apt":
        if cfg.refresh_apt:
            run_command(
                ["apt-get", "update"],
                name="apt-update-netlink",
                retries=cfg.retries,
                log_dir=cfg.log_dir,
            )
        run_command(
            [
                "apt-get",
                "install",
                "-y",
                "--no-install-recommends",
                "libnl-3-dev",
                "libnl-genl-3-dev",
                "libmnl-dev",
            ],
            name="apt-install-netlink",
            retries=cfg.retries,
            log_dir=cfg.log_dir,
        )
    elif cfg.package_manager == "dnf":
        cmd = dnf_install_command() + ["libnl3-devel", "libmnl-devel"]
        run_command(cmd, name=f"{cmd[0]}-install-netlink", retries=cfg.retries, log_dir=cfg.log_dir)
    elif cfg.package_manager == "zypper":
        run_command(
            ["zypper", "--non-interactive", "install", "libnl3-devel", "libmnl-devel"],
            name="zypper-install-netlink",
            retries=cfg.retries,
            log_dir=cfg.log_dir,
        )


def clean_stale_artifacts(log_dir: Path) -> None:
    """Remove SWIG-based .so baked into Docker images.

    The package now uses ctypes; the stale extension references symbols removed
    from libamd_smi.so and causes 'undefined symbol' errors on import.
    """
    stale = Path("/opt/rocm/share/amd_smi/amdsmi/libamd_smi_python.so")
    if stale.exists():
        stale.unlink()
        print(f"Removed stale artifact: {stale}")
    # Refresh linker cache
    if shutil.which("ldconfig"):
        try:
            run_command(["ldconfig"], name="ldconfig", log_dir=log_dir)
        except CommandError:
            print("Warning: ldconfig failed (non-fatal)")


def install_more_itertools(log_dir: Path, retries: int) -> None:
    """AzureLinux3 needs more_itertools installed separately."""
    run_command(
        ["python3", "-m", "pip", "install", "more_itertools"],
        name="pip-more-itertools",
        retries=retries,
        log_dir=log_dir,
    )


def is_externally_managed() -> bool:
    """True if the system Python is PEP 668 externally-managed.

    Debian 12+ and Ubuntu 24.04+ ship an EXTERNALLY-MANAGED marker; pip then
    refuses to install into the system interpreter, so setuptools/wheel and
    cmake have to come from distro packages instead of pip.
    """
    return (Path(sysconfig.get_path("stdlib")) / "EXTERNALLY-MANAGED").exists()


def setuptools_major() -> int:
    """Major version of the setuptools python3 imports, or 0 if it has none."""
    result = subprocess.run(
        ["python3", "-c", "import setuptools; print(setuptools.__version__)"],
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        text=True,
    )
    try:
        return int(result.stdout.split(".")[0])
    except ValueError:
        return 0


def upgrade_setuptools(cfg: "RunnerConfig") -> None:
    # On PEP 668 systems the pip upgrade is refused outright, and the distro
    # may preinstall neither pip nor setuptools (Debian 12/13), which the
    # wheel build needs for `pip wheel` and setuptools.build_meta. Use apt.
    if is_externally_managed() and cfg.package_manager == "apt":
        print("System Python is externally managed; installing setuptools/wheel via apt")
        if cfg.refresh_apt:
            run_command(
                ["apt-get", "update"],
                name="apt-update-setuptools",
                retries=cfg.retries,
                log_dir=cfg.log_dir,
            )
        run_command(
            [
                "apt-get",
                "install",
                "-y",
                "--no-install-recommends",
                "python3-pip",
                "python3-setuptools",
                "python3-wheel",
            ],
            name="apt-install-setuptools",
            retries=cfg.retries,
            log_dir=cfg.log_dir,
        )
        return

    if cfg.package_manager == "zypper":
        # SLES images can ship a python3 newer than libexpat1, which breaks
        # pyexpat (undefined XML_GetCurrentByteIndex64) and with it every pip call.
        run_command(
            ["zypper", "--non-interactive", "update", "libexpat1"],
            name="zypper-update-libexpat",
            retries=cfg.retries,
            log_dir=cfg.log_dir,
        )

    run_command(
        ["python3", "-m", "pip", "install", "--upgrade", "pip", "setuptools", "wheel"],
        name="pip-upgrade",
        retries=cfg.retries,
        log_dir=cfg.log_dir,
    )


def repair_cmake(log_dir: Path) -> None:
    """Re-install the cmake pip package if the wrapper script is broken.

    On SLES the system cmake is a pip-installed Python wrapper.  Upgrading
    pip/setuptools can break it (``ModuleNotFoundError: No module named
    'cmake'``).  This function detects the breakage and force-reinstalls
    the cmake package so the wrapper works again.
    """
    if is_externally_managed():
        # pip cannot install into this interpreter; install_build_prereqs
        # provides cmake from the distro packages instead.
        return
    try:
        subprocess.run(
            ["cmake", "--version"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True
        )
    except (subprocess.CalledProcessError, FileNotFoundError):
        print("cmake is broken or missing — reinstalling via pip...")
        run_command(
            ["python3", "-m", "pip", "install", "--force-reinstall", "cmake"],
            name="pip-repair-cmake",
            retries=1,
            log_dir=log_dir,
        )


def _mark_safe_git_dir(path: Path) -> None:
    """Register *path* as a safe git directory so cmake's `git rev-parse`
    succeeds inside containers with bind-mounted repos. Without this, the
    package version string ends up as e.g. ``26.4.0+unknown``.
    """
    git_bin = shutil.which("git")
    if not git_bin or not path.exists():
        return
    subprocess.run(
        [git_bin, "config", "--global", "--add", "safe.directory", str(path)],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )


def check_hardening_flags(build_dir: Path, log_dir: Path) -> None:
    """Fail when -fstack-protector-all is missing from amd_smi.cc's compile line.

    help_package.cmake once exported each hardening flag with its own
    set(... PARENT_SCOPE), so GCC builds kept only the last flag, and they
    still built and passed every test.
    """
    database = build_dir / "compile_commands.json"
    try:
        entries = json.loads(database.read_text(encoding="utf-8"))
        problem = "no entry for src/amd_smi/amd_smi.cc"
    except (OSError, ValueError) as exc:
        entries = []
        problem = f"cannot read {database}: {exc}"
    command = next(
        (
            e.get("command") or " ".join(e.get("arguments", []))
            for e in entries
            if str(e.get("file", "")).endswith("src/amd_smi/amd_smi.cc")
        ),
        None,
    )
    if command is not None:
        problem = "" if "-fstack-protector-all" in command.split() else "no -fstack-protector-all"
    log_dir.mkdir(parents=True, exist_ok=True)
    log_path = log_dir / "check-hardening-flags.log"
    log_path.write_text(f"{problem or 'OK'}\namd_smi.cc: {command}\n", encoding="utf-8")
    if problem:
        raise CommandError("check-hardening-flags", ["check_hardening_flags"], 1, log_path)


def build_amdsmi(cfg: "RunnerConfig") -> None:
    if cfg.build_dir.exists():
        shutil.rmtree(cfg.build_dir)
    cfg.build_dir.mkdir(parents=True, exist_ok=True)

    # Avoid cmake producing "+unknown" version hashes when the repo is
    # bind-mounted into a container with a different uid.
    _mark_safe_git_dir(cfg.project_dir)
    esmi_repo = cfg.project_dir / "esmi_ib_library"
    if esmi_repo.exists():
        _mark_safe_git_dir(esmi_repo)

    env = os.environ.copy()
    env.setdefault("DEBIAN_FRONTEND", "noninteractive")
    env.setdefault("DEBCONF_NONINTERACTIVE_SEEN", "true")

    # RHEL10 / AlmaLinux8 need QA_RPATHS to ignore empty RPATHs
    if cfg.qa_rpaths:
        env["QA_RPATHS"] = str(0x0010 | 0x0002)
        print(f"QA_RPATHS set to {env['QA_RPATHS']}")

    cmake_args = ["cmake", str(cfg.project_dir), "-DBUILD_TESTS=ON", "-DENABLE_ESMI_LIB=ON"]
    run_command(
        cmake_args,
        name="cmake-configure",
        cwd=cfg.build_dir,
        retries=cfg.retries,
        env=env,
        log_dir=cfg.log_dir,
    )

    check_hardening_flags(cfg.build_dir, cfg.log_dir)

    run_command(
        ["make", "-j", str(cfg.jobs)],
        name="make",
        cwd=cfg.build_dir,
        retries=cfg.retries,
        env=env,
        log_dir=cfg.log_dir,
    )

    wheel_dir = cfg.build_dir / "py-interface" / "python_package"
    # Clean stale wheel artifacts before building
    for pattern in ("*.whl", "*.egg-info"):
        for stale_path in wheel_dir.glob(pattern):
            if stale_path.is_dir():
                shutil.rmtree(stale_path)
            else:
                stale_path.unlink()
    for subdir_name in ("dist", "build"):
        subdir = wheel_dir / subdir_name
        if subdir.exists():
            shutil.rmtree(subdir)

    # pyproject.toml needs setuptools >= 77 (none runs on Python 3.8). Build in
    # isolation only when python3's copy is older: isolation breaks on images
    # whose site-packages hold legacy namespace .pth files (RHEL 10).
    if sys.version_info < (3, 9):
        print("Skipping the Python wheel: building it needs Python 3.9 or later")
    else:
        wheel_cmd = ["python3", "-m", "pip", "wheel", "--no-deps", "-w", ".", "."]
        if setuptools_major() >= 77:
            wheel_cmd.insert(5, "--no-build-isolation")
        run_command(
            wheel_cmd,
            name="python-wheel",
            cwd=wheel_dir,
            retries=cfg.retries,
            env=env,
            log_dir=cfg.log_dir,
        )

    run_command(
        ["make", "package"],
        name="make-package",
        cwd=cfg.build_dir,
        retries=cfg.retries,
        env=env,
        log_dir=cfg.log_dir,
    )


def locate_package(build_dir: Path, package_format: str) -> Path:
    matches = sorted(build_dir.glob(package_glob(package_format)))
    if not matches:
        raise FileNotFoundError(f"No {package_format} artifact found in {build_dir}")

    def _is_tests_package(p: Path) -> bool:
        return "tests" in p.name

    # Prefer the main package over the tests package if both exist.
    main_pkgs = [p for p in matches if not _is_tests_package(p)]
    if main_pkgs:
        return max(main_pkgs, key=lambda p: p.stat().st_mtime)
    return max(matches, key=lambda p: p.stat().st_mtime)


AMD_VENDOR_ID = 0x1002
# sysfs "class" is the 24-bit code 0xBBSSPP (base class, subclass, interface).
PCI_BASE_CLASS_SHIFT = 16
# PCI base classes of a GPU: display controller and processing accelerator. The same rule
# the CLI uses to find GPU hardware (DRIVER_DEVICES in amdsmi_cli/amdsmi_helpers.py).
GPU_PCI_BASE_CLASSES = (0x03, 0x12)


def host_has_amd_gpu(pci_dir: Optional[Path] = None) -> bool:
    """True when an AMD GPU is on the PCI bus and no other driver owns it.

    A GPU bound to another driver, such as vfio-pci for a VM, is not usable here, so it does
    not count. The driver does not have to be loaded: a host with a GPU and no driver is
    exactly the case the full verification has to catch.
    """
    pci_dir = pci_dir or Path("/sys/bus/pci/devices")
    try:
        devices = sorted(pci_dir.iterdir())
    except OSError:
        return False
    for dev in devices:
        try:
            vendor = int((dev / "vendor").read_text(encoding="ascii").strip(), 16)
            class_code = int((dev / "class").read_text(encoding="ascii").strip(), 16)
            base_class = class_code >> PCI_BASE_CLASS_SHIFT
            driver = Path(os.readlink(dev / "driver")).name if (dev / "driver").is_symlink() else ""
        except (OSError, ValueError):
            continue
        if vendor == AMD_VENDOR_ID and base_class in GPU_PCI_BASE_CLASSES:
            if driver in ("", "amdgpu"):
                return True
    return False


def resolve_verify_mode(mode: str) -> str:
    """Turn --verify-mode into "full" or "no-gpu". "auto" looks for an AMD GPU."""
    if mode != "auto":
        return mode
    return "full" if host_has_amd_gpu() else "no-gpu"


def _fail_stage(
    name: str, cmd: List[str], message: str, log_dir: Path, log_path: Optional[Path] = None
) -> NoReturn:
    """Raise a CommandError for a check that is not a command, with a log of why.

    Pass the log of the command whose output failed the check, so the reason and that output
    stay in one file even if the clock ticks between the two.
    """
    log_dir.mkdir(parents=True, exist_ok=True)
    if log_path is None:
        log_path = log_dir / f"{_timestamp()}-{name}.log"
    with log_path.open("a", encoding="utf-8") as fh:
        fh.write(message + "\n")
    raise CommandError(name, cmd, 1, log_path)


def verify_library_deps(cfg: "RunnerConfig", rocm_binary: Path) -> None:
    """Fail if libamd_smi.so is missing or has a dependency the loader cannot find."""
    # CMAKE_INSTALL_LIBDIR is lib on Debian and lib64 on RPM distros.
    root = rocm_binary.parent.parent
    lib_dirs = [root / "lib", root / "lib64"]
    for lib_dir in lib_dirs:
        libs = sorted(lib_dir.glob("libamd_smi.so*"))
        if libs:
            lib = lib_dir / "libamd_smi.so"
            cmd = ["ldd", str(lib if lib.exists() else libs[0])]
            break
    else:
        _fail_stage(
            "verify-lib-deps",
            ["ldd", str(root / "lib" / "libamd_smi.so")],
            "no libamd_smi.so under " + " or ".join(str(d) for d in lib_dirs),
            cfg.log_dir,
        )
    log_path = run_command(cmd, name="verify-lib-deps", retries=1, log_dir=cfg.log_dir)
    missing = [ln.strip() for ln in read_log(log_path).splitlines() if "not found" in ln]
    if missing:
        _fail_stage(
            "verify-lib-deps",
            cmd,
            "missing dependencies:\n" + "\n".join(missing),
            cfg.log_dir,
            log_path,
        )


# amd-smi exits with this code when no amdgpu driver is loaded: it initializes at import, before
# --help is parsed, and prints "Drivers not loaded".
DRIVERS_NOT_LOADED_EXIT = 206


def verify_install(cfg: "RunnerConfig", rocm_binary: Path, mode: str) -> str:
    """Verify the installed package in *mode* ('full' or 'no-gpu'). Returns the mode.

    The checks that need no driver always run: the library's dependencies, `amd-smi --help` and
    the module import. 'full' adds `amd-smi version` and amdsmi_init(), which need the driver.
    """
    # The module is installed into one interpreter's site-packages, so import it under THAT
    # interpreter, not a bare /usr/bin/python3: this harness repoints /usr/bin/python3 via
    # `alternatives` when it bootstraps a newer python on an old base image (e.g. el8's 3.6), so
    # /usr/bin/python3 may be a different minor than the one the module landed under. Derive the
    # interpreter from the installed CLI's shebang, as a real user's `amd-smi` resolves it, and
    # fall back to /usr/bin/python3 (then plain python3) if the shebang can't be read.
    verify_python = "/usr/bin/python3" if Path("/usr/bin/python3").exists() else "python3"
    try:
        cli_target = rocm_binary.resolve() if rocm_binary.exists() else None
        if cli_target and cli_target.exists():
            first_line = cli_target.read_text(errors="replace").splitlines()[:1]
            if first_line and first_line[0].startswith("#!"):
                tokens = first_line[0][2:].strip().split()
                interp = tokens[0] if tokens else ""
                # "#!/usr/bin/env python3" names the interpreter in the second
                # token; the first is env itself.
                if os.path.basename(interp) == "env" and len(tokens) > 1:
                    interp = tokens[1]
                resolved = interp if Path(interp).exists() else shutil.which(interp)
                if resolved:
                    verify_python = resolved
    except (OSError, IndexError):
        pass
    print(f"Verifying import under interpreter: {verify_python}")
    print(f"Verification mode: {mode} (requested: {cfg.verify_mode})")

    verify_library_deps(cfg, rocm_binary)
    import_only = "import amdsmi; print('amdsmi from:', amdsmi.__file__)"
    verify_commands: List[Tuple[str, List[str]]] = [
        ("verify-cli-help", [str(rocm_binary), "--help"]),
        ("verify-import", [verify_python, "-c", import_only]),
    ]
    if mode == "full":
        # A host with a GPU and no driver already fails at `amd-smi --help` above. These two
        # catch a driver that loads but does not work.
        import_smoke = (
            "import amdsmi; "
            "print('amdsmi from:', amdsmi.__file__); "
            "amdsmi.amdsmi_init(); "
            "amdsmi.amdsmi_shut_down(); "
            "print('init/shutdown ok')"
        )
        verify_commands += [
            ("verify-cli-version", [str(rocm_binary), "version"]),
            ("verify-init", [verify_python, "-c", import_smoke]),
        ]
    for name, verify_cmd in verify_commands:
        try:
            run_command(verify_cmd, name=name, retries=1, log_dir=cfg.log_dir)
        except CommandError as exc:
            if (
                name == "verify-cli-help"
                and mode == "no-gpu"
                and exc.code == DRIVERS_NOT_LOADED_EXIT
            ):
                print(f"amd-smi --help exited {exc.code}: no driver is loaded, as expected here")
                continue
            print(f"Verification command failed: {exc}")
            raise
    return mode


def install_package(cfg: "RunnerConfig", package_path: Path) -> str:
    """Install the package and verify it. Returns the verification mode that ran."""
    print(f"Installing package {package_path}")
    if cfg.package_manager == "apt":
        if cfg.refresh_apt:
            run_command(
                ["apt", "update"], name="apt-update", retries=cfg.retries, log_dir=cfg.log_dir
            )
        # Install main package; if a tests package exists, install it together to satisfy deps.
        extra_pkg = package_path.parent / package_path.name.replace("lib_", "lib-tests_", 1)
        pkg_list = [str(package_path)]
        if extra_pkg.exists():
            pkg_list.append(str(extra_pkg))
        run_command(
            ["apt", "install", "--reinstall", "-y", *pkg_list],
            name="apt-install",
            retries=cfg.retries,
            log_dir=cfg.log_dir,
        )
    elif cfg.package_manager == "dnf":
        run_command(
            [
                "dnf",
                "install",
                "python3-pip",
                "python3-setuptools",
                "python3-wheel",
                "-y",
                "--setopt=skip_if_unavailable=True",
            ],
            name="dnf-prep",
            retries=cfg.retries,
            log_dir=cfg.log_dir,
        )
        # Install main package; if a tests package exists, install it too.
        tests_pkg = package_path.parent / package_path.name.replace(
            "amd-smi-lib-", "amd-smi-lib-tests-", 1
        )
        rpm_list = [str(package_path)]
        if tests_pkg.exists() and tests_pkg != package_path:
            rpm_list.append(str(tests_pkg))
        run_command(
            ["dnf", "install", "-y", "--skip-broken", "--disablerepo=*", *rpm_list],
            name="dnf-install",
            retries=cfg.retries,
            log_dir=cfg.log_dir,
        )
    elif cfg.package_manager == "zypper":
        # Install main package; if a tests package exists, install it too.
        tests_pkg = package_path.parent / package_path.name.replace(
            "amd-smi-lib-", "amd-smi-lib-tests-", 1
        )
        rpm_list = [str(package_path)]
        if tests_pkg.exists() and tests_pkg != package_path:
            rpm_list.append(str(tests_pkg))
        # --no-gpg-checks is safe here because rpm_list contains local file
        # paths we just built ourselves, not repo-resolved package names.
        run_command(
            ["zypper", "--no-refresh", "--no-gpg-checks", "install", "-y", *rpm_list],
            name="zypper-install",
            retries=cfg.retries,
            log_dir=cfg.log_dir,
        )
    else:
        raise ValueError(f"Unsupported package manager {cfg.package_manager}")

    rocm_binary = Path("/opt/rocm/bin/amd-smi")
    symlink_path = Path("/usr/local/bin/amd-smi")
    if rocm_binary.exists():
        symlink_path.parent.mkdir(parents=True, exist_ok=True)
        if symlink_path.exists() or symlink_path.is_symlink():
            symlink_path.unlink()
        symlink_path.symlink_to(rocm_binary)
        print(f"Linked {symlink_path} -> {rocm_binary}")

    return verify_install(cfg, rocm_binary, resolve_verify_mode(cfg.verify_mode))


# ---------------------------------------------------------------------------
# Wheel verification (matches the "Verify Wheel in Site-Packages" CI step)
# ---------------------------------------------------------------------------


def verify_wheel_site_packages(cfg: "RunnerConfig") -> None:
    """Install the built wheel via pip and verify it lands in site-packages."""
    wheel_dir = cfg.build_dir / "py-interface" / "python_package"
    wheels = sorted(wheel_dir.glob("*.whl"))
    if not wheels:
        print(f"WARNING: No .whl found in {wheel_dir}; skipping wheel verification")
        return

    wheel = wheels[0]
    print(f"Found wheel: {wheel}")

    install_cmd = ["python3", "-m", "pip", "install", "--force-reinstall", str(wheel)]
    if is_externally_managed():
        # This check is specifically about the wheel landing in site-packages,
        # so a venv would defeat it and there is no distro package to use
        # instead. The runner is a disposable container, so overriding PEP 668
        # is safe here.
        install_cmd.append("--break-system-packages")
    run_command(install_cmd, name="pip-install-wheel", retries=1, log_dir=cfg.log_dir)

    run_command(
        ["python3", "-m", "pip", "show", "amdsmi"],
        name="pip-show-amdsmi",
        retries=1,
        log_dir=cfg.log_dir,
    )

    # Prove the pip install takes priority over any coexisting system copy for
    # plain Python scripting: a user who `pip install`s amdsmi wants that
    # version. `pip show` reports where pip put the wheel; assert `import
    # amdsmi` resolves there. Clear PYTHONPATH first: the CI container and a
    # ROCm install both point PYTHONPATH at /opt/rocm/share/amd_smi, which
    # unconditionally precedes site-packages, so leaving it set would test the
    # environment's path config rather than the package. A bare interpreter
    # (no PYTHONPATH) is the real scripting scenario where pip must win.
    # This check is hardware-independent and runs before the GPU smoke test
    # below, so it executes even on GPU-less runners (manylinux, containers)
    # where amdsmi_init() would otherwise fail first and mask a wrong-path
    # install.
    priority_check = (
        "import os, subprocess, amdsmi\n"
        "out = subprocess.check_output(['python3', '-m', 'pip', 'show', 'amdsmi'], text=True)\n"
        "loc = next((l.split(':', 1)[1].strip() for l in out.splitlines() "
        "if l.startswith('Location:')), '')\n"
        "loc = os.path.realpath(loc)\n"
        "p = os.path.realpath(amdsmi.__file__)\n"
        "print('pip install location: ' + loc)\n"
        "print('amdsmi imported from : ' + p)\n"
        "assert loc and p.startswith(loc), "
        "'a system copy shadowed the pip install: import resolved to ' + p\n"
        "assert '/opt/rocm/' not in p, "
        "'the /opt/rocm system copy shadowed the pip install: ' + p\n"
        "print('PASS: pip install takes priority for scripting')\n"
    )
    priority_env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    run_command(
        ["python3", "-c", priority_check],
        name="wheel-priority-check",
        cwd=Path("/tmp"),
        env=priority_env,
        retries=1,
        log_dir=cfg.log_dir,
    )

    # GPU-dependent smoke test: initialize the library and enumerate devices.
    # Skip cleanly when no GPU/driver is present so packaging-only runners are
    # not failed by the absence of hardware.
    smoke_test = (
        "import amdsmi\n"
        "try:\n"
        "    amdsmi.amdsmi_init()\n"
        "except amdsmi.AmdSmiException as e:\n"
        "    print('SKIP: amdsmi_init() failed (no GPU/driver?): %s' % e)\n"
        "    raise SystemExit(0)\n"
        "print('PASS: amdsmi_init() OK')\n"
        "devs = amdsmi.amdsmi_get_processor_handles()\n"
        "print('PASS: Found %d device(s)' % len(devs))\n"
        "amdsmi.amdsmi_shut_down()\n"
        "print('PASS: amdsmi_shut_down() OK')\n"
        "print('=== Wheel GPU smoke test passed ===')\n"
    )
    run_command(
        ["python3", "-c", smoke_test],
        name="wheel-smoke-test",
        cwd=Path("/tmp"),
        retries=1,
        log_dir=cfg.log_dir,
    )


def verify_soname_distinct(cfg: "RunnerConfig") -> None:
    """Assert the system and wheel libraries keep distinct SONAMEs.

    Runs the standalone SONAME conflict check against the build tree. Only
    meaningful when the wheel library was built (BUILD_PYTHON_WHEEL=ON), so a
    build tree without libamd_smi_python.so is skipped rather than failed.
    """
    wheel_libs = list(cfg.build_dir.glob("**/libamd_smi_python.so.*"))
    if not wheel_libs:
        print("Skipping SONAME conflict check: no wheel library in the build tree")
        return

    test_script = cfg.project_dir / "tests" / "run_amdsmi_pkg_conflict_test.py"
    run_command(
        ["python3", str(test_script), "--build-root", str(cfg.build_dir)],
        name="pkg-conflict-soname",
        retries=1,
        log_dir=cfg.log_dir,
    )


def verify_dual_copy(cfg: "RunnerConfig") -> None:
    """Assert the system package's two module copies are byte-identical.

    The DEB/RPM installs amdsmi into both site-packages and share/amd_smi. Only
    runs when the share/amd_smi copy exists (system package installed), skipping
    on a wheel-only install where there is a single copy.
    """
    rocm_path = os.environ.get("ROCM_PATH") or os.environ.get("ROCM_HOME") or "/opt/rocm"
    share_copy = Path(rocm_path) / "share" / "amd_smi" / "amdsmi"
    if not share_copy.is_dir():
        print(f"Skipping dual-copy check: {share_copy} not present")
        return

    test_script = cfg.project_dir / "tests" / "run_amdsmi_dual_copy_test.py"
    run_command(
        ["python3", str(test_script)], name="dual-copy-guard", retries=1, log_dir=cfg.log_dir
    )


def verify_cpack_paths(cfg: "RunnerConfig", artifact: Path) -> None:
    """Assert the built package ships the amdsmi module on an import path."""
    test_script = cfg.project_dir / "tests" / "run_amdsmi_cpack_path_test.py"
    run_command(
        ["python3", str(test_script), str(artifact)],
        name="cpack-path-check",
        retries=1,
        log_dir=cfg.log_dir,
    )


def verify_python_versions(cfg: "RunnerConfig") -> None:
    """Run the loader contract tests under multiple Python interpreters."""
    test_script = cfg.project_dir / "tests" / "run_amdsmi_python_versions_test.py"
    cmd = ["python3", str(test_script)]
    if cfg.python_interpreters:
        cmd += ["--interpreters"] + cfg.python_interpreters.split(",")
    run_command(cmd, name="python-versions", retries=1, log_dir=cfg.log_dir)


def verify_upgrade_downgrade(cfg: "RunnerConfig", new_artifact: Path) -> None:
    """Exercise the deb/rpm upgrade and downgrade path from a prior package."""
    if not cfg.upgrade_from:
        print("Skipping upgrade/downgrade check: no --upgrade-from package given")
        return
    test_script = cfg.project_dir / "tests" / "run_amdsmi_upgrade_downgrade_test.py"
    run_command(
        [
            "python3",
            str(test_script),
            "--old-package",
            str(cfg.upgrade_from),
            "--new-package",
            str(new_artifact),
            "--package-manager",
            cfg.package_manager,
        ],
        name="upgrade-downgrade",
        retries=1,
        log_dir=cfg.log_dir,
    )


@dataclass
class RunnerConfig:
    project_dir: Path
    build_dir: Path
    package_manager: str
    package_format: str
    log_dir: Path
    test_results_dir: Path
    retries: int
    build_type: str
    jobs: int
    os_label: str
    refresh_apt: bool
    skip_setuptools_upgrade: bool
    install_more_itertools: bool
    qa_rpaths: bool
    skip_build: bool
    skip_install: bool
    verify_mode: str
    upgrade_from: "Optional[Path]"
    python_interpreters: "Optional[str]"


def parse_args() -> RunnerConfig:
    parser = argparse.ArgumentParser(description="Run AMDSMI build/install locally.")
    parser.add_argument("--project-dir", type=Path, help="Path to the AMDSMI project root")
    parser.add_argument("--build-dir", type=Path, help="Build directory (default: <project>/build)")
    parser.add_argument(
        "--log-dir", type=Path, default=DEFAULT_LOG_DIR, help="Directory for command logs"
    )
    parser.add_argument(
        "--test-results-dir",
        type=Path,
        help="Directory for well-known test result files (default: /tmp/test-results-<os-label>)",
    )
    parser.add_argument(
        "--package-manager", choices=["apt", "dnf", "zypper"], help="Package manager to use"
    )
    parser.add_argument("--package-format", choices=["deb", "rpm"], help="Force package format")
    parser.add_argument("--retries", type=int, default=3, help="Retries for build/install steps")
    parser.add_argument("--build-type", default="Release", help="CMake build type")
    parser.add_argument(
        "--jobs", type=int, default=os.cpu_count() or 4, help="Parallel jobs for make"
    )
    parser.add_argument("--os-label", default="local", help="Label used in log/result dir names")
    parser.add_argument(
        "--no-apt-update", action="store_true", help="Do not run apt update before install"
    )
    parser.add_argument(
        "--skip-setuptools-upgrade",
        action="store_true",
        help="Skip pip/setuptools/wheel upgrade (e.g. AzureLinux3)",
    )
    parser.add_argument(
        "--install-more-itertools",
        action="store_true",
        help="Install more_itertools (e.g. AzureLinux3)",
    )
    parser.add_argument(
        "--qa-rpaths", action="store_true", help="Set QA_RPATHS for RPM builds (RHEL10, AlmaLinux8)"
    )
    parser.add_argument(
        "--skip-build", action="store_true", help="Skip build step (use existing build dir)"
    )
    parser.add_argument("--skip-install", action="store_true", help="Skip package installation")
    parser.add_argument(
        "--verify-mode",
        choices=["auto", "full", "no-gpu"],
        default="auto",
        help="How to verify the install. full: `amd-smi version` and amdsmi_init(), which "
        "need the amdgpu driver. no-gpu: checks that need no driver (library dependencies, "
        "CLI starts, module imports). auto (default): full when an AMD GPU is on the PCI bus and "
        "not bound to another driver, otherwise no-gpu.",
    )
    parser.add_argument(
        "--upgrade-from",
        type=Path,
        default=None,
        help="Prior-version .deb/.rpm to test the upgrade/downgrade path against",
    )
    parser.add_argument(
        "--python-interpreters",
        default=None,
        help="Comma-separated interpreters for the Python-version loader tests "
        "(default: discovered python3.6..3.15)",
    )
    parser.add_argument(
        "--no-autodetect",
        action="store_true",
        help="Disable auto-detection of OS profile from /etc/os-release",
    )
    args = parser.parse_args()

    profile = {} if args.no_autodetect else detect_os_profile()
    if profile:
        print(f"Auto-detected OS profile: {profile}")

    project_dir = find_project_dir(args.project_dir)
    build_dir = args.build_dir or project_dir / "build"
    package_manager = detect_package_manager(args.package_manager or profile.get("package_manager"))
    package_format = detect_package_format(
        package_manager, args.package_format or profile.get("package_format")
    )
    # os-label CLI default is "local"; only treat that as user-supplied if
    # autodetect produced nothing, otherwise prefer the autodetected label.
    if args.os_label != "local":
        os_label = args.os_label
    else:
        os_label = profile.get("os_label", args.os_label)
    test_results_dir = args.test_results_dir or Path(f"/tmp/test-results-{os_label}")

    return RunnerConfig(
        project_dir=project_dir,
        build_dir=build_dir,
        package_manager=package_manager,
        package_format=package_format,
        log_dir=args.log_dir,
        test_results_dir=test_results_dir,
        retries=max(1, args.retries),
        build_type=args.build_type,
        jobs=max(1, args.jobs),
        os_label=os_label,
        refresh_apt=not args.no_apt_update,
        skip_setuptools_upgrade=args.skip_setuptools_upgrade
        or profile.get("skip_setuptools_upgrade", False),
        install_more_itertools=args.install_more_itertools
        or profile.get("install_more_itertools", False),
        qa_rpaths=args.qa_rpaths or profile.get("qa_rpaths", False),
        skip_build=args.skip_build,
        skip_install=args.skip_install,
        verify_mode=args.verify_mode,
        upgrade_from=args.upgrade_from,
        python_interpreters=args.python_interpreters,
    )


def _write_result(results_dir: Path, filename: str, message: str) -> None:
    """Write a status message to a well-known result file."""
    results_dir.mkdir(parents=True, exist_ok=True)
    (results_dir / filename).write_text(message + "\n", encoding="utf-8")


# ---------------------------------------------------------------------------
# CI summary rendering (replaces the duplicated bash block in amdsmi-build.yml)
# ---------------------------------------------------------------------------


def _fenced(text: str) -> str:
    """Wrap *text* in a markdown fenced code block."""
    return "```\n" + text + "\n```"


SUMMARY_TAIL_LINES = 40
SUMMARY_MAX_MATCHES = 60
SUMMARY_MAX_LINE = 400
SUMMARY_MAX_CHARS = 20000


def _excerpt(
    text: str, pattern: Optional[Pattern] = None, head: int = 0, before: int = 0, after: int = 0
) -> str:
    """Short, fenced view of a log, with context around the matching lines, nearest first.

    A whole log can pass GitHub's 1024k step summary limit, which drops the summary.
    """
    lines = text.splitlines()

    def clip(ln: str) -> str:
        return ln if len(ln) <= SUMMARY_MAX_LINE else ln[:SUMMARY_MAX_LINE] + "..."

    keep = set(range(min(head, len(lines))))
    keep.update(range(max(0, len(lines) - SUMMARY_TAIL_LINES), len(lines)))
    used = sum(len(clip(lines[i])) + 1 for i in keep)
    if pattern is not None:
        matches = [i for i, ln in enumerate(lines) if pattern.search(ln)][:SUMMARY_MAX_MATCHES]
        for i in matches:
            if i not in keep:
                keep.add(i)
                used += len(clip(lines[i])) + 1
        # Nearest context of every match first, so a spent budget trims the far lines.
        within_budget = True
        for distance in range(1, max(before, after) + 1):
            for i in matches:
                for j, wanted in (
                    (i - distance, distance <= before),
                    (i + distance, distance <= after),
                ):
                    if not wanted or not 0 <= j < len(lines) or j in keep:
                        continue
                    cost = len(clip(lines[j])) + 1
                    if used + cost > SUMMARY_MAX_CHARS:
                        within_budget = False
                        break
                    keep.add(j)
                    used += cost
                if not within_budget:
                    break
            if not within_budget:
                break
    out: List[str] = []
    last = -1
    for i in sorted(keep):
        if i > last + 1:
            out.append(f"... ({i - last - 1} lines not shown)")
        out.append(clip(lines[i]))
        last = i
    return _fenced("\n".join(out))


def summarize_results(results_dir: Path, os_label: str, summary_file: Optional[Path]) -> int:
    """Render a CI summary for *results_dir*.

    Returns the number of failures detected (0 == clean). When *summary_file*
    is given the rendered markdown is appended to it (used with
    ``$GITHUB_STEP_SUMMARY``).
    """
    failures: List[str] = []
    details: List[str] = []

    if not results_dir.exists():
        print(f"summarize: results dir {results_dir} does not exist")

    # 1. build/install/verify stage results
    for result_file in sorted(results_dir.glob("*_result.txt")):
        content = result_file.read_text(encoding="utf-8", errors="replace")
        if "FAILED" in content:
            stage = result_file.stem.replace("_result", "").replace("_", " ")
            failures.append(stage)
            details.append(f"#### {stage}\n\n" + _excerpt(content, head=3))
            print(f"FAILED: {stage}")

    # 2. amd-smi command test logs. The workflow appends "Error code: <rc>"
    # (space + digit, same line) only on a real non-zero exit. The CLI's debug
    # logging also prints an unsupported-feature status code, but wrapped onto
    # the next line ("Error code:\n\t2 | ..."), so restrict the match to a
    # same-line digit to skip that benign noise.
    import re as _re

    err_code_re = _re.compile(r"Error code:[ \t]*\d")
    cmd_fails: List[str] = []
    for log in sorted(results_dir.glob("amd-smi_*.log")):
        log_text = log.read_text(encoding="utf-8", errors="replace")
        if "Traceback" in log_text or "AmdSmiException" in log_text or err_code_re.search(log_text):
            cmd_fails.append(log.stem.replace("amd-smi_", ""))
    if cmd_fails:
        joined = " ".join(cmd_fails)
        failures.append(f"Command Tests ({len(cmd_fails)})")
        details.append(f"#### Command Tests\n\nFailed: `{joined}`")

    # The workflow appends "Exit code: <rc>" to a suite log when the suite exits
    # non-zero, which also catches a crash that prints no test result. The marker
    # is the last line, so a suite that prints such a line itself cannot hide it.
    exit_code_re = _re.compile(r"^Exit code: (\d+)$", _re.MULTILINE)

    def _exit_code(text: str) -> int:
        codes = exit_code_re.findall(text)
        return int(codes[-1]) if codes else 0

    # 3. AMDSMI gtest output
    gtest_log = results_dir / "amdsmi_tests.log"
    if gtest_log.exists():
        text = gtest_log.read_text(encoding="utf-8", errors="replace")
        gtest_fails = text.count("[  FAILED  ]")
        rc = _exit_code(text)
        if gtest_fails > 0 or rc:
            count = gtest_fails if gtest_fails else f"exit {rc}"
            title = f"{gtest_fails} failure(s)" if gtest_fails else f"exit {rc}"
            failures.append(f"AMDSMI Tests ({count})")
            details.append(
                f"#### AMDSMI Tests \u2014 {title}\n\n"
                + _excerpt(text, _re.compile(r"\[  FAILED  \]"), before=6)
            )

    # 4. Python test outputs
    fail_re = _re.compile(r"^(FAIL|ERROR):", _re.MULTILINE)
    for test_file in (
        "integration_test_output.txt",
        "unit_test_output.txt",
        "cli_test_output.txt",
        "abi_compat_output.txt",
    ):
        full = results_dir / test_file
        if not full.exists():
            continue
        text = full.read_text(encoding="utf-8", errors="replace")
        py_fails = len(fail_re.findall(text))
        rc = _exit_code(text)
        if py_fails > 0 or rc:
            name = test_file.replace("_output.txt", "").replace("_", " ")
            count = py_fails if py_fails else f"exit {rc}"
            title = f"{py_fails} failure(s)" if py_fails else f"exit {rc}"
            failures.append(f"{name} ({count})")
            details.append(f"#### {name} \u2014 {title}\n\n" + _excerpt(text, fail_re, after=12))

    # 4b. standalone NIC suites run next to amdsmitst. They print one indented "  FAIL: <check>"
    # line per failed check and only totals at the end, so the failing line is excerpted; a crash
    # that prints none is still covered by the tail.
    nic_fail_re = _re.compile(r"^\s*FAIL:")
    for suite_log in sorted(results_dir.glob("test_nic_*_suite.log")):
        text = suite_log.read_text(encoding="utf-8", errors="replace")
        rc = _exit_code(text)
        if rc:
            failures.append(f"{suite_log.stem} (exit {rc})")
            details.append(
                f"#### {suite_log.stem}: exit {rc}\n\n" + _excerpt(text, nic_fail_re, after=3)
            )

    # 5. example test results (segfault detection)
    crash_re = _re.compile(r"segfault|SIGSEGV|abort", _re.IGNORECASE)
    for ex_log in ("amd_smi_drm_ex.log", "amd_smi_nodrm_ex.log"):
        full = results_dir / ex_log
        if not full.exists():
            continue
        text = full.read_text(encoding="utf-8", errors="replace")
        if crash_re.search(text) or _exit_code(text):
            name = ex_log.replace(".log", "")
            failures.append(f"Example {name}")
            details.append(f"#### Example {name}\n\n" + _excerpt(text, crash_re, before=3, after=3))

    # Render. Every failure above drives the exit status.
    if failures:
        header = [
            f"## :x: CI Failed \u2014 {os_label}",
            "",
            f"**{len(failures)} failure(s) detected:**",
            "",
        ]
        header += [f"- :red_circle: {f}" for f in failures]
        body = "\n".join(header) + "\n\n" + "\n\n".join(details) + "\n"
    else:
        body = (
            f"## :white_check_mark: CI Passed \u2014 {os_label}\n\n"
            "All stages and tests passed successfully.\n"
        )

    if summary_file is not None:
        with summary_file.open("a", encoding="utf-8") as fh:
            fh.write(body)

    # Always print to stdout so the step log is self-contained.
    print("=" * 42)
    print(f"CI SUMMARY for {os_label}")
    print("=" * 42)
    print(body)

    if failures:
        joined = ", ".join(failures)
        print(f"::error::{len(failures)} failure(s) for {os_label}: {joined}")
    else:
        print(f"All stages and tests PASSED for {os_label}")
    return len(failures)


def _summarize_cli(argv: List[str]) -> int:
    parser = argparse.ArgumentParser(
        prog="run_amdsmi_build.py summarize",
        description="Render CI step summary from a test-results directory.",
    )
    parser.add_argument("--results-dir", type=Path, required=True)
    parser.add_argument("--os-label", default="local")
    parser.add_argument(
        "--summary-file",
        type=Path,
        default=None,
        help="Append markdown to this file (e.g. $GITHUB_STEP_SUMMARY).",
    )
    args = parser.parse_args(argv)
    return summarize_results(args.results_dir, args.os_label, args.summary_file)


def main() -> None:
    # `summarize` subcommand short-circuits before parse_args/sudo logic.
    if len(sys.argv) > 1 and sys.argv[1] == "summarize":
        sys.exit(0 if _summarize_cli(sys.argv[2:]) == 0 else 1)
    cfg = parse_args()

    print(f"Using project directory: {cfg.project_dir}")
    print(f"Logs will be saved under: {cfg.log_dir}")
    print(f"Test results will be saved under: {cfg.test_results_dir}")
    print(f"Package manager: {cfg.package_manager} (format {cfg.package_format})")
    print(f"OS label: {cfg.os_label}")

    # 1. Install more_itertools if requested (e.g. AzureLinux3)
    if cfg.install_more_itertools:
        install_more_itertools(cfg.log_dir, cfg.retries)

    # 2. Upgrade setuptools (skip on AzureLinux3)
    if not cfg.skip_setuptools_upgrade:
        upgrade_setuptools(cfg)

    # 2b. Repair cmake if the pip wrapper broke during setuptools upgrade (SLES)
    repair_cmake(cfg.log_dir)

    # 3. Clean stale ROCm Python artifacts from Docker image
    clean_stale_artifacts(cfg.log_dir)

    # 3b. Ensure cmake + toolchain exist (some base images ship without cmake)
    install_build_prereqs(cfg)

    # 3c. Install libnl-3 / libmnl headers required by amdsmi's CMake config.
    install_netlink_deps(cfg)

    # 3d. Add clang when CMake's compiler search would find none.
    install_clang(cfg)

    # 4. Build
    if not cfg.skip_build:
        try:
            build_amdsmi(cfg)
        except CommandError as exc:
            _write_result(
                cfg.test_results_dir,
                "build_result.txt",
                f"BUILD FAILED: {exc.name} exited {exc.code}\n\n"
                f"Log ({exc.log_path}):\n{read_log(exc.log_path)}",
            )
            report_and_raise("BUILD", exc)

    artifact = locate_package(cfg.build_dir, cfg.package_format)
    print(f"Build artifact: {artifact}")
    _write_result(cfg.test_results_dir, "build_result.txt", f"BUILD PASSED\nArtifact: {artifact}")

    # 4b. Package ships the module on an import path (no install needed)
    try:
        verify_cpack_paths(cfg, artifact)
    except CommandError as exc:
        _write_result(
            cfg.test_results_dir,
            "cpack_path_result.txt",
            f"CPACK PATH CHECK FAILED: {exc.name} exited {exc.code}\n\n"
            f"Log ({exc.log_path}):\n{read_log(exc.log_path)}",
        )
        report_and_raise("CPACK PATH CHECK", exc)
    _write_result(cfg.test_results_dir, "cpack_path_result.txt", "CPACK PATH CHECK PASSED")

    # 4c. Loader behaves identically across supported Python versions
    try:
        verify_python_versions(cfg)
    except CommandError as exc:
        _write_result(
            cfg.test_results_dir,
            "python_versions_result.txt",
            f"PYTHON VERSIONS FAILED: {exc.name} exited {exc.code}\n\n"
            f"Log ({exc.log_path}):\n{read_log(exc.log_path)}",
        )
        report_and_raise("PYTHON VERSIONS", exc)
    _write_result(cfg.test_results_dir, "python_versions_result.txt", "PYTHON VERSIONS PASSED")

    # 4d. Upgrade/downgrade from a prior package (only when one is provided).
    # Deliberately ahead of the install/wheel stages: `pip install` puts the
    # wheel under /usr/local, which precedes the deb/rpm site-packages path for
    # `import amdsmi`, so running this afterwards would verify the wheel on
    # every transition instead of the package actually being upgraded.
    if not cfg.skip_install and cfg.upgrade_from:
        try:
            verify_upgrade_downgrade(cfg, artifact)
        except CommandError as exc:
            _write_result(
                cfg.test_results_dir,
                "upgrade_downgrade_result.txt",
                f"UPGRADE/DOWNGRADE FAILED: {exc.name} exited {exc.code}\n\n"
                f"Log ({exc.log_path}):\n{read_log(exc.log_path)}",
            )
            report_and_raise("UPGRADE/DOWNGRADE", exc)
        _write_result(
            cfg.test_results_dir, "upgrade_downgrade_result.txt", "UPGRADE/DOWNGRADE PASSED"
        )

    # 5. Install
    if not cfg.skip_install:
        try:
            verify_mode = install_package(cfg, artifact)
        except CommandError as exc:
            _write_result(
                cfg.test_results_dir,
                "install_result.txt",
                f"INSTALL FAILED: {exc.name} exited {exc.code}\n\n"
                f"Log ({exc.log_path}):\n{read_log(exc.log_path)}",
            )
            report_and_raise("INSTALL", exc)
        _write_result(
            cfg.test_results_dir,
            "install_result.txt",
            f"INSTALL PASSED\nPackage: {artifact}\nVerification: {verify_mode}",
        )

    # 6. Verify wheel in site-packages
    if not cfg.skip_install:
        try:
            verify_wheel_site_packages(cfg)
        except CommandError as exc:
            _write_result(
                cfg.test_results_dir,
                "verify_wheel_result.txt",
                f"VERIFY WHEEL FAILED: {exc.name} exited {exc.code}\n\n"
                f"Log ({exc.log_path}):\n{read_log(exc.log_path)}",
            )
            report_and_raise("VERIFY WHEEL", exc)
        _write_result(cfg.test_results_dir, "verify_wheel_result.txt", "VERIFY WHEEL PASSED")

    # 7. SONAME distinctness (system vs wheel library)
    if not cfg.skip_install:
        try:
            verify_soname_distinct(cfg)
        except CommandError as exc:
            _write_result(
                cfg.test_results_dir,
                "pkg_conflict_result.txt",
                f"SONAME CHECK FAILED: {exc.name} exited {exc.code}\n\n"
                f"Log ({exc.log_path}):\n{read_log(exc.log_path)}",
            )
            report_and_raise("SONAME CHECK", exc)
        _write_result(cfg.test_results_dir, "pkg_conflict_result.txt", "SONAME CHECK PASSED")

    # 8. Dual-copy drift guard (system package installs the module twice)
    if not cfg.skip_install:
        try:
            verify_dual_copy(cfg)
        except CommandError as exc:
            _write_result(
                cfg.test_results_dir,
                "dual_copy_result.txt",
                f"DUAL COPY CHECK FAILED: {exc.name} exited {exc.code}\n\n"
                f"Log ({exc.log_path}):\n{read_log(exc.log_path)}",
            )
            report_and_raise("DUAL COPY CHECK", exc)
        _write_result(cfg.test_results_dir, "dual_copy_result.txt", "DUAL COPY CHECK PASSED")

    print("AMDSMI workflow complete")


if __name__ == "__main__":
    main()
