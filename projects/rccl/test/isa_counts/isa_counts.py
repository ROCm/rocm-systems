#!/usr/bin/env python3
"""Static kernel ISA counts, checked against golden files. See README.md.

Compiles a TU device-only (-S) with the compiler and fat-object flags the configure wrote,
measures each kernel with asm_metrics.kernel_metrics() and checks the metrics a golden
entry selects.

  isa_counts.py [GOLDEN | ENTRY ...] [--arch ARCH] [--update] [--json]
  (GOLDEN: a .json path, or a file name or stem in goldens/; --json prints only JSON
  on stdout, the report goes to stderr)
  isa_counts.py --tu KIND:NAME --kernel GLOB --arch ARCH [--tdm]

Environment (all optional):
  RCCL_BUILD_DIR              configured build dir with hipify/ (default: <rccl>/build)
  HIPCXX, ROCM_PATH           another HIP compiler or ROCm than the configure's; see README.md
  RCCL_ISA_TDM_ROCM_PATH      ROCm for the "tdm" entries; no TDM there fails them
  RCCL_ISA_TDM_REQUIRED=1     fail instead of skip the "tdm" entries without TDM
  RCCL_ISA_REQUIRE_RECORDED=1 fail instead of skip an entry with no golden for this ROCm
  RCCL_ISA_TEST_KEEP_DIR      keep the generated sources and .s files here
  RCCL_ISA_JOBS               parallel compiles (default: CPU count)
"""

from __future__ import annotations

import argparse
import filecmp
import hashlib
import itertools
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor

import asm_metrics

HERE = os.path.dirname(os.path.abspath(__file__))
RCCL_ROOT = os.path.dirname(os.path.dirname(HERE))
GOLDEN_DIR = os.path.join(HERE, "goldens")
# generate.py's GPU_TARGETS, as in a build for all three: gfx1250 adds the Tma* kernels.
SYMK_GPU_TARGETS = "gfx942;gfx950;gfx1250"
# An entry's "params" and their defaults: the store loop unroll and LDS read group size
# that kernel_metrics() assumes, and the GPU_TARGETS of the symk_gensrc TUs.
PARAMS = {
    "min_loop_stores": asm_metrics.MIN_LOOP_STORES,
    "serial_group": asm_metrics.SERIAL_GROUP,
    "symk_gpu_targets": SYMK_GPU_TARGETS,
}
TDM_ARCH = "gfx1250"
# The TDM_SUPPORTED test of src/device/tdm/tdmCopy.h, in a gfx1250 device pass.
TDM_PROBE_SRC = """\
#if !__has_include(<hip/amd_detail/amd_gfx1250_TDM.h>)
#error "no hip/amd_detail/amd_gfx1250_TDM.h"
#endif
#if !__has_builtin(__builtin_amdgcn_tensor_load_to_lds)
#error "no __builtin_amdgcn_tensor_load_to_lds"
#endif
"""
TU_KINDS = ("source", "gensrc", "symk_gensrc")
# Recorded per toolchain and arch by --update; the dict forms are fixed limits.
POLICIES = {"exact": "==", "floor": ">=", "ceiling": "<=", "min": ">=", "max": "<="}
TDM_REQUIRED = bool(os.environ.get("RCCL_ISA_TDM_ROCM_PATH")) or (
    os.environ.get("RCCL_ISA_TDM_REQUIRED") == "1"
)
# test/host/run_host_tests.sh sets it, so CI cannot skip recorded checks on a new ROCm.
REQUIRE_RECORDED = os.environ.get("RCCL_ISA_REQUIRE_RECORDED") == "1"


def find_hipcxx(rocm: str) -> str | None:
    """The clang driver for -x hip in `rocm`. Not CXX: it is often g++."""
    for cand in (
        os.path.join(rocm, "bin", "amdclang++"),
        os.path.join(rocm, "llvm", "bin", "clang++"),
    ):
        if os.access(cand, os.X_OK):
            return cand
    return None


def rocm_version(rocm: str) -> tuple[int, int, int] | None:
    """(major, minor, patch) from <rocm>/.info/version or <rocm>/core/.info/version, as CMakeLists.txt reads it."""
    for path in (
        os.path.join(rocm, ".info", "version"),
        os.path.join(rocm, "core", ".info", "version"),
    ):
        try:
            with open(path) as f:
                m = re.match(r"(\d+)\.(\d+)\.(\d+)", f.read())
        except OSError:
            continue
        return tuple(int(x) for x in m.groups()) if m else None
    return None


def rocm_root(path: str) -> str | None:
    """The ROCm that `path` (a compiler) is in: its nearest ancestor with a version file, symlinks kept, then resolved."""
    for start in (os.path.abspath(path), os.path.realpath(path)):
        d = os.path.dirname(start)
        while os.path.dirname(d) != d:
            if rocm_version(d):
                return d
            d = os.path.dirname(d)
    return None


def same_path(a: str | None, b: str | None) -> bool:
    return bool(a and b) and os.path.realpath(a) == os.path.realpath(b)


def same_compiler(a: str | None, b: str | None) -> bool:
    """One driver: clang picks its mode from argv[0], and amdclang++ and clang++ resolve to one binary."""
    return same_path(a, b) and os.path.basename(a) == os.path.basename(b)


class Toolchain:
    """A HIP compiler and its ROCm. Goldens are kept per ROCm major.minor (`key`).

    `configured`: the configure's compiler and ROCm, which take its flags as written. Another
    toolchain takes them with its own ROCm (see Tree.flags) and --rocm-path. `env` selects it,
    for the commands a failure prints; `problem` fails every entry it compiles.
    """

    def __init__(
        self,
        name,
        hipcxx,
        rocm,
        env=None,
        version=None,
        configured=False,
        problem=None,
    ):
        self.name, self.hipcxx, self.rocm = name, hipcxx, rocm
        self.env = env or {}
        self.version = version or (rocm_version(rocm) if rocm else None)
        self.key = "%d.%d" % self.version[:2] if self.version else None
        self.configured, self.problem = configured, problem
        self._no_tdm = {}

    def command(self, arch, *args):
        cmd = [self.hipcxx, "-x", "hip", f"--offload-arch={arch}"]
        if not self.configured and self.rocm:
            if os.path.isdir(os.path.join(self.rocm, "include", "hip")):
                cmd.append(f"--rocm-path={self.rocm}")
        return cmd + ["--offload-device-only", *args]

    def codegen_command(self, arch, flags, out, ir):
        """Assembly from the device IR that command() wrote.

        ROCm 7's clang writes IR for -fgpu-rdc --offload-device-only -S, even with
        -fno-offload-lto. The IR is already optimized, so only codegen runs, as newer
        clang does for -S.
        """
        return [
            self.hipcxx,
            "-target",
            "amdgcn-amd-amdhsa",
            f"-mcpu={arch}",
            "-x",
            "ir",
            "-w",
            *codegen_flags(flags),
            "-Xclang",
            "-disable-llvm-passes",
            "-S",
            "-o",
            out,
            ir,
        ]

    def tdm_missing(self, workdir, flags):
        """None if this compiler, with `flags`, can build the gfx1250 TDM path, else the reason."""
        if not self.hipcxx:
            return f"no HIP compiler under {self.rocm}"
        if workdir not in self._no_tdm:
            src = os.path.join(workdir, "tdm_toolchain_probe.cpp")
            with open(src, "w") as f:
                f.write(TDM_PROBE_SRC)
            cmd = self.command(TDM_ARCH, "-fsyntax-only", *flags, src)
            proc = subprocess.run(cmd, capture_output=True, text=True)
            out = (proc.stdout + proc.stderr).splitlines()
            errors = [ln.split("error: ", 1)[1] for ln in out if "error: " in ln]
            reason = "; ".join(errors[:2]) or "TDM probe failed"
            self._no_tdm[workdir] = None if proc.returncode == 0 else reason
        no = self._no_tdm[workdir]
        return no and f"{self.hipcxx}: {no}"


def codegen_flags(flags: list[str]) -> list[str]:
    """The -O and -mllvm options of `flags`, the ones codegen of optimized IR uses."""
    out = []
    it = iter(flags)
    for flag in it:
        if flag.startswith("-O"):
            out.append(flag)
        elif flag == "-mllvm":
            out.extend([flag, next(it, "")])
    return out


def is_ir(text: str) -> bool:
    return text.startswith("; ModuleID")


def run_compile(cmd: list[str], out: str) -> tuple[int, str, str]:
    """(exit code, contents of `out` if it succeeded, command line and output) of `cmd`."""
    proc = subprocess.run(cmd, capture_output=True, text=True)
    text = ""
    if proc.returncode == 0:
        with open(out) as f:
            text = f.read()
    return proc.returncode, text, " ".join(cmd) + "\n" + proc.stdout + proc.stderr


def default_toolchain(conf: dict | None) -> Toolchain:
    """The configure's compiler and ROCm (`conf`, see Tree.config), unless HIPCXX or ROCM_PATH name others.

    HIPCXX alone brings the ROCm it is in, ROCM_PATH alone its compiler, so the flags, the
    golden key and --rocm-path come from one ROCm. ROCM_PATH with HIPCXX names the ROCm of a
    compiler outside any, and fails the run if HIPCXX is in another ROCm.
    """
    hipcxx_env, rocm_env = os.environ.get("HIPCXX"), os.environ.get("ROCM_PATH")
    hipcxx = shutil.which(hipcxx_env) if hipcxx_env else None
    if conf and conf["compiler"]:
        same_cxx = not hipcxx_env or same_compiler(hipcxx, conf["compiler"])
        if same_cxx and (not rocm_env or same_path(rocm_env, conf["rocm_path"])):
            hipcxx, rocm = conf["compiler"], conf["rocm_path"]
            env = {"HIPCXX": hipcxx, "ROCM_PATH": rocm}
            return Toolchain("default", hipcxx, rocm, env, conf["version"], True)
    if not hipcxx_env and not rocm_env:
        return Toolchain("default", None, None)
    problem, rocm = None, rocm_env
    if hipcxx_env:
        rocm = rocm_root(hipcxx) if hipcxx else None
        if rocm and rocm_env and not same_path(rocm, rocm_env):
            problem = (
                f"HIPCXX={hipcxx_env} is in the ROCm at {rocm}, but ROCM_PATH={rocm_env}: "
                "set one, or both to one ROCm"
            )
        rocm = rocm or rocm_env
    else:
        hipcxx = find_hipcxx(rocm_env)
    env = {"HIPCXX": hipcxx or hipcxx_env, "ROCM_PATH": rocm}
    return Toolchain(
        "default", hipcxx, rocm, {k: v for k, v in env.items() if v}, problem=problem
    )


def toolchains(tree: Tree) -> tuple[Toolchain, Toolchain]:
    """(default, tdm): the tdm one is RCCL_ISA_TDM_ROCM_PATH's compiler and ROCm, or the default one."""
    default = default_toolchain(tree.config())
    tdm_rocm = os.environ.get("RCCL_ISA_TDM_ROCM_PATH")
    tdm_env = {"RCCL_ISA_TDM_ROCM_PATH": tdm_rocm}
    tdm = (
        Toolchain("tdm", find_hipcxx(tdm_rocm), tdm_rocm, tdm_env)
        if tdm_rocm
        else default
    )
    return default, tdm


def move_root(flag: str, roots: list[str], rocm: str) -> str:
    """`flag` with its path, if under one of `roots`, moved under `rocm`."""
    i = flag.find("/")
    if i < 0:
        return flag
    head, path = flag[:i], flag[i:]
    for root in roots:
        if path == root or path.startswith(root + "/"):
            return head + rocm + path[len(root) :]
    return flag


class Tree:
    """A configured, hipified RCCL build dir and the fat-object flags it was configured with."""

    def __init__(self, build=None):
        self.build = build or os.environ.get("RCCL_BUILD_DIR")
        self.build = self.build or os.path.join(RCCL_ROOT, "build")
        src = os.path.join(self.build, "hipify", "src")
        self.gensrc = os.path.join(self.build, "hipify", "gensrc")
        # Written by the RCCL configure (cmake/DeviceLinker.cmake): dl_add_fat_object's
        # flags with Release optimization, one per line, and the compiler and ROCm.
        device_build = os.path.join(self.build, "device_build")
        self.flags_file = os.path.join(device_build, "fat_object_flags.txt")
        self.toolchain_file = os.path.join(device_build, "fat_object_toolchain.txt")
        # The include path reads build/include before hipify/src/include, as the fat
        # objects do: copy_nccl_device_headers must have copied the current headers.
        self.headers = (
            os.path.join(src, "include"),
            os.path.join(self.build, "include"),
        )
        self.source = RCCL_ROOT
        try:
            with open(os.path.join(self.build, "CMakeCache.txt")) as f:
                m = re.search(r"^CMAKE_HOME_DIRECTORY:INTERNAL=(.*)$", f.read(), re.M)
            self.source = m.group(1) if m else RCCL_ROOT
        except OSError:
            pass
        # The symmetric kernels' generator of the tree this build was configured from.
        self.symk_generate = os.path.join(
            self.source, "src", "device", "symmetric", "generate.py"
        )
        self.required = [
            os.path.join(src, "include", "nccl_device.h"),
            os.path.join(src, "device", "symmetric", "reduce_scatter.h"),
            os.path.join(self.gensrc, "device_table.h"),
            os.path.join(self.build, "include", "nccl.h"),
            self.flags_file,
            self.toolchain_file,
        ]

    def problem(self):
        """(status, reason) if this tree cannot compile the entries, else None."""
        if os.path.isfile(self.flags_file) and not os.path.isfile(self.toolchain_file):
            why = f"{self.flags_file} has no {os.path.basename(self.toolchain_file)} next to it"
            return "fail", why + ", so an older configure wrote it: re-run cmake"
        missing = next((p for p in self.required if not os.path.isfile(p)), None)
        if missing:
            return (
                "skip",
                f"no configured, hipified tree under {self.build} ({missing})",
            )
        stale = self.stale_header()
        if stale:
            why = (
                f"{stale} differs from the hipify tree: build copy_nccl_device_headers"
            )
            return "skip", why
        return None

    def stale_header(self):
        """A header that copy_nccl_device_headers copies and whose copy is missing or old, else None."""
        hipify, copy = self.headers
        names = ["nccl_device.h"]
        for d, _, files in os.walk(os.path.join(hipify, "nccl_device")):
            names += [os.path.relpath(os.path.join(d, f), hipify) for f in files]
        for name in sorted(names):
            ours = os.path.join(copy, name)
            if not os.path.isfile(ours) or not filecmp.cmp(
                os.path.join(hipify, name), ours, shallow=False
            ):
                return ours
        return None

    def config(self):
        """{"compiler", "rocm_path", "rocm_core_path", "version"} of fat_object_toolchain.txt, or None."""
        try:
            with open(self.toolchain_file) as f:
                conf = dict(
                    ln.split("=", 1) for ln in f.read().splitlines() if "=" in ln
                )
        except OSError:
            return None
        m = re.match(r"(\d+)\.(\d+)\.(\d+)", conf.get("rocm_version", ""))
        conf["version"] = tuple(int(x) for x in m.groups()) if m else None
        for key in ("compiler", "rocm_path", "rocm_core_path"):
            conf[key] = conf.get(key) or None
        return conf

    def flags(self, toolchain):
        """The configure's flags, as written for the configured toolchain.

        Another toolchain gets its own ROCm in place of the configured one: no --hip-path or
        --hip-device-lib-path, paths under the configured ROCm moved under its own, and the
        ROCM_VERSION CMake would define for it.
        """
        with open(self.flags_file) as f:
            flags = [ln for ln in f.read().splitlines() if ln]
        if toolchain.configured or not toolchain.rocm:
            return flags
        conf = self.config() or {}
        roots = {conf.get("rocm_path"), conf.get("rocm_core_path")} - {None}
        roots |= {os.path.realpath(r) for r in roots}
        roots = sorted({r.rstrip("/") for r in roots} - {""}, key=len, reverse=True)
        out = []
        for flag in flags:
            if flag.startswith(("--hip-path=", "--hip-device-lib-path=")):
                continue
            if toolchain.version and flag.startswith("-DROCM_VERSION="):
                continue
            out.append(move_root(flag, roots, toolchain.rocm))
        if toolchain.version:
            out.append("-DROCM_VERSION=%d%02d%02d" % toolchain.version)
        return out


class Golden:
    """A golden file: {"entries": [entry, ...]}. See README.md for the entry keys."""

    def __init__(self, path, entries=None):
        self.path = path
        if entries is None:
            with open(path) as f:
                self.data = json.load(f)
        else:
            self.data = {"entries": entries}
        self.entries = self.data["entries"]
        for e in self.entries:
            _validate(e, path)

    def save(self):
        """Rewrite the file canonically; returns True if it changed."""
        text = dump_json(self.data) + "\n"
        with open(self.path) as f:
            if f.read() == text:
                return False
        with open(self.path, "w") as f:
            f.write(text)
        return True


def _validate(entry, path):
    where = f"{path}: entry {entry.get('name')!r}"
    for key in ("name", "tu", "kernels", "arches", "checks"):
        if key not in entry:
            raise ValueError(f"{where}: no {key!r}")
    for tu in entry["tu"] if isinstance(entry["tu"], list) else [entry["tu"]]:
        if len(tu) != 1 or next(iter(tu)) not in TU_KINDS:
            raise ValueError(f"{where}: a tu is one of {TU_KINDS}")
    for metric, policy in entry["checks"].items():
        if metric not in asm_metrics.METRICS:
            raise ValueError(f"{where}: unknown metric {metric!r}")
        op = next(iter(policy)) if isinstance(policy, dict) else policy
        if op not in POLICIES or isinstance(policy, dict) != (op in ("min", "max")):
            raise ValueError(f"{where}: bad policy {policy!r} for {metric}")
    for key, value in entry.get("params", {}).items():
        if key not in PARAMS or type(value) is not type(PARAMS[key]):
            raise ValueError(f"{where}: bad param {key!r}: {value!r}")


def params(entry: dict) -> dict:
    """PARAMS with the entry's "params" applied."""
    return {**PARAMS, **entry.get("params", {})}


def dump_json(value: object, indent: int = 0) -> str:
    """JSON with every list or dict of scalars on one line, so a kernel is a line."""
    items = value.values() if isinstance(value, dict) else value
    if not isinstance(value, (dict, list)) or not any(
        isinstance(x, (dict, list)) for x in items
    ):
        return json.dumps(value)
    pad = "  " * (indent + 1)
    if isinstance(value, dict):
        lines = [
            f"{pad}{json.dumps(k)}: {dump_json(v, indent + 1)}"
            for k, v in value.items()
        ]
        return "{\n" + ",\n".join(lines) + "\n" + "  " * indent + "}"
    lines = [pad + dump_json(v, indent + 1) for v in value]
    return "[\n" + ",\n".join(lines) + "\n" + "  " * indent + "]"


def units(entry: dict) -> list[tuple[list[dict], list[str]]]:
    """[([tu, ...], kernel globs)], one per combination of the entry's "matrix" values."""
    matrix = entry.get("matrix", {})
    tus = entry["tu"] if isinstance(entry["tu"], list) else [entry["tu"]]
    out = []
    for values in itertools.product(*matrix.values()):
        sub = dict(zip(matrix, values))
        unit_tus = [{k: v.format(**sub) for k, v in tu.items()} for tu in tus]
        out.append((unit_tus, [k.format(**sub) for k in entry["kernels"]]))
    return out


def check(
    policy: str | dict, actual: int | None, recorded: int | None
) -> tuple[bool, str]:
    """(passed, expectation text) for one metric."""
    if isinstance(policy, dict):
        (name, limit), how = next(iter(policy.items())), "fixed limit"
    else:
        name, limit, how = policy, recorded, "golden"
    op = POLICIES[name]
    if actual is None or limit is None:
        return False, f"{op} {limit} ({name}, {how}); not measured or not recorded"
    passed = {"==": actual == limit, ">=": actual >= limit, "<=": actual <= limit}[op]
    return passed, f"{op} {limit} ({name}, {how})"


def _sample(lines, limit=6):
    more = "\n      ..." if len(lines) > limit else ""
    return "".join(f"\n      {ln}" for ln in lines[:limit]) + more


class Result:
    """What one entry measured: status 'ok', 'fail' or 'skip', with messages."""

    def __init__(self, golden, entry, toolchain):
        self.golden, self.entry, self.toolchain = golden, entry, toolchain
        self.name = entry["name"]
        self.status, self.messages, self.metrics = "ok", [], {}
        self.update_command = None

    def add(self, status, message):
        if status == "fail" or self.status == "ok":
            self.status = status
        self.messages.append(message)

    def report(self):
        text = "\n".join(self.messages)
        if self.status == "fail" and self.entry.get("about"):
            text += f"\nWhy {self.name} is checked: {self.entry['about']}"
            text += f"\nIts checks and fixed limits are in {self.golden.path}."
        if self.status == "fail" and self.update_command:
            text += "\nIf the golden values moved on purpose, update them and commit the diff:"
            text += f"\n  {self.update_command}"
        return text


class Runner:
    """Compiles and checks golden entries for one build dir."""

    def __init__(self, tree=None, workdir=None, jobs=None, toolchain_pair=None):
        self.tree = tree or Tree()
        self.default, self.tdm = toolchain_pair or toolchains(self.tree)
        self.workdir = workdir
        self.jobs = jobs or int(os.environ.get("RCCL_ISA_JOBS") or os.cpu_count() or 4)

    def regenerate_command(self, result):
        """The --update command for `result`'s golden file, with the env of this run's toolchains."""
        env = {"RCCL_BUILD_DIR": self.tree.build, **self.default.env}
        if self.tdm is not self.default:
            env.update(self.tdm.env)
        script = os.path.join(HERE, "isa_counts.py")
        words = [f"{k}={shlex.quote(v)}" for k, v in env.items()]
        words += [
            shlex.quote(w) for w in ("python3", script, "--update", result.golden.path)
        ]
        return " ".join(words)

    def _generate(self, out: str, targets: str) -> None:
        """Writes the symmetric kernel TUs for `targets` into `out`; a failure shows generate.py's output."""
        gen = [sys.executable, self.tree.symk_generate, out, targets]
        proc = subprocess.run(gen, capture_output=True, text=True)
        if proc.returncode:
            raise RuntimeError(
                f"{shlex.join(gen)} failed ({proc.returncode}):\n{proc.stderr or proc.stdout}"
            )

    def _blocked(self, entry, tc):
        """(status, reason) if `entry` cannot be compiled here, else None."""
        problem = self.tree.problem()
        if problem:
            return problem
        if tc.problem:
            return "fail", tc.problem
        if entry.get("toolchain") == "tdm":
            flags = self.tree.flags(tc) if tc.hipcxx else []
            no_tdm = tc.tdm_missing(self.workdir, flags)
            if no_tdm:
                msg = (
                    f"no TDM toolchain for {TDM_ARCH} ({no_tdm}), so Tma* compiles to LD: "
                    "set RCCL_ISA_TDM_ROCM_PATH to a ROCm with amd_gfx1250_TDM.h"
                )
                return ("fail" if TDM_REQUIRED else "skip"), msg
        elif not tc.hipcxx:
            return "skip", "no HIP compiler: configure RCCL, or set HIPCXX or ROCM_PATH"
        return None

    def _source(self, golden, entry, tu):
        kind, name = next(iter(tu.items()))
        if kind == "source":
            return os.path.join(os.path.dirname(golden.path), name)
        if kind == "gensrc":
            return os.path.join(self.tree.gensrc, name)
        return os.path.join(self._symk_dir(entry), name + ".cpp")

    def _symk_dir(self, entry):
        targets = params(entry)["symk_gpu_targets"]
        return os.path.join(self.workdir, "symk_gensrc." + targets.replace(";", "_"))

    def _asm_path(self, tc, arch, src):
        """The .s path for `src`: its basename and a hash of its path, as TUs may share a basename."""
        tag = hashlib.sha1(src.encode(), usedforsecurity=False).hexdigest()[:8]
        name = f"{os.path.basename(src)}.{tag}.s"
        return os.path.join(self.workdir, tc.name, arch, name)

    def _compile(self, job):
        tc, arch, src = job
        out = self._asm_path(tc, arch, src)
        os.makedirs(os.path.dirname(out), exist_ok=True)
        flags = self.tree.flags(tc)
        rc, asm, log = run_compile(tc.command(arch, "-S", *flags, "-o", out, src), out)
        if rc == 0 and is_ir(asm):
            ir = out[: -len(".s")] + ".ll"
            os.replace(out, ir)
            rc, asm, more = run_compile(tc.codegen_command(arch, flags, out, ir), out)
            log += more
        return rc, asm, log

    def run(
        self,
        goldens: list[Golden],
        arches: list[str] | None = None,
        update: bool = False,
    ) -> list[Result]:
        """[Result] per entry of `goldens`; with `update`, rewrites the recorded values."""
        if self.workdir is None:
            with tempfile.TemporaryDirectory() as tmp:
                self.workdir = tmp
                try:
                    return self.run(goldens, arches, update)
                finally:
                    self.workdir = None
        os.makedirs(self.workdir, exist_ok=True)
        plans, jobs, symk = [], {}, {}
        for golden in goldens:
            for entry in golden.entries:
                tc = self.tdm if entry.get("toolchain") == "tdm" else self.default
                result = Result(golden, entry, tc)
                todo = [a for a in entry["arches"] if not arches or a in arches]
                if not todo:
                    continue
                blocked = self._blocked(entry, tc)
                if blocked:
                    result.add(*blocked)
                    todo = []
                work = [(a, tus, ks) for a in todo for tus, ks in units(entry)]
                for arch, tus, _ in work:
                    for tu in tus:
                        jobs[(tc, arch, self._source(golden, entry, tu))] = None
                if any("symk_gensrc" in tu for _, tus, _ in work for tu in tus):
                    symk[self._symk_dir(entry)] = params(entry)["symk_gpu_targets"]
                plans.append((result, work))
        for out, targets in sorted(symk.items()):
            self._generate(out, targets)
        with ThreadPoolExecutor(self.jobs) as pool:
            jobs = dict(zip(jobs, pool.map(self._compile, jobs)))
        for result, work in plans:
            self._check(result, work, jobs, update)
        return [result for result, _ in plans]

    def _check(self, result, work, compiled, update):
        entry, tc = result.entry, result.toolchain
        recorded = [m for m, p in entry["checks"].items() if isinstance(p, str)]
        golden = entry.get("golden", {})
        section = golden.get(tc.key)
        record = f"record with:\n  {self.regenerate_command(result)}"
        if recorded and work and (tc.key is None or not (golden or update)):
            why = "nothing recorded yet"
            if tc.key is None:
                why = f"cannot tell the ROCm version of {tc.hipcxx}: set ROCM_PATH"
            result.add("fail", f"{why}; {record}")
            return
        if recorded and work and section is None and not update:
            checks = ", ".join(recorded)
            why = " and RCCL_ISA_REQUIRE_RECORDED=1" if REQUIRE_RECORDED else ""
            result.add(
                "fail" if REQUIRE_RECORDED else "skip",
                f"no golden for ROCm {tc.key}{why}, so {checks} not checked; {record}",
            )
        new, broken, limits = {}, set(), params(entry)
        for arch, tus, kernels in work:
            asms = []
            for tu in tus:
                rc, asm, log = compiled[
                    (tc, arch, self._source(result.golden, entry, tu))
                ]
                if rc:
                    result.add("fail", f"{arch}: {tu} failed to compile:\n{log}")
                    broken.add(arch)
                asms.append(asm)
            for spec in kernels:
                found = {}
                for asm in reversed(asms):
                    found.update(
                        {
                            n: (asm, s)
                            for n, s in asm_metrics.find_functions(asm, spec).items()
                        }
                    )
                if not found and all(asms):
                    msg = f"{arch}: no function matches {spec!r} in {tus}; compiled out or renamed?"
                    result.add("fail", msg)
                for name, (asm, sym) in sorted(found.items()):
                    values, evidence = asm_metrics.kernel_metrics(
                        asm, sym, limits["min_loop_stores"], limits["serial_group"]
                    )
                    result.metrics.setdefault(arch, {})[name] = values
                    new.setdefault(arch, {})[name] = {k: values[k] for k in recorded}
                    gold = (section or {}).get(arch, {}).get(name, {})
                    for metric, policy in entry["checks"].items():
                        if isinstance(policy, str) and (update or section is None):
                            continue
                        value = values[metric]
                        ok, want = check(policy, value, gold.get(metric))
                        if not ok:
                            self._fail(
                                result, arch, name, metric, value, want, evidence
                            )
        # A recorded kernel that no glob matches any more, e.g. avg gone while sum keeps
        # ReduceScatter_LD_* alive, is not checked: fail until --update drops it.
        if recorded and section and not update:
            for arch in sorted({a for a, _, _ in work} - broken):
                measured = result.metrics.get(arch, {})
                for name in sorted(set(section.get(arch, {})) - set(measured)):
                    msg = f"{arch} (ROCm {tc.key}) {name}: in the golden, but no kernels glob "
                    msg += "matches it (renamed or compiled out?), so it is not checked"
                    result.update_command = self.regenerate_command(result)
                    result.add("fail", msg)
        if update and recorded and new and tc.key:
            old = entry.get("golden", {}).get(tc.key, {})
            for arch in sorted(broken & set(new)):
                result.messages.append(
                    f"--update kept the {arch} golden (ROCm {tc.key}): a compile failed"
                )
            new = {
                a: dict(sorted(k.items())) for a, k in new.items() if a not in broken
            }
            for arch, kernels in new.items():
                for name in sorted(set(old.get(arch, {})) - set(kernels)):
                    result.messages.append(
                        f"--update removed {arch} (ROCm {tc.key}) {name}: no longer measured"
                    )
                for name, values in kernels.items():
                    for metric, value in values.items():
                        self._warn_loosened(result, arch, name, metric, value, old)
            if new:
                entry.setdefault("golden", {}).setdefault(tc.key, {}).update(new)
                ordered = sorted(entry["golden"].items(), key=_version_order)
                entry["golden"] = dict(ordered)
                entry["golden"][tc.key] = dict(sorted(entry["golden"][tc.key].items()))

    def _warn_loosened(self, result, arch, kernel, metric, value, old):
        """Warn when --update lowers a floor or raises a ceiling: it no longer gates that change."""
        was = old.get(arch, {}).get(kernel, {}).get(metric)
        policy = result.entry["checks"][metric]
        if was is None or value is None:
            return
        if (policy == "floor" and value < was) or (policy == "ceiling" and value > was):
            result.messages.append(
                f"warning: --update moved the {metric} {policy} of {arch} (ROCm "
                f"{result.toolchain.key}) {kernel} from {was} to {value}; commit it only if intended"
            )

    def _fail(self, result, arch, kernel, metric, actual, want, evidence):
        rocm = f"ROCm {result.toolchain.key}"
        msg = f"{arch} ({rocm}) {kernel}: {metric} = {actual}, expected {want}"
        msg += _sample(evidence.get(metric, []))
        if "golden" in want:
            result.update_command = self.regenerate_command(result)
        result.add("fail", msg)


def _version_order(item):
    return tuple(int(x) if x.isdigit() else 0 for x in item[0].split("."))


def golden_path(name: str) -> str | None:
    """The golden file `name` names: a .json path, or a file name or stem in goldens/."""
    for path in (
        name,
        os.path.join(GOLDEN_DIR, name),
        os.path.join(GOLDEN_DIR, name + ".json"),
    ):
        if path.endswith(".json") and os.path.isfile(path):
            return path
    if name.endswith(".json"):
        raise SystemExit(f"no golden file {name} (nor in {GOLDEN_DIR})")
    return None


def golden_files(names: list[str]) -> list[Golden]:
    """Golden objects for golden files (see golden_path) or entry names (default: every file)."""
    files = sorted(os.listdir(GOLDEN_DIR)) if os.path.isdir(GOLDEN_DIR) else []
    all_paths = [os.path.join(GOLDEN_DIR, f) for f in files if f.endswith(".json")]
    found = {n: golden_path(n) for n in names}
    paths = [p for p in found.values() if p] or all_paths
    goldens = [Golden(p) for p in paths]
    # GuardTest registers a test per entry: no entry would make the guards pass checking nothing.
    if not any(g.entries for g in goldens):
        raise SystemExit(f"no golden entries in {', '.join(paths) or GOLDEN_DIR}")
    seen = [e["name"] for g in goldens for e in g.entries]
    if len(seen) != len(set(seen)):
        raise ValueError(f"entry names must be unique: {sorted(seen)}")
    wanted = [n for n, p in found.items() if not p]
    if wanted:
        for g in goldens:
            g.entries = [e for e in g.entries if e["name"] in wanted]
        if not any(g.entries for g in goldens):
            raise SystemExit(f"no entry named {', '.join(wanted)}")
    return goldens


def measure(
    tu: dict | list[dict],
    kernels: list[str],
    arch: str,
    toolchain: str = "default",
    build: str | None = None,
) -> dict[str, dict]:
    """{kernel name: metrics} for globs `kernels` in `tu` (e.g. {"symk_gensrc": "..."})."""
    entry = {
        "name": "measure",
        "tu": tu,
        "kernels": kernels,
        "arches": [arch],
        "checks": {},
    }
    if toolchain == "tdm":
        entry["toolchain"] = "tdm"
    (result,) = Runner(Tree(build)).run([Golden("<measure>", [entry])])
    if result.status == "fail":
        raise RuntimeError("\n".join(result.messages))
    return result.metrics.get(arch, {})


def format_metrics(metrics: dict, keys: list[str] | None = None) -> str:
    keys = keys or [k for k, v in metrics.items() if v]
    return " ".join(f"{k}={metrics[k]}" for k in keys)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    p.add_argument(
        "goldens",
        nargs="*",
        help="golden files (path, or name or stem in goldens/) or entry names (default: all)",
    )
    p.add_argument("--arch", action="append", help="only these arches (repeatable)")
    p.add_argument("--update", action="store_true", help="record the measured values")
    p.add_argument("--build-dir", help="RCCL build dir (default: $RCCL_BUILD_DIR)")
    p.add_argument(
        "--jobs", type=int, help="parallel compiles (default: $RCCL_ISA_JOBS)"
    )
    p.add_argument(
        "--json",
        action="store_true",
        help="print all metrics as JSON on stdout, and the report on stderr",
    )
    p.add_argument(
        "--tu", help="measure one TU: source:PATH, gensrc:NAME or symk_gensrc:NAME"
    )
    p.add_argument("--kernel", action="append", help="kernel name glob for --tu")
    p.add_argument(
        "--tdm", action="store_true", help="compile --tu with the TDM toolchain"
    )
    args = p.parse_args(argv)
    runner = Runner(
        Tree(args.build_dir), os.environ.get("RCCL_ISA_TEST_KEEP_DIR"), args.jobs
    )
    if args.tu:
        kind, _, name = args.tu.partition(":")
        if kind == "source":
            name = os.path.abspath(name)
        entry = {"name": "adhoc", "tu": {kind: name}, "kernels": args.kernel or ["*"]}
        entry.update(arches=args.arch or [TDM_ARCH], checks={})
        entry.update({"toolchain": "tdm"} if args.tdm else {})
        goldens = [Golden("<--tu>", [entry])]
    else:
        goldens = golden_files(args.goldens)
    results = runner.run(goldens, args.arch, args.update)
    # With --json, stdout is the JSON document alone.
    out = sys.stderr if args.json else sys.stdout
    if args.json:
        print(dump_json({r.name: r.metrics for r in results}))
    failed = False
    for r in results:
        rocm = f"ROCm {r.toolchain.key}, {r.toolchain.name} toolchain"
        print(f"== {r.name} ({rocm}): {r.status.upper()}", file=out)
        keys = list(r.entry["checks"]) if not args.tu else None
        for arch, kernels in r.metrics.items():
            for name, values in kernels.items():
                if not args.json:
                    print(f"  {arch} {name}: {format_metrics(values, keys)}")
        if r.messages:
            print("  " + r.report().replace("\n", "\n  "), file=out)
        failed |= r.status == "fail"
    if args.update and failed:
        print("goldens not updated: fix the failures above first", file=out)
    elif args.update:
        for g in goldens:
            if os.path.isfile(g.path) and g.save():
                print(f"updated {g.path}", file=out)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
