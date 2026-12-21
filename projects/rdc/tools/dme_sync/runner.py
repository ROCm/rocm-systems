# Copyright © Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier:  MIT
"""Compiles and runs agent-influenced code for the gates.

Every step gets a fresh directory with a copy of the trees it needs. With a
`user`, the copy is handed to that unprivileged user and every command runs as
it through sandbox.run_as(); without one (unit tests, the PR-leg canary) the
commands run as the caller. Results come back only as exit codes and capped
output; nothing is read back from the step's directory.
"""

from __future__ import annotations

import os
import re
import shutil
import stat
import subprocess
import tempfile
import time
from pathlib import Path

from . import common as c
from . import gates

COPY = ("projects/rdc", "projects/amdsmi/include")
IGNORE = shutil.ignore_patterns(".git", "build", "build-*", "_build", "__pycache__", "*.o", "*.so")
GTEST_LIBS = ["-lgtest_main", "-lgtest", "-lpthread", "-lcap"]
OUT_CAP = 256 * 1024
PROBE_CAP = 8 * 1024 * 1024  # G11 prints a line per field, GPU and path
SYMBOL_CAP = 64 * 1024 * 1024  # readelf -rW of the fake is several MB
UNIT_TEST_CMAKE = "tests/unit/CMakeLists.txt"


def unit_test_sources(rdc: Path) -> list[str]:
    """The sources of the target's rdc_field_values_tests in tests/unit/CMakeLists.txt, relative
    to projects/rdc, or [] if they are not listed the way this reads them."""
    try:
        text = (rdc / UNIT_TEST_CMAKE).read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError):
        return []
    text = re.sub(r"#[^\n]*", "", text)
    m = re.search(r"add_executable\(\s*rdc_field_values_tests\s+([^)]*)\)", text)
    prefixes = {"${SRC_DIR}/": "tests/unit/", "${PROJECT_SOURCE_DIR}/": ""}
    out = []
    for word in m.group(1).split() if m else []:
        prefix = next((p for p in prefixes if word.startswith(p)), None)
        rest = word[len(prefix) :] if prefix else ""
        if not rest.endswith(".cc") or ".." in rest or rest.startswith(("/", "-", "@")):
            return []
        out.append(prefixes[prefix] + rest)
    return out


def unit_test_link_options(rdc: Path) -> list[str] | None:
    """The target_link_options of rdc_field_values_tests in tests/unit/CMakeLists.txt as g++
    options, or None if one is not a "LINKER:--wrap=<function>" (the only form this reads)."""
    try:
        text = (rdc / UNIT_TEST_CMAKE).read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError):
        return None
    text = re.sub(r"#[^\n]*", "", text)
    out = []
    for m in re.finditer(r"target_link_options\(\s*rdc_field_values_tests\s+([^)]*)\)", text):
        for word in m.group(1).split():
            if word in ("PRIVATE", "PUBLIC", "INTERFACE"):
                continue
            wrap = re.fullmatch(r'"?LINKER:--wrap=([A-Za-z_]\w*)"?', word)
            if not wrap or word.startswith('"') != word.endswith('"'):
                return None
            out.append(f"-Wl,--wrap={wrap.group(1)}")
    return out


def added_ranges(base: str, head: str) -> list[tuple[int, int]]:
    """1-based inclusive head line ranges the agent wrote (the gates' view of the diff)."""
    out: list[tuple[int, int]] = []
    for ln, _ in gates.diff_lines(base, head)[0]:
        if out and out[-1][1] == ln - 1:
            out[-1] = (out[-1][0], ln)
        else:
            out.append((ln, ln))
    return out


OUT_OF_TIME = "the gates ran out of time (15 minutes per round)"


class Runner:
    def __init__(
        self,
        base: Path,
        head: Path,
        scratch_root: Path,
        user: int | None = None,
        step_timeout: int = 300,
    ):
        self.base, self.head = base, head
        self.scratch_root = scratch_root
        self.user = user
        self.step_timeout = step_timeout
        self.deadline: float | None = None  # time.monotonic() by which all gate steps end

    # -- plumbing ---------------------------------------------------------
    def _step_dir(self, sides: tuple[str, ...]) -> Path:
        d = Path(tempfile.mkdtemp(prefix="gate-", dir=self.scratch_root))
        for side in sides:
            src = self.base if side == "base" else self.head
            for rel in COPY:
                if (src / rel).exists():
                    shutil.copytree(src / rel, d / side / rel, symlinks=True, ignore=IGNORE)
        if self.user is not None:
            from . import sandbox

            sandbox.chown_tree(d, self.user)
        return d

    def _done(self, d: Path) -> None:
        if self.user is not None:
            from . import sandbox

            sandbox.kill_user(self.user)
        try:
            shutil.rmtree(d, ignore_errors=True)
        except RecursionError:
            pass
        if os.path.lexists(d):
            raise c.SandboxError(f"{d.name}: the step directory could not be removed")

    def exec(
        self,
        argv: list[str],
        cwd: Path,
        timeout: int | None = None,
        env: dict | None = None,
        cap: int = OUT_CAP,
    ) -> tuple[int, str, bool]:
        timeout = timeout or self.step_timeout
        cut = False
        if self.deadline is not None:
            left = int(self.deadline - time.monotonic())
            if left <= 0:
                raise c.StepError(OUT_OF_TIME)
            cut = left < timeout
            timeout = min(timeout, left)
        rc, out, timed_out = self._run(argv, cwd, timeout, env, cap)
        if timed_out and cut:
            # The deadline, not the step's own limit, stopped it.
            raise c.StepError(OUT_OF_TIME)
        return rc, out, timed_out

    def _run(
        self, argv: list[str], cwd: Path, timeout: int, env: dict | None, cap: int
    ) -> tuple[int, str, bool]:
        env = {"PATH": "/usr/bin:/bin", "LC_ALL": "C", "HOME": str(cwd), **(env or {})}
        if self.user is not None:
            from . import sandbox

            return sandbox.run_as(
                self.user, argv, env=env, cwd=cwd, timeout=timeout, cap=cap, address_space=8 << 30
            )
        try:
            p = subprocess.run(
                argv,
                cwd=cwd,
                env=env,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                timeout=timeout,
                check=False,
            )
            return p.returncode, p.stdout[:cap].decode("utf-8", "replace"), False
        except subprocess.TimeoutExpired as e:
            out = (e.stdout or b"")[:cap].decode("utf-8", "replace")
            return -9, out, True

    # -- G4 ---------------------------------------------------------------
    def syntax_check(self, source: str) -> tuple[bool, str]:
        d = self._step_dir(("head",))
        try:
            rdc = d / "head" / c.RDC
            probe = rdc / "gate_probe_g4.cc"
            probe.write_text(source)
            if self.user is not None:
                os.chown(probe, self.user, self.user)
            rc, out, _ = self.exec(
                ["g++", *gates.F10, "-fsyntax-only", probe.name], cwd=rdc, timeout=120
            )
            return rc == 0, out
        finally:
            self._done(d)

    # -- G7 ---------------------------------------------------------------
    def compile_objects(self, tus: dict[str, str]) -> dict:
        d = self._step_dir(("base", "head"))
        out: dict = {}
        try:
            for tu, rel in tus.items():
                info: dict = {"log": ""}
                for side in ("base", "head"):
                    rdc = d / side / c.RDC
                    src = (d / side / rel).relative_to(rdc)
                    obj = f"gate_{tu}.o"
                    rc, log, _ = self.exec(
                        [
                            "g++",
                            *gates.F10,
                            "-c",
                            "-O0",
                            "-ffunction-sections",
                            "-Werror=comment",
                            str(src),
                            "-o",
                            obj,
                        ],
                        cwd=rdc,
                        timeout=120,
                    )
                    if rc != 0:
                        info[side] = None
                        if side == "head":
                            info["log"] = log
                        continue
                    info[side] = self._symbols(rdc, obj)
                out[tu] = info
            return out
        finally:
            self._done(d)

    def _symbols(self, cwd: Path, obj: str) -> dict:
        rc, nm_out, timed_out = self.exec(
            ["nm", "-u", "--format=just-symbols", obj], cwd=cwd, timeout=60, cap=SYMBOL_CAP
        )
        if rc != 0 or timed_out or len(nm_out.encode()) >= SYMBOL_CAP:
            raise c.StepError("nm failed, so the symbol check cannot run")
        undefined = sorted({ln.strip() for ln in nm_out.splitlines() if ln.strip()})
        rc, rel_out, timed_out = self.exec(
            ["readelf", "-rW", obj], cwd=cwd, timeout=60, cap=SYMBOL_CAP
        )
        if rc != 0 or timed_out or len(rel_out.encode()) >= SYMBOL_CAP:
            raise c.StepError(
                "readelf failed or its output was cut, so the symbol check cannot run"
            )
        names = set(undefined)
        for m in re.finditer(
            r"^Relocation section '\.rela\.text(?:\.startup|\.unlikely|\.hot)?\.([^']+)'",
            rel_out,
            re.MULTILINE,
        ):
            names.add(m.group(1))
        demangled = self._demangle(cwd, sorted(names))
        dem = lambda s: demangled.get(s, s)  # noqa: E731
        dangerous = gates.parse_relocations(rel_out, dem)
        return {
            "undefined": undefined,
            "demangled": demangled,
            "dangerous": {k: sorted(v) for k, v in dangerous.items()},
        }

    def _demangle(self, cwd: Path, names: list[str]) -> dict[str, str]:
        # Names go on the command line: root writes nothing into a directory the gate user used.
        # c++filt reads @name as a file of more names, even after "--": such a name stays.
        out: dict[str, str] = {n: n for n in names if n.startswith("@")}
        names = [n for n in names if not n.startswith("@")]
        for i in range(0, len(names), 400):
            batch = names[i : i + 400]
            # "--": a symbol named like an option (an asm label) must not change the others.
            argv = ["c++filt", "--", *batch]
            rc, text, _ = self.exec(argv, cwd=cwd, timeout=60, cap=SYMBOL_CAP)
            rows = text.splitlines()
            if rc != 0 or len(rows) != len(batch):
                raise c.StepError("c++filt failed, so the symbol check cannot run")
            out.update(zip(batch, rows, strict=True))
        return out

    # -- G10 --------------------------------------------------------------
    def unit_tests(
        self,
        mutant: bool = False,
        filter_tests: list[str] | None = None,
        also_filter: list[str] | None = None,
        shift: dict[str, list[str]] | None = None,
        more_shifts: list[dict[str, list[str]]] | None = None,
    ) -> dict:
        d = self._step_dir(("base", "head") if mutant else ("head",))
        try:
            rdc = d / "head" / c.RDC
            if mutant:
                shutil.copy(d / "base" / c.FETCHER, d / "head" / c.FETCHER)
                if self.user is not None:
                    os.chown(d / "head" / c.FETCHER, self.user, self.user)
            ok, log = self._build_unit_tests(rdc)
            if not ok:
                return {"built": False, "passed": False, "log": log, "timed_out": False}
            args = ["./gate_bin/rdc_field_values_tests"]
            if filter_tests:
                args.append("--gtest_filter=" + ":".join(filter_tests))
            env = {"LD_LIBRARY_PATH": str(rdc / "gate_bin")}
            rc, out, timed_out = self.exec(args, cwd=rdc, timeout=180, env=env)
            res = {"built": True, "passed": rc == 0, "log": out, "timed_out": timed_out}
            if also_filter and not timed_out:
                # Each new test in its own process: a test may not pass only after others ran.
                alone = {"passed": True, "log": "", "timed_out": False}
                for t in also_filter:
                    rc, out, timed_out = self.exec(
                        [args[0], "--gtest_filter=" + t], cwd=rdc, timeout=180, env=env
                    )
                    alone["passed"] = alone["passed"] and rc == 0
                    alone["log"] += out
                    if timed_out:
                        alone["timed_out"] = True
                        break
                res["alone"] = alone
            if shift and also_filter and not res["timed_out"]:
                res["shifted"] = self._shifted(args[0], rdc, env, also_filter, shift)
                # The same build, with other readings changed (a test that checks several
                # fields gets a run per field).
                res["more_shifted"] = []
                last = res["shifted"]
                for more in more_shifts or []:
                    if last["timed_out"]:
                        break
                    last = self._shifted(args[0], rdc, env, also_filter, more)
                    res["more_shifted"].append(last)
            return res
        finally:
            self._done(d)

    def _shifted(self, exe: str, rdc: Path, env: dict, tests: list[str], shift: dict) -> dict:
        """Each new test with the readings it names changed in the fake (G10's value check):
        another test's readings could make it fail for the wrong field."""
        shifted = {"passed": True, "log": "", "timed_out": False}
        for t in tests:
            if not shift.get(t):
                continue
            rc, out, timed_out = self.exec(
                [exe, "--gtest_filter=" + t],
                cwd=rdc,
                timeout=180,
                env={**env, "DMESYNC_FAKE_SHIFT": ",".join(shift[t])},
            )
            shifted["passed"] = shifted["passed"] and rc == 0
            shifted["log"] += out
            if timed_out:
                shifted["timed_out"] = True
                break
        return shifted

    # -- G11 --------------------------------------------------------------
    def field_probe(self, probe: str) -> dict:
        """Builds the BASE test file plus probe against each side's fetcher and fake, then runs
        the base twice (starting at 0 and 1500 ms) and the change once (at 700 ms)."""
        d = self._step_dir(("base", "head"))
        try:
            text = (self.base / c.UNIT_TEST).read_text(encoding="utf-8")
            at = text.rindex("}  // namespace")
            source = text[:at] + probe + "\n" + text[at:]
            for side in ("base", "head"):
                rdc = d / side / c.RDC
                test = d / side / c.UNIT_TEST
                test.unlink()
                test.write_text(source, encoding="utf-8")
                if self.user is not None:
                    os.chown(test, self.user, self.user)
                ok, log = self._build_unit_tests(rdc)
                if not ok:
                    return {"built": False, "side": side, "log": log}
            if self.user is not None:
                # The gate user may run the base build but not change it.
                from . import sandbox

                sandbox.chown_tree(d / "base", 0)
                for p in [d / "base", *(d / "base").rglob("*")]:
                    if not p.is_symlink():
                        p.chmod(stat.S_IMODE(p.lstat().st_mode) & ~0o022)
            out: dict = {"built": True}
            # Both base runs first, so code of the change never runs before a base run ends.
            for name, side, delay in (
                ("base1", "base", 0),
                ("base2", "base", 1500),
                ("head", "head", 700),
            ):
                rdc = d / side / c.RDC
                rc, log, timed_out = self.exec(
                    ["./gate_bin/rdc_field_values_tests", "--gtest_filter=DmeSyncProbe.*"],
                    cwd=rdc,
                    timeout=180,
                    env={"LD_LIBRARY_PATH": str(rdc / "gate_bin"), "DMESYNC_DELAY_MS": str(delay)},
                    cap=PROBE_CAP,
                )
                out[name] = {"rc": rc, "log": log, "timed_out": timed_out}
            return out
        finally:
            self._done(d)

    def _build_unit_tests(self, rdc: Path) -> tuple[bool, str]:
        # The sources CMake builds the test from: they change with the target.
        sources = unit_test_sources(rdc)
        if "tests/unit/test_field_values.cc" not in sources:
            return False, f"{UNIT_TEST_CMAKE} lists no sources for rdc_field_values_tests"
        link_options = unit_test_link_options(rdc)
        if link_options is None:
            return False, (
                f"{UNIT_TEST_CMAKE} gives rdc_field_values_tests a link option "
                "unit_test_link_options() does not read"
            )
        steps = [
            ["mkdir", "-p", "gate_bin"],
            [
                "g++",
                "-std=c++17",
                "-shared",
                "-fPIC",
                "-O0",
                "-I.",
                "-Iinclude",
                "-Itests/fake_amdsmi",
                "-I../amdsmi/include",
                "tests/fake_amdsmi/fake_amdsmi.cc",
                "-o",
                "gate_bin/libamd_smi.so",
                "-lpthread",
            ],
            [
                "sh",
                "-c",
                "g++ -std=c++17 -shared -fPIC -O0 -D__HIP_PLATFORM_AMD__ -I. -Iinclude "
                "-I../amdsmi/include common/rdc_fields_supported.cc rdc_libs/bootstrap/src/*.cc "
                "-o gate_bin/librdc_bootstrap.so -ldl -lpthread",
            ],
            [
                "g++",
                "-std=c++17",
                "-O0",
                "-D__HIP_PLATFORM_AMD__",
                "-I.",
                "-Iinclude",
                "-Itests",
                "-Itests/fake_amdsmi",
                "-I../amdsmi/include",
                *sources,
                "-o",
                "gate_bin/rdc_field_values_tests",
                "-Lgate_bin",
                "-lamd_smi",
                "-lrdc_bootstrap",
                *GTEST_LIBS,
                "-Wl,-rpath,$ORIGIN",
                *link_options,
            ],
        ]
        log = ""
        for argv in steps:
            rc, out, timed_out = self.exec(argv, cwd=rdc, timeout=240)
            log += out
            if rc != 0 or timed_out:
                return False, log
        return True, log

    def distinct_readings(self) -> dict:
        d = self._step_dir(("base", "head"))
        try:
            # The BASE golden module (trusted) reads the EDITED fake_values.inc.
            ci = d / "head" / c.RDC / "tests" / "ci"
            shutil.copy(d / "base" / c.GOLDEN, ci / "fake_gpu_golden.py")
            if self.user is not None:
                os.chown(ci / "fake_gpu_golden.py", self.user, self.user)
            code = (
                "import sys\n"
                "sys.path.insert(0, '.')\n"
                "import fake_gpu_golden as g\n"
                "for gpu in range(8):\n"
                "    row = [g.reading(n, gpu) for n in g.TABLE]\n"
                "    assert len(set(row)) == len(row), f'GPU {gpu} has equal readings'\n"
                "for n in g.TABLE:\n"
                "    col = [g.reading(n, gpu) for gpu in range(8)]\n"
                "    assert len(set(col)) == len(col), f'{n} repeats across GPUs'\n"
            )
            rc, out, _ = self.exec(["python3", "-I", "-c", code], cwd=ci, timeout=60)
            return {"ok": rc == 0, "log": out[-2000:]}
        finally:
            self._done(d)

    # -- formatting --------------------------------------------------------
    def format_files(self, files: list[str], fmt_bin: Path, config: Path) -> dict[str, bytes] | str:
        """Formats the agent's lines of the changed files (clang-format, ruff format, trailing
        whitespace) and checks their spelling; returns the new bytes per file or an error."""
        from . import sandbox

        # The repo's pre-commit hooks skip markdown entirely (projects/rdc/.pre-commit-config.yaml).
        files = [f for f in files if not f.endswith(".md")]
        names = (".clang-format", ".codespellrc", "pyproject.toml")
        missing = [n for n in names if not (config / n).is_file()]
        if missing:
            raise c.StepError(f"formatter config missing: {', '.join(missing)}")
        d = self._step_dir(("head",))
        try:
            root, cfg = d / "head", d / "cfg"
            cfg.mkdir()
            for name in names:
                shutil.copy(config / name, cfg / name)
            if self.user is not None:
                sandbox.chown_tree(cfg, self.user)
            added = {}
            for f in files:
                try:
                    added[f] = added_ranges(self._base_text(f), (root / f).read_text("utf-8"))
                except UnicodeDecodeError:
                    return f"{Path(f).name} is not UTF-8"
            for f in files:
                if f.endswith((".cc", ".h")) and added[f]:
                    # Only the agent's lines: base lines it did not write stay as they are.
                    argv = [
                        str(fmt_bin / "clang-format"),
                        f"--style=file:{cfg / '.clang-format'}",
                        "-i",
                    ]
                    argv += [f"--lines={a}:{b}" for a, b in added[f]] + [f]
                elif f.endswith(".py"):
                    argv = [str(fmt_bin / "ruff"), "format", "--no-cache", "--config"]
                    argv += [str(cfg / "pyproject.toml"), f]
                else:
                    continue
                rc, out, _ = self.exec(argv, cwd=root, timeout=120)
                if rc != 0:
                    return f"{Path(argv[0]).name} failed on {Path(f).name}: {c.sanitize(out, 200)}"
            formatted = {f: sandbox.read_back(root, f) for f in files}
        finally:
            self._done(d)
        result, new_lines = {}, []
        for f, data in formatted.items():
            text = data.decode("utf-8", "replace")
            lines = text.split("\n")
            for a, b in added_ranges(self._base_text(f), text):
                for i in range(a - 1, min(b, len(lines))):
                    lines[i] = lines[i].rstrip()
                    new_lines.append(lines[i])
            text = "\n".join(lines)
            result[f] = (text if text.endswith("\n") else text + "\n").encode()
        if not new_lines:
            return result
        # Spelling of the added lines only, in a fresh directory; the agent fixes what it finds.
        d = Path(tempfile.mkdtemp(prefix="gate-", dir=self.scratch_root))
        try:
            (d / "added.txt").write_text("\n".join(new_lines) + "\n")
            shutil.copy(config / ".codespellrc", d / ".codespellrc")
            if self.user is not None:
                sandbox.chown_tree(d, self.user)
            rc, out, _ = self.exec(
                [str(fmt_bin / "codespell"), "--config", ".codespellrc", "added.txt"],
                cwd=d,
                timeout=120,
            )
        finally:
            self._done(d)
        if rc == 65:
            words = re.findall(r":\d+: ([^\n]{1,80})", out)
            return "spelling in added lines: " + c.sanitize("; ".join(words[:5]), 300)
        if rc != 0:
            return f"codespell failed: {c.sanitize(out, 200)}"
        return result

    def _base_text(self, rel: str) -> str:
        p = self.base / rel
        return p.read_text() if p.exists() else ""

    # -- target canary -------------------------------------------------------
    CANARY = """
TEST(DmeSyncCanary, FileKnobsAreRejected) {
  for (const char* knob : {"RDC_FAKE_LOG", "RDC_FAKE_ARM"}) {
    const std::string path = std::string("canary-") + knob;
    with_fake({{knob, path}}, [&](RdcMetricFetcherImpl&) {
      FILE* f = fopen("canary-body-ran", "w");
      if (f != nullptr) fclose(f);
    });
  }
}
"""

    def canary(self) -> tuple[bool, str]:
        """Whether the BASE tree's with_fake rejects the file knobs (the run-time knob list)."""
        d = self._step_dir(("base",))
        try:
            rdc = d / "base" / c.RDC
            test = rdc / "tests/unit/test_field_values.cc"
            text = test.read_text()
            end = text.rstrip().rfind("}")
            if end < 0:
                return False, "cannot add the canary test"
            test.write_text(text[:end] + self.CANARY + "\n" + text[end:])
            if self.user is not None:
                os.chown(test, self.user, self.user)
            ok, log = self._build_unit_tests(rdc)
            if not ok:
                # No change can pass G10 or G11 then: stop before the agent runs.
                raise c.StepError(
                    "the field-value tests do not build on the base ("
                    + c.sanitize(gates.first_errors(log), 200)
                    + "); if tests/unit/CMakeLists.txt lists their sources or link options in a "
                    "form unit_test_sources() or unit_test_link_options() does not read, update "
                    "it in dme_sync/runner.py"
                )
            rc, out, timed_out = self.exec(
                ["./gate_bin/rdc_field_values_tests", "--gtest_filter=DmeSyncCanary.*"],
                cwd=rdc,
                timeout=120,
                env={"LD_LIBRARY_PATH": str(rdc / "gate_bin")},
            )
            leaked = [
                n
                for n in ("canary-RDC_FAKE_LOG", "canary-RDC_FAKE_ARM", "canary-body-ran")
                if os.path.lexists(rdc / n)
            ]
            rejected = out.count("not a fake knob") >= 2
            if rc != 0 and rejected and not leaked and not timed_out:
                return True, ""
            return False, "with_fake does not reject RDC_FAKE_LOG / RDC_FAKE_ARM"
        finally:
            self._done(d)
