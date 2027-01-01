# Copyright (c) Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""
Check that rocprof-sys-instrument finds Dyninst's runtime library (libdyninstAPI_RT),
including when only libdyninstAPI_RT.so.<version> exists (pip wheel), and that
"cmake --install" creates the links a rewritten binary needs.
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
from pathlib import Path

import pytest
from conftest import RocprofsysTest

pytestmark = [pytest.mark.dyninst_rt]

RT_LIB = "libdyninstAPI_RT"
ELF_MAGIC = b"\x7fELF"


def find_elf_executable(name: str) -> str:
    """Returns the first ELF executable called name on PATH, following symlinks.

    rocprof-sys-instrument rejects files without NUL bytes as text, and some systems
    ship a text wrapper at /usr/bin/true, so shutil.which() alone is not enough.
    """
    for directory in os.environ.get("PATH", "").split(os.pathsep):
        if not directory:
            continue
        candidate = Path(directory) / name
        if not (candidate.is_file() and os.access(candidate, os.X_OK)):
            continue
        path = candidate.resolve()
        with path.open("rb") as f:
            if f.read(len(ELF_MAGIC)) == ELF_MAGIC:
                return str(path)
    pytest.skip(f"no ELF executable named {name} found on PATH")


def rt_regex(file_name: str) -> str:
    """Matches the line the instrumenter prints with the runtime library it picked."""
    return rf"DYNINST_API_RT: \S*/rocprofiler-systems/{re.escape(file_name)}\s"


def is_numeric_versioned_rt(path: Path) -> bool:
    """Returns True if path is a regular file named libdyninstAPI_RT.so.<numeric>."""
    prefix = f"{RT_LIB}.so."
    if not path.is_file() or not path.name.startswith(prefix):
        return False
    suffix = path.name[len(prefix) :]
    parts = suffix.split(".")
    return bool(parts) and all(part.isdigit() for part in parts)


def find_runtime_library(rocprof_config) -> Path:
    """Returns the runtime library from the build/install under test."""
    lib_dir = rocprof_config.rocprofsys_lib_dir
    search_dirs = (lib_dir, lib_dir / "rocprofiler-systems")
    for directory in search_dirs:
        candidate = directory / f"{RT_LIB}.so"
        if candidate.exists():
            return candidate.resolve()
    for directory in search_dirs:
        if not directory.is_dir():
            continue
        versioned = sorted(p for p in directory.iterdir() if is_numeric_versioned_rt(p))
        if versioned:
            return versioned[-1].resolve()
    pytest.skip("Dyninst runtime library not found")


@pytest.fixture
def prefix(tmp_path, rocprof_config):
    """A copy of the install layout that has no Dyninst runtime library."""

    root = tmp_path / "prefix"
    bin_dir = root / "bin"
    dyninst_dir = root / "lib" / "rocprofiler-systems"
    bin_dir.mkdir(parents=True)
    dyninst_dir.mkdir(parents=True)

    # The install root comes from the executable's location, so it must be a real file
    # here, not a symlink.
    exe = bin_dir / "rocprof-sys-instrument"
    try:
        os.link(rocprof_config.rocprofsys_instrument, exe)
    except OSError:
        shutil.copy2(rocprof_config.rocprofsys_instrument, exe)

    # Link everything else, except the runtime library
    lib_dir = rocprof_config.rocprofsys_lib_dir
    for src, dst in (
        (lib_dir, root / "lib"),
        (lib_dir / "rocprofiler-systems", dyninst_dir),
    ):
        if not src.is_dir():
            continue
        for entry in src.iterdir():
            if entry.name == "rocprofiler-systems":
                continue
            if entry.name.startswith(RT_LIB):
                continue
            (dst / entry.name).symlink_to(entry.resolve())

    return root


def library_path(rocprof_config, root: Path) -> str:
    """LD_LIBRARY_PATH for the test, without the real install's library directories."""

    real_lib = rocprof_config.rocprofsys_lib_dir.resolve()
    skip = {real_lib, real_lib / "rocprofiler-systems"}
    paths = [
        p
        for p in rocprof_config.get_library_path().split(os.pathsep)
        if p and Path(p).resolve() not in skip
    ]
    return os.pathsep.join([str(root / "lib"), *paths])


@pytest.mark.timeout(300)
@pytest.mark.instrument
@pytest.mark.class_name("dyninst-rt-lookup")
class TestDyninstRtLookup(RocprofsysTest):

    def run_instrument(self, rocprof_config, root: Path, instrument_args=(), **kwargs):
        true_cmd = find_elf_executable("true")

        return self.run_test(
            "baseline",
            target="rocprof-sys-instrument",
            command=[
                str(root / "bin" / "rocprof-sys-instrument"),
                *instrument_args,
                "--",
            ],
            run_args=[true_cmd],
            env={"LD_LIBRARY_PATH": library_path(rocprof_config, root)},
            **kwargs,
        )

    @pytest.mark.parametrize(
        "usable, unusable, expected",
        [
            pytest.param(
                "libdyninstAPI_RT.so.13.0",
                None,
                "libdyninstAPI_RT.so.13.0",
                id="versioned_only",
            ),
            # As text "9.0" sorts after "13.0"; the older file is empty and unloadable.
            pytest.param(
                "libdyninstAPI_RT.so.13.0",
                "libdyninstAPI_RT.so.9.0",
                "libdyninstAPI_RT.so.13.0",
                id="newest_version",
            ),
            pytest.param(
                "libdyninstAPI_RT.so",
                None,
                "libdyninstAPI_RT.so",
                id="unversioned",
            ),
            # .debug/.bak/.rpmsave files share the prefix and must not beat the real
            # library (they used to parse as version 13.0.0.0).
            pytest.param(
                "libdyninstAPI_RT.so.13.0.0",
                (
                    "libdyninstAPI_RT.so.13.0.0.debug",
                    "libdyninstAPI_RT.so.13.0.0.bak",
                    "libdyninstAPI_RT.so.13.0.0.orig",
                    "libdyninstAPI_RT.so.13.0.0.rpmsave",
                    "libdyninstAPI_RT.so.",
                ),
                "libdyninstAPI_RT.so.13.0.0",
                id="ignores_non_numeric_suffix",
            ),
        ],
    )
    def test(self, rocprof_config, prefix, usable, unusable, expected):
        dyninst_dir = prefix / "lib" / "rocprofiler-systems"
        (dyninst_dir / usable).symlink_to(find_runtime_library(rocprof_config))
        if isinstance(unusable, str):
            unusable = (unusable,)
        for name in unusable or ():
            (dyninst_dir / name).touch()

        result = self.run_instrument(rocprof_config, prefix, fail_on_not_found=True)
        self.assert_regex(
            result, pass_regex=[rt_regex(expected)], fail_regex=[r"FatalError"]
        )

    def test_prefers_soname_over_full_version(self, rocprof_config, prefix):
        # When both the SONAME symlink (.so.13.0) and the full-version file (.so.13.0.0)
        # exist without plain .so, prefer the shorter SONAME link so -o DT_NEEDED matches.
        dyninst_dir = prefix / "lib" / "rocprofiler-systems"
        full_ver = dyninst_dir / f"{RT_LIB}.so.13.0.0"
        soname = dyninst_dir / f"{RT_LIB}.so.13.0"
        full_ver.symlink_to(find_runtime_library(rocprof_config))
        soname.symlink_to(full_ver.name)

        result = self.run_instrument(rocprof_config, prefix, fail_on_not_found=True)
        self.assert_regex(
            result,
            pass_regex=[rt_regex(f"{RT_LIB}.so.13.0")],
            fail_regex=[r"FatalError"],
        )

    @pytest.mark.parametrize("as_folder", [False, True], ids=["file", "folder"])
    def test_dyninst_rt_option(self, rocprof_config, prefix, tmp_path, as_folder):
        # --dyninst-rt must win over a library in the default paths (this one is empty).
        (prefix / "lib" / "rocprofiler-systems" / f"{RT_LIB}.so").touch()

        good_dir = tmp_path / "good"
        good_dir.mkdir()
        good = good_dir / f"{RT_LIB}.so"
        good.symlink_to(find_runtime_library(rocprof_config))

        result = self.run_instrument(
            rocprof_config,
            prefix,
            instrument_args=["--dyninst-rt", str(good_dir if as_folder else good)],
            fail_on_not_found=True,
        )
        self.assert_regex(
            result,
            pass_regex=[rf"DYNINST_API_RT: {re.escape(str(good))}\s"],
            fail_regex=[r"FatalError"],
        )

    def test_missing(self, rocprof_config, prefix):
        find_runtime_library(rocprof_config)

        # Without any runtime library, Dyninst cannot create the process (error 68)
        result = self.run_instrument(rocprof_config, prefix, fail_on_pass=True)
        self.assert_regex(
            result,
            pass_regex=[r"DYNINST_API_RT: <unknown>", r"FatalError :: 68"],
            use_abort_fail_regex=False,
        )


@pytest.fixture
def installed_prefix(tmp_path, rocprof_config):
    """A prefix whose Dyninst libraries come from "cmake --install --component dyninst"."""

    if rocprof_config.is_installed:
        yield rocprof_config.rocprofsys_build_dir
        return

    build_dir = rocprof_config.rocprofsys_build_dir
    if not (build_dir / "CMakeCache.txt").is_file():
        pytest.skip("not a CMake build tree")

    root = tmp_path / "installed"
    result = subprocess.run(
        [
            shutil.which("cmake") or "cmake",
            "--install",
            str(build_dir),
            "--prefix",
            str(root),
            "--component",
            "dyninst",
        ],
        check=False,
        capture_output=True,
        text=True,
    )
    if result.returncode != 0:
        pytest.fail(f"cmake --install failed:\n{result.stdout}\n{result.stderr}")

    # The tools' RUNPATH has the build lib dir, where the RT links always exist, and
    # rocprof-sys-run adds it to LD_LIBRARY_PATH. Strip it from the copies.
    patchelf = shutil.which("patchelf")
    if not patchelf:
        pytest.skip("patchelf not found")

    build_lib = rocprof_config.rocprofsys_lib_dir.resolve()
    bin_dir = root / "bin"
    bin_dir.mkdir(exist_ok=True)
    for tool in (rocprof_config.rocprofsys_instrument, rocprof_config.rocprofsys_run):
        copy = bin_dir / tool.name
        shutil.copy2(tool, copy)
        runpath = subprocess.run(
            [patchelf, "--print-rpath", str(copy)],
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
        kept = [
            entry
            for entry in runpath.split(":")
            if not entry or "$" in entry or Path(entry).resolve() != build_lib
        ]
        subprocess.run([patchelf, "--set-rpath", ":".join(kept), str(copy)], check=True)

    lib_dir = rocprof_config.rocprofsys_lib_dir
    for src, dst in (
        (lib_dir, root / "lib"),
        (lib_dir / "rocprofiler-systems", root / "lib" / "rocprofiler-systems"),
    ):
        if not src.is_dir():
            continue
        for entry in src.iterdir():
            if entry.name == "rocprofiler-systems":
                continue
            if entry.name.startswith(RT_LIB):
                continue
            target = dst / entry.name
            if target.is_symlink() or target.exists():
                continue
            real = entry.resolve()
            if real.is_file():
                try:
                    os.link(real, target)
                    continue
                except OSError:
                    pass
            target.symlink_to(real)

    yield root
    shutil.rmtree(root, ignore_errors=True)


@pytest.mark.timeout(300)
@pytest.mark.instrument
@pytest.mark.class_name("dyninst-rt-install")
class TestDyninstRtInstall(RocprofsysTest):

    def rewrite_and_run(self, rocprof_config, root: Path, tmp_path, **kwargs):
        true_cmd = find_elf_executable("true")

        env = {"LD_LIBRARY_PATH": library_path(rocprof_config, root)}
        rewritten = tmp_path / "true.inst"

        self.run_test(
            "baseline",
            target="rocprof-sys-instrument",
            command=[str(root / "bin" / "rocprof-sys-instrument"), "-o", str(rewritten)],
            run_args=["--", true_cmd],
            env=env,
            fail_on_not_found=True,
        )

        # The test's LD_LIBRARY_PATH has <prefix>/lib but not lib/rocprofiler-systems.
        # Because rocprof-sys-instrument resolves the .so symlink to the SONAME file,
        # ld.so resolves libdyninstAPI_RT from the absolute DT_NEEDED path alone.
        # Run the rewritten binary directly first: rocprof-sys-dl intentionally exits 1
        # asking for rocprof-sys-run, which proves ld.so loaded libdyninstAPI_RT without
        # needing rocprof-sys-run to touch LD_LIBRARY_PATH (a loader failure exits 127).
        direct = self.run_test(
            "baseline",
            target=str(rewritten),
            command=[str(rewritten)],
            env=env,
            fail_on_pass=True,
        )
        self.assert_regex(
            direct,
            pass_regex=[r"rocprof-sys-run"],
            fail_regex=[r"cannot open shared object file"],
            use_abort_fail_regex=False,
        )

        return self.run_test(
            "baseline",
            target="rocprof-sys-run",
            command=[str(root / "bin" / "rocprof-sys-run"), "--"],
            run_args=[str(rewritten)],
            env=env,
            fail_on_not_found=True,
            **kwargs,
        )

    def test_layout(self, rocprof_config, installed_prefix):
        lib_dir = installed_prefix / "lib"
        real_dir = lib_dir / "rocprofiler-systems"

        if rocprof_config.is_installed:
            # Installed trees include pip wheels, which may keep only the SONAME file
            # (e.g. libdyninstAPI_RT.so.13.0) without the unversioned .so symlink.
            versioned = (
                sorted(p for p in real_dir.iterdir() if is_numeric_versioned_rt(p))
                if real_dir.is_dir()
                else []
            )
            if not versioned:
                pytest.fail(f"no versioned {RT_LIB} file in {real_dir}")
        else:
            real = sorted(real_dir.glob(f"{RT_LIB}.so.*.*.*"))
            if not real or not real[0].is_file() or real[0].is_symlink():
                pytest.fail(f"no real {RT_LIB} file in {real_dir}")

            link = real_dir / f"{RT_LIB}.so"
            if not link.is_symlink():
                pytest.fail(f"{link} is not a symbolic link")

        # Like the other third-party libraries, it is only in lib/rocprofiler-systems,
        # which is also the only place the pip wheel keeps.
        stray = sorted(p.name for p in lib_dir.glob(f"{RT_LIB}*"))
        if stray:
            pytest.fail(f"{lib_dir} must not have {RT_LIB} files, found {stray}")

    def test_ldconfig(self, rocprof_config, installed_prefix):
        if rocprof_config.is_installed:
            pytest.skip("does not modify an existing installation")
        ldconfig = shutil.which("ldconfig") or "/sbin/ldconfig"
        if not os.access(ldconfig, os.X_OK):
            pytest.skip("ldconfig not found")

        # ldconfig creates SONAME links that no package owns, which dangle after removal,
        # so the install must provide its own links.
        lib_dir = installed_prefix / "lib"
        folders = [lib_dir, lib_dir / "rocprofiler-systems"]

        def runtime_entries():
            return {
                str(p): os.readlink(p)
                for folder in folders
                for p in folder.iterdir()
                if p.is_symlink() and p.name.startswith(RT_LIB)
            }

        before = runtime_entries()
        for folder in folders:
            subprocess.run(
                [ldconfig, "-n", str(folder)], capture_output=True, check=False
            )
        after = runtime_entries()
        if after != before:
            pytest.fail(f"ldconfig changed the runtime library links:\n{before}\n{after}")

    def test_rewrite(self, rocprof_config, installed_prefix, tmp_path):
        self.rewrite_and_run(rocprof_config, installed_prefix, tmp_path)
