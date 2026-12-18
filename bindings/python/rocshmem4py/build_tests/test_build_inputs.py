"""GPU-free tests for the binding build contract in setup.py and CMakeLists.txt.

Outside tests/ because tests/conftest.py initializes rocSHMEM. The wheel test
needs nanobind, cmake, readelf, nm and a rocSHMEM install that setup.py
would find; it is skipped without them, or fails if
ROCSHMEM4PY_REQUIRE_WHEEL_BUILD_TESTS=1.

Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
"""

import importlib.util
import os
import re
import shutil
import subprocess
import sys
import sysconfig
from types import SimpleNamespace
from unittest.mock import Mock
import zipfile
from pathlib import Path

import pytest

try:
    from packaging.requirements import Requirement
except ImportError:  # setuptools < 71
    from setuptools.extern.packaging.requirements import Requirement

PROJECT_DIR = Path(__file__).resolve().parents[1]
INPUTS = (
    "ROCSHMEM4PY_VERSION_SUFFIX",
    "ROCM_SDK_VERSION",
)
SDK_VERSION = "10.1.0.dev0+0123abcdef"
REQUIREMENT = f"rocm[libraries]=={SDK_VERSION}"
BASE_VERSION = re.search(
    r'BASE_VERSION = "([^"]+)"', (PROJECT_DIR / "setup.py").read_text()
).group(1)


def _copy_project(tmp_path):
    dst = tmp_path / "src"
    shutil.copytree(
        PROJECT_DIR,
        dst,
        ignore=shutil.ignore_patterns(
            "build", "dist", "*.egg-info", "tests", "build_tests"
        ),
    )
    return dst


def _env(**inputs):
    env = {k: v for k, v in os.environ.items() if k not in INPUTS}
    env.update(inputs)
    return env


def _headers(metadata, name):
    header = metadata.split("\n\n", 1)[0]
    return [
        line.split(":", 1)[1].strip()
        for line in header.splitlines()
        if line.startswith(name + ":")
    ]


def _requires(metadata):
    # Older wheel versions write "name (>=1)"; compare the normalized form.
    return [str(Requirement(r)) for r in _headers(metadata, "Requires-Dist")]


def _metadata(tmp_path, **inputs):
    """Run the PEP 517 metadata hook, which evaluates setup.py without building."""
    out = tmp_path / "metadata"
    out.mkdir()
    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys; from setuptools import build_meta as b; b.prepare_metadata_for_build_wheel(sys.argv[1])",
            str(out),
        ],
        cwd=_copy_project(tmp_path),
        env=_env(**inputs),
        capture_output=True,
        text=True,
        check=False,
    )
    files = list(out.glob("*.dist-info/METADATA"))
    return proc, files[0].read_text() if files else ""


@pytest.mark.parametrize(
    "suffix, version",
    [
        ("+rocm7.10.0", f"{BASE_VERSION}+rocm7.10.0"),
        # TheRock's dev-build suffix, passed through unchanged; pip normalizes it.
        (
            "+devrocm10.1.0.dev0-0123abcdef",
            f"{BASE_VERSION}+devrocm10.1.0.dev0.0123abcdef",
        ),
    ],
)
def test_version_suffix(tmp_path, suffix, version):
    proc, metadata = _metadata(tmp_path, ROCSHMEM4PY_VERSION_SUFFIX=suffix)
    assert proc.returncode == 0, proc.stderr
    assert _headers(metadata, "Version") == [version]


def test_sdk_version_adds_runtime_requirement(tmp_path):
    proc, metadata = _metadata(tmp_path, ROCM_SDK_VERSION=SDK_VERSION)
    assert proc.returncode == 0, proc.stderr
    requires = _requires(metadata)
    assert REQUIREMENT in requires
    assert any("extra ==" in req for req in requires)


def test_sdk_version_is_canonicalized(tmp_path):
    proc, metadata = _metadata(tmp_path, ROCM_SDK_VERSION="10.1.0-dev0+ABCDEF")
    assert proc.returncode == 0, proc.stderr
    assert "rocm[libraries]==10.1.0.dev0+abcdef" in _requires(metadata)


def test_system_build_has_no_sdk_requirement(tmp_path):
    proc, metadata = _metadata(tmp_path)
    assert proc.returncode == 0, proc.stderr
    assert all(not req.startswith("rocm[") for req in _requires(metadata))


def _build_python(tmp_path, **inputs):
    src = _copy_project(tmp_path)
    out = tmp_path / "build-lib"
    proc = subprocess.run(
        [sys.executable, "setup.py", "build_py", "--build-lib", str(out)],
        cwd=src,
        env=_env(**inputs),
        capture_output=True,
        text=True,
        check=False,
    )
    return proc, out / "rocshmem4py" / "_rocm_init.py"


def test_sdk_build_generates_working_init_hook(tmp_path, monkeypatch):
    proc, hook = _build_python(tmp_path, ROCM_SDK_VERSION=SDK_VERSION)
    assert proc.returncode == 0, proc.stderr
    assert hook.is_file()

    initialize_process = Mock()
    monkeypatch.setitem(
        sys.modules,
        "rocm_sdk",
        SimpleNamespace(initialize_process=initialize_process),
    )
    spec = importlib.util.spec_from_file_location("generated_rocm_init", hook)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.initialize()
    initialize_process.assert_called_once_with(
        preload_shortnames=["amdhip64"],
        check_version=SDK_VERSION,
        fail_on_version_mismatch=True,
    )


def test_system_build_does_not_generate_init_hook(tmp_path):
    proc, hook = _build_python(tmp_path)
    assert proc.returncode == 0, proc.stderr
    assert not hook.exists()


@pytest.mark.parametrize(
    "var, value",
    [
        ("ROCSHMEM4PY_VERSION_SUFFIX", "rocm7.10.0"),
        ("ROCSHMEM4PY_VERSION_SUFFIX", "+rocm!7"),
        ("ROCM_SDK_VERSION", "not a version!!"),
    ],
)
def test_malformed_input_fails(tmp_path, var, value):
    proc, _ = _metadata(tmp_path, **{var: value})
    assert proc.returncode != 0
    assert var in proc.stderr


def _find_rocshmem():
    """(prefix, targets, problem) for the first install in setup.py's search order."""
    min_version = re.search(
        r"set\(ROCSHMEM_MIN_VERSION ([0-9.]+)\)",
        (PROJECT_DIR / "CMakeLists.txt").read_text(),
    ).group(1)
    prefixes = os.environ.get("CMAKE_PREFIX_PATH", "").split(os.pathsep)
    prefixes += [
        os.environ.get("ROCSHMEM_HOME", ""),
        os.environ.get("ROCM_PATH", ""),
        "/opt/rocm",
    ]
    for prefix in filter(None, prefixes):
        header = Path(prefix) / "include" / "rocshmem" / "rocshmem_config.h"
        if not header.is_file():
            continue
        text = header.read_text()
        version = re.search(r'ROCSHMEM_VERSION\s+"([^"]+)"', text)
        targets = re.search(r'ROCSHMEM_OFFLOAD_TARGETS\s+"([^"]+)"', text)
        as_tuple = lambda v: tuple(
            int(p) for p in re.findall(r"\d+", v)[:3]
        )  # noqa: E731
        if not version or as_tuple(version.group(1)) < as_tuple(min_version):
            return None, [], f"rocSHMEM at {prefix} is older than {min_version}"
        if not targets:
            return None, [], f"rocSHMEM at {prefix} records no ROCSHMEM_OFFLOAD_TARGETS"
        return prefix, targets.group(1).split(), None
    return None, [], "no rocSHMEM install found"


def _wheel_build_problem():
    try:
        import nanobind  # noqa: F401
    except ImportError:
        return "nanobind is not installed"
    missing = [
        tool for tool in ("cmake", "readelf", "nm") if shutil.which(tool) is None
    ]
    return f"{', '.join(missing)} not on PATH" if missing else _find_rocshmem()[2]


def _build_wheel(src, out, **inputs):
    targets = _find_rocshmem()[1]
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "pip",
            "wheel",
            "--no-build-isolation",
            "--no-deps",
            "-w",
            str(out),
            str(src),
        ],
        env=_env(ROCSHMEM_GPU_TARGETS=targets[0], **inputs),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stdout[-4000:] + proc.stderr[-4000:]
    (wheel,) = out.glob("*.whl")
    with zipfile.ZipFile(wheel) as zf:
        zf.extractall(out / "x")
    (metadata,) = (out / "x").glob("*.dist-info/METADATA")
    (extension,) = (out / "x").glob("_rocshmem4py*.so")
    hook = out / "x" / "rocshmem4py" / "_rocm_init.py"
    dynamic = subprocess.run(
        ["readelf", "-dW", str(extension)], capture_output=True, text=True, check=True
    ).stdout
    paths = dict(
        re.findall(r"\((RPATH|RUNPATH)\)\s+Library \w+: \[([^\]]*)\]", dynamic)
    )
    symbols = subprocess.run(
        ["nm", "-D", "--defined-only", str(extension)],
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    return (
        wheel.name,
        metadata.read_text(),
        paths,
        extension.name,
        symbols,
        hook.read_text() if hook.is_file() else None,
    )


def test_sdk_wheel_then_system_wheel(tmp_path):
    problem = _wheel_build_problem()
    if problem:
        if os.environ.get("ROCSHMEM4PY_REQUIRE_WHEEL_BUILD_TESTS") == "1":
            pytest.fail(problem)
        pytest.skip(problem)
    src = _copy_project(tmp_path)

    name, metadata, paths, extension, symbols, hook = _build_wheel(
        src,
        tmp_path / "with",
        ROCSHMEM4PY_VERSION_SUFFIX="+rocm7.10.0",
        ROCM_SDK_VERSION=SDK_VERSION,
    )
    assert name.startswith(f"rocshmem4py-{BASE_VERSION}+rocm7.10.0-")
    assert REQUIREMENT in _requires(metadata)
    assert hook and f"check_version={SDK_VERSION!r}" in hook
    assert paths and all(
        entry.startswith("$ORIGIN")
        for value in paths.values()
        for entry in value.split(":")
    )
    assert not re.search(r"\b[TDBR]\s+rocshmem_", symbols)

    stable_abi = (
        sys.implementation.name == "cpython"
        and sys.version_info >= (3, 12)
        and not sysconfig.get_config_var("Py_GIL_DISABLED")
    )
    if stable_abi:
        assert "-cp312-abi3-" in name
        assert extension == "_rocshmem4py.abi3.so"
    else:
        tag = f"cp{sys.version_info.major}{sys.version_info.minor}"
        assert f"-{tag}-{tag}-" in name
        assert ".abi3." not in extension

    # Same build tree, as repeated `pip wheel .` runs reuse: no input may stick.
    name, metadata, paths, _, _, hook = _build_wheel(src, tmp_path / "without")
    assert name.startswith(f"rocshmem4py-{BASE_VERSION}+rocshmem")
    assert all("extra ==" in req for req in _requires(metadata))
    assert all(not req.startswith("rocm[") for req in _requires(metadata))
    assert paths and all("$ORIGIN" in value for value in paths.values())
    assert hook is None
