# SPDX-FileCopyrightText: Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The import-time refusal of NVIDIA's same-named packages, in both directions.

PyPI carries ``nccl4py`` and ``nccl-extensions`` as NVIDIA's CUDA packages, at higher versions
than this port's, and both distributions unpack into the same ``nccl`` namespace. Either half
can therefore be replaced by CUDA code without pip saying anything useful, and the failure then
surfaces several imports later as a missing ``cuda.pathfinder`` or ``cuda.bindings``.

No GPU and no build needed: the checked-in function is driven against a temporary site directory
holding nothing but a companion's ``dist-info``, the same way ``test_version_and_codegen.py``
pins down the version module.
"""

import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
# The two halves of the pair, each with its own copy of the check.
MODULES = {
    "nccl4py": HERE.parent / "nccl" / "_rocm_companion.py",
    # The nccl-extensions distribution lives in the sibling nccl_m2n directory.
    "nccl-extensions": (
        HERE.parent.parent / "nccl_m2n" / "nccl" / "_extensions" / "_rocm_check.py"
    ),
}
SDK = "10.3.0a20261203"
OURS = {"nccl4py": f"0.2.0+rocm{SDK}", "nccl-extensions": f"0.1.0+rocm{SDK}"}
# What a bare `pip install` of either name gets from PyPI today.
THEIRS = {"nccl4py": "0.7.0", "nccl-extensions": "0.3.0"}


def _check_with(module: Path, companion: str, installed, this: str,
                ours: dict[str, str] = OURS, reinstall: str | None = None,
                targets: tuple[str, ...] = ("gfx90a", "gfx942", "gfx950")):
    """Run ``check_companion`` with only ``companion`` at ``installed`` visible, or nothing."""
    with tempfile.TemporaryDirectory() as site:
        if installed is not None:
            info = Path(site) / f"{companion.replace('-', '_')}-{installed}.dist-info"
            info.mkdir()
            info.joinpath("METADATA").write_text(
                f"Metadata-Version: 2.1\nName: {companion}\nVersion: {installed}\n")
        code = (
            "import runpy, sys; sys.path.insert(0, sys.argv[1]);"
            " check = runpy.run_path(sys.argv[2])['check_companion'];"
            " check(sys.argv[3], sys.argv[4], sys.argv[5], sys.argv[6], sys.argv[7],"
            " tuple(sys.argv[8].split(',')))"
        )
        # -I -S: no site-packages, so a real install on the host cannot answer instead.
        proc = subprocess.run(
            [sys.executable, "-I", "-S", "-c", code, site, str(module),
             companion, ours[companion], this, ours[this],
             reinstall or ours["nccl-extensions"], ",".join(targets)],
            check=False, capture_output=True, text=True)
    return proc.returncode, proc.stderr


def _assert_refused(companion: str, this: str):
    code, err = _check_with(MODULES[this], companion, THEIRS[companion], this)
    assert code != 0, f"{this} accepted NVIDIA's {companion} {THEIRS[companion]}"
    assert "ImportError" in err, err
    # The message has to name the package, both versions and a way out that works. No index
    # serves these wheels, so the command has to point at the directory they are in.
    # Both sources are needed: the wheel directory for the pair, the index for the SDK they pin.
    # The extra has to be one this build shipped, which is the first of its device targets.
    for expected in (companion, THEIRS[companion], OURS[companion], this, OURS[this],
                     "--find-links", "--extra-index-url",
                     f'"nccl-extensions[device-gfx90a]=={OURS["nccl-extensions"]}"'):
        assert expected in err, f"{expected!r} missing from:\n{err}"


def test_nvidia_nccl_extensions_beside_our_nccl4py_is_refused():
    """nccl4py keeps ``nccl/__init__.py``, so our code runs and can say what is wrong."""
    _assert_refused("nccl-extensions", "nccl4py")


def test_nvidia_nccl4py_under_our_nccl_extensions_is_refused():
    """``nccl/m2n/__init__.py`` imports ``nccl._extensions`` before anything from nccl.core."""
    _assert_refused("nccl4py", "nccl-extensions")


def test_the_matching_companion_is_accepted():
    for this, companion in (("nccl4py", "nccl-extensions"), ("nccl-extensions", "nccl4py")):
        code, err = _check_with(MODULES[this], companion, OURS[companion], this)
        assert code == 0, err


def test_the_hint_names_only_architectures_this_build_shipped():
    """A run may select any subset, and a hint naming an absent extra cannot be followed."""
    code, err = _check_with(MODULES["nccl4py"], "nccl-extensions", THEIRS["nccl-extensions"],
                            "nccl4py", targets=("gfx950",))
    assert code != 0, err
    assert '"nccl-extensions[device-gfx950]==' in err, err
    assert "gfx942" not in err, err


def test_an_absent_companion_is_accepted():
    """nccl4py alone is a supported install, and a missing dependency reports itself."""
    for this, companion in (("nccl4py", "nccl-extensions"), ("nccl-extensions", "nccl4py")):
        code, err = _check_with(MODULES[this], companion, None, this)
        assert code == 0, err


def test_a_build_without_an_sdk_version_pairs_with_itself():
    """Built against a system ROCm both halves drop the SDK label, and must still match.

    nccl-extensions is then plain `0.1.0` and pins `nccl4py==0.2.0+rocm`, so nccl4py has to
    answer with that same version rather than whatever setuptools_scm makes of rocm-systems'
    own tags. The generated initialiser is inert in this mode, so only the pairing is checked.
    """
    no_sdk = {"nccl4py": "0.2.0+rocm", "nccl-extensions": "0.1.0"}
    for this, companion in (("nccl4py", "nccl-extensions"), ("nccl-extensions", "nccl4py")):
        code, err = _check_with(
            MODULES[this], companion, no_sdk[companion], this,
            ours=no_sdk, reinstall=no_sdk["nccl-extensions"])
        assert code == 0, err


if __name__ == "__main__":
    for name, case in sorted(globals().items()):
        if name.startswith("test_"):
            case()
            print(f"PASS {name}")
