#!/usr/bin/env python3
"""Check the pair of wheels that .github/workflows/rccl-m2n-wheels.yml builds.

Every check here is for something a wheel would otherwise carry silently to whoever
installs it: a missing libnccl_m2n.so, a library built for the wrong GPUs, a wheel that
pip will not install on a manylinux_2_28 host, a vendored copy of the user's ROCm, or
an nccl4py whose local version does not satisfy the pin nccl-extensions ships with.

Usage: check_m2n_wheels.py --wheelhouse DIR --gpu-archs 'gfx90a;gfx942;gfx950'
"""

import argparse
import re
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

M2N_LIBRARY = "nccl/m2n/lib/rocm/libnccl_m2n.so"
M2N_ARCHS = "nccl/m2n/lib/rocm/gpu_archs.txt"
M2N_HEADER = "nccl/m2n/include/nccl_m2n.h"
# The RCCL the wheel is built against, resolved from the user's ROCm at load time.
RCCL_SONAME = "librccl.so.1"
# auditwheel's repair excludes these, so none of them may end up inside the wheel.
NEVER_VENDORED = ("librccl", "libamdhip64", "libhsa-runtime64", "libamd_comgr")
NCCL4PY_PIN = re.compile(r"^Requires-Dist:\s*nccl4py\s*==\s*(\S+)\s*$", re.MULTILINE)


def wheel_version(wheel: Path) -> str:
    return wheel.name.split("-")[1]


def check_tags(wheels: list[Path], errors: list[str]) -> None:
    for wheel in wheels:
        if "manylinux_2_28" not in wheel.name:
            errors.append(
                f"{wheel.name}: not tagged manylinux_2_28, so pip will refuse it on the "
                "hosts this is built for; auditwheel repair did not run as configured")


def check_payload(wheel: Path, gpu_archs: list[str], errors: list[str]) -> None:
    with zipfile.ZipFile(wheel) as archive:
        names = set(archive.namelist())
        for required in (M2N_LIBRARY, M2N_ARCHS, M2N_HEADER):
            if required not in names:
                errors.append(f"{wheel.name}: {required} is missing")
        vendored = [
            n for n in names
            if any(Path(n).name.startswith(lib) for lib in NEVER_VENDORED)
        ]
        if vendored:
            errors.append(
                f"{wheel.name}: vendors {', '.join(sorted(vendored))}; the ROCm runtime "
                "must come from the user's install, never from this wheel")

        if M2N_ARCHS in names:
            built = archive.read(M2N_ARCHS).decode().split()
            if built != gpu_archs:
                errors.append(
                    f"{wheel.name}: built for {' '.join(built) or '(nothing)'}, "
                    f"expected {' '.join(gpu_archs)}")

        if M2N_LIBRARY in names:
            check_library(wheel, archive.read(M2N_LIBRARY), errors)


def check_library(wheel: Path, blob: bytes, errors: list[str]) -> None:
    """libnccl_m2n.so must resolve RCCL at load time, from the SONAME ROCm installs."""
    with tempfile.NamedTemporaryFile(suffix=".so") as staged:
        staged.write(blob)
        staged.flush()
        try:
            dynamic = subprocess.run(
                ["readelf", "--dynamic", staged.name],
                check=True, capture_output=True, text=True).stdout
        except FileNotFoundError:
            errors.append("readelf not found; install binutils to check the library")
            return
    if f"[{RCCL_SONAME}]" not in dynamic:
        errors.append(
            f"{wheel.name}: libnccl_m2n.so does not need {RCCL_SONAME}, so it was not "
            "linked against the RCCL this build was pointed at")


def check_pairing(extensions: list[Path], nccl4py: list[Path], errors: list[str]) -> None:
    """nccl-extensions pins an exact nccl4py local version; PyPI can never serve it."""
    built = {wheel_version(w) for w in nccl4py}
    for wheel in extensions:
        with zipfile.ZipFile(wheel) as archive:
            metadata = next(
                (n for n in archive.namelist() if n.endswith(".dist-info/METADATA")), None)
            if metadata is None:
                errors.append(f"{wheel.name}: no METADATA")
                continue
            pin = NCCL4PY_PIN.search(archive.read(metadata).decode())
        if pin is None:
            errors.append(f"{wheel.name}: does not pin an exact nccl4py version")
        elif pin.group(1) not in built:
            errors.append(
                f"{wheel.name}: needs nccl4py=={pin.group(1)} but this run built "
                f"{', '.join(sorted(built)) or 'none'}; the two must ship together")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wheelhouse", type=Path, required=True)
    parser.add_argument("--gpu-archs", required=True,
                        help="';'-separated list, as passed to the build")
    args = parser.parse_args()

    # gpu_archs.txt holds the sorted base architectures, with any target features
    # (gfx950:xnack-) dropped, the same normalisation Makefile.rocm writes it with.
    gpu_archs = sorted({a.split(":")[0] for a in args.gpu_archs.split(";") if a})

    wheels = sorted(args.wheelhouse.glob("*.whl"))
    extensions = [w for w in wheels if w.name.startswith("nccl_extensions-")]
    nccl4py = [w for w in wheels if w.name.startswith("nccl4py-")]

    errors: list[str] = []
    if not extensions:
        errors.append(f"no nccl_extensions wheel in {args.wheelhouse}")
    if not nccl4py:
        errors.append(f"no nccl4py wheel in {args.wheelhouse}")
    check_tags(wheels, errors)
    for wheel in extensions:
        check_payload(wheel, gpu_archs, errors)
    if extensions and nccl4py:
        check_pairing(extensions, nccl4py, errors)

    for wheel in wheels:
        print(f"  {wheel.name}")
    if errors:
        print(f"\n{len(errors)} problem(s):", file=sys.stderr)
        for error in errors:
            print(f"  {error}", file=sys.stderr)
        return 1
    print(f"\n{len(wheels)} wheel(s) OK: nccl-extensions and nccl4py "
          f"{', '.join(sorted({wheel_version(w) for w in nccl4py}))} "
          f"for {' '.join(gpu_archs)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
