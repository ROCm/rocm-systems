#!/usr/bin/env python3
"""Check the pair of wheels that .github/workflows/rccl-m2n-wheels.yml builds.

Every check here is for something a wheel would otherwise carry silently to whoever
installs it: a missing libnccl_m2n.so, a library built for the wrong GPUs, a wheel that
pip will not install on a manylinux_2_28 host, a vendored copy of the user's ROCm, an
nccl4py whose local version does not satisfy the pin nccl-extensions ships with, an
architecture with no device-<arch> extra to install its GPU code, or a copy of the
sitecustomize hook that belongs on PYTHONPATH for the source-RCCL test lane alone.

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
# Keep in sync with repair-wheel-command in projects/rccl/bindings/nccl_m2n/pyproject.toml.
NEVER_VENDORED = ("librccl", "libamdhip64", "libhsa-runtime64", "libamd_comgr",
                  "librocprofiler-register")
# bindings/nccl_m2n/rocm/sitecustomize.py coordinates RCCL loading for the source-RCCL test lane
# by writing a private rocm_sdk attribute. It runs on import of anything, so a copy inside a wheel
# would reach every user of that interpreter; only PYTHONPATH may ever reach it.
NEVER_PACKAGED = "sitecustomize.py"
NCCL4PY_PIN = re.compile(r"^Requires-Dist:\s*nccl4py\s*==\s*(\S+)\s*$", re.MULTILINE)
PROVIDES_EXTRA = re.compile(r"^Provides-Extra:\s*(\S+)\s*$", re.MULTILINE)
# A requirement that only applies under an extra, as `<requirement> ; extra == "<name>"`.
EXTRA_REQUIREMENT = re.compile(
    r'^Requires-Dist:\s*(.+?)\s*;\s*extra\s*==\s*"([^"]+)"\s*$', re.MULTILINE)
# The SDK's device wheel for one architecture, which is where the GPU code objects live.
ROCM_DEVICE = re.compile(r"^rocm\[device-(\S+?)\]==(\S+)$")
ROCM_LIBRARIES = re.compile(r"^Requires-Dist:\s*rocm\[libraries\]\s*==\s*(\S+)$")
# cp313 / py3 / py310: a CPython or generic 3.x tag, with the minor it starts at.
PYTHON_TAG = re.compile(r"^(?:cp|py)3(\d*)$")
# The one platform this pair is built for: projects/rccl/bindings/nccl_m2n/pyproject.toml pins
# archs = ["x86_64"], and manylinux_wheel.sh forces CIBW_ARCHS=x86_64 for nccl4py.
PLATFORM = "manylinux_2_28_x86_64"


def wheel_version(wheel: Path) -> str:
    return wheel.name.split("-")[1]


def wheel_fields(wheel: Path) -> list[str]:
    """The compatibility tag of a wheel name, as [Python, ABI, platform]."""
    fields = wheel.name.removesuffix(".whl").split("-")
    return fields[-3:] if len(fields) >= 5 else ["", "", ""]


def wheel_tags(wheel: Path) -> tuple[str, str]:
    """(Python tag, ABI tag), the two tags before the platform tag of a wheel name."""
    python, abi, _ = wheel_fields(wheel)
    return (python, abi)


def wheel_platforms(wheel: Path) -> set[str]:
    """The platform tags of a wheel name, which is a '.'-separated set of them."""
    return set(wheel_fields(wheel)[2].split(".")) - {""}


def wheel_tag(wheel: Path) -> str:
    """python-abi-platform, the whole compatibility tag, for an error message."""
    return "-".join(wheel_fields(wheel))


def check_tags(wheels: list[Path], errors: list[str]) -> None:
    # The whole tag, not a substring of the name: manylinux_2_28_aarch64 contains
    # manylinux_2_28 and pip would refuse it on the hosts this builds for.
    for wheel in wheels:
        if PLATFORM not in wheel_platforms(wheel):
            errors.append(
                f"{wheel.name}: not tagged {PLATFORM}, so pip will refuse it on the "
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
        except subprocess.CalledProcessError as failure:
            errors.append(
                f"{wheel.name}: readelf cannot read libnccl_m2n.so: "
                f"{failure.stderr.strip()}")
            return
    if f"[{RCCL_SONAME}]" not in dynamic:
        errors.append(
            f"{wheel.name}: libnccl_m2n.so does not need {RCCL_SONAME}, so it was not "
            "linked against the RCCL this build was pointed at")


def python_floor(tag: str) -> int | None:
    """Lowest 3.x minor a Python tag installs on, or None if it is not a 3.x tag."""
    match = PYTHON_TAG.match(tag)
    return int(match.group(1) or 0) if match else None


def platform_compatible(nccl4py: Path, extension: Path) -> bool:
    """A pair pip can install agrees on the platform, or the nccl4py has no platform."""
    theirs = wheel_platforms(nccl4py)
    if "any" in theirs:
        # Only alongside a 'none' ABI: anything with a compiled ABI has a platform, and
        # pip pairs 'any' with no other ABI, so cp312-cp312-any installs nowhere.
        return wheel_fields(nccl4py)[1] == "none"
    return bool(theirs & wheel_platforms(extension))


def satisfies(nccl4py: Path, pin: str, wanted: tuple[str, str]) -> bool:
    """Whether this nccl4py wheel is the pinned version and installs on wanted's tags."""
    if wheel_version(nccl4py) != pin:
        return False
    python, abi = wheel_tags(nccl4py)
    wanted_python, wanted_abi = wanted
    if (python, abi) == wanted:
        return True
    if abi not in ("abi3", "none"):
        return False
    # Which agnostic tags reach a newer interpreter is not uniform, and pip is strict:
    # cp310-abi3 and py310-none install on 3.13, while cp310-none does not, a CPython
    # tag with no ABI being that one interpreter, and py3-abi3 does not, the stable ABI
    # being a CPython one. So a Python tag is a minimum only in the cases it is.
    if abi == "none" and python.startswith("cp"):
        return python == wanted_python
    if abi == "abi3":
        # Nor is the stable ABI a wheel a free-threaded interpreter takes, across the
        # versions this pair is built for.
        if not python.startswith("cp") or wanted_abi.endswith("t"):
            return False
    floor, wanted_floor = python_floor(python), python_floor(wanted_python)
    return floor is not None and wanted_floor is not None and floor <= wanted_floor


def check_pairing(extensions: list[Path], nccl4py: list[Path], errors: list[str]) -> None:
    """nccl-extensions pins an exact nccl4py local version; PyPI can never serve it."""
    built = {wheel_version(w) for w in nccl4py}
    for wheel in extensions:
        with zipfile.ZipFile(wheel) as archive:
            metadata = next(
                (n for n in archive.namelist() if n.endswith(".dist-info/METADATA")), None)
            if metadata is None:
                continue  # check_metadata_present reports it, for either distribution.
            pin = NCCL4PY_PIN.search(archive.read(metadata).decode())
        if pin is None:
            errors.append(f"{wheel.name}: does not pin an exact nccl4py version")
        elif "+" not in pin.group(1):
            # PyPI carries NVIDIA's nccl4py under this name, and a pin with no local
            # version matches it: `==0.2.0` is satisfied by 0.2.0 from either side.
            errors.append(
                f"{wheel.name}: pins nccl4py=={pin.group(1)}, which has no local version, "
                "so NVIDIA's nccl4py on PyPI satisfies it too; the pin has to name "
                "+rocm<SDK version>")
        elif pin.group(1) not in built:
            errors.append(
                f"{wheel.name}: needs nccl4py=={pin.group(1)} but this run built "
                f"{', '.join(sorted(built)) or 'none'}; the two must ship together")
        elif not any(satisfies(w, pin.group(1), wheel_tags(wheel))
                     and platform_compatible(w, wheel) for w in nccl4py):
            # One interpreter or one architecture short is still an unusable wheelhouse:
            # pip has no nccl4py to resolve the pin against on the tag this wheel is for.
            errors.append(
                f"{wheel.name}: no nccl4py=={pin.group(1)} for "
                f"{wheel_tag(wheel)}; the pair is built per interpreter")


def check_metadata_present(wheel: Path, errors: list[str]) -> None:
    """Every wheel needs METADATA, whichever distribution it is.

    pip cannot install an archive without it, and the checks that read it can only skip such a
    wheel, so without this one an nccl4py archive missing METADATA would be uploaded unnoticed
    unless the smoke test happened to pick its interpreter.
    """
    with zipfile.ZipFile(wheel) as archive:
        if not any(n.endswith(".dist-info/METADATA") for n in archive.namelist()):
            errors.append(f"{wheel.name}: no METADATA, so pip cannot install it")


def check_not_packaged(wheel: Path, errors: list[str]) -> None:
    """No wheel may carry the sitecustomize hook the source-RCCL test lane uses."""
    with zipfile.ZipFile(wheel) as archive:
        found = [n for n in archive.namelist() if Path(n).name == NEVER_PACKAGED]
    if found:
        errors.append(
            f"{wheel.name}: ships {', '.join(sorted(found))}; it runs on every import in the "
            "interpreter and writes a private rocm_sdk attribute, so it belongs on PYTHONPATH "
            "for the source-RCCL test lane alone")


def check_device_extras(wheel: Path, gpu_archs: list[str], errors: list[str]) -> None:
    """One device-<arch> extra per architecture the library is built for.

    rocm[libraries], which both wheels require, is host code only: the GPU code objects come
    from rocm-sdk-device-<arch>. Without one, the first RCCL kernel fails at run time with HIP
    'invalid device function', so a wheel built for an architecture a user cannot select the
    device code for is a wheel that cannot run on it.
    """
    with zipfile.ZipFile(wheel) as archive:
        metadata = next(
            (n for n in archive.namelist() if n.endswith(".dist-info/METADATA")), None)
        if metadata is None:
            return  # check_metadata_present reports it, for either distribution.
        text = archive.read(metadata).decode()

    declared = set(PROVIDES_EXTRA.findall(text))
    forwarded = {
        extra: match.groups()
        for requirement, extra in EXTRA_REQUIREMENT.findall(text)
        if (match := ROCM_DEVICE.match(requirement))
    }
    sdk = next((m.group(1) for line in text.splitlines()
                if (m := ROCM_LIBRARIES.match(line.strip()))), None)
    for arch in gpu_archs:
        extra = f"device-{arch}"
        if extra not in declared:
            errors.append(
                f"{wheel.name}: built for {arch} but has no {extra} extra, so nothing "
                "installs that architecture's device code and its first kernel fails")
            continue
        device_arch, device_sdk = forwarded.get(extra, (None, None))
        if device_arch != arch:
            errors.append(
                f"{wheel.name}: the {extra} extra does not require rocm[{extra}], "
                "so selecting it installs no device code")
        elif sdk is not None and device_sdk != sdk:
            errors.append(
                f"{wheel.name}: the {extra} extra wants ROCm {device_sdk} but the wheel "
                f"requires {sdk}; device code and host libraries must be one build")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wheelhouse", type=Path, required=True)
    parser.add_argument("--gpu-archs", required=True,
                        help="space- or ';'-separated list, as passed to the build")
    args = parser.parse_args()

    # gpu_archs.txt holds the sorted base architectures, with any target features
    # (gfx950:xnack-) dropped, the same normalisation Makefile.rocm writes it with.
    # Split on both separators OFFLOAD_ARCH takes, so a build the Makefile accepts
    # is not failed here over punctuation.
    gpu_archs = sorted({a.split(":")[0] for a in re.split(r"[;\s]+", args.gpu_archs) if a})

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
    # Both wheels load RCCL, so both need the device code selectable.
    for wheel in extensions + nccl4py:
        check_device_extras(wheel, gpu_archs, errors)
    for wheel in wheels:
        check_metadata_present(wheel, errors)
        check_not_packaged(wheel, errors)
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
