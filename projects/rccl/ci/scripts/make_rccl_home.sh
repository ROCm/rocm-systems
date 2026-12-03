#!/usr/bin/env bash
#
# make_rccl_home.sh — Lay out the RCCL install that the M2N wheel build links against.
#
# contrib/nccl_m2n/scripts/manylinux_wheel.sh takes M2N_RCCL_HOME, an RCCL install holding
# include/nccl_device.h and lib/librccl.so, and mounts it read-only into the manylinux
# container. This builds one out of a published ROCm instead of a source build of RCCL,
# which keeps a wheel build down to minutes and makes it reproducible from a version
# number: the device-API headers come from rocm-sdk-devel and librccl.so from
# rocm-sdk-libraries of the same version, so the wheel links the RCCL that ROCm ships.
#
# Only four things are taken out of those wheels, about 9 MB in total; neither is
# installed. Pass the same version to M2N_ROCM_DEVEL_VERSION so that the hipcc compiling
# M2N and these headers come from one ROCm: RCCL's device headers gate on ROCM_VERSION,
# which Makefile.rocm reads from the compiler's install, and a mismatch there silently
# takes the headers' pre-7.0 fallbacks.
#
# Usage: make_rccl_home.sh <output dir> <rocm version> <pip index url>
#
#   make_rccl_home.sh /tmp/rccl-home 10.3.0a20261203 \
#       https://nightly.repo.amd.com/rocm/core/whl-next/
#
# The index is explicit rather than defaulted, so the pin a build used is never implied
# by this script. The workflow holds it once, in ROCM_VERSION and ROCM_INDEX.
#
# A nightly, not a GA release: nccl_m2n.h rejects an RCCL older than 2.30.5, and the GA
# librccl.so.1 also exports none of the device-API symbols M2N needs.

set -euo pipefail

USAGE="usage: make_rccl_home.sh <output dir> <rocm version> <pip index url>"
OUT=$(readlink -m "${1:?$USAGE}")
VERSION="${2:?$USAGE}"
INDEX="${3:?$USAGE}"

WHEELS=$(mktemp -d)
trap 'rm -rf "$WHEELS"' EXIT

# --pre: a nightly version is a pre-release, which pip otherwise refuses to resolve.
# These wheels are plain linux_x86_64, not manylinux, so there is nothing to repair.
python3 -m pip download --no-deps --only-binary=:all: --pre \
  --index-url "$INDEX" --dest "$WHEELS" \
  "rocm-sdk-devel==${VERSION}" "rocm-sdk-libraries==${VERSION}"

DEVEL=$(echo "$WHEELS"/rocm_sdk_devel-*.whl)
LIBRARIES=$(echo "$WHEELS"/rocm_sdk_libraries-*.whl)

rm -rf "$OUT"
mkdir -p "$OUT/include" "$OUT/lib"

# nccl.h and the nccl_device/ tree are what nccl_m2n.h and the reshard sources include;
# RCCL installs them at the top of includedir, which is where M2N expects them.
python3 - "$DEVEL" "$LIBRARIES" "$OUT" <<'PY'
import sys, zipfile
from pathlib import Path

devel, libraries, out = (Path(a) for a in sys.argv[1:4])

def extract(wheel, prefix, members, destination):
    """Copy wheel members under prefix to destination, flattening prefix away."""
    taken = []
    with zipfile.ZipFile(wheel) as archive:
        for name in archive.namelist():
            if name.endswith("/") or not name.startswith(prefix):
                continue
            relative = name[len(prefix):]
            if not members(relative):
                continue
            target = destination / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(archive.read(name))
            taken.append(relative)
    return taken

headers = extract(
    devel, "_rocm_sdk_devel/include/",
    lambda p: p in ("nccl.h", "nccl_device.h") or p.startswith("nccl_device/"),
    out / "include")
# The .so.1 is the real file; .so is the link name Makefile.rocm puts on the link line,
# and the SONAME inside it is what the built libnccl_m2n.so records as DT_NEEDED.
libs = extract(
    libraries, "_rocm_sdk_libraries/lib/",
    lambda p: p == "librccl.so.1",
    out / "lib")

if "nccl_device.h" not in headers or not any(h.startswith("nccl_device/") for h in headers):
    raise SystemExit(f"{devel.name} ships no RCCL device API headers; it is too old for M2N")
if not libs:
    raise SystemExit(f"{libraries.name} ships no librccl.so.1")
print(f"{len(headers)} headers, {len(libs)} librccl")
PY

ln -sf librccl.so.1 "$OUT/lib/librccl.so"

echo "M2N_RCCL_HOME=$OUT (ROCm $VERSION from $INDEX)"
du -sh "$OUT"
