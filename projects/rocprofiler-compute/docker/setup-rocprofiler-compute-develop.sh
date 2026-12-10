#!/bin/bash
# Install rocprofiler-compute from the rocprofiler-compute-develop tree in the image.
set -euo pipefail

SRC=/src/rocm-systems/projects/rocprofiler-compute
INSTALL_DIR=/opt/rocprofiler-compute
VENV="${ROCPROFILER_COMPUTE_VENV:-/rocm-venv}"

# 1. Install analyze dependencies and rocprofiler-compute for this revision.
rev="$(git -C /src/rocm-systems rev-parse HEAD)"
stamp="${INSTALL_DIR}/.source-rev"
if [ ! -x "${INSTALL_DIR}/bin/rocprof-compute" ] || [ "$(cat "${stamp}" 2>/dev/null || true)" != "${rev}" ]; then
    "${VENV}/bin/pip" install --upgrade pip
    "${VENV}/bin/pip" install -r "${SRC}/requirements.txt"

    sdk_config=""
    if [ -d /opt/rocm ]; then
        sdk_config="$(find /opt/rocm -name rocprofiler-sdkConfig.cmake -print -quit || true)"
    fi
    cmake_args=(
        -S "${SRC}"
        -B /tmp/rocprofiler-compute-build
        -DCMAKE_INSTALL_PREFIX="${INSTALL_DIR}"
        -DPython3_EXECUTABLE="${VENV}/bin/python"
        -DCMAKE_PREFIX_PATH=/opt/rocm
    )
    if [ -n "${sdk_config}" ]; then
        cmake_args+=("-Drocprofiler-sdk_DIR=$(dirname "${sdk_config}")")
    fi
    cmake "${cmake_args[@]}"
    cmake --build /tmp/rocprofiler-compute-build -j "$(nproc)"
    cmake --install /tmp/rocprofiler-compute-build
    sed -i "1s|.*|#!${VENV}/bin/python|" "${INSTALL_DIR}/bin/rocprof-compute"
    printf '%s\n' "${rev}" > "${stamp}"
fi

# 2. Start the image shell. Extra docker run args do not replace this.
exec /bin/bash
