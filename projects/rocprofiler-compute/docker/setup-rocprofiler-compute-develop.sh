#!/bin/bash
# Fetch rocprofiler-compute-develop at start and install that revision.
set -euo pipefail

REPO=/src/rocm-systems
SRC="${REPO}/projects/rocprofiler-compute"
INSTALL_DIR=/opt/rocprofiler-compute
VENV="${ROCPROFILER_COMPUTE_VENV:-/rocm-venv}"

warn_unmounted() {
    local path=$1 flag=$2 what=$3
    if ! mountpoint -q "${path}"; then
        echo "warning: ${path} is not mounted. ${what} stay in this container and are gone after --rm. Pass ${flag} on docker run, or docker compose using docker-compose.therock.tarball.vllm.yml." >&2
    fi
}
warn_unmounted /results "-v <host-dir>:/results" "profile-vllm.sh output (run.log and profile-output/)"
warn_unmounted /models "-v <host-dir>:/models" "Hugging Face weights and the hub cache"
warn_unmounted "${INSTALL_DIR}" "-v <host-dir>:/opt/rocprofiler-compute" "the rocprofiler-compute cmake install"
warn_unmounted "${REPO}" "-v <host-dir>:/src/rocm-systems" "the rocprofiler-compute-develop clone"

CLONE_MARK="${REPO}/.git/rocprofiler-compute-docker-clone"

warn_existing_install() {
    local stamp_rev
    stamp_rev="$(cat "${INSTALL_DIR}/.source-rev" 2>/dev/null || true)"
    if [ -x "${INSTALL_DIR}/bin/rocprof-compute" ]; then
        if [ -n "${stamp_rev}" ]; then
            echo "warning: a rocprofiler-compute install is already at ${INSTALL_DIR} (commit ${stamp_rev}). Continue if that revision is the one you want." >&2
        else
            echo "warning: a rocprofiler-compute install is already at ${INSTALL_DIR} (commit unknown). Continue if that install is the one you want." >&2
        fi
    else
        echo "warning: no rocprof-compute binary at ${INSTALL_DIR}/bin/rocprof-compute. Clone origin/rocprofiler-compute-develop into ${REPO} and rerun this entrypoint to build it." >&2
    fi
}

# 1. Clone or update origin/rocprofiler-compute-develop, then install that revision.
# Force-checkout only a clone this script created (CLONE_MARK).
updated=0
if [ ! -e "${REPO}/.git" ]; then
    mkdir -p "${REPO}"
    if git clone --no-checkout --filter=blob:none https://github.com/ROCm/rocm-systems.git "${REPO}" &&
        git -C "${REPO}" sparse-checkout init --cone &&
        git -C "${REPO}" sparse-checkout set projects/rocprofiler-compute; then
        touch "${CLONE_MARK}"
    else
        echo "warning: clone of rocm-systems into ${REPO} failed." >&2
    fi
fi
if [ -e "${REPO}/.git" ] && [ ! -f "${CLONE_MARK}" ]; then
    echo "warning: ${REPO} is a git checkout this entrypoint did not create. Skipping fetch, checkout, and cmake. Local commits and dirty files are left as they are. Use an empty mount (compose default ../rocprofiler-compute-src) if you want this entrypoint to update origin/rocprofiler-compute-develop." >&2
    warn_existing_install
elif [ -e "${REPO}/.git" ] &&
    git -C "${REPO}" fetch --depth 1 origin rocprofiler-compute-develop &&
    git -C "${REPO}" checkout --force FETCH_HEAD &&
    git -C "${REPO}" submodule update --init --recursive projects/rocprofiler-compute/src/vendored/pyyaml; then
    updated=1
elif [ -e "${REPO}/.git" ]; then
    echo "warning: could not fetch origin/rocprofiler-compute-develop. Skipping the source-vs-install check. Clone that branch into ${REPO} and rerun this entrypoint if you need a new build." >&2
    warn_existing_install
fi

rev=""
if [ -e "${REPO}/.git" ]; then
    rev="$(git -C "${REPO}" rev-parse HEAD 2>/dev/null || true)"
fi

# 2. pip install -r requirements.txt when /rocm-venv/.rocprofiler-compute-req-rev differs from HEAD.
req_stamp="${VENV}/.rocprofiler-compute-req-rev"
if [ -f "${CLONE_MARK}" ] && [ -n "${rev}" ] && [ -f "${SRC}/requirements.txt" ]; then
    if [ "$(cat "${req_stamp}" 2>/dev/null || true)" != "${rev}" ]; then
        "${VENV}/bin/pip" install --upgrade pip
        "${VENV}/bin/pip" install -r "${SRC}/requirements.txt"
        printf '%s\n' "${rev}" > "${req_stamp}"
    fi
fi

# 3. Native tool plus rocprof-compute launcher, when source is up to date and the install stamp differs.
if [ "${updated}" -eq 1 ]; then
    stamp="${INSTALL_DIR}/.source-rev"
    if [ ! -x "${INSTALL_DIR}/bin/rocprof-compute" ] || [ "$(cat "${stamp}" 2>/dev/null || true)" != "${rev}" ]; then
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
fi

# 2. Start the image shell. Extra docker run args do not replace this.
exec /bin/bash
