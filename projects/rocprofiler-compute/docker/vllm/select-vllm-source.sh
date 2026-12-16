#!/usr/bin/env bash
set -euo pipefail

HERE="$(cd "$(dirname "$0")" && pwd)"
CONFIG="${HERE}/.env.config"
ENV_OUT="${HERE}/.env"
HUB="https://hub.docker.com/v2/repositories/rocm/vllm/tags"
DIST="https://nightly.repo.amd.com/rocm/core/tarball"
UA="rocprofiler-compute-select/1.0"
PIN_ID="10.3.0a20261202"
TARBALL_NAME="vllm-portable-rocm-device-all-0.34.1.dev0_g62d4bc3c7.d20261202.rocm103-py314-x64.tar.gz"

if [[ ! -f "${CONFIG}" ]]; then
    echo "No .env.config next to compose." >&2
    exit 2
fi

cli="${1-}"
env_rocm="${ROCM_VERSION-}"
env_arch="${GFX_ARCH-}"
config_rocm=""
config_arch=""
COMPUTE=""
IMAGE=""
while IFS= read -r line || [[ -n "${line}" ]]; do
    [[ -z "${line}" || "${line}" == \#* ]] && continue
    key="${line%%=*}"
    val="${line#*=}"
    case "${key}" in
        ROCM_VERSION) config_rocm="${val}" ;;
        GFX_ARCH) config_arch="${val}" ;;
        COMPUTE) COMPUTE="${val}" ;;
        IMAGE) IMAGE="${val}" ;;
    esac
done < "${CONFIG}"

if [[ -n "${COMPUTE}" && "${COMPUTE}" != "working-tree" ]]; then
    echo "COMPUTE must be empty or working-tree, got '${COMPUTE}'." >&2
    exit 2
fi

if [[ -n "${IMAGE}" && "${IMAGE}" != "tarball" && "${IMAGE}" != "baseimage" ]]; then
    echo "IMAGE must be empty, tarball, or baseimage, got '${IMAGE}'." >&2
    exit 2
fi

unrecognized() {
    echo "ROCM_VERSION=${ROCM} is not latest, a series (10.3 or 10.3.0), a nightly id (10.3.0aYYYYMMDD), or a product series." >&2
    exit 2
}

is_rocm() {
    [[ "$1" == "latest" ]] && return 0
    [[ "$1" =~ ^[0-9]+\.[0-9]+\.[0-9]+a[0-9]{8}$ ]] && return 0
    [[ "$1" =~ ^[0-9]+\.[0-9]+(\.[0-9]+)?$ ]] && return 0
    return 1
}

for candidate in "${cli}" "${env_rocm}" "${config_rocm}"; do
    if [[ -n "${candidate}" ]] && ! is_rocm "${candidate}"; then
        ROCM="${candidate}"
        unrecognized
    fi
done

if { [[ -n "${cli}" && -n "${env_rocm}" && "${cli}" != "${env_rocm}" ]]; } ||
    { [[ -n "${cli}" && -n "${config_rocm}" && "${cli}" != "${config_rocm}" ]]; } ||
    { [[ -n "${env_rocm}" && -n "${config_rocm}" && "${env_rocm}" != "${config_rocm}" ]]; }; then
    echo "ROCM_VERSION from CLI, environment, and .env.config disagree (${cli} vs ${env_rocm} vs ${config_rocm})." >&2
    exit 2
fi

ROCM="${cli:-${env_rocm:-${config_rocm}}}"
GFX_ARCH="${env_arch:-${config_arch:-gfx950}}"

no_dist() {
    local msg="No nightly dist for ROCM_VERSION=${1} GFX_ARCH=${GFX_ARCH} at ${DIST}/."
    if [[ "${IMAGE}" == "tarball" ]]; then
        msg="${msg} Set IMAGE=baseimage in .env.config and re-run select."
    fi
    echo "${msg}" >&2
    exit 2
}

not_series() {
    echo "ROCM_VERSION=${ROCM} is not a product series. Set IMAGE=tarball in .env.config and re-run select." >&2
    exit 2
}

write_env() {
    local resolved="$1" dockerfile="$2" base="$3" dist_name="$4"
    local tag="${resolved}"
    [[ -n "${IMAGE}" ]] && tag="${resolved}-${IMAGE}"
    [[ "${COMPUTE}" == "working-tree" ]] && tag="${tag}-working-tree"
    {
        while IFS= read -r line || [[ -n "${line}" ]]; do
            if [[ "${line}" == ROCM_VERSION=* ]]; then
                echo "ROCM_VERSION=${resolved}"
            else
                echo "${line}"
            fi
        done < "${CONFIG}"
        echo "VLLM_DOCKERFILE=${dockerfile}"
        echo "VLLM_BASE_IMAGE=${base}"
        echo "TARBALL_NAME=${TARBALL_NAME}"
        echo "ROCM_DIST_NAME=${dist_name}"
        echo "IMAGE_TAG=${tag}"
    } > "${ENV_OUT}"
}

pin_tarball() {
    write_env "${PIN_ID}" "Dockerfile.tarball" "" \
        "therock-dist-linux-${GFX_ARCH}-dcgpu-${PIN_ID}.tar.gz"
}

overlay_from_prefix() {
    local prefix="$1"
    local name
    name="$(curl -fsSL "${DIST}/" | grep -oE "therock-dist-linux-${GFX_ARCH}-dcgpu-${prefix}a[0-9]{8}\\.tar.gz" | sort -V | tail -n 1 || true)"
    [[ -n "${name}" ]] || no_dist "${prefix}"
    local id="${name#therock-dist-linux-${GFX_ARCH}-dcgpu-}"
    id="${id%.tar.gz}"
    echo "ROCM_VERSION=${id} overlays dist ${name} on the 10.3 vLLM tarball." >&2
    write_env "${id}" "Dockerfile.tarball" "" "${name}"
}

overlay_from_id() {
    curl -fsI "${DIST}/therock-dist-linux-${GFX_ARCH}-dcgpu-${1}.tar.gz" >/dev/null || no_dist "${1}"
    echo "ROCM_VERSION=${1} overlays dist therock-dist-linux-${GFX_ARCH}-dcgpu-${1}.tar.gz on the 10.3 vLLM tarball." >&2
    write_env "${1}" "Dockerfile.tarball" "" \
        "therock-dist-linux-${GFX_ARCH}-dcgpu-${1}.tar.gz"
}

hub_tag() {
    python3 - "${HUB}" "$1" "${UA}" <<'PY'
import json
import sys
import urllib.error
import urllib.request

base, needle, ua = sys.argv[1], sys.argv[2], sys.argv[3]
url = "{}?page_size=100&name={}".format(base, needle)
best_name = ""
best_ts = ""
while url:
    req = urllib.request.Request(url, headers={"User-Agent": ua})
    try:
        with urllib.request.urlopen(req, timeout=60) as resp:
            data = json.load(resp)
    except (urllib.error.URLError, urllib.error.HTTPError, json.JSONDecodeError):
        sys.exit(3)
    for tag in data.get("results") or []:
        name = tag.get("name") or ""
        ts = tag.get("last_updated") or ""
        if name != "latest" and name.startswith(needle) and ts >= best_ts:
            best_ts = ts
            best_name = name
    url = data.get("next")
sys.stdout.write(best_name)
PY
}

is_tarball_key() {
    [[ "$1" == "latest" || "$1" == "10.3" || "$1" == "10.3.0" || "$1" == "${PIN_ID}" ]]
}

[[ -n "${ROCM}" ]] || unrecognized

if [[ "${IMAGE}" != "baseimage" ]] && is_tarball_key "${ROCM}"; then
    pin_tarball
elif [[ "${ROCM}" == "latest" ]]; then
    not_series
elif [[ "${ROCM}" =~ ^[0-9]+\.[0-9]+\.[0-9]+a[0-9]{8}$ ]]; then
    [[ "${IMAGE}" == "baseimage" ]] && not_series
    overlay_from_id "${ROCM}"
elif [[ "${ROCM}" =~ ^[0-9]+\.[0-9]+$ || "${ROCM}" =~ ^[0-9]+\.[0-9]+\.[0-9]+$ ]]; then
    if [[ "${ROCM}" =~ ^[0-9]+\.[0-9]+$ ]]; then
        needle="rocm${ROCM}."
        padded="${ROCM}.0"
    else
        needle="rocm${ROCM}_"
        padded="${ROCM}"
    fi
    if [[ "${IMAGE}" != "tarball" ]]; then
        st=0
        tag="$(hub_tag "${needle}")" || st=$?
        if [[ "${st}" -ne 0 ]]; then
            echo "Failed to list rocm/vllm tags from Docker Hub." >&2
            exit 2
        fi
        if [[ -n "${tag}" ]]; then
            ver="${tag#rocm}"
            ver="${ver%%_*}"
            write_env "${ver}" "Dockerfile.baseimage" "rocm/vllm:${tag}" ""
            exit 0
        fi
        if [[ "${IMAGE}" == "baseimage" ]]; then
            echo "No rocm/vllm tag matching ${needle}. Set IMAGE=tarball in .env.config and re-run select." >&2
            exit 2
        fi
    fi
    if [[ "${IMAGE}" != "baseimage" ]]; then
        overlay_from_prefix "${padded}"
    fi
else
    unrecognized
fi
