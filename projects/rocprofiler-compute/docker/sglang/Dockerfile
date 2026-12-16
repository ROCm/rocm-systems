# ROCm SGLang validation image. SGLang is built from git on TheRock wheels.
# Not an AMD-certified SGLang product. Index: https://nightly.repo.amd.com/rocm/whl-next/
# Build from the rocprofiler-compute project root. COPY paths are relative to that context:
#   docker build -f docker/sglang/Dockerfile .
# GFX_ARCH selects the wheel extra (gfx942, gfx950, gfx1250). Default is gfx950.
# Override ROCM_DIST_NAME for another GPU. The dist is for cmake only. It is not on PATH.
FROM ubuntu:24.04

RUN apt-get update && apt-get install -y \
    curl ca-certificates git locales libnuma1 libsqlite3-dev \
    python3.12 python3.12-venv python3.12-dev python3-pip \
    cmake ninja-build build-essential \
    pkg-config libdw-dev zlib1g-dev \
    && locale-gen en_US.UTF-8 \
    && rm -rf /var/lib/apt/lists/*

RUN curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal
ENV PATH="/root/.cargo/bin:${PATH}"

# Same TheRock nightly as Dockerfile.therock.tarball.vllm (d20261202 / 10.3.0a20261202).
ARG ROCM_VERSION=10.3.0a20261202
ARG GFX_ARCH=gfx950
# Pin a tag or SHA. Rebuilds stay on this revision; bump ARG to move.
ARG SGLANG_GIT_REF=37b34bee50ed714fae7cd419b68051ba65c4c335
# AITER pin from sgl-project/sglang docker/rocm.Dockerfile (gfx950 ROCm 10 flavor).
ARG AITER_REPO=https://github.com/ROCm/aiter.git
ARG AITER_COMMIT=581579ab51ca26ddd4a08a6aa6aa983a78aaf276

RUN python3.12 -m venv /rocm-venv && \
    /rocm-venv/bin/pip install --upgrade pip && \
    /rocm-venv/bin/pip install \
        --index-url https://nightly.repo.amd.com/rocm/whl-next/ \
        "rocm[profiler,devel,libraries,device-${GFX_ARCH}]==${ROCM_VERSION}" \
        "torch[device-${GFX_ARCH}]==2.14.0+rocm${ROCM_VERSION}" \
        "torchvision[device-${GFX_ARCH}]==0.29.0+rocm${ROCM_VERSION}" \
        "torchaudio==2.11.0.3+rocm${ROCM_VERSION}"

RUN /rocm-venv/bin/rocm-sdk init

# Matching dist: cmake packages and headers for the native tool. Not on PATH.
ARG ROCM_DIST_URL=https://nightly.repo.amd.com/rocm/core/tarball
ARG ROCM_DIST_NAME=therock-dist-linux-gfx950-dcgpu-10.3.0a20261202.tar.gz
RUN mkdir -p /opt/rocm && \
    curl -fL "${ROCM_DIST_URL}/${ROCM_DIST_NAME}" | tar -xz -C /opt/rocm

ENV VIRTUAL_ENV=/rocm-venv \
    PATH="/opt/sglang-benchmarks:/rocm-venv/bin:/rocm-venv/lib/python3.12/site-packages/_rocm_sdk_devel/bin:${PATH}" \
    LD_LIBRARY_PATH="/rocm-venv/lib/python3.12/site-packages/_rocm_sdk_devel/lib:/rocm-venv/lib/python3.12/site-packages/_rocm_sdk_devel/lib/rocm_sysdeps/lib" \
    ROCM_PATH="/rocm-venv/lib/python3.12/site-packages/_rocm_sdk_devel" \
    HIP_PATH="/rocm-venv/lib/python3.12/site-packages/_rocm_sdk_devel" \
    HIP_DEVICE_LIB_PATH="/rocm-venv/lib/python3.12/site-packages/_rocm_sdk_devel/lib/llvm/amdgcn/bitcode" \
    CPLUS_INCLUDE_PATH="/rocm-venv/lib/python3.12/site-packages/_rocm_sdk_devel/include/hipccl" \
    CPATH="/rocm-venv/lib/python3.12/site-packages/_rocm_sdk_devel/include/hipccl" \
    PYTHONPATH="/opt/aiter:/rocm-venv/lib/python3.12/site-packages/_rocm_sdk_core/share/amd_smi" \
    ROCPROFILER_COMPUTE_VENV=/opt/rocprofiler-compute-venv \
    BENCHMARK_RESULTS=/results \
    HF_HOME=/models \
    TRITON_CACHE_DIR=/root/.cache/triton \
    AITER_USE_SYSTEM_TRITON=1 \
    SGLANG_USE_AITER=1

RUN git clone --filter=blob:none "${AITER_REPO}" /opt/aiter && \
    git -C /opt/aiter fetch --depth 1 origin "${AITER_COMMIT}" && \
    git -C /opt/aiter checkout --force FETCH_HEAD && \
    git -C /opt/aiter submodule update --init --recursive && \
    /rocm-venv/bin/pip install -r /opt/aiter/requirements.txt && \
    cd /opt/aiter && \
    GPU_ARCHS="${GFX_ARCH}" /rocm-venv/bin/pip install --config-settings editable_mode=compat -e .

RUN git clone --filter=blob:none https://github.com/sgl-project/sglang.git /opt/sglang && \
    git -C /opt/sglang fetch --depth 1 origin "${SGLANG_GIT_REF}" && \
    git -C /opt/sglang checkout --force FETCH_HEAD && \
    /rocm-venv/bin/pip freeze | grep -E '^(torch|triton|rocm)==' > /tmp/keep.txt && \
    cd /opt/sglang && \
    cp python/pyproject_other.toml python/pyproject.toml && \
    cd python/sglang/kernels/aot && \
    rm -f pyproject.toml && \
    mv pyproject_rocm.toml pyproject.toml && \
    sed -i 's/"-std=c++17"/"-std=c++20"/' setup_rocm.py && \
    AMDGPU_TARGET="${GFX_ARCH}" /rocm-venv/bin/python setup_rocm.py install && \
    cd /opt/sglang && \
    /rocm-venv/bin/pip install -c /tmp/keep.txt -e "python[srt_hip]"

ARG COMPUTE=
COPY . /tmp/rocprofiler-compute
COPY docker/setup-rocprofiler-compute-develop.sh /usr/local/bin/setup-rocprofiler-compute-develop.sh
RUN mkdir -p /results /models && \
    chmod +x /usr/local/bin/setup-rocprofiler-compute-develop.sh && \
    if [ -n "${COMPUTE}" ] && [ "${COMPUTE}" != "working-tree" ]; then \
        echo "COMPUTE must be empty or working-tree, got '${COMPUTE}'." >&2; \
        exit 1; \
    elif [ "${COMPUTE}" = "working-tree" ]; then \
        python3.12 -m venv /opt/rocprofiler-compute-venv && \
        /opt/rocprofiler-compute-venv/bin/pip install --upgrade pip && \
        /opt/rocprofiler-compute-venv/bin/pip install -r /tmp/rocprofiler-compute/requirements.txt && \
        sdk_config="$(find /opt/rocm -name rocprofiler-sdkConfig.cmake -print -quit)" && \
        if [ -z "${sdk_config}" ]; then \
            echo "rocprofiler-sdkConfig.cmake not found under /opt/rocm." >&2; \
            exit 1; \
        fi && \
        cmake -S /tmp/rocprofiler-compute -B /tmp/rocprofiler-compute-build \
            -DPython3_EXECUTABLE=/opt/rocprofiler-compute-venv/bin/python \
            -DCMAKE_INSTALL_PREFIX=/opt/rocprofiler-compute \
            -DCMAKE_PREFIX_PATH=/opt/rocm \
            -Drocprofiler-sdk_DIR="$(dirname "${sdk_config}")" && \
        cmake --build /tmp/rocprofiler-compute-build -j "$(nproc)" && \
        cmake --install /tmp/rocprofiler-compute-build && \
        sed -i "1s|.*|#!/opt/rocprofiler-compute-venv/bin/python|" \
            /opt/rocprofiler-compute/bin/rocprof-compute && \
        ln -s /opt/rocprofiler-compute/bin/rocprof-compute /usr/local/bin/rocprof-compute && \
        printf 'working-tree\n' > /opt/compute.source && \
        rm -rf /tmp/rocprofiler-compute /tmp/rocprofiler-compute-build; \
    else \
        rm -rf /tmp/rocprofiler-compute; \
    fi

WORKDIR /opt/sglang-benchmarks
ENTRYPOINT ["/usr/local/bin/setup-rocprofiler-compute-develop.sh"]
CMD ["/bin/bash"]
