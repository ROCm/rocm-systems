#!/usr/bin/env bash
#SBATCH --job-name=rccl-gin
#SBATCH --nodes=1
#SBATCH --ntasks=8
#SBATCH --partition=interactive
#SBATCH --exclusive
#SBATCH --time=04:00:00
#SBATCH --output=%x-%j.out
#SBATCH --error=%x-%j.err
#
# Compute-node orchestrator for the RCCL/rocSHMEM GIN CI job (baremetal
# translation of docker_build_test.bash + dockerfile-gin-fast-path), invoked
# from .github/workflows/rccl-suite.yml (suite=gin) via submit_slurm_job.py.
# On one 8-GPU node:
#   1. consume ROCm (provisioned on the head node) via .ci-out/rocm.env
#   2. lib/build-ompi.sh      build OpenMPI (--with-rocm) -> ompi.env
#   3. projects/rccl  install.sh  build RCCL (GIN), then build
#      rccl-UnitTestsFixtures, the ConnCheck host/device tests, and
#      rccl-UnitTestsGinSdmaBroadcastPolicy, rccl-UnitTestsGinSdmaAllGatherPolicy -> rccl.env
#   4. projects/rccl-tests        build rccl-tests (DEVICE_API + GIN)
#   5. rccl-UnitTestsGinAnvilSdmaFactory  SDMA factory gtest (single-node)
#   6. run-gin-ci.sh              run the GIN tests (non-gating)
#
# No rocSHMEM build: a GIN librccl.so is self-contained (compiles the GIN host
# code it needs from the rocshmem *source* tree, links no rocshmem library), so
# the CI needs the rocshmem source checkout only, not an install.
#
# Required env (from the workflow via `sbatch --export=ALL,...`):
#   RCCL_DEVICE_API_WORKDIR   GHA workspace (rocm-systems root)
# Optional env:
#   RCCL_AMDGPU_TARGETS       GPU arch (default: gfx950)
#   RCCL_DEVICE_API_CACHE     Cache root, shared with head node (default: /apps/rccl-ci)

set -euo pipefail

echo "=== sbatch gin on $(hostname) ==="
date -Is
env | grep -E '^SLURM_' | sort || true
echo

workdir="${RCCL_DEVICE_API_WORKDIR:?RCCL_DEVICE_API_WORKDIR must be exported from the workflow}"
cd "${workdir}"

ci_dir="${workdir}/projects/rccl/tools/ci"
gpu_targets="${RCCL_AMDGPU_TARGETS:-gfx950}"

# Phase-split logs into build-%j and test-%j (SLURM_SUBMIT_DIR = the *-logs dir).
logs_dir="${SLURM_SUBMIT_DIR:-$(pwd)}"
jid="${SLURM_JOB_ID:-local}"
build_out="${logs_dir}/build-${jid}.out"; build_err="${logs_dir}/build-${jid}.err"
test_out="${logs_dir}/test-${jid}.out";   test_err="${logs_dir}/test-${jid}.err"

# Cap parallelism (nodes report nproc=384; -j384 thrashes the C++ compile).
if [[ -z "${RCCL_BUILD_JOBS:-}" ]]; then
  nproc_count="$(nproc)"
  RCCL_BUILD_JOBS=$(( nproc_count < 32 ? nproc_count : 32 ))
fi
export RCCL_BUILD_JOBS
build_jobs="${RCCL_BUILD_JOBS}"

# --- build phase -> build-%j.{out,err}. Runs in a subshell so any failure (a
# hard `exit` or a set -e abort) is caught below and skips the test phase. ---
build_rc=0
(
# 1) ROCm: provisioned on the head node from TheRock CI artifacts; consume the
# workspace tree via rocm.env.
echo "==> [1/6] use ROCm (provisioned from TheRock artifacts on head node)"
rocm_env="${workdir}/.ci-out/rocm.env"
if [[ ! -f "${rocm_env}" ]]; then
  echo "ERROR: ${rocm_env} not found. The workflow must run 'Provision ROCm" >&2
  echo "       from TheRock artifacts' on the head node before sbatch." >&2
  exit 1
fi
set -a
# shellcheck source=/dev/null
source "${rocm_env}"
set +a
if [[ ! -x "${ROCM_PATH:-}/bin/hipcc" ]]; then
  echo "ERROR: ROCM_PATH='${ROCM_PATH:-}' (from rocm.env) has no bin/hipcc" >&2
  exit 1
fi
echo "    ROCM_PATH=${ROCM_PATH} ROCM_RELEASE=${ROCM_RELEASE:-<unset>}"
echo "    hipcc: $("${ROCM_PATH}/bin/hipcc" --version 2>/dev/null | head -n1)"

export HIP_PATH="${ROCM_PATH}"
export PATH="${ROCM_PATH}/bin:${ROCM_PATH}/llvm/bin:${ROCM_PATH}/lib/llvm/bin:${PATH}"
export LD_LIBRARY_PATH="${ROCM_PATH}/lib:${LD_LIBRARY_PATH:-}"
export CMAKE_PREFIX_PATH="${ROCM_PATH}/lib/cmake:${ROCM_PATH}${CMAKE_PREFIX_PATH:+:${CMAKE_PREFIX_PATH}}"

# 2) OpenMPI: built here against ROCM_PATH into the per-job workspace cache
# (no shared cache), then ompi.env (MPI_HOME) is sourced below.
echo "==> [2/6] build OpenMPI"
"${ci_dir}/lib/build-ompi.sh"
set -a
# shellcheck source=/dev/null
source "${workdir}/.ci-out/ompi.env"
set +a
export PATH="${MPI_HOME}/bin:${PATH}"

# Ensure `import yaml` works for the build; must be sourced so the venv persists.
# shellcheck source=/dev/null
source "${ci_dir}/lib/ensure-python-yaml.sh"

# 3) RCCL with GIN. install.sh --rocshmem-gin compiles the GIN host code it needs
# straight from the in-tree projects/rocshmem *source* (auto-detected) and builds
# no rocshmem library — librccl.so is self-contained. Build rccl-UnitTestsFixtures
# plus the GIN gtest binaries in a second step (reconfigure BUILD_TESTS=ON).
# Do not pass install.sh -t: that builds every test
# executable and can compile plugin tests before hipify headers exist under
# parallel -j and abort before librccl.so is installed.
echo "==> [3/6] build RCCL (GIN, targets=${gpu_targets})"
rccl_src="${workdir}/projects/rccl"
rccl_prefix="${workdir}/.ci-out/rccl-install"
rccl_build="${rccl_src}/build/release"
rccl_fixtures_bin="${rccl_build}/test/rccl-UnitTestsFixtures"
rccl_conn_plugin_bin="${rccl_build}/test/rccl-UnitTestsGinAnvilPlugin"
rccl_conn_device_bin="${rccl_build}/test/rccl-UnitTestsGinAnvilConnCheckDevice"
rccl_bcast_policy_ut_bin="${rccl_build}/test/rccl-UnitTestsGinSdmaBroadcastPolicy"
rccl_ag_policy_ut_bin="${rccl_build}/test/rccl-UnitTestsGinSdmaAllGatherPolicy"
rccl_mpi_ut_bin="${rccl_build}/test/rccl-UnitTestsMPI"
rm -rf "${rccl_prefix}"
(
  cd "${rccl_src}"
  MPI_PATH="${MPI_HOME}" ./install.sh -j "${build_jobs}" \
    --amdgpu_targets="${gpu_targets}" \
    --prefix="${rccl_prefix}" \
    --rocshmem-gin --no_clean
)
if [[ ! -f "${rccl_prefix}/lib/librccl.so" && ! -f "${rccl_prefix}/lib/librccl.so.1" ]]; then
  echo "ERROR: no librccl.so under ${rccl_prefix}/lib" >&2
  ls -la "${rccl_prefix}/lib" 2>/dev/null >&2 || true
  exit 1
fi
# CMake's namelink (librccl.so) may be a GNU ld script, not an ELF.
# The shipped library that carries .hip_fatbin is librccl.so.1 / .so.1.0.
# Prefer a real ELF so readelf/objcopy see the fatbin section (GIN CI on
# d913f3f7c4 failed this pin on the namelink after device-link produced a
# 27.7 MiB .hip_fatbin in the build-tree library).
rccl_readelf() {
  if command -v llvm-readelf >/dev/null 2>&1; then
    llvm-readelf "$@"
  else
    readelf "$@"
  fi
}
# Arg is an install prefix (lib under <prefix>/lib) or a build-tree dir (lib
# directly in it); try both layouts.
resolve_librccl_elf() {
  local prefix="$1"
  local cand
  for cand in \
      "${prefix}/lib/librccl.so.1.0" \
      "${prefix}/lib/librccl.so.1" \
      "${prefix}/lib/librccl.so" \
      "${prefix}/librccl.so.1.0" \
      "${prefix}/librccl.so.1" \
      "${prefix}/librccl.so"; do
    if [[ -e "${cand}" ]] && rccl_readelf -h "${cand}" >/dev/null 2>&1; then
      printf '%s\n' "${cand}"
      return 0
    fi
  done
  return 1
}
librccl="$(resolve_librccl_elf "${rccl_prefix}")" || {
  echo "ERROR: no ELF librccl under ${rccl_prefix}/lib" >&2
  ls -la "${rccl_prefix}/lib"/librccl.so* 2>/dev/null >&2 || true
  file "${rccl_prefix}/lib"/librccl.so* 2>/dev/null >&2 || true
  exit 1
}
# The #10930 regression was an unlinked conn-check fatbin. Pin the two kernel
# names in the shipped .hip_fatbin section, not host stubs / registration text.
assert_conn_check_kernels_in_fatbin() {
  local lib="$1"
  if ! rccl_readelf -S "${lib}" 2>/dev/null | grep -q '\.hip_fatbin'; then
    echo "ERROR: ${lib} has no .hip_fatbin section" >&2
    rccl_readelf -S "${lib}" >&2 || true
    exit 1
  fi
  local fatbin
  fatbin="$(mktemp)"
  if llvm-objcopy -O binary --only-section=.hip_fatbin "${lib}" "${fatbin}" 2>/dev/null \
     || objcopy -O binary --only-section=.hip_fatbin "${lib}" "${fatbin}" 2>/dev/null; then
    :
  else
    echo "ERROR: could not extract .hip_fatbin from ${lib}" >&2
    rm -f "${fatbin}"
    exit 1
  fi
  # The section is an offload bundle, compressed under ENABLE_COMPRESS, so the
  # names are only visible in the unbundled code objects. Check every GPU target.
  local targets target kernel code_object
  if ! targets="$(clang-offload-bundler --type=o --input="${fatbin}" --list 2>&1)"; then
    echo "ERROR: could not list the bundles in ${lib} .hip_fatbin: ${targets}" >&2
    rm -f "${fatbin}"
    exit 1
  fi
  targets="$(grep -E '^hip(v4)?-' <<< "${targets}" || true)"
  if [[ -z "${targets}" ]]; then
    echo "ERROR: ${lib} .hip_fatbin has no GPU code objects" >&2
    rm -f "${fatbin}"
    exit 1
  fi
  code_object="$(mktemp)"
  for target in ${targets}; do
    if ! clang-offload-bundler --type=o --input="${fatbin}" --unbundle \
         --targets="${target}" --output="${code_object}"; then
      echo "ERROR: could not unbundle ${target} from ${lib} .hip_fatbin" >&2
      rm -f "${fatbin}" "${code_object}"
      exit 1
    fi
    for kernel in ginAnvilConnWriteKernel ginAnvilConnCheckKernel; do
      if ! grep -qa "${kernel}" "${code_object}"; then
        echo "ERROR: ${kernel} missing from ${lib} .hip_fatbin ${target} (conn-check not device-linked)" >&2
        rm -f "${fatbin}" "${code_object}"
        exit 1
      fi
    done
  done
  rm -f "${fatbin}" "${code_object}"
}
assert_conn_check_kernels_in_fatbin "${librccl}"
echo "    conn-check kernels present in ${librccl} .hip_fatbin"

echo "==> [3/6] build fixtures, ConnCheck, GinSdmaBroadcastPolicy, GinSdmaAllGatherPolicy, GinAnvilSdmaFactory, and UnitTestsMPI"
(
  cd "${rccl_build}"
  # ENABLE_MPI_TESTS is what creates the rccl-UnitTestsMPI target (test/
  # CMakeLists.txt gates add_executable on it) and it defaults OFF. It also
  # switches librccl to -fvisibility=default, because the MPI tests link
  # internal symbols, so turning it on here forces librccl to recompile.
  # install.sh cannot carry it: --enable-mpi-tests is refused on a release
  # build, and the visibility branch only applies once BUILD_TESTS is on,
  # which first happens at this step. MPI_PATH is read from the environment
  # by test/CMakeLists.txt.
  MPI_PATH="${MPI_HOME}" cmake . \
    -DBUILD_TESTS=ON \
    -DENABLE_MPI_TESTS=ON \
    -DMPI_PATH="${MPI_HOME}"
  make -j"${build_jobs}" \
    rccl-UnitTestsFixtures \
    rccl-UnitTestsGinAnvilPlugin \
    rccl-UnitTestsGinRocshmemGdaPlugin \
    rccl-UnitTestsGinAnvilConnCheckDevice \
    rccl-UnitTestsGinSdmaBroadcastPolicy \
    rccl-UnitTestsGinSdmaAllGatherPolicy \
    rccl-UnitTestsGinAnvilSdmaFactory \
    rccl-UnitTestsMPI
)
if [[ ! -x "${rccl_fixtures_bin}" ]]; then
  echo "ERROR: rccl-UnitTestsFixtures not built at ${rccl_fixtures_bin}" >&2
  ls -la "$(dirname "${rccl_fixtures_bin}")" 2>/dev/null >&2 || true
  exit 1
fi
if [[ ! -x "${rccl_bcast_policy_ut_bin}" ]]; then
  echo "ERROR: rccl-UnitTestsGinSdmaBroadcastPolicy not built at ${rccl_bcast_policy_ut_bin}" >&2
  ls -la "$(dirname "${rccl_bcast_policy_ut_bin}")" 2>/dev/null >&2 || true
  exit 1
fi
if [[ ! -x "${rccl_ag_policy_ut_bin}" ]]; then
  echo "ERROR: rccl-UnitTestsGinSdmaAllGatherPolicy not built at ${rccl_ag_policy_ut_bin}" >&2
  ls -la "$(dirname "${rccl_ag_policy_ut_bin}")" 2>/dev/null >&2 || true
  exit 1
fi
if [[ ! -x "${rccl_conn_plugin_bin}" || ! -x "${rccl_conn_device_bin}" ]]; then
  echo "ERROR: ConnCheck unit tests were not built under ${rccl_build}/test" >&2
  ls -la "${rccl_build}/test" 2>/dev/null >&2 || true
  exit 1
fi
if [[ ! -x "${rccl_mpi_ut_bin}" ]]; then
  echo "ERROR: rccl-UnitTestsMPI not built at ${rccl_mpi_ut_bin}" >&2
  ls -la "$(dirname "${rccl_mpi_ut_bin}")" 2>/dev/null >&2 || true
  exit 1
fi
echo "    rccl-UnitTestsFixtures: ${rccl_fixtures_bin}"
echo "    rccl-UnitTestsGinSdmaBroadcastPolicy: ${rccl_bcast_policy_ut_bin}"
echo "    rccl-UnitTestsGinSdmaAllGatherPolicy: ${rccl_ag_policy_ut_bin}"
echo "    rccl-UnitTestsGinAnvilPlugin: ${rccl_conn_plugin_bin}"
echo "    rccl-UnitTestsGinAnvilConnCheckDevice: ${rccl_conn_device_bin}"
echo "    rccl-UnitTestsMPI: ${rccl_mpi_ut_bin}"

# Locate the in-tree RCCL CMake package config. rccl-tests' find_package(RCCL)
# otherwise resolves roc::rccl to the nightly ROCm (its toolchain prepends
# ${ROCM_PATH} to CMAKE_PREFIX_PATH). Pin RCCL_DIR to force THIS build.
rccl_cfg="$(ls "${rccl_prefix}"/lib*/cmake/rccl/*[Cc]onfig.cmake 2>/dev/null | head -n1)"
if [[ -z "${rccl_cfg}" ]]; then
  echo "ERROR: no RCCL cmake config under ${rccl_prefix}/lib*/cmake/rccl" >&2
  ls -laR "${rccl_prefix}"/lib*/cmake 2>/dev/null >&2 || true
  exit 1
fi
rccl_cmake_dir="$(dirname "${rccl_cfg}")"
echo "    in-tree RCCL cmake config: ${rccl_cmake_dir}"

# 4) rccl-tests (DEVICE_API + GIN). allreduce fails to build; -k keeps going
# so alltoall_perf still lands (matches the Dockerfile's `make -k || true`).
echo "==> [4/6] build rccl-tests (ENABLE_DEVICE_API + ENABLE_ROCSHMEM_GIN)"
rccl_tests_src="${workdir}/projects/rccl-tests"
rccl_tests_build="${workdir}/.ci-out/rccl-tests-build"

# rccl-tests consumes GIN entirely through roc::rccl (self-contained librccl):
# no rocshmem find_package, no roc::rocshmem link, no ROCSHMEM_INSTALL_DIR.
rm -rf "${rccl_tests_build}"; mkdir -p "${rccl_tests_build}"
(
  cd "${rccl_tests_build}"
  cmake -DCMAKE_BUILD_TYPE=Release -DUSE_MPI=ON \
    -DENABLE_DEVICE_API=ON -DENABLE_ROCSHMEM_GIN=ON \
    -DRCCL_DIR="${rccl_cmake_dir}" \
    -DCMAKE_PREFIX_PATH="${rccl_prefix};${MPI_HOME}" \
    -DGPU_TARGETS="${gpu_targets}" \
    "${rccl_tests_src}"
  make -j"${build_jobs}" -k || true
)
if [[ ! -x "${rccl_tests_build}/alltoall_perf" ]]; then
  echo "ERROR: alltoall_perf not built under ${rccl_tests_build}" >&2
  ls -la "${rccl_tests_build}" 2>/dev/null >&2 || true
  exit 1
fi
if [[ ! -x "${rccl_tests_build}/broadcast_perf" ]]; then
  echo "ERROR: broadcast_perf not built under ${rccl_tests_build}" >&2
  ls -la "${rccl_tests_build}" 2>/dev/null >&2 || true
  exit 1
fi
if [[ ! -x "${rccl_tests_build}/all_gather_perf" ]]; then
  echo "ERROR: all_gather_perf not built under ${rccl_tests_build}" >&2
  ls -la "${rccl_tests_build}" 2>/dev/null >&2 || true
  exit 1
fi
if [[ ! -x "${rccl_tests_build}/gather_perf" ]]; then
  echo "ERROR: gather_perf not built under ${rccl_tests_build}" >&2
  ls -la "${rccl_tests_build}" 2>/dev/null >&2 || true
  exit 1
fi

# Fail if librccl.so has any undefined rocshmem/envvar host symbol: GIN must be
# self-contained. nm -u lists only undefined (U) symbols, so the exported GDA
# API (rocshmem_gin_*, type T) is not matched. resolve_librccl_elf skips the
# namelink ld script, which nm cannot read.
echo "== rocshmem self-containment gate =="
librccl="$(resolve_librccl_elf "${rccl_prefix}")" || {
  echo "  ERROR: no readable librccl.so ELF under ${rccl_prefix}/lib" >&2
  exit 1
}
if nm -DuC "${librccl}" | grep -iE "rocshmem|envvar|IBVWrapper"; then
  echo "  ERROR: librccl.so has undefined rocshmem symbols" >&2
  exit 1
fi
echo "  OK: librccl.so leaves no rocshmem host symbol unresolved"

# Also fail if librccl.so EXPORTS a rocSHMEM C++ function. This must run against
# the build-tree library (ENABLE_MPI_TESTS=ON => -fvisibility=default), NOT the
# installed one: the install is built with BUILD_TESTS off, so librccl is already
# hidden target-wide and would pass even if the per-file -fvisibility=hidden on
# the copied leaves (anvil.cpp, provider_gda_mlx5.cpp) regressed. Under default
# visibility those leaves are the only thing keeping rocSHMEM's own functions out
# of .dynsym; a leak would let an app's own rocSHMEM interpose these calls.
#
# Match only symbols whose DEFINING name is in the rocshmem:: namespace (demangled
# name begins with 'rocshmem::'), i.e. 'nm' column 3 starts with it. Excluded:
#   - our exported rocshmem_gin_* API (begins rocshmem_gin, no '::') and its
#     rocshmem_gin_qp_set:: methods, which legitimately take rocshmem:: params;
#   - std:: template instantiations over rocshmem:: types (std::vector<rocshmem::..>)
#     -- these mention rocshmem:: mid-name but are STL-owned weak symbols.
librccl_build="$(resolve_librccl_elf "${rccl_build}")" || {
  echo "  ERROR: no build-tree librccl.so ELF under ${rccl_build}" >&2
  exit 1
}
rocshmem_exports() {
  nm -DC --defined-only "${librccl_build}" | awk '$3 ~ /^rocshmem::/ {print}'
}
if rocshmem_exports | grep -q .; then
  echo "  ERROR: ${librccl_build} exports rocSHMEM C++ symbols (expected hidden):" >&2
  rocshmem_exports | sed 's/^/    /' >&2
  exit 1
fi
echo "  OK: build-tree librccl.so exports no rocSHMEM C++ symbol"

# Hand the install/build locations to the run stage.
{
  printf 'export RCCL_INSTALL_PREFIX=%q\n' "${rccl_prefix}"
  printf 'export RCCL_TESTS_BIN_DIR=%q\n' "${rccl_tests_build}"
  printf 'export RCCL_TESTS_DIR=%q\n' "${rccl_tests_src}"
  printf 'export RCCL_FIXTURES_BIN_DIR=%q\n' "$(dirname "${rccl_fixtures_bin}")"
  printf 'export RCCL_BUILD_LIB_DIR=%q\n' "${rccl_build}"
} > "${workdir}/.ci-out/rccl.env"
) > "${build_out}" 2> "${build_err}" || build_rc=$?
echo "==> build phase logs: ${build_out} / ${build_err}"

# Skip the test phase if the build failed (testing a broken build is pointless).
if [[ "${build_rc}" -ne 0 ]]; then
  echo "ERROR: build phase failed (rc=${build_rc}); skipping GIN tests." >&2
  echo "----- last 60 lines of ${build_err} -----" >&2
  tail -n 60 "${build_err}" >&2 || true
  exit "${build_rc}"
fi

# Re-source env files written by the build subshell — ROCM_PATH,
# RCCL_INSTALL_PREFIX, RCCL_TESTS_BIN_DIR etc. don't survive the subshell.
set -a
for _env in rocm ompi rccl; do
  _f="${workdir}/.ci-out/${_env}.env"
  # shellcheck source=/dev/null
  [[ -f "${_f}" ]] && source "${_f}"
done
set +a

# --- unit test: SDMA factory gtest (single-node, no MPI needed). ---
# Self-contained: compiles factory + anvil.cpp directly, no librccl.so link.
echo "==> [5/6] run SDMA factory unit tests"
sdma_factory_test="${RCCL_FIXTURES_BIN_DIR}/rccl-UnitTestsGinAnvilSdmaFactory"
if [[ -x "${sdma_factory_test}" ]]; then
  _sysdeps_lib=""
  for _sp in "${ROCM_PATH}/lib/rocm_sysdeps/lib" "${ROCM_PATH}/core/lib/rocm_sysdeps/lib"; do
    [[ -d "${_sp}" ]] && _sysdeps_lib="${_sp}"
  done
  export LD_LIBRARY_PATH="${RCCL_INSTALL_PREFIX}/lib:${ROCM_PATH}/lib${_sysdeps_lib:+:${_sysdeps_lib}}:${LD_LIBRARY_PATH:-}"
  "${sdma_factory_test}" --gtest_output="xml:${logs_dir}/sdma-factory-test.xml" \
    || echo "WARNING: SDMA factory unit tests failed (non-gating)" >&2
else
  echo "  SKIP: ${sdma_factory_test} not found (BUILD_TESTS may be off)"
fi

# --- test phase -> test-%j.{out,err}. Don't fail the sbatch on test failures
# (that would look like a build/infra failure); drop a `tests-failed` sentinel
# instead, which the workflow turns into a red (non-gating for gin) result. ---
test_rc=0
{
echo "==> [6/6] run GIN tests"
"${ci_dir}/run-gin-ci.sh"
} > "${test_out}" 2> "${test_err}" || test_rc=$?
echo "==> test phase logs: ${test_out} / ${test_err}"
if [[ "${test_rc}" -ne 0 ]]; then
  echo "GIN tests failed (rc=${test_rc}); non-gating (sentinel written)." >&2
  # Capture the "FAILED / SKIPPED RUNS" summary into the sentinel so the workflow
  # can show exactly which tests failed, not just a red check.
  sed -n '/=== FAILED \/ SKIPPED RUNS/,$p' "${test_out}" > "${logs_dir}/tests-failed" 2>/dev/null || true
  [[ -s "${logs_dir}/tests-failed" ]] \
    || echo "GIN tests failed (rc=${test_rc}); see the test log group." > "${logs_dir}/tests-failed"
fi
