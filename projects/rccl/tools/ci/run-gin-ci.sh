#!/usr/bin/env bash
# Run the RCCL/rocSHMEM GIN test suite (baremetal translation of
# docker_build_test.bash) against the freshly built rocSHMEM + RCCL + rccl-tests.
#
# Consumes the .ci-out/*.env fragments written by the build stages (ROCM_PATH,
# MPI_HOME, RCCL_INSTALL_PREFIX, RCCL_TESTS_BIN_DIR) or the
# same values from the environment (gin.sbatch exports them).
#
# Each run is timed and summarized; exits non-zero if any failed. gin.sbatch keeps
# test failures non-gating (separate red check). Jira AICOMRCCL-1478: Enable GIN test gating.
#
# Environment overrides:
#   NP             MPI ranks per run         (default: 8)
#   MSG_SIZE       Per-rank message size     (default: 33554432 = 32 MiB)
#   BENCH_TIMEOUT  Per-test wall-clock cap   (default: 600s)
#   BENCH_KILL_AFTER  SIGKILL grace          (default: 30s)
#   CONFIG         Test-matrix JSON          (default: lib/gin-tests.json)
#   RCCL_CI_DEBUG  Set to 1 to add the config's debug_env to every run
#   RCCL_CI_DEBUG_DIR  Dir for NCCL_DEBUG_FILE output when RCCL_CI_DEBUG=1
#                  (default: ${SLURM_SUBMIT_DIR:-$PWD}/nccl-debug)
#   RCCL_TESTS_DIR     rccl-tests source tree (default: $WORKDIR/projects/rccl-tests)
#   GIN_PYTEST_TIMEOUT Wall-clock cap for pytest matrix entries (default: 1800s)
#   GIN_PYTEST_HW_CASES  mpirun cases under -k GinSdma (default: 9). Offline
#                  parser/tier guards do not launch and are not counted.
#   GIN_PYTEST_REDUCE_HW_CASES  mpirun cases rccl-gin-reduce-pytest selects
#                  (default: 18)
#   RCCL_TESTS_BCAST_GIN_TYPE  NCCL_GIN_TYPE for Broadcast pytest (default: 7)
#   RCCL_TESTS_{BCAST,REDUCE}_TIMEOUT_S / RCCL_TESTS_{BCAST,REDUCE}_CONN_RETRIES
#                  Inner pytest launch budget. Unset → derived so
#                  HW_CASES * retries * TIMEOUT_S is strictly under
#                  GIN_PYTEST_TIMEOUT minus kill-after and slack. Needed
#                  because GNU timeout killing pytest does not killpg the
#                  mpirun session (start_new_session=True); pytest's own
#                  TimeoutExpired handler is what reaps the group.

set -euo pipefail

NP="${NP:-8}"
MSG_SIZE="${MSG_SIZE:-33554432}"
BENCH_TIMEOUT="${BENCH_TIMEOUT:-600s}"
BENCH_KILL_AFTER="${BENCH_KILL_AFTER:-30s}"
GIN_PYTEST_TIMEOUT="${GIN_PYTEST_TIMEOUT:-1800s}"
# Hardware launches selected by rccl-gin-bcast-pytest (-k GinSdma): 6 segmented
# (2 sizes x 3 dtypes) + scatter-allgather + 2 hang guards.
GIN_PYTEST_HW_CASES="${GIN_PYTEST_HW_CASES:-9}"
# rccl-gin-reduce-pytest: default LL cap (2) + -t 2 (2) + rejects (3) +
# SDMA threshold (2) + default SDMA threshold (2) + default SDMA tier without
# -V (4) + SDMA tier on two ranks (8).
GIN_PYTEST_REDUCE_HW_CASES="${GIN_PYTEST_REDUCE_HW_CASES:-23}"

script_dir="$(cd "$(dirname "$0")" && pwd)"
WORKDIR="$(cd "${script_dir}/../../../.." && pwd)"
RCCL_TESTS_DIR="${RCCL_TESTS_DIR:-${WORKDIR}/projects/rccl-tests}"
CONFIG="${CONFIG:-${script_dir}/lib/gin-tests.json}"
PARSER="${script_dir}/lib/parse_gin_config.py"

for frag in rocm ompi rccl; do
  f="${WORKDIR}/.ci-out/${frag}.env"
  # shellcheck source=/dev/null
  [[ -f "${f}" ]] && source "${f}"
done

: "${ROCM_PATH:?run-gin-ci.sh: ROCM_PATH unset (provisioned via rocm.env / sbatch)}"
: "${MPI_HOME:?run-gin-ci.sh: MPI_HOME unset (run build-ompi.sh / via sbatch)}"
: "${RCCL_INSTALL_PREFIX:?run-gin-ci.sh: RCCL_INSTALL_PREFIX unset (set by gin.sbatch)}"
: "${RCCL_TESTS_BIN_DIR:?run-gin-ci.sh: RCCL_TESTS_BIN_DIR unset (set by gin.sbatch)}"
: "${RCCL_FIXTURES_BIN_DIR:?run-gin-ci.sh: RCCL_FIXTURES_BIN_DIR unset (set by gin.sbatch)}"
: "${RCCL_BUILD_LIB_DIR:?run-gin-ci.sh: RCCL_BUILD_LIB_DIR unset (set by gin.sbatch)}"
# A GIN librccl.so is self-contained — no rocshmem install is built or needed, so
# nothing here references ROCSHMEM_INSTALL_DIR.

[[ -f "${CONFIG}" ]] || { echo "ERROR: test-matrix config not found: ${CONFIG}" >&2; exit 1; }
[[ -f "${PARSER}" ]] || { echo "ERROR: config parser not found: ${PARSER}" >&2; exit 1; }

export PATH="${MPI_HOME}/bin:${ROCM_PATH}/bin:${ROCM_PATH}/llvm/bin:${PATH}"
LD_LIBRARY_PATH="${RCCL_INSTALL_PREFIX}/lib:${MPI_HOME}/lib:${ROCM_PATH}/lib:${LD_LIBRARY_PATH:-}"
# ROCm ships bundled sysdeps (librocm_sysdeps_numa.so.1, drm, ...) that rocSHMEM
# links against; the dir moves between layouts, so add whichever exists.
for _sysdeps in "${ROCM_PATH}/lib/rocm_sysdeps/lib" "${ROCM_PATH}/core/lib/rocm_sysdeps/lib"; do
  [[ -d "${_sysdeps}" ]] && LD_LIBRARY_PATH="${LD_LIBRARY_PATH}:${_sysdeps}"
done
export LD_LIBRARY_PATH
export OMPI_ALLOW_RUN_AS_ROOT=1 OMPI_ALLOW_RUN_AS_ROOT_CONFIRM=1

# -e end-size used by the rccl-tests runs and rocSHMEM -v: NP * MSG_SIZE bytes.
E=$(( NP * MSG_SIZE ))

echo "==> ROCM_PATH            = ${ROCM_PATH}"
echo "==> MPI_HOME             = ${MPI_HOME}"
echo "==> RCCL_INSTALL_PREFIX  = ${RCCL_INSTALL_PREFIX}"
echo "==> RCCL_TESTS_BIN_DIR   = ${RCCL_TESTS_BIN_DIR}"
echo "==> RCCL_FIXTURES_BIN_DIR= ${RCCL_FIXTURES_BIN_DIR}"
echo "==> RCCL_TESTS_DIR       = ${RCCL_TESTS_DIR}"
echo "==> NP=${NP} MSG_SIZE=${MSG_SIZE} (E=NP*MSG_SIZE=${E})"
echo "==> test matrix          = ${CONFIG}"

MCA=""
DEBUG_ENV=""
TEST_NAMES=() TEST_KINDS=() TEST_BINS=() TEST_ENVS=() TEST_ARGS=() TEST_NPS=()
CONFIG_TSV="$(python3 "${PARSER}" "${CONFIG}")" || {
  echo "ERROR: failed to parse test matrix ${CONFIG}" >&2; exit 1; }
while IFS=$'\x1f' read -r kind f1 f2 f3 f4 f5 f6; do
  case "${kind}" in
    mca)        MCA="${f1}" ;;
    debug_env)  DEBUG_ENV="${f1}" ;;
    test)       TEST_NAMES+=("${f1}"); TEST_KINDS+=("${f2}"); TEST_BINS+=("${f3}"); TEST_ENVS+=("${f4}"); TEST_ARGS+=("${f5}"); TEST_NPS+=("${f6}") ;;
  esac
done <<< "${CONFIG_TSV}"

if [[ ${#TEST_NAMES[@]} -eq 0 ]]; then
  echo "ERROR: no tests parsed from ${CONFIG}" >&2; exit 1
fi

# In debug mode, expand {LOGDIR} in debug_env to a real per-job dir so
# NCCL_DEBUG_FILE writes per-rank logs there (keeping stdout readable).
if [[ -n "${RCCL_CI_DEBUG:-}" && -n "${DEBUG_ENV}" ]]; then
  RCCL_CI_DEBUG_DIR="${RCCL_CI_DEBUG_DIR:-${SLURM_SUBMIT_DIR:-$(pwd)}/nccl-debug}"
  mkdir -p "${RCCL_CI_DEBUG_DIR}"
  DEBUG_ENV="${DEBUG_ENV//\{LOGDIR\}/${RCCL_CI_DEBUG_DIR}}"
  echo "==> RCCL_CI_DEBUG=1: NCCL debug logs -> ${RCCL_CI_DEBUG_DIR}/nccl-debug.<host>.<pid>.log"
fi
echo "==> ${#TEST_NAMES[@]} tests to run: ${TEST_NAMES[*]}"

FAILED_RUNS=()

ensure_pytest() {
  # shellcheck source=/dev/null
  [[ -f "${script_dir}/lib/ensure-python-yaml.sh" ]] && source "${script_dir}/lib/ensure-python-yaml.sh"
  if ! python3 -c 'import pytest' 2>/dev/null; then
    echo "==> pip installing pytest"
    python3 -m pip install --quiet --disable-pip-version-check pytest
  fi
}

# env_flags is "-x K=V ..."; pytest uses RCCL_TESTS_<COLL>_XENV (plain K=V tokens).
gin_env_to_pytest_xenv() {
  local raw="$1"
  raw="${raw//-x /}"
  printf '%s' "${raw}"
}

# GNU timeout accepts 1800 / 1800s / 30m / 1h. Integer seconds only.
gin_duration_sec() {
  local raw="${1// /}"
  if [[ "${raw}" =~ ^([0-9]+)([smh]?)$ ]]; then
    local n="${BASH_REMATCH[1]}"
    case "${BASH_REMATCH[2]}" in
      m) echo $((n * 60)) ;;
      h) echo $((n * 3600)) ;;
      *) echo "${n}" ;;
    esac
    return 0
  fi
  echo "ERROR: cannot parse duration '${1}'" >&2
  return 1
}

# pytest's communicate()+killpg is the only path that reaps mpirun (new session).
# Size TIMEOUT_S and CONN_RETRIES so even the worst-case inner budget (every
# hardware case using every retry, each waiting the full per-attempt cap) is
# strictly under GIN_PYTEST_TIMEOUT. Leave already-set env vars alone.
# Usage: apply_gin_pytest_inner_budget <BCAST|REDUCE> <hw_cases>
apply_gin_pytest_inner_budget() {
  local prefix="$1" hw_cases="$2"
  local retries_var="RCCL_TESTS_${prefix}_CONN_RETRIES" timeout_var="RCCL_TESTS_${prefix}_TIMEOUT_S"
  local outer_s kill_s slack usable retries denom timeout_s inner
  outer_s="$(gin_duration_sec "${GIN_PYTEST_TIMEOUT}")" || return 1
  kill_s="$(gin_duration_sec "${BENCH_KILL_AFTER}")" || return 1
  slack=60
  usable=$((outer_s - kill_s - slack))
  if ((usable < 30)); then
    echo "ERROR: GIN_PYTEST_TIMEOUT=${GIN_PYTEST_TIMEOUT} leaves no room for pytest after kill-after/slack" >&2
    return 1
  fi
  if [[ -z "${!retries_var:-}" ]]; then
    export "${retries_var}=2"
  fi
  retries="${!retries_var}"
  if ((retries < 1)); then
    retries=1
    export "${retries_var}=1"
  fi
  denom=$((hw_cases * retries))
  if ((denom < 1)); then
    denom=1
  fi
  if [[ -z "${!timeout_var:-}" ]]; then
    timeout_s=$(((usable - 1) / denom))
    if ((timeout_s < 30)); then
      timeout_s=30
    fi
    export "${timeout_var}=${timeout_s}"
  fi
  inner=$((hw_cases * retries * ${!timeout_var}))
  echo "==> pytest inner budget: ${timeout_var}=${!timeout_var}s retries=${retries} hw_cases=${hw_cases} max=${inner}s < outer ${outer_s}s (kill-after ${kill_s}s, slack ${slack}s)"
  if ((inner + kill_s + slack >= outer_s)); then
    echo "WARNING: inner budget ${inner}s is not strictly under GIN_PYTEST_TIMEOUT=${outer_s}s; raise the outer cap or lower TIMEOUT_S/retries" >&2
  fi
}

# Word-splitting on flag/arg vars below is intentional.
# shellcheck disable=SC2086
run_test() {
  local name="$1" kind="$2" bin="$3" env_flags="$4" args="$5" np="${6:-}"
  local bin_path bench_timeout="${BENCH_TIMEOUT}"
  # Per-test rank count; gtest fixtures that assert an exact world size set it.
  local nranks="${np:-}"
  [[ -z "${nranks}" ]] && nranks="${NP}"
  case "${kind}" in
    rccl-tests)   bin_path="${RCCL_TESTS_BIN_DIR}/${bin}" ;;
    fixtures|mpi-fixtures) bin_path="${RCCL_FIXTURES_BIN_DIR}/${bin}" ;;
    pytest)       bench_timeout="${GIN_PYTEST_TIMEOUT}" ;;
    *) echo "  SKIP ${name}: unknown kind '${kind}'"; FAILED_RUNS+=("${name} (unknown kind)"); return ;;
  esac
  if [[ "${kind}" != "pytest" ]]; then
    if [[ ! -x "${bin_path}" ]]; then
      echo "  SKIP ${name}: binary not found/executable: ${bin_path}"
      FAILED_RUNS+=("${name} (missing ${bin})")
      return
    fi
  fi
  args="${args//\{E\}/${E}}"
  if [[ -n "${RCCL_CI_DEBUG:-}" && -n "${DEBUG_ENV}" ]]; then
    env_flags="${env_flags} ${DEBUG_ENV}"
  fi
  echo "=== ${name}: ${bin} ${args} ==="
  set +e
  if [[ "${kind}" == "pytest" ]]; then
    local pytest_dir="${RCCL_TESTS_DIR}/test"
    local pytest_file="${pytest_dir}/${bin}"
    local prefix perf_bin hw_cases timeout_var retries_var
    local -a coll_env=()
    case "${bin}" in
      test_Broadcast.py)
        prefix=BCAST perf_bin=broadcast_perf hw_cases="${GIN_PYTEST_HW_CASES}"
        coll_env=(RCCL_TESTS_GIN_SDMA_BCAST=1 "RCCL_TESTS_BCAST_GIN_TYPE=${RCCL_TESTS_BCAST_GIN_TYPE:-7}") ;;
      test_Reduce.py)
        prefix=REDUCE perf_bin=reduce_perf hw_cases="${GIN_PYTEST_REDUCE_HW_CASES}"
        coll_env=(RCCL_TESTS_GIN_SDMA_REDUCE=1) ;;
      *)
        echo "  SKIP ${name}: no pytest environment for ${bin}"
        FAILED_RUNS+=("${name} (unsupported pytest file)")
        set -e
        return ;;
    esac
    local perf_exe="${RCCL_TESTS_BIN_DIR}/${perf_bin}"
    if [[ ! -f "${pytest_file}" ]]; then
      echo "  SKIP ${name}: pytest file not found: ${pytest_file}"
      FAILED_RUNS+=("${name} (missing ${bin})")
      set -e
      return
    fi
    if [[ ! -x "${perf_exe}" ]]; then
      echo "  SKIP ${name}: ${perf_bin} not found/executable: ${perf_exe}"
      FAILED_RUNS+=("${name} (missing ${perf_bin})")
      set -e
      return
    fi
    ensure_pytest
    apply_gin_pytest_inner_budget "${prefix}" "${hw_cases}" || {
      FAILED_RUNS+=("${name} (inner budget)")
      set -e
      return
    }
    timeout_var="RCCL_TESTS_${prefix}_TIMEOUT_S" retries_var="RCCL_TESTS_${prefix}_CONN_RETRIES"
    timeout --kill-after="${BENCH_KILL_AFTER}" "${bench_timeout}" \
      env LD_LIBRARY_PATH="${LD_LIBRARY_PATH}" \
        "${coll_env[@]}" \
        "RCCL_TESTS_${prefix}_EXE=${perf_exe}" \
        "RCCL_TESTS_${prefix}_NP=${NP}" \
        "${timeout_var}=${!timeout_var}" \
        "${retries_var}=${!retries_var}" \
        "RCCL_TESTS_${prefix}_XENV=$(gin_env_to_pytest_xenv "${env_flags}")" \
        RCCL_TESTS_MPI_LAUNCHER="${MPI_HOME}/bin/mpirun" \
        python3 -m pytest "${pytest_file}" ${args} -p no:cacheprovider
  elif [[ "${kind}" == "fixtures" ]]; then
    timeout --kill-after="${BENCH_KILL_AFTER}" "${bench_timeout}" \
      env LD_LIBRARY_PATH="${LD_LIBRARY_PATH}" \
        "${bin_path}" ${args}
  else
    local ld_flag="LD_LIBRARY_PATH"
    # rccl-UnitTestsMPI links librccl internals, which only the build tree's
    # ENABLE_MPI_TESTS librccl exports; the installed copy hides them.
    if [[ "${kind}" == "mpi-fixtures" ]]; then
      ld_flag="LD_LIBRARY_PATH=${RCCL_BUILD_LIB_DIR}:${LD_LIBRARY_PATH}"
    fi
    timeout --kill-after="${BENCH_KILL_AFTER}" "${bench_timeout}" \
      mpirun -np "${nranks}" ${MCA} ${env_flags} -x "${ld_flag}" \
        "${bin_path}" ${args}
  fi
  local rc=$?
  set -e
  if [[ ${rc} -ne 0 ]]; then
    if [[ ${rc} -eq 124 || ${rc} -eq 137 ]]; then
      FAILED_RUNS+=("${name} (TIMEOUT >${bench_timeout}, rc=${rc})")
    else
      FAILED_RUNS+=("${name} (rc=${rc})")
    fi
  fi
}

for i in "${!TEST_NAMES[@]}"; do
  run_test "${TEST_NAMES[$i]}" "${TEST_KINDS[$i]}" "${TEST_BINS[$i]}" "${TEST_ENVS[$i]}" "${TEST_ARGS[$i]}" \
           "${TEST_NPS[$i]}"
done

if [[ ${#FAILED_RUNS[@]} -ne 0 ]]; then
  echo "=== FAILED / SKIPPED RUNS (${#FAILED_RUNS[@]} of ${#TEST_NAMES[@]}) ==="
  printf '  %s\n' "${FAILED_RUNS[@]}"
  # Exit non-zero on failure; gin.sbatch turns this into a non-gating red check.
  exit 1
fi

echo "All GIN test runs succeeded."
