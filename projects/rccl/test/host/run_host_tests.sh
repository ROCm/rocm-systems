#!/usr/bin/env bash
#
# Build and run the RCCL CPU-only host unit tests: rccl-HostUnitTests plus the
# host-only microtests, the latter through rccl-UnitTestsHostAll, the front door
# that runs the binaries the build recorded in micro/host_test_binaries.txt.
#
# Single source of truth for every command the host-test pipeline needs, so the
# same steps run locally and in CI and nothing is scattered in the workflow YAML.
# CI invokes each phase as its own step for clear failure attribution; locally,
# `all` runs the whole pipeline end to end.
#
# Usage:
#   run_host_tests.sh [deps|rccl-configure|hipify|configure|build|guards|run|coverage|all] [extra gtest args]
#   (default phase: all)
#
# Phases:
#   deps            install the host-test build/runtime dependencies via apt.
#                   CI runs this as its own step; not part of `all`.
#   rccl-configure  configure the RCCL tree (root) -- pins GPU_TARGETS so CMake
#                   never probes for a GPU; BUILD_TESTS=OFF (we only need hipify)
#   hipify          build the hipify_all target -> stages build/hipify/src, the
#                   prerequisite the host tests compile against
#   configure       configure test/host
#   build           build all host binaries (default target)
#   guards          the CPU-only guards (do_guards); some need `hipify`.
#                   CI gates them here, as nothing in RCCL CI runs ctest
#   run             run the suite (timestamped log + JUnit XML). Always emits
#                   llvm source-based coverage profiles (*.profraw) into
#                   <BUILD_DIR>/coverage (requires the host tests to be built
#                   with -DENABLE_CODE_COVERAGE=ON, which the `configure` phase
#                   passes explicitly; it is OFF by default). Also runs the
#                   checks in the `guards` phase above.
#   coverage        turn the per-binary *.profraw profiles from `run` into
#                   reports: a per-binary text/HTML report + lcov tracefile
#                   (clean, no hash mismatch), plus an overall line/branch union
#                   across all binaries via lcov (the CI metric).
#   all             rccl-configure -> hipify -> configure -> build -> run -> coverage
#
# Knobs (environment variables, all optional):
#   ROCM_PATH     ROCm install prefix              (default: /opt/rocm)
#   GPU_TARGETS   arch for RCCL configure          (default: gfx942)
#   BUILD_TYPE    CMake build type                 (default: Debug)
#   BUILD_DIR     host-test build dir              (default: <script dir>/build)
#   GTEST_FILTER  gtest test filter (run phase)    (default: *  = all)
#   LOG_FILE      timestamped console log (run)    (default: <script dir>/host_tests.log)
#   XML_FILE      JUnit XML output (run)           (default: <script dir>/host_tests.xml)
#   HOST_TEST_SHUFFLE  gtest ordering flag (run)   (default: --gtest_shuffle; set empty to disable
#                                                   when bisecting a failure. Deliberately NOT named
#                                                   GTEST_SHUFFLE: gtest owns that name and reads an
#                                                   empty value as TRUE, so clearing it would shuffle)
# Any args after the phase are forwarded to the test binary, e.g.:
#   run_host_tests.sh run --gtest_filter='BitOps*' --gtest_repeat=5
#
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
RCCL_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
RCCL_BUILD_DIR="$RCCL_ROOT/build"
ROCM_PATH="${ROCM_PATH:-/opt/rocm}"
GPU_TARGETS="${GPU_TARGETS:-gfx942}"
BUILD_TYPE="${BUILD_TYPE:-Debug}"
BUILD_DIR="${BUILD_DIR:-$SCRIPT_DIR/build}"
GTEST_FILTER="${GTEST_FILTER:-*}"
HOST_TEST_SHUFFLE="${HOST_TEST_SHUFFLE---gtest_shuffle}"  # `-` not `:-`: an explicit empty value disables it
# Split into argv elements. Passing the value as one quoted word makes gtest treat a multi-word
# setting as a single unknown flag: it prints its help, runs ZERO tests and exits 0 -- a silent green
# that `|| rc=1` cannot see. An empty value yields an empty array, which still disables shuffling.
read -ra HOST_TEST_SHUFFLE_ARGS <<< "$HOST_TEST_SHUFFLE"
LOG_FILE="${LOG_FILE:-$SCRIPT_DIR/host_tests.log}"
XML_FILE="${XML_FILE:-$SCRIPT_DIR/host_tests.xml}"
# Coverage output always lives in a dedicated subdir we own under BUILD_DIR.
# Deliberately NOT a user knob: the `run` phase wipes this dir, and an
# arbitrary user-supplied path (e.g. '/', '.', or a source dir) would then
# recursively delete unrelated files.
COVERAGE_DIR="$BUILD_DIR/coverage"
JOBS="$(nproc 2>/dev/null || echo 4)"

PHASE="${1:-all}"
[ $# -gt 0 ] && shift || true   # remaining args ($@) are forwarded to the binary

# Install everything the host-test pipeline needs that the base ROCm dev image
# lacks: cmake + host toolchain, gtest/fmt, moreutils (ts), python3-venv (the
# guards phase creates a venv + pip-installs pytest), lcov/genhtml (the
# coverage phase merges per-binary lcov tracefiles into one overall report), and
# ccache (the configure phase picks it up automatically when present).
# Uses sudo when not already root so it works both in the root CI container and
# locally.
do_deps() {
  echo "==> Install host-test dependencies (apt)"
  local sudo=""
  [ "$(id -u)" -eq 0 ] || sudo="sudo"
  $sudo apt-get update
  $sudo apt-get install -y cmake git python3 python3-venv build-essential rocm-cmake \
    moreutils libgtest-dev libgmock-dev libfmt-dev libssl-dev lcov llvm ccache
}

do_rccl_configure() {
  echo "==> RCCL configure  (GPU_TARGETS=$GPU_TARGETS)"
  cmake -S "$RCCL_ROOT" -B "$RCCL_BUILD_DIR" \
    -DGPU_TARGETS="$GPU_TARGETS" -DBUILD_TESTS=OFF
}

do_hipify() {
  echo "==> Stage hipified sources (hipify_all)  (-j$JOBS)"
  cmake --build "$RCCL_BUILD_DIR" --target hipify_all -j"$JOBS"
}

do_configure() {
  echo "==> Configure host tests  (BUILD_TYPE=$BUILD_TYPE  ROCM_PATH=$ROCM_PATH)"
  cmake -S "$SCRIPT_DIR" -B "$BUILD_DIR" \
    -DCMAKE_BUILD_TYPE="$BUILD_TYPE" -DROCM_PATH="$ROCM_PATH" \
    -DENABLE_CODE_COVERAGE=ON
}

do_build() {
  echo "==> Build host tests  (-j$JOBS)"
  cmake --build "$BUILD_DIR" -j"$JOBS"
}

do_host_tests() {
  echo "==> Run  (filter: $GTEST_FILTER)"

  # Always emit source-based coverage profiles: instrumented binaries write
  # .profraw files that the `coverage` phase turns into reports without
  # re-running anything.
  #
  # Each binary writes into its OWN profraw subdir ($COVERAGE_DIR/<binary>/).
  # The host-test binaries compile some of the same source under different
  # #defines, so a shared function has a different coverage-mapping hash in each.
  # Keeping profiles isolated lets `coverage` emit a clean per-binary report and
  # a clean per-binary lcov tracefile; the tracefiles are then unioned at the
  # line/branch level into one overall report (hash-agnostic). Start clean.
  # COVERAGE_DIR is always <BUILD_DIR>/coverage, a dedicated subdir we own; the
  # ${VAR:?} guard is belt-and-suspenders against an empty BUILD_DIR. Start clean.
  mkdir -p "$COVERAGE_DIR"
  rm -rf "${COVERAGE_DIR:?}"/*

  # Prepend a real-UTC timestamp to each line via `ts` (moreutils) when available,
  # tee the full stdout+stderr to LOG_FILE, and preserve each binary's exit code
  # (pipefail) so a failure still fails CI.
  local stamp
  if command -v ts >/dev/null 2>&1; then
    stamp=(env TZ=UTC ts '%Y-%m-%dT%H:%M:%.SZ')
  else
    stamp=(cat)
  fi

  # The two binaries this script runs directly. Each writes its own JUnit XML
  # (host_tests*.xml, all uploaded) and appends to the single console LOG_FILE.

  local -a binaries=(
    "rccl-HostUnitTests:$XML_FILE:$COVERAGE_DIR/rccl-HostUnitTests"
    "rccl-UnitTestsHostAll:$SCRIPT_DIR/host_tests_micro.xml:$COVERAGE_DIR"
  )

  : > "$LOG_FILE"   # truncate; each binary appends below
  local rc=0 entry exe name xml xml_base logs profdir
  for entry in "${binaries[@]}"; do
    name="${entry%%:*}"
    xml="${entry#*:}"; xml="${xml%%:*}"
    profdir="${entry##*:}"
    # Keep each binary's transcripts beside the report they explain. The dispatcher no longer
    # derives this from the report path -- a derived directory is named by whoever chose the
    # report path, which on a shared node is a name another user can pre-create -- so this script
    # names it, which is what it wanted all along. Harmless for rccl-HostUnitTests, which is a
    # plain gtest binary and ignores the variable.
    xml_base="${xml##*/}"
    if [ "$xml_base" = "$xml" ]; then
      logs="${xml_base%.*}.logs"
    else
      logs="${xml%/*}/${xml_base%.*}.logs"
    fi
    export RCCL_HOST_DISPATCH_LOG_DIR="$logs"
    exe="$BUILD_DIR/$name"
    if [ ! -x "$exe" ]; then
      echo "ERROR: expected binary not built: $exe" | tee -a "$LOG_FILE"
      rc=1
      continue
    fi
    echo "----- $name -----" | tee -a "$LOG_FILE"
    # Start this binary's log directory empty.
    rm -rf "$logs"
    # Direct this binary's llvm profiles into the subdir `coverage` reads back.
    mkdir -p "$profdir"
    export LLVM_PROFILE_FILE="$profdir/$name-%p-%m.profraw"
    # Shuffle every binary here, not just the micro ones: the init microtests share ~40 mutable
    # file-scope globals reset only in the fixture TearDown, and the older suites were audited to be
    # order-independent too. gtest prints the seed, so a failure stays reproducible; clear
    # HOST_TEST_SHUFFLE to run in declaration order while bisecting.
    "$exe" \
      --gtest_filter="$GTEST_FILTER" \
      --gtest_output="xml:$xml" \
      ${HOST_TEST_SHUFFLE_ARGS[@]+"${HOST_TEST_SHUFFLE_ARGS[@]}"} \
      --gtest_color=no "$@" 2>&1 | "${stamp[@]}" | tee -a "$LOG_FILE" || rc=1
    # A binary that rejects its arguments prints usage, runs nothing and still exits 0, so the exit
    # status alone cannot tell "all green" from "never started". The report is the second signal:
    # gtest writes it before returning, and its absence means no suite ran at all.
    if [ ! -f "$xml" ] || ! grep -q "<testsuites" "$xml"; then
      echo "ERROR: $name wrote no test report ($xml) -- it likely rejected an argument" \
        | tee -a "$LOG_FILE"
      rc=1
    fi
    append_child_logs "$logs"
  done
  return "$rc"
}

append_child_logs() {
  local log_dir="$1" child
  [ -d "$log_dir" ] || return 0
  for child in "$log_dir"/*.log; do
    [ -f "$child" ] || continue
    {
      echo "----- $(basename "$child" .log) ($child) -----"
      cat "$child"
    } >> "$LOG_FILE"
  done
}

# CPU-only compile probes that #pragma GCC poison in poison_hip_atomics.h
# actually rejects __hip_atomic_* (in particular __hip_atomic_load). Needs
# amdclang++ and HIP headers from ROCM_PATH; no GPU and no librccl.so.
# A missing compiler fails here rather than skipping: the probes can only skip,
# and a fully skipped unittest run exits 0. Export RCCL_POISON_TEST_ALLOW_SKIP=1
# to opt out when running this phase on a box without ROCm.
do_poison_hip_atomics() {
  echo "==> Poison HIP atomics (src/include/test_poison_hip_atomics.py)"
  python3 "$RCCL_ROOT/src/include/test_poison_hip_atomics.py"
}

# C99 compile of the staged nccl_device.h. The script reads $RCCL_BUILD/include,
# which copy_nccl_device_headers copies out of the hipify tree; hipify_all does
# not. A missing compiler or build tree skips every test and exits 77, and
# do_guards treats that non-zero status as a failure.
do_nccl_device_c99() {
  echo "==> nccl_device.h C99 (test/test_nccl_device_c99.py)"
  cmake --build "$RCCL_BUILD_DIR" --target copy_nccl_device_headers -j"$JOBS" || return
  RCCL_BUILD="$RCCL_BUILD_DIR" ROCM_PATH="$ROCM_PATH" \
    python3 "$RCCL_ROOT/test/test_nccl_device_c99.py"
}

# Kernel ISA count guards (test/isa_counts/goldens); no GPU, needs amdclang++ and the
# `hipify` phase. Builds copy_nccl_device_headers first: they compile with the fat
# objects' include path, which reads build/include before the hipify tree. A missing
# compiler or tree fails unless RCCL_ISA_TEST_ALLOW_SKIP=1. The "tdm" entries skip without a TDM ROCm, as in CI.
# RCCL_ISA_REQUIRE_RECORDED=1 (default here, set 0 to skip) fails an entry with no
# golden for this ROCm.
do_isa_counts() {
  echo "==> Kernel ISA count guards (test/isa_counts/test_isa_counts.py)"
  cmake --build "$RCCL_BUILD_DIR" --target copy_nccl_device_headers -j"$JOBS" || return
  RCCL_BUILD_DIR="$RCCL_BUILD_DIR" RCCL_ISA_REQUIRE_RECORDED="${RCCL_ISA_REQUIRE_RECORDED:-1}" \
    python3 "$RCCL_ROOT/test/isa_counts/test_isa_counts.py" -v
}

# Keep Makefile header tracking on -MM (NCCL PR #1806).
do_makefile_depflags() {
  echo "==> Makefile -MM depflags (unittest: test/test_makefile_depflags.py)"
  python3 "$RCCL_ROOT/test/test_makefile_depflags.py" -v
}

do_gin_allgather_prerequisites() {
  echo "==> GIN AllGather prerequisites (unittest: test/test_gin_allgather_prerequisites.py)"
  local compiler="${CXX:-c++}"
  command -v "$compiler" >/dev/null 2>&1 || {
    echo "ERROR: C++ compiler not found: $compiler" >&2
    return 1
  }
  CXX="$compiler" python3 "$RCCL_ROOT/test/test_gin_allgather_prerequisites.py" -v
}

# Example-tuner optimizer guards: ours (test/test_tuner_optimize_config.py, NCCL PR #2453) and the example's own.
do_tuner_optimize_guards() {
  echo "==> Tuner optimizer guards (unittest: test/test_tuner_optimize_config.py)"
  python3 "$RCCL_ROOT/test/test_tuner_optimize_config.py" -v || return
  echo "==> Tuner optimizer guards (unittest: plugins/tuner/example/scripts/test_optimize_config.py)"
  python3 "$RCCL_ROOT/plugins/tuner/example/scripts/test_optimize_config.py" -v
}

# Run the device-table generator guard. It is plain unittest and needs only
# python3. The suite is also registered with add_test() in test/CMakeLists.txt,
# but nothing in RCCL CI runs `ctest`, so that registration never gates. Running
# it here is what actually makes it a guard.
do_device_table_guards() {
  echo "==> Device-table guards (unittest: src/device/test_generate_device_table.py)"
  python3 "$RCCL_ROOT/src/device/test_generate_device_table.py" -v
}

# Provision (once) the shared pytest venv the guard suites run in, so the lean
# host-test image needs no system pytest. Prints its path. See test/kernel-count.
guard_venv() {
  local gd="$RCCL_ROOT/test/kernel-count"
  local venv="$gd/venv"
  if [ ! -x "$venv/bin/pytest" ]; then
    python3 -m venv "$venv" \
      && "$venv/bin/pip" install -q --disable-pip-version-check -r "$gd/requirements.txt" \
      || { echo "ERROR: could not provision $venv" >&2; return 1; }
  fi
  echo "$venv"
}

# Run the kernel-count guard pytest suite (test/kernel-count).
do_kernel_count_guards() {
  echo "==> Kernel-count guards (pytest: test/kernel-count)"
  local venv
  venv=$(guard_venv) || return 1
  "$venv/bin/python" -m pytest "$RCCL_ROOT/test/kernel-count/tests" -v
}

# Run the tuner embed-script guard (test/test_embed_tuner_configs.py).
do_tuner_embed_guards() {
  echo "==> Tuner-embed guards (pytest: test/test_embed_tuner_configs.py)"
  local venv
  venv=$(guard_venv) || return 1
  "$venv/bin/python" -m pytest "$RCCL_ROOT/test/test_embed_tuner_configs.py" -v
}

# Run the accl-profiler reporter suite. It covers accl_report.py's loss banner
# and its refusal to read pre-rename summaries -- pure host Python, no GPU.
do_accl_report_guards() {
  echo "==> ACCL reporter guards (pytest: test/test_accl_report.py)"
  local venv
  venv=$(guard_venv) || return 1
  "$venv/bin/python" -m pytest "$RCCL_ROOT/test/test_accl_report.py" -v
}

# Run the RcclReplayer host checks (g++ only, no MPI or HIP); nothing else builds tools/.
do_replayer_guards() {
  echo "==> RcclReplayer host checks (make -C tools/RcclReplayer test)"
  make -C "$RCCL_ROOT/tools/RcclReplayer" test
}

# Run the OdinLink net plugin's host test (gcc only, no driver or GPU). It compiles plugin.c over a fake odl_tb5 layer,
# so it also covers the plugin build, which RCCL builds only with BUILD_PLUGIN_EXAMPLES=ON.
do_odl_plugin_guards() {
  echo "==> OdinLink net plugin host test (make -C plugins/net/odinlink-tb5 test)"
  make -C "$RCCL_ROOT/plugins/net/odinlink-tb5" test
}

# Test-runner unit tests: `unittest discover` collects every module under
# tools/scripts/test_runner/tests, not just the rccl-device-compile driver
# cases, so this also runs test_device_coverage_cmake.py, which shells out to
# cmake and self-skips when cmake is absent. Nothing here needs a GPU or a
# build directory. Run via unittest discover, as its README specifies.
do_test_runner_guards() {
  echo "==> Test-runner guards (unittest: tools/scripts/test_runner/tests)"
  ( cd "$RCCL_ROOT/tools/scripts/test_runner" \
    && python3 -m unittest discover -s tests -t . -v )
}

# All CPU-only guards. They run here rather than as ctest cases because nothing
# in RCCL CI runs `ctest`. Collected with `|| rc=1` rather than run back to back
# so that under `set -e` an early failure still leaves the later guards running
# and reported, instead of aborting the phase at the first one. Same idiom as
# do_host_tests above.
do_guards() {
  local rc=0
  do_makefile_depflags || rc=1
  do_gin_allgather_prerequisites || rc=1
  do_device_table_guards || rc=1
  do_kernel_count_guards || rc=1
  do_tuner_embed_guards || rc=1
  do_tuner_optimize_guards || rc=1
  do_accl_report_guards || rc=1
  do_test_runner_guards || rc=1
  do_poison_hip_atomics || rc=1
  do_nccl_device_c99 || rc=1
  do_isa_counts || rc=1
  do_replayer_guards || rc=1
  do_odl_plugin_guards || rc=1
  return "$rc"
}

# Turn the per-binary profraw sets produced by the `run` phase into coverage
# reports. Two levels of output:
#
#   1. Per binary ($COVERAGE_DIR/<binary>/): a text + HTML report and an lcov
#      tracefile, each built against ONLY that binary's own profile so llvm-cov
#      never warns about "mismatched data". This is what the inner dev loop wants
#      (focused on one binary / one file under test).
#
#   2. Overall ($COVERAGE_DIR/overall/): the per-binary lcov tracefiles unioned
#      at the line/branch level via `lcov`. A line/branch counts as covered if
#      ANY binary covered it, so source that is exercised in different binaries
#      under different #defines is credited correctly.
do_coverage() {
  echo "==> Coverage  (out: $COVERAGE_DIR)"

  # Prefer the toolchain's own llvm tools: versions match the build clang by construction.
  if [ -d "$ROCM_PATH/llvm/bin" ]; then
    PATH="$ROCM_PATH/llvm/bin:$PATH"
  fi
  local tool
  for tool in llvm-profdata llvm-cov; do
    if ! command -v "$tool" >/dev/null 2>&1; then
      echo "error: $tool not found -- coverage needs the LLVM that built the tests" >&2
      exit 1
    fi
  done

  local exe name dir rc=0
  local tracefiles=()
  local skipped=()
  # Each binary's profraw lives in its own $COVERAGE_DIR/<name>/ subdir, written
  # by the `run` phase. Iterate those so coverage tracks exactly what ran.
  # nullglob so an empty/absent $COVERAGE_DIR yields zero iterations rather than
  # one pass with `dir` set to the literal glob pattern.
  shopt -s nullglob
  for dir in "$COVERAGE_DIR"/*/; do
    name="$(basename "$dir")"
    [ "$name" = overall ] && continue
    # The fronted binaries build into micro/; the front door and rccl-HostUnitTests stay at the
    # top. The profile directory is named after the binary alone, so look in both.
    exe="$BUILD_DIR/$name"
    [ -x "$exe" ] || exe="$BUILD_DIR/micro/$name"
    if [ ! -x "$exe" ]; then
      echo "error: expected binary not built: $exe -- run the build phase first" >&2
      rc=1
      continue
    fi
    if ! compgen -G "$dir/*.profraw" >/dev/null; then
      echo "    skip $name -- no profraw (run the 'run' phase first)" >&2
      skipped+=("$name")
      continue
    fi

    local from_front_door=0
    if [ -f "$dir/merged.profdata" ] && [ -f "$dir/coverage.lcov" ]; then
      from_front_door=1
    fi

    # Guard each llvm invocation: under `set -e` one bad binary would otherwise
    # abort the whole phase mid-loop and discard the rc already accumulated.
    # Degrade instead -- mark the phase failed and move on to the next binary.
    if [ "$from_front_door" -eq 0 ]; then
      llvm-profdata merge -sparse "$dir"/*.profraw -o "$dir/merged.profdata" \
        || { echo "    error: llvm-profdata failed for $name" >&2; rc=1; continue; }
    fi

    llvm-cov report "$exe" \
      -instr-profile="$dir/merged.profdata" \
      --show-branch-summary --show-region-summary \
      > "$dir/coverage.txt" \
      || { echo "    error: llvm-cov report failed for $name" >&2; rc=1; continue; }

    llvm-cov show "$exe" \
      -instr-profile="$dir/merged.profdata" \
      -format=html -output-dir="$dir/html" \
      --show-branches=count \
      || { echo "    error: llvm-cov show failed for $name" >&2; rc=1; continue; }

    # Per-binary lcov tracefile -- the hash-agnostic, line/branch-keyed form that
    # can be unioned across binaries.
    if [ "$from_front_door" -eq 0 ]; then
      llvm-cov export "$exe" \
        -instr-profile="$dir/merged.profdata" \
        --ignore-filename-regex='(/test/|nvtx)' \
        -format=lcov > "$dir/coverage.lcov" \
        || { echo "    error: llvm-cov export failed for $name" >&2; rc=1; continue; }
      # A binary that only tests test/ code exports no records, and lcov rejects an empty tracefile.
      if grep -q '^SF:' "$dir/coverage.lcov"; then
        tracefiles+=("$dir/coverage.lcov")
      else
        echo "    $name: no src/ lines covered, left out of the overall report"
      fi
    fi

    echo "    $name text report: $dir/coverage.txt"
    echo "    $name html report: $dir/html/index.html"
  done

  # The front door's merge of everything it ran, as one tracefile. Added whole
  # rather than per binary, so the ~37 binaries behind it are unioned once, by
  # the thing that ran them, instead of again here.
  if [ -f "$COVERAGE_DIR/host-coverage.lcov" ]; then
    tracefiles+=("$COVERAGE_DIR/host-coverage.lcov")
  fi

  if [ "${#tracefiles[@]}" -eq 0 ]; then
    echo "error: no .profraw files found under $COVERAGE_DIR --" >&2
    echo "       run the 'run' phase first. If you did, the tests were built" >&2
    echo "       with -DENABLE_CODE_COVERAGE=OFF, which produces no profiles" >&2
    echo "       (the default; re-run the 'configure' phase of this script," >&2
    echo "        which passes -DENABLE_CODE_COVERAGE=ON)" >&2
    exit 1
  fi

  # --- Overall union across all binaries (the CI metric) -------------------
  if ! command -v lcov >/dev/null 2>&1; then
    echo "    note: lcov not installed -- skipping overall union report (run the 'deps' phase)" >&2
    return "$rc"
  fi

  local odir="$COVERAGE_DIR/overall"
  mkdir -p "$odir"

  # Common lcov flags. lcov 2.x enforces strict consistency checks that reject
  # llvm-cov's tracefiles (e.g. "line is hit but no branches evaluated"); disable
  # them and tolerate the format quirks. lcov 1.x has neither the checks nor the
  # error categories, so only pass these on >= 2.
  local lcov_args=()
  local lcov_major
  lcov_major="$(lcov --version 2>/dev/null | grep -oE '[0-9]+' | head -1)"
  if [ "${lcov_major:-0}" -ge 2 ]; then
    lcov_args+=(--rc branch_coverage=1
                --rc check_data_consistency=0
                --ignore-errors "inconsistent,unsupported,corrupt,format")
  else
    lcov_args+=(--rc lcov_branch_coverage=1)
  fi

  # lcov merges tracefiles by taking the union per line/branch: a line/branch is
  # covered if ANY input covered it.
  local add_args=()
  local tf
  for tf in "${tracefiles[@]}"; do
    add_args+=(--add-tracefile "$tf")
  done
  lcov "${lcov_args[@]}" "${add_args[@]}" -o "$odir/combined.lcov"

  # Machine-readable-ish overall summary (line + branch %) and a browsable HTML.
  lcov "${lcov_args[@]}" --summary "$odir/combined.lcov" \
    2>&1 | tee "$odir/summary.txt"

  # Record how many binaries actually contributed a tracefile vs. how many were
  # skipped for missing profraw, so a partial-coverage run is auditable from the
  # summary rather than silently reading as a source regression on a dashboard.
  {
    echo "tracefiles unioned: ${#tracefiles[@]}"
    if [ "${#skipped[@]}" -gt 0 ]; then
      echo "binaries skipped (no profraw): ${#skipped[@]} -- ${skipped[*]}"
    fi
  } | tee -a "$odir/summary.txt"
  if command -v genhtml >/dev/null 2>&1; then
    local genhtml_args=(--branch-coverage)
    [ "${lcov_major:-0}" -ge 2 ] && genhtml_args+=(--ignore-errors "inconsistent,unsupported,corrupt,format")
    if genhtml "${genhtml_args[@]}" "$odir/combined.lcov" -o "$odir/html" \
      >/dev/null 2>&1; then
      echo "    overall html report: $odir/html/index.html"
    else
      echo "    warning: genhtml failed -- overall html report not generated" >&2
      rc=1
    fi
  fi
  echo "    overall tracefile:   $odir/combined.lcov"
  echo "    overall summary:     $odir/summary.txt"
  return "$rc"
}

# The `run` phase aggregates every check the host-test pipeline executes: the
# gtest suite plus any CPU-only guards. The host-test workflow invokes `run`
# (and `all` ends with it), so adding a future check here makes both CI and
# local runs pick it up automatically -- no dispatch or workflow-YAML change.
# do_host_tests runs first so the JUnit XML artifact is always produced before a
# later guard can gate. Both are collected rather than chained: under `set -e` a
# gtest failure would otherwise abort the phase and drop the guards entirely, so
# one red signal would hide the other.
do_run() {
  # Accumulate instead of relying on `set -e`, for the same reason do_guards
  # does: the `all` phase's `do_run "$@" || run_rc=$?` suspends errexit here, so
  # a bare `do_host_tests "$@"` would leave its failure behind and return only
  # whatever do_guards reported.
  local rc=0
  do_host_tests "$@" || rc=$?
  do_guards || rc=1
  return "$rc"
}

case "$PHASE" in
  deps)           do_deps ;;
  rccl-configure) do_rccl_configure ;;
  hipify)         do_hipify ;;
  configure)      do_configure ;;
  build)          do_build ;;
  guards)         do_guards ;;
  run)            do_run "$@" ;;
  coverage)       do_coverage ;;
  all)
    do_rccl_configure; do_hipify; do_configure; do_build
    # Keep the run's exit status but still generate coverage: the profraw files
    # are already on disk, and a failing suite is exactly the run that most
    # wants a report. `set -e` would otherwise abort before do_coverage.
    run_rc=0
    do_run "$@" || run_rc=$?
    do_coverage
    exit "$run_rc"
    ;;
  *) echo "usage: $0 [deps|rccl-configure|hipify|configure|build|run|guards|coverage|all] [extra gtest args]" >&2; exit 2 ;;
esac
