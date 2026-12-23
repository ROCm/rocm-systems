#!/usr/bin/env bash
###############################################################################
# Validate rocSHMEM device bitcode / host code from Triton kernels in PyTorch.
#
# For each rocSHMEM commit: build rocSHMEM, (re)link PyTorch's torch_rocshmem
# against it, then run PyTorch's test/distributed/test_shmem_triton.py on two
# GPUs. With two commits, the per-test results are compared at the end.
# Run with --help for usage.
###############################################################################
set -Eeuo pipefail

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)

usage() {
  cat <<'EOF'
Usage: run_pytorch_validation.sh [OPTIONS]

  --commit1 REF   rocSHMEM commit/branch/tag to test (default: HEAD).
  --commit2 REF   Optional second commit; the results of both are compared.
                  Commits are exported with `git archive`, so your working tree
                  is never touched (uncommitted changes are NOT tested).
  --commit1-extra-args ARGS
                  Extra cmake args for the rocSHMEM build of commit1 only, as
                  one quoted string that is word-split as-is, e.g. "-DUSE_TDM=ON".
                  Builds with different args are cached and reported separately,
                  so the same commit can be compared against itself.
  --commit2-extra-args ARGS
                  Same, for commit2 only.

Options:
  --root DIR      Directory holding the rocm-systems and pytorch checkouts.
                  Default: parent of the rocm-systems repo this script lives in,
                  else ~/Documents. Missing repos are cloned there.
                  Env: ROCSHMEM_VALIDATION_ROOT
  --out DIR       Builds, logs and results (default: <root>/rocshmem-validation)
  --arch GFX      GPU architecture (default: auto-detected, e.g. gfx942, gfx950)
  --gpus LIST     HIP_VISIBLE_DEVICES, two ordinals (default: 0,1)
  --filter EXPR   Only run tests matching this pytest -k expression
  --pytorch-patch FILE
                  Apply this patch to the PyTorch checkout (git apply) before the tests
                  and revert it when the script exits. Needed for rocSHMEM commits that
                  include fe767764a8 (reduce wrappers without a team argument) when
                  PyTorch reports ROCm < 10.4; use pytorch-rocshmem-implicit-team.patch.
                  Applied to every commit under test. Do not use it for older commits.
  --rebuild       Rebuild rocSHMEM even if a build for the commit is cached
  --no-ck         Build PyTorch without Composable Kernel (needed on older ROCm
                  where hipcc lacks __builtin_amdgcn_s_wait_asynccnt)
  -q, --quiet     Do not echo command output (it is still saved under <out>)
  -h, --help      Show this help

Environment: ROCM_PATH (default /opt/rocm), PYTHON (default python3).

Layout:  <root>/rocm-systems   <root>/pytorch   <out>/{src,rocshmem,results,logs}
Exit:    0 all tests pass (or are expected skips), 1 test failures, 2 setup error.

Examples:
  ./run_pytorch_validation.sh                                  # test HEAD
  ./run_pytorch_validation.sh --commit1 origin/develop         # test a branch
  ./run_pytorch_validation.sh --pytorch-patch pytorch-rocshmem-implicit-team.patch
  ./run_pytorch_validation.sh --commit1 b10dec97a5 --commit2 HEAD
  ./run_pytorch_validation.sh --commit1 HEAD --commit2 HEAD \
      --commit2-extra-args "-DUSE_TDM=ON"                      # same commit, different build
EOF
}

# ---------------------------------------------------------------- messages ---
if [[ -t 1 ]]; then BLD=$'\e[1m'; RED=$'\e[31m'; YEL=$'\e[33m'; GRN=$'\e[32m'; RST=$'\e[0m'
else BLD=; RED=; YEL=; GRN=; RST=; fi
info() { printf '%s==>%s %s\n' "$BLD" "$RST" "$*"; }
warn() { printf '%sWARNING:%s %s\n' "$YEL" "$RST" "$*" >&2; }
die()  { printf '%sERROR:%s %s\n' "$RED" "$RST" "$*" >&2; exit 2; }
trap 'printf "%sERROR:%s unexpected failure at line %s\n" "$RED" "$RST" "$LINENO" >&2' ERR

# tolog LOGFILE: copy stdin to LOGFILE, and to the terminal unless --quiet.
tolog() { if ((QUIET)); then cat >"$1"; else tee "$1"; fi; }

# run LOGFILE CMD...: run CMD, keep its full output in LOGFILE (and show it
# unless --quiet); abort with a message if it fails.
run() {
  local log=$1; shift
  mkdir -p "$(dirname "$log")"
  if ! "$@" 2>&1 | tolog "$log"; then
    ((QUIET)) && { printf -- '--- last 25 lines of %s ---\n' "$log" >&2; tail -n 25 "$log" >&2; }
    die "command failed: $* (log: $log)"
  fi
}

# quiet LOGFILE CMD...: like run, but append to LOGFILE and just return the status (for retry).
quiet() { local log=$1; shift; if ((QUIET)); then "$@" >>"$log" 2>&1; else "$@" 2>&1 | tee -a "$log"; fi; }

# retry N CMD...: retry flaky network operations.
retry() {
  local n=$1; shift
  local i
  for ((i = 1; i <= n; i++)); do "$@" && return 0; warn "attempt $i/$n failed: $*"; done
  return 1
}

# ----------------------------------------------------------------- options ---
ROOT=${ROCSHMEM_VALIDATION_ROOT:-}
OUT=; ARCH=; GPUS=0,1; FILTER=; REBUILD=0; NO_CK=0; QUIET=0
COMMIT1=HEAD; COMMIT2=; COMMIT1_EXTRA_ARGS=; COMMIT2_EXTRA_ARGS=
PYTORCH_PATCH=; PATCH_APPLIED=0
ROCM_PATH=${ROCM_PATH:-/opt/rocm}
PYTHON=${PYTHON:-python3}

while (($#)); do
  case $1 in
    --commit1) COMMIT1=${2:?--commit1 needs a value}; shift 2 ;;
    --commit2) COMMIT2=${2:?--commit2 needs a value}; shift 2 ;;
    --commit1-extra-args) COMMIT1_EXTRA_ARGS=${2?--commit1-extra-args needs a value}; shift 2 ;;
    --commit2-extra-args) COMMIT2_EXTRA_ARGS=${2?--commit2-extra-args needs a value}; shift 2 ;;
    --root)    ROOT=${2:?--root needs a value}; shift 2 ;;
    --out)     OUT=${2:?--out needs a value}; shift 2 ;;
    --arch)    ARCH=${2:?--arch needs a value}; shift 2 ;;
    --gpus)    GPUS=${2:?--gpus needs a value}; shift 2 ;;
    --filter)  FILTER=${2:?--filter needs a value}; shift 2 ;;
    --pytorch-patch) PYTORCH_PATCH=$(realpath -e -- "${2:?--pytorch-patch needs a value}") \
                       || die "patch file not found: $2"; shift 2 ;;
    --rebuild) REBUILD=1; shift ;;
    --no-ck)   NO_CK=1; shift ;;
    -q|--quiet) QUIET=1; shift ;;
    -h|--help) usage; exit 0 ;;
    *)         usage >&2; die "unknown option: $1" ;;
  esac
done
[[ -n $COMMIT2 || -z $COMMIT2_EXTRA_ARGS ]] || die "--commit2-extra-args needs --commit2"
REFS=("$COMMIT1"); EXTRAS=("$COMMIT1_EXTRA_ARGS")
if [[ -n $COMMIT2 ]]; then REFS+=("$COMMIT2"); EXTRAS+=("$COMMIT2_EXTRA_ARGS"); fi

# Locate rocm-systems: if this script lives in a checkout and --root is not
# given, use that checkout and keep pytorch next to it.
if [[ -z $ROOT ]]; then
  if top=$(git -C "$SCRIPT_DIR" rev-parse --show-toplevel 2>/dev/null); then
    REPO=$top; ROOT=$(dirname "$top")
  else
    ROOT=$HOME/Documents; REPO=$ROOT/rocm-systems
  fi
else
  ROOT=$(realpath -m "$ROOT"); REPO=$ROOT/rocm-systems
fi
OUT=$(realpath -m "${OUT:-$ROOT/rocshmem-validation}")
PYTORCH=$ROOT/pytorch
VENV=$PYTORCH/.venv-rocshmem
SUITE=test/distributed/test_shmem_triton.py::SHMEMTritonTest

# --------------------------------------------------------------- preflight ---
preflight() {
  info "Preflight checks"
  local tool
  for tool in git cmake "$PYTHON" tar; do
    command -v "$tool" >/dev/null || die "required tool not found: $tool"
  done
  [[ -x $ROCM_PATH/bin/hipcc ]] || die "hipcc not found in ROCM_PATH=$ROCM_PATH"
  command -v rocm_agent_enumerator >/dev/null || export PATH=$ROCM_PATH/bin:$PATH

  local gpus
  gpus=$(rocm_agent_enumerator 2>/dev/null | grep -v '^gfx000$' || true)
  [[ -n $gpus ]] || die "no GPU found by rocm_agent_enumerator"
  [[ -n $ARCH ]] || ARCH=$(head -n1 <<<"$gpus")
  (($(grep -cx "$ARCH" <<<"$gpus") >= 2)) \
    || die "need at least 2 GPUs of arch $ARCH (found: $(grep -cx "$ARCH" <<<"$gpus"))"
  info "arch=$ARCH gpus=$GPUS rocm=$ROCM_PATH root=$ROOT out=$OUT"
}

# ------------------------------------------------------------ repositories ---
ensure_repo() {  # rocm-systems: blobless clone, so only the needed commits are downloaded
  if [[ -d $REPO/.git ]]; then info "Using rocm-systems at $REPO"; return; fi
  info "Cloning rocm-systems into $REPO (blobless, no checkout)"
  retry 3 git clone --quiet --filter=blob:none --no-checkout https://github.com/ROCm/rocm-systems.git "$REPO" \
    || die "could not clone rocm-systems"
}

resolve_commit() {  # echo the full sha of a ref, fetching it if unknown locally
  local ref=$1 sha
  sha=$(git -C "$REPO" rev-parse --verify --quiet "$ref^{commit}") || {
    git -C "$REPO" fetch --quiet origin "$ref" 2>/dev/null || true
    sha=$(git -C "$REPO" rev-parse --verify --quiet "$ref^{commit}") \
      || sha=$(git -C "$REPO" rev-parse --verify --quiet FETCH_HEAD^{commit}) \
      || die "cannot resolve commit '$ref' in $REPO"
  }
  echo "$sha"
}

label_suffix() {  # "-DFOO=1 -DBAR" -> "-DFOO_1_DBAR" (filesystem-safe; empty stays empty)
  [[ -z $1 ]] || echo "-$(tr -c 'A-Za-z0-9' '_' <<<"$1" | sed 's/_\+/_/g; s/^_//; s/_$//')"
}

# ----------------------------------------------------------------- pytorch ---
# One PyTorch checkout/venv is shared by all commits. Only torch_rocshmem is
# relinked when the rocSHMEM commit changes.
setup_pytorch() {
  if [[ ! -d $PYTORCH/.git ]]; then
    info "Cloning PyTorch into $PYTORCH"
    retry 3 git clone --quiet --depth 1 https://github.com/pytorch/pytorch "$PYTORCH" || die "could not clone pytorch"
  else
    info "Using PyTorch at $PYTORCH ($(git -C "$PYTORCH" rev-parse --short HEAD))"
  fi

  if [[ ! -f $VENV/.deps-installed ]]; then
    info "Setting up PyTorch venv and dependencies (first run only)"
    mkdir -p "$OUT/logs"
    retry 3 quiet "$OUT/logs/pytorch-submodules.log" \
      git -C "$PYTORCH" submodule update --init --recursive --depth 1 -j 16 --force \
      || die "could not fetch PyTorch submodules (see $OUT/logs/pytorch-submodules.log)"
    rm -rf "$VENV"
    "$PYTHON" -m venv "$VENV"
    local pip="$VENV/bin/python -m pip" log=$OUT/logs/pytorch-deps.log
    local triton; triton="triton-rocm==$(<"$PYTORCH/.ci/docker/triton_version.txt")+git$(head -c 8 "$PYTORCH/.ci/docker/ci_commit_pins/triton.txt")"
    run "$log" $pip install --upgrade pip
    run "$log" bash -c "cd '$PYTORCH' && $pip install --group dev"
    run "$log" $pip install mkl-static mkl-include pytest expecttest hypothesis
    run "$log" $pip install --index-url https://download.pytorch.org/whl/nightly "$triton"
    touch "$VENV/.deps-installed"
  fi
  export PATH=$VENV/bin:$PATH   # ninja, cmake and python from the venv
}

# apply_pytorch_patch: apply --pytorch-patch to the PyTorch checkout; reverted on exit.
apply_pytorch_patch() {
  [[ -n $PYTORCH_PATCH ]] || return 0
  if git -C "$PYTORCH" apply --check --reverse "$PYTORCH_PATCH" 2>/dev/null; then
    warn "$(basename "$PYTORCH_PATCH") is already applied to $PYTORCH; leaving it in place"
    return 0
  fi
  git -C "$PYTORCH" apply --check "$PYTORCH_PATCH" 2>/dev/null \
    || die "$PYTORCH_PATCH does not apply to $PYTORCH ($(git -C "$PYTORCH" rev-parse --short HEAD))"
  git -C "$PYTORCH" apply "$PYTORCH_PATCH" || die "could not apply $PYTORCH_PATCH"
  PATCH_APPLIED=1
  info "Applied $(basename "$PYTORCH_PATCH") to PyTorch (reverted on exit)"
}

revert_pytorch_patch() {
  if ((PATCH_APPLIED)); then
    if git -C "$PYTORCH" apply --reverse "$PYTORCH_PATCH"; then PATCH_APPLIED=0
    else warn "could not revert $PYTORCH_PATCH; run: git -C $PYTORCH apply -R $PYTORCH_PATCH"; fi
  fi
}
trap revert_pytorch_patch EXIT

# link_pytorch PREFIX LABEL: make PyTorch's torch_rocshmem use the rocSHMEM installed in PREFIX.
link_pytorch() {
  local prefix=$1 label=$2 want=$1/lib/cmake/rocshmem cache=$PYTORCH/build/CMakeCache.txt stamp=$PYTORCH/build/.validation-arch
  local have=; [[ -f $cache ]] && have=$(sed -n 's/^rocshmem_DIR:[A-Z]*=//p' "$cache")

  if [[ -f $stamp && $(<"$stamp") != "$ARCH" ]]; then
    die "PyTorch in $PYTORCH was built for $(<"$stamp"), not $ARCH; delete $PYTORCH/build to rebuild"
  fi
  if [[ $have == "$want" && -f $stamp ]]; then info "PyTorch already linked to this rocSHMEM"; return; fi

  if [[ -f $stamp ]]; then info "Relinking PyTorch against $prefix (incremental)"
  else info "Building PyTorch for $ARCH (first run, ~6-10 min)"; fi

  local extra=(-Ccmake.define.rocshmem_DIR="$want")
  ((NO_CK)) && extra+=(-Ccmake.define.USE_ROCM_CK_GEMM=OFF -Ccmake.define.USE_ROCM_CK_SDPA=OFF)
  [[ -f $stamp ]] || run "$OUT/logs/pytorch-hipify.log" bash -c "cd '$PYTORCH' && python tools/amd_build/build_amd.py"
  local log=$OUT/logs/pytorch-build-$label.log
  run "$log" env \
    USE_ROCM=1 USE_NVSHMEM=1 PYTORCH_ROCM_ARCH="$ARCH" CMAKE_PREFIX_PATH="$prefix:$VENV" \
    bash -c "cd '$PYTORCH' && python -m pip install --no-build-isolation -v -e . \"\$@\"" _ "${extra[@]}"

  have=$(sed -n 's/^rocshmem_DIR:[A-Z]*=//p' "$cache")
  [[ $have == "$want" ]] || die "PyTorch picked up rocshmem_DIR=$have instead of $want"
  grep -q "building with rocSHMEM support for arches: .*$ARCH" "$log" \
    || warn "build log does not confirm rocSHMEM support for $ARCH"
  echo "$ARCH" >"$stamp"
}

# ----------------------------------------------------------------- rocshmem ---
# build_rocshmem SHA LABEL EXTRA_CMAKE_ARGS: build + install into $OUT/rocshmem/<label>-<arch>/install
build_rocshmem() {
  local sha=$1 label=$2 extra=$3
  local src=$OUT/src/$label base=$OUT/rocshmem/$label-$ARCH
  local build=$base/build prefix=$base/install

  if [[ -s $prefix/lib/librocshmem_device_$ARCH.bc ]] && ((!REBUILD)); then
    info "Reusing cached rocSHMEM build for $label"; return
  fi
  info "Building rocSHMEM $label for $ARCH${extra:+ (extra cmake args: $extra)}"
  rm -rf "$src" "$base"; mkdir -p "$src"
  git -C "$REPO" archive "$sha" projects/rocshmem | tar -x -C "$src" || die "git archive failed for $label"

  local gen=Ninja; command -v ninja >/dev/null || gen="Unix Makefiles"
  run "$base/rocshmem-build.log" bash -c "
    cmake -G '$gen' -S '$src/projects/rocshmem' -B '$build' \
      -DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_PREFIX='$prefix' \
      -DCMAKE_INSTALL_LIBDIR=lib -DCMAKE_POSITION_INDEPENDENT_CODE=ON \
      -DROCM_PATH='$ROCM_PATH' -DCMAKE_CXX_COMPILER='$ROCM_PATH/bin/hipcc' \
      -DGPU_TARGETS='$ARCH' -DBITCODE_GPU_ARCHS='$ARCH' \
      -DUSE_IPC=ON -DUSE_SDMA=OFF -DBUILD_TOOLS=OFF $extra &&
    cmake --build '$build' --parallel &&
    cmake --install '$build'"
  [[ -s $prefix/lib/librocshmem_device_$ARCH.bc ]] || die "bitcode missing after build: $prefix/lib/librocshmem_device_$ARCH.bc"
}

# -------------------------------------------------------------------- tests ---
# Python helper (stdlib only) to read pytest junit files.
#   rerun  F        tests of the first run that failed or were skipped by the failure cascade
#   summary F...    final status per test; later files override earlier ones
#   compare A B     diff two summary files
read -r -d '' PYHELPER <<'PY' || true
import sys, xml.etree.ElementTree as ET
CASCADE = "Previous test failed"
def load(path):
    out = {}
    for case in ET.parse(path).getroot().iter("testcase"):
        st, why = "pass", ""
        for c in case:
            if c.tag in ("failure", "error"): st, why = "fail", (c.get("message") or "")[:100]
            elif c.tag == "skipped": st, why = "skip", c.get("message") or ""
        out[case.get("name")] = (st, why)
    return out
def summary(files):
    res = {}
    for f in files: res.update(load(f))
    for t, (st, why) in sorted(res.items()):   # a cascade skip means the test never really ran
        if st == "skip" and CASCADE in why: st, why = "fail", "no result (test process crashed)"
        print(f"{st}\t{t}\t{why}")
def tsv(path):
    return {l.split("\t")[1]: l.split("\t")[0] for l in open(path).read().splitlines() if l}
cmd, args = sys.argv[1], sys.argv[2:]
if cmd == "rerun":
    for t, (st, why) in load(args[0]).items():
        if st == "fail" or (st == "skip" and CASCADE in why): print(t)
elif cmd == "summary": summary(args)
elif cmd == "compare":
    a, b = tsv(args[0]), tsv(args[1])
    diff = [(t, a.get(t, "-"), b.get(t, "-")) for t in sorted(set(a) | set(b)) if a.get(t) != b.get(t)]
    print(f"{'test':70} {'A':6} {'B':6}")
    for t, x, y in diff: print(f"{t:70} {x:6} {y:6}")
    print(f"{len(diff)} test(s) differ")
PY
pyhelper() { "$VENV/bin/python" -I -c "$PYHELPER" "$@"; }

# run_tests LABEL PREFIX: sanity check + test class; failures are re-run one by
# one because a crashed GPU rank makes the harness skip all later tests.
run_tests() {
  local label=$1 prefix=$2
  local res=$OUT/results/$label-$ARCH
  rm -rf "$res"; mkdir -p "$res"
  export HSA_DISABLE_COREDUMP_ON_EXCEPTION=1   # crashing tests would otherwise write multi-GB gpucore.* files
  export HIP_VISIBLE_DEVICES=$GPUS ROCSHMEM_LIB_DIR=$prefix/lib TRITON_CACHE_DIR=$res/triton-cache  # fresh per commit
  # The aotriton install step drops libaotriton_v2.so/include into the source tree, which makes
  # torch/_utils_internal.py warn on every import. Harmless; `spin clean` would wipe the build.
  export PYTHONWARNINGS="ignore:torch is installed at:UserWarning${PYTHONWARNINGS:+,$PYTHONWARNINGS}"
  cd "$PYTORCH"

  info "[$label] Sanity check"
  python - "$prefix" "$ARCH" 2>&1 <<'PY' | tolog "$res/sanity.log" || die "sanity check failed (see $res/sanity.log)"
import sys, torch
from torch.distributed import _symmetric_memory as sm
from torch.distributed._symmetric_memory._rocshmem_triton import RocshmemLibFinder
prefix, arch = sys.argv[1:]
assert torch.cuda.device_count() == 2, f"expected 2 visible GPUs, got {torch.cuda.device_count()}"
assert sm.is_nvshmem_available(), "rocSHMEM symmetric memory not available in this PyTorch build"
assert arch in torch.cuda.get_device_properties(0).gcnArchName
lib = RocshmemLibFinder.find_device_library()
assert str(lib).startswith(prefix), f"bitcode {lib} is not from {prefix}"
print(torch.__version__, torch.version.hip, torch.cuda.get_device_properties(0).gcnArchName, lib)
PY
  ((!QUIET)) || tail -n 1 "$res/sanity.log"

  local k=(); [[ -n $FILTER ]] && k=(-k "$FILTER")
  info "[$label] Running $SUITE"
  python -m pytest -q -rs -p no:cacheprovider --junitxml="$res/pass1.xml" "${k[@]}" "$SUITE" \
    2>&1 | tolog "$res/pass1.log" || true
  [[ -f $res/pass1.xml ]] || die "pytest produced no results (see $res/pass1.log)"

  local t n=0
  while read -r t; do
    [[ -n $t ]] || continue
    n=$((n + 1)); info "[$label] Isolated re-run: $t"
    python -m pytest -q -p no:cacheprovider --junitxml="$res/iso-$n.xml" "$SUITE::$t" \
      2>&1 | tolog "$res/iso-$n.log" || true
  done < <(pyhelper rerun "$res/pass1.xml")

  local files=("$res"/pass1.xml); ((n)) && files+=("$res"/iso-*.xml)
  pyhelper summary "${files[@]}" >"$res/results.tsv"
  rm -rf "$res/triton-cache"
  cd - >/dev/null
}

# print_summary LABEL: one line of counts; list failures. Returns 1 if any test failed.
print_summary() {
  local label=$1 tsv=$OUT/results/$1-$ARCH/results.tsv
  local p f s; p=$(grep -c '^pass' "$tsv" || true); f=$(grep -c '^fail' "$tsv" || true); s=$(grep -c '^skip' "$tsv" || true)
  printf '%s%s%s: %s passed, %s failed, %s skipped   (%s)\n' "$BLD" "$label" "$RST" "$p" "$f" "$s" "$tsv"
  awk -F'\t' '$1=="fail" {printf "    FAIL %s  %s\n", $2, $3}' "$tsv"
  ((f == 0))
}

# --------------------------------------------------------------------- main ---
main() {
  preflight
  ensure_repo
  mkdir -p "$OUT"

  # Each build is identified by <short sha>[-<sanitized extra args>], so the
  # same commit built with different args is cached and reported separately.
  local shas=() labels=() i sha
  for i in "${!REFS[@]}"; do
    sha=$(resolve_commit "${REFS[$i]}"); shas+=("$sha")
    labels+=("${sha:0:10}$(label_suffix "${EXTRAS[$i]}")")
    info "Commit $((i + 1)): ${REFS[$i]} -> $(git -C "$REPO" log -1 --format='%h %s' "$sha")${EXTRAS[$i]:+  [extra args: ${EXTRAS[$i]}]}"
  done
  ((${#labels[@]} < 2)) || [[ ${labels[0]} != "${labels[1]}" ]] \
    || die "commit1 and commit2 are identical (same commit and same extra args)"
  git -C "$REPO" diff --quiet HEAD -- projects/rocshmem 2>/dev/null \
    || warn "uncommitted changes in projects/rocshmem are not tested (only committed code is)"

  setup_pytorch
  apply_pytorch_patch
  local rc=0 prefix
  for i in "${!shas[@]}"; do
    prefix=$OUT/rocshmem/${labels[$i]}-$ARCH/install
    build_rocshmem "${shas[$i]}" "${labels[$i]}" "${EXTRAS[$i]}"
    link_pytorch "$prefix" "${labels[$i]}"
    run_tests "${labels[$i]}" "$prefix"
  done

  echo; info "Results"
  for i in "${!labels[@]}"; do print_summary "${labels[$i]}" || rc=1; done
  if ((${#labels[@]} == 2)); then
    local a=${labels[0]} b=${labels[1]}
    echo; info "Comparison  A=$a  B=$b"
    pyhelper compare "$OUT/results/$a-$ARCH/results.tsv" "$OUT/results/$b-$ARCH/results.tsv" \
      | tee "$OUT/results/compare-$a-vs-$b-$ARCH.txt"
  fi
  if ((rc)); then printf '%sFAILED%s: see failures above\n' "$RED" "$RST"; else printf '%sPASSED%s\n' "$GRN" "$RST"; fi
  exit $rc   # not `return`: a non-zero return from main would fire the ERR trap as an "unexpected failure"
}

main
