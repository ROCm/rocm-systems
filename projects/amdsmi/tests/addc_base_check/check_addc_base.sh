#!/usr/bin/env bash
# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

# Checks for the vendored addc-base snapshot in projects/amdsmi/third_party/addc-base.
# Run from anywhere inside a git checkout that has that directory:
#
#   check_addc_base.sh provenance        at HEAD, upstream/ is exactly the tree SOURCE names
#   check_addc_base.sh compiler          the C++ compiler is at or above the addc-base floor
#   check_addc_base.sh test [BUILD_DIR]  configure addc-base on its own, build it and run ctest
#
# A parent clone may be shallow or sparse: provenance reads only tree objects.

set -euo pipefail

readonly ADDC_DIR="projects/amdsmi/third_party/addc-base"
readonly GCC_FLOOR=10
readonly CLANG_FLOOR=16

fail() {
    echo "::error::$*" >&2
    exit 1
}

repo_root() {
    git rev-parse --show-toplevel
}

# Same check as "Check provenance" in third_party/addc-base/README.md.
provenance() {
    cd "$(repo_root)"
    local actual expected
    actual="$(git rev-parse "HEAD:${ADDC_DIR}/upstream")" ||
        fail "HEAD has no ${ADDC_DIR}/upstream"
    # SOURCE from the same commit as the tree, so an uncommitted edit cannot pass or fail it.
    expected="$(git show "HEAD:${ADDC_DIR}/SOURCE" | awk '$1=="tree"{print $2}')" ||
        fail "HEAD has no ${ADDC_DIR}/SOURCE"
    [[ -n "${expected}" ]] || fail "${ADDC_DIR}/SOURCE at HEAD has no 'tree' line"
    echo "upstream/ tree at HEAD: ${actual}"
    echo "tree named in SOURCE:   ${expected}"
    if [[ "${actual}" != "${expected}" ]]; then
        fail "${ADDC_DIR}/upstream is not the tree named in SOURCE; upstream/ is the unmodified tag, so re-import it (README.md, \"Updating\") instead of editing it"
    fi
    echo "provenance OK"
}

compiler() {
    local cxx="${CXX:-c++}"
    local macros version
    macros="$("${cxx}" -dM -E -x c++ /dev/null)" || fail "cannot run ${cxx}"
    "${cxx}" --version | head -n 1
    if grep -q '^#define __clang__ ' <<<"${macros}"; then
        version="$(awk '$2=="__clang_major__"{print $3}' <<<"${macros}")"
        echo "compiler: Clang ${version} (floor: Clang ${CLANG_FLOOR})"
        ((version >= CLANG_FLOOR)) || fail "Clang ${version} is below Clang ${CLANG_FLOOR}, which addc-base needs for C++20 ranges"
    else
        version="$(awk '$2=="__GNUC__"{print $3}' <<<"${macros}")"
        echo "compiler: GCC ${version} (floor: GCC ${GCC_FLOOR})"
        ((version >= GCC_FLOOR)) || fail "GCC ${version} is below GCC ${GCC_FLOOR}, which addc-base needs for C++20 <span> and ranges"
    fi
}

# upstream's own tests plus addc-c-smoke, which links the folded archive from C.
run_tests() {
    local root build
    root="$(repo_root)"
    build="${1:-${RUNNER_TEMP:-/tmp}/addc-base-build}"
    cmake -S "${root}/${ADDC_DIR}" -B "${build}" -G Ninja -DAMDSMI_ADDC_BUILD_TESTS=ON
    cmake --build "${build}" --parallel "$(nproc)"
    ctest --test-dir "${build}" -N -R '^addc-c-smoke$' | grep -q 'Total Tests: 1' ||
        fail "addc-c-smoke is not registered"
    ctest --test-dir "${build}" --output-on-failure --no-tests=error --parallel "$(nproc)"
}

case "${1:-}" in
    provenance) provenance ;;
    compiler) compiler ;;
    test) run_tests "${2:-}" ;;
    *)
        echo "usage: $0 provenance | compiler | test [BUILD_DIR]" >&2
        exit 2
        ;;
esac
