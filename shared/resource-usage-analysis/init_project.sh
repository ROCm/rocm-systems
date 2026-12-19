#!/usr/bin/env bash
###############################################################################
# Copyright (c) Advanced Micro Devices, Inc. All rights reserved.
#
# SPDX-License-Identifier: MIT
###############################################################################
# Add resource-usage-analysis to a project: writes
#   <project>/tools/resource-usage-analysis/
#     profile.sh                 settings and hooks (all optional)
#     build_configs/default      how to build the project's device code
#     resource_usage_compare.sh  runs the shared tool for this project
# from template/, with the GPU-target CMake variable detected from the
# project's CMake files. Nothing project-specific is hardcoded: the project
# name, GPU target and base branch are derived when the tool runs.
#
# Usage:
#   init_project.sh PROJECT_DIR [--target CMAKE_TARGET]... [--dir RELDIR]
#
#   --target T   Build only target T in build_configs/default (repeatable;
#                default: everything). Pick the targets holding the kernels.
#   --dir RELDIR Where to put it, relative to PROJECT_DIR (default:
#                tools/resource-usage-analysis; scripts/resource-usage-analysis
#                is also found automatically).
#   --force      Overwrite existing files.
###############################################################################
set -euo pipefail

RUA_HOME="$(cd "$(dirname "$(realpath "${BASH_SOURCE[0]}")")" && pwd)"
project=""
reldir="tools/resource-usage-analysis"
targets=()
force=false

_need_arg() {
  # $1 = flag name, $2 = remaining arg count (including the flag itself)
  (( $2 >= 2 )) || { echo "ERROR: $1 requires an argument" >&2; exit 1; }
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --target) _need_arg "$1" "$#"; targets+=("$2"); shift 2 ;;
    --dir)    _need_arg "$1" "$#"; reldir="$2"; shift 2 ;;
    --force)  force=true; shift ;;
    -h|--help) sed -n '7,/^#####/p' "${BASH_SOURCE[0]}" | head -n -1 | sed 's/^# \{0,1\}//'; exit 0 ;;
    -*) echo "ERROR: unknown option $1" >&2; exit 1 ;;
    *)  project="$1"; shift ;;
  esac
done
[[ -n "$project" && -d "$project" ]] || { echo "ERROR: pass the project directory" >&2; exit 1; }
project="$(cd "$project" && pwd)"
out="$project/$reldir"

case "$reldir" in
  tools/resource-usage-analysis|scripts/resource-usage-analysis) ;;
  *) echo "note: $reldir is not a location the tool searches; run it through the" \
          "generated wrapper or pass --profile" >&2 ;;
esac

# Which CMake variable the project takes its GPU targets from. Projects using
# rocm-cmake read GPU_TARGETS (older ones AMDGPU_TARGETS); projects that
# enable CMake's HIP language read CMAKE_HIP_ARCHITECTURES.
# NUL-separated: paths may hold spaces and quotes, which plain xargs splits
# at or chokes on.
cmake_files() {
  find "$project" \( -name build -o -name 'build-*' -o -name third-party -o -name third_party \
         -o -name external -o -name .git \) -prune -o \
       \( -name CMakeLists.txt -o -name '*.cmake' \) -type f -print0
}
mentions() { cmake_files | xargs -0 -r grep -l -E -e "$1" 2>/dev/null | head -n 1; }
if [[ -n "$(mentions '\bGPU_TARGETS\b')" ]]; then
  vars="GPU_TARGETS"
elif [[ -n "$(mentions '(LANGUAGES[^)]*\bHIP\b|enable_language\(\s*HIP|CMAKE_HIP_ARCHITECTURES)')" ]]; then
  vars="CMAKE_HIP_ARCHITECTURES"
elif [[ -n "$(mentions '\bAMDGPU_TARGETS\b')" ]]; then
  vars="AMDGPU_TARGETS"
else
  vars="GPU_TARGETS CMAKE_HIP_ARCHITECTURES"
  echo "note: found no GPU-target variable in the CMake files; passing both" \
       "$vars -- edit RUA_GPU_TARGET_CMAKE_VARS in profile.sh" >&2
fi

for f in profile.sh build_configs/default resource_usage_compare.sh; do
  if [[ -e "$out/$f" && "$force" == false ]]; then
    echo "ERROR: $out/$f exists (pass --force to overwrite)" >&2
    exit 1
  fi
done
mkdir -p "$out/build_configs"
# The wrapper finds the project relative to itself.
rel="$(realpath --relative-to="$out" "$project")"
sed "s|\$here/\.\./\.\.|\$here/$rel|" \
  "$RUA_HOME/template/resource_usage_compare.sh" >"$out/resource_usage_compare.sh"
sed "s/^RUA_GPU_TARGET_CMAKE_VARS=.*/RUA_GPU_TARGET_CMAKE_VARS=\"$vars\"/" \
  "$RUA_HOME/template/profile.sh" >"$out/profile.sh"
if (( ${#targets[@]} )); then
  sed "s/^targets=()$/targets=(${targets[*]})/" \
    "$RUA_HOME/template/build_configs/default" >"$out/build_configs/default"
else
  cp "$RUA_HOME/template/build_configs/default" "$out/build_configs/default"
fi
chmod +x "$out/resource_usage_compare.sh" "$out/build_configs/default"

echo "Wrote $out/{profile.sh,build_configs/default,resource_usage_compare.sh}"
echo "  GPU target passed as: $vars"
echo "Try it (builds the last two commits):"
echo "  $reldir/resource_usage_compare.sh --commit1 HEAD~1 --commit2 HEAD"
