# shellcheck shell=bash disable=SC2034
# (SC2034: resource_usage_compare.sh sources this file and reads the settings
# it sets, which shellcheck cannot see from here.)
###############################################################################
# Copyright (c) Advanced Micro Devices, Inc. All rights reserved.
#
# SPDX-License-Identifier: MIT
###############################################################################
# Resource-usage-analysis profile: how shared/resource-usage-analysis builds
# and measures this project. Sourced by resource_usage_compare.sh; every
# setting and hook is optional, and anything left out is derived (the
# project name from CMake's project(), the GPU target from this machine's
# GPU, the base branch from the remote's default). See
# shared/resource-usage-analysis/README.md for the full contract.

# CMake variable(s) the GPU target is passed in, space-separated.
RUA_GPU_TARGET_CMAKE_VARS="GPU_TARGETS"

# Build config used when --build-config is not given (a script in
# build_configs/ next to this file).
# RUA_DEFAULT_BUILD_CONFIG="default"

# GPU target used when --gpu-target is not given (default: this machine's).
# RUA_DEFAULT_GPU_TARGET="gfx950"

# Paths outside this project that its build needs, relative to the top of the
# repository (the worktrees of a monorepo only check out this project).
# RUA_SPARSE_PATHS=()

# Check out git submodules in each commit's worktree.
# RUA_SUBMODULES=true

# HTML fragment (relative to this directory) appended to the dashboard's
# "Reading this report" notes, e.g. what this project's kinds of rows mean.
# RUA_DASHBOARD_NOTES_HTML="dashboard_notes.html"

# Bump when the collector changes so cached measurements are redone.
# RUA_COLLECT_VERSION=1

# This file is sourced under `set -euo pipefail`; while it is, RUA_HOME,
# RUA_PROFILE_DIR and RUA_PROJECT_DIR are set.
#
# Hooks. Each runs in a subshell with these exported: RUA_HOME,
# RUA_PROFILE_DIR, RUA_PROJECT_NAME, RUA_PROJECT_DIR, RUA_GPU_TARGET,
# RUA_GPU_ARCH, RUA_BUILD_CONFIG, RUA_CALL_TREE, RUA_CALL_TREE_MATCH, RUA_TOP,
# RUA_BUILD_JOBS (only with --jobs) and, while a commit is being measured,
# RUA_KEY, RUA_WORKTREE, RUA_SOURCE_DIR, RUA_BUILD_DIR, RUA_CACHE_DIR,
# RUA_CSV, RUA_BUILD_LOG, RUA_SUMMARY_LOG. PYTHONPATH includes RUA_HOME, so a
# Python collector can `import resource_usage_to_csv`.
#
# rua_pre_build    In the build dir, before the build config runs; export
#                  what the build config needs.
# rua_collect      Turn the build into $RUA_CSV (default: rua_default_collect,
#                  the remarks in $RUA_SUMMARY_LOG). May also write variant
#                  CSVs $RUA_CACHE_DIR/res-$RUA_KEY@<variant>.csv, which get
#                  their own diff and dashboard (rua_measure_bitcode does).
#                  If it fails, the commit is measured again next time.
# rua_report <dir> Extra reports in the report dir, which every run clears
#                  first; what it prints is shown and kept as
#                  project_report.txt. RUA_KEY_1/RUA_CACHE_DIR_1 (and _2 for
#                  a comparison) say where each side's files are.
# rua_call_tree <dir>  Write call_tree.json (resource_call_tree.py json),
#                  call_tree.txt, dynstack.txt and asm/*.s into <dir> for
#                  --call-tree; runs only when a commit is built, not for a
#                  cached one. RUA_CALL_TREE_CMAKE_ARGS are added to that
#                  build; they may only make it keep files the call tree
#                  reads, not change its code (its measurement is cached as
#                  a plain build's). RUA_CALL_TREE_LEGEND_HTML describes it
#                  on the dashboard.
