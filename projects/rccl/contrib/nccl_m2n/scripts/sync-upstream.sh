#!/bin/bash
# SPDX-FileCopyrightText: Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Sync contrib/nccl_m2n and bindings/nccl_m2n from NVIDIA/nccl-extensions, three-way against the
# commit both UPSTREAM_VERSION files name.
#
# NCCL tags no longer carry M2N -- it moved to nccl-extensions, which leaves a "moved" stub README
# in contrib/nccl_m2n/ -- so RCCL's copy cannot ride in on a `git merge -s subtree` of an NCCL tag.
# The nccl-rccl-sync service (NRS) does this inside a sync session (nccl_rccl_sync/m2n_sync.py,
# SYNC_M2N_TARGET), on the same worktree, head and PR as the NCCL merge. This script is the same
# operation by hand, for a sync outside a session and for the weekly cadence check. Keep the two in
# step: same trees, same subset, same pin format, same three-way semantics.
#
# Usage:
#   sync-upstream.sh --check-upstream          what nccl-extensions has vs our pin (no checkout needed)
#   sync-upstream.sh --check                   our trees vs upstream@pin: what the AMD delta is
#   sync-upstream.sh --delta [<out.patch>]     write that delta as a patch
#   sync-upstream.sh sync <rev>                three-way merge <rev> in, rewrite both UPSTREAM_VERSION
#
# Environment:
#   NCCL_EXTENSIONS_REMOTE  default https://github.com/NVIDIA/nccl-extensions.git
#   NCCL_EXTENSIONS_CACHE   bare mirror to reuse (default: a temp clone, removed on exit)
set -euo pipefail

HERE=$(cd "$(dirname "$(readlink -f "$0")")" && pwd)          # contrib/nccl_m2n/scripts
M2N=$(cd "$HERE/.." && pwd)                                    # contrib/nccl_m2n
RCCL=$(cd "$M2N/../.." && pwd)                                 # projects/rccl
REMOTE=${NCCL_EXTENSIONS_REMOTE:-https://github.com/NVIDIA/nccl-extensions.git}

# Our tree (relative to projects/rccl) -> the upstream directory it is a copy of.
TREES=("contrib/nccl_m2n:nccl_m2n" "bindings/nccl_m2n:python")

die() { echo "sync-upstream: $*" >&2; exit 1; }

# Which of the upstream directory a tree actually carries. bindings/nccl_m2n is the M2N *subset* of
# upstream's python/, as resync.sh defines it: nccl.ep is not ours (RCCL has src/algorithms/rccl_ep),
# upstream's examples and tests are not carried, generated binaries never are. contrib/nccl_m2n is
# the whole directory but third_party/, replaced by external/nlohmann_json. NRS's m2n_sync.SUBSET
# says the same; change both together.
carries() {  # carries <tree> <path-under-upstream-dir>
  local tree=$1 p=$2
  case $tree in
    contrib/nccl_m2n)
      [[ $p == third_party/* ]] && return 1
      ;;
    bindings/nccl_m2n)
      case $p in
        LICENSE.txt|MANIFEST.in|pyproject.toml|setup.py|nccl/_extensions/*|nccl/m2n/*) ;;
        *) return 1 ;;
      esac
      case $p in
        *nccl_ep*|nccl/m2n/examples/*|*.so|*.cpp|*/__pycache__/*) return 1 ;;
      esac
      ;;
  esac
  return 0
}

pin_of() {  # pin_of <tree> -- the commit its UPSTREAM_VERSION names
  local f=$RCCL/$1/UPSTREAM_VERSION
  [[ -f $f ]] || die "$1/UPSTREAM_VERSION is missing: nothing records the base to merge from"
  sed -nE 's/^[[:space:]]*commit[[:space:]]*:[[:space:]]*([0-9a-f]{7,40}).*/\1/p' "$f" | head -n1
}

one_pin() {  # both files must name the same commit: the bindings' Cython follows nccl_m2n.h
  local first="" t p
  for t in "${TREES[@]}"; do
    p=$(pin_of "${t%%:*}")
    [[ -n $p ]] || die "${t%%:*}/UPSTREAM_VERSION names no commit (expected a 'commit: <sha>' line)"
    if [[ -z $first ]]; then first=$p
    elif [[ $p != "$first" ]]; then
      die "the UPSTREAM_VERSION files disagree ($first vs $p): sync both trees together"
    fi
  done
  echo "$first"
}

mirror() {  # a clone of upstream we can read trees out of; sets $MIRROR
  [[ -n ${MIRROR:-} ]] && return 0
  if [[ -n ${NCCL_EXTENSIONS_CACHE:-} ]]; then
    MIRROR=$NCCL_EXTENSIONS_CACHE
    [[ -d $MIRROR ]] || git clone -q --bare "$REMOTE" "$MIRROR"
    git -C "$MIRROR" fetch -q --tags origin '+refs/heads/*:refs/heads/*'
  else
    MIRROR=$(mktemp -d); CLEAN_MIRROR=$MIRROR
    trap 'rm -rf "${CLEAN_MIRROR:-}" "${TMP:-}"' EXIT
    git clone -q --bare "$REMOTE" "$MIRROR"
  fi
}

# --- modes --------------------------------------------------------------------------------------

check_upstream() {
  # No checkout: ls-remote only, as NRS's release watch reads NCCL's tags.
  local pin main tags releases newest
  pin=$(one_pin)
  echo "pin:      $pin"
  main=$(git ls-remote "$REMOTE" refs/heads/main | cut -f1)
  echo "main:     ${main:-<none>}"
  tags=$(git ls-remote --tags --refs "$REMOTE" | sed 's#.*refs/tags/##' | sort -V | tail -5 | tr '\n' ' ')
  echo "tags:     ${tags:-<none>}"
  releases=$(git ls-remote --heads "$REMOTE" 'refs/heads/release/*' | sed 's#.*refs/heads/##' | sort -V | tr '\n' ' ')
  echo "release/: ${releases:-<none>}"
  if [[ -n $main && $main != "$pin"* ]]; then
    echo "behind:   yes -- main has moved past the pin"
    # The cadence rule: a new release/<x.y.z> branch means sync to the main commit it branched from;
    # otherwise sync to main HEAD on demand. Tags are sparse and sit on the release branches.
    newest=$(echo "$releases" | tr ' ' '\n' | grep -E '^release/[0-9]+\.[0-9]+\.[0-9]+$' | sort -V | tail -1)
    [[ -n $newest ]] && echo "newest release branch: $newest"
  else
    echo "behind:   no"
  fi
}

nccl_floor() {  # upstream's third_party/nccl pin must be <= RCCL's version.mk
  local rev=$1 theirs ours
  theirs=$(git -C "$MIRROR" show "$rev:third_party/nccl" 2>/dev/null |
           sed -nE 's/.*([0-9]+\.[0-9]+\.[0-9]+-[0-9]+).*/\1/p' | head -n1 || true)
  if [[ -z $theirs ]]; then
    echo "note: $rev gives no third_party/nccl version string; NCCL floor not checked"
    return 0
  fi
  ours=$(sed -nE 's/^NCCL_(MAJOR|MINOR|PATCH)[[:space:]]*:=[[:space:]]*([0-9]+).*/\2/p' \
         "$RCCL/makefiles/version.mk" | paste -sd. -)
  echo "nccl floor: upstream wants $theirs, RCCL's version.mk is $ours"
  [[ $(printf '%s\n%s\n' "${theirs%-*}" "$ours" | sort -V | head -1) == "${theirs%-*}" ]] \
    || die "upstream's third_party/nccl ($theirs) is newer than RCCL's NCCL ($ours): sync NCCL first"
}

delta() {  # our tree vs upstream@pin, per tree
  mirror
  local pin out t tree up f
  pin=$(one_pin); out=${1:-}
  TMP=$(mktemp -d)
  for t in "${TREES[@]}"; do
    tree=${t%%:*}; up=${t##*:}
    mkdir -p "$TMP/a/$tree" "$TMP/b/$tree"
    git -C "$MIRROR" archive "$pin:$up" | tar -C "$TMP/a/$tree" -xf -
    while IFS= read -r f; do
      if ! carries "$tree" "$f"; then rm -f "$TMP/a/$tree/$f"; continue; fi
      [[ -f $RCCL/$tree/$f ]] || continue
      mkdir -p "$TMP/b/$tree/$(dirname "$f")"; cp "$RCCL/$tree/$f" "$TMP/b/$tree/$f"
    done < <(cd "$TMP/a/$tree" && find . -type f | sed 's|^\./||')
  done
  if [[ -n $out ]]; then
    (cd "$TMP" && diff -ruN a b | sed -E 's/^((---|\+\+\+) [^\t]*)\t.*/\1/') > "$out" || [[ $? == 1 ]]
    echo "wrote $out ($(grep -c '^+++ ' "$out" || true) file(s) differ from upstream@${pin:0:10})"
  else
    (cd "$TMP" && diff -rq a b) || [[ $? == 1 ]]
  fi
}

sync_to() {
  local rev=$1 pin target t tree up f b th ours today
  mirror
  pin=$(one_pin)
  target=$(git -C "$MIRROR" rev-parse --verify -q "$rev^{commit}") || die "$rev is not a commit on $REMOTE"
  [[ $pin != "$target" ]] || { echo "already at ${target:0:10}; nothing to do"; return 0; }
  git -C "$MIRROR" cat-file -e "$pin^{commit}" 2>/dev/null || die "the pin ${pin:0:10} is not on $REMOTE"
  nccl_floor "$target"
  echo "three-way: base ${pin:0:10} -> theirs ${target:0:10}"
  TMP=$(mktemp -d)
  for t in "${TREES[@]}"; do
    tree=${t%%:*}; up=${t##*:}
    rm -rf "${TMP:?}/base" "${TMP:?}/theirs"; mkdir -p "$TMP/base" "$TMP/theirs"
    git -C "$MIRROR" archive "$pin:$up"    | tar -C "$TMP/base"   -xf -
    git -C "$MIRROR" archive "$target:$up" | tar -C "$TMP/theirs" -xf -
    while IFS= read -r f; do
      carries "$tree" "$f" || continue
      b=$TMP/base/$f; th=$TMP/theirs/$f; ours=$RCCL/$tree/$f
      if [[ ! -f $th ]]; then
        [[ -f $ours ]] && echo "deleted upstream, left in place: $tree/$f"
        continue
      fi
      [[ -f $b ]] && cmp -s "$b" "$th" && continue        # upstream did not touch it
      if [[ ! -f $ours ]]; then
        mkdir -p "$(dirname "$ours")"; cp "$th" "$ours"; echo "added: $tree/$f"; continue
      fi
      [[ -f $b ]] || : > "$b"                            # both added it: a conflict by definition
      if git merge-file -L "ours ($tree/$f)" -L "base (${pin:0:10})" -L "theirs (${target:0:10})" \
           "$ours" "$b" "$th"; then echo "merged: $tree/$f"
      else echo "CONFLICT: $tree/$f"; fi
    done < <({ (cd "$TMP/base" && find . -type f); (cd "$TMP/theirs" && find . -type f); } |
             sed 's|^\./||' | sort -u)
  done
  today=$(date -u +%Y-%m-%d)
  for t in "${TREES[@]}"; do
    tree=${t%%:*}
    sed -i -E "s/^([[:space:]]*commit[[:space:]]*:[[:space:]]*)[0-9a-f]{7,40}.*/\1$target/; \
               s/^([[:space:]]*date[[:space:]]*:[[:space:]]*).*/\1$today/" "$RCCL/$tree/UPSTREAM_VERSION"
  done
  echo "both UPSTREAM_VERSION files now name ${target:0:10} ($today)"
  echo "next: resolve any CONFLICT above (RCCL keeps its own files; rule #3 in NRS's catalog covers"
  echo "      these trees), rebuild with Makefile.rocm, and commit as:"
  echo "      sync(rccl): nccl_m2n nccl-extensions ${target:0:10}"
}

case "${1:-}" in
  --check-upstream) check_upstream ;;
  --check)          delta ;;
  --delta)          shift; delta "${1:-$M2N/amd-delta.patch}" ;;
  sync)             shift; [[ -n ${1:-} ]] || die "sync needs a revision"; sync_to "$1" ;;
  *) sed -nE '2,23s/^# ?//p' "$0"; exit 2 ;;
esac
