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

_x() { [[ -x $1 ]] && echo x || echo -; }   # a file's executable bit, for the mode merge

# Upstream's mode when we never moved ours off the base, the rule the content merge follows.
# Skipped entirely for a path we no longer carry: chmod on a missing file would abort the sync
# under `set -e`, after earlier files had already been written.
take_mode() {  # take_mode <label> <base> <theirs> <ours>
  local label=$1 b=$2 th=$3 ours=$4
  [[ -f $ours && -f $th ]] || return 0
  [[ $(_x "$b") != $(_x "$th") && $(_x "$ours") == $(_x "$b") ]] || return 0
  chmod "$([[ $(_x "$th") == x ]] && echo +x || echo -x)" "$ours"
  echo "mode: $label is now $([[ $(_x "$th") == x ]] && echo executable || echo non-executable)"
}

# Build output and this run's own patch, which are not part of the AMD delta. OUT_REL is the
# output file when it lands inside a managed tree: without it a second `--delta <that file>`
# embeds the first patch in the second, and each run grows. `.cpp` is Cython's generated C++,
# which an in-place build leaves beside the .pyx sources and `carries` already drops upstream.
# `*.egg-info` is the metadata `pip install` from the bindings tree leaves behind.
ours_only() {  # ours_only <tree> <path-under-tree>
  case $2 in
    build/*|*/__pycache__/*|*.so|*.pyc|*.egg-info/*|UPSTREAM_VERSION|amd-delta.patch) return 1 ;;
  esac
  [[ $1 == bindings/nccl_m2n && $2 == *.cpp ]] && return 1
  [[ -n ${OUT_REL:-} && $1/$2 == "$OUT_REL" ]] && return 1
  return 0
}

# The subset of each upstream directory we carry, as resync.sh and NRS's m2n_sync.SUBSET define it.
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

# Cleared first: TMP is a common environment variable, and a caller with TMP=/scratch/me exported
# would otherwise have it removed on exit. The trap only ever deletes directories we made.
# MIRROR too: `mirror()` returns early when it is set, so an exported one would be read by
# every git call with no fetch, and a stale clone would put its old main into both pins.
TMP=""; CLEAN_MIRROR=""; CLEAN_NCCL=""; MIRROR=""
trap 'rm -rf "${CLEAN_MIRROR:-}" "${TMP:-}" "${CLEAN_NCCL:-}"' EXIT

mirror() {  # a clone of upstream we can read trees out of; sets $MIRROR
  [[ -n ${MIRROR:-} ]] && return 0
  if [[ -n ${NCCL_EXTENSIONS_CACHE:-} ]]; then
    MIRROR=$NCCL_EXTENSIONS_CACHE
    [[ -d $MIRROR ]] || git clone -q --bare "$REMOTE" "$MIRROR"
    # By URL, not by the cache's own `origin`: a cache made from another remote would otherwise
    # keep answering from that one, and `sync` would merge and pin a commit $REMOTE never had.
    # Pruned, or a branch or tag only the cache still has would resolve and be pinned.
    git -C "$MIRROR" fetch -q --prune "$REMOTE" '+refs/heads/*:refs/heads/*' '+refs/tags/*:refs/tags/*'
  else
    MIRROR=$(mktemp -d); CLEAN_MIRROR=$MIRROR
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
    # Cadence: a new release/<x.y.z> branch is the signal, otherwise main HEAD on demand.
    newest=$(echo "$releases" | tr ' ' '\n' |
             { grep -E '^release/[0-9]+\.[0-9]+\.[0-9]+$' || true; } | sort -V | tail -1)
    if [[ -n $newest ]]; then echo "newest release branch: $newest"; fi
  else
    echo "behind:   no"
  fi
}

nccl_floor() {  # upstream's third_party/nccl pin must be <= RCCL's version.mk
  # third_party/nccl is a submodule, so its tree entry is a gitlink and holds no version text.
  # The version lives in NVIDIA/nccl at that commit, which is one shallow fetch away.
  local rev=$1 theirs ours link
  [[ ${NCCL_FLOOR_CHECK:-on} == off ]] && { echo "nccl floor: skipped (NCCL_FLOOR_CHECK=off)"; return 0; }
  link=$(git -C "$MIRROR" ls-tree "$rev" third_party/nccl | awk '$2 == "commit" {print $3}')
  [[ -n $link ]] || die "$rev has no third_party/nccl submodule, so the NCCL floor cannot be \
checked. Re-run with NCCL_FLOOR_CHECK=off if that is expected."
  CLEAN_NCCL=$(mktemp -d)
  git -C "$CLEAN_NCCL" init -q
  git -C "$CLEAN_NCCL" fetch -q --depth=1 "${NCCL_REMOTE:-https://github.com/NVIDIA/nccl.git}" "$link" \
    || die "could not fetch NCCL ${link:0:10} to read its version. Re-run with NCCL_FLOOR_CHECK=off to skip."
  theirs=$(git -C "$CLEAN_NCCL" show "$link:makefiles/version.mk" 2>/dev/null |
           sed -nE 's/^NCCL_(MAJOR|MINOR|PATCH)[[:space:]]*:=[[:space:]]*([0-9]+).*/\2/p' | paste -sd. -)
  if [[ -z $theirs || $theirs == ".." ]]; then
    die "NCCL ${link:0:10} has no readable makefiles/version.mk, so the floor cannot be checked. \
Re-run with NCCL_FLOOR_CHECK=off if that is expected."
  fi
  ours=$(sed -nE 's/^NCCL_(MAJOR|MINOR|PATCH)[[:space:]]*:=[[:space:]]*([0-9]+).*/\2/p' \
         "$RCCL/makefiles/version.mk" | paste -sd. -)
  echo "nccl floor: upstream wants $theirs (submodule ${link:0:10}), RCCL's version.mk is $ours"
  [[ $(printf '%s\n%s\n' "$theirs" "$ours" | sort -V | head -1) == "$theirs" ]] \
    || die "upstream's third_party/nccl ($theirs) is newer than RCCL's NCCL ($ours): sync NCCL first"
}

delta() {  # our tree vs upstream@pin, per tree
  mirror
  local pin out t tree up f
  pin=$(one_pin); out=${1:-}
  # As a path under projects/rccl, so the enumeration below can recognise its own output.
  OUT_REL=""
  [[ -n $out ]] && OUT_REL=$(realpath -m --relative-to="$RCCL" "$out")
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
    # Excluded files leave empty directories, which `diff -rq` would call an AMD difference.
    find "$TMP/a/$tree" -mindepth 1 -type d -empty -delete
    # Add our own carried files that upstream lacks (Makefile.rocm, scripts/, _rocm_check.py).
    # `carries` asks whether a path is one we copy *from upstream*, which is the wrong question
    # here: it filtered out every file of ours outside upstream's layout, so rocm/sitecustomize.py
    # and tests/rocm/ were missing from the delta while contrib's own files all showed.
    while IFS= read -r f; do
      ours_only "$tree" "$f" || continue
      [[ -e $TMP/b/$tree/$f ]] && continue
      mkdir -p "$TMP/b/$tree/$(dirname "$f")"; cp "$RCCL/$tree/$f" "$TMP/b/$tree/$f"
    done < <(cd "$RCCL/$tree" && find . -type f | sed 's|^\./||')
  done
  if [[ -n $out ]]; then
    # Opened first, and on its own: as part of the group below, a redirection that cannot open
    # $out failed with status 1, which is also how `diff` says "they differ", so the script went
    # on to report a patch it had never written.
    : > "$out" || die "cannot write $out"
    (cd "$TMP" && diff -ruN a b | sed -E 's/^((---|\+\+\+) [^\t]*)\t.*/\1/') >> "$out" || [[ $? == 1 ]]
    echo "wrote $out ($(grep -c '^+++ ' "$out" || true) file(s) differ from upstream@${pin:0:10})"
  else
    (cd "$TMP" && diff -rq a b) || [[ $? == 1 ]]
  fi
}

sync_to() {
  local rev=$1 pin target t tree up f b th ours today rc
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
      if [[ -f $b ]] && cmp -s "$b" "$th"; then
        # Content is untouched, but the mode may not be: upstream flipping a script's executable
        # bit used to be skipped here while the pin advanced, leaving `./script.sh` unusable one
        # way and a stale bit the other. Taken only when our own mode still matches the base, the
        # same rule the content merge follows.
        take_mode "$tree/$f" "$b" "$th" "$ours"
        continue
      fi
      if [[ ! -f $ours ]]; then
        # In the base and gone from ours means we removed it on purpose, and copying it back
        # would undo that silently on every sync. NRS calls this a modify/delete conflict.
        if [[ -f $b ]]; then echo "CONFLICT (deleted by us, changed upstream): $tree/$f"; continue; fi
        mkdir -p "$(dirname "$ours")"; cp "$th" "$ours"; echo "added: $tree/$f"; continue
      fi
      # Both added it: an empty base makes it the conflict it is, parent directory and all.
      [[ -f $b ]] || { mkdir -p "$(dirname "$b")"; : > "$b"; }
      git merge-file -L "ours ($tree/$f)" -L "base (${pin:0:10})" -L "theirs (${target:0:10})" \
        "$ours" "$b" "$th" && rc=0 || rc=$?
      # 0 clean, 1..127 that many conflicts with markers written. Anything else wrote nothing at
      # all -- 255 is a binary it cannot merge -- so there is no conflict to resolve and no
      # marker to find, and advancing the pins would leave them naming content the tree does not
      # have. Stop before that, with both pins untouched.
      # merge-file rewrites $ours in place and keeps its old mode, so a release that changed
      # both the content and the executable bit would move the pins past the mode change.
      take_mode "$tree/$f" "$b" "$th" "$ours"
      if [[ $rc == 0 ]]; then echo "merged: $tree/$f"
      elif (( rc >= 1 && rc <= 127 )); then echo "CONFLICT: $tree/$f"
      else
        die "git merge-file exited $rc on $tree/$f and wrote nothing (a binary changed on both \
sides does this). Both UPSTREAM_VERSION files are untouched. Resolve that file by hand, then \
re-run."
      fi
    done < <({ (cd "$TMP/base" && find . -type f); (cd "$TMP/theirs" && find . -type f); } |
             sed 's|^\./||' | sort -u)
  done
  # The target commit's own date, not today's, exactly as NRS writes it.
  today=$(git -C "$MIRROR" log -1 --format=%ad --date=short "$target")
  for t in "${TREES[@]}"; do
    tree=${t%%:*}
    sed -i -E "s/^([[:space:]]*commit[[:space:]]*:[[:space:]]*)[0-9a-f]{7,40}.*/\1$target/; \
               s/^([[:space:]]*date[[:space:]]*:[[:space:]]*).*/\1$today/" "$RCCL/$tree/UPSTREAM_VERSION"
  done
  echo "both UPSTREAM_VERSION files now name ${target:0:10} ($today)"
  echo "next: resolve any CONFLICT above (RCCL keeps its own files; rule #3 in NRS's catalog covers"
  echo "      these trees), then rewrite the bindings patch, which still describes the old pin:"
  echo "      bindings/nccl_m2n/resync.sh --refresh <nccl-extensions checkout at ${target:0:10}>"
  echo "      Skipping it loses these resolutions the next time resync.sh runs."
  echo "      Then rebuild with Makefile.rocm and commit as:"
  echo "      sync(rccl): nccl_m2n nccl-extensions ${target:0:10}"
}

case "${1:-}" in
  --check-upstream) check_upstream ;;
  --check)          delta ;;
  --delta)          shift; delta "${1:-$M2N/amd-delta.patch}" ;;
  sync)             shift; [[ -n ${1:-} ]] || die "sync needs a revision"; sync_to "$1" ;;
  *) sed -nE '2,23s/^# ?//p' "$0"; exit 2 ;;
esac
