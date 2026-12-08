#!/usr/bin/env bash

# Copyright (c) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
#
# Regenerate ISA and DBT sources for every supported AMDGPU ISA, then format
# changed generated sources through the active virtual environment.
#
# Usage:
#   ./scripts/generate-amdisa.sh

set -Eeuo pipefail

usage() {
  printf 'usage: %s\n' "$(basename "$0")"
}

log() {
  printf '\n==> %s\n' "$*"
}

die() {
  printf 'error: %s\n' "$*" >&2
  exit 1
}

if (($# == 1)) && [[ "$1" == "-h" || "$1" == "--help" ]]; then
  usage
  exit 0
fi
if (($# != 0)); then
  usage >&2
  exit 2
fi

script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)"
rocjitsu="$(cd "$script_dir/.." && pwd -P)"
repo="$(git -C "$script_dir" rev-parse --show-toplevel)" \
  || die "could not find repository root from $script_dir"
repo="$(cd "$repo" && pwd -P)"
isa_xml="$repo/shared/machine-readable-isa/isa"
cdna5_delta="$isa_xml/amdgpu_isa_cdna5_gfx1251_delta.xml"
cdna5_provenance="$isa_xml/amdgpu_isa_cdna5_gfx1251_provenance.json"
cdna5_provenance_verifier="$isa_xml/verify_amdgpu_isa_cdna5_gfx1251_delta.py"
cdna5_variants="$isa_xml/amdgpu_isa_cdna5_variants.json"
isa_out="$rocjitsu/lib/rocjitsu/src/rocjitsu/isa/arch/amdgpu/generated"
dbt_out="$rocjitsu/lib/rocjitsu/src/rocjitsu/code/dbt/generated"

discover_virtualenv() {
  # Keep the generator and pre-commit installation coupled to one active
  # virtual environment. PYTHONPATH below selects amdisa from this checkout.
  if [[ -n "${VIRTUAL_ENV:-}" ]]; then
    printf '%s\n' "$VIRTUAL_ENV"
    return
  fi

  local active_python active_prefix
  active_python="$(command -v python || true)"
  if [[ -n "$active_python" ]]; then
    active_prefix="$(
      "$active_python" -c \
        'import sys; print(sys.prefix if sys.prefix != sys.base_prefix else "")'
    )"
  fi
  [[ -n "${active_prefix:-}" ]] \
    || die "no active Python virtual environment; activate one before running"
  printf '%s\n' "$active_prefix"
}

venv="$(discover_virtualenv)"
python="$venv/bin/python"
pre_commit="$venv/bin/pre-commit"

# \NPI new ISA family: add its in-tree MR ISA XML to this supported-ISA list.
isa_entries=(
  "cdna1:$isa_xml/amdgpu_isa_cdna1.xml"
  "cdna2:$isa_xml/amdgpu_isa_cdna2.xml"
  "cdna3:$isa_xml/amdgpu_isa_cdna3.xml"
  "cdna4:$isa_xml/amdgpu_isa_cdna4.xml"
  "rdna1:$isa_xml/amdgpu_isa_rdna1.xml"
  "rdna2:$isa_xml/amdgpu_isa_rdna2.xml"
  "rdna3:$isa_xml/amdgpu_isa_rdna3.xml"
  "rdna3_5:$isa_xml/amdgpu_isa_rdna3_5.xml"
  "rdna4:$isa_xml/amdgpu_isa_rdna4.xml"
  "cdna5:$isa_xml/amdgpu_isa_cdna5.xml"
)

for dir in "$repo" "$rocjitsu" "$isa_out" "$dbt_out" "$venv"; do
  [[ -d "$dir" ]] || die "directory not found: $dir"
done
for exe in "$python" "$pre_commit"; do
  [[ -x "$exe" ]] || die "executable not found: $exe"
done
for entry in "${isa_entries[@]}"; do
  [[ -f "${entry#*:}" ]] || die "ISA XML not found: ${entry#*:}"
done
for input in "$cdna5_delta" "$cdna5_provenance" "$cdna5_provenance_verifier" \
  "$cdna5_variants"; do
  [[ -f "$input" ]] || die "CDNA5 extension input not found: $input"
done

export PATH="$venv/bin:$PATH"
export PYTHONPATH="$rocjitsu/lib/python${PYTHONPATH:+:$PYTHONPATH}"

log "Verify CDNA5 gfx1251 public provenance"
"$python" "$cdna5_provenance_verifier" --manifest "$cdna5_provenance"

# Generate and format in a private tree so byte-identical outputs retain their timestamps.
# Keeping the tree under ROCjitsu also lets clang-format inherit the project style.
stage="$(mktemp -d "$rocjitsu/.amdisa.XXXXXXXX")"
trap 'rm -rf -- "$stage"' EXIT
source_root="$rocjitsu/lib/rocjitsu/src"
"$python" "$script_dir/amdisa-output.py" stage "$source_root" "$stage"

"$python" "$isa_xml/generate_amdgpu_isa_rdna1_dot_product.py" "$stage/rdna1-dot-product.xml"

log "Running amdisa generator"
"$python" -m amdisa \
  "${isa_entries[@]}" \
  --isa-additions "cdna1:$isa_xml/amdgpu_isa_cdna1_legacy_math.xml" \
  --isa-additions "cdna1:$isa_xml/amdgpu_isa_cdna1_ds_src2.xml" \
  --isa-additions "cdna2:$isa_xml/amdgpu_isa_cdna2_legacy_math.xml" \
  --isa-additions "cdna3:$isa_xml/amdgpu_isa_cdna3_legacy_math.xml" \
  --isa-additions "cdna4:$isa_xml/amdgpu_isa_cdna4_legacy_math.xml" \
  --isa-additions "rdna1:$stage/rdna1-dot-product.xml" \
  --isa-variants "rdna1:$isa_xml/amdgpu_isa_rdna1_variants.json" \
  --isa-additions "rdna2:$isa_xml/amdgpu_isa_rdna2_atc_probe.xml" \
  --isa-additions "rdna4:$isa_xml/amdgpu_isa_rdna4_barrier_state.xml" \
  --isa-additions "cdna5:$cdna5_delta" \
  --isa-variants "cdna5:$cdna5_variants" \
  --isa-output "$stage/${isa_out#"$source_root/"}" \
  --regenerate-operations \
  --include-root "$stage" \
  --dbt-output "$stage/${dbt_out#"$source_root/"}"

log "Formatting generated files"
# Compare raw output against the checked-out files before invoking the pinned hook.
# The pre-commit file filters select supported C/C++ extensions.
"$python" "$script_dir/amdisa-output.py" format "$source_root" "$stage" > "$stage/format-files"
format_files=()
while IFS= read -r -d '' staged; do
  format_files+=("${staged#"$repo/"}")
done < "$stage/format-files"
if ((${#format_files[@]} > 0)); then
  # Keep generated output braced even while the project style allows unbraced
  # statements. Reuse the repository's clang-format revision and file filters.
  format_config="$stage/format-config.yaml"
  "$python" - "$repo/.pre-commit-config.yaml" "$format_config" <<'PY'
from pathlib import Path
import sys

import yaml

source, destination = map(Path, sys.argv[1:])
config = yaml.safe_load(source.read_text())
hook = next(
    hook
    for repository in config['repos']
    for hook in repository['hooks']
    if hook['id'] == 'clang-format'
)
hook['entry'] = 'clang-format -i'
hook['args'] = ['--style={BasedOnStyle: InheritParentConfig, InsertBraces: true}']
destination.write_text(yaml.safe_dump(config, sort_keys=False))
PY
  (
    cd "$repo"
    # pre-commit exits nonzero when clang-format rewrites files. Run it again
    # to distinguish that expected first result from a persistent hook failure.
    if ! "$pre_commit" run --config "$format_config" clang-format --files "${format_files[@]}"; then
      log "Verifying files updated by clang-format"
      "$pre_commit" run --config "$format_config" clang-format --files "${format_files[@]}"
    fi
  )
else
  printf '  no changed generated files to format\n'
fi

"$python" "$script_dir/amdisa-output.py" publish "$source_root" "$stage"
