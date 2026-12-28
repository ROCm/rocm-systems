#!/usr/bin/env bash
# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

set -euo pipefail

export DEBIAN_FRONTEND=noninteractive
apt=(apt-get -o Acquire::Retries=2)
install=(install -y --no-install-recommends)

# Finish downloading before invoking dpkg. A failed installation can leave
# partial changes, so return its error directly.
if "${apt[@]}" update --error-on=any &&
    "${apt[@]}" "${install[@]}" --download-only -- "$@"; then
    "${apt[@]}" "${install[@]}" --no-download -- "$@"
    exit
fi

snapshot=$(date -u -d yesterday +%Y%m%dT000000Z)
echo "Live Ubuntu package download failed. Trying Ubuntu snapshot ${snapshot}." >&2

# The explicit URL avoids an initial probe of the live mirror by --snapshot.
# Use fresh lists so later steps can still use the job's configured sources.
snapshot_dir=$(mktemp -d)
trap 'rm -rf -- "$snapshot_dir"' EXIT
chmod 0755 "$snapshot_dir"
mkdir "$snapshot_dir/lists"
cat > "$snapshot_dir/ubuntu.sources" <<EOF
Types: deb
URIs: https://snapshot.ubuntu.com/ubuntu/${snapshot}/
Suites: noble noble-updates noble-security noble-backports
Components: main restricted universe multiverse
Signed-By: /usr/share/keyrings/ubuntu-archive-keyring.gpg
EOF
apt+=(
    -o "Dir::Etc::sourcelist=${snapshot_dir}/ubuntu.sources"
    -o Dir::Etc::sourceparts=-
    -o "Dir::State::lists=${snapshot_dir}/lists"
)
"${apt[@]}" update --error-on=any
"${apt[@]}" "${install[@]}" -- "$@"
