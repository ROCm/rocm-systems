#!/usr/bin/env bash
# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
#
# Usage (as root): ci-install-ubuntu-packages.sh PACKAGE...
#
# Installs packages from the configured Ubuntu archive. If refreshing the
# package lists or downloading the packages fails, installs them instead from
# Ubuntu's snapshot of the archive at 00:00 UTC on the previous day.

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

# shellcheck source=/dev/null
codename=$(. /etc/os-release && echo "${VERSION_CODENAME:?}")
snapshot=$(date -u -d yesterday +%Y%m%dT000000Z)
echo "::warning::Live Ubuntu package download failed. Trying Ubuntu snapshot ${snapshot}."

# The explicit URL avoids an initial probe of the live mirror by --snapshot.
# Use fresh lists so later steps can still use the job's configured sources.
snapshot_dir=$(mktemp -d)
trap 'rm -rf -- "${snapshot_dir}"' EXIT
# APT downloads as the unprivileged _apt user.
chmod 0755 "${snapshot_dir}"
mkdir "${snapshot_dir}/lists"
cat > "${snapshot_dir}/ubuntu.sources" <<EOF
Types: deb
URIs: https://snapshot.ubuntu.com/ubuntu/${snapshot}/
Suites: ${codename} ${codename}-updates ${codename}-security ${codename}-backports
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
