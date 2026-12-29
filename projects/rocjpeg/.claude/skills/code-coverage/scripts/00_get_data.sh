#!/usr/bin/env bash
# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
# Step 0: get jpeg_samples, the images the Jenkins job decodes, into $JPEG_SAMPLES. The archive is not public: set JPEG_SAMPLES_URL to its location.
set -euo pipefail
source "$(dirname "$0")/env.sh"
URL=${JPEG_SAMPLES_URL:-}
count() { find "$1" -type f \( -iname '*.jpg' -o -iname '*.jpeg' \) | wc -l; }

if [[ -d $JPEG_SAMPLES ]]; then
  echo "$JPEG_SAMPLES exists: $(count "$JPEG_SAMPLES") images"; exit 0
fi
[[ -n $URL ]] || die "$JPEG_SAMPLES not found. Set JPEG_SAMPLES_URL to the jpeg_samples.zip of the Jenkins job, or point
JPEG_SAMPLES at any directory of baseline JPEG files (the numbers will then differ from SKILL.md)."
T=$(mktemp -d)
curl -fsSL --connect-timeout 15 -o "$T/s.zip" "$URL" || die "cannot download $URL"
python3 -m zipfile -e "$T/s.zip" "$T/x"
src=$T/x; [[ -d $T/x/jpeg_samples ]] && src=$T/x/jpeg_samples
mkdir -p "$(dirname "$JPEG_SAMPLES")"; mv "$src" "$JPEG_SAMPLES"
echo "$JPEG_SAMPLES: $(count "$JPEG_SAMPLES") images"
