#!/usr/bin/env bash
# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
# Step 3: the jpegdecode commands of the Jenkins job (rocjpeg/common.groovy): every output format, with and without a crop.
set -uo pipefail
source "$(dirname "$0")/env.sh"
need_build; BIN=$TESTS/jpegDecode/jpegdecode; need_ctest "$BIN"
[[ -d $JPEG_SAMPLES ]] || die "$JPEG_SAMPLES not found; run 00_get_data.sh"
P=$PROF/01_jenkins; fresh_dir "$P"; n=0; bad=0
export HIP_VISIBLE_DEVICES=$HIP_DEV LD_LIBRARY_PATH=$PREFIX/lib:$ROCM_PATH/lib
for crop in "" "-crop 0,0,100,100"; do
  for fmt in "" "-fmt yuv_planar" "-fmt y" "-fmt rgb" "-fmt rgb_planar"; do
    n=$((n + 1))
    LLVM_PROFILE_FILE="$P/%p_%m.profraw" timeout -k 10 600 "$BIN" -i "$JPEG_SAMPLES" $fmt $crop > "$LOGS/jenkins_$n.log" 2>&1
    r=$?; echo "jpegdecode -i jpeg_samples $fmt $crop: exit $r"; [[ $r == 0 ]] || bad=$((bad + 1))
  done
done
echo "jenkins: $n commands, $bad failed"; [[ $bad == 0 ]]
