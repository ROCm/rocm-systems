#!/usr/bin/env bash
# Builds vram-scope against the hipFile build in ~/vramscope/hipfile-build
cd ~/vramscope/hipfile/visibility-repros || exit 1
L=~/vramscope/hipfile-build/src/amd_detail
/opt/rocm/bin/hipcc -std=c++20 -O2 -g -Wall -Wextra -I. -I../include vram-scope.cpp -o ~/vramscope/bin/vram-scope \
    -L"$L" -lhipfile -Wl,--disable-new-dtags -Wl,-rpath,"$L" -pthread 2>&1 | grep -E "error|warning: " | sort | uniq -c | head -30
ls -la ~/vramscope/bin/vram-scope
