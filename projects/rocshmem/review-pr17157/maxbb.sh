#!/bin/bash
# usage: remarks.sh ARCH SHA -> relink functional tests with LTO inline opt-remarks
set -uo pipefail
arch=$1; sha=$2
B=/home/asojoodi/Documents/rocm-systems/projects/build-cache/$arch-all_backends-$sha
cd $B/tests/functional_tests
cmd=$(cat CMakeFiles/rocshmem_functional_tests.dir/link.txt | sed -e "s# -o rocshmem_functional_tests # -o /tmp/rse/liblink/mb-ft-$arch-$sha #" -e 's#-Xlinker --dependency-file=[^ ]*##')
source ~/mpi_module.sh >/dev/null
eval "nice -n 19 $cmd -Xoffload-linker -mllvm=-amdgpu-inline-max-bb=${MAXBB} -Xoffload-linker -mllvm=-pass-remarks-missed=inline" > /tmp/rse/liblink/maxbb${MAXBB}-$arch-$sha.log 2>&1
echo "$sha link rc=$?"; ls -la /tmp/rse/liblink/maxbb${MAXBB}-$arch-$sha.yaml* 2>&1 | head
