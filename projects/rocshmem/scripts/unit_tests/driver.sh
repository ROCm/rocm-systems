###############################################################################
# Copyright (c) Advanced Micro Devices, Inc. All rights reserved.
#
# SPDX-License-Identifier: MIT
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to
# deal in the Software without restriction, including without limitation the
# rights to use, copy, modify, merge, publish, distribute, sublicense, and/or
# sell copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in
# all copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING
# FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS
# IN THE SOFTWARE.
###############################################################################

#!/bin/bash

# Function to display help information
function display_help {
    echo "Usage:"
    echo "  $0 binary_name all                     # Runs all standard tests"
    echo "  $0 binary_name custom <ranks> <filter> # Runs custom test configuration"
    echo
    echo "Arguments:"
    echo "  binary_name: Name of the binary to run."
    echo "  all: Executes predefined test configurations."
    echo "  custom: Executes a test with custom MPI ranks and GTest filter."
    echo "  ranks: Number of MPI ranks (required for custom mode)."
    echo "  filter: GTest filter string (required for custom mode)."
    echo
}

# Validate number of arguments for each mode
if [[ "$#" -lt 2 ]] ||
   { [[ "$2" == "all" ]] && [[ "$#" -ne 2 ]]; } ||
   { [[ "$2" == "custom" ]] && [[ "$#" -ne 4 ]]; }; then
    display_help
    exit 1
fi

# Get the number of GPUs on the node
if command -v amd-smi >/dev/null && amd-smi version 2>&1 >/dev/null
then
  NUM_GPUS=${NUM_GPUS:-$(amd-smi list | grep GPU | wc -l)}
elif command -v rocm-smi >/dev/null && rocm-smi --version 2>&1 >/dev/null
then
  NUM_GPUS=${NUM_GPUS:-$(rocm-smi --showserial | grep GPU | wc -l)}
fi
NUM_GPUS=${NUM_GPUS:-0}
NUM_GPUS=$(($NUM_GPUS > 0? $NUM_GPUS: 8))

driver_return_status=0
binary_name=$1
mode=$2
timestamp=$(date "+%Y-%m-%d-%H:%M:%S")
log_file="unit_tests_${timestamp}.log"
mpi_timeout=$((20 * 60)) # 20 minutes in seconds

# Function to execute mpirun command
function run_mpirun {
    local np=$1
    local gtest_filter=$2
    local debug_level=${3:-WARN}
    local extra_env=${4:-}
    local env_prefix="ROCSHMEM_DEBUG_LEVEL=$debug_level"
    if [ -n "$extra_env" ]; then
        env_prefix="$env_prefix $extra_env"
    fi
    cmd_str="$env_prefix mpirun -np $np --timeout $mpi_timeout $binary_name --gtest_filter=$gtest_filter >> $log_file 2>&1"
    echo $cmd_str
    eval $cmd_str

    # Test if mpirun failed
    if [ $? -ne 0 ]
    then
        echo "FAILED: $cmd_str" >&2
        cat $log_file
        driver_return_status=1
    fi
}

if [ -n "$(rocminfo | grep gfx1201)" ];
then
  echo "Unit tests disabled in gfx1201"
  echo "See AIROCSHMEM-393"
  # Create empty log files for jenkins to be happy
  >$log_file
  exit
fi

# Processing modes
case $mode in
    all)
        test_with_two_pes="IPCImplSimpleCoarseTestFixture/*:IPCImplSimpleFineTestFixture/*:IPCImplTiledFineTestFixture/*:DegenerateTiledFine.*"
        test_with_two_pes+=":SdmaSimpleCoarse/*:SdmaSimpleFine/*:SdmaTiledFine/*"
        # TDM tests drive PE 0/PE 1 roles directly and require exactly 2 ranks
        tdm_tests="TdmRawPut/*:TdmRawGet/*:TdmWavePut/*:TdmWaveGet/*:TdmStructPut/*"
        test_with_two_pes+=":$tdm_tests"
        # constmem init tests need >= 2 ranks and the full debug level
        constmem_tests="ConstmemInit.*"
        test_with_two_pes+=":$constmem_tests"
        # Library lifecycle tests init/finalize rocSHMEM and need their own process
        init_status_tests="InitStatus.*"
        test_with_two_pes+=":$init_status_tests"
        # TeamSplit2dTest needs 2 ranks and ROCSHMEM_MAX_NUM_TEAMS=1 to exercise
        # the cleanup path; the split succeeds at the default limit and skips.
        team_split_2d_tests="TeamSplit2dTest.*"
        test_with_two_pes+=":$team_split_2d_tests"
        if [ $NUM_GPUS -ge 4 ]
        then
          run_mpirun 4 "-$test_with_two_pes"
        fi
        #run_mpirun 2 "$test_with_two_pes"
        if [ $NUM_GPUS -ge 2 ]
        then
          run_mpirun 2 "$tdm_tests"
          run_mpirun 2 "$constmem_tests" TRACE
          run_mpirun 2 "$init_status_tests"
          run_mpirun 2 "$team_split_2d_tests" WARN "ROCSHMEM_MAX_NUM_TEAMS=1"
        fi
        ;;
    custom)
        # Check if ranks is a positive integer
        if [[ "$3" -le 1 ]]; then
            echo "Error: 'ranks' must be a positive integer."
            display_help
            exit 1
        fi
        run_mpirun $3 $4
        ;;
    *)
        echo "Error: Invalid mode '$mode'." | tee -a "$log_file"
        display_help
        exit 1
        ;;
esac

echo "Tests Completed"
echo "log file: '$log_file'"
exit $driver_return_status
