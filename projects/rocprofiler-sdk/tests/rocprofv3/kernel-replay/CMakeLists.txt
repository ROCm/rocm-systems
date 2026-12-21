#
# rocprofv3 tool test for kernel replay (counter collection via snapshot/restore replay)
#
cmake_minimum_required(VERSION 3.21.0 FATAL_ERROR)

project(
    rocprofiler-sdk-tests-rocprofv3-kernel-replay
    LANGUAGES CXX
    VERSION 0.0.0)

find_package(rocprofiler-sdk REQUIRED)
find_package(Python3 REQUIRED)

set(rocprofv3-generate-env
    "PYTHONPATH=${rocprofiler-sdk_LIB_DIR}/python${Python3_VERSION_MAJOR}.${Python3_VERSION_MINOR}/site-packages"
    )

rocprofiler_configure_pytest_files(COPY test_kernel_replay_cli.py
                                        test_kernel_replay_validate.py validate.py)

# Unit test for the rocprofv3 kernel-replay CLI logic. Imports rocprofv3.py directly, so
# it needs no GPU, no application run and no fixtures -- it guards which services replay
# rejects and how counter groups and input-file jobs turn into application runs. Run as a
# plain script rather than under pytest because conftest.py in this directory requires the
# integration-test arguments (--json-input, --passes).
add_test(
    NAME rocprofv3-test-kernel-replay-cli-unit
    COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_BINARY_DIR}/test_kernel_replay_cli.py
            --script $<TARGET_FILE:rocprofiler-sdk::rocprofv3>)

set_tests_properties(
    rocprofv3-test-kernel-replay-cli-unit
    PROPERTIES TIMEOUT 60 LABELS "unit-tests;kernel-replay" FAIL_REGULAR_EXPRESSION
               "${ROCPROFILER_DEFAULT_FAIL_REGEX}")

# Unit test for validate.py: feeds it synthetic replay JSON for gfx1201, gfx1250, gfx942
# and mixed agents, and checks which common sanity counters it skips. Needs no GPU.
add_test(NAME rocprofv3-test-kernel-replay-validate-unit
         COMMAND ${Python3_EXECUTABLE}
                 ${CMAKE_CURRENT_BINARY_DIR}/test_kernel_replay_validate.py)

set_tests_properties(
    rocprofv3-test-kernel-replay-validate-unit
    PROPERTIES TIMEOUT 60 LABELS "unit-tests;kernel-replay" FAIL_REGULAR_EXPRESSION
               "${ROCPROFILER_DEFAULT_FAIL_REGEX}")

# Collect counters via in-process kernel replay. The number of --pmc groups drives the
# number of replay passes (one batch per pass), with device memory restored between
# passes. Each group shares SQ_WAVES and SQ_INSTS_VALU (the sanity counters that must be
# constant across a kernel's passes) plus one unique counter (so the batches are genuinely
# distinct). The kernel-replay app verifies its own results, so a broken restore fails
# this generate step. The execute helper serializes GPU work so other tests cannot
# contaminate the per-pass counters or performance baseline.
set(REPLAY_PASSES 5)

# The untracked-memory app issues three host-pinned saxpy launches and, when supported,
# three fine-grained device launches. Each runs once despite two --pmc groups. The app
# records the expected launch counts after checking device support and application
# results.
set(REPLAY_UNTRACKED_PASS_COUNTS_FILE
    "${CMAKE_CURRENT_BINARY_DIR}/kernel-replay-untracked-memory-pass-counts.txt")

rocprofiler_add_integration_execute_test(
    rocprofv3-test-kernel-replay-generate
    COMMAND
        $<TARGET_FILE:rocprofiler-sdk::rocprofv3> --pmc SQ_WAVES SQ_INSTS_VALU GRBM_COUNT
        --pmc SQ_WAVES SQ_INSTS_VALU GRBM_GUI_ACTIVE --pmc SQ_WAVES SQ_INSTS_VALU
        SQ_INSTS_SALU --pmc SQ_WAVES SQ_INSTS_VALU SQ_INSTS_SMEM --pmc SQ_WAVES
        SQ_INSTS_VALU SQ_INSTS_LDS --replay-mode kernel --kernel-replay-beta-enabled
        --output-format csv json rocpd -d ${CMAKE_CURRENT_BINARY_DIR}/kernel-replay -o out
        -- $<TARGET_FILE:kernel-replay> 1048576 1
    DEPENDS kernel-replay
    TIMEOUT 120
    LABELS "kernel-replay"
    ENVIRONMENT "${rocprofv3-generate-env}"
    FIXTURES_SETUP rocprofv3-test-kernel-replay-data)

# Validate replay structure: each dispatch replayed REPLAY_PASSES times, the shared sanity
# counters (SQ_WAVES, SQ_INSTS_VALU) are constant across a dispatch's passes, the kernels
# are present, and rocpd's counters_collection averages the shared counters over the
# passes rather than summing them. A sanity counter the agent does not report is skipped.
# A counter that reads zero for every dispatch is skipped only on gfx1200 and gfx1201, and
# for SQ_INSTS_VALU on gfx1250; anywhere else that is a failure. The validator stops at
# the first failure (-x).
rocprofiler_add_integration_validate_test(
    rocprofv3-test-kernel-replay-validate BUNDLE_TESTS
    TEST_PATHS validate.py
    COPY conftest.py
    ARGS --json-input
         ${CMAKE_CURRENT_BINARY_DIR}/kernel-replay/out_results.json
         --passes
         ${REPLAY_PASSES}
         --common-counters
         SQ_WAVES
         SQ_INSTS_VALU
         --rocpd-input
         ${CMAKE_CURRENT_BINARY_DIR}/kernel-replay/out_results.db
         -x
    TIMEOUT 120
    LABELS "kernel-replay"
    PYTHON_PATH
        "${rocprofiler-sdk_LIB_DIR}/python${Python3_VERSION_MAJOR}.${Python3_VERSION_MINOR}/site-packages"
    FIXTURES_REQUIRED rocprofv3-test-kernel-replay-data)

# The worked example of the kernel replay documentation
# (docs/how-to/kernel-replay-example-stream.rst): the BabelStream-like application of
# samples/kernel_replay/stream.cpp under rocprofv3, with three counter groups and replay
# of the application's own kernels. The application checks its results, so a broken
# restore fails the generate step. The print-passes test only prints the rocpd rows (read
# with sqlite3 and, where it runs, with "rocpd query"), the JSON records and the first CSV
# lines of that run, which are the output that the documentation shows. It checks nothing
# and exits 0 even when a file is missing. The validate test checks the generated files,
# dispatches, passes, counter groups and that the CSV rows are those of the JSON.
if(TARGET kernel-replay-stream-app)
    rocprofiler_add_integration_execute_test(
        rocprofv3-test-kernel-replay-stream-generate
        COMMAND
            $<TARGET_FILE:rocprofiler-sdk::rocprofv3> --pmc SQ_WAVES SQ_INSTS_VALU
            GRBM_COUNT --pmc SQ_WAVES SQ_INSTS_VALU GRBM_GUI_ACTIVE --pmc SQ_WAVES
            SQ_INSTS_VALU SQ_INSTS_SMEM --replay-mode kernel --kernel-replay-beta-enabled
            --kernel-include-regex stream_ --output-format csv json rocpd -d
            ${CMAKE_CURRENT_BINARY_DIR}/kernel-replay-stream -o out --
            $<TARGET_FILE:kernel-replay-stream-app> 1048576 2
        DEPENDS kernel-replay-stream-app
        TIMEOUT 120
        LABELS "kernel-replay"
        ENVIRONMENT "${rocprofv3-generate-env}"
        FIXTURES_SETUP rocprofv3-test-kernel-replay-stream-data)

    rocprofiler_add_integration_validate_test(
        rocprofv3-test-kernel-replay-stream-validate BUNDLE_TESTS
        TEST_PATHS validate.py
        COPY conftest.py
        ARGS --json-input
             ${CMAKE_CURRENT_BINARY_DIR}/kernel-replay-stream/out_results.json
             --passes
             3
             --expected-dispatch-count
             13
             --rocpd-input
             ${CMAKE_CURRENT_BINARY_DIR}/kernel-replay-stream/out_results.db
             --csv-input
             ${CMAKE_CURRENT_BINARY_DIR}/kernel-replay-stream/out_counter_collection.csv
             -x
             -k
             "dispatch_id_constant_across_replay_passes or expected_logical_dispatch_count or test_common_counters_constant_across_passes or test_some_common_counter_usable or stream_counter_groups or stream_csv_output or rocpd_counters_collection_averages_passes or rocpd_rows_carry_replay_pass"
        TIMEOUT 120
        LABELS "kernel-replay"
        PYTHON_PATH
            "${rocprofiler-sdk_LIB_DIR}/python${Python3_VERSION_MAJOR}.${Python3_VERSION_MINOR}/site-packages"
        FIXTURES_REQUIRED rocprofv3-test-kernel-replay-stream-data)

    add_test(
        NAME rocprofv3-test-kernel-replay-stream-print-passes
        COMMAND
            ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/print_replay_passes.py
            --rocpd ${CMAKE_CURRENT_BINARY_DIR}/kernel-replay-stream/out_results.db
            --rocpd-query --json
            ${CMAKE_CURRENT_BINARY_DIR}/kernel-replay-stream/out_results.json --csv
            ${CMAKE_CURRENT_BINARY_DIR}/kernel-replay-stream/out_counter_collection.csv)

    set_tests_properties(
        rocprofv3-test-kernel-replay-stream-print-passes
        PROPERTIES
            TIMEOUT
            300
            LABELS
            "integration-tests;kernel-replay"
            ENVIRONMENT
            "PYTHONPATH=${rocprofiler-sdk_LIB_DIR}/python${Python3_VERSION_MAJOR}.${Python3_VERSION_MINOR}/site-packages"
            FIXTURES_REQUIRED
            rocprofv3-test-kernel-replay-stream-data
            FAIL_REGULAR_EXPRESSION
            "${ROCPROFILER_DEFAULT_FAIL_REGEX}")
endif()

# Regression test: replay must ignore ROCPROF_COUNTER_GROUPS_INTERVAL (which only paces
# the non-replay round-robin). With it set to 2, a replay path that reused that rotation
# would skip/duplicate groups. replay must still collect every group exactly once per
# dispatch.
rocprofiler_add_integration_execute_test(
    rocprofv3-test-kernel-replay-interval-generate
    COMMAND
        $<TARGET_FILE:rocprofiler-sdk::rocprofv3> --pmc SQ_WAVES SQ_INSTS_VALU GRBM_COUNT
        --pmc SQ_WAVES SQ_INSTS_VALU GRBM_GUI_ACTIVE --pmc SQ_WAVES SQ_INSTS_VALU
        SQ_INSTS_SALU --pmc SQ_WAVES SQ_INSTS_VALU SQ_INSTS_SMEM --pmc SQ_WAVES
        SQ_INSTS_VALU SQ_INSTS_LDS --replay-mode kernel --kernel-replay-beta-enabled
        --output-format csv json rocpd -d
        ${CMAKE_CURRENT_BINARY_DIR}/kernel-replay-interval -o out --
        $<TARGET_FILE:kernel-replay> 1048576 1
    DEPENDS kernel-replay
    TIMEOUT 120
    LABELS "kernel-replay"
    ENVIRONMENT "${rocprofv3-generate-env};ROCPROF_COUNTER_GROUPS_INTERVAL=2"
    FIXTURES_SETUP rocprofv3-test-kernel-replay-interval-data)

rocprofiler_add_integration_validate_test(
    rocprofv3-test-kernel-replay-interval-validate BUNDLE_TESTS
    TEST_PATHS validate.py
    COPY conftest.py
    ARGS --json-input
         ${CMAKE_CURRENT_BINARY_DIR}/kernel-replay-interval/out_results.json
         --passes
         ${REPLAY_PASSES}
         --common-counters
         SQ_WAVES
         SQ_INSTS_VALU
         --rocpd-input
         ${CMAKE_CURRENT_BINARY_DIR}/kernel-replay-interval/out_results.db
         -x
    TIMEOUT 120
    LABELS "kernel-replay"
    PYTHON_PATH
        "${rocprofiler-sdk_LIB_DIR}/python${Python3_VERSION_MAJOR}.${Python3_VERSION_MINOR}/site-packages"
    FIXTURES_REQUIRED rocprofv3-test-kernel-replay-interval-data)

# Regression test for AIPROFSDK-1130: --kernel-iteration-range selects logical launches,
# so replay passes must not consume iterations. With four launches, range 2-3, and two
# counter groups, exactly two logical dispatches must survive and each must carry passes
# [0, 1]. This exercises rejecting launch 1, accepting launches 2 and 3, rejecting launch
# 4, and resetting the cached decision between dispatches.
rocprofiler_add_integration_execute_test(
    rocprofv3-test-kernel-replay-iteration-range-generate
    COMMAND
        $<TARGET_FILE:rocprofiler-sdk::rocprofv3> --pmc SQ_WAVES SQ_INSTS_VALU GRBM_COUNT
        --pmc SQ_WAVES SQ_INSTS_VALU GRBM_GUI_ACTIVE --replay-mode kernel
        --kernel-replay-beta-enabled --kernel-include-regex saxpy --kernel-iteration-range
        "2-3" --kernel-trace --output-format json -d
        ${CMAKE_CURRENT_BINARY_DIR}/kernel-replay-iteration-range -o out --
        $<TARGET_FILE:kernel-replay> 65536 4
    DEPENDS kernel-replay
    TIMEOUT 120
    LABELS "kernel-replay"
    ENVIRONMENT "${rocprofv3-generate-env}"
    FIXTURES_SETUP rocprofv3-test-kernel-replay-iteration-range-data)

# Validate the exact ticket invariant: two selected logical dispatches, each carrying two
# distinct counter-group passes, which are the second and third saxpy launches. Numeric
# dispatch IDs are deliberately not pinned.
rocprofiler_add_integration_validate_test(
    rocprofv3-test-kernel-replay-iteration-range-validate BUNDLE_TESTS
    TEST_PATHS validate.py
    COPY conftest.py
    ARGS --json-input
         ${CMAKE_CURRENT_BINARY_DIR}/kernel-replay-iteration-range/out_results.json
         --passes
         2
         --expected-dispatch-count
         2
         --common-counters
         SQ_WAVES
         SQ_INSTS_VALU
         --selected-kernel
         saxpy
         --selected-launches
         2
         3
         -k
         "dispatch_id_constant_across_replay_passes or expected_logical_dispatch_count or each_pass_collects_distinct_batch or unselected_dispatches_run_once or iteration_range_selects_launches"
    TIMEOUT 120
    LABELS "kernel-replay"
    PYTHON_PATH
        "${rocprofiler-sdk_LIB_DIR}/python${Python3_VERSION_MAJOR}.${Python3_VERSION_MINOR}/site-packages"
    FIXTURES_REQUIRED rocprofv3-test-kernel-replay-iteration-range-data)

# Under --selected-regions only the launches inside a region are profiled, so only they
# count toward --kernel-iteration-range, with replay as without it. The application
# launches saxpy 3 times before the region, 5 times inside it and twice after it, so range
# 2-3 must replay the second and third launches inside the region.
rocprofiler_add_integration_execute_test(
    rocprofv3-test-kernel-replay-selected-regions-generate
    COMMAND
        $<TARGET_FILE:rocprofiler-sdk::rocprofv3> --selected-regions --pmc SQ_WAVES
        SQ_INSTS_VALU GRBM_COUNT --pmc SQ_WAVES SQ_INSTS_VALU GRBM_GUI_ACTIVE
        --replay-mode kernel --kernel-replay-beta-enabled --kernel-include-regex saxpy
        --kernel-iteration-range "2-3" --kernel-trace --output-format json -d
        ${CMAKE_CURRENT_BINARY_DIR}/kernel-replay-selected-regions -o out --
        $<TARGET_FILE:kernel-replay-regions> 65536 3 5 2
    DEPENDS kernel-replay-regions
    TIMEOUT 120
    LABELS "kernel-replay;selected-regions"
    ENVIRONMENT "${rocprofv3-generate-env}"
    FIXTURES_SETUP rocprofv3-test-kernel-replay-selected-regions-data)

rocprofiler_add_integration_validate_test(
    rocprofv3-test-kernel-replay-selected-regions-validate BUNDLE_TESTS
    TEST_PATHS validate.py
    COPY conftest.py
    ARGS --json-input
         ${CMAKE_CURRENT_BINARY_DIR}/kernel-replay-selected-regions/out_results.json
         --passes
         2
         --expected-dispatch-count
         2
         --common-counters
         SQ_WAVES
         SQ_INSTS_VALU
         --selected-kernel
         saxpy
         --selected-launches
         2
         3
         -k
         "dispatch_id_constant_across_replay_passes or expected_logical_dispatch_count or each_pass_collects_distinct_batch or unselected_dispatches_run_once or iteration_range_selects_launches"
    TIMEOUT 120
    LABELS "kernel-replay;selected-regions"
    PYTHON_PATH
        "${rocprofiler-sdk_LIB_DIR}/python${Python3_VERSION_MAJOR}.${Python3_VERSION_MINOR}/site-packages"
    FIXTURES_REQUIRED rocprofv3-test-kernel-replay-selected-regions-data)

# The app checks that host-pinned and fine-grained device saxpy launches each apply their
# update once. Pass counts also verify replay was declined: correct output alone cannot
# distinguish a run-once dispatch from one replayed with restored inputs. Numeric dispatch
# ids are not pinned.
rocprofiler_add_integration_execute_test(
    rocprofv3-test-kernel-replay-untracked-memory-generate
    COMMAND
        $<TARGET_FILE:rocprofiler-sdk::rocprofv3> --pmc SQ_WAVES SQ_INSTS_VALU GRBM_COUNT
        --pmc SQ_WAVES SQ_INSTS_VALU GRBM_GUI_ACTIVE --replay-mode kernel
        --kernel-include-regex saxpy --kernel-replay-beta-enabled --output-format json -d
        ${CMAKE_CURRENT_BINARY_DIR}/kernel-replay-untracked-memory -o out --
        $<TARGET_FILE:kernel-replay> 65536 1 untracked
        ${REPLAY_UNTRACKED_PASS_COUNTS_FILE}
    DEPENDS kernel-replay
    TIMEOUT 120
    LABELS "kernel-replay"
    ENVIRONMENT "${rocprofv3-generate-env}"
    FIXTURES_SETUP rocprofv3-test-kernel-replay-untracked-memory-data)

rocprofiler_add_integration_validate_test(
    rocprofv3-test-kernel-replay-untracked-memory-validate BUNDLE_TESTS
    TEST_PATHS validate.py
    COPY conftest.py
    ARGS --json-input
         ${CMAKE_CURRENT_BINARY_DIR}/kernel-replay-untracked-memory/out_results.json
         --passes
         2
         --expected-pass-counts-file
         ${REPLAY_UNTRACKED_PASS_COUNTS_FILE}
         --common-counters
         SQ_WAVES
         SQ_INSTS_VALU
         -k
         "pass_counts_per_dispatch"
    TIMEOUT 120
    LABELS "kernel-replay"
    PYTHON_PATH
        "${rocprofiler-sdk_LIB_DIR}/python${Python3_VERSION_MAJOR}.${Python3_VERSION_MINOR}/site-packages"
    FIXTURES_REQUIRED rocprofv3-test-kernel-replay-untracked-memory-data)

# One-pass baseline for performance scaling checks (same workload, single --pmc group).
rocprofiler_add_integration_execute_test(
    rocprofv3-test-kernel-replay-baseline-generate
    COMMAND
        $<TARGET_FILE:rocprofiler-sdk::rocprofv3> --pmc SQ_WAVES SQ_INSTS_VALU
        --replay-mode kernel --kernel-replay-beta-enabled --output-format json -d
        ${CMAKE_CURRENT_BINARY_DIR}/kernel-replay-baseline -o out --
        $<TARGET_FILE:kernel-replay> 1048576 1
    DEPENDS kernel-replay
    TIMEOUT 120
    LABELS "kernel-replay;kernel-replay-perf"
    ENVIRONMENT "${rocprofv3-generate-env}"
    FIXTURES_SETUP rocprofv3-test-kernel-replay-perf-data)

# Performance regression: total tool duration and per-pass spans must stay within the
# Figure 5 cost-model ceiling; 5-pass run must not blow up vs the 1-pass baseline.
rocprofiler_add_integration_validate_test(
    rocprofv3-test-kernel-replay-perf-validate BUNDLE_TESTS
    TEST_PATHS validate_perf.py
    COPY conftest.py
    ARGS --json-input
         ${CMAKE_CURRENT_BINARY_DIR}/kernel-replay/out_results.json
         --passes
         ${REPLAY_PASSES}
         --n-elems
         1048576
         --baseline-json
         ${CMAKE_CURRENT_BINARY_DIR}/kernel-replay-baseline/out_results.json
         --max-scaling-ratio
         10.0
    TIMEOUT 60
    LABELS "kernel-replay;kernel-replay-perf"
    PYTHON_PATH
        "${rocprofiler-sdk_LIB_DIR}/python${Python3_VERSION_MAJOR}.${Python3_VERSION_MINOR}/site-packages"
    FIXTURES_REQUIRED rocprofv3-test-kernel-replay-data
                      rocprofv3-test-kernel-replay-perf-data)
