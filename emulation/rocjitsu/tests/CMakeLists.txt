# Copyright (c) 2025-2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

include(rj_configure_target)
include(rj_configure_device_tests)
include(rj_find_rocm_library)

if(PROJECT_IS_TOP_LEVEL)
    set(rj_subproject_binary_dir "${CMAKE_CURRENT_BINARY_DIR}/subproject")
    add_test(
        NAME cmake.configure_subproject
        COMMAND
            ${CMAKE_COMMAND} -G "${CMAKE_GENERATOR}" -S
            "${CMAKE_CURRENT_SOURCE_DIR}/subproject" -B
            "${rj_subproject_binary_dir}" -DBUILD_TESTING=ON
            "-DCMAKE_MAKE_PROGRAM=${CMAKE_MAKE_PROGRAM}"
            "-DROCM_PATH=${ROCM_PATH}"
            "-DRJ_RUNTIME_API_HEADERS_SOURCE_DIR=${RJ_RUNTIME_API_HEADERS_SOURCE_DIR}"
            "-DCMAKE_C_COMPILER=${CMAKE_C_COMPILER}"
            "-DCMAKE_CXX_COMPILER=${CMAKE_CXX_COMPILER}"
            "-DFETCHCONTENT_SOURCE_DIR_GOOGLETEST=${googletest_SOURCE_DIR}"
            "-DFETCHCONTENT_SOURCE_DIR_FLATBUFFERS=${flatbuffers_SOURCE_DIR}"
            "-DFETCHCONTENT_SOURCE_DIR_RJ_ZSTD=${rj_zstd_SOURCE_DIR}"
            "-DFETCHCONTENT_BASE_DIR=${rj_subproject_binary_dir}/third_party"
    )
    set_tests_properties(
        cmake.configure_subproject
        PROPERTIES FIXTURES_SETUP rj_subproject
    )

    # Exercise a source-relative test registration in the configured child.
    add_test(
        NAME cmake.add_subdirectory
        COMMAND
            ${CMAKE_CTEST_COMMAND} --test-dir
            "${rj_subproject_binary_dir}/rocjitsu" -C "$<CONFIG>" -R
            "^CommandProcessorSdmaBoundaryTest$" --no-tests=error
            --output-on-failure
    )
    set_tests_properties(
        cmake.add_subdirectory
        PROPERTIES FIXTURES_REQUIRED rj_subproject
    )
endif()

if(RJ_ENABLE_UBSAN)
    add_executable(ubsan_vptr_probe ubsan_vptr_probe.cpp)
    rj_configure_target(ubsan_vptr_probe WARNINGS)
    add_test(
        NAME cmake.ubsan_vptr
        COMMAND
            ${CMAKE_COMMAND} -DPROBE=$<TARGET_FILE:ubsan_vptr_probe>
            -DEXPECT_VPTR=${RJ_UBSAN_VPTR} -P
            ${CMAKE_CURRENT_SOURCE_DIR}/check_ubsan_vptr.cmake
    )
endif()

if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
    add_executable(host_access_guard_test host_access_guard_test.cpp)
    target_link_libraries(
        host_access_guard_test
        PRIVATE GTest::gtest_main Threads::Threads
    )
    rj_configure_target(host_access_guard_test PRIVATE_INCLUDES WARNINGS)
    rj_add_gtest_tests(host_access_guard_test)
    if(RJ_INSTALL_TESTS)
        file(
            APPEND "${RJ_INSTALL_CTEST_FILE}"
            "include(\"host_access_guard_test.cmake\")\n"
        )
    endif()

    # A separate executable lets --wrap hide modern stat symbols without
    # affecting any other test or the interposer's own symbol resolution.
    add_executable(
        libc_passthrough_test
        libc_passthrough_test.cpp
        ../lib/rocjitsu/src/rocjitsu/kmd/linux/host_calls.cpp
        ../lib/rocjitsu/src/rocjitsu/kmd/linux/libc_passthrough.cpp
    )
    target_include_directories(
        libc_passthrough_test
        PRIVATE ../lib/rocjitsu/src ../lib/util/include
    )
    target_link_libraries(
        libc_passthrough_test
        PRIVATE GTest::gtest_main Threads::Threads ${CMAKE_DL_LIBS}
    )
    target_link_options(libc_passthrough_test PRIVATE "-Wl,--wrap=dlsym")
    rj_configure_target(libc_passthrough_test WARNINGS)
    add_test(NAME LibcPassthrough.NativeStat COMMAND libc_passthrough_test)
    # Force the old ABI only on hosts for which the resolver knows the
    # stat version even when the build headers omit _STAT_VER.
    if(CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|amd64|AMD64|aarch64|arm64)$")
        add_test(
            NAME LibcPassthrough.LegacyStat
            COMMAND
                ${CMAKE_COMMAND} -E env RJ_TEST_LEGACY_STAT=1
                $<TARGET_FILE:libc_passthrough_test>
        )
    endif()
    add_test(
        NAME MemoryKeeper.ScrubbedEnvironmentStartup
        COMMAND
            ${CMAKE_COMMAND} "-DKEEPER=$<TARGET_FILE:rocjitsu_memory>" -P
            ${CMAKE_CURRENT_SOURCE_DIR}/check_memory_keeper_startup.cmake
    )
    add_test(
        NAME cmake.hip_toolchain_failure
        COMMAND
            ${CMAKE_COMMAND} "-DRJ_SOURCE_DIR=${PROJECT_SOURCE_DIR}"
            "-DRJ_BINARY_DIR=${CMAKE_CURRENT_BINARY_DIR}/hip_toolchain_failure"
            "-DCMAKE_C_COMPILER=${CMAKE_C_COMPILER}"
            "-DCMAKE_CXX_COMPILER=${CMAKE_CXX_COMPILER}"
            "-DGOOGLETEST_SOURCE_DIR=${googletest_SOURCE_DIR}"
            "-DFLATBUFFERS_SOURCE_DIR=${flatbuffers_SOURCE_DIR}"
            "-DRJ_ZSTD_SOURCE_DIR=${rj_zstd_SOURCE_DIR}" -P
            ${CMAKE_CURRENT_SOURCE_DIR}/check_hip_toolchain_failure.cmake
    )
endif()

# The LDS bank model has no simulator dependencies, so its test builds without the simulator.
add_executable(
    lds_banks_model_test
    lds-banks/bank_model_test.cpp
    ../lib/rocjitsu/src/rocjitsu/vm/plugins/lds_banks/bank_model.cpp
)
target_include_directories(lds_banks_model_test PRIVATE ../lib/rocjitsu/src)
target_link_libraries(lds_banks_model_test PRIVATE GTest::gtest_main)
rj_configure_target(lds_banks_model_test WARNINGS)
rj_add_gtest_tests(lds_banks_model_test)
if(RJ_INSTALL_TESTS)
    file(
        APPEND "${RJ_INSTALL_CTEST_FILE}"
        "include(\"lds_banks_model_test.cmake\")\n"
    )
endif()

# Device kernels (compiled from HIP sources for simulator testing).
add_subdirectory(kernels)

# Common object libraries linked by all test/tool executables.
set(RJ_OBJECT_LIBS
    rocjitsu_analysis
    rocjitsu_code
    rocjitsu_code_object
    rocjitsu_executable
    rocjitsu_isa
    rocjitsu_isa_registry
    simdojo
    rocjitsu_kmd
    rocjitsu_vm
    rocjitsu_vm_amdgpu
    rocjitsu_cu_execution
    rocjitsu_plugin_logging
    rocjitsu_plugin_race_detector
    rocjitsu_plugin_throughput
    rocjitsu_plugin_instruction_mix
    rocjitsu_plugin_lds_banks
    rocjitsu_plugin_loader
    rocjitsu_vm_risc_v
    rocjitsu_config
    rocjitsu_dbt_config
    rocjitsu_ip_discovery
    rocjitsu_pci
)
if(ROCJITSU_ENABLE_PERFSIM_PLUGIN)
    list(APPEND RJ_OBJECT_LIBS rocjitsu_plugin_perfsim)
endif()

# Link a synthetic provider into its own image. Other tests use the default.
add_executable(topology_provider_test topology_provider_test.cpp)
target_link_libraries(
    topology_provider_test
    PRIVATE
        ${RJ_OBJECT_LIBS}
        util
        flatbuffers
        Threads::Threads
        GTest::gtest_main
)
rj_configure_target(topology_provider_test PRIVATE_INCLUDES GENERATED SCHEMAS WARNINGS)
rj_add_gtest_tests(topology_provider_test)

# Exercise the same CU entry points available to a standalone execution driver.
add_executable(
    rocjitsu_cu_execution_test
    wavefront_slot_test.cpp
    cu_admission_test.cpp
)
target_link_libraries(
    rocjitsu_cu_execution_test
    PRIVATE rocjitsu_cu_execution GTest::gtest_main
)
rj_configure_target(rocjitsu_cu_execution_test WARNINGS)
rj_add_gtest_tests(rocjitsu_cu_execution_test)

# --- Unit / integration test suite ---

find_package(Python3 REQUIRED COMPONENTS Interpreter)
set(_rj_cli_failure_script
    "${CMAKE_CURRENT_SOURCE_DIR}/check_cli_failure.cmake"
)
set(_rj_process_grid_script
    "${CMAKE_CURRENT_SOURCE_DIR}/process_grid_test.cmake"
)
set(_rj_process_grid_failure_script
    "${CMAKE_CURRENT_SOURCE_DIR}/process_grid_failure_test.cmake"
)
set(_rj_process_grid_signal_script
    "${CMAKE_CURRENT_SOURCE_DIR}/process_grid_signal_test.cmake"
)
set(_rj_process_grid_pid1_script
    "${CMAKE_CURRENT_SOURCE_DIR}/process_grid_pid1_test.cmake"
)
set(_rj_process_grid_rccl_script
    "${CMAKE_CURRENT_SOURCE_DIR}/process_grid_rccl_test.cmake"
)
add_test(NAME RocjitsuVersion COMMAND $<TARGET_FILE:rocjitsu_bin> --version)
set_tests_properties(
    RocjitsuVersion
    PROPERTIES
        PASS_REGULAR_EXPRESSION
            "rocjitsu ${PROJECT_VERSION}[\r\n]+git revision: .+[\r\n]+git commit: .+[\r\n]+config_version: 1[\r\n]*$"
)
# The daemon guest relies on preload interposition. Explicit embedding-only
# helper and plugin origin behavior is covered by VmEmbeddingApi below.
if(CMAKE_SYSTEM_NAME STREQUAL "Linux" AND ROCJITSU_ENABLE_INTERPOSER)
    file(
        RELATIVE_PATH
        _rj_cli_keeper_install_path
        "${CMAKE_INSTALL_FULL_BINDIR}"
        "${CMAKE_INSTALL_FULL_LIBEXECDIR}/rocjitsu/rocjitsu-memory"
    )
    add_test(
        NAME RocjitsuCliLoadOrigin
        COMMAND
            ${CMAKE_COMMAND} "-DTEST_EXECUTABLE=$<TARGET_FILE:rocjitsu_bin>"
            "-DTEST_ROOT=${CMAKE_CURRENT_BINARY_DIR}/cli-load-origin"
            "-DTEST_HELPER_RELPATH=${_rj_cli_keeper_install_path}"
            "-DTEST_DECOY_PLUGIN=$<TARGET_FILE:plugin_loader_fixture_missing>"
            "-DTEST_PLUGIN_NAME=$<TARGET_FILE_NAME:rocjitsu_plugin_instruction-mix_so>"
            -P ${CMAKE_CURRENT_SOURCE_DIR}/cli_load_origin_test.cmake
    )
    set_tests_properties(
        RocjitsuCliLoadOrigin
        PROPERTIES RUN_SERIAL TRUE TIMEOUT 60
    )
endif()
set(_rj_paths_runtime "${CMAKE_CURRENT_BINARY_DIR}/paths-runtime")
add_test(
    NAME RocjitsuPaths
    COMMAND
        ${CMAKE_COMMAND} -E env ROCJITSU_RUNTIME_DIR=${_rj_paths_runtime}
        $<TARGET_FILE:rocjitsu_bin> paths
)
set_tests_properties(
    RocjitsuPaths
    PROPERTIES
        PASS_REGULAR_EXPRESSION
            "runtime_dir: .*/paths-runtime[\r\n]+daemon_socket: .*/paths-runtime/daemon.sock[\r\n]+config_handoff_path: .*/paths-runtime/config_path"
        FAIL_REGULAR_EXPRESSION "default_config_path|invocation_"
)
add_test(
    NAME RocjitsuPathsJson
    COMMAND
        ${CMAKE_COMMAND} "-DTEST_EXECUTABLE=$<TARGET_FILE:rocjitsu_bin>"
        "-DTEST_RUNTIME_DIR=${_rj_paths_runtime}" -P
        ${CMAKE_CURRENT_SOURCE_DIR}/check_rocjitsu_paths_json.cmake
)
add_test(
    NAME RocjitsuPathsRejectsUnknown
    COMMAND
        ${CMAKE_COMMAND} "-DTEST_EXECUTABLE=$<TARGET_FILE:rocjitsu_bin>"
        "-DTEST_ARGS=paths;--bogus"
        "-DTEST_REGEX=rocjitsu paths: unknown flag '--bogus'" -P
        ${_rj_cli_failure_script}
)

add_test(NAME RocjitsuBackends COMMAND $<TARGET_FILE:rocjitsu_bin> backends)
set_tests_properties(
    RocjitsuBackends
    PROPERTIES
        PASS_REGULAR_EXPRESSION
            "rocjitsu\\*[ ]+yes[ ]+yes[ ]+ROCm just-in-time GPU emulation backend"
)
add_test(
    NAME RocjitsuBackendsLong
    COMMAND $<TARGET_FILE:rocjitsu_bin> backends --long
)
set_tests_properties(
    RocjitsuBackendsLong
    PROPERTIES PASS_REGULAR_EXPRESSION "rocjitsu \\(default\\)"
)
add_test(
    NAME RocjitsuBackendsShortLong
    COMMAND $<TARGET_FILE:rocjitsu_bin> backends -l
)
set_tests_properties(
    RocjitsuBackendsShortLong
    PROPERTIES
        PASS_REGULAR_EXPRESSION
            "options:[ ]+async_helper_threads, cpu_dispatch_threads, cpu_thread_budget, exec_mode, gpus_per_node, num_threads, wait_checking"
)
add_test(
    NAME RocjitsuBackendsJson
    COMMAND
        ${CMAKE_COMMAND} "-DTEST_EXECUTABLE=$<TARGET_FILE:rocjitsu_bin>" -P
        ${CMAKE_CURRENT_SOURCE_DIR}/check_rocjitsu_backends_json.cmake
)
add_test(
    NAME RocjitsuBackendsRejectsUnknown
    COMMAND
        ${CMAKE_COMMAND} "-DTEST_EXECUTABLE=$<TARGET_FILE:rocjitsu_bin>"
        "-DTEST_ARGS=backends;--bogus"
        "-DTEST_REGEX=rocjitsu backends: unknown flag '--bogus'" -P
        ${_rj_cli_failure_script}
)

# --cpu-thread-budget has to reach the allocation plan through the config copy the
# launcher writes. gfx942_cdna3.json asks for 32, so a configured row of 1 can only
# come from the flag -- once per accepted spelling, since wrappers forwarding a
# single opaque token cannot split a flag from its value.
set(_rj_cdna3_config "${PROJECT_SOURCE_DIR}/configs/gfx942_cdna3.json")
add_test(
    NAME RocjitsuCpuThreadBudget
    COMMAND
        $<TARGET_FILE:rocjitsu_bin> --config ${_rj_cdna3_config}
        --cpu-thread-budget 1 --thread-budget-table
)
add_test(
    NAME RocjitsuCpuThreadBudgetAssigned
    COMMAND
        $<TARGET_FILE:rocjitsu_bin> --config ${_rj_cdna3_config}
        --cpu-thread-budget=1 --thread-budget-table
)
add_test(
    NAME RocjitsuCpuThreadBudgetConfigEquals
    COMMAND
        $<TARGET_FILE:rocjitsu_bin> --config=${_rj_cdna3_config}
        --cpu-thread-budget=1 --thread-budget-table
)
set_tests_properties(
    RocjitsuCpuThreadBudget
    RocjitsuCpuThreadBudgetAssigned
    RocjitsuCpuThreadBudgetConfigEquals
    PROPERTIES PASS_REGULAR_EXPRESSION "Configured \\| 1 \\| 1 \\| 0 \\| 1"
)

add_test(
    NAME RocjitsuCpuThreadBudgetRejectsNonNumeric
    COMMAND
        $<TARGET_FILE:rocjitsu_bin> --config ${_rj_cdna3_config}
        --cpu-thread-budget four --thread-budget-table
)
set_tests_properties(
    RocjitsuCpuThreadBudgetRejectsNonNumeric
    PROPERTIES
        PASS_REGULAR_EXPRESSION
            "--cpu-thread-budget: expected unsigned decimal integer"
)

add_test(
    NAME RocjitsuCpuThreadBudgetRejectsAttach
    COMMAND
        $<TARGET_FILE:rocjitsu_bin> --config ${_rj_cdna3_config} --attach
        default --cpu-thread-budget 1 -- true
)
set_tests_properties(
    RocjitsuCpuThreadBudgetRejectsAttach
    PROPERTIES
        PASS_REGULAR_EXPRESSION
            "--cpu-thread-budget cannot be combined with --attach"
)

set(_rj_process_grid_unset_visibility
    "ROCR_VISIBLE_DEVICES=unset:"
    "HIP_VISIBLE_DEVICES=unset:"
    "CUDA_VISIBLE_DEVICES=unset:"
)

if(ROCJITSU_ENABLE_INTERPOSER)
    add_test(
        NAME RocjitsuProcessGrid
        COMMAND
            ${CMAKE_COMMAND} "-DTEST_EXECUTABLE=$<TARGET_FILE:rocjitsu_bin>"
            "-DTEST_RUNTIME_DIR=${CMAKE_CURRENT_BINARY_DIR}/runtime/RocjitsuProcessGrid"
            "-DTEST_OUTPUT_DIR=${CMAKE_CURRENT_BINARY_DIR}/process-grid/RocjitsuProcessGrid"
            "-DPYTHON_EXECUTABLE=${Python3_EXECUTABLE}"
            "-DTEST_NPROC_FLAG=--nproc-per-node" -P ${_rj_process_grid_script}
    )
    add_test(
        NAME RocjitsuProcessGridUnderscoreAlias
        COMMAND
            ${CMAKE_COMMAND} "-DTEST_EXECUTABLE=$<TARGET_FILE:rocjitsu_bin>"
            "-DTEST_RUNTIME_DIR=${CMAKE_CURRENT_BINARY_DIR}/runtime/RocjitsuProcessGridUnderscoreAlias"
            "-DTEST_OUTPUT_DIR=${CMAKE_CURRENT_BINARY_DIR}/process-grid/RocjitsuProcessGridUnderscoreAlias"
            "-DPYTHON_EXECUTABLE=${Python3_EXECUTABLE}"
            "-DTEST_NPROC_FLAG=--nproc_per_node" -P ${_rj_process_grid_script}
    )
    add_test(
        NAME RocjitsuProcessGridTerminatesPeersOnFailure
        COMMAND
            ${CMAKE_COMMAND} "-DTEST_EXECUTABLE=$<TARGET_FILE:rocjitsu_bin>"
            "-DTEST_RUNTIME_DIR=${CMAKE_CURRENT_BINARY_DIR}/runtime/RocjitsuProcessGridTerminatesPeersOnFailure"
            "-DTEST_OUTPUT_DIR=${CMAKE_CURRENT_BINARY_DIR}/process-grid/RocjitsuProcessGridTerminatesPeersOnFailure"
            "-DPYTHON_EXECUTABLE=${Python3_EXECUTABLE}" -P
            ${_rj_process_grid_failure_script}
    )
    add_test(
        NAME RocjitsuProcessGridTerminatesRanksOnSignal
        COMMAND
            ${CMAKE_COMMAND} "-DTEST_EXECUTABLE=$<TARGET_FILE:rocjitsu_bin>"
            "-DTEST_RUNTIME_DIR=${CMAKE_CURRENT_BINARY_DIR}/runtime/RocjitsuProcessGridTerminatesRanksOnSignal"
            "-DTEST_OUTPUT_DIR=${CMAKE_CURRENT_BINARY_DIR}/process-grid/RocjitsuProcessGridTerminatesRanksOnSignal"
            "-DPYTHON_EXECUTABLE=${Python3_EXECUTABLE}" -P
            ${_rj_process_grid_signal_script}
    )
    add_test(
        NAME RocjitsuProcessGridRunsAsPidOne
        COMMAND
            ${CMAKE_COMMAND} "-DTEST_EXECUTABLE=$<TARGET_FILE:rocjitsu_bin>"
            "-DTEST_RUNTIME_DIR=${CMAKE_CURRENT_BINARY_DIR}/runtime/RocjitsuProcessGridRunsAsPidOne"
            -P ${_rj_process_grid_pid1_script}
    )
    set_tests_properties(
        RocjitsuProcessGridRunsAsPidOne
        PROPERTIES SKIP_REGULAR_EXPRESSION "ROCJITSU_PROCESS_GRID_PID1_SKIP"
    )
    set_tests_properties(
        RocjitsuProcessGrid
        RocjitsuProcessGridUnderscoreAlias
        RocjitsuProcessGridTerminatesPeersOnFailure
        RocjitsuProcessGridTerminatesRanksOnSignal
        RocjitsuProcessGridRunsAsPidOne
        PROPERTIES
            ENVIRONMENT_MODIFICATION "${_rj_process_grid_unset_visibility}"
    )
endif()
add_test(
    NAME RocjitsuNumNodesRejectsZero
    COMMAND
        ${CMAKE_COMMAND} "-DTEST_EXECUTABLE=$<TARGET_FILE:rocjitsu_bin>"
        "-DTEST_ARGS=--num-nodes;0;--;/usr/bin/true"
        "-DTEST_REGEX=--num-nodes requires a positive integer" -P
        ${_rj_cli_failure_script}
)
add_test(
    NAME RocjitsuNprocPerNodeRejectsNonNumeric
    COMMAND
        ${CMAKE_COMMAND} "-DTEST_EXECUTABLE=$<TARGET_FILE:rocjitsu_bin>"
        "-DTEST_ARGS=--nproc_per_node;two;--;/usr/bin/true"
        "-DTEST_REGEX=--nproc-per-node: expected unsigned decimal integer" -P
        ${_rj_cli_failure_script}
)
add_test(
    NAME RocjitsuProcessGridRejectsTooLarge
    COMMAND
        ${CMAKE_COMMAND} "-DTEST_EXECUTABLE=$<TARGET_FILE:rocjitsu_bin>"
        "-DTEST_ARGS=--num-nodes;4097;--nproc-per-node;1;--;/usr/bin/true"
        "-DTEST_REGEX=would launch 4097 processes; maximum is 4096" -P
        ${_rj_cli_failure_script}
)
add_test(
    NAME RocjitsuProcessGridRejectsInsufficientVisibleGpus
    COMMAND
        ${CMAKE_COMMAND} "-DTEST_EXECUTABLE=$<TARGET_FILE:rocjitsu_bin>"
        "-DTEST_ARGS=--profile;mi350x;--nproc-per-node;2;--;/usr/bin/true"
        "-DTEST_REGEX=process grid requires at least 2 visible GPUs" -P
        ${_rj_cli_failure_script}
)
add_test(
    NAME RocjitsuProcessGridRejectsHiddenVisibleGpus
    COMMAND
        ${CMAKE_COMMAND} "-DTEST_EXECUTABLE=$<TARGET_FILE:rocjitsu_bin>"
        "-DTEST_ARGS=--profile;mi350x;--gpus-per-node;2;--nproc-per-node;2;--env;HIP_VISIBLE_DEVICES=0;--;/usr/bin/true"
        "-DTEST_REGEX=selected config exposes 1 after ROCm visibility filtering"
        -P ${_rj_cli_failure_script}
)
set_tests_properties(
    RocjitsuProcessGridRejectsHiddenVisibleGpus
    PROPERTIES ENVIRONMENT_MODIFICATION "${_rj_process_grid_unset_visibility}"
)
add_test(
    NAME RocjitsuProcessGridRejectsAttach
    COMMAND
        ${CMAKE_COMMAND} "-DTEST_EXECUTABLE=$<TARGET_FILE:rocjitsu_bin>"
        "-DTEST_ARGS=--num-nodes;2;--attach;default;--;/usr/bin/true"
        "-DTEST_REGEX=process grid options require local in-process mode" -P
        ${_rj_cli_failure_script}
)
add_test(
    NAME RocjitsuProcessGridRejectsGdb
    COMMAND
        ${CMAKE_COMMAND} "-DTEST_EXECUTABLE=$<TARGET_FILE:rocjitsu_bin>"
        "-DTEST_ARGS=--nproc-per-node;1;--gdb;--;/usr/bin/true"
        "-DTEST_REGEX=process grid options cannot be combined with --gdb or --gdb-ex"
        -P ${_rj_cli_failure_script}
)
add_test(
    NAME RocjitsuProcessGridRejectsGdbEx
    COMMAND
        ${CMAKE_COMMAND} "-DTEST_EXECUTABLE=$<TARGET_FILE:rocjitsu_bin>"
        "-DTEST_ARGS=--nproc-per-node;1;--gdb-ex;run;--;/usr/bin/true"
        "-DTEST_REGEX=process grid options cannot be combined with --gdb or --gdb-ex"
        -P ${_rj_cli_failure_script}
)
add_test(
    NAME RocjitsuProcessGridRejectsEnvRank
    COMMAND
        ${CMAKE_COMMAND} "-DTEST_EXECUTABLE=$<TARGET_FILE:rocjitsu_bin>"
        "-DTEST_ARGS=--nproc-per-node;2;--env;RANK=caller;--;/usr/bin/true"
        "-DTEST_REGEX=process grid owns environment variable RANK" -P
        ${_rj_cli_failure_script}
)
add_test(
    NAME RocjitsuProcessGridRejectsFileSink
    COMMAND
        ${CMAKE_COMMAND} "-DTEST_EXECUTABLE=$<TARGET_FILE:rocjitsu_bin>"
        "-DTEST_ARGS=--config;${CMAKE_CURRENT_SOURCE_DIR}/fixtures/process_grid_file_sink_config.json;--nproc-per-node;2;--;/usr/bin/true"
        "-DTEST_REGEX=process grid does not support config file sinks" -P
        ${_rj_cli_failure_script}
)
if(ROCJITSU_ENABLE_INTERPOSER)
    add_test(
        NAME RocjitsuProcessGridSingleFileSinkSkipsGridGuard
        COMMAND
            $<TARGET_FILE:rocjitsu_bin> --config
            ${CMAKE_CURRENT_SOURCE_DIR}/fixtures/process_grid_file_sink_config.json
            --nproc-per-node 1 -- /usr/bin/true
    )
    set_tests_properties(
        RocjitsuProcessGridSingleFileSinkSkipsGridGuard
        PROPERTIES
            ENVIRONMENT_MODIFICATION "${_rj_process_grid_unset_visibility}"
    )
endif()
add_test(
    NAME RocjitsuProcessGridRejectsDbtSimulatorFileSink
    COMMAND
        ${CMAKE_COMMAND} "-DTEST_EXECUTABLE=$<TARGET_FILE:rocjitsu_bin>"
        "-DTEST_ARGS=--config;${CMAKE_CURRENT_SOURCE_DIR}/fixtures/process_grid_dbt_file_sink_guest.json;--num-nodes;2;--nproc-per-node;1;--;/usr/bin/true"
        "-DTEST_REGEX=process grid does not support config file sinks" -P
        ${_rj_cli_failure_script}
)
add_test(
    NAME RocjitsuProcessGridRejectsDbtMultiLocalRank
    COMMAND
        ${CMAKE_COMMAND} "-DTEST_EXECUTABLE=$<TARGET_FILE:rocjitsu_bin>"
        "-DTEST_ARGS=--config;${PROJECT_SOURCE_DIR}/configs/guest_gfx950_on_simulated_gfx942.json;--nproc-per-node;2;--;/usr/bin/true"
        "-DTEST_REGEX=dbt_guest process grids support only one rank per local group"
        -P ${_rj_cli_failure_script}
)
add_test(
    NAME RocjitsuProcessGridRejectsThreadBudgetTable
    COMMAND
        ${CMAKE_COMMAND} "-DTEST_EXECUTABLE=$<TARGET_FILE:rocjitsu_bin>"
        "-DTEST_ARGS=--num-nodes;2;--thread-budget-table"
        "-DTEST_REGEX=--thread-budget-table cannot be combined with launch-only options"
        -P ${_rj_cli_failure_script}
)

add_test(
    NAME RocjitsuOptionCpuThreadBudget
    COMMAND
        $<TARGET_FILE:rocjitsu_bin> --profile mi350x
        --option=cpu_thread_budget=1 --thread-budget-table
)
add_test(
    NAME RocjitsuOptionShortCpuThreadBudget
    COMMAND
        $<TARGET_FILE:rocjitsu_bin> --profile mi350x -ocpu_thread_budget=1
        --thread-budget-table
)
add_test(
    NAME RocjitsuOptionDedicatedCpuThreadBudgetWins
    COMMAND
        $<TARGET_FILE:rocjitsu_bin> --profile mi350x --cpu-thread-budget=1
        --option=cpu_thread_budget=32 --thread-budget-table
)
add_test(
    NAME RocjitsuOptionWaitChecking
    COMMAND
        $<TARGET_FILE:rocjitsu_bin> --profile mi350x --option wait_checking=off
        --thread-budget-table
)
add_test(
    NAME RocjitsuOptionDedicatedExecModeWinsBeforeGeneric
    COMMAND
        $<TARGET_FILE:rocjitsu_bin> --profile mi350x --exec-mode clocked
        --option exec_mode=functional --cpu-thread-budget 64
        --thread-budget-table
)
add_test(
    NAME RocjitsuOptionDedicatedExecModeWinsAfterGeneric
    COMMAND
        $<TARGET_FILE:rocjitsu_bin> --profile mi350x --option
        exec_mode=functional --exec-mode clocked --cpu-thread-budget 64
        --thread-budget-table
)
add_test(
    NAME RocjitsuOptionDedicatedGpusPerNodeWinsBeforeGeneric
    COMMAND
        $<TARGET_FILE:rocjitsu_bin> --profile mi350x --gpus-per-node 2 --option
        gpus_per_node=1 --cpu-thread-budget 64 --thread-budget-table
)
add_test(
    NAME RocjitsuOptionDedicatedGpusPerNodeWinsAfterGeneric
    COMMAND
        $<TARGET_FILE:rocjitsu_bin> --profile mi350x --option gpus_per_node=1
        --gpus-per-node 2 --cpu-thread-budget 64 --thread-budget-table
)
add_test(
    NAME RocjitsuOptionExecModeClocked
    COMMAND
        $<TARGET_FILE:rocjitsu_bin> --profile mi350x --option exec_mode=clocked
        --thread-budget-table
)
add_test(
    NAME RocjitsuOptionGpusPerNode
    COMMAND
        $<TARGET_FILE:rocjitsu_bin> --profile mi350x --option=gpus_per_node=2
        --cpu-thread-budget 96 --thread-budget-table
)
add_test(
    NAME RocjitsuOptionThreadFields
    COMMAND
        $<TARGET_FILE:rocjitsu_bin> --profile mi350x --option
        cpu_thread_budget=64 --option num_threads=2
        --option=cpu_dispatch_threads=3 -oasync_helper_threads=0
        --thread-budget-table
)
add_test(
    NAME RocjitsuOptionAsyncHelperThreadsReachLaunchConfig
    COMMAND
        ${CMAKE_COMMAND} -E env
        ROCJITSU_RUNTIME_DIR=${CMAKE_CURRENT_BINARY_DIR}/runtime/RocjitsuOptionAsyncHelperThreadsReachLaunchConfig
        $<TARGET_FILE:rocjitsu_bin> --profile mi350x -oasync_helper_threads=5 --
        /bin/sh -c
        [=[config="$(sed -n '1p' "$ROCJITSU_INVOCATION_DIR/config_path")" &&
grep -Eq '"async_helper_threads"[[:space:]]*:[[:space:]]*5' "$config"]=]
)
set_tests_properties(
    RocjitsuOptionCpuThreadBudget
    RocjitsuOptionShortCpuThreadBudget
    RocjitsuOptionDedicatedCpuThreadBudgetWins
    PROPERTIES PASS_REGULAR_EXPRESSION "Configured \\| 1 \\| 1 \\| 0 \\| 1"
)
set_tests_properties(
    RocjitsuOptionExecModeClocked
    PROPERTIES PASS_REGULAR_EXPRESSION "Configured \\| 8 \\| 1 \\| 0 \\| 8"
)
set_tests_properties(
    RocjitsuOptionDedicatedExecModeWinsBeforeGeneric
    RocjitsuOptionDedicatedExecModeWinsAfterGeneric
    PROPERTIES PASS_REGULAR_EXPRESSION "Configured \\| 8 \\| 1 \\| 0 \\| 8"
)
set_tests_properties(
    RocjitsuOptionGpusPerNode
    PROPERTIES PASS_REGULAR_EXPRESSION "Configured \\| 8 \\| 41,41 \\| 0 \\| 88"
)
set_tests_properties(
    RocjitsuOptionDedicatedGpusPerNodeWinsBeforeGeneric
    RocjitsuOptionDedicatedGpusPerNodeWinsAfterGeneric
    PROPERTIES PASS_REGULAR_EXPRESSION "Configured \\| 8 \\| 25,25 \\| 0 \\| 56"
)
set_tests_properties(
    RocjitsuOptionThreadFields
    PROPERTIES PASS_REGULAR_EXPRESSION "Configured \\| 2 \\| 3 \\| 0 \\| 4"
)
add_test(
    NAME RocjitsuOptionRejectsInvalid
    COMMAND
        ${CMAKE_COMMAND} "-DTEST_EXECUTABLE=$<TARGET_FILE:rocjitsu_bin>"
        "-DTEST_ARGS=--profile;mi350x;--option;NO_EQUALS;--thread-budget-table"
        "-DTEST_REGEX=--option expects KEY=VALUE" -P ${_rj_cli_failure_script}
)
add_test(
    NAME RocjitsuOptionRejectsUnknown
    COMMAND
        ${CMAKE_COMMAND} "-DTEST_EXECUTABLE=$<TARGET_FILE:rocjitsu_bin>"
        "-DTEST_ARGS=--profile;mi350x;--option;unknown=1;--thread-budget-table"
        "-DTEST_REGEX=unknown --option key 'unknown'" -P
        ${_rj_cli_failure_script}
)
add_test(
    NAME RocjitsuOptionRejectsInvalidWaitChecking
    COMMAND
        ${CMAKE_COMMAND} "-DTEST_EXECUTABLE=$<TARGET_FILE:rocjitsu_bin>"
        "-DTEST_ARGS=--profile;mi350x;--option;wait_checking=maybe;--thread-budget-table"
        "-DTEST_REGEX=--option wait_checking requires on, off, or all" -P
        ${_rj_cli_failure_script}
)
add_test(
    NAME RocjitsuLaunchRejectsJsonBeforeOptions
    COMMAND
        ${CMAKE_COMMAND} "-DTEST_EXECUTABLE=$<TARGET_FILE:rocjitsu_bin>"
        "-DTEST_ARGS=--json;--profile;mi350x;--thread-budget-table"
        "-DTEST_REGEX=unknown flag '--json'" -P ${_rj_cli_failure_script}
)
add_test(
    NAME RocjitsuLaunchRejectsJsonAfterOptions
    COMMAND
        ${CMAKE_COMMAND} "-DTEST_EXECUTABLE=$<TARGET_FILE:rocjitsu_bin>"
        "-DTEST_ARGS=--profile;mi350x;--json;--thread-budget-table"
        "-DTEST_REGEX=unknown flag '--json'" -P ${_rj_cli_failure_script}
)

add_test(
    NAME RocjitsuOptionRejectsInvalidExecMode
    COMMAND
        ${CMAKE_COMMAND} "-DTEST_EXECUTABLE=$<TARGET_FILE:rocjitsu_bin>"
        "-DTEST_ARGS=--profile;mi350x;--option;exec_mode=fast;--thread-budget-table"
        "-DTEST_REGEX=--option exec_mode requires functional or clocked" -P
        ${_rj_cli_failure_script}
)
add_test(
    NAME RocjitsuOptionRejectsInvalidGpusPerNode
    COMMAND
        ${CMAKE_COMMAND} "-DTEST_EXECUTABLE=$<TARGET_FILE:rocjitsu_bin>"
        "-DTEST_ARGS=--profile;mi350x;--option;gpus_per_node=0;--thread-budget-table"
        "-DTEST_REGEX=--option gpus_per_node requires a positive integer" -P
        ${_rj_cli_failure_script}
)
add_test(
    NAME RocjitsuOptionRejectsInvalidNumThreads
    COMMAND
        ${CMAKE_COMMAND} "-DTEST_EXECUTABLE=$<TARGET_FILE:rocjitsu_bin>"
        "-DTEST_ARGS=--profile;mi350x;--option;num_threads=two;--thread-budget-table"
        "-DTEST_REGEX=--option num_threads requires an unsigned integer" -P
        ${_rj_cli_failure_script}
)
add_test(
    NAME RocjitsuOptionRejectsInvalidAsyncHelperThreads
    COMMAND
        ${CMAKE_COMMAND} "-DTEST_EXECUTABLE=$<TARGET_FILE:rocjitsu_bin>"
        "-DTEST_ARGS=--profile;mi350x;--option;async_helper_threads=-2;--thread-budget-table"
        "-DTEST_REGEX=--option async_helper_threads requires -1 or a nonnegative integer up to 128"
        -P ${_rj_cli_failure_script}
)

add_test(
    NAME RocjitsuExecModeOverrideThreadBudget
    COMMAND
        $<TARGET_FILE:rocjitsu_bin> --profile mi350x --exec-mode clocked
        --cpu-thread-budget 8 --thread-budget-table
)
add_test(
    NAME RocjitsuGpusPerNodeOverrideThreadBudget
    COMMAND
        $<TARGET_FILE:rocjitsu_bin> --profile mi350x --gpus-per-node 2
        --cpu-thread-budget 48 --thread-budget-table
)
add_test(
    NAME RocjitsuPluginOverrideThreadBudget
    COMMAND
        $<TARGET_FILE:rocjitsu_bin> --profile mi350x --plugin race
        --thread-budget-table
)
set_tests_properties(
    RocjitsuExecModeOverrideThreadBudget
    PROPERTIES PASS_REGULAR_EXPRESSION "Configured \\| 8 \\| 1 \\| 0 \\| 8"
)
set_tests_properties(
    RocjitsuGpusPerNodeOverrideThreadBudget
    PROPERTIES PASS_REGULAR_EXPRESSION "Configured \\| 8 \\| 17,17 \\| 0 \\| 40"
)
set_tests_properties(
    RocjitsuPluginOverrideThreadBudget
    PROPERTIES PASS_REGULAR_EXPRESSION "Configured"
)
add_test(
    NAME RocjitsuExecModeRejectsInvalid
    COMMAND
        ${CMAKE_COMMAND} "-DTEST_EXECUTABLE=$<TARGET_FILE:rocjitsu_bin>"
        "-DTEST_ARGS=--profile;mi350x;--exec-mode;maybe;--thread-budget-table"
        "-DTEST_REGEX=--exec-mode requires functional or clocked" -P
        ${_rj_cli_failure_script}
)
add_test(
    NAME RocjitsuGpusPerNodeRejectsZero
    COMMAND
        ${CMAKE_COMMAND} "-DTEST_EXECUTABLE=$<TARGET_FILE:rocjitsu_bin>"
        "-DTEST_ARGS=--profile;mi350x;--gpus-per-node;0;--thread-budget-table"
        "-DTEST_REGEX=--gpus-per-node requires a positive integer" -P
        ${_rj_cli_failure_script}
)
add_test(
    NAME RocjitsuGpusPerNodeRejectsUnsupportedReplicaCount
    COMMAND
        ${CMAKE_COMMAND} "-DTEST_EXECUTABLE=$<TARGET_FILE:rocjitsu_bin>"
        "-DTEST_ARGS=--profile;mi350x;--gpus-per-node;129;--thread-budget-table"
        "-DTEST_REGEX=supports at most 128 GPU replicas" -P
        ${_rj_cli_failure_script}
)
add_test(
    NAME RocjitsuGpusPerNodeRejectsSystemMismatch
    COMMAND
        ${CMAKE_COMMAND} "-DTEST_EXECUTABLE=$<TARGET_FILE:rocjitsu_bin>"
        "-DTEST_ARGS=--config;${CMAKE_CURRENT_SOURCE_DIR}/fixtures/fabric_node_projection.json;--node;tray7;--gpus-per-node;1;--thread-budget-table"
        "-DTEST_REGEX=selected system node has 2 GPUs" -P
        ${_rj_cli_failure_script}
)
file(
    READ "${PROJECT_SOURCE_DIR}/configs/gfx950_mi350x.json"
    _rj_required_plugin_config
)
string(
    REGEX REPLACE
    "^\\{"
    "{\n  \"plugins\": {\"race\": {}},\n  \"required_plugins\": [\"race\"],"
    _rj_required_plugin_config
    "${_rj_required_plugin_config}"
)
set(_rj_required_plugin_config_path
    "${CMAKE_CURRENT_BINARY_DIR}/mi350x_required_race.json"
)
file(WRITE "${_rj_required_plugin_config_path}" "${_rj_required_plugin_config}")

add_test(
    NAME RocjitsuPluginRejectsInvalidName
    COMMAND
        ${CMAKE_COMMAND} "-DTEST_EXECUTABLE=$<TARGET_FILE:rocjitsu_bin>"
        "-DTEST_ARGS=--profile;mi350x;--plugin;../race;--thread-budget-table"
        "-DTEST_REGEX=invalid plugin name '../race'" -P
        ${_rj_cli_failure_script}
)
add_test(
    NAME RocjitsuPluginRejectsMultiGpuLocalLaunch
    COMMAND
        ${CMAKE_COMMAND} "-DTEST_EXECUTABLE=$<TARGET_FILE:rocjitsu_bin>"
        "-DTEST_ENVIRONMENT=ROCJITSU_RUNTIME_DIR=${CMAKE_CURRENT_BINARY_DIR}/runtime/RocjitsuPluginRejectsMultiGpuLocalLaunch"
        "-DTEST_ARGS=--profile;mi350x;--gpus-per-node;2;--plugin;race;--;/usr/bin/true"
        "-DTEST_REGEX=--plugin currently supports only one selected GPU; selected node has 2 GPUs"
        -P ${_rj_cli_failure_script}
)
add_test(
    NAME RocjitsuPluginRejectsMultiGpuDaemonLaunch
    COMMAND
        ${CMAKE_COMMAND} "-DTEST_EXECUTABLE=$<TARGET_FILE:rocjitsu_bin>"
        "-DTEST_ENVIRONMENT=ROCJITSU_RUNTIME_DIR=${CMAKE_CURRENT_BINARY_DIR}/runtime/RocjitsuPluginRejectsMultiGpuDaemonLaunch"
        "-DTEST_ARGS=--daemon;--profile;mi350x;--gpus-per-node;2;--plugin;race;--;/usr/bin/true"
        "-DTEST_REGEX=--plugin currently supports only one selected GPU; selected node has 2 GPUs"
        -P ${_rj_cli_failure_script}
)

add_test(
    NAME RocjitsuRequiredPluginRejectsMultiGpuLocalLaunch
    COMMAND
        ${CMAKE_COMMAND} "-DTEST_EXECUTABLE=$<TARGET_FILE:rocjitsu_bin>"
        "-DTEST_ENVIRONMENT=ROCJITSU_RUNTIME_DIR=${CMAKE_CURRENT_BINARY_DIR}/runtime/RocjitsuRequiredPluginRejectsMultiGpuLocalLaunch"
        "-DTEST_ARGS=--config;${_rj_required_plugin_config_path};--gpus-per-node;2;--;/usr/bin/true"
        "-DTEST_REGEX=execution plugins currently support only one selected GPU; selected node has 2 GPUs"
        -P ${_rj_cli_failure_script}
)
add_test(
    NAME RocjitsuRequiredPluginRejectsMultiGpuDaemonLaunch
    COMMAND
        ${CMAKE_COMMAND} "-DTEST_EXECUTABLE=$<TARGET_FILE:rocjitsu_bin>"
        "-DTEST_ENVIRONMENT=ROCJITSU_RUNTIME_DIR=${CMAKE_CURRENT_BINARY_DIR}/runtime/RocjitsuRequiredPluginRejectsMultiGpuDaemonLaunch"
        "-DTEST_ARGS=--daemon;--config;${_rj_required_plugin_config_path};--gpus-per-node;2;--;/usr/bin/true"
        "-DTEST_REGEX=execution plugins currently support only one selected GPU; selected node has 2 GPUs"
        -P ${_rj_cli_failure_script}
)

add_test(
    NAME RocjitsuPluginRejectsMultiGpuManifestLaunch
    COMMAND
        ${CMAKE_COMMAND} "-DTEST_EXECUTABLE=$<TARGET_FILE:rocjitsu_bin>"
        "-DTEST_ENVIRONMENT=ROCJITSU_RUNTIME_DIR=${CMAKE_CURRENT_BINARY_DIR}/runtime/RocjitsuPluginRejectsMultiGpuManifestLaunch"
        "-DTEST_ARGS=--config;${CMAKE_CURRENT_SOURCE_DIR}/fixtures/fabric_node_projection.json;--node;tray7;--plugin;race;--;/usr/bin/true"
        "-DTEST_REGEX=--plugin currently supports only one selected GPU; selected node has 2 GPUs"
        -P ${_rj_cli_failure_script}
)

if(ROCJITSU_ENABLE_INTERPOSER)
    add_test(
        NAME RocjitsuPluginAllowsSingleGpuManifestLaunch
        COMMAND
            ${CMAKE_COMMAND} -E env
            ROCJITSU_RUNTIME_DIR=${CMAKE_CURRENT_BINARY_DIR}/runtime/RocjitsuPluginAllowsSingleGpuManifestLaunch
            $<TARGET_FILE:rocjitsu_bin> --config
            ${CMAKE_CURRENT_SOURCE_DIR}/fixtures/fabric_node_projection.json
            --node tray0 --plugin race -- /usr/bin/true
    )
    add_test(
        NAME RocjitsuPluginRepeatedValuesReachLaunchConfig
        COMMAND
            ${CMAKE_COMMAND} -E env
            ROCJITSU_RUNTIME_DIR=${CMAKE_CURRENT_BINARY_DIR}/runtime/RocjitsuPluginRepeatedValuesReachLaunchConfig
            $<TARGET_FILE:rocjitsu_bin> --profile mi350x --plugin race --plugin
            instruction-mix -- /bin/sh -c
            [=[config="$(sed -n '1p' "$ROCJITSU_INVOCATION_DIR/config_path")" &&
grep -Fq '"race": {}' "$config" &&
grep -Fq '"instruction-mix": {}' "$config" &&
grep -Fq '"required_plugins": ["race", "instruction-mix"]' "$config"]=]
    )
endif()

add_test(
    NAME RocjitsuOptionNumThreadsRejectsAttach
    COMMAND
        ${CMAKE_COMMAND} "-DTEST_EXECUTABLE=$<TARGET_FILE:rocjitsu_bin>"
        "-DTEST_ARGS=--option;num_threads=2;--attach;default;--;/usr/bin/true"
        "-DTEST_REGEX=--option num_threads cannot be combined with --attach" -P
        ${_rj_cli_failure_script}
)
add_test(
    NAME RocjitsuOptionCpuDispatchThreadsRejectsAttach
    COMMAND
        ${CMAKE_COMMAND} "-DTEST_EXECUTABLE=$<TARGET_FILE:rocjitsu_bin>"
        "-DTEST_ARGS=--option;cpu_dispatch_threads=2;--attach;default;--;/usr/bin/true"
        "-DTEST_REGEX=--option cpu_dispatch_threads cannot be combined with --attach"
        -P ${_rj_cli_failure_script}
)
add_test(
    NAME RocjitsuOptionAsyncHelperThreadsRejectsAttach
    COMMAND
        ${CMAKE_COMMAND} "-DTEST_EXECUTABLE=$<TARGET_FILE:rocjitsu_bin>"
        "-DTEST_ARGS=--option;async_helper_threads=0;--attach;default;--;/usr/bin/true"
        "-DTEST_REGEX=--option async_helper_threads cannot be combined with --attach"
        -P ${_rj_cli_failure_script}
)

# Keep profile coverage after the complete CPU-budget group so each CLI feature's
# success and rejection cases stay together.
add_test(
    NAME RocjitsuProfileDefaultThreadBudget
    COMMAND
        $<TARGET_FILE:rocjitsu_bin> --cpu-thread-budget 32 --thread-budget-table
)
add_test(
    NAME RocjitsuProfileMi300xThreadBudget
    COMMAND
        $<TARGET_FILE:rocjitsu_bin> --profile=mi300x --cpu-thread-budget 32
        --thread-budget-table
)
add_test(
    NAME RocjitsuProfileCaseInsensitiveThreadBudget
    COMMAND
        $<TARGET_FILE:rocjitsu_bin> --profile=MI450X --cpu-thread-budget 48
        --thread-budget-table
)
set_tests_properties(
    RocjitsuProfileMi300xThreadBudget
    PROPERTIES PASS_REGULAR_EXPRESSION "Configured \\| 8 \\| 25 \\| 0 \\| 32"
)
set_tests_properties(
    RocjitsuProfileDefaultThreadBudget
    PROPERTIES PASS_REGULAR_EXPRESSION "Configured \\| 8 \\| 25 \\| 0 \\| 32"
)
set_tests_properties(
    RocjitsuProfileCaseInsensitiveThreadBudget
    PROPERTIES PASS_REGULAR_EXPRESSION "Configured \\| 8 \\| 41 \\| 0 \\| 48"
)

add_test(
    NAME RocjitsuProfileRejectsUnknown
    COMMAND
        ${CMAKE_COMMAND} "-DTEST_EXECUTABLE=$<TARGET_FILE:rocjitsu_bin>"
        "-DTEST_ARGS=--profile;no-such;--thread-budget-table"
        "-DTEST_REGEX=unknown profile 'no-such'" -P ${_rj_cli_failure_script}
)

add_test(
    NAME RocjitsuProfileRejectsConfigConflict
    COMMAND
        ${CMAKE_COMMAND} "-DTEST_EXECUTABLE=$<TARGET_FILE:rocjitsu_bin>"
        "-DTEST_ARGS=--config;${_rj_cdna3_config};--profile;mi350x;--thread-budget-table"
        "-DTEST_REGEX=--config and --profile cannot be combined" -P
        ${_rj_cli_failure_script}
)

add_test(
    NAME RocjitsuProfileRejectsAttach
    COMMAND
        ${CMAKE_COMMAND} "-DTEST_EXECUTABLE=$<TARGET_FILE:rocjitsu_bin>"
        "-DTEST_ARGS=--profile;mi300x;--attach;default;--;true"
        "-DTEST_REGEX=--profile cannot be combined with --attach" -P
        ${_rj_cli_failure_script}
)

add_test(
    NAME RocjitsuDaemonRejectsAttach
    COMMAND
        ${CMAKE_COMMAND} "-DTEST_EXECUTABLE=$<TARGET_FILE:rocjitsu_bin>"
        "-DTEST_ARGS=--daemon;--attach;default;--;true"
        "-DTEST_REGEX=--daemon cannot be combined with --attach" -P
        ${_rj_cli_failure_script}
)

add_test(
    NAME RocjitsuProfileRejectsMissingValue
    COMMAND
        ${CMAKE_COMMAND} "-DTEST_EXECUTABLE=$<TARGET_FILE:rocjitsu_bin>"
        "-DTEST_ARGS=--profile" "-DTEST_REGEX=--profile:? requires a value" -P
        ${_rj_cli_failure_script}
)

add_test(
    NAME RocjitsuProfileRejectsEmptyValue
    COMMAND
        ${CMAKE_COMMAND} "-DTEST_EXECUTABLE=$<TARGET_FILE:rocjitsu_bin>"
        "-DTEST_ARGS=--profile=;--thread-budget-table"
        "-DTEST_REGEX=--profile:? requires a value" -P ${_rj_cli_failure_script}
)

add_test(
    NAME RocjitsuConfigRejectsMissingValue
    COMMAND
        ${CMAKE_COMMAND} "-DTEST_EXECUTABLE=$<TARGET_FILE:rocjitsu_bin>"
        "-DTEST_ARGS=--config" "-DTEST_REGEX=--config:? requires a value" -P
        ${_rj_cli_failure_script}
)

add_test(
    NAME RocjitsuConfigRejectsEmptyValue
    COMMAND
        ${CMAKE_COMMAND} "-DTEST_EXECUTABLE=$<TARGET_FILE:rocjitsu_bin>"
        "-DTEST_ARGS=--config=;--thread-budget-table"
        "-DTEST_REGEX=--config:? requires a value" -P ${_rj_cli_failure_script}
)

if(ROCJITSU_ENABLE_INTERPOSER)
    add_test(
        NAME RocjitsuAttachWithoutConfigSkipsDefaultProfile
        COMMAND
            ${CMAKE_COMMAND} "-DTEST_EXECUTABLE=$<TARGET_FILE:rocjitsu_bin>"
            "-DTEST_ENVIRONMENT=ROCJITSU_RUNTIME_DIR=${CMAKE_CURRENT_BINARY_DIR}/attach-no-profile-runtime"
            "-DTEST_ARGS=--attach;default;--;true"
            "-DTEST_REGEX=no daemon socket" -P ${_rj_cli_failure_script}
    )
endif()

add_test(
    NAME RocjitsuAttachRejectsMissingTarget
    COMMAND
        ${CMAKE_COMMAND} "-DTEST_EXECUTABLE=$<TARGET_FILE:rocjitsu_bin>"
        "-DTEST_ARGS=--attach" "-DTEST_REGEX=--attach:? requires a value" -P
        ${_rj_cli_failure_script}
)

add_test(
    NAME RocjitsuProfileBuildTreeConfigLookup
    COMMAND
        ${CMAKE_COMMAND} "-DTEST_EXECUTABLE=$<TARGET_FILE:rocjitsu_bin>"
        "-DTEST_PREFIX=${CMAKE_CURRENT_BINARY_DIR}/build-tree-profile-layout"
        "-DTEST_CONFIG_SOURCE=${CMAKE_SOURCE_DIR}/configs/gfx950_mi350x.json" -P
        ${CMAKE_CURRENT_SOURCE_DIR}/profile_build_tree_config_test.cmake
)

if(NOT IS_ABSOLUTE "${CMAKE_INSTALL_DATADIR}")
    add_test(
        NAME RocjitsuProfileRelocatedInstall
        COMMAND
            ${CMAKE_COMMAND} "-DTEST_EXECUTABLE=$<TARGET_FILE:rocjitsu_bin>"
            "-DTEST_PREFIX=${CMAKE_CURRENT_BINARY_DIR}/relocated-profile-install"
            "-DTEST_CONFIG_SOURCE=${CMAKE_SOURCE_DIR}/configs/gfx950_mi350x.json"
            "-DTEST_CONFIG_RELDIR=${CMAKE_INSTALL_DATADIR}/rocjitsu/configs" -P
            ${CMAKE_CURRENT_SOURCE_DIR}/profile_relocated_install_test.cmake
    )
endif()

add_test(
    NAME RocjitsuLaunchEnvOverride
    COMMAND
        ${CMAKE_COMMAND} -E env
        ROCJITSU_RUNTIME_DIR=${CMAKE_CURRENT_BINARY_DIR}/runtime/RocjitsuLaunchEnvOverride
        $<TARGET_FILE:rocjitsu_bin> --profile mi350x --env RJ_CLI_ENV_TEST=ok --
        /usr/bin/env
)
set_tests_properties(
    RocjitsuLaunchEnvOverride
    PROPERTIES PASS_REGULAR_EXPRESSION "RJ_CLI_ENV_TEST=ok"
)
add_test(
    NAME RocjitsuLaunchEnvOverrideAssigned
    COMMAND
        ${CMAKE_COMMAND} -E env
        ROCJITSU_RUNTIME_DIR=${CMAKE_CURRENT_BINARY_DIR}/runtime/RocjitsuLaunchEnvOverrideAssigned
        $<TARGET_FILE:rocjitsu_bin> --profile mi350x
        --env=RJ_CLI_ENV_ASSIGNED_TEST=ok -- /usr/bin/env
)
set_tests_properties(
    RocjitsuLaunchEnvOverrideAssigned
    PROPERTIES PASS_REGULAR_EXPRESSION "RJ_CLI_ENV_ASSIGNED_TEST=ok"
)

set(_rj_cli_child_path_dir "${CMAKE_CURRENT_BINARY_DIR}/child-path")
set(_rj_cli_parent_path_dir "${CMAKE_CURRENT_BINARY_DIR}/parent-path")
file(MAKE_DIRECTORY "${_rj_cli_child_path_dir}" "${_rj_cli_parent_path_dir}")
file(
    WRITE "${_rj_cli_child_path_dir}/rj-path-target"
    [=[#!/bin/sh
echo RJ_CLI_CHILD_PATH_LOOKUP=ok
]=]
)
file(
    WRITE "${_rj_cli_parent_path_dir}/rj-path-target"
    [=[#!/bin/sh
echo RJ_CLI_PARENT_PATH_LOOKUP=bad
]=]
)
file(
    CHMOD
    "${_rj_cli_child_path_dir}/rj-path-target"
    "${_rj_cli_parent_path_dir}/rj-path-target"
    PERMISSIONS
        OWNER_READ
        OWNER_WRITE
        OWNER_EXECUTE
        GROUP_READ
        GROUP_EXECUTE
        WORLD_READ
        WORLD_EXECUTE
)
add_test(
    NAME RocjitsuLaunchEnvPathLookup
    COMMAND
        ${CMAKE_COMMAND} -E env "PATH=${_rj_cli_parent_path_dir}:$ENV{PATH}"
        ROCJITSU_RUNTIME_DIR=${CMAKE_CURRENT_BINARY_DIR}/runtime/RocjitsuLaunchEnvPathLookup
        $<TARGET_FILE:rocjitsu_bin> --profile mi350x --env
        "PATH=${_rj_cli_child_path_dir}:$ENV{PATH}" -- rj-path-target
)
set_tests_properties(
    RocjitsuLaunchEnvPathLookup
    PROPERTIES
        PASS_REGULAR_EXPRESSION "RJ_CLI_CHILD_PATH_LOOKUP=ok"
        FAIL_REGULAR_EXPRESSION "RJ_CLI_PARENT_PATH_LOOKUP=bad"
)
set(_rj_clear_tmpdir
    "${CMAKE_CURRENT_BINARY_DIR}/tmpdir/RocjitsuLaunchClearEnv"
)
file(MAKE_DIRECTORY "${_rj_clear_tmpdir}")
add_test(
    NAME RocjitsuLaunchClearEnv
    COMMAND
        ${CMAKE_COMMAND} -E env
        ROCJITSU_RUNTIME_DIR=${CMAKE_CURRENT_BINARY_DIR}/runtime/RocjitsuLaunchClearEnv
        TMPDIR=${_rj_clear_tmpdir} RJ_SHOULD_NOT_LEAK=bad
        $<TARGET_FILE:rocjitsu_bin> --profile mi350x --clear-env-vars --env
        RJ_CLI_ENV_TEST=ok --env RJ_EXPECTED_TMPDIR=${_rj_clear_tmpdir} --
        /bin/sh -c
        [=[test "$RJ_CLI_ENV_TEST" = ok &&
test "$TMPDIR" = "$RJ_EXPECTED_TMPDIR" &&
test -z "$RJ_SHOULD_NOT_LEAK"]=]
)

set(_rj_cli_workdir "${CMAKE_CURRENT_BINARY_DIR}/cli-workdir")
file(MAKE_DIRECTORY "${_rj_cli_workdir}")

add_test(
    NAME RocjitsuLaunchWorkdir
    COMMAND
        ${CMAKE_COMMAND} -E env
        ROCJITSU_RUNTIME_DIR=${CMAKE_CURRENT_BINARY_DIR}/runtime/RocjitsuLaunchWorkdir
        $<TARGET_FILE:rocjitsu_bin> --profile mi350x
        --workdir=${_rj_cli_workdir} -- /bin/pwd
)
set_tests_properties(
    RocjitsuLaunchWorkdir
    PROPERTIES PASS_REGULAR_EXPRESSION "${_rj_cli_workdir}"
)

add_test(
    NAME RocjitsuLaunchRelativeRuntimeWorkdir
    COMMAND
        ${CMAKE_COMMAND} -E chdir "${CMAKE_CURRENT_BINARY_DIR}" ${CMAKE_COMMAND}
        -E env ROCJITSU_RUNTIME_DIR=relative-runtime
        RJ_EXPECTED_WORKDIR=${_rj_cli_workdir} $<TARGET_FILE:rocjitsu_bin>
        --profile mi350x --workdir=${_rj_cli_workdir} -- /bin/sh -c
        [=[test -n "$ROCJITSU_INVOCATION_DIR" &&
test "${ROCJITSU_INVOCATION_DIR#/}" != "$ROCJITSU_INVOCATION_DIR" &&
test -f "$ROCJITSU_INVOCATION_DIR/config_path" &&
test "$(pwd)" = "$RJ_EXPECTED_WORKDIR"]=]
)

set(_rj_deep_daemon_cwd
    "${CMAKE_CURRENT_BINARY_DIR}/runtime/deep-runtime-root/aaaaaaaaaaaaaaaa/bbbbbbbbbbbbbbbb/cccccccccccccccc/dddddddddddddddd/eeeeeeeeeeeeeeee/ffffffffffffffff/gggggggggggggggg/hhhhhhhhhhhhhhhh"
)
file(MAKE_DIRECTORY "${_rj_deep_daemon_cwd}")
add_test(
    NAME RocjitsuLaunchDaemonRelativeRuntimeFromDeepCwd
    COMMAND
        ${CMAKE_COMMAND} -E chdir "${_rj_deep_daemon_cwd}" ${CMAKE_COMMAND} -E
        env ROCJITSU_RUNTIME_DIR=r $<TARGET_FILE:rocjitsu_bin> --profile mi350x
        --daemon -- /bin/true
)

set(_rj_runtime_symlink_target
    "${CMAKE_CURRENT_BINARY_DIR}/runtime-symlink-target"
)
set(_rj_runtime_symlink_link "${CMAKE_CURRENT_BINARY_DIR}/runtime-link")
file(MAKE_DIRECTORY "${_rj_runtime_symlink_target}")
file(REMOVE "${_rj_runtime_symlink_link}")
execute_process(
    COMMAND
        ${CMAKE_COMMAND} -E create_symlink "${_rj_runtime_symlink_target}"
        "${_rj_runtime_symlink_link}"
)
add_test(
    NAME RocjitsuLaunchRuntimePathPreservesSymlinkTraversal
    COMMAND
        ${CMAKE_COMMAND} -E chdir "${CMAKE_CURRENT_BINARY_DIR}" ${CMAKE_COMMAND}
        -E env ROCJITSU_RUNTIME_DIR=runtime-link/../runtime-symlink-preserved
        $<TARGET_FILE:rocjitsu_bin> --profile mi350x -- /bin/sh -c
        [=[test -n "$ROCJITSU_INVOCATION_DIR" &&
test "${ROCJITSU_INVOCATION_DIR#*runtime-link/../runtime-symlink-preserved/}" != "$ROCJITSU_INVOCATION_DIR" &&
test -f "$ROCJITSU_INVOCATION_DIR/config_path"]=]
)
set(_rj_fake_rocgdb_dir "${CMAKE_CURRENT_BINARY_DIR}/fake-rocgdb")
file(MAKE_DIRECTORY "${_rj_fake_rocgdb_dir}")
configure_file(
    "${CMAKE_CURRENT_SOURCE_DIR}/fixtures/fake_rocgdb.sh"
    "${_rj_fake_rocgdb_dir}/rocgdb"
    COPYONLY
)
file(
    CHMOD
    "${_rj_fake_rocgdb_dir}/rocgdb"
    PERMISSIONS
        OWNER_READ
        OWNER_WRITE
        OWNER_EXECUTE
        GROUP_READ
        GROUP_EXECUTE
        WORLD_READ
        WORLD_EXECUTE
)
find_program(_rj_setsid setsid)
string(MD5 _rj_gdb_runtime_hash "${CMAKE_CURRENT_BINARY_DIR}")
string(SUBSTRING "${_rj_gdb_runtime_hash}" 0 12 _rj_gdb_runtime_hash)
set(_rj_gdb_runtime_root "/tmp/rj-gdb-${_rj_gdb_runtime_hash}")
file(REMOVE_RECURSE "${_rj_gdb_runtime_root}")
add_test(
    NAME RocjitsuLaunchGdbWrapsCommand
    COMMAND
        ${CMAKE_COMMAND} -E env "PATH=${_rj_fake_rocgdb_dir}:$ENV{PATH}"
        ROCJITSU_RUNTIME_DIR=${_rj_gdb_runtime_root}/wrap
        $<TARGET_FILE:rocjitsu_bin> --profile mi350x --gdb -- /bin/true
)
set_tests_properties(
    RocjitsuLaunchGdbWrapsCommand
    PROPERTIES
        PASS_REGULAR_EXPRESSION "set breakpoint pending on.*--args.*/bin/true"
        FAIL_REGULAR_EXPRESSION "--batch"
)
add_test(
    NAME RocjitsuLaunchGdbExImpliesGdb
    COMMAND
        ${CMAKE_COMMAND} -E env "PATH=${_rj_fake_rocgdb_dir}:$ENV{PATH}"
        ROCJITSU_RUNTIME_DIR=${_rj_gdb_runtime_root}/ex
        $<TARGET_FILE:rocjitsu_bin> --profile mi350x --gdb-ex "break kernel" --
        /bin/echo hi
)
set_tests_properties(
    RocjitsuLaunchGdbExImpliesGdb
    PROPERTIES
        PASS_REGULAR_EXPRESSION
            "--batch.*set breakpoint pending on.*break kernel.*--args.*/bin/echo.*hi"
)
add_test(
    NAME RocjitsuLaunchGdbStartsDaemon
    COMMAND
        ${CMAKE_COMMAND} -E env "PATH=${_rj_fake_rocgdb_dir}:$ENV{PATH}"
        ROCJITSU_RUNTIME_DIR=${_rj_gdb_runtime_root}/daemon
        $<TARGET_FILE:rocjitsu_bin> --profile mi350x --gdb -- /bin/true
)
set_tests_properties(
    RocjitsuLaunchGdbStartsDaemon
    PROPERTIES
        PASS_REGULAR_EXPRESSION "RJ_CLI_DAEMON_PID=[1-9][0-9]*"
        FAIL_REGULAR_EXPRESSION "RJ_CLI_DAEMON_PID=missing"
)
add_test(
    NAME RocjitsuLaunchGdbDetachesDaemonProcessGroup
    COMMAND
        ${CMAKE_COMMAND} -E env "PATH=${_rj_fake_rocgdb_dir}:$ENV{PATH}"
        RJ_CHECK_DAEMON_PROCESS_GROUP=1
        ROCJITSU_RUNTIME_DIR=${_rj_gdb_runtime_root}/pgid
        $<TARGET_FILE:rocjitsu_bin> --profile mi350x --gdb -- /bin/true
)
set_tests_properties(
    RocjitsuLaunchGdbDetachesDaemonProcessGroup
    PROPERTIES
        PASS_REGULAR_EXPRESSION "RJ_CLI_DAEMON_PROCESS_GROUP=detached"
        FAIL_REGULAR_EXPRESSION
            "RJ_CLI_DAEMON_PROCESS_GROUP=(missing-daemon|missing-pgid|foreground)"
)

if(_rj_setsid)
    add_test(
        NAME RocjitsuLaunchGdbSigintKeepsDaemonSocket
        COMMAND
            ${CMAKE_COMMAND} -E env "PATH=${_rj_fake_rocgdb_dir}:$ENV{PATH}"
            RJ_CHECK_DAEMON_SIGINT=1
            ROCJITSU_RUNTIME_DIR=${_rj_gdb_runtime_root}/sigint ${_rj_setsid}
            $<TARGET_FILE:rocjitsu_bin> --profile mi350x --gdb -- /bin/true
    )
    set_tests_properties(
        RocjitsuLaunchGdbSigintKeepsDaemonSocket
        PROPERTIES
            PASS_REGULAR_EXPRESSION "RJ_CLI_DAEMON_SIGINT=survived"
            FAIL_REGULAR_EXPRESSION "RJ_CLI_DAEMON_SIGINT=stopped"
    )
endif()

set(_rj_bad_rocgdb_dir "${CMAKE_CURRENT_BINARY_DIR}/bad-rocgdb")
file(MAKE_DIRECTORY "${_rj_bad_rocgdb_dir}")
configure_file(
    "${CMAKE_CURRENT_SOURCE_DIR}/fixtures/bad_rocgdb.sh"
    "${_rj_bad_rocgdb_dir}/rocgdb"
    COPYONLY
)
file(
    CHMOD
    "${_rj_bad_rocgdb_dir}/rocgdb"
    PERMISSIONS
        OWNER_READ
        OWNER_WRITE
        OWNER_EXECUTE
        GROUP_READ
        GROUP_EXECUTE
        WORLD_READ
        WORLD_EXECUTE
)
add_test(
    NAME RocjitsuLaunchGdbUsesChildPath
    COMMAND
        ${CMAKE_COMMAND} -E env "PATH=${_rj_bad_rocgdb_dir}:$ENV{PATH}"
        ROCJITSU_RUNTIME_DIR=${_rj_gdb_runtime_root}/path
        $<TARGET_FILE:rocjitsu_bin> --profile mi350x --env
        "PATH=${_rj_fake_rocgdb_dir}:$ENV{PATH}" --gdb -- /bin/true
)
set_tests_properties(
    RocjitsuLaunchGdbUsesChildPath
    PROPERTIES
        PASS_REGULAR_EXPRESSION "set breakpoint pending on.*--args.*/bin/true"
        FAIL_REGULAR_EXPRESSION "RJ_PARENT_ROCGDB_PATH_LOOKUP=bad"
)

set(_rj_dbt_visibility_config
    "${CMAKE_CURRENT_SOURCE_DIR}/fixtures/dbt_visibility_guest.json"
)
file(
    READ "${PROJECT_SOURCE_DIR}/tests/fixtures/dbt_visibility_host.json"
    _rj_dbt_self_contained_host
)
# Keep the guest valid so only loading its external simulator can fail.
set(_rj_unversioned_dir "${CMAKE_CURRENT_BINARY_DIR}/unversioned_simulator")
file(MAKE_DIRECTORY "${_rj_unversioned_dir}")
file(READ "${_rj_dbt_visibility_config}" _rj_guest)
string(JSON _rj_guest SET "${_rj_guest}" dbt_guest host_gpu_id 38144)
string(JSON _rj_host REMOVE "${_rj_dbt_self_contained_host}" config_version)
file(WRITE "${_rj_unversioned_dir}/guest.json" "${_rj_guest}")
file(WRITE "${_rj_unversioned_dir}/dbt_visibility_host.json" "${_rj_host}")
add_test(
    NAME RocjitsuLaunchDbtRejectsUnversionedSimulator
    COMMAND
        ${CMAKE_COMMAND} "-DTEST_EXECUTABLE=$<TARGET_FILE:rocjitsu_bin>"
        "-DTEST_ARGS=--config;${_rj_unversioned_dir}/guest.json;--;/bin/true"
        "-DTEST_REGEX=missing required config_version" -P
        ${_rj_cli_failure_script}
)
string(
    REGEX REPLACE
    "^\\{"
    "{\n  \"dbt_guest\": {\n    \"enabled\": true,\n    \"guest_isa\": \"gfx950\",\n    \"host_isa\": \"gfx950\",\n    \"host_gpu_id\": 0,\n    \"execution_backend\": \"simulator\"\n  },"
    _rj_dbt_self_contained_config
    "${_rj_dbt_self_contained_host}"
)
set(_rj_dbt_self_contained_config_path
    "${CMAKE_CURRENT_BINARY_DIR}/dbt_self_contained_2gpu.json"
)
file(
    WRITE "${_rj_dbt_self_contained_config_path}"
    "${_rj_dbt_self_contained_config}"
)
set(_rj_dbt_inline_vm_simulator_config
    "${CMAKE_CURRENT_SOURCE_DIR}/fixtures/dbt_inline_vm_simulator_guest.json"
)
add_test(
    NAME RocjitsuLaunchDbtVisibilityOverride
    COMMAND
        ${CMAKE_COMMAND} -E env
        ROCJITSU_RUNTIME_DIR=${CMAKE_CURRENT_BINARY_DIR}/runtime/RocjitsuLaunchDbtVisibilityOverride
        $<TARGET_FILE:rocjitsu_bin> --config ${_rj_dbt_visibility_config} --env
        HIP_VISIBLE_DEVICES=1 -- /bin/sh -c
        [=[test "$(sed -n '2p' "$ROCJITSU_INVOCATION_DIR/config_path")" = 38145 &&
test "$HIP_VISIBLE_DEVICES" = 1]=]
)
add_test(
    NAME RocjitsuLaunchDbtGdbRejectsImplicitDaemon
    COMMAND
        ${CMAKE_COMMAND} "-DTEST_EXECUTABLE=$<TARGET_FILE:rocjitsu_bin>"
        "-DTEST_ARGS=--config;${_rj_dbt_visibility_config};--gdb;--;/bin/true"
        "-DTEST_REGEX=--gdb requires daemon mode, which dbt_guest does not support yet"
        -P ${_rj_cli_failure_script}
)
add_test(
    NAME RocjitsuLaunchDbtGdbExRejectsImplicitDaemon
    COMMAND
        ${CMAKE_COMMAND} "-DTEST_EXECUTABLE=$<TARGET_FILE:rocjitsu_bin>"
        "-DTEST_ARGS=--config;${_rj_dbt_visibility_config};--gdb-ex;run;--;/bin/true"
        "-DTEST_REGEX=--gdb requires daemon mode, which dbt_guest does not support yet"
        -P ${_rj_cli_failure_script}
)

add_test(
    NAME RocjitsuDbtSimulatorConfigRejectsExecMode
    COMMAND
        ${CMAKE_COMMAND} "-DTEST_EXECUTABLE=$<TARGET_FILE:rocjitsu_bin>"
        "-DTEST_ARGS=--config;${_rj_dbt_visibility_config};--exec-mode;clocked;--;/usr/bin/true"
        "-DTEST_REGEX=--exec-mode cannot be combined with a dbt_guest simulator_config"
        -P ${_rj_cli_failure_script}
)
add_test(
    NAME RocjitsuDbtSimulatorConfigRejectsGpusPerNode
    COMMAND
        ${CMAKE_COMMAND} "-DTEST_EXECUTABLE=$<TARGET_FILE:rocjitsu_bin>"
        "-DTEST_ARGS=--config;${_rj_dbt_visibility_config};--gpus-per-node;2;--;/usr/bin/true"
        "-DTEST_REGEX=--gpus-per-node cannot be combined with a dbt_guest simulator_config"
        -P ${_rj_cli_failure_script}
)
add_test(
    NAME RocjitsuDbtSimulatorConfigRejectsPlugin
    COMMAND
        ${CMAKE_COMMAND} "-DTEST_EXECUTABLE=$<TARGET_FILE:rocjitsu_bin>"
        "-DTEST_ARGS=--config;${_rj_dbt_visibility_config};--plugin;race;--;/usr/bin/true"
        "-DTEST_REGEX=--plugin cannot be combined with a dbt_guest simulator_config"
        -P ${_rj_cli_failure_script}
)
add_test(
    NAME RocjitsuDbtSelfContainedRejectsMultiGpuPlugin
    COMMAND
        ${CMAKE_COMMAND} "-DTEST_EXECUTABLE=$<TARGET_FILE:rocjitsu_bin>"
        "-DTEST_ENVIRONMENT=ROCJITSU_RUNTIME_DIR=${CMAKE_CURRENT_BINARY_DIR}/runtime/RocjitsuDbtSelfContainedRejectsMultiGpuPlugin"
        "-DTEST_ARGS=--config;${_rj_dbt_self_contained_config_path};--plugin;race;--;/usr/bin/true"
        "-DTEST_REGEX=--plugin currently supports only one selected GPU; selected node has 2 GPUs"
        -P ${_rj_cli_failure_script}
)
set(_rj_dbt_hardware_config
    "${PROJECT_SOURCE_DIR}/configs/guest_gfx950_on_gfx1201.json"
)
add_test(
    NAME RocjitsuDbtHardwareRejectsExecMode
    COMMAND
        ${CMAKE_COMMAND} "-DTEST_EXECUTABLE=$<TARGET_FILE:rocjitsu_bin>"
        "-DTEST_ARGS=--config;${_rj_dbt_hardware_config};--exec-mode;clocked;--;/usr/bin/true"
        "-DTEST_REGEX=--exec-mode cannot be combined with hardware-backed dbt_guest"
        -P ${_rj_cli_failure_script}
)
add_test(
    NAME RocjitsuDbtHardwareRejectsGpusPerNode
    COMMAND
        ${CMAKE_COMMAND} "-DTEST_EXECUTABLE=$<TARGET_FILE:rocjitsu_bin>"
        "-DTEST_ARGS=--config;${_rj_dbt_hardware_config};--gpus-per-node;2;--;/usr/bin/true"
        "-DTEST_REGEX=--gpus-per-node cannot be combined with hardware-backed dbt_guest"
        -P ${_rj_cli_failure_script}
)
add_test(
    NAME RocjitsuDbtHardwareRejectsPlugin
    COMMAND
        ${CMAKE_COMMAND} "-DTEST_EXECUTABLE=$<TARGET_FILE:rocjitsu_bin>"
        "-DTEST_ARGS=--config;${_rj_dbt_hardware_config};--plugin;missing;--;/usr/bin/true"
        "-DTEST_REGEX=--plugin cannot be combined with hardware-backed dbt_guest"
        -P ${_rj_cli_failure_script}
)

add_test(
    NAME RocjitsuVfioRejectsPlugin
    COMMAND
        ${CMAKE_COMMAND} "-DTEST_EXECUTABLE=$<TARGET_FILE:rocjitsu_bin>"
        "-DTEST_ARGS=--profile;mi350x;--plugin;race;--vfio-socket;/tmp/rocjitsu-vfio.sock"
        "-DTEST_REGEX=--plugin cannot be combined with --vfio-socket" -P
        ${_rj_cli_failure_script}
)
add_test(
    NAME RocjitsuDbtHardwareRejectsNumThreads
    COMMAND
        ${CMAKE_COMMAND} "-DTEST_EXECUTABLE=$<TARGET_FILE:rocjitsu_bin>"
        "-DTEST_ARGS=--config;${_rj_dbt_hardware_config};--option;num_threads=2;--;/usr/bin/true"
        "-DTEST_REGEX=--option num_threads cannot be combined with hardware-backed dbt_guest"
        -P ${_rj_cli_failure_script}
)
add_test(
    NAME RocjitsuDbtHardwareRejectsCpuDispatchThreads
    COMMAND
        ${CMAKE_COMMAND} "-DTEST_EXECUTABLE=$<TARGET_FILE:rocjitsu_bin>"
        "-DTEST_ARGS=--config;${_rj_dbt_hardware_config};--option;cpu_dispatch_threads=2;--;/usr/bin/true"
        "-DTEST_REGEX=--option cpu_dispatch_threads cannot be combined with hardware-backed dbt_guest"
        -P ${_rj_cli_failure_script}
)
add_test(
    NAME RocjitsuDbtHardwareRejectsAsyncHelperThreads
    COMMAND
        ${CMAKE_COMMAND} "-DTEST_EXECUTABLE=$<TARGET_FILE:rocjitsu_bin>"
        "-DTEST_ARGS=--config;${_rj_dbt_hardware_config};--option;async_helper_threads=0;--;/usr/bin/true"
        "-DTEST_REGEX=--option async_helper_threads cannot be combined with hardware-backed dbt_guest"
        -P ${_rj_cli_failure_script}
)

add_test(
    NAME RocjitsuOptionNumThreadsRejectsDbtSimulatorConfig
    COMMAND
        ${CMAKE_COMMAND} "-DTEST_EXECUTABLE=$<TARGET_FILE:rocjitsu_bin>"
        "-DTEST_ARGS=--config;${_rj_dbt_visibility_config};--option;num_threads=2;--;/usr/bin/true"
        "-DTEST_REGEX=--option num_threads cannot be combined with a dbt_guest simulator_config; set num_threads in .* instead"
        -P ${_rj_cli_failure_script}
)
add_test(
    NAME RocjitsuThreadBudgetTableRejectsDbtSimulatorConfigOverride
    COMMAND
        ${CMAKE_COMMAND} "-DTEST_EXECUTABLE=$<TARGET_FILE:rocjitsu_bin>"
        "-DTEST_ARGS=--config;${_rj_dbt_inline_vm_simulator_config};--option;num_threads=2;--thread-budget-table"
        "-DTEST_REGEX=--option num_threads cannot be combined with a dbt_guest simulator_config; set num_threads in .* instead"
        -P ${_rj_cli_failure_script}
)
add_test(
    NAME RocjitsuOptionCpuDispatchThreadsRejectsDbtSimulatorConfig
    COMMAND
        ${CMAKE_COMMAND} "-DTEST_EXECUTABLE=$<TARGET_FILE:rocjitsu_bin>"
        "-DTEST_ARGS=--config;${_rj_dbt_visibility_config};--option;cpu_dispatch_threads=2;--;/usr/bin/true"
        "-DTEST_REGEX=--option cpu_dispatch_threads cannot be combined with a dbt_guest simulator_config; set cpu_dispatch_threads in .* instead"
        -P ${_rj_cli_failure_script}
)
add_test(
    NAME RocjitsuOptionAsyncHelperThreadsRejectsDbtSimulatorConfig
    COMMAND
        ${CMAKE_COMMAND} "-DTEST_EXECUTABLE=$<TARGET_FILE:rocjitsu_bin>"
        "-DTEST_ARGS=--config;${_rj_dbt_visibility_config};--option;async_helper_threads=0;--;/usr/bin/true"
        "-DTEST_REGEX=--option async_helper_threads cannot be combined with a dbt_guest simulator_config; set async_helper_threads in .* instead"
        -P ${_rj_cli_failure_script}
)

add_test(
    NAME RocjitsuLaunchEnvRejectsInvalid
    COMMAND
        ${CMAKE_COMMAND} "-DTEST_EXECUTABLE=$<TARGET_FILE:rocjitsu_bin>"
        "-DTEST_ARGS=--profile;mi350x;--env;NO_EQUALS;--;/usr/bin/true"
        "-DTEST_REGEX=--env expects KEY=VALUE" -P ${_rj_cli_failure_script}
)
add_test(
    NAME RocjitsuLaunchWorkdirRejectsMissing
    COMMAND
        ${CMAKE_COMMAND} "-DTEST_EXECUTABLE=$<TARGET_FILE:rocjitsu_bin>"
        "-DTEST_ARGS=--profile;mi350x;--workdir;${CMAKE_CURRENT_BINARY_DIR}/missing-workdir;--;/usr/bin/true"
        "-DTEST_REGEX=--workdir .*directory does not exist" -P
        ${_rj_cli_failure_script}
)

add_executable(rj_decode_fuzz_test fuzz/decode/decode_fuzz_test.cpp)
target_link_libraries(
    rj_decode_fuzz_test
    PRIVATE
        rj_decode_fuzz_core
        rocjitsu_amdgpu_isa_model_registry
        GTest::gtest_main
)
rj_configure_target(rj_decode_fuzz_test PRIVATE_INCLUDES WARNINGS)
add_dependencies(rj_decode_fuzz_test rj_decode_fuzz)
rj_add_gtest_tests(rj_decode_fuzz_test)

add_executable(
    rj_code_object_fuzz_test
    fuzz/code_object/code_object_fuzz_test.cpp
)
target_link_libraries(
    rj_code_object_fuzz_test
    PRIVATE
        rj_code_object_fuzz_core
        rocjitsu_amdgpu_isa_model_registry
        GTest::gtest_main
)
target_include_directories(
    rj_code_object_fuzz_test
    PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}
)
rj_configure_target(rj_code_object_fuzz_test PRIVATE_INCLUDES WARNINGS)
add_dependencies(rj_code_object_fuzz_test rj_code_object_fuzz)
rj_add_gtest_tests(rj_code_object_fuzz_test)

# Keep reusable statistics tests independent of rocjitsu headers and libraries.
add_executable(
    util_statistics_tests
    util_statistics_test.cpp
    util_statistics_session_test.cpp
)
target_link_libraries(util_statistics_tests PRIVATE util GTest::gtest_main)
rj_configure_target(util_statistics_tests WARNINGS)
rj_add_gtest_tests(util_statistics_tests)

find_package(Python3 REQUIRED COMPONENTS Interpreter)
add_test(
    NAME StatisticsConverterTest
    COMMAND
        ${Python3_EXECUTABLE} -B
        ${PROJECT_SOURCE_DIR}/tests/stats/test_stats_converter.py -v
)
add_executable(
    rocjitsu_export_statistics_fixture
    stats/export_statistics_fixture.cpp
)
target_link_libraries(
    rocjitsu_export_statistics_fixture
    PRIVATE rocjitsu_statistics
)
rj_configure_target(rocjitsu_export_statistics_fixture PRIVATE_INCLUDES WARNINGS)
add_test(
    NAME NativeStatisticsConverterTest
    COMMAND
        ${Python3_EXECUTABLE} -B
        ${CMAKE_CURRENT_SOURCE_DIR}/stats/test_native_stats_converter.py
        --fixture $<TARGET_FILE:rocjitsu_export_statistics_fixture> --converter
        ${PROJECT_SOURCE_DIR}/scripts/rocjitsu-stats.py -v
)
add_test(
    NAME CodeObjectFuzzCliTest
    COMMAND
        ${CMAKE_COMMAND} -DFUZZ_EXECUTABLE=$<TARGET_FILE:rj_code_object_fuzz>
        -DPYTHON_EXECUTABLE=${Python3_EXECUTABLE}
        -DWORK_DIRECTORY=${CMAKE_CURRENT_BINARY_DIR}/code-object-fuzz-cli -P
        ${CMAKE_CURRENT_SOURCE_DIR}/fuzz/code_object/test_code_object_fuzz_cli.cmake
)

add_executable(rj_execution_fuzz_test fuzz/execution/execution_fuzz_test.cpp)
target_link_libraries(
    rj_execution_fuzz_test
    PRIVATE rj_execution_fuzz_core rocjitsu_isa_registry GTest::gtest_main
)
rj_configure_target(rj_execution_fuzz_test PRIVATE_INCLUDES WARNINGS)
add_dependencies(rj_execution_fuzz_test rj_execution_fuzz)
rj_add_gtest_tests(rj_execution_fuzz_test)

add_executable(
    rj_concurrent_dispatch_fuzz_test
    fuzz/concurrent_dispatch/concurrent_dispatch_fuzz_test.cpp
)
target_link_libraries(
    rj_concurrent_dispatch_fuzz_test
    PRIVATE
        rj_concurrent_dispatch_fuzz_core
        rocjitsu_isa_registry
        GTest::gtest_main
)
rj_configure_target(rj_concurrent_dispatch_fuzz_test PRIVATE_INCLUDES WARNINGS)
# Link the CLI against a deterministic failing harness to test error handling
# without adding fault injection to the production executable.
add_executable(
    rj_concurrent_dispatch_fuzz_oracle_fixture
    ../fuzz/concurrent_dispatch/concurrent_dispatch_fuzz_main.cpp
    fuzz/concurrent_dispatch/concurrent_dispatch_fuzz_oracle_fixture.cpp
)
target_include_directories(
    rj_concurrent_dispatch_fuzz_oracle_fixture
    PRIVATE ../fuzz/concurrent_dispatch
)
target_link_libraries(rj_concurrent_dispatch_fuzz_oracle_fixture PRIVATE util)
rj_configure_target(rj_concurrent_dispatch_fuzz_oracle_fixture WARNINGS)
add_dependencies(
    rj_concurrent_dispatch_fuzz_test
    rj_concurrent_dispatch_fuzz
    rj_concurrent_dispatch_fuzz_oracle_fixture
)
rj_add_gtest_tests(rj_concurrent_dispatch_fuzz_test)
add_test(
    NAME ConcurrentDispatchFuzzCliTest
    COMMAND
        ${CMAKE_COMMAND}
        -DFUZZ_EXECUTABLE=$<TARGET_FILE:rj_concurrent_dispatch_fuzz>
        -DORACLE_FAILURE_EXECUTABLE=$<TARGET_FILE:rj_concurrent_dispatch_fuzz_oracle_fixture>
        -DWORK_DIRECTORY=${CMAKE_CURRENT_BINARY_DIR}/concurrent-dispatch-fuzz-cli
        -P
        ${CMAKE_CURRENT_SOURCE_DIR}/fuzz/concurrent_dispatch/test_concurrent_dispatch_fuzz_cli.cmake
)
set_tests_properties(ConcurrentDispatchFuzzCliTest PROPERTIES TIMEOUT 120)

add_executable(
    rj_multiplexer_fuzz_test
    fuzz/multiplexer/multiplexer_fuzz_test.cpp
)
target_link_libraries(
    rj_multiplexer_fuzz_test
    PRIVATE rj_multiplexer_fuzz_core rocjitsu_isa_registry GTest::gtest_main
)
rj_configure_target(rj_multiplexer_fuzz_test PRIVATE_INCLUDES WARNINGS)
add_dependencies(rj_multiplexer_fuzz_test rj_fuzz)
rj_add_gtest_tests(rj_multiplexer_fuzz_test)
add_test(
    NAME MultiplexerFuzzCliTest
    COMMAND
        ${CMAKE_COMMAND} -DFUZZ_EXECUTABLE=$<TARGET_FILE:rj_fuzz>
        -DWORK_DIRECTORY=${CMAKE_CURRENT_BINARY_DIR}/multiplexer-fuzz-cli -P
        ${CMAKE_CURRENT_SOURCE_DIR}/fuzz/multiplexer/test_multiplexer_fuzz_cli.cmake
)

find_package(Python3 REQUIRED COMPONENTS Interpreter)
if(
    CMAKE_SYSTEM_NAME STREQUAL "Linux"
    AND NOT CMAKE_CROSSCOMPILING
    AND CMAKE_GENERATOR MATCHES "^Ninja"
)
    add_test(
        NAME cmake.build_path_cache
        COMMAND
            ${Python3_EXECUTABLE}
            ${CMAKE_CURRENT_SOURCE_DIR}/check_build_path_cache.py
            ${CMAKE_COMMAND} ${CMAKE_CXX_COMPILER} "${CMAKE_CXX_COMPILER_ARG1}"
            ${CMAKE_MAKE_PROGRAM}
    )
    set_tests_properties(cmake.build_path_cache PROPERTIES SKIP_RETURN_CODE 77)
endif()
if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
    # Let source-tree tests find the built launcher when Python has no installed runtime.
    add_test(
        NAME PythonApiTest
        COMMAND
            ${Python3_EXECUTABLE} -B
            ${PROJECT_SOURCE_DIR}/python/tests/run_build_tree.py
    )
    set_tests_properties(
        PythonApiTest
        PROPERTIES
            ENVIRONMENT_MODIFICATION
                "PYTHONPATH=unset:;PATH=path_list_prepend:$<TARGET_FILE_DIR:rocjitsu_bin>"
            SKIP_RETURN_CODE 77
            TIMEOUT 120
    )
endif()
add_test(
    NAME RocjitsuWaitCheckingCliTest
    COMMAND
        ${CMAKE_COMMAND} -E env RJ_ROCJITSU=$<TARGET_FILE:rocjitsu_bin>
        RJ_SIM_CONFIG=${PROJECT_SOURCE_DIR}/configs/gfx1250_mi455x.json
        RJ_TEST_VFIO=$<BOOL:${ROCJITSU_ENABLE_VFIO}>
        RJ_DBT_CONFIG=${PROJECT_SOURCE_DIR}/configs/guest_gfx950_on_simulated_gfx942.json
        ${Python3_EXECUTABLE} -B
        ${CMAKE_CURRENT_SOURCE_DIR}/tools/test_wait_checking_cli.py -v
)
set_tests_properties(RocjitsuWaitCheckingCliTest PROPERTIES TIMEOUT 120)
if(NOT ROCJITSU_ENABLE_INTERPOSER)
    set_tests_properties(RocjitsuWaitCheckingCliTest PROPERTIES DISABLED TRUE)
    add_test(
        NAME RocjitsuInterposerDisabled
        COMMAND
            ${CMAKE_COMMAND} -DROCJITSU=$<TARGET_FILE:rocjitsu_bin>
            -DCONFIG=${CMAKE_CURRENT_SOURCE_DIR}/race-detector/race_test_config.json
            -P ${CMAKE_CURRENT_SOURCE_DIR}/check_interposer_disabled.cmake
    )
endif()
if(ROCJITSU_ENABLE_INTERPOSER)
    add_test(
        NAME RocjitsuAttachTargetCliTest
        COMMAND
            ${CMAKE_COMMAND} -E env RJ_ROCJITSU=$<TARGET_FILE:rocjitsu_bin>
            ${Python3_EXECUTABLE} -B
            ${CMAKE_CURRENT_SOURCE_DIR}/tools/test_attach_target_cli.py -v
    )
    set_tests_properties(RocjitsuAttachTargetCliTest PROPERTIES TIMEOUT 120)
endif()
add_test(
    NAME DecodeDifferentialUnitTest
    COMMAND
        ${Python3_EXECUTABLE}
        ${CMAKE_CURRENT_SOURCE_DIR}/fuzz/decode/test_decode_differential.py -v
)
add_test(
    NAME DecodeSeedExtractorUnitTest
    COMMAND
        ${Python3_EXECUTABLE}
        ${CMAKE_CURRENT_SOURCE_DIR}/fuzz/decode/test_prepare_decode_seeds.py -v
)
add_test(
    NAME DecodeFuzzCliTest
    COMMAND
        ${CMAKE_COMMAND} -E env RJ_DECODE_FUZZ=$<TARGET_FILE:rj_decode_fuzz>
        ${Python3_EXECUTABLE}
        ${CMAKE_CURRENT_SOURCE_DIR}/fuzz/decode/test_decode_cli.py -v
)
add_test(
    NAME ExecutionCampaignUnitTest
    COMMAND
        ${Python3_EXECUTABLE}
        ${CMAKE_CURRENT_SOURCE_DIR}/fuzz/execution/test_execution_campaign.py -v
)
add_test(
    NAME ExecutionFuzzCliTest
    COMMAND
        ${CMAKE_COMMAND} -E env
        RJ_EXECUTION_FUZZ=$<TARGET_FILE:rj_execution_fuzz> ${Python3_EXECUTABLE}
        ${CMAKE_CURRENT_SOURCE_DIR}/fuzz/execution/test_execution_cli.py -v
)
set_tests_properties(ExecutionFuzzCliTest PROPERTIES TIMEOUT 120)
add_test(
    NAME PretranslateScriptUnitTest
    COMMAND
        ${Python3_EXECUTABLE}
        ${CMAKE_CURRENT_SOURCE_DIR}/tools/test_pretranslate.py -v
)
if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
    add_test(
        NAME BenchmarkRunnerCpuPolicyUnitTest
        COMMAND
            ${Python3_EXECUTABLE} -B
            ${CMAKE_CURRENT_SOURCE_DIR}/scripts/test_cpu_policy.py -v
    )
    add_test(
        NAME CorpusRunnerUnitTest
        COMMAND
            ${Python3_EXECUTABLE} -B
            ${CMAKE_CURRENT_SOURCE_DIR}/corpus/test-run-corpus-tests.py -v
    )
    add_test(
        NAME VfioUserBenchUnitTest
        COMMAND
            ${Python3_EXECUTABLE} -B
            ${CMAKE_CURRENT_SOURCE_DIR}/scripts/test_bench_vfio_user.py -v
    )
    # Its deadline tests fail by hanging.
    set_tests_properties(VfioUserBenchUnitTest PROPERTIES TIMEOUT 300)
endif()

add_test(
    NAME RocjitsuVfioCapabilityCheck
    COMMAND $<TARGET_FILE:rocjitsu_bin> --check-vfio-user
)
if(NOT ROCJITSU_ENABLE_VFIO)
    set_tests_properties(RocjitsuVfioCapabilityCheck PROPERTIES WILL_FAIL TRUE)
endif()

if(ROCJITSU_ENABLE_VFIO)
    # Drive the built server end to end with scripts/bench-vfio-user.py, which
    # brings the device up as a guest driver would and checks every work item
    # of its benchmark kernels. The script compiles those kernels from OpenCL
    # C when it runs, so the test exists only when the clang of the selected
    # ROCM_PATH builds them for gfx1250. A missing or older toolchain disables
    # the test; it never fails the configuration. That skip is a convenience
    # for local builds: CI requires the test by name in the lanes that enable
    # VFIO, so there a kernel that stops building fails the lane.
    rj_find_rocm_program(RJ_VFIO_BENCH_CLANG clang)
    set(_rj_vfio_bench_script "${CMAKE_SOURCE_DIR}/scripts/bench-vfio-user.py")
    set(_rj_vfio_bench_toolchain FALSE)
    if(RJ_VFIO_BENCH_CLANG)
        execute_process(
            COMMAND
                ${Python3_EXECUTABLE} -B "${_rj_vfio_bench_script}"
                --check-toolchain --clang "${RJ_VFIO_BENCH_CLANG}" --target
                gfx1250
            RESULT_VARIABLE _rj_vfio_bench_probe_result
            OUTPUT_VARIABLE _rj_vfio_bench_probe_output
            ERROR_VARIABLE _rj_vfio_bench_probe_output
        )
        if(_rj_vfio_bench_probe_result STREQUAL "0")
            set(_rj_vfio_bench_toolchain TRUE)
        endif()
    endif()
    if(_rj_vfio_bench_toolchain)
        add_test(
            NAME RocjitsuVfioUserBenchVerify
            COMMAND
                ${Python3_EXECUTABLE} -B "${_rj_vfio_bench_script}"
                --verify-only --rocjitsu $<TARGET_FILE:rocjitsu_bin> --config
                "${CMAKE_SOURCE_DIR}/configs/gfx1250_mi455x.json" --clang
                "${RJ_VFIO_BENCH_CLANG}" --target gfx1250 --ready-timeout 60
                --timeout 60
        )
        set_tests_properties(
            RocjitsuVfioUserBenchVerify
            PROPERTIES TIMEOUT 120 LABELS vfio
        )
        if(RJ_ENABLE_TSAN)
            # The server exits non-zero on any ThreadSanitizer report, and it
            # reports a lock-order cycle that is not this test's to judge: a
            # dispatch thread takes the VFIO host mutex under a GpuVm access
            # state, and the serving thread takes GpuVm::mutex_ under the host
            # mutex and the access state under GpuVm::mutex_. Deadlock
            # detection is off here so that the test still fails on a data
            # race in the mapped guest-memory and video-memory accesses, which
            # is what it runs under ThreadSanitizer for.
            set_tests_properties(
                RocjitsuVfioUserBenchVerify
                PROPERTIES ENVIRONMENT "TSAN_OPTIONS=detect_deadlocks=0"
            )
        endif()
        message(
            STATUS
            "VFIO-user benchmark verify test enabled (found ${RJ_VFIO_BENCH_CLANG})"
        )
    elseif(RJ_VFIO_BENCH_CLANG)
        message(
            STATUS
            "VFIO-user benchmark verify test disabled (${RJ_VFIO_BENCH_CLANG} cannot build the gfx1250 kernels):\n${_rj_vfio_bench_probe_output}"
        )
    else()
        message(
            STATUS
            "VFIO-user benchmark verify test disabled (no clang under ROCM_PATH)"
        )
    endif()
endif()

add_test(
    NAME CommandProcessorSdmaBoundaryTest
    COMMAND
        ${CMAKE_COMMAND} -DROCJITSU_SOURCE_DIR=${PROJECT_SOURCE_DIR} -P
        ${CMAKE_CURRENT_SOURCE_DIR}/check_cp_sdma_boundary.cmake
)

add_test(
    NAME SdmaFrontendBoundaryTest
    COMMAND
        ${CMAKE_COMMAND} -DROCJITSU_SOURCE_DIR=${PROJECT_SOURCE_DIR} -P
        ${CMAKE_CURRENT_SOURCE_DIR}/check_sdma_frontend_boundary.cmake
)

add_test(
    NAME MesFrontendBoundaryTest
    COMMAND
        ${CMAKE_COMMAND} -DROCJITSU_SOURCE_DIR=${PROJECT_SOURCE_DIR} -P
        ${CMAKE_CURRENT_SOURCE_DIR}/check_mes_frontend_boundary.cmake
)

add_test(
    NAME AmdgpuTargetLayoutBoundaryTest
    COMMAND
        ${CMAKE_COMMAND} -DROCJITSU_SOURCE_DIR=${PROJECT_SOURCE_DIR} -P
        ${CMAKE_CURRENT_SOURCE_DIR}/check_amdgpu_target_layout_boundary.cmake
)

add_test(
    NAME PciBlockBoundaryTest
    COMMAND
        ${CMAKE_COMMAND} -DROCJITSU_SOURCE_DIR=${PROJECT_SOURCE_DIR} -P
        ${CMAKE_CURRENT_SOURCE_DIR}/check_pci_block_boundary.cmake
)

add_test(
    NAME GpuMemoryBackingBoundaryTest
    COMMAND
        ${CMAKE_COMMAND} -DROCJITSU_SOURCE_DIR=${PROJECT_SOURCE_DIR} -P
        ${CMAKE_CURRENT_SOURCE_DIR}/check_gpu_memory_boundary.cmake
)

if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
    set(PLUGIN_LOADER_FIXTURE_DIR
        "${CMAKE_CURRENT_BINARY_DIR}/plugin_loader_fixtures"
    )
    function(rj_add_plugin_loader_fixture name)
        add_library(
            plugin_loader_fixture_${name}
            MODULE
            plugin_loader_fixture.cpp
        )
        target_include_directories(
            plugin_loader_fixture_${name}
            PRIVATE
                ${ROCJITSU_INCLUDE_DIR}
                ${ROCJITSU_SRC_DIR}
                $<TARGET_PROPERTY:util,INTERFACE_INCLUDE_DIRECTORIES>
                $<TARGET_PROPERTY:simdojo,INTERFACE_INCLUDE_DIRECTORIES>
        )
        target_compile_definitions(
            plugin_loader_fixture_${name}
            PRIVATE PLUGIN_FIXTURE_NAME="${name}" ${ARGN}
        )
        set_target_properties(
            plugin_loader_fixture_${name}
            PROPERTIES
                OUTPUT_NAME rocjitsu_plugin_${name}
                LIBRARY_OUTPUT_DIRECTORY ${PLUGIN_LOADER_FIXTURE_DIR}
                CXX_VISIBILITY_PRESET hidden
                VISIBILITY_INLINES_HIDDEN ON
        )
        rj_configure_target(plugin_loader_fixture_${name} TEST)
    endfunction()

    rj_add_plugin_loader_fixture(hazards PLUGIN_FIXTURE_HAZARDS=1)
    rj_add_plugin_loader_fixture(good)
    rj_add_plugin_loader_fixture(missing PLUGIN_FIXTURE_MISSING_DESTROY=1)
    rj_add_plugin_loader_fixture(duplicate)

    if(ROCJITSU_ENABLE_PERFSIM_PLUGIN)
        add_library(
            rocjitsu_perfsim_fake_backend
            MODULE
            perfsim_fake_backend.cpp
        )
        set_target_properties(
            rocjitsu_perfsim_fake_backend
            PROPERTIES
                CXX_VISIBILITY_PRESET hidden
                C_VISIBILITY_PRESET hidden
                VISIBILITY_INLINES_HIDDEN ON
        )
        rj_configure_target(rocjitsu_perfsim_fake_backend TEST)
    endif()
endif()

# Declare the larger test targets first so their compilations can overlap.
# Keep their sources and settings with the corresponding test registrations.
add_executable(waitcheck_object_test)
add_executable(rocjitsu_fp_mode_tests)

add_executable(
    rocjitsu_tests
    sanitizer_diagnostic_test.cpp
    rvsim_test.cpp
    amdgpu_vm_dispatch_test.cpp
    amdgpu_vm_isa_test.cpp
    amdgpu_vm_memory_test.cpp
    amdgpu_vm_queue_test.cpp
    amdgpu_vm_test.cpp
    gpu_queue_registry_test.cpp
    gpu_vm_pipeline_test.cpp
    gpu_vm_service_test.cpp
    gpu_vm_translation_test.cpp
    peer_memory_fabric_test.cpp
    legacy_page_table_cache_test.cpp
    config_test.cpp
    rj_vm_config_test.cpp
    checkpoint_restore_errors_test.cpp
    cdna_integer_arith_test.cpp
    older_scalar_integer_test.cpp
    older_fp_class_compare_test.cpp
    older_integer_compare_test.cpp
    older_integer64_compare_test.cpp
    older_packed_integer_test.cpp
    older_carry_wide_integer_test.cpp
    older_integer16_compare_test.cpp
    older_lane_routing_test.cpp
    older_ds_routing_test.cpp
    older_relative_move_test.cpp
    older_word_routing_test.cpp
    rj_arith_policy_test.cpp
    rj_arith_config_test.cpp
    gfx90a_f64_mfma_test.cpp
    rj_arith_bridge_test.cpp
    rj_arith_bridge_fixture.cpp
    gfx1251_compiled_kernel_test.cpp
    # Keep the larger memory, register and plugin suites early. Preserve
    # source order for cases shared by the L2, memory and race tests.
    l2_cache_test.cpp
    l2_maintenance_mutex_test.cpp
    l2_shard_epoch_test.cpp
    buffer_operand_test.cpp
    buffer_descriptor_vcc_test.cpp
    vmem_lane_address_test.cpp
    buffer_format_test.cpp
    image_access_test.cpp
    image_addressing_test.cpp
    image_resource_test.cpp
    smem_sbase_operand_test.cpp
    shared_infra_test.cpp
    scalar_buffer_test.cpp
    scalar_cache_policy_test.cpp
    scalar_cache_discard_test.cpp
    waitcnt_counter_test.cpp
    wait_hazard_test.cpp
    memory_wait_scoreboard_test.cpp
    register_access_test.cpp
    register_file_test.cpp
    mfma_lazy_storage_test.cpp
    mfma_register_paths_test.cpp
    vgpr_redispatch_test.cpp
    instruction_execution_harness_test.cpp
    wave_debug_test.cpp
    execution_plugin_test.cpp
    execution_plugin_register_hazard_test.cpp
    race_detector_register_test.cpp
    execution_plugin_register_test.cpp
    execution_plugin_memory_test.cpp
    execution_plugin_race_test.cpp
    lds-banks/plugin_test.cpp
    race_report_test.cpp
    plugin_config_resolver_test.cpp
    plugin_loader_test.cpp
    race-detector/race_detector_counter_capacity_tests.cpp
    race-detector/race_detector_event_registry_test.cpp
    race-detector/race_detector_lds_history_test.cpp
    race-detector/race_detector_tests.cpp
    race-detector/interval_set_tests.cpp
    race-detector/lds_flush_tests.cpp
    daemon_api_test.cpp
    matmul_test.cpp
    vector_add_test.cpp
    xcd_distribution_test.cpp
    xcd_fanout_kfd_test.cpp
    xcd_shard_test.cpp
    cdna5_architecture_test.cpp
    cdna5_cluster_test.cpp
    cdna5_dispatch_memory_test.cpp
    cdna5_encoded_fields_test.cpp
    cdna5_execution_test.cpp
    cdna_ds_encoded_fields_test.cpp
    numeric_encoding_regression_test.cpp
    older_conversion32_test.cpp
    older_conversion64_test.cpp
    older_half_unary_test.cpp
    older_screen_partition_test.cpp
    older_packed_routing_test.cpp
    older_conversion16_test.cpp
    older_accumulator_transfer_test.cpp
    older_f32_mfma_test.cpp
    older_integer_mfma_test.cpp
    cdna5_gfx1251_simulation_test.cpp
    cdna5_instruction_test.cpp
    cdna5_sdma_test.cpp
    completion_tracker_test.cpp
    mes_engine_test.cpp
    aql_packet_processor_test.cpp
    pm4_packet_processor_test.cpp
    pm4_data_transfer_test.cpp
    packet_processor_contract_test.cpp
    pm4_compute_queue_test.cpp
    sdma_queue_scheduler_test.cpp
    sdma_packet_processor_test.cpp
    sdma_ring_consumer_test.cpp
    cdna5_tensor_dma_test.cpp
    ds_address_encoded_fields_test.cpp
    ds_offset_encoded_fields_test.cpp
    gfx1100_ds_address_test.cpp
    gfx1251_ds_address_test.cpp
    ds_memory_snapshot_test.cpp
    rdna1_memory_test.cpp
    ds_gws_test.cpp
    buffer_lds_transfer_test.cpp
    flat_lds_transfer_test.cpp
    rdna_arithmetic/replay_test.cpp
    rdna35_memory_test.cpp
    scalar_buffer_store_test.cpp
    lds_test.cpp
    lds_counter_test.cpp
    vgpr_writeback_test.cpp
    instruction_cache_test.cpp
    async_mma_policy_test.cpp
    matrix_coexecution_test.cpp
    matrix_execution_error_test.cpp
    packed_fmac_constants_test.cpp
    matrix_coexecution_lifetime_test.cpp
    sparse_memory_test.cpp
    cpu_dispatch_pool_test.cpp
    simdojo_sim_test.cpp
    simdojo_pipe_latch_test.cpp
    simdojo_issue_queue_test.cpp
    simdojo_bounded_pipe_test.cpp
    pci_bar_address_decoder_test.cpp
    pci/bar_access_trace_test.cpp
    pci/gpu_pci_device_test.cpp
    pci/pci_transport_session_test.cpp
    pci/vram_store_test.cpp
    pci/translated_local_line_fill_test.cpp
    pci/scratch_pci_device_test.cpp
    pci/ip_discovery_test.cpp
    pci/ip_block_model_test.cpp
    partitioning_test.cpp
    simulated_kfd_test.cpp
    kfd_events_test.cpp
    host_signal_wait_test.cpp
    decode_smoke_test.cpp
    rdna2_memory_test.cpp
    rdna4_dot_dpp_test.cpp
    rdna1_valu_test.cpp
    rdna4_memory_test.cpp
    legacy_memory_displacement_encoded_fields_test.cpp
    memory_displacement_encoded_fields_test.cpp
    memory_scope_encoded_fields_test.cpp
    rdna4_encoded_fields_test.cpp
    readlane_selector_test.cpp
    pc_extension_test.cpp
    pc_fetch_test.cpp
    decoder_c_api_test.cpp
    legacy_native_f32_test.cpp
    legacy_special_f32_test.cpp
    gfx950_compare_test.cpp
    gfx1150_compare_test.cpp
    older_packed_conversion_test.cpp
    older_byte_conversion_test.cpp
    older_normalized_conversion_test.cpp
    older_packing_test.cpp
    denormal_test.cpp
    input_denormal_test.cpp
    legacy_minmax_test.cpp
    source_modifier_test.cpp
    amdgpu_elf_test_support.cpp
    amdgpu_elf_test_support_test.cpp
    analysis/liveness_test.cpp
    patch/spill_manager_test.cpp
    patch/log_buffer_test.cpp
    patch/instruction_builder_test.cpp
    patch/vector_builder_test.cpp
    patch/smem_builder_test.cpp
    patch/entry_prologue_test.cpp
    patch/kernarg_extension_test.cpp
    patch/sidecar_metadata_test.cpp
    patch/trampoline_builder_test.cpp
    patch/instrumentor_test.cpp
    code/amdhsa_metadata_test.cpp
    code/kernel_descriptor_rsrc3_test.cpp
    patch/probe_symbol_test.cpp
    patch/probe_callable_test.cpp
    patch/probe_clobber_test.cpp
    patch/probe_live_in_test.cpp
    patch/error_report_test.cpp
    dbi/dbi_spill_sim_test.cpp
    dbi/dbi_replacement_sim_test.cpp
    dbi/dbi_arg_sim_test.cpp
    dbi/dbi_mask_sim_test.cpp
    dbi/dbi_wave32_sim_test.cpp
    dbi/dbi_entry_prologue_sim_test.cpp
    dbi/dbi_sim_memory_test.cpp
    dbi/log_record_probe_test.cpp
    dbi/scalar_builders_test.cpp
    dbi/dbi_log_record_sim_test.cpp
    dbi/kernarg_sgpr_slot_test.cpp
    code/code_object_target_id_test.cpp
    code/target_api_test.cpp
    code/executable_test.cpp
    code/file_loading_test.cpp
    code/relocation_function_table_test.cpp
    dbt/semantic_scratch_test.cpp
    dbt/waitcnt_translator_test.cpp
    dbt/virtual_lds_dispatch_rewrite_test.cpp
    dbt/virtual_lds_metadata_test.cpp
    dbt/encoding_translator_test.cpp
    dbt/legalization_table_test.cpp
    dbt/translate_gfx1250_test.cpp
    dbt/translate_test.cpp
    mtype_flags_test.cpp
    sysfs_test.cpp
    kfd_ioctl_debug_test.cpp
    kfd_ioctl_memory_test.cpp
    kfd_ioctl_peer_access_test.cpp
    kfd_ioctl_peer_dispatch_test.cpp
    kfd_ioctl_peer_test.cpp
    kfd_ioctl_queue_test.cpp
    kfd_ioctl_remote_test.cpp
    kfd_ioctl_test.cpp
    kfd_ioctl_trap_test.cpp
    memory_backing_test.cpp
    gfx908_compare_test.cpp
    gfx10_compare_test.cpp
    vop3_conversion_modifiers_test.cpp
    cube_instruction_test.cpp
    older_graphics_test.cpp
    division_test.cpp
    integral_rounding_f64_test.cpp
    fract_test.cpp
    frexp_exponent_test.cpp
    frexp_mantissa_test.cpp
    integral_rounding_f32_test.cpp
    gfx1150_dual_test.cpp
    legacy_division_test.cpp
    legacy_native_f64_test.cpp
    division_macro_test.cpp
    valu_floating_policy_test.cpp
    gfx11_dot2_test.cpp
    gfx12_dot_test.cpp
    packed_wmma_test.cpp
    rdna_wmma_i32_test.cpp
    rdna_swmmac_i32_test.cpp
    gfx1150_wmma_test.cpp
    rdna_wmma_float_test.cpp
    rdna_swmmac_float_test.cpp
    atomic_semantics_and_decode_test.cpp
    scalar_atomic_test.cpp
    isa_target_registry_test.cpp
    pseudo_scalar_exec_test.cpp
    rdna4_scalar_test.cpp
    scalar_f16_constant_test.cpp
    vector16_inline_constant_test.cpp
    scalar_scc_test.cpp
    older_wide_scalar_integer_test.cpp
    vskip_test.cpp
    cbranch_fork_join_test.cpp
    isa_diagnostics_test.cpp
    clocked_issue_cycle_test.cpp
    derived_compute_unit_test.cpp
    cdna3_predicate_mask_test.cpp
    scoped_temp_test.cpp
    decode_execute_benchmark.cpp
    util_conditional_wake_spinlock_test.cpp
    util_distributed_shared_mutex_test.cpp
    util_intrusive_list_test.cpp
    util_observable_shared_mutex_test.cpp
    util_spinlock_test.cpp
    host_mapping_lock_test.cpp
    util_result_test.cpp
    statistics_test.cpp
    statistics_vm_test.cpp
    cache_statistics_test.cpp
    pipeline_statistics_test.cpp
    execution_statistics_test.cpp
    statistics_reset_test.cpp
    util_bit_test.cpp
    util_unique_handle_test.cpp
    util_intrusive_shared_ptr_test.cpp
    v_add_decoded_benchmark.cpp
    mfma_decoded_benchmark.cpp
    wmma_decoded_benchmark.cpp
    smfmac_decoded_benchmark.cpp
    swmmac_k64_decoded_benchmark.cpp
    swmmac_k128_decoded_benchmark.cpp
    decoded_operand_access_test.cpp
    swmmac_k64_registers_test.cpp
    smfmac_registers_test.cpp
    swmmac_k128_registers_test.cpp
    vop1_conversion_register_width_test.cpp
    vop2_fmac_f64_operands_test.cpp
    vop1_fp8_scale_operands_test.cpp
    vop3_binary_fp_controls_test.cpp
    vopc_cmpx_mask_registers_test.cpp
    vop3_ternary_operands_test.cpp
    vop3_mad_operand_selection_test.cpp
    vop3_fp64_controls_test.cpp
    vop3_carry_registers_test.cpp
    vop3_mad64_mask_register_test.cpp
    vop3_shift_register_pairs_test.cpp
    vop3_pack_selectors_test.cpp
    vop3_div_operand_selection_test.cpp
    vop3_packed_conversion_opcodes_test.cpp
    vop3_half_destination_test.cpp
    vop3_mac_destination_test.cpp
    vop3p_integer_operand_selection_test.cpp
    packed_f32_host_controls_test.cpp
    vop3p_pk_f32_scalar_sources_test.cpp
    vop3p_inline_constants_test.cpp
    vop3p_packed_move_operands_test.cpp
    vop3p_dot_clamp_test.cpp
    big_int_test.cpp
    data_types_test.cpp
    drm_info_layout_test.cpp
)

if(
    CMAKE_SYSTEM_NAME STREQUAL "Linux"
    AND CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang"
)
    # The associated header is included first: missing capability dependencies
    # must fail compilation instead of silently removing architecture spin hints.
    set_source_files_properties(
        util_conditional_wake_spinlock_test.cpp
        PROPERTIES COMPILE_OPTIONS "-Werror=undef"
    )
endif()

if(ROCJITSU_ENABLE_PERFSIM_PLUGIN)
    target_sources(rocjitsu_tests PRIVATE perfsim_plugin_test.cpp)
endif()
if(HAS_DEVICE_KERNELS)
    target_sources(
        rocjitsu_tests
        PRIVATE
            dbt/device_kernels_translate_tests.cpp
            dbt/multikernel_indirect_branch_test.cpp
    )
endif()
if(HAS_GFX1250_DEVICE_KERNELS)
    target_sources(
        rocjitsu_tests
        PRIVATE dbt/relocation_function_table_hip_test.cpp
    )
    target_compile_definitions(
        rocjitsu_tests
        PRIVATE HAS_GFX1250_DEVICE_KERNELS=1
    )
endif()
if(HAS_GFX1251_DEVICE_KERNELS)
    target_compile_definitions(
        rocjitsu_tests
        PRIVATE HAS_GFX1251_DEVICE_KERNELS=1
    )
endif()
# The vfio-user backend is optional, so its tests build only when it does.
if(ROCJITSU_ENABLE_VFIO)
    target_sources(
        rocjitsu_tests
        PRIVATE
            vmm/bus_plan_test.cpp
            vmm/guest_region_map_test.cpp
            vmm/vfio_device_host_gate_test.cpp
            vmm/vfio_server_dispatch_test.cpp
            vmm/vfio_host_test_client.cpp
    )
    target_link_libraries(
        rocjitsu_tests
        PRIVATE rocjitsu_vmm_vfu libvfio-user::libvfio-user
    )

    # Keep transport fault injection local to this component test executable.
    add_executable(
        vfio_host_unit_tests
        vmm/vfio_device_host_unit_test.cpp
        vmm/vfio_host_test_client.cpp
    )
    rj_configure_target(vfio_host_unit_tests TEST)
    target_include_directories(
        vfio_host_unit_tests
        PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}
    )
    target_link_libraries(
        vfio_host_unit_tests
        PRIVATE
            ${RJ_OBJECT_LIBS}
            rocjitsu_vmm_vfu
            libvfio-user::libvfio-user
            util
            flatbuffers
            Threads::Threads
            GTest::gtest_main
    )
    target_link_options(
        vfio_host_unit_tests
        PRIVATE "LINKER:--wrap=vfu_run_ctx"
    )
    rj_add_gtest_tests(vfio_host_unit_tests PROPERTIES TIMEOUT 15)
    if(RJ_INSTALL_TESTS)
        file(
            APPEND "${RJ_INSTALL_CTEST_FILE}"
            "include(\"vfio_host_unit_tests.cmake\")\n"
        )
    endif()
endif()
# util/shared_memory.h is implemented for x86-64 only; elsewhere it is stubs.
if(CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|amd64|AMD64)$")
    target_sources(rocjitsu_tests PRIVATE util_shared_memory_test.cpp)
endif()
if(RJ_ENABLE_EXPENSIVE_CHECKS)
    target_sources(rocjitsu_tests PRIVATE mfma_destructive_overlap_test.cpp)
endif()
target_link_libraries(
    rocjitsu_tests
    PRIVATE
        ${RJ_OBJECT_LIBS}
        rocjitsu_kmd
        util
        flatbuffers
        Threads::Threads
        GTest::gmock
        GTest::gtest_main
)
# Inject a synthetic DRM directory failure and an interrupted daemon header receive.
target_link_options(
    rocjitsu_tests
    PRIVATE "LINKER:--wrap=mkdtemp" "LINKER:--wrap=recvmsg"
)
# Observe the CPU level used by generated and staged VGPR reads in the config test.
target_link_options(
    rocjitsu_tests
    PRIVATE "LINKER:--wrap=rj_internal_array_copy_u32"
)
target_include_directories(rocjitsu_tests PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
rj_configure_target(rocjitsu_tests TEST)
# GCC 14.3, GCC 15.2, and GCC 16.0.1 (20260322) emit a false-positive
# -Wstringop-overflow for an unreachable copy in the LDS backing boundary
# test with _FORTIFY_SOURCE=3. Keep the warning visible without letting
# -Werror reject this source, and retain the fortified reads.
if(
    CMAKE_CXX_COMPILER_ID STREQUAL "GNU"
    AND CMAKE_CXX_COMPILER_VERSION VERSION_GREATER_EQUAL "14"
)
    set_property(
        SOURCE lds_test.cpp
        APPEND
        PROPERTY COMPILE_OPTIONS -Wno-error=stringop-overflow
    )
endif()

if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
    rj_add_test_path(rocjitsu_tests PLUGIN_LOADER_FIXTURE_DIR "${PLUGIN_LOADER_FIXTURE_DIR}")
    rj_add_test_path(rocjitsu_tests PLUGIN_LOADER_RACE_DIR "$<TARGET_FILE_DIR:rocjitsu_plugin_race_so>")
    add_dependencies(
        rocjitsu_tests
        plugin_loader_fixture_hazards
        plugin_loader_fixture_good
        plugin_loader_fixture_missing
        plugin_loader_fixture_duplicate
        rocjitsu_plugin_race_so
    )
    if(ROCJITSU_ENABLE_PERFSIM_PLUGIN)
        rj_add_test_path(rocjitsu_tests PERFSIM_FAKE_BACKEND_PATH "$<TARGET_FILE:rocjitsu_perfsim_fake_backend>")
        rj_add_test_path(rocjitsu_tests PERFSIM_PLUGIN_DIR "${PROJECT_BINARY_DIR}")
        add_dependencies(
            rocjitsu_tests
            rocjitsu_perfsim_fake_backend
            rocjitsu_plugin_perfsim_so
        )
    endif()
endif()
set(_rj_cache_lock_cases
    L2MaintenanceMutexTest.ReaderRechecksAdmissionAfterWriterEnters
    L2MaintenanceMutexTest.WriterWaitsAgainAfterNonzeroCounterWake
    L2MaintenanceMutexTest.CoherenceDomainWritersUnderOuterLocks
    L2MaintenanceMutexTest.FailedWriterTryReopensReaderAdmission
    L2MaintenanceMutexTest.WriterExcludesReadersAndOtherWriters
    L2MaintenanceMutexTest.ConcurrentReadersObserveCompleteWriterUpdates
    L2MaintenanceMutexTest.PendingWriterClosesAdmissionAndWakesAfterLastReader
    L2MaintenanceMutexTest.CollidingReadersOverlapAndWriterWaitsForTheLastOwner
    L2MaintenanceMutexTest.ExclusiveUnlockWakesBlockingReaders
    L2MaintenanceMutexTest.RepeatedMaintenanceWakesArrivingReaders
    DistributedSharedMutexTest.ReaderCanReenterWhileItsShardDrains
    L2CacheThreadingTest.FetchLineReconcilesConcurrentAtomicEpochs
)
set(_rj_idle_wakeup_cases
    TerminationTest.RequestExitRacingShutdownIsSafe
    TerminationTest.IdleExitAndLastPrimaryReleaseWakeEveryWorkerMode
    TerminationTest.QuiescentEngineDoesNotSpinTheHost
    AsyncCausalityTest.StaleWakeDoesNotHideConcurrentPublication
    AsyncCausalityTest.QuiescentPublicationsToEveryPartitionMakeProgress
)
# Linux accounts SCM_RIGHTS descriptors in flight per UID, but compares that
# count with the sender's RLIMIT_NOFILE. A sibling test can exhaust the low
# limit in these fixtures before their own descriptor-pressure exercise starts.
set(_rj_low_nofile_cases
    MemoryBackingDeathTest.ClosesInheritedDescriptorsAboveLoweredHardLimit
    MemoryBackingDeathTest.MetadataBatchPreservesContentsWithFewDescriptors
    MemoryBackingDeathTest.MetadataBatchReportsIndividualFileErrors
)
set(_rj_pm4_interrupt_cases
    KfdIoctlCdna5Test.Pm4InterruptSignalsAnUnmarkedNamedEvent
    KfdTargets/KfdNativePm4Test.ReleaseInterruptUsesContextAndMarkedMailboxes/gfx1100
    KfdTargets/KfdNativePm4Test.ReleaseInterruptUsesContextAndMarkedMailboxes/gfx1201
    KfdTargets/KfdNativePm4Test.ReleaseInterruptUsesContextAndMarkedMailboxes/gfx1151
)
# Exclude exactly the cases registered below, so future cases still participate
# in normal discovery until they receive an explicit registration.
set(_rj_gtest_exclusions
    "-*Benchmark*:*RequestExitWakesAllPartitions*:MatrixCoexecutionTest.SharedPoolMakesProgressUnderConcurrentHandoffs:*DispatchedWaitSurvivesAConcurrentFinalClose*:*EffectiveConfigTest.ReadsNativeLaunchConfigHandoff:*EffectiveConfigTest.ReadsSelectedNodeLaunchConfigHandoff"
)
foreach(_low_nofile_case IN LISTS _rj_low_nofile_cases)
    string(APPEND _rj_gtest_exclusions ":${_low_nofile_case}")
endforeach()
foreach(_pm4_interrupt_case IN LISTS _rj_pm4_interrupt_cases)
    string(APPEND _rj_gtest_exclusions ":${_pm4_interrupt_case}")
endforeach()
foreach(_idle_wakeup_case IN LISTS _rj_idle_wakeup_cases)
    string(APPEND _rj_gtest_exclusions ":${_idle_wakeup_case}")
endforeach()
foreach(_cache_lock_case IN LISTS _rj_cache_lock_cases)
    string(APPEND _rj_gtest_exclusions ":${_cache_lock_case}")
endforeach()
string(
    APPEND _rj_gtest_exclusions
    ":SpinlockWakeupTest.ReleaseWakesAWaiterThatJustParked"
)
if(RJ_ENABLE_TSAN)
    # These KFD alias and mapping cases can enter scoped maintenance. The
    # one-page IPC-import mmap reaches the ordinary mapping drain on a single
    # gfx950 GPU. Keep exact, bounded TSan cases for lock-order regressions.
    set(_rj_tsan_scoped_cases
        KfdIoctlTest.FixedAllocationRemapPublishesDirtyAliasAndRetries
        Architecture/KfdPreparedSdmaTest.FencePublishesDirtyPromotedCanonicalAlias/Gfx1250
        Architecture/KfdPreparedSdmaTest.FencePublishesDirtyPromotedCanonicalAlias/Gfx950
        KfdCdna5PeerBindingTest.ControlledOwnerSdmaCopyAndFillRefreshCachedRequester
        KfdCdna5PeerClientMappingTest.ControlledOwnerSdmaCopyFromPrivateGttPreservesDisjointDirtyLine
        KfdCdna5PeerBindingTest.ControlledOwnerSdmaWriteAndFillPreserveDisjointDirtyLine
        KfdCdna5PeerBindingTest.ControlledOwnerTensorDmaStoresRefreshCachedRequester
        KfdCdna5PeerBindingTest.ControlledRequesterVectorStoreRefreshesCachedPeerLine
        KfdCdna5PeerBindingTest.ProductionAqlTensorStoreRefreshesCachedRequester
        KfdIoctlTest.IpcPromotionPublishesDirtyLocalL2AndMscBeforeCanonicalAlias
        KfdIoctlTest.IpcPromotionRetriesBeforeAndAfterLocalWriteback
        KfdIoctlTest.IpcPromotionWaitsForLocalIngressBeforeChangingPolicy
        KfdIoctlTest.IpcVramGrantLeasesCanonicalBytesAcrossVaReuseAndClose
        KfdIoctlTest.MunmapWaitsForInFlightFixedAllocationMmap
        KfdIoctlTest.UncachedVramExportKeepsUcPolicyAcrossUnmapAndRemap
        KfdMissingPeerRouteTest.PublicPeerMapRejectsAbsentSameNodeRouteBeforePublishingGrant
        KfdOwnerNoPeerRouteTest.ControlledOwnerWriteUsesEndpointWithoutPeerRoute
        KfdPeerBindingTest.AdmittedPeerWriteDrainsBeforeRequesterUnmap
        KfdPeerBindingTest.CApiCloseReportsFailureAndRetainsCheckedDestroy
        KfdPeerClientMappingTest.CanonicalFreeBlocksImportedAliasPublicationUntilRetirement
        KfdPeerBindingTest.CanonicalFreeCloseDoesNotBlockOrdinaryGttRetirement
        KfdPeerBindingTest.CanonicalOwnerCuIngressRetriesAndRechecksLiveBinding
        KfdPeerBindingTest.CanonicalOwnerSdmaWriteRetriesClosedIngressAndNewAliasGeneration
        KfdPeerBindingTest.CloseAllRetainsAndRetriesFailedProcessClose
        KfdPeerBindingTest.CloseFlushesOpenDirtyAliasOfPreclaimPendingProcess
        KfdPeerBindingTest.ConcurrentProcessUnmapWaitsForExclusiveCloseClaim
        KfdPeerBindingTest.ControlledBackingRejectsDmabufAliasesAndSurvivesIpcReexport
        KfdPeerBindingTest.ControlledOwnerCuStoreUsesLocalEffect
        KfdPeerBindingTest.ControlledOwnerWritePreservesDisjointDirtyLocalLine
        KfdPeerBindingTest.ControlledOwnerWriteUsesSelectedLocalEffectForCanonicalAliases
        KfdPeerBindingTest.ControlledPeerCacheHitSurvivesRefusedOwnerDirtyWriteback
        KfdPeerBindingTest.ControlledRequesterCuStoreRefreshesCachedPeerLine
        KfdPeerBindingTest.ControlledRequesterWriteRetriesBusyCanonicalAlias
        KfdPeerBindingTest.CuScalarAndVectorPeerReadsReuseRequesterCache
        KfdPeerBindingTest.FailedCloseKeepsOtherDirtyProcessResolverVisible
        KfdPeerBindingTest.FreeAdoptsFailedUnmapAndPublishesItsDirtyRequesterByte
        KfdPeerClientMappingTest.FreeAndCloseSettleFailedOrdinaryMunmap
        KfdPeerBindingTest.FreeDiscardsAbandonedFailedUnmapGeneration
        KfdPeerBindingTest.FreeImportedAllocationDrainsItsAliasesButRetainsSourceBacking
        KfdPeerBindingTest.FreePublishesDirtyOwnerAndRequesterBytesBeforeRetirement
        KfdPeerBindingTest.FreeRefusesOverlappingDirtyWritersInRetiringBatch
        KfdPeerBindingTest.FreeRetriesAfterFinalGrantPublicationFailure
        KfdPeerClientMappingTest.FreeRetriesClosedAliasBatchAfterGrantPublicationFailure
        KfdPeerBindingTest.FreeRetriesClosedBatchAfterPreMaintenanceFailure
        KfdPeerBindingTest.FreeWaitsForEveryCanonicalAliasPermitBeforeRetiringBacking
        KfdPeerBindingTest.ImportedPeerAliasCopiesBothDirectionsThroughKfdSdmaQueue
        KfdPeerBindingTest.ImportedPeerFreeAndVaReuseRejectQueuedWriteWithoutEffect
        KfdPeerBindingTest.ImportedPeerRemainsLiveAfterExporterFreeAndClose
        KfdPeerBindingTest.IpcExportPublishesDirtyOwnerBytesBeforeUncachedPeerAlias
        KfdPeerBindingTest.LastAliasUnmapPublishesDirtyRequesterLineBeforeRetirement
        KfdPeerBindingTest.LivePeerEffectSelectsDistinctVaAliasesWithoutFlushingDirtySibling
        KfdPeerBindingTest.MixedLocalAndUcPeerRequestsKeepRequesterCacheSemantics
        KfdPeerClientMappingTest.OrdinaryMunmapAndMmapDrainEveryLiveAlias
        KfdPeerClientMappingTest.OrdinaryMunmapPublishesDirtyRequesterByteAndRetries
        KfdPeerBindingTest.PreparedCanonicalWritebackPermitDrainsBeforeUnmapPublication
        KfdPeerBindingTest.PreparedCanonicalWritebackPinsRawGrantAndExactVmGate
        KfdPeerBindingTest.PreparedCanonicalWritebackRejectsIncompleteRequesterPte
        KfdPeerBindingTest.ProcessClosePublishesDirtyRequesterLineBeforeRetirement
        KfdPeerBindingTest.ProcessCloseSettlesFailedFreeAliasBatch
        KfdPeerBindingTest.ProcessCloseSettlesFailedUnmapGeneration
        KfdPeerBindingTest.ProcessCloseWaitsForImportedOwnerAndRequesterAliasPermits
        KfdPeerBindingTest.ProductionAqlCompletionRetriesAfterSelectedPeerWriteback
        KfdPeerBindingTest.ProductionProviderPublishesTwoDirtyPeerRunsBeforeFabricRead
        KfdPeerBindingTest.ProductionSdmaCopiesBetweenLocalAndPeerBacking
        KfdPeerBindingTest.PublicPeerMapAdmitsImportedAliasAndUnmapRejectsQueuedWrite
        KfdPeerBindingTest.PublicPeerMapAndUnmapKeepOrderedPrefixAcrossBackingRetry
        KfdPeerBindingTest.QueuedPeerReadRejectsIncompleteRequesterHostExtent
        KfdPeerBindingTest.QueuedPeerWriteRejectsRetiredAndReboundRequesterGrant
        KfdPeerBindingTest.QueuedSameLinePeerWriteFollowsFirstEffect
        KfdPeerBindingTest.RoutesOnlyGrantedLeasedPeerChunksAndRetainsPreparedBacking
        KfdPeerBindingTest.ScopedMaintenanceRejectsOmittedDirtyImportedAlias
        KfdPeerBindingTest.UnmapPreservesUnrelatedDirtyCanonicalLine
        KfdPeerBindingTest.UnmapRetriesClosedAliasAfterPreMaintenanceFailure
        KfdPeerClientMappingTest.UnmapRetriesClosedGenerationAfterPublicationFailure
        KfdPeerBindingTest.UnmapRetryAfterFinalMaintenanceDoesNotWriteBackTwice
        KfdPeerBindingTest.UnmapWaitsForExactAliasIngressBeforeRetiringGrant
        KfdPeerBindingTest.UnrelatedDrainCannotPublishControlledDirtyLine
        KfdTwoRequesterBindingTest.CanonicalAliasSnapshotFollowsGpuGrantsAndBackingLifetime
        KfdTwoRequesterBindingTest.PublicPeerMapsRemainIndependentAcrossRequesterUnmap
        SimulatedKfdTest.IpcImportRetainsBackingAcrossViewAndReleasesItOnFree
    )
    foreach(_rj_tsan_case IN LISTS _rj_tsan_scoped_cases)
        string(APPEND _rj_gtest_exclusions ":${_rj_tsan_case}")
    endforeach()
endif()

# Benchmarks are timing tools, not correctness tests; keep them out of the
# default ctest run (invoke them directly via
# ./rocjitsu_tests --gtest_filter='*Benchmark*'). The idle-wakeup, request-exit,
# SharedPool handoff, concurrent-close, L2 mutex, and Spinlock wakeup tests are
# registered separately so CTest can bound a deadlocked child process, including
# helper destruction.
rj_add_gtest_tests(rocjitsu_tests TEST_FILTER "${_rj_gtest_exclusions}")
if(RJ_INSTALL_TESTS)
    file(
        APPEND "${RJ_INSTALL_CTEST_FILE}"
        "include(\"rocjitsu_tests.cmake\")\n"
        "include(\"rocjitsu_cu_execution_test.cmake\")\n"
        "include(\"topology_provider_test.cmake\")\n"
        "include(\"compute_unit_registry_test.cmake\")\n"
        "include(\"compute_unit_default_target_test.cmake\")\n"
    )
endif()

if(RJ_ENABLE_TSAN)
    # Mirror each selected case in both CTest trees without changing its
    # GoogleTest name or grouping unrelated tests under one process. The
    # wrapper rejects a stale filter while preserving a nonzero sanitizer
    # exit status; PASS_REGULAR_EXPRESSION would override that status.
    foreach(_rj_tsan_case IN LISTS _rj_tsan_scoped_cases)
        rj_add_test(
            NAME "${_rj_tsan_case}"
            COMMAND
                ${CMAKE_COMMAND}
                "-DTEST_EXECUTABLE=$<TARGET_FILE:rocjitsu_tests>"
                "-DTEST_FILTER=${_rj_tsan_case}"
                -P
                "${PROJECT_SOURCE_DIR}/cmake/rj_run_exact_gtest.cmake"
            TIMEOUT 120
            INSTALL_COMMAND
                "cmake"
                "-DTEST_EXECUTABLE=bin/rocjitsu_tests"
                "-DTEST_FILTER=${_rj_tsan_case}"
                -P
                "rj_run_exact_gtest.cmake"
        )
    endforeach()
endif()

# Keep the low-limit senders exclusive in both build-tree and installed CTest
# runs. The other fixtures exhaust open/receive slots or restore their limit
# before sending descriptors; they do not need this UID-wide exclusion.
foreach(_low_nofile_case IN LISTS _rj_low_nofile_cases)
    rj_add_test(
        NAME "${_low_nofile_case}"
        COMMAND
            $<TARGET_FILE:rocjitsu_tests>
            "--gtest_filter=${_low_nofile_case}"
        RUN_SERIAL
        INSTALL_COMMAND
            "bin/rocjitsu_tests"
            "--gtest_filter=${_low_nofile_case}"
    )
endforeach()

# Native queue progress is asynchronous; bound a lost doorbell or stalled
# retirement in the outer harness, including installed tests.
foreach(_pm4_interrupt_case IN LISTS _rj_pm4_interrupt_cases)
    rj_add_test(
        NAME "${_pm4_interrupt_case}"
        COMMAND
            $<TARGET_FILE:rocjitsu_tests>
            "--gtest_filter=${_pm4_interrupt_case}"
        TIMEOUT 30
        INSTALL_COMMAND
            "bin/rocjitsu_tests"
            "--gtest_filter=${_pm4_interrupt_case}"
    )
endforeach()

# Bound worker joins in the idle notification and CPU-use regressions.
# Register explicitly so build-tree and installed tests have the same timeout.
foreach(_idle_wakeup_case IN LISTS _rj_idle_wakeup_cases)
    rj_add_test(
        NAME "${_idle_wakeup_case}"
        COMMAND
            $<TARGET_FILE:rocjitsu_tests>
            "--gtest_filter=${_idle_wakeup_case}"
        TIMEOUT 30
        INSTALL_COMMAND
            "bin/rocjitsu_tests"
            "--gtest_filter=${_idle_wakeup_case}"
    )
endforeach()

# Register separately to bound handoffs and shutdown with an external timeout.
# The test stresses handoffs for 20 seconds; CTest also bounds a lost wake while
# joining issuers or destroying idle helpers.
rj_add_test(
    NAME "MatrixCoexecutionTest.SharedPoolMakesProgressUnderConcurrentHandoffs"
    COMMAND
        $<TARGET_FILE:rocjitsu_tests>
        "--gtest_filter=MatrixCoexecutionTest.SharedPoolMakesProgressUnderConcurrentHandoffs"
    RUN_SERIAL
    TIMEOUT 40
    INSTALL_COMMAND
        "bin/rocjitsu_tests"
        "--gtest_filter=MatrixCoexecutionTest.SharedPoolMakesProgressUnderConcurrentHandoffs"
)

# A failed assertion cannot bound a blocked join or jthread destructor. Give
# each L2 mutex case its own process timeout in build-tree and installed tests.
foreach(_cache_lock_case IN LISTS _rj_cache_lock_cases)
    rj_add_test(
        NAME "${_cache_lock_case}"
        COMMAND
            $<TARGET_FILE:rocjitsu_tests>
            "--gtest_filter=${_cache_lock_case}"
        TIMEOUT 30
        INSTALL_COMMAND
            "bin/rocjitsu_tests"
            "--gtest_filter=${_cache_lock_case}"
    )
endforeach()

# A lost Spinlock wakeup parks a worker for good, and the test's own recovery
# cannot bound every join. Give the case its own timeout in both CTest trees.
rj_add_test(
    NAME "SpinlockWakeupTest.ReleaseWakesAWaiterThatJustParked"
    COMMAND
        $<TARGET_FILE:rocjitsu_tests>
        "--gtest_filter=SpinlockWakeupTest.ReleaseWakesAWaiterThatJustParked"
    TIMEOUT 30
    INSTALL_COMMAND
        "bin/rocjitsu_tests"
        "--gtest_filter=SpinlockWakeupTest.ReleaseWakesAWaiterThatJustParked"
)

# GoogleTest registers every parameter before applying its filter. Keep the FP
# matrices in their own executable so unrelated tests do not pay that cost.
target_sources(rocjitsu_fp_mode_tests PRIVATE valu_fp_mode_test.cpp)
target_link_libraries(
    rocjitsu_fp_mode_tests
    PRIVATE rocjitsu_cu_execution GTest::gtest_main
)
rj_configure_target(rocjitsu_fp_mode_tests WARNINGS)
if(RJ_INSTALL_TESTS)
    rj_install_test_target(rocjitsu_fp_mode_tests)
endif()

# Batching amortizes registration, and GoogleTest assigns new cases to shards
# automatically without maintaining per-case filters.
set(_rj_fp_mode_shards 16)
math(EXPR _rj_fp_mode_last_shard "${_rj_fp_mode_shards} - 1")
foreach(_shard RANGE 0 ${_rj_fp_mode_last_shard})
    set(_shard_env
        "GTEST_TOTAL_SHARDS=${_rj_fp_mode_shards}"
        "GTEST_SHARD_INDEX=${_shard}"
    )
    set(_shard_output "gtest-results/rocjitsu_fp_mode_${_shard}.xml")
    rj_add_test(
        NAME "ValuFpModeTest.Shard${_shard}"
        COMMAND
            "${CMAKE_COMMAND}"
            "-DTEST_EXECUTABLE=$<TARGET_FILE:rocjitsu_fp_mode_tests>"
            "-DTEST_OUTPUT_FILE=${_shard_output}"
            -P
            "${PROJECT_SOURCE_DIR}/cmake/rj_run_gtest_shard.cmake"
        ENVIRONMENT ${_shard_env}
        INSTALL_COMMAND
            "${CMAKE_COMMAND}"
            "-DTEST_EXECUTABLE=bin/rocjitsu_fp_mode_tests"
            "-DTEST_OUTPUT_FILE=${_shard_output}"
            -P
            "rj_run_gtest_shard.cmake"
        INSTALL_ENVIRONMENT ${_shard_env}
        LABELS fp-mode
    )
endforeach()

# RequestExitWakesAllPartitions may require several runs to show regression
# (deadlock). Run 30 times with a 10 second timeout to boost chances of seeing
# the failures. Usually fails within the first 5 times and 30 passing tests
# takes about 2.5s in CI.
rj_add_test(
    NAME "TerminationTest.RequestExitWakesAllPartitions"
    COMMAND
        $<TARGET_FILE:rocjitsu_tests>
        "--gtest_filter=TerminationTest.RequestExitWakesAllPartitions"
        "--gtest_repeat=30"
    TIMEOUT 10
    INSTALL_COMMAND
        "bin/rocjitsu_tests"
        "--gtest_filter=TerminationTest.RequestExitWakesAllPartitions"
        "--gtest_repeat=30"
)

# DispatchedWaitSurvivesAConcurrentFinalClose races an indefinite WAIT_EVENTS
# against a final close. Its in-test recovery wake bounds a close that blocks
# while releasing the driver mutex, but nothing in-process can bound one that
# blocks while HOLDING it -- releasing the wait's lease needs that same mutex.
# CTest is the only backstop there, so register it with an explicit timeout.
rj_add_test(
    NAME "SimulatedKfdTest.DispatchedWaitSurvivesAConcurrentFinalClose"
    COMMAND
        $<TARGET_FILE:rocjitsu_tests>
        "--gtest_filter=SimulatedKfdTest.DispatchedWaitSurvivesAConcurrentFinalClose"
    TIMEOUT 30
    INSTALL_COMMAND
        "bin/rocjitsu_tests"
        "--gtest_filter=SimulatedKfdTest.DispatchedWaitSurvivesAConcurrentFinalClose"
)

# ConSan static handoff tests deliberately link only the shared contract and
# the generic wrapper helper, independently of the compiler and HSA runtime.
add_executable(
    consan_contract_test
    code/consan/contract_test.cpp
    code/consan/capture_test.cpp
    code/consan/encoding_test.cpp
    code/consan/application_catalog_test.cpp
    code/consan/image_facts_test.cpp
)
target_link_libraries(
    consan_contract_test
    PRIVATE rocjitsu_consan_contract GTest::gtest_main
)
rj_configure_target(consan_contract_test WARNINGS)
rj_add_gtest_tests(consan_contract_test)
if(CMAKE_NM AND CMAKE_SYSTEM_NAME STREQUAL "Linux")
    add_test(
        NAME ConSanContract.SymbolBoundary
        COMMAND
            ${CMAKE_COMMAND} -DNM=${CMAKE_NM}
            -DCONTRACT_ARCHIVE=$<TARGET_FILE:rocjitsu_consan_contract>
            -DCONTRACT_BINARY=$<TARGET_FILE:consan_contract_test> -P
            ${CMAKE_CURRENT_SOURCE_DIR}/code/consan/check_contract_symbols.cmake
    )
endif()

if(RJ_BUILD_CONSAN_COMPILER)
    add_subdirectory(patch/consan)
endif()

if(RJ_BUILD_CONSAN_RUNTIME OR RJ_BUILD_CONSAN_ANALYZER)
    add_executable(consan_capture_inspect code/consan/capture_inspect.cpp)
    target_link_libraries(
        consan_capture_inspect
        PRIVATE rocjitsu_consan_contract
    )
    rj_configure_target(consan_capture_inspect WARNINGS)
endif()

if(RJ_BUILD_CONSAN_RUNTIME)
    add_executable(consan_runtime_core_test code/consan/runtime_core_test.cpp)
    target_link_libraries(
        consan_runtime_core_test
        PRIVATE rocjitsu_consan_runtime_core GTest::gtest_main Threads::Threads
    )
    rj_configure_target(consan_runtime_core_test WARNINGS)
    rj_add_gtest_tests(consan_runtime_core_test)
    if(TARGET hsa_consan AND CMAKE_NM)
        add_test(
            NAME ConSanRuntime.SymbolBoundary
            COMMAND
                ${CMAKE_COMMAND} -DNM=${CMAKE_NM}
                -DRUNTIME_CORE=$<TARGET_FILE:rocjitsu_consan_runtime_core>
                -DIMAGE_ARCHIVE=$<TARGET_FILE:rocjitsu_consan_image>
                -DPLUGIN=$<TARGET_FILE:hsa_consan>
                -DTEST_PLUGIN=$<TARGET_FILE:hsa_consan_testable> -P
                ${CMAKE_CURRENT_SOURCE_DIR}/code/consan/check_runtime_symbols.cmake
        )
    endif()
endif()

if(RJ_BUILD_CONSAN_ANALYZER)
    add_executable(
        consan_analysis_test
        code/consan/analyze_test.cpp
        code/consan/execution_trace_test.cpp
    )
    target_link_libraries(
        consan_analysis_test
        PRIVATE rocjitsu_consan_analysis GTest::gtest_main
    )
    add_dependencies(consan_analysis_test rj_consan_analyze)
    target_compile_definitions(
        consan_analysis_test
        PRIVATE CONSAN_ANALYZER_FIXTURE="$<TARGET_FILE:rj_consan_analyze>"
    )
    rj_configure_target(consan_analysis_test WARNINGS)
    rj_add_gtest_tests(consan_analysis_test)
    if(CMAKE_NM AND CMAKE_SYSTEM_NAME STREQUAL "Linux")
        add_test(
            NAME ConSanAnalysis.SymbolBoundary
            COMMAND
                ${CMAKE_COMMAND} -DNM=${CMAKE_NM}
                -DANALYZER=$<TARGET_FILE:rj_consan_analyze> -P
                ${CMAKE_CURRENT_SOURCE_DIR}/code/consan/check_analysis_symbols.cmake
        )
    endif()
endif()

# Code transformation needs the AMDGPU ISA models. Runtime dispatch in the
# HSA tests goes through ROCR and the hooks or interposer.
set(RJ_DBT_TEST_LIBS
    rocjitsu_dbt_internal
    rocjitsu_amdgpu_isa_model_registry
    simdojo_headers
)

# Host-only instruction replacement and checked-edit regressions use model ISA providers.
add_executable(
    rocjitsu_text_edit_tests
    amdgpu_elf_test_support.cpp
    patch/checked_text_edits_test.cpp
    patch/bi_edit_safety_test.cpp
    patch/instrumentor_replacement_test.cpp
)
target_include_directories(
    rocjitsu_text_edit_tests
    PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}
)
target_link_libraries(
    rocjitsu_text_edit_tests
    PRIVATE ${RJ_DBT_TEST_LIBS} GTest::gtest_main
)
rj_configure_target(rocjitsu_text_edit_tests PRIVATE_INCLUDES WARNINGS)
rj_add_gtest_tests(rocjitsu_text_edit_tests)

# Host-only FI recipe tests use shared DBI replacement and model ISA providers.
add_executable(
    rocjitsu_fault_injection_tests
    patch/fault_injection/drop_barrier_test.cpp
    patch/fault_injection/b96_lds_test.cpp
    patch/fault_injection/scalar_two_lds_test.cpp
    patch/fault_injection/lds_wrong_address_test.cpp
    patch/fault_injection/atomic_wrong_address_test.cpp
    patch/fault_injection/atomic_buffer_test.cpp
    patch/fault_injection/lds_ownership_test.cpp
    patch/fault_injection/lds_target_ownership_test.cpp
    patch/fault_injection/gfx1100_lds_test.cpp
    patch/fault_injection/gfx1251_lds_test.cpp
    patch/fault_injection/cdna_lds_wrong_address_test.cpp
    patch/fault_injection/atomic_ds_test.cpp
    patch/fault_injection/atomic_legacy_test.cpp
    patch/fault_injection/ordinary_acquire_test.cpp
    patch/fault_injection/ordinary_wrong_address_test.cpp
    patch/fault_injection/cdna34_ordinary_wrong_address_test.cpp
    patch/fault_injection/rdna3_ordinary_wrong_address_test.cpp
)
target_include_directories(
    rocjitsu_fault_injection_tests
    PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}
)
target_link_libraries(
    rocjitsu_fault_injection_tests
    PRIVATE ${RJ_DBT_TEST_LIBS} GTest::gtest_main
)
rj_configure_target(rocjitsu_fault_injection_tests PRIVATE_INCLUDES WARNINGS)
if(TARGET probe_fault_injection_pc_global)
    add_dependencies(
        rocjitsu_fault_injection_tests
        probe_fault_injection_pc_global
    )
    target_compile_definitions(
        rocjitsu_fault_injection_tests
        PRIVATE
            RJ_FAULT_INJECTION_PC_GLOBAL_OBJECT="${KERNEL_OUTPUT_DIR}/fault_injection_pc_global.hsaco"
    )
endif()
set(RJ_FAULT_INJECTION_CORPUS_OBJECT
    ""
    CACHE FILEPATH
    "Optional compiled fa_barrier_epoch device ELF for host mutation tests"
)
if(RJ_FAULT_INJECTION_CORPUS_OBJECT)
    if(NOT EXISTS "${RJ_FAULT_INJECTION_CORPUS_OBJECT}")
        message(FATAL_ERROR "RJ_FAULT_INJECTION_CORPUS_OBJECT does not exist")
    endif()
    target_compile_definitions(
        rocjitsu_fault_injection_tests
        PRIVATE
            RJ_FAULT_INJECTION_CORPUS_OBJECT="${RJ_FAULT_INJECTION_CORPUS_OBJECT}"
            RJ_FAULT_INJECTION_CORPUS_MUTANT="${CMAKE_CURRENT_BINARY_DIR}/fa_barrier_epoch.mutant.hsaco"
    )
endif()
rj_add_gtest_tests(rocjitsu_fault_injection_tests)
if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
    add_executable(
        rocjitsu_fault_mutation_cli_tests
        patch/fault_injection/mutation_cli_test.cpp
        patch/fault_injection/b96_lds_cli_test.cpp
        patch/fault_injection/scalar_two_lds_cli_test.cpp
        patch/fault_injection/lds_cli_test.cpp
        patch/fault_injection/atomic_cli_test.cpp
        patch/fault_injection/gfx1251_lds_cli_test.cpp
        patch/fault_injection/gfx1100_lds_cli_test.cpp
        patch/fault_injection/cdna_lds_cli_test.cpp
        patch/fault_injection/atomic_legacy_cli_test.cpp
        patch/fault_injection/ordinary_wrong_address_cli_test.cpp
        patch/fault_injection/ordinary_legacy_cli_test.cpp
    )
    target_include_directories(
        rocjitsu_fault_mutation_cli_tests
        PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}
    )
    target_link_libraries(
        rocjitsu_fault_mutation_cli_tests
        PRIVATE ${RJ_DBT_TEST_LIBS} GTest::gtest_main
    )
    rj_add_test_path(rocjitsu_fault_mutation_cli_tests RJ_CODE_MUTATE_PATH "$<TARGET_FILE:rj_code_mutate>")
    rj_add_test_path(rocjitsu_fault_mutation_cli_tests RJ_CODE_MUTATE_TEST_PATH "$<TARGET_FILE:rocjitsu_fault_mutation_cli_tests>")
    _rj_path_from_installed_test_bin(
        _rj_installed_code_mutate
        "${CMAKE_INSTALL_BINDIR}"
        "rj_code_mutate"
    )
    rj_add_test_path(rocjitsu_fault_mutation_cli_tests RJ_INSTALLED_CODE_MUTATE_PATH "${_rj_installed_code_mutate}")
    add_dependencies(rocjitsu_fault_mutation_cli_tests rj_code_mutate)
    rj_configure_target(rocjitsu_fault_mutation_cli_tests PRIVATE_INCLUDES WARNINGS)
    rj_add_gtest_tests(rocjitsu_fault_mutation_cli_tests PROPERTIES TIMEOUT 30)
    if(RJ_INSTALL_TESTS)
        file(
            APPEND "${RJ_INSTALL_CTEST_FILE}"
            "include(\"rocjitsu_fault_mutation_cli_tests.cmake\")\n"
        )
    endif()
    add_test(
        NAME FaultMutationCli.SymbolBoundary
        COMMAND
            ${CMAKE_COMMAND} -DNM=${CMAKE_NM}
            -DMODEL_BINARY=$<TARGET_FILE:rj_code_mutate>
            -DREQUIRED_MODEL_ARCHES=cdna1,cdna2,cdna3,cdna4,cdna5,rdna1,rdna2,rdna3,rdna3_5,rdna4
            -P
            ${CMAKE_CURRENT_SOURCE_DIR}/patch/fault_injection/check_fault_injection_symbols.cmake
    )
    add_test(
        NAME FaultDropBarrier.SymbolBoundary
        COMMAND
            ${CMAKE_COMMAND} -DNM=${CMAKE_NM}
            -DMODEL_BINARY=$<TARGET_FILE:rocjitsu_fault_injection_tests>
            -DREQUIRED_MODEL_ARCHES=cdna1,cdna2,cdna3,cdna4,cdna5,rdna1,rdna2,rdna3,rdna3_5,rdna4
            -P
            ${CMAKE_CURRENT_SOURCE_DIR}/patch/fault_injection/check_fault_injection_symbols.cmake
    )
endif()

# These existing suites exercise ELF inspection, CFG construction, kernel
# reachability, and register queries using only the static-analysis composition.
add_executable(
    rocjitsu_analysis_tests
    analysis/decoder_window_test.cpp
    analysis/free_registers_test.cpp
    analysis/reachable_cfg_test.cpp
    analysis/static_barriers_test.cpp
    code/amdgpu_code_object_test.cpp
    code/kernel_descriptor_scan_test.cpp
    code/kernel_scope_test.cpp
)
target_include_directories(
    rocjitsu_analysis_tests
    PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}
)
target_link_libraries(
    rocjitsu_analysis_tests
    PRIVATE
        rocjitsu_analysis_internal
        rocjitsu_amdgpu_isa_model_registry
        GTest::gtest_main
)
rj_configure_target(rocjitsu_analysis_tests PRIVATE_INCLUDES WARNINGS)
rj_add_gtest_tests(rocjitsu_analysis_tests)
if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
    add_test(
        NAME StaticAnalysis.SymbolBoundary
        COMMAND
            ${CMAKE_COMMAND} -DNM=${CMAKE_NM}
            -DMODEL_BINARY=$<TARGET_FILE:rocjitsu_analysis_tests>
            -DANALYSIS_ARCHIVE=$<TARGET_FILE:rocjitsu_analysis_internal>
            -DREQUIRED_MODEL_ARCHES=cdna1,cdna2,cdna3,cdna4,cdna5,rdna1,rdna2,rdna3,rdna3_5,rdna4
            -P ${CMAKE_CURRENT_SOURCE_DIR}/check_static_analysis_symbols.cmake
    )
endif()

add_executable(
    waitcheck_target_test
    analysis/waitcheck_target_test.cpp
    analysis/waitcheck_state_test.cpp
)
target_link_libraries(
    waitcheck_target_test
    PRIVATE
        rocjitsu_waitcheck_state
        rocjitsu_waitcheck_target
        rocjitsu_analysis_internal
        rocjitsu_amdgpu_isa_model_registry
        GTest::gtest_main
)
rj_configure_target(waitcheck_target_test WARNINGS)
rj_add_gtest_tests(waitcheck_target_test)

# log_test.cpp pins its own RJ_LOG_GROUPS, so util::Logger must not share a
# binary with code built under the configured mask.
add_executable(rj_log_test log_test.cpp)
target_link_libraries(
    rj_log_test
    PRIVATE util Threads::Threads GTest::gmock GTest::gtest_main
)
rj_configure_target(rj_log_test WARNINGS)
rj_add_gtest_tests(rj_log_test)

function(rj_add_waitcheck_c_test target library name)
    add_executable(${target} analysis/waitcheck_c_header_test.c)
    target_link_libraries(${target} PRIVATE ${library})
    rj_configure_target(${target} PRIVATE_INCLUDES WARNINGS)
    rj_add_test(NAME ${name} COMMAND ${target} LABELS waitcheck)
    if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
        # The SDK compiler can force RUNPATH, which LD_LIBRARY_PATH overrides.
        set_tests_properties(
            ${name}
            PROPERTIES
                ENVIRONMENT_MODIFICATION
                    "LD_LIBRARY_PATH=path_list_prepend:$<TARGET_FILE_DIR:${library}>"
        )
    endif()
endfunction()

rj_add_waitcheck_c_test(waitcheck_c_header_test rocjitsu_waitcheck RjWaitcheck.CHeader)
rj_add_waitcheck_c_test(waitcheck_main_c_header_test rocjitsu_shared RjWaitcheck.MainCHeader)

if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
    add_executable(waitcheck_dlopen_test analysis/waitcheck_dlopen_test.cpp)
    target_link_libraries(
        waitcheck_dlopen_test
        PRIVATE ${CMAKE_DL_LIBS} Threads::Threads GTest::gtest_main
    )
    rj_add_test_path(waitcheck_dlopen_test ROCJITSU_WAITCHECK_LIBRARY_PATH
        "$<TARGET_FILE:rocjitsu_waitcheck>"
    )
    add_dependencies(waitcheck_dlopen_test rocjitsu_waitcheck)
    rj_configure_target(waitcheck_dlopen_test PRIVATE_INCLUDES WARNINGS)
    rj_add_test(
        NAME RjWaitcheck.DlopenUnload
        COMMAND waitcheck_dlopen_test
        ENVIRONMENT
            "ASAN_OPTIONS=detect_leaks=1:halt_on_error=1"
            "LSAN_OPTIONS=exitcode=23"
        LABELS waitcheck
    )
endif()
add_executable(waitcheck_c_api_test analysis/waitcheck_c_api_test.cpp)
target_link_libraries(
    waitcheck_c_api_test
    PRIVATE rocjitsu_waitcheck util simdojo_headers GTest::gtest_main
)
rj_configure_target(waitcheck_c_api_test PRIVATE_INCLUDES WARNINGS)
# The installed API tests share a prefix with the standalone checker.
if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
    _rj_path_from_installed_test_bin(_waitcheck_lib "${CMAKE_INSTALL_LIBDIR}"
        "$<TARGET_SONAME_FILE_NAME:rocjitsu_waitcheck>"
    )
    cmake_path(GET _waitcheck_lib PARENT_PATH _waitcheck_rpath)
    if(NOT IS_ABSOLUTE "${_waitcheck_rpath}")
        set(_waitcheck_rpath "$ORIGIN/${_waitcheck_rpath}")
    endif()
    set_target_properties(
        waitcheck_c_api_test
        PROPERTIES INSTALL_RPATH "${_waitcheck_rpath}"
    )
    target_link_options(
        waitcheck_c_api_test
        PRIVATE "LINKER:--disable-new-dtags"
    )
endif()
rj_add_gtest_tests(waitcheck_c_api_test)

add_executable(rj_waitcheck_smoke_test tools/rj_waitcheck_smoke_test.cpp)
target_link_libraries(
    rj_waitcheck_smoke_test
    PRIVATE GTest::gtest ZLIB::ZLIB zstd::libzstd
)
rj_configure_target(rj_waitcheck_smoke_test PRIVATE_INCLUDES WARNINGS)
add_dependencies(rj_waitcheck_smoke_test rj_waitcheck)
if(RJ_INSTALL_TESTS)
    rj_install_test_target(rj_waitcheck_smoke_test)
endif()
rj_add_test(
    NAME "RjWaitcheck.Smoke"
    COMMAND $<TARGET_FILE:rj_waitcheck_smoke_test> $<TARGET_FILE:rj_waitcheck>
    WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}
    INSTALL_COMMAND
        "bin/rj_waitcheck_smoke_test"
        "\${RJ_INSTALLED_BINDIR}/rj_waitcheck"
)

if(HAS_DEVICE_KERNELS)
    rj_add_test_path(rj_waitcheck_smoke_test KERNEL_DIR "${KERNEL_OUTPUT_DIR}")
    add_dependencies(
        rj_waitcheck_smoke_test
        kernel_vector_add_gfx942
        kernel_vector_add_gfx1100
        kernel_waitcheck_missing_wait_gfx942
        kernel_waitcheck_missing_wait_gfx1100
    )
endif()

target_sources(
    waitcheck_object_test
    PRIVATE
        analysis/waitcheck_test.cpp
        analysis/waitcheck_gfx10_plus_test.cpp
        analysis/waitcheck_cdna5_test.cpp
)
target_include_directories(
    waitcheck_object_test
    PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}
)
target_link_libraries(
    waitcheck_object_test
    PRIVATE
        rocjitsu_waitcheck_internal
        rocjitsu_dbt_internal
        rocjitsu_amdgpu_isa_model_registry
        GTest::gtest_main
)
rj_configure_target(waitcheck_object_test PRIVATE_INCLUDES WARNINGS)
rj_add_gtest_tests(waitcheck_object_test)

add_executable(waitcheck_stream_test analysis/waitcheck_stream_test.cpp)
target_link_libraries(
    waitcheck_stream_test
    PRIVATE
        rocjitsu_waitcheck_internal
        rocjitsu_amdgpu_isa_model_registry
        GTest::gtest_main
)
rj_configure_target(waitcheck_stream_test WARNINGS)
rj_add_gtest_tests(waitcheck_stream_test)
if(RJ_INSTALL_TESTS)
    file(
        APPEND "${RJ_INSTALL_CTEST_FILE}"
        "include(\"waitcheck_c_api_test.cmake\")\n"
        "include(\"waitcheck_target_test.cmake\")\n"
        "include(\"waitcheck_object_test.cmake\")\n"
        "include(\"waitcheck_stream_test.cmake\")\n"
    )
endif()
if(CMAKE_NM AND CMAKE_SYSTEM_NAME STREQUAL "Linux")
    add_test(
        NAME WaitcheckStream.SymbolBoundary
        COMMAND
            ${CMAKE_COMMAND} -DNM=${CMAKE_NM}
            -DMODEL_BINARY=$<TARGET_FILE:waitcheck_stream_test>
            -DWAITCHECK_ARCHIVE=$<TARGET_FILE:rocjitsu_waitcheck_internal>
            -DREQUIRED_MODEL_ARCHES=cdna3,cdna4,cdna5,rdna3,rdna3_5,rdna4 -P
            ${CMAKE_CURRENT_SOURCE_DIR}/check_waitcheck_stream_symbols.cmake
    )
endif()

# Linux-only tests for allocator interception and model ISA contracts.
if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
    # Isolate allocator fault injection from the simulator test executable.
    add_executable(
        cache_allocation_failure_test
        cache_allocation_failure_test.cpp
    )
    target_link_libraries(
        cache_allocation_failure_test
        PRIVATE simdojo_headers GTest::gtest_main
    )
    target_compile_options(
        cache_allocation_failure_test
        PRIVATE -fno-builtin-calloc
    )
    target_link_options(
        cache_allocation_failure_test
        PRIVATE "LINKER:--wrap=calloc"
    )
    rj_configure_target(cache_allocation_failure_test WARNINGS)
    rj_add_gtest_tests(cache_allocation_failure_test)

    # Native dispatch must extract both the relative tables and their factories
    # from a static archive, including when the C++ objects use LTO.
    add_library(rocjitsu_cdna5_test_archive STATIC)
    target_link_libraries(
        rocjitsu_cdna5_test_archive
        PRIVATE rocjitsu_cdna5_model_registry
    )
    function(rj_add_model_decoder_test target)
        add_executable(${target} model_only_isa_test.cpp ${ARGN})
        target_link_libraries(
            ${target}
            PRIVATE
                rocjitsu_cdna5_test_archive
                rocjitsu_dbt_internal
                simdojo_headers
                GTest::gtest_main
        )
        rj_configure_target(${target} PRIVATE_INCLUDES WARNINGS)
    endfunction()

    rj_add_model_decoder_test(rocjitsu_model_only_test)
    rj_add_gtest_tests(rocjitsu_model_only_test)
    if(CMAKE_EXECUTABLE_FORMAT STREQUAL "ELF" AND CMAKE_NM AND CMAKE_READELF)
        set(_decoder_sources
            "${ROCJITSU_SRC_DIR}/rocjitsu/isa/arch/amdgpu/generated"
        )
        set(_check_decoder_layout
            "${Python3_EXECUTABLE}"
            "${CMAKE_CURRENT_SOURCE_DIR}/check_relative_decode_table.py"
            "${CMAKE_NM}"
            "${CMAKE_READELF}"
            "${_decoder_sources}"
        )
        add_test(
            NAME ModelOnlyIsaTest.DecodeTableLayout
            COMMAND
                ${_check_decoder_layout} $<TARGET_FILE:rocjitsu_model_only_test>
                cdna5
                "--table-object=$<FILTER:$<TARGET_OBJECTS:rocjitsu_isa_cdna5_model>,INCLUDE,/decode_tables[.]S[.]o$>"
        )
        # The model-only fixture records the expected mode for this build.
        add_dependencies(rocjitsu_analysis_tests rocjitsu_model_only_test)
        add_test(
            NAME StaticAnalysis.DecodeTableLayout
            COMMAND
                ${_check_decoder_layout} $<TARGET_FILE:rocjitsu_analysis_tests>
                --mode-from $<TARGET_FILE:rocjitsu_model_only_test>
        )

        if(
            CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|amd64|AMD64)$"
            AND CMAKE_CXX_COMPILER_ID MATCHES "^(GNU|Clang)$"
            AND CMAKE_SIZEOF_VOID_P EQUAL 8
        )
            # GCC exercises the medium model. Clang needs the archive's LLVM
            # code model under LTO, so expose the same fallback to its preprocessor.
            rj_add_model_decoder_test(rocjitsu_model_switch_test "${_decoder_sources}/cdna5/decoder.cpp")
            target_compile_options(
                rocjitsu_model_switch_test
                PRIVATE
                    $<$<CXX_COMPILER_ID:GNU>:-mcmodel=medium>
                    $<$<CXX_COMPILER_ID:Clang>:-U__code_model_small__>
            )
            rj_add_gtest_tests(rocjitsu_model_switch_test TEST_PREFIX Portable.)
            add_test(
                NAME Portable.ModelOnlyIsaTest.DecodeTableLayout
                COMMAND
                    ${_check_decoder_layout}
                    $<TARGET_FILE:rocjitsu_model_switch_test> cdna5
                    --expect-switch
            )

            # Noncanonical CFI traps a valid assembly target if the factory
            # declaration loses its canonical jump-table attribute.
            if(CMAKE_CXX_COMPILER_ID STREQUAL "Clang" AND _rj_ipo_ok)
                set(_cfi_options
                    -flto=thin
                    -fsanitize=cfi-icall
                    -fsanitize-trap=cfi-icall
                    -fno-sanitize-cfi-canonical-jump-tables
                )
                add_executable(
                    rocjitsu_decode_table_cfi_test
                    decode_table_cfi_test.cpp
                    decode_table_cfi_test.S
                )
                set_source_files_properties(
                    decode_table_cfi_test.S
                    PROPERTIES
                        LANGUAGE CXX
                        COMPILE_OPTIONS
                            "-x;assembler-with-cpp;-Wno-unused-command-line-argument"
                )
                target_link_libraries(
                    rocjitsu_decode_table_cfi_test
                    PRIVATE util
                )
                target_compile_options(
                    rocjitsu_decode_table_cfi_test
                    PRIVATE ${_cfi_options}
                )
                target_link_options(
                    rocjitsu_decode_table_cfi_test
                    PRIVATE ${_cfi_options}
                )
                rj_configure_target(rocjitsu_decode_table_cfi_test PRIVATE_INCLUDES WARNINGS HIDDEN)
                add_test(
                    NAME DecodeTableTest.NoncanonicalCfi
                    COMMAND rocjitsu_decode_table_cfi_test
                )
                set_tests_properties(
                    DecodeTableTest.NoncanonicalCfi
                    PROPERTIES SKIP_RETURN_CODE 77
                )
            endif()
        endif()
    endif()
    foreach(_binary IN ITEMS rj_dbt_translate rocjitsu_hooks)
        add_test(
            NAME ${_binary}.SymbolBoundary
            COMMAND
                ${CMAKE_COMMAND} -DNM=${CMAKE_NM}
                -DMODEL_BINARY=$<TARGET_FILE:${_binary}>
                -DREQUIRED_MODEL_ARCHES=cdna1,cdna2,cdna3,cdna4,cdna5,rdna1,rdna2,rdna3,rdna3_5,rdna4
                -P ${CMAKE_CURRENT_SOURCE_DIR}/check_model_only_symbols.cmake
        )
    endforeach()
    add_test(
        NAME ModelOnlyIsaTest.SymbolBoundary
        COMMAND
            ${CMAKE_COMMAND} -DNM=${CMAKE_NM}
            -DMODEL_BINARY=$<TARGET_FILE:rocjitsu_model_only_test>
            -DREQUIRED_MODEL_ARCHES=cdna5 -P
            ${CMAKE_CURRENT_SOURCE_DIR}/check_model_only_symbols.cmake
    )

    add_executable(
        gfx1250_b0_to_a0_library_test
        dbt/gfx1250_b0_to_a0_library_test.cpp
    )
    target_link_libraries(
        gfx1250_b0_to_a0_library_test
        PRIVATE rocjitsu_gfx1250_b0_to_a0 GTest::gtest_main
    )
    if(HAS_GFX1250_DBT_FIXTURE)
        rj_add_test_path(
            gfx1250_b0_to_a0_library_test
            KERNEL_DIR
            "${KERNEL_OUTPUT_DIR}"
        )
        add_dependencies(
            gfx1250_b0_to_a0_library_test
            probe_relocation_function_table_dispatch_gfx1250
        )
    endif()
    rj_configure_target(
        gfx1250_b0_to_a0_library_test
        PRIVATE_INCLUDES
        WARNINGS
    )
    # Test the translator built or installed alongside this binary even when
    # LD_LIBRARY_PATH points to an SDK that provides the same SONAME.
    _rj_path_from_installed_test_bin(_translator_lib "${CMAKE_INSTALL_LIBDIR}"
        "$<TARGET_SONAME_FILE_NAME:rocjitsu_gfx1250_b0_to_a0>"
    )
    cmake_path(GET _translator_lib PARENT_PATH _translator_rpath)
    if(NOT IS_ABSOLUTE "${_translator_rpath}")
        set(_translator_rpath "$ORIGIN/${_translator_rpath}")
    endif()
    set_target_properties(
        gfx1250_b0_to_a0_library_test
        PROPERTIES INSTALL_RPATH "${_translator_rpath}"
    )
    target_link_options(
        gfx1250_b0_to_a0_library_test
        PRIVATE "LINKER:--disable-new-dtags"
    )
    rj_add_gtest_tests(gfx1250_b0_to_a0_library_test)
    if(RJ_INSTALL_TESTS)
        file(
            APPEND "${RJ_INSTALL_CTEST_FILE}"
            "include(\"gfx1250_b0_to_a0_library_test.cmake\")\n"
        )
    endif()
    # Checked on the translator rather than the hook. The hook used to link the
    # translator as a static archive and so carried the model code itself; now it
    # loads a shared object, and the boundary this guards -- model in, execution
    # out -- belongs to whichever artifact holds that code. Pointed at the hook it
    # would now pass vacuously, which is the failure mode the required-symbol
    # check at the end of the script exists to catch.
    add_test(
        NAME Gfx1250B0ToA0Library.SymbolBoundary
        COMMAND
            ${CMAKE_COMMAND} -DNM=${CMAKE_NM}
            -DMODEL_BINARY=$<TARGET_FILE:rocjitsu_gfx1250_b0_to_a0>
            -DREQUIRED_MODEL_ARCHES=cdna5
            -DEXTRA_FORBIDDEN_SYMBOLS=rj_gfx1250_b0_to_a0_ -P
            ${CMAKE_CURRENT_SOURCE_DIR}/check_model_only_symbols.cmake
    )

    # This source-integrated NPI fixture is deliberately absent from the
    # built-in provider list. It exercises per-consumer composition by canonical
    # name; it does not model an open plugin ABI or a complete new architecture.
    rj_add_object_library(
        rocjitsu_downstream_isa_fixture
        fixtures/downstream_isa_target_provider.cpp
    )
    target_include_directories(
        rocjitsu_downstream_isa_fixture
        PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/fixtures
    )
    rj_add_isa_target_provider(
        rocjitsu_downstream_isa_fixture
        HEADER downstream_isa_target_provider.h
    )
    rj_add_isa_target_registry(
        rocjitsu_downstream_registry_fixture
        PROVIDERS rocjitsu_downstream_isa_fixture
    )
    add_library(
        rocjitsu_downstream_isa_registry_fixture
        SHARED
        fixtures/downstream_isa_registry_fixture.cpp
    )
    target_link_libraries(
        rocjitsu_downstream_isa_registry_fixture
        PRIVATE
            rocjitsu_isa
            rocjitsu_downstream_registry_fixture
            simdojo_headers
    )
    rj_configure_target(rocjitsu_downstream_isa_registry_fixture LIB)

    # These shared objects model independently composed final images. The
    # driver links the all-target registry while each DSO retains its own
    # default subset.
    add_library(
        rocjitsu_narrow_isa_registry_fixture
        SHARED
        fixtures/narrow_isa_registry_fixture.cpp
    )
    target_link_libraries(
        rocjitsu_narrow_isa_registry_fixture
        PRIVATE
            rocjitsu_dbt_internal
            rocjitsu_cdna5_model_registry
            simdojo_headers
    )
    rj_configure_target(rocjitsu_narrow_isa_registry_fixture LIB)

    add_executable(
        isa_registry_composition_test
        isa_registry_composition_test.cpp
    )
    target_link_libraries(
        isa_registry_composition_test
        PRIVATE
            ${RJ_OBJECT_LIBS}
            rocjitsu_downstream_isa_registry_fixture
            rocjitsu_narrow_isa_registry_fixture
            util
            flatbuffers
            Threads::Threads
            GTest::gtest_main
    )
    rj_configure_target(isa_registry_composition_test TEST)
    rj_add_gtest_tests(isa_registry_composition_test)
    add_test(
        NAME IsaRegistryCompositionTest.NarrowSymbolBoundary
        COMMAND
            ${CMAKE_COMMAND} -DNM=${CMAKE_NM}
            -DMODEL_BINARY=$<TARGET_FILE:rocjitsu_narrow_isa_registry_fixture>
            -DREQUIRED_MODEL_ARCHES=cdna5 -P
            ${CMAKE_CURRENT_SOURCE_DIR}/check_narrow_registry_symbols.cmake
    )
endif()

# Compute unit validation in an image whose registry links full CDNA5 and
# model-only RDNA4. Each driver supplies its fixture registry before the CU
# archive, which resolves the remaining execution dependencies.
rj_add_isa_target_registry(
    rocjitsu_cdna5_rdna4_model_registry_fixture
    PROVIDERS rocjitsu_isa_cdna5 rocjitsu_isa_rdna4_model
)
add_executable(compute_unit_registry_test compute_unit_registry_test.cpp)
target_link_libraries(
    compute_unit_registry_test
    PRIVATE
        rocjitsu_cdna5_rdna4_model_registry_fixture
        rocjitsu_cu_execution
        GTest::gmock
        GTest::gtest_main
)
rj_configure_target(compute_unit_registry_test WARNINGS)
rj_add_gtest_tests(compute_unit_registry_test)

# Compute unit validation in an image whose registry links an executable CDNA5
# whose default target is decode-only. Its first target executes, so a compute
# unit without a concrete target must follow the default, not the first target.
rj_add_object_library(
    rocjitsu_cdna5_decode_only_default_isa_fixture
    fixtures/cdna5_decode_only_default_target_provider.cpp
)
target_include_directories(
    rocjitsu_cdna5_decode_only_default_isa_fixture
    PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/fixtures
)
rj_add_isa_target_provider(
    rocjitsu_cdna5_decode_only_default_isa_fixture
    HEADER cdna5_decode_only_default_target_provider.h
)
rj_add_isa_target_registry(
    rocjitsu_cdna5_decode_only_default_registry_fixture
    PROVIDERS rocjitsu_cdna5_decode_only_default_isa_fixture
)
add_executable(
    compute_unit_default_target_test
    compute_unit_default_target_test.cpp
)
target_link_libraries(
    compute_unit_default_target_test
    PRIVATE
        rocjitsu_cdna5_decode_only_default_registry_fixture
        rocjitsu_cu_execution
        GTest::gmock
        GTest::gtest_main
)
rj_configure_target(compute_unit_default_target_test WARNINGS)
rj_add_gtest_tests(compute_unit_default_target_test)

# --- CLI launcher preload tests ---

add_executable(rocjitsu_cli_json_test rocjitsu_cli_json_test.cpp)
target_link_libraries(
    rocjitsu_cli_json_test
    PRIVATE rocjitsu_cli_json GTest::gtest_main
)
rj_configure_target(rocjitsu_cli_json_test TEST)
rj_add_gtest_tests(rocjitsu_cli_json_test)

add_executable(launch_preload_test launch_preload_test.cpp)
target_link_libraries(
    launch_preload_test
    PRIVATE rocjitsu_cli_launch_preload GTest::gtest_main
)
if(RJ_ENABLE_ASAN AND RJ_SANITIZER_USE_SHARED)
    target_compile_definitions(
        launch_preload_test
        PRIVATE RJ_EXPECT_SHARED_ASAN_RUNTIME=1
    )
    rj_add_test_path(launch_preload_test RJ_EXPECTED_SHARED_ASAN_RUNTIME "${RJ_ASAN_SHARED_LIBRARY}")
endif()
if(RJ_ENABLE_TSAN AND RJ_SANITIZER_USE_SHARED)
    target_compile_definitions(
        launch_preload_test
        PRIVATE RJ_EXPECT_SHARED_TSAN_RUNTIME=1
    )
    rj_add_test_path(launch_preload_test RJ_EXPECTED_SHARED_TSAN_RUNTIME "${RJ_TSAN_SHARED_LIBRARY}")
endif()
rj_configure_target(launch_preload_test TEST)
rj_add_gtest_tests(launch_preload_test)

# --- CLI ROCm visibility tests ---
# rocm_visibility.cpp ships in the launch-preload library for build convenience,
# but its tests get their own executable so they mirror the source structure.

add_executable(rocm_visibility_test rocm_visibility_test.cpp)
target_link_libraries(
    rocm_visibility_test
    PRIVATE rocjitsu_cli_launch_preload GTest::gtest_main
)
rj_configure_target(rocm_visibility_test TEST)
rj_add_gtest_tests(rocm_visibility_test)

# --- DBI probe fixture test ---
# Loads a real amdclang++-compiled rj_nop_probe device ELF and exercises the
# probe symbol resolver against it. Needs the compiled fixture (amdclang++ +
# clang-offload-bundler) but no GPU, so it registers with CTest unconditionally
# when the fixture is available.
if(HAS_DEVICE_KERNELS AND HAS_PROBE_FIXTURES)
    add_executable(probe_fixture_test dbi/probe_fixture_test.cpp)
    target_include_directories(
        probe_fixture_test
        PRIVATE
            ${PROJECT_SOURCE_DIR}/lib/rocjitsu/include
            ${PROJECT_SOURCE_DIR}/lib/rocjitsu/src
    )
    target_link_libraries(
        probe_fixture_test
        PRIVATE ${RJ_DBT_TEST_LIBS} GTest::gtest_main
    )
    rj_add_test_path(probe_fixture_test KERNEL_DIR "${KERNEL_OUTPUT_DIR}")
    add_dependencies(
        probe_fixture_test
        probe_rj_nop_probe_gfx90a
        probe_rj_arg_probe_gfx90a
        probe_callable_sgpr_probe_gfx950
    )
    rj_configure_target(probe_fixture_test TEST)
    # Discover each case once instead of combining a whole-binary run with
    # additional filtered registrations of the same cases.
    rj_add_gtest_tests(
        probe_fixture_test
        WORKING_DIRECTORY
        ${CMAKE_CURRENT_BINARY_DIR}
    )
    if(RJ_INSTALL_TESTS)
        file(
            APPEND "${RJ_INSTALL_CTEST_FILE}"
            "include(\"probe_fixture_test.cmake\")\n"
        )
    endif()
endif()

# Pin the zero-test failure behavior independently of GPU availability. This is
# deliberately a negative CMake-script test: success means the guard rejected
# the nonexistent filter before a launcher could report a false pass.
add_test(
    NAME GtestFilterGuard.RejectsMissingTest
    COMMAND
        ${CMAKE_COMMAND} "-DTEST_EXECUTABLE=$<TARGET_FILE:rocjitsu_tests>"
        "-DTEST_FILTER=DefinitelyMissingSuite.DefinitelyMissingTest"
        -DLIST_ONLY=ON -P
        "${PROJECT_SOURCE_DIR}/cmake/rj_run_filtered_gtest.cmake"
)
set_tests_properties(
    GtestFilterGuard.RejectsMissingTest
    PROPERTIES WILL_FAIL TRUE
)
add_test(
    NAME GtestFilterGuard.AcceptsExistingTest
    COMMAND
        ${CMAKE_COMMAND} "-DTEST_EXECUTABLE=$<TARGET_FILE:rocjitsu_tests>"
        "-DTEST_FILTER=SidecarMetadata.HeaderBytesPinMagicAndVersion"
        -DLIST_ONLY=ON -P
        "${PROJECT_SOURCE_DIR}/cmake/rj_run_filtered_gtest.cmake"
)

add_executable(
    rj_dbt_translate_smoke_test
    tools/rj_dbt_translate_smoke_test.cpp
)
target_include_directories(
    rj_dbt_translate_smoke_test
    PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}
        ${PROJECT_SOURCE_DIR}/lib/rocjitsu/include
        ${PROJECT_SOURCE_DIR}/lib/rocjitsu/src
)
target_link_libraries(
    rj_dbt_translate_smoke_test
    PRIVATE rocjitsu_translate_cli GTest::gtest
)
rj_configure_target(rj_dbt_translate_smoke_test TEST)
add_dependencies(
    rj_dbt_translate_smoke_test
    rj_dbt_translate
    rj_decode_benchmark
)
if(TARGET rj_pretranslate)
    add_dependencies(rj_dbt_translate_smoke_test rj_pretranslate)
    set(RJ_DBT_SMOKE_PRETRANSLATE "$<TARGET_FILE:rj_pretranslate>")
    set(RJ_DBT_SMOKE_INSTALLED_PRETRANSLATE
        "\${RJ_INSTALLED_BINDIR}/rj_pretranslate"
    )
endif()
if(RJ_INSTALL_TESTS)
    rj_install_test_target(rj_dbt_translate_smoke_test)
    rj_install_test_target(rj_decode_benchmark)
endif()
rj_add_test(
    NAME "RjDbtTranslate.Smoke"
    COMMAND
        rj_dbt_translate_smoke_test
        $<TARGET_FILE:rj_dbt_translate>
        $<TARGET_FILE:rj_decode_benchmark>
        ${RJ_DBT_SMOKE_PRETRANSLATE}
    WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}
    INSTALL_COMMAND
        "bin/rj_dbt_translate_smoke_test"
        "\${RJ_INSTALLED_BINDIR}/rj_dbt_translate"
        "bin/rj_decode_benchmark" ${RJ_DBT_SMOKE_INSTALLED_PRETRANSLATE}
)

# --- Interposer tests run through the rocjitsu CLI launcher ---
# All tests that need the simulated GPU go through:
#   rocjitsu --config <cfg> -- <test_binary> [args]
# The CLI handles LD_PRELOAD and config discovery. rj_add_test gives launcher
# tests isolated runtime directories, so no RESOURCE_LOCK is needed.

set(RJ_CDNA4_KMD_CONFIG "${PROJECT_SOURCE_DIR}/configs/gfx950_mi350x_kmd.json")
set(RJ_CDNA3_KMD_CONFIG "${PROJECT_SOURCE_DIR}/configs/gfx942_cdna3_kmd.json")
set(RJ_CDNA2_KMD_CONFIG "${PROJECT_SOURCE_DIR}/configs/gfx90a_mi210_kmd.json")
# gfx1201_r9700.json is the RDNA4 KMD config
set(RJ_RDNA4_KMD_CONFIG "${PROJECT_SOURCE_DIR}/configs/gfx1201_r9700.json")
set(RJ_CDNA4_TO_CDNA3_SIM_DBT_CONFIG
    "${PROJECT_SOURCE_DIR}/configs/guest_gfx950_on_simulated_gfx942.json"
)
set(RJ_HIP_TEST_ARCH
    "gfx950"
    CACHE STRING
    "GPU ISA used to build basic HIP smoke tests"
)
set(RJ_HIP_TEST_CONFIG
    "${RJ_CDNA4_KMD_CONFIG}"
    CACHE FILEPATH
    "rocjitsu config used by basic HIP smoke tests"
)
get_filename_component(RJ_CDNA4_KMD_CONFIG_NAME "${RJ_CDNA4_KMD_CONFIG}" NAME)
get_filename_component(RJ_CDNA3_KMD_CONFIG_NAME "${RJ_CDNA3_KMD_CONFIG}" NAME)
get_filename_component(RJ_CDNA2_KMD_CONFIG_NAME "${RJ_CDNA2_KMD_CONFIG}" NAME)
get_filename_component(RJ_RDNA4_KMD_CONFIG_NAME "${RJ_RDNA4_KMD_CONFIG}" NAME)
get_filename_component(
    RJ_CDNA4_TO_CDNA3_SIM_DBT_CONFIG_NAME
    "${RJ_CDNA4_TO_CDNA3_SIM_DBT_CONFIG}"
    NAME
)
get_filename_component(RJ_HIP_TEST_CONFIG_NAME "${RJ_HIP_TEST_CONFIG}" NAME)
set(RJ_CLI "$<TARGET_FILE:rocjitsu_bin>")

if(TARGET rocjitsu_test_bin)
    # Only the test launcher and its preload library link the shutdown probe.
    target_sources(rocjitsu_test_bin PRIVATE fixtures/shutdown_provider.cpp)
    target_sources(
        rocjitsu_test_interposer
        PRIVATE fixtures/shutdown_provider.cpp
    )
    set_property(
        TEST PythonApiTest
        APPEND
        PROPERTY
            ENVIRONMENT "RJ_SHUTDOWN_LAUNCHER=$<TARGET_FILE:rocjitsu_test_bin>"
    )
    set(RJ_PROVIDER_SHUTDOWN_TEST
        ${Python3_EXECUTABLE}
        ${CMAKE_CURRENT_SOURCE_DIR}/test_provider_shutdown.py
        $<TARGET_FILE:rocjitsu_test_bin>
    )
    rj_add_test(
        NAME ProviderShutdownTest.FailedDaemon
        COMMAND ${RJ_PROVIDER_SHUTDOWN_TEST} ${RJ_CDNA4_KMD_CONFIG} --failed-daemon
    )
    if(ROCJITSU_ENABLE_VFIO)
        rj_add_test(
            NAME ProviderShutdownTest.Vfio
            COMMAND
                ${RJ_PROVIDER_SHUTDOWN_TEST}
                ${PROJECT_SOURCE_DIR}/configs/gfx1250_mi455x.json --vfio
        )
    endif()
endif()

rj_add_test(
    REQUIRES_INTERPOSER
    NAME "EffectiveConfigTest.ReadsNativeLaunchConfigHandoff"
    COMMAND
        ${RJ_CLI}
        --config
        ${PROJECT_SOURCE_DIR}/configs/gfx942_cdna3.json
        --cpu-thread-budget
        4
        --wait-checking=off
        --component-config compute_unit:gws_wait_limit=1000
        --component-config=compute_unit:gws_wait_limit=999,memory_wait_diagnostics=warn
        --
        $<TARGET_FILE:rocjitsu_tests>
        --gtest_filter=EffectiveConfigTest.ReadsNativeLaunchConfigHandoff
    WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}
    TIMEOUT 60
    INSTALL_COMMAND
        "\${RJ_INSTALLED_BINDIR}/rocjitsu"
        "--config"
        "\${RJ_INSTALLED_CONFIG_DIR}/gfx942_cdna3.json"
        "--cpu-thread-budget"
        "4"
        "--wait-checking=off"
        "--component-config" "compute_unit:gws_wait_limit=1000"
        "--component-config=compute_unit:gws_wait_limit=999,memory_wait_diagnostics=warn"
        "--"
        "bin/rocjitsu_tests"
        "--gtest_filter=EffectiveConfigTest.ReadsNativeLaunchConfigHandoff"
)

rj_add_test(
    REQUIRES_INTERPOSER
    NAME "EffectiveConfigTest.ReadsSelectedNodeLaunchConfigHandoff"
    COMMAND
        ${RJ_CLI}
        --config
        ${CMAKE_CURRENT_SOURCE_DIR}/fixtures/fabric_node_projection.json
        --node
        tray7
        --cpu-thread-budget
        4
        --
        $<TARGET_FILE:rocjitsu_tests>
        --gtest_filter=EffectiveConfigTest.ReadsSelectedNodeLaunchConfigHandoff
    WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}
    TIMEOUT 60
)

rj_add_test(
    REQUIRES_INTERPOSER
    NAME "SystemGraphTest.DaemonStartsSelectedNode"
    COMMAND
        ${Python3_EXECUTABLE}
        ${CMAKE_CURRENT_SOURCE_DIR}/scripts/run_with_runtime_directory.py
        ${RJ_CLI}
        --daemon
        --config
        ${CMAKE_CURRENT_SOURCE_DIR}/fixtures/fabric_node_projection.json
        --node
        tray7
        --
        /bin/true
    WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}
    TIMEOUT 60
)

function(rj_detect_kfd_gfx_target_versions out_var)
    set(_versions)
    foreach(
        _nodes_dir
        IN
        ITEMS
            "/sys/devices/virtual/kfd/kfd/topology/nodes"
            "/sys/class/kfd/kfd/topology/nodes"
    )
        if(NOT IS_DIRECTORY "${_nodes_dir}")
            continue()
        endif()

        file(GLOB _node_dirs LIST_DIRECTORIES true "${_nodes_dir}/*")
        foreach(_node_dir IN LISTS _node_dirs)
            if(NOT IS_DIRECTORY "${_node_dir}")
                continue()
            endif()
            if(NOT EXISTS "${_node_dir}/properties")
                continue()
            endif()

            # DBT guest configs name a concrete host ISA. Read KFD topology at
            # configure time so hardware-backed tests are not registered on
            # hosts where /dev/kfd exists but the required ISA is absent.
            file(READ "${_node_dir}/properties" _properties)
            if(_properties MATCHES "(^|[\r\n])gfx_target_version[ \t]+([0-9]+)")
                list(APPEND _versions "${CMAKE_MATCH_2}")
            endif()
        endforeach()
    endforeach()
    if(_versions)
        list(REMOVE_DUPLICATES _versions)
    endif()
    set(${out_var} "${_versions}" PARENT_SCOPE)
endfunction()

rj_detect_kfd_gfx_target_versions(RJ_KFD_GFX_TARGET_VERSIONS)
set(RJ_HAS_KFD_DEVICE FALSE)
if(EXISTS "/dev/kfd")
    set(RJ_HAS_KFD_DEVICE TRUE)
endif()
set(RJ_HAS_GFX1201_GPU FALSE)
if("120001" IN_LIST RJ_KFD_GFX_TARGET_VERSIONS)
    set(RJ_HAS_GFX1201_GPU TRUE)
endif()

set(RJ_SANITIZER_PRELOAD_PREFIX "")
if(RJ_ASAN_SHARED_LIBRARY)
    set(RJ_SANITIZER_PRELOAD_PREFIX "${RJ_ASAN_SHARED_LIBRARY}:")
elseif(RJ_TSAN_SHARED_LIBRARY)
    set(RJ_SANITIZER_PRELOAD_PREFIX "${RJ_TSAN_SHARED_LIBRARY}:")
endif()

add_library(topology_probe_preload SHARED topology_probe_preload_test.cpp)
rj_configure_target(topology_probe_preload TEST)
target_link_libraries(topology_probe_preload PRIVATE ${CMAKE_DL_LIBS})
add_test(
    NAME RocjitsuTopologyProbeCliTest
    COMMAND
        ${CMAKE_COMMAND} -E env RJ_ROCJITSU=$<TARGET_FILE:rocjitsu_bin>
        RJ_DBT_CONFIG=${PROJECT_SOURCE_DIR}/configs/guest_gfx950_on_gfx942.json
        "RJ_TOPOLOGY_PRELOAD=${RJ_SANITIZER_PRELOAD_PREFIX}$<TARGET_FILE:topology_probe_preload>"
        ${Python3_EXECUTABLE} -B
        ${CMAKE_CURRENT_SOURCE_DIR}/tools/test_topology_probe_cli.py -v
)

# ROCr retains process-global allocations after HIP and DBT guest processes
# exit. DBT guests additionally need the ASan shadow gap unprotected so ROCr can
# reserve its contiguous SVM aperture. TSan cannot observe the shutdown of
# ROCr's process-lifetime worker
# in short-lived DBT guests. Keep each compatibility override scoped to the
# affected clients so the rest of each sanitizer suite retains full checking.
set(RJ_HIP_ASAN_ENV)
set(RJ_DBT_GUEST_ASAN_ENV)
set(RJ_DBT_GUEST_TSAN_ENV)
set(RJ_HIP_TSAN_ENV)
set(RJ_HIP_TSAN_INSTALL_ENV)
if(RJ_ENABLE_ASAN)
    set(RJ_HIP_ASAN_ENV "ASAN_OPTIONS=detect_leaks=0")
    set(RJ_DBT_GUEST_ASAN_ENV
        "ASAN_OPTIONS=protect_shadow_gap=0:detect_leaks=0"
    )
endif()
if(RJ_ENABLE_TSAN)
    set(RJ_DBT_GUEST_TSAN_ENV
        "TSAN_OPTIONS=suppressions=${CMAKE_CURRENT_SOURCE_DIR}/tsan_rocr_thread.supp"
    )
    set(RJ_HIP_TSAN_ENV
        "TSAN_OPTIONS=suppressions=${CMAKE_CURRENT_SOURCE_DIR}/tsan_hip_runtime.supp"
    )
    set(RJ_HIP_TSAN_INSTALL_ENV
        "TSAN_OPTIONS=suppressions=tsan_hip_runtime.supp"
    )
endif()

set(RJ_KMD_PRELOAD_ENV
    "LD_PRELOAD=${RJ_SANITIZER_PRELOAD_PREFIX}$<TARGET_FILE:rocjitsu_shared>"
    "RJ_CONFIG=${PROJECT_SOURCE_DIR}/configs/gfx950_mi350x.json"
)

add_executable(guest_kfd_test guest_kfd_test.cpp)
target_include_directories(
    guest_kfd_test
    PRIVATE ${PROJECT_SOURCE_DIR}/lib/rocjitsu/include
)
target_link_libraries(guest_kfd_test PRIVATE Threads::Threads GTest::gtest_main)
rj_configure_target(guest_kfd_test TEST)
add_dependencies(guest_kfd_test rocjitsu_bin rocjitsu_shared rocjitsu_hooks)
rj_add_test(
    REQUIRES_INTERPOSER
    NAME "GuestKfdFailureTest.NonexistentSimulatorConfigFailsCleanly"
    COMMAND
        ${RJ_CLI}
        --config
        ${RJ_CDNA3_KMD_CONFIG}
        --
        $<TARGET_FILE:guest_kfd_test>
        --gtest_filter=GuestKfdFailureTest.NonexistentSimulatorConfigFailsCleanly
    WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}
    TIMEOUT 60
    INSTALL_COMMAND
        "\${RJ_INSTALLED_BINDIR}/rocjitsu"
        "--config"
        "\${RJ_INSTALLED_CONFIG_DIR}/${RJ_CDNA3_KMD_CONFIG_NAME}"
        "--"
        "bin/guest_kfd_test"
        "--gtest_filter=GuestKfdFailureTest.NonexistentSimulatorConfigFailsCleanly"
)
rj_add_test(
    REQUIRES_INTERPOSER
    NAME "GuestKfdFailureTest.SimulatorHostIsaMismatchFailsCleanly"
    COMMAND
        ${RJ_CLI}
        --config
        ${RJ_CDNA3_KMD_CONFIG}
        --
        $<TARGET_FILE:guest_kfd_test>
        --gtest_filter=GuestKfdFailureTest.SimulatorHostIsaMismatchFailsCleanly
    WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}
    TIMEOUT 60
    INSTALL_COMMAND
        "\${RJ_INSTALLED_BINDIR}/rocjitsu"
        "--config"
        "\${RJ_INSTALLED_CONFIG_DIR}/${RJ_CDNA3_KMD_CONFIG_NAME}"
        "--"
        "bin/guest_kfd_test"
        "--gtest_filter=GuestKfdFailureTest.SimulatorHostIsaMismatchFailsCleanly"
)
rj_add_test(
    REQUIRES_INTERPOSER
    NAME "GuestKfdFailureTest.SimulatorOversizedLdsFailsCleanly"
    COMMAND
        ${RJ_CLI}
        --config
        ${RJ_CDNA3_KMD_CONFIG}
        --
        $<TARGET_FILE:guest_kfd_test>
        --gtest_filter=GuestKfdFailureTest.SimulatorOversizedLdsFailsCleanly
    WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}
    TIMEOUT 60
    INSTALL_COMMAND
        "\${RJ_INSTALLED_BINDIR}/rocjitsu"
        "--config"
        "\${RJ_INSTALLED_CONFIG_DIR}/${RJ_CDNA3_KMD_CONFIG_NAME}"
        "--"
        "bin/guest_kfd_test"
        "--gtest_filter=GuestKfdFailureTest.SimulatorOversizedLdsFailsCleanly"
)
rj_add_test(
    REQUIRES_INTERPOSER
    NAME "GuestKfdFailureTest.PathOnlyAutomaticDbtHandoffFailsClosed"
    COMMAND
        ${RJ_CLI}
        --config
        ${RJ_CDNA3_KMD_CONFIG}
        --
        $<TARGET_FILE:guest_kfd_test>
        --gtest_filter=GuestKfdFailureTest.PathOnlyAutomaticDbtHandoffFailsClosed
    WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}
    TIMEOUT 60
    INSTALL_COMMAND
        "\${RJ_INSTALLED_BINDIR}/rocjitsu"
        "--config"
        "\${RJ_INSTALLED_CONFIG_DIR}/${RJ_CDNA3_KMD_CONFIG_NAME}"
        "--"
        "bin/guest_kfd_test"
        "--gtest_filter=GuestKfdFailureTest.PathOnlyAutomaticDbtHandoffFailsClosed"
)
rj_add_test(
    REQUIRES_INTERPOSER
    NAME "GuestKfdConfigTest.ReadsRuntimeHandoffLargerThan4095Bytes"
    COMMAND
        ${RJ_CLI}
        --config
        ${RJ_CDNA3_KMD_CONFIG}
        --
        $<TARGET_FILE:guest_kfd_test>
        --gtest_filter=GuestKfdConfigTest.ReadsRuntimeHandoffLargerThan4095Bytes
    WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}
    TIMEOUT 60
    # The test skips when the runtime directory it is handed is already deeper than
    # the >4095-byte path it needs to build. Without this the skip would be reported
    # as a pass and the lost coverage would be invisible.
    SKIP_REGULAR_EXPRESSION "\\[  SKIPPED \\]"
    INSTALL_COMMAND
        "\${RJ_INSTALLED_BINDIR}/rocjitsu"
        "--config"
        "\${RJ_INSTALLED_CONFIG_DIR}/${RJ_CDNA3_KMD_CONFIG_NAME}"
        "--"
        "bin/guest_kfd_test"
        "--gtest_filter=GuestKfdConfigTest.ReadsRuntimeHandoffLargerThan4095Bytes"
)
# Pure harness logic: no guest device, so no launcher wrapper.
rj_add_test(
    NAME "GuestKfdConfigTest.LongPathHandoffSkipsWhenRuntimeDirIsTooDeep"
    COMMAND
        $<TARGET_FILE:guest_kfd_test>
        --gtest_filter=GuestKfdConfigTest.LongPathHandoffSkipsWhenRuntimeDirIsTooDeep
    WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}
    TIMEOUT 60
    INSTALL_COMMAND
        "bin/guest_kfd_test"
        "--gtest_filter=GuestKfdConfigTest.LongPathHandoffSkipsWhenRuntimeDirIsTooDeep"
)
if(RJ_HAS_GFX1201_GPU AND ROCJITSU_ENABLE_INTERPOSER)
    add_test(
        NAME
            "GuestKfdMultiprocessTest.ForkedChildrenRefuseGpuAndLeaveParentOverlayIntact"
        COMMAND
            ${RJ_CLI} --config
            ${PROJECT_SOURCE_DIR}/configs/guest_gfx950_on_gfx1201.json --
            $<TARGET_FILE:guest_kfd_test>
            --gtest_filter=GuestKfdMultiprocessTest.ForkedChildrenRefuseGpuAndLeaveParentOverlayIntact
        WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}
    )
    add_test(
        NAME "GuestKfdMultiprocessTest.ForkedChildCannotUseInheritedGuestDriver"
        COMMAND
            ${RJ_CLI} --config
            ${PROJECT_SOURCE_DIR}/configs/guest_gfx950_on_gfx1201.json --
            $<TARGET_FILE:guest_kfd_test>
            --gtest_filter=GuestKfdMultiprocessTest.ForkedChildCannotUseInheritedGuestDriver
        WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}
    )
    add_test(
        NAME "GuestKfdConcurrencyTest.ConcurrentOpenIoctlAndSysfsRedirect"
        COMMAND
            ${RJ_CLI} --config
            ${PROJECT_SOURCE_DIR}/configs/guest_gfx950_on_gfx1201.json --
            $<TARGET_FILE:guest_kfd_test>
            --gtest_filter=GuestKfdConcurrencyTest.ConcurrentOpenIoctlAndSysfsRedirect
        WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}
    )
    add_test(
        NAME "GuestKfdLifecycleTest.ReopensAfterLastClose"
        COMMAND
            ${RJ_CLI} --config
            ${PROJECT_SOURCE_DIR}/configs/guest_gfx950_on_gfx1201.json --
            $<TARGET_FILE:guest_kfd_test>
            --gtest_filter=GuestKfdLifecycleTest.ReopensAfterLastClose
        WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}
    )
    add_test(
        NAME "GuestKfdMemoryTest.GuestAllocationMmapOffsetIsRejected"
        COMMAND
            ${RJ_CLI} --config
            ${PROJECT_SOURCE_DIR}/configs/guest_gfx950_on_gfx1201.json --
            $<TARGET_FILE:guest_kfd_test>
            --gtest_filter=GuestKfdMemoryTest.GuestAllocationMmapOffsetIsRejected
        WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}
    )
    add_test(
        NAME "GuestKfdFdReuseTest.OverwritingHiddenRealFdKeepsRoutingCorrect"
        COMMAND
            ${RJ_CLI} --config
            ${PROJECT_SOURCE_DIR}/configs/guest_gfx950_on_gfx1201.json --
            $<TARGET_FILE:guest_kfd_test>
            --gtest_filter=GuestKfdFdReuseTest.OverwritingHiddenRealFdKeepsRoutingCorrect
        WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}
    )
    set_tests_properties(
        "GuestKfdMultiprocessTest.ForkedChildrenRefuseGpuAndLeaveParentOverlayIntact"
        "GuestKfdMultiprocessTest.ForkedChildCannotUseInheritedGuestDriver"
        "GuestKfdConcurrencyTest.ConcurrentOpenIoctlAndSysfsRedirect"
        "GuestKfdLifecycleTest.ReopensAfterLastClose"
        "GuestKfdMemoryTest.GuestAllocationMmapOffsetIsRejected"
        "GuestKfdFdReuseTest.OverwritingHiddenRealFdKeepsRoutingCorrect"
        PROPERTIES TIMEOUT 60 SKIP_REGULAR_EXPRESSION "\\[  SKIPPED \\]"
    )
    foreach(
        _guest_kfd_test
        IN
        ITEMS
            "GuestKfdMultiprocessTest.ForkedChildrenRefuseGpuAndLeaveParentOverlayIntact"
            "GuestKfdMultiprocessTest.ForkedChildCannotUseInheritedGuestDriver"
            "GuestKfdConcurrencyTest.ConcurrentOpenIoctlAndSysfsRedirect"
            "GuestKfdLifecycleTest.ReopensAfterLastClose"
            "GuestKfdMemoryTest.GuestAllocationMmapOffsetIsRejected"
            "GuestKfdFdReuseTest.OverwritingHiddenRealFdKeepsRoutingCorrect"
    )
        rj_set_default_runtime_dir("${_guest_kfd_test}")
    endforeach()
    message(
        STATUS
        "GuestKfd DBT guest tests enabled (gfx1201 host GPU detected)"
    )
else()
    message(
        STATUS
        "GuestKfd DBT guest tests built but NOT registered with CTest "
        "(no gfx1201 KFD host GPU)"
    )
endif()

add_executable(
    hsa_hooks_unit_test
    dbt/hsa_hooks_unit_test.cpp
    dbt/sidecar_registry_test.cpp
    ${PROJECT_SOURCE_DIR}/lib/rocjitsu/src/rocjitsu/hooks/sidecar_registry.cpp
)
rj_add_test_path(hsa_hooks_unit_test RJ_HOOK_UNIT_CONFIG_PATH "${PROJECT_SOURCE_DIR}/configs/guest_gfx950_on_gfx1201.json")
target_include_directories(
    hsa_hooks_unit_test
    PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}
        ${PROJECT_SOURCE_DIR}/lib/rocjitsu/include
        ${PROJECT_SOURCE_DIR}/lib/rocjitsu/src
        ${PROJECT_BINARY_DIR}/include
        ${GENERATED_DIR}
)
target_link_libraries(
    hsa_hooks_unit_test
    PRIVATE
        # Test-only hook variant: same objects as rocjitsu_hooks plus the
        # exported rj_hsa_dbt_set_topology_nodes_root_for_test seam.
        rocjitsu_hooks_testing
        rocjitsu_hsa_tools_headers
        rocjitsu_dbt_internal
        GTest::gtest_main
)
rj_configure_target(hsa_hooks_unit_test TEST)
if(RJ_ENABLE_ASAN AND CMAKE_CXX_COMPILER_ID MATCHES "Clang")
    # Clang's ASan global metadata reports duplicate internal constants before
    # this hook-linked test can reach GoogleTest discovery.
    target_compile_options(hsa_hooks_unit_test PRIVATE -mllvm -asan-globals=0)
endif()
gtest_discover_tests(hsa_hooks_unit_test TEST_FILTER "*")

if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
    add_dependencies(hsa_hooks_unit_test rocjitsu_hooks)
    add_test(
        NAME HsaHooksAbi.SymbolBoundary
        COMMAND
            ${CMAKE_COMMAND} -DNM=${CMAKE_NM}
            -DHOOK_LIBRARY=$<TARGET_FILE:rocjitsu_hooks>
            -DTEST_HOOK_LIBRARY=$<TARGET_FILE:rocjitsu_hooks_testing> -P
            ${CMAKE_CURRENT_SOURCE_DIR}/check_hsa_hooks_symbols.cmake
    )
endif()

if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
    add_executable(
        hsa_hotswap_rocjitsu_unit_test
        dbt/hsa_hotswap_rocjitsu_unit_test.cpp
    )
    target_include_directories(
        hsa_hotswap_rocjitsu_unit_test
        PRIVATE
            ${CMAKE_CURRENT_SOURCE_DIR}
            ${PROJECT_SOURCE_DIR}/lib/rocjitsu/include
            ${PROJECT_SOURCE_DIR}/lib/rocjitsu/src
    )
    target_link_libraries(
        hsa_hotswap_rocjitsu_unit_test
        PRIVATE
            hsa_hotswap_rocjitsu_testable
            rocjitsu_hsa_tools_headers
            GTest::gtest_main
    )
    if(HAS_GFX1250_DBT_FIXTURE)
        rj_add_test_path(
            hsa_hotswap_rocjitsu_unit_test
            GFX1250_B0_TO_A0_FIXTURE
            "${KERNEL_OUTPUT_DIR}/relocation_function_table_dispatch_gfx1250.hsaco"
        )
        add_dependencies(
            hsa_hotswap_rocjitsu_unit_test
            probe_relocation_function_table_dispatch_gfx1250
        )
        # The pre-translated tier is filled by a separate program and read by the
        # hook. Running the real tool is the only way to test that the two agree
        # on a key; writing entries through a test seam would exercise the hook's
        # own derivation twice and prove nothing about the pair.
        rj_add_test_path(hsa_hotswap_rocjitsu_unit_test RJ_PRETRANSLATE_TOOL "$<TARGET_FILE:rj_pretranslate>")
        add_dependencies(hsa_hotswap_rocjitsu_unit_test rj_pretranslate)
    endif()
    rj_configure_target(hsa_hotswap_rocjitsu_unit_test TEST)
    gtest_discover_tests(hsa_hotswap_rocjitsu_unit_test TEST_FILTER "*")

    # Compiles the translation store as a plain DBT component rather than
    # reaching it through a hook, which is how a second consumer would use it.
    add_executable(
        translation_store_test
        dbt/translation_store_test.cpp
        ${PROJECT_SOURCE_DIR}/lib/rocjitsu/src/rocjitsu/code/dbt/translation_store.cpp
    )
    target_include_directories(
        translation_store_test
        PRIVATE
            ${CMAKE_CURRENT_SOURCE_DIR}
            ${PROJECT_SOURCE_DIR}/lib/rocjitsu/include
            ${PROJECT_SOURCE_DIR}/lib/rocjitsu/src
    )
    target_compile_definitions(
        translation_store_test
        PRIVATE RJ_TRANSLATION_STORE_TEST_HOOKS
    )
    # The store keys entries on this note and disables itself without it.
    target_link_options(translation_store_test PRIVATE "LINKER:--build-id=sha1")
    target_link_libraries(
        translation_store_test
        PRIVATE util GTest::gtest_main ${CMAKE_DL_LIBS}
    )
    rj_configure_target(translation_store_test TEST)
    gtest_discover_tests(translation_store_test TEST_FILTER "*")

    # One source, two modules differing only in build id -- which is what a
    # rebuilt translator is. Entries written against one must be invisible to the
    # other, and no single binary can show that: the store derives identity from
    # the module containing an address, so two identities need two modules.
    #
    # The ids are fixed rather than content-derived so this stays a test of the
    # store rather than of the linker. Content-derived ids would also differ, but
    # only incidentally, and would churn whenever either file was touched.
    foreach(_probe_suffix a b)
        set(_probe rj_translator_build_probe_${_probe_suffix})
        add_library(${_probe} MODULE dbt/translator_build_probe.cpp)
        rj_configure_target(${_probe} TEST)
        rj_add_test_path(translation_store_test RJ_TRANSLATOR_PROBE_${_probe_suffix} "$<TARGET_FILE:${_probe}>")
        add_dependencies(translation_store_test ${_probe})
    endforeach()
    target_link_options(
        rj_translator_build_probe_a
        PRIVATE "LINKER:--build-id=0xaaaaaaaaaaaaaaaa"
    )
    target_link_options(
        rj_translator_build_probe_b
        PRIVATE "LINKER:--build-id=0xbbbbbbbbbbbbbbbb"
    )
endif()

if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
    add_library(operand_delegate_probe MODULE operand_delegate_probe.cpp)
    target_link_libraries(operand_delegate_probe PRIVATE util simdojo_headers)
    rj_configure_target(operand_delegate_probe LIB)
    # The probe enters the executable's delegate scope without linking another
    # simulator image. Keep the export limited to that shared state accessor.
    target_link_options(
        rocjitsu_tests
        PRIVATE
            "LINKER:--export-dynamic-symbol=_ZN8rocjitsu21ScopedOperandDelegate12active_countEv"
    )
    if(RJ_ENABLE_UBSAN AND RJ_UBSAN_VPTR)
        # Header-only operand access must not reference the simulator's hidden RTTI.
        target_compile_options(
            operand_delegate_probe
            PRIVATE -fno-sanitize=vptr
        )
    endif()
    add_dependencies(rocjitsu_tests operand_delegate_probe)
    rj_add_test_path(rocjitsu_tests RJ_OPERAND_DELEGATE_PROBE_MODULE "$<TARGET_FILE_NAME:operand_delegate_probe>")
    if(RJ_INSTALL_TESTS)
        install(
            TARGETS operand_delegate_probe
            LIBRARY DESTINATION ${RJ_INSTALL_TEST_BIN_DIR}
        )
    endif()
endif()

# --- Interposer loader initialization regression tests ---

if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
    # A C API client can load the default library without using its interposer.
    # Keep this executable independent to exercise client release and exit.
    add_executable(library_lifecycle_test library_lifecycle_test.cpp)
    target_link_libraries(library_lifecycle_test PRIVATE ${CMAKE_DL_LIBS})
    target_include_directories(
        library_lifecycle_test
        PRIVATE ${PROJECT_SOURCE_DIR}/lib/rocjitsu/include
    )
    rj_configure_target(library_lifecycle_test TEST)
    add_dependencies(library_lifecycle_test rocjitsu_shared)
    foreach(_visibility IN ITEMS local global)
        add_test(
            NAME RocjitsuLibraryLifecycle.${_visibility}
            COMMAND
                library_lifecycle_test $<TARGET_FILE:rocjitsu_shared>
                ${_visibility}
        )
    endforeach()

    add_executable(standalone_plugin_abi_test standalone_plugin_abi_test.cpp)
    # Keep this loader independent of core objects and librocjitsu.so so they
    # cannot hide unresolved simulator symbols in the standalone module.
    target_link_libraries(
        standalone_plugin_abi_test
        PRIVATE util simdojo_headers ${CMAKE_DL_LIBS}
    )
    rj_configure_target(standalone_plugin_abi_test TEST)
    add_dependencies(standalone_plugin_abi_test rocjitsu_plugin_race_so)
    add_test(
        NAME ExecutionPluginAbi.StandaloneRaceModuleLoads
        COMMAND
            standalone_plugin_abi_test $<TARGET_FILE:rocjitsu_plugin_race_so>
            race
    )

    # Keep inline register accessors in a separate DSO without linking core
    # objects into it, so missing exports cannot be hidden by static linkage.
    add_library(register_observer_probe MODULE register_observer_probe.cpp)
    target_link_libraries(
        register_observer_probe
        PRIVATE util simdojo_headers rj_arith_headers rocjitsu_host_arrays
    )
    rj_configure_target(register_observer_probe LIB)

    add_executable(register_observer_abi_test register_observer_abi_test.cpp)
    target_link_libraries(register_observer_abi_test PRIVATE ${CMAKE_DL_LIBS})
    rj_configure_target(register_observer_abi_test TEST)
    add_dependencies(
        register_observer_abi_test
        register_observer_probe
        rocjitsu_shared
    )
    add_test(
        NAME ExecutionPluginAbi.RegisterAccessModuleLoads
        COMMAND
            register_observer_abi_test $<TARGET_FILE:rocjitsu_shared>
            $<TARGET_FILE:register_observer_probe>
    )

    if(CMAKE_NM)
        add_test(
            NAME RocjitsuLibraryAbi.PrivateRegisterAccessors
            COMMAND
                ${CMAKE_COMMAND} -DNM=${CMAKE_NM}
                -DLIBRARY=$<TARGET_FILE:rocjitsu_shared>
                -DVPTR=$<AND:$<BOOL:${RJ_ENABLE_UBSAN}>,$<BOOL:${RJ_UBSAN_VPTR}>>
                -P
                ${CMAKE_CURRENT_SOURCE_DIR}/check_private_register_exports.cmake
        )
    endif()

    if(TARGET rocjitsu_embed)
        add_dependencies(register_observer_abi_test rocjitsu_embed)
        add_test(
            NAME ExecutionPluginAbi.EmbedRegisterAccessModuleLoads
            COMMAND
                register_observer_abi_test $<TARGET_FILE:rocjitsu_embed>
                $<TARGET_FILE:register_observer_probe>
        )

        # Model a plugin that resolves register-read observers from the
        # embedding image. Its DT_NEEDED edge reproduces the loader cycle that
        # explicit-host plugin ownership must break before dlclose.
        add_library(
            register_reader_plugin
            MODULE
            register_reader_plugin_test.cpp
        )
        set_target_properties(
            register_reader_plugin
            PROPERTIES OUTPUT_NAME rocjitsu_plugin_register-reader
        )
        target_link_libraries(
            register_reader_plugin
            PRIVATE
                rocjitsu_embed
                util
                simdojo_headers
                rj_arith_headers
                rocjitsu_host_arrays
        )
        rj_configure_target(register_reader_plugin LIB)

        add_executable(
            vm_embedding_plugin_lifecycle_test
            vm_embedding_plugin_lifecycle_test.cpp
        )
        target_link_libraries(
            vm_embedding_plugin_lifecycle_test
            PRIVATE ${CMAKE_DL_LIBS}
        )
        target_include_directories(
            vm_embedding_plugin_lifecycle_test
            PRIVATE ${PROJECT_SOURCE_DIR}/lib/rocjitsu/include
        )
        rj_configure_target(vm_embedding_plugin_lifecycle_test TEST)
        add_dependencies(
            vm_embedding_plugin_lifecycle_test
            register_reader_plugin
            rocjitsu_embed
        )
        add_test(
            NAME VmEmbeddingApi.RegisterReaderPluginLifecycle
            COMMAND
                vm_embedding_plugin_lifecycle_test $<TARGET_FILE:rocjitsu_embed>
                $<TARGET_FILE:register_reader_plugin>
                ${CMAKE_CURRENT_SOURCE_DIR}/race-detector/race_test_config.json
        )
    endif()

    # Compile as C and link only the shared library's public ABI.
    add_executable(code_target_c_api_test code/target_api_c_test.c)
    target_link_libraries(code_target_c_api_test PRIVATE rocjitsu_shared)
    target_include_directories(
        code_target_c_api_test
        PRIVATE ${PROJECT_SOURCE_DIR}/lib/rocjitsu/include
    )
    set_target_properties(code_target_c_api_test PROPERTIES C_STANDARD 11)
    rj_configure_target(code_target_c_api_test WARNINGS)
    add_test(NAME CodeTargetCApi.CClient COMMAND code_target_c_api_test)

    add_executable(vm_config_c_api_test vm_config_c_api_test.c)
    target_link_libraries(vm_config_c_api_test PRIVATE rocjitsu_shared)
    if(RJ_ENABLE_UBSAN AND RJ_UBSAN_VPTR)
        # Compile the consumer as C, but link the C++ runtime needed by the
        # instrumented library's vptr checks.
        set_target_properties(
            vm_config_c_api_test
            code_target_c_api_test
            PROPERTIES LINKER_LANGUAGE CXX
        )
    endif()
    target_include_directories(
        vm_config_c_api_test
        PRIVATE ${PROJECT_SOURCE_DIR}/lib/rocjitsu/include
    )
    rj_configure_target(vm_config_c_api_test WARNINGS)
    add_test(
        NAME VmConfigCApi
        COMMAND
            vm_config_c_api_test
            ${CMAKE_CURRENT_SOURCE_DIR}/race-detector/race_test_config.json
    )
    # An installed ROCm SDK may provide an older library with the same SONAME.
    set_tests_properties(
        CodeTargetCApi.CClient
        VmConfigCApi
        PROPERTIES
            ENVIRONMENT_MODIFICATION
                "LD_LIBRARY_PATH=path_list_prepend:$<TARGET_FILE_DIR:rocjitsu_shared>"
    )

    # Resolve only public C symbols through RTLD_LOCAL. Linking simulator
    # objects here would hide whether an ordinary embedder can map its handles.
    add_executable(vm_shared_memory_api_test vm_shared_memory_api_test.cpp)
    target_link_libraries(
        vm_shared_memory_api_test
        PRIVATE GTest::gtest_main ${CMAKE_DL_LIBS}
    )
    rj_configure_target(vm_shared_memory_api_test TEST)
    rj_add_test_path(
        vm_shared_memory_api_test
        RJ_VM_API_LIBRARY
        "$<TARGET_FILE:rocjitsu_shared>"
    )
    rj_add_test_path(
        vm_shared_memory_api_test
        RJ_VM_API_CONFIG
        "${CMAKE_CURRENT_SOURCE_DIR}/race-detector/race_test_config.json"
    )
    add_dependencies(vm_shared_memory_api_test rocjitsu_shared rocjitsu_memory)
    foreach(_backing IN ITEMS native zero-hard-limit)
        foreach(_process IN ITEMS default explicit)
            set(_mapping_env)
            if(_backing STREQUAL "zero-hard-limit")
                list(APPEND _mapping_env RJ_TEST_HARD_ZERO=1)
            endif()
            if(_process STREQUAL "explicit")
                list(APPEND _mapping_env RJ_TEST_EXPLICIT_PROCESS=1)
            endif()
            add_test(
                NAME VmSharedMemoryApi.${_backing}.${_process}
                COMMAND
                    ${CMAKE_COMMAND} -E env --unset=LD_PRELOAD
                    --unset=RJ_TEST_FORCE_TOKEN_BACKING
                    --unset=RJ_TEST_HARD_ZERO --unset=RJ_TEST_EXPLICIT_PROCESS
                    ${_mapping_env} $<TARGET_FILE:vm_shared_memory_api_test>
            )
        endforeach()
    endforeach()

    if(NOT ROCJITSU_ENABLE_INTERPOSER AND NOT RJ_ENABLE_HOST_FAULT_RECOVERY)
        set(_embedding_library rocjitsu_shared)
        set(_embedding_keeper_subdirectory rocjitsu)
    elseif(TARGET rocjitsu_embed)
        set(_embedding_library rocjitsu_embed)
        set(_embedding_keeper_subdirectory rocjitsu-embed)
    endif()
    if(_embedding_library)
        add_executable(vm_embedding_api_test vm_embedding_api_test.cpp)
        target_link_libraries(
            vm_embedding_api_test
            PRIVATE GTest::gtest_main ${CMAKE_DL_LIBS}
        )
        rj_configure_target(vm_embedding_api_test TEST)
        rj_add_test_path(
            vm_embedding_api_test
            RJ_VM_API_LIBRARY
            "$<TARGET_FILE:${_embedding_library}>"
        )
        rj_add_test_path(
            vm_embedding_api_test
            RJ_VM_API_MEMORY_HELPER
            "$<TARGET_FILE:rocjitsu_memory>"
        )
        file(
            RELATIVE_PATH
            _rj_embedding_keeper_install_path
            "${CMAKE_INSTALL_FULL_LIBDIR}"
            "${CMAKE_INSTALL_FULL_LIBEXECDIR}/${_embedding_keeper_subdirectory}/rocjitsu-memory"
        )
        rj_add_test_path(
            vm_embedding_api_test
            RJ_VM_API_KEEPER_INSTALL_PATH
            "${_rj_embedding_keeper_install_path}"
        )
        rj_add_test_path(
            vm_embedding_api_test
            RJ_VM_API_PLUGIN_LIBRARY
            "$<TARGET_FILE:rocjitsu_plugin_instruction-mix_so>"
        )
        rj_add_test_path(
            vm_embedding_api_test
            RJ_VM_API_DECOY_PLUGIN_LIBRARY
            "$<TARGET_FILE:plugin_loader_fixture_missing>"
        )
        add_dependencies(
            vm_embedding_api_test
            ${_embedding_library}
            plugin_loader_fixture_missing
            rocjitsu_memory
            rocjitsu_plugin_instruction-mix_so
        )
        gtest_discover_tests(
            vm_embedding_api_test
            TEST_FILTER "*-VmPreloadApi.*"
            PROPERTIES
                ENVIRONMENT "LD_PRELOAD="
                ENVIRONMENT_MODIFICATION
                    "LD_LIBRARY_PATH=path_list_prepend:$<TARGET_FILE_DIR:rocjitsu_plugin_instruction-mix_so>"
                TIMEOUT 30
        )
        if(ROCJITSU_ENABLE_INTERPOSER)
            add_dependencies(vm_embedding_api_test rocjitsu_shared)
            rj_add_test(
                REQUIRES_INTERPOSER
                NAME VmPreloadApi.ConcurrentPluginLoadsRetainLibraryReferences
                COMMAND
                    $<TARGET_FILE:vm_embedding_api_test>
                    --gtest_filter=VmPreloadApi.ConcurrentPluginLoadsRetainLibraryReferences
                ENVIRONMENT
                    "LD_PRELOAD=${RJ_SANITIZER_PRELOAD_PREFIX}$<TARGET_FILE:rocjitsu_shared>"
                    "RJ_VM_API_LIBRARY_OVERRIDE=$<TARGET_FILE:rocjitsu_shared>"
                TIMEOUT 30
            )
        endif()
        if(TARGET rocjitsu_embed)
            add_test(
                NAME VmEmbeddingApi.RelocatedComponentLifecycle
                COMMAND
                    ${CMAKE_COMMAND} "-DTEST_CMAKE_COMMAND=${CMAKE_COMMAND}"
                    "-DTEST_BUILD_DIR=${PROJECT_BINARY_DIR}"
                    "-DTEST_PREFIX=${CMAKE_CURRENT_BINARY_DIR}/relocated-embed-component"
                    "-DTEST_LIBRARY_RELDIR=${CMAKE_INSTALL_LIBDIR}"
                    "-DTEST_LIBRARY_NAME=$<TARGET_FILE_NAME:rocjitsu_embed>"
                    "-DTEST_HELPER_RELPATH=${CMAKE_INSTALL_LIBEXECDIR}/rocjitsu-embed/rocjitsu-memory"
                    "-DTEST_EXECUTABLE=$<TARGET_FILE:vm_embedding_api_test>" -P
                    ${CMAKE_CURRENT_SOURCE_DIR}/vm_embedding_relocated_install_test.cmake
            )
            set_tests_properties(
                VmEmbeddingApi.RelocatedComponentLifecycle
                PROPERTIES RUN_SERIAL TRUE TIMEOUT 60
            )
        endif()
    endif()
endif()

add_library(early_mmap_preload SHARED early_mmap_preload_test.cpp)
rj_configure_target(early_mmap_preload TEST)
add_dependencies(early_mmap_preload rocjitsu_shared)

add_executable(early_mmap_driver early_mmap_driver_test.cpp)
rj_configure_target(early_mmap_driver TEST)

if(RJ_INSTALL_TESTS)
    rj_install_test_target(early_mmap_driver)
    install(
        TARGETS early_mmap_preload
        LIBRARY DESTINATION ${RJ_INSTALL_TEST_BIN_DIR}
    )
endif()

# Keep rocjitsu before early_mmap_preload in LD_PRELOAD (after any shared
# sanitizer runtimes). The loader maps rocjitsu first, but runs
# early_mmap_preload's constructor before init_interposer(). That constructor
# calls mmap/munmap early enough to exercise the pre-init fallback; verifying the
# exact path directly would require adding observable test state to the
# interposer.
rj_add_test(
    REQUIRES_INTERPOSER
    NAME "InterposerTest.EarlyMmapBeforeRocjitsuConstructor"
    COMMAND $<TARGET_FILE:early_mmap_driver>
    ENVIRONMENT
        "LD_PRELOAD=${RJ_SANITIZER_PRELOAD_PREFIX}$<TARGET_FILE:rocjitsu_shared>:$<TARGET_FILE:early_mmap_preload>"
    INSTALL_COMMAND "bin/early_mmap_driver"
    INSTALL_ENVIRONMENT
        "LD_PRELOAD=${RJ_SANITIZER_PRELOAD_PREFIX}\${RJ_INSTALLED_LIBDIR}/${CMAKE_SHARED_LIBRARY_PREFIX}rocjitsu${CMAKE_SHARED_LIBRARY_SUFFIX}:bin/${CMAKE_SHARED_LIBRARY_PREFIX}early_mmap_preload${CMAKE_SHARED_LIBRARY_SUFFIX}"
)

# hsa_init() under the interposer must not call into the runtime before it
# holds a reference. The fake runtime, preloaded after rocjitsu, frees the
# runtime on another thread's last hsa_shut_down() inside that window.
add_library(hsa_init_race_fake_runtime SHARED hsa_init_race_fake_runtime.cpp)
target_link_libraries(
    hsa_init_race_fake_runtime
    PRIVATE rocm_runtime::runtime_headers
)
rj_configure_target(hsa_init_race_fake_runtime TEST)

add_executable(hsa_init_race_test hsa_init_race_test.cpp)
target_link_libraries(
    hsa_init_race_test
    PRIVATE rocm_runtime::runtime_headers ${CMAKE_DL_LIBS} GTest::gtest_main
)
rj_configure_target(hsa_init_race_test TEST)
add_dependencies(hsa_init_race_test rocjitsu_shared hsa_init_race_fake_runtime)

if(RJ_INSTALL_TESTS)
    rj_install_test_target(hsa_init_race_test)
    install(
        TARGETS hsa_init_race_fake_runtime
        LIBRARY DESTINATION ${RJ_INSTALL_TEST_BIN_DIR}
    )
endif()

rj_add_test(
    REQUIRES_INTERPOSER
    NAME "HsaInitRaceTest.FinalShutdownDuringInit"
    COMMAND
        $<TARGET_FILE:hsa_init_race_test>
        "--gtest_filter=HsaInitRaceTest.FinalShutdownDuringInit"
    ENVIRONMENT
        "LD_PRELOAD=${RJ_SANITIZER_PRELOAD_PREFIX}$<TARGET_FILE:rocjitsu_shared>:$<TARGET_FILE:hsa_init_race_fake_runtime>"
    INSTALL_COMMAND
        "bin/hsa_init_race_test"
        "--gtest_filter=HsaInitRaceTest.FinalShutdownDuringInit"
    INSTALL_ENVIRONMENT
        "LD_PRELOAD=${RJ_SANITIZER_PRELOAD_PREFIX}\${RJ_INSTALLED_LIBDIR}/${CMAKE_SHARED_LIBRARY_PREFIX}rocjitsu${CMAKE_SHARED_LIBRARY_SUFFIX}:bin/${CMAKE_SHARED_LIBRARY_PREFIX}hsa_init_race_fake_runtime${CMAKE_SHARED_LIBRARY_SUFFIX}"
)

# --- interposer KFD/DRM integration tests (CLI launcher) ---
# The launcher preloads the interposer and supplies its config_path file.
# Exercise fd tracking, device discovery, GEM/PRIME mappings, synchronization
# and PM4 dispatch through the public driver interface.
add_executable(interposer_dup_test interposer_dup_test.cpp)
rj_configure_target(interposer_dup_test TEST)
if(RJ_ENABLE_ASAN)
    target_compile_definitions(interposer_dup_test PRIVATE RJ_TEST_ASAN)
endif()
if(RJ_ENABLE_UBSAN AND RJ_UBSAN_VPTR)
    # Keep the PRIME readback but leave space for the vptr runtime's pipe.
    target_compile_definitions(interposer_dup_test PRIVATE RJ_TEST_UBSAN_VPTR)
endif()
target_link_libraries(
    interposer_dup_test
    PRIVATE GTest::gtest_main ${CMAKE_DL_LIBS}
)
add_dependencies(
    interposer_dup_test
    rocjitsu_bin
    rocjitsu_shared
    rocjitsu_test_bin
)
file(
    RELATIVE_PATH
    _rj_interposer_keeper_install_path
    "${CMAKE_INSTALL_FULL_LIBDIR}"
    "${CMAKE_INSTALL_FULL_LIBEXECDIR}/rocjitsu/rocjitsu-memory"
)
rj_add_test_path(
    interposer_dup_test
    RJ_INTERPOSER_KEEPER_INSTALL_PATH
    "${_rj_interposer_keeper_install_path}"
)
if(RJ_INSTALL_TESTS)
    rj_install_test_target(interposer_dup_test)
endif()
rj_add_test(
    REQUIRES_INTERPOSER
    NAME "InterposerAttachTest.MissingSelectedDaemonDoesNotOpenLocalBackend"
    COMMAND
        ${CMAKE_COMMAND} "-DTEST_EXECUTABLE=$<TARGET_FILE:interposer_dup_test>"
        "-DTEST_PRELOAD=${RJ_SANITIZER_PRELOAD_PREFIX}$<TARGET_FILE:rocjitsu_shared>"
        "-DTEST_CONFIG=${RJ_CDNA4_KMD_CONFIG}" -P
        ${CMAKE_CURRENT_SOURCE_DIR}/check_attach_selected_daemon_loss.cmake
    WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}
)
# Present servers pass real DRM descriptors through IPC. A second preload
# supplies that identity on GPU-less runners, beneath rocjitsu's stat wrappers.
add_library(host_drm_preload SHARED host_drm_preload_test.cpp)
rj_configure_target(host_drm_preload TEST)
target_link_libraries(host_drm_preload PRIVATE ${CMAKE_DL_LIBS})
add_dependencies(interposer_dup_test host_drm_preload)
if(RJ_INSTALL_TESTS)
    install(
        TARGETS host_drm_preload
        LIBRARY DESTINATION ${RJ_INSTALL_TEST_BIN_DIR}
    )
endif()
foreach(_config IN ITEMS gfx1100_w7900 gfx1201_r9700 gfx950_mi350x_kmd_2gpu)
    foreach(
        _case
        IN
        ITEMS
            BorrowedDisplayDescriptorUsesSimulatedIdentity
            DumpPolicyRetainsTheMappedFileAcrossDescriptorReuse
    )
        rj_add_test(
            REQUIRES_INTERPOSER
            NAME "InterposerDrmTest.${_case}.${_config}"
            COMMAND
                ${RJ_CLI}
                --config "${PROJECT_SOURCE_DIR}/configs/${_config}.json"
                -- $<TARGET_FILE:interposer_dup_test>
                "--gtest_filter=InterposerDrmTest.${_case}"
            ENVIRONMENT
                "LD_PRELOAD=${RJ_SANITIZER_PRELOAD_PREFIX}$<TARGET_FILE:host_drm_preload>"
            WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}
            INSTALL_COMMAND
                "\${RJ_INSTALLED_BINDIR}/rocjitsu"
                --config "\${RJ_INSTALLED_CONFIG_DIR}/${_config}.json"
                -- bin/interposer_dup_test
                "--gtest_filter=InterposerDrmTest.${_case}"
            INSTALL_ENVIRONMENT
                "LD_PRELOAD=${RJ_SANITIZER_PRELOAD_PREFIX}bin/${CMAKE_SHARED_LIBRARY_PREFIX}host_drm_preload${CMAKE_SHARED_LIBRARY_SUFFIX}"
        )
    endforeach()
endforeach()

set(_rj_maintenance_interposer_cases
    FinalKfdCloseReportsDeferredWritebackFailure
    FinalKfdStreamCloseReportsDeferredWritebackFailure
    FinalDrmCloseReportsDeferredWritebackFailure
    FinalDrmStreamCloseReportsDeferredWritebackFailure
    FinalKfdCloseWaitsForSnapshotOnWritebackFailure
    FinalDrmCloseWaitsForSnapshotOnWritebackFailure
)
set(_rj_hook_interposer_cases
    PrivateSourcesCannotEscapeDuringDup
    HugeRemapsPreserveDoorbellViews
    CancelledMappingReleasesInternalKfdPin
    KfdOverwriteBalancesReferences
    PrivateKfdOverwriteDuringStartupPreservesRouting
    LingeringCloseDoesNotPinLocalVm
    Dup2WaitingForCloseDefersCancellation
    RouteWaitAllowsThreadExitFromSignal
    FopenOfSameInodeRetiresPendingClose
    FixedDupTracksReusedSourceAndTarget
    FixedDupPreservesInstalledSyncFile
    GuestExportAvoidsPendingTarget
    ProducersAvoidPendingTargets
    StartupDuringNativeFifoWait
    FixedDupObservesFirstPrimeImportOfSource
    SocketPinSkipsPendingTarget
    SyncFilePublicationSurvivesConcurrentOpenAndReplacement
    SyncMergeRechecksBothPendingReplacements
    PrimePublicationSurvivesKfdReuseAndRedirectedOpen
    PrivateKfdReopenInAStaleSlotSurvivesClose
    ReclaimsPrivateBackingAllocatedAfterKernelSwap
    PrivateCollisionPreservesDuplicateAfterSourceClose
    PrivateCollisionPreservesReusedEventfd
    PrivateCollisionPreservesLastVacantSlot
    TimelineWaitAllowsThreadExitFromSignal
    LiveSvmDenialEndsOnHostVmaReplacement
    ${_rj_maintenance_interposer_cases}
)

function(rj_add_interposer_test_suite _suite)
    cmake_parse_arguments(
        PARSE_ARGV
        1
        ARG
        ""
        "CONFIG;SUFFIX"
        "ENVIRONMENT;PREFIX"
    )
    set(_config "${RJ_CDNA4_KMD_CONFIG}")
    set(_suffix "")
    if(ARG_CONFIG)
        set(_config "${ARG_CONFIG}")
        get_filename_component(_suffix "${_config}" NAME_WE)
        set(_suffix ".${_suffix}")
    endif()
    string(APPEND _suffix "${ARG_SUFFIX}")
    get_filename_component(_config_name "${_config}" NAME)
    foreach(_case IN LISTS ARG_UNPARSED_ARGUMENTS)
        set(_launcher "${RJ_CLI}")
        set(_case_env ${ARG_ENVIRONMENT})
        set(_installed_command
            "\${RJ_INSTALLED_BINDIR}/rocjitsu"
            "--config"
            "\${RJ_INSTALLED_CONFIG_DIR}/${_config_name}"
            "--"
            "bin/interposer_dup_test"
            "--gtest_filter=${_suite}.${_case}"
        )
        if(_case IN_LIST _rj_hook_interposer_cases)
            # These cases inspect interposer internals. The test CLI
            # selects the non-installed library with those hooks compiled in.
            set(_launcher "$<TARGET_FILE:rocjitsu_test_bin>")
            set(_installed_command)
        endif()
        rj_add_test(
            REQUIRES_INTERPOSER
            NAME "${_suite}.${_case}${_suffix}"
            COMMAND
                ${ARG_PREFIX} ${_launcher}
                --config
                ${_config}
                --
                $<TARGET_FILE:interposer_dup_test>
                "--gtest_filter=${_suite}.${_case}"
            ENVIRONMENT ${_case_env}
            WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}
            SKIP_REGULAR_EXPRESSION "\\[  SKIPPED \\]"
            INSTALL_COMMAND ${_installed_command}
            INSTALL_ENVIRONMENT ${_case_env}
        )
    endforeach()
    if(_suite MATCHES "^Interposer(Gem|Drm)Test$" AND NOT ARG_SUFFIX)
        rj_add_interposer_test_suite(
            ${_suite} ${ARG_UNPARSED_ARGUMENTS}
            CONFIG "${_config}" SUFFIX ".token"
            ENVIRONMENT ${ARG_ENVIRONMENT} "RJ_TEST_FORCE_TOKEN_BACKING=1"
            PREFIX ${ARG_PREFIX}
        )
    endif()
endfunction()

set(_rj_interposer_dup_tests
    ConstructorPreservesDescriptorLimit
    ConstructorPreparesTopologyBeforeFileLimitDrops
    TrackedMunmapFailureUsesLibcErrno
    BareRemapsPreserveDoorbellViews
    FixedMappingPinsTheInspectedFile
    HugeRemapsPreserveDoorbellViews
    HugeSystemVRemapPreservesDoorbellView
    ShortHugeReplacementClearsSvmTail
    ClientHostChangesClearOnlyReplacedSvmPolicy
    LiveSvmDenialEndsOnHostVmaReplacement
    FinalKfdCloseReportsDeferredWritebackFailure
    FinalKfdStreamCloseReportsDeferredWritebackFailure
    FinalDrmCloseReportsDeferredWritebackFailure
    FinalDrmStreamCloseReportsDeferredWritebackFailure
    FinalKfdCloseWaitsForSnapshotOnWritebackFailure
    FinalDrmCloseWaitsForSnapshotOnWritebackFailure
    DupKeepsKfdRoutingAfterPrimaryClose
    FcntlDupfdKeepsKfdRouting
    KfdDuplicatesDoNotNeedNewIdentityRegistrations
    Dup2OverPrimaryInvalidatesKfdIdentity
    Dup2OntoFreshFdRoutesKfd
    Dup3RoutesKfdAndRejectsSameFd
    KfdOverwriteBalancesReferences
    ReopenAfterPrimaryOverwriteKeepsBackend
    SerializedReopenUnderContentionStaysRoutable
    VforkChildCloseKeepsParentKfdRoutable
    ProcMapsNamesRemoteKfdMarker
)
# TSan models concurrent close/dup on one descriptor as an application-level fd
# race even though the interposer deliberately serializes the kernel operation.
# Keep the lifecycle regression in regular and ASan builds, where it exercises
# the intended close/reuse schedule without a sanitizer false positive.
if(NOT RJ_ENABLE_TSAN)
    list(
        APPEND _rj_interposer_dup_tests
        DrmCloseReuseRaceNeverMisclassifiesDuplicate
        KfdOverwriteRaceKeepsRoutingConsistent
        PrivateKfdOverwriteDuringStartupPreservesRouting
        CancelledClosePreservesDescriptorRouting
        CancelledFirstOpenDoesNotStrandInitialization
        CancelledRenderFallbackLeavesDescriptorOperationsAvailable
        CancelledMappingReleasesInternalKfdPin
        BlockingNativeReplacementAllowsIndependentKfdOpen
        LingeringReplacementAllowsIndependentKfdOpen
        CancelledLingeringCloseReleasesItsSlot
        Dup2WaitingForCloseDefersCancellation
        RouteWaitAllowsThreadExitFromSignal
        LingeringCloseDoesNotPinLocalVm
    )
    # Keep the Unix socket path short even in a deep build directory.
    rj_add_interposer_test_suite(
        InterposerDupTest CancelledDaemonWaitDisconnectsAndAllowsReopen
        ENVIRONMENT "ROCJITSU_RUNTIME_DIR=runtime/cancel-daemon"
    )
endif()

set(_rj_interposer_drm_tests
    CanonicalSysfsPathsRetainSimulatedDevice
    DeviceInfoReportsActiveCuCount
    DeviceMappingsFollowGpuCoreDumpPolicyAcrossDescriptorAliases
    DeviceViewRetainsDumpIdentityAfterReleaseAndMove
    DmabufExportKeepsADriverCpuMapping
    DmabufExportKeepsAReservedCpuMapping
    DmabufExportKeepsStoresMadeDuringTheExport
    DmabufExportLeavesPagesPastAPartialMapping
    DupRacingTheCloseOfAPrimeExportKeepsTheBoState
    ExportOfAUserptrBufferFailsAndLeavesTheCallersMemoryAlone
    GemMappingsFollowGpuCoreDumpPolicy
    UserptrDmabufAndIpcExportsFailWithoutChangingCallerMemory
    GemMetadataRoundTripsOnABuffer
    GemOpReportsTheCreateSize
    GemOpSetPlacementChangesTheReportedDomain
    IpcImportSharesThePagesOfTheExportedAllocation
    KfdBufferKeepsItsMetadataAfterEveryHandleCloses
    KfdExportFlagsSurviveDuplicationBeforeThePrimeImport
    KfdExportKeepsItsMetadataAfterTheAllocationIsFreed
    KfdImportsRetainMetadataAfterTheOriginalOwnerCloses
    MappingFlagsMatchBackingCapabilities
    MissingMemfdRoutesRenderNodeIoctls
    OpensWithinCurrentDescriptorLimit
    PrimeHandleToFdReturnsTheBuffer
    PrimeImportKeepsTheBoStateAfterTheHandleCloses
    PrimeImportSharesTheBufferAndItsMetadata
    PrimaryNodePathHasCharacterDeviceMetadata
    RenderNodePathMetadataMatchesDescriptor
    ReportsDrmVersionAndUserQueueMask
    TimestampUsesAdvertisedDeviceClock
    VramGemAllocationsStartZeroed
)
set(_rj_interposer_gem_tests
    LowAddressMappingHonorsMap32Bit
    SparseReservationsPreserveRangesAndFileOwnership
    GemNamespaceIsPrivateButSharedByDuplicates
    IndependentDrmFilesRejectOverlappingMappings
    UnmapWithWrongHandleFails
    ReplaceEvictsOverlappingDifferentSizeRange
    ReplaceTransfersOwnershipAcrossOldOwnerClose
    ClearUpdatesOwnerBookkeeping
)
# On a vptr check cache miss, the UBSan runtime briefly opens a pipe to test
# whether a vtable address is readable. Emulator threads can miss at any time,
# so the pipe can take a descriptor number that a test expects to be free, a
# dup2 or dup3 onto that number can close the pipe while the runtime writes to
# it, and the runtime aborts if no descriptor is available. Register tests that
# reclaim a closed descriptor number or exhaust the table, in any suite of
# interposer_dup_test, only when vptr checks are off: in unsanitized builds, GCC
# UBSan builds by default, and builds with RJ_UBSAN_VPTR=OFF.
if(NOT (RJ_ENABLE_UBSAN AND RJ_UBSAN_VPTR))
    if(NOT RJ_ENABLE_TSAN)
        rj_add_interposer_test_suite(
            InterposerDupTest
            CONFIG "${RJ_CDNA4_TO_CDNA3_SIM_DBT_CONFIG}"
            GuestExportAvoidsPendingTarget
            GuestStartupDuringNativeFifoWait
            EventWaitAllowsThreadExitFromSignal
        )
        list(
            APPEND _rj_interposer_dup_tests
            EventWaitAllowsThreadExitFromSignal
            FopenOfSameInodeRetiresPendingClose
            FixedDupTracksReusedSourceAndTarget
            FixedDupPreservesInstalledSyncFile
            ProducersAvoidPendingTargets
            StartupDuringNativeFifoWait
            FixedDupObservesFirstPrimeImportOfSource
            SocketPinSkipsPendingTarget
            StaleKfdEntryDoesNotSerializeSocketLinger
            OrdinaryOpenCanReuseLingeringSlot
            SyncFilePublicationSurvivesConcurrentOpenAndReplacement
            SyncMergeRechecksBothPendingReplacements
            PrimePublicationSurvivesKfdReuseAndRedirectedOpen
            PrivateKfdReopenInAStaleSlotSurvivesClose
            ReclaimsPrivateBackingAllocatedAfterKernelSwap
            PrivateCollisionPreservesDuplicateAfterSourceClose
            PrivateCollisionPreservesReusedEventfd
            PrivateCollisionPreservesLastVacantSlot
            KfdOpenFallsBackWhenHighSlotsAreFull
            OneVacantSlotPreservesKfdIdentity
            LegacyProbeSurvivesLoweringLimitToLastPublicSlot
        )
    endif()
    list(
        APPEND _rj_interposer_dup_tests
        FcntlDupfdReplacesStaleDrmTracking
        RedirectOverIdleDebuggerIdentityKeepsSessionLive
        Dup2PreservesHiddenEventBacking
        Dup3PreservesHiddenEventBacking
        Dup2PreservesHiddenAllocationBacking
        Dup3PreservesHiddenAllocationBacking
        Dup2PreservesHiddenDoorbellBacking
        Dup3PreservesHiddenDoorbellBacking
        NonDrmDuplicatesClearStaleDrmTracking
        KfdOpenAndDupPreserveRoutingOnExhaustion
        KfdOpenReplacesStaleDrmTracking
    )
    list(
        APPEND _rj_interposer_drm_tests
        AllocationFailsWhenBackingDescriptorsAreExhausted
        CloseRangeOfAKfdExportLeavesTheRecycledDescriptorOrdinary
        MappingStillSucceedsAtTheDescriptorLimit
        PrimeImportRejectsADescriptorThatIsNotADmabuf
    )
    list(
        APPEND _rj_interposer_gem_tests
        ReusedDmabufFdMintsDistinctHandles
        MapSucceedsAfterExportFdClosed
    )
endif()
rj_add_interposer_test_suite(InterposerDupTest ${_rj_interposer_dup_tests})
rj_add_interposer_test_suite(InterposerDrmTest ${_rj_interposer_drm_tests})
rj_add_interposer_test_suite(
    InterposerDrmTest
    PrimeReexportPreservesVramOwner
    CONFIG "${PROJECT_SOURCE_DIR}/configs/gfx950_mi350x_kmd_2gpu.json"
)
foreach(_config IN ITEMS gfx1010_rx5700xt gfx1030_rx6800xt)
    rj_add_interposer_test_suite(
        InterposerDrmTest
        Gfx10CuBitmapMatchesActiveCount
        CONFIG "${PROJECT_SOURCE_DIR}/configs/${_config}.json"
    )
endforeach()
foreach(_config IN ITEMS gfx1100_w7900 gfx1151_8060s gfx1201_r9700)
    rj_add_interposer_test_suite(
        InterposerDrmTest
        ReportsDrmVersionAndUserQueueMask
        CONFIG "${PROJECT_SOURCE_DIR}/configs/${_config}.json"
    )
endforeach()
# Keep the partial-aperture regression on the shipped gfx1250 topology while
# leaving its KFD visibility default unchanged. Reconfigure when that source
# config changes, and install the generated variant with installed tests.
set(_rj_gfx1250_config "${PROJECT_SOURCE_DIR}/configs/gfx1250_mi455x.json")
set_property(
    DIRECTORY
    APPEND
    PROPERTY CMAKE_CONFIGURE_DEPENDS "${_rj_gfx1250_config}"
)
file(READ "${_rj_gfx1250_config}" _rj_gfx1250_json)
string(
    JSON _rj_partial_vram_json
    SET "${_rj_gfx1250_json}"
    vm
    gpu
    pci
    "{\"vram_aperture_bytes\":268435456}"
)
set(_rj_partial_vram_config
    "${CMAKE_CURRENT_BINARY_DIR}/gfx1250_mi455x_partial_vram_test.json"
)
file(WRITE "${_rj_partial_vram_config}" "${_rj_partial_vram_json}\n")
if(RJ_INSTALL_TESTS)
    install(
        FILES "${_rj_partial_vram_config}"
        DESTINATION "${CMAKE_INSTALL_DATADIR}/rocjitsu/configs"
    )
endif()
rj_add_interposer_test_suite(
    InterposerDrmTest
    CONFIG "${_rj_partial_vram_config}"
    PartialVramApertureLimitsCpuAccessibleQueries
)

set(_rj_interposer_pm4_tests
    UnsupportedGdsResetLeavesQueueUsable
    SparseReplacementPreservesResidentTail
    SubmissionFenceQueryPollsAndWaitsForCompletion
    SubmissionFenceSequencesAreLocalToContextAndEngine
    SubmissionFenceQueryRejectsInvalidIdentityAndReportsFailure
    SubmissionFenceQueryRetiresOldHistory
    TransferWaitsForSubmissionWithoutWaitingForCompletion
    GraphicsRegistersRetainAllPacketForms
    ContextMaskedUpdatesAndTranslationPrefetchPreserveOtherState
    DispatchInterleaveShadowIsQualifiedForGfx12
    ComputeTranslationPrefetchIgnoresPfpSelector
    StreamoutQuerySamplesAllFourMemoryCounterPairs
    StreamoutQueryEventMarksZeroCounterSamplesValid
    InterleavedDispatchExecutesDirectAndIndirectShaders
    ContextRegisterLoadReadsMemoryAndPreservesAdjacentRegisters
    ContextRegisterLoadRejectsRangeOverflow
    ContextRegisterLoadsRejectComputeEngine
    ClearStatePushPopRestoresContextAcrossSubmissions
    ClearStateResetRestoresContextDefaults
    InvalidClearStateFailsBeforeFollowingWrite
    ShadowRegisterLoadsUseSparseMemoryOffsets
    MemoryAtomicsApplyIntegerOperationsAtBothWidths
    InvalidMemoryPacketsFailFenceWithoutWritingMemory
    MalformedPackedGraphicsRegistersFailFence
    DependencyDefersMemoryWriteAndCompletion
    MalformedPacketFailsCompletion
    FaultedQueueRejectsNewSubmission
    UnmappedWaitFailsCompletion
    UnmappedIndirectDispatchFailsCompletion
    ClosedBufferSurvivesQueuedSubmissions
    CompletionRacingWaitDoesNotLoseWakeup
    UnmappedScratchFailsFence
    InsufficientScratchFailsFence
    TimelineSignalDoesNotCompleteSharedJobFence
    TimelineTransferRetainsPendingPredecessor
    TimelineSubmissionWaitsForEarlierQueue
    RepeatedTimelineTransfersVisitSharedDependenciesOnce
    GraphicsQueueAcceptsBufferOwnershipFlushEvents
    ComputeQueueAcceptsPipelineStatisticsControls
    MergedSyncFilesRetainPendingFenceAcrossDupAndImport
    ThreadDimensionsMaskPartialGroupsForDirectAndIndirectDispatch
    GridProductOverflowFailsFence
    IndirectBranchFetchesHighVaShader
    UnmappedShaderFailsFence
    OversizedLdsFailsFence
    FailedFenceIsStillAvailable
    FailedDependencyFailsFenceWithoutExecutingCommands
    MappedScalarLoadSucceeds
    UnmappedScalarLoadFailsFence
    MappedVectorLoadSucceeds
    UnmappedVectorLoadFailsFence
    ChainedIndirectBufferDoesNotReturn
    NestedIndirectBufferReturns
    CyclicNestedIndirectBufferFailsFence
    CyclicChainedIndirectBufferFailsFence
    ExcessiveIndirectNestingFailsFence
    FreeContextCancelsPendingWorkAndRejectsFurtherSubmissions
    FinalRenderCloseCancelsPendingWorkWhileKfdRemainsOpen
    PrivateDescriptorsSurviveDup2Replacement
    PrivateDescriptorsSurviveDup3Replacement
)
if(NOT RJ_ENABLE_TSAN AND NOT (RJ_ENABLE_UBSAN AND RJ_UBSAN_VPTR))
    list(APPEND _rj_interposer_pm4_tests PrivateSourcesCannotEscapeDuringDup)
endif()
foreach(_config IN ITEMS gfx1100_w7900 gfx1201_r9700)
    foreach(_backing IN ITEMS native token)
        set(_backing_env)
        set(_backing_suffix)
        if(_backing STREQUAL "token")
            set(_backing_env "RJ_TEST_FORCE_TOKEN_BACKING=1")
            set(_backing_suffix SUFFIX ".token")
        endif()
        rj_add_interposer_test_suite(
            InterposerPm4Test ${_rj_interposer_pm4_tests}
            CONFIG "${PROJECT_SOURCE_DIR}/configs/${_config}.json"
            ${_backing_suffix} ENVIRONMENT ${_backing_env}
        )
    endforeach()
    foreach(_mode IN ITEMS native fallback)
        set(_limit_command)
        if(_mode STREQUAL "fallback")
            set(_limit_command prlimit --fsize=4096:4096)
        endif()
        rj_add_interposer_test_suite(
            InterposerPm4FileLimitTest
            CompletionSurvivesClosedHandleAndFileLimit
            CONFIG "${PROJECT_SOURCE_DIR}/configs/${_config}.json"
            SUFFIX ".${_mode}" PREFIX ${_limit_command}
        )
    endforeach()
    rj_add_interposer_test_suite(
        InterposerPm4FileLimitTest NativeLargeFenceOnlyBufferNeedsOnePage
        CONFIG "${PROJECT_SOURCE_DIR}/configs/${_config}.json"
    )
    rj_add_interposer_test_suite(
        InterposerPm4FileLimitTest
        TokenLargeFenceOnlyBufferNeedsTemporaryAttachment
        CONFIG "${PROJECT_SOURCE_DIR}/configs/${_config}.json"
        SUFFIX ".fallback" PREFIX prlimit --fsize=4096:4096
    )
endforeach()

foreach(
    _config
    IN
    ITEMS gfx90a_mi210_kmd gfx942_cdna3_kmd gfx950_mi350x_kmd gfx1250_mi455x
)
    rj_add_interposer_test_suite(
        InterposerPm4Test IndirectBranchFetchesHighVaShader
        CONFIG "${PROJECT_SOURCE_DIR}/configs/${_config}.json"
    )
endforeach()

# The gfx1100 GEM_CREATE fixture is not available on all DRM-less test hosts.
rj_add_interposer_test_suite(
    InterposerPm4Test
    CONFIG "${PROJECT_SOURCE_DIR}/configs/gfx1201_r9700.json"
    KfdResidentVaRejectsGemMapAndReplace
    GemResidentVaRejectsCallerVaKfdAllocation
    GemResidentVaRejectsCallerVaKfdDmabufImport
    KfdGrantWithoutPteRejectsGemMap
    SameBoPrimeMapRejectsActiveKfdVaAndAllowsDisjointVa
)

rj_add_interposer_test_suite(
    InterposerFreshForkTest
    ChildAndGrandchildInitializeIndependentBackends
    ChildFopenPreservesLibcModeSemantics
    RelativePreloadPinsHelperAcrossChdirAndFork
)

# TSan cannot start backend threads after a multithreaded fork. Keep the
# single-threaded nested-fork case above in TSan, and run concurrent mappings in
# regular and ASan/UBSan builds without disabling TSan's post-fork checks.
if(NOT RJ_ENABLE_TSAN)
    rj_add_interposer_test_suite(
        InterposerFreshForkTest
        ConcurrentMappingsPreserveIndependentChildBackends
    )
endif()

rj_add_interposer_test_suite(
    InterposerForkTest
    ChildRefusesGpuEndpointsBeforeExec
    ChildRefusesEveryGpuEndpointSpelling
    ChildRefusesAnEmulatedEndpointTheHostDoesNotHave
    ChildFailsClosedOnAnUnclassifiablePath
    ChildClassifiesGpuEndpointsByIdentityNotName
    AppDescriptorCarriesNoRealHardwareAuthority
    ChildRefusesOperationsOnInheritedRealGpuDescriptors
    ChildCannotLaunderInheritedGpuFdAcrossExec
    ChildRefusesMmap64OnInheritedGpuFd
    ChildRefusesDup3OnInheritedGpuFd
    ChildFopenPreservesLibcModeSemantics
    MultithreadedForkExecAlwaysReachesExec
    SystemAndPopenWorkFromAMultithreadedParent
    PosixSpawnFromAMultithreadedParent
)

rj_add_interposer_test_suite(InterposerGemTest ${_rj_interposer_gem_tests})
rj_add_interposer_test_suite(
    InterposerDrmTest
    CONFIG "${RJ_CDNA4_TO_CDNA3_SIM_DBT_CONFIG}"
    GuestKfdImportsRetainMetadata
)

set(_rj_interposer_syncobj_tests
    VmTimelineWaitObservesSynchronousMapAndUnmap
    VmDelayUpdateSuppressesTimelinePublication
    GemVaSignalsBinarySyncobjsAtPointZero
    PointZeroOutputReplacesTimelinePayload
    DuplicateDrmFdsShareNamespaceAndLifetime
    IndependentDrmOpensHaveSeparateNamespaces
    CreateSignaledSeedsOnlyTheInitialPoint
    WaitValidationMatchesDrm
    OversizedBinaryWaitAllocationIsFatal
    DestroyRejectsInvalidInput
    TimelineWaitBlocksUntilSignalOrDeadline
    TimelineWaitReturnsEintrForSignal
    ConcurrentVmUpdatesShareTimeline
    OutOfOrderTimelinePointPreservesWatermark
)
rj_add_interposer_test_suite(
    InterposerSyncobjTest
    ${_rj_interposer_syncobj_tests}
)
set(_rj_signal_exit_env)
if(RJ_ENABLE_TSAN)
    # Model Wine's deliberate pthread_exit from a signal handler. Forced unwind
    # allocates and frees memory, so disable only this test's signal-safety
    # diagnostic; retain TSan's race and mutex checks.
    set(_rj_signal_exit_env "TSAN_OPTIONS=report_signal_unsafe=0")
endif()
rj_add_interposer_test_suite(
    InterposerSyncobjTest
    TimelineWaitAllowsThreadExitFromSignal
    ENVIRONMENT ${_rj_signal_exit_env}
)

# --- rocminfo test (requires rocminfo binary + HSA runtime + CLI launcher) ---
# Spawns rocminfo via the rocjitsu CLI and validates output.

_rj_path_from_installed_test_bin(
    _rj_installed_rocjitsu_bin
    "${CMAKE_INSTALL_BINDIR}"
    "rocjitsu"
)
_rj_path_from_installed_test_bin(
    _rj_installed_cdna4_kmd_config
    "${CMAKE_INSTALL_DATADIR}/rocjitsu/configs"
    "${RJ_CDNA4_KMD_CONFIG_NAME}"
)
_rj_path_from_installed_test_bin(
    _rj_installed_dbt_guest_config
    "${CMAKE_INSTALL_DATADIR}/rocjitsu/configs"
    "guest_gfx950_on_gfx1201.json"
)

find_program(
    ROCMINFO_EXECUTABLE
    NAMES rocminfo
    HINTS "${ROCM_PATH}"
    PATH_SUFFIXES bin
    DOC "Path to the rocminfo executable"
)
if(ROCMINFO_EXECUTABLE AND RJ_HAS_KFD_DEVICE)
    add_executable(rocminfo_test rocminfo_test.cpp)
    rj_add_test_path(rocminfo_test ROCMINFO_PATH "${ROCMINFO_EXECUTABLE}")
    rj_add_test_path(rocminfo_test ROCJITSU_BIN "$<TARGET_FILE:rocjitsu_bin>")
    rj_add_test_path(rocminfo_test RJ_CONFIG_PATH "${RJ_CDNA4_KMD_CONFIG}")
    rj_add_test_path(rocminfo_test RJ_INSTALLED_ROCJITSU_BIN "${_rj_installed_rocjitsu_bin}")
    rj_add_test_path(rocminfo_test RJ_INSTALLED_CONFIG_PATH "${_rj_installed_cdna4_kmd_config}")
    target_link_libraries(rocminfo_test PRIVATE GTest::gtest_main)
    add_dependencies(rocminfo_test rocjitsu_bin rocjitsu_shared)

    if(RJ_INSTALL_TESTS)
        rj_install_test_target(rocminfo_test)
    endif()
    set(_rocminfo_install_environment_arg)
    if(ROCM_PATH AND EXISTS "${ROCM_PATH}/bin/rocminfo")
        list(
            APPEND _rocminfo_install_environment_arg
            INSTALL_ENVIRONMENT
            "ROCMINFO_PATH=${ROCM_PATH}/bin/rocminfo"
        )
    endif()
    foreach(
        _rocminfo_test
        IN
        ITEMS
            ExitsSuccessfully
            InterposerActive
            HsaSystemAttributes
            DetectsGpuAgent
            ReportsGfx950
            ReportsWavefrontSize
            ReportsMi350xActiveComputeUnits
            ReportsMi350xMaxClockFrequency
    )
        rj_add_test(
            REQUIRES_INTERPOSER
            NAME "RocminfoTest.${_rocminfo_test}"
            COMMAND
                rocminfo_test
                "--gtest_filter=RocminfoTest.${_rocminfo_test}"
            WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}
            ENVIRONMENT ${RJ_KMD_PRELOAD_ENV}
            INSTALL_COMMAND
                "bin/rocminfo_test"
                "--gtest_filter=RocminfoTest.${_rocminfo_test}"
                ${_rocminfo_install_environment_arg}
        )
    endforeach()

    add_executable(dbt_guest_rocminfo_test rocminfo_test.cpp)
    rj_add_test_path(dbt_guest_rocminfo_test ROCMINFO_PATH "${ROCMINFO_EXECUTABLE}")
    rj_add_test_path(dbt_guest_rocminfo_test ROCJITSU_BIN "$<TARGET_FILE:rocjitsu_bin>")
    rj_add_test_path(dbt_guest_rocminfo_test RJ_CONFIG_PATH "${PROJECT_SOURCE_DIR}/configs/guest_gfx950_on_gfx1201.json")
    rj_add_test_path(dbt_guest_rocminfo_test RJ_INSTALLED_ROCJITSU_BIN "${_rj_installed_rocjitsu_bin}")
    rj_add_test_path(dbt_guest_rocminfo_test RJ_INSTALLED_CONFIG_PATH "${_rj_installed_dbt_guest_config}")
    target_link_libraries(dbt_guest_rocminfo_test PRIVATE GTest::gtest_main)
    add_dependencies(
        dbt_guest_rocminfo_test
        rocjitsu_bin
        rocjitsu_shared
        rocjitsu_hooks
    )

    if(RJ_HAS_GFX1201_GPU AND ROCJITSU_ENABLE_INTERPOSER)
        add_test(
            NAME "DbtGuestRocminfoTest.ExitsSuccessfully"
            COMMAND
                dbt_guest_rocminfo_test
                --gtest_filter=RocminfoTest.ExitsSuccessfully
            WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}
        )
        add_test(
            NAME "DbtGuestRocminfoTest.InterposerActive"
            COMMAND
                dbt_guest_rocminfo_test
                --gtest_filter=RocminfoTest.InterposerActive
            WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}
        )
        add_test(
            NAME "DbtGuestRocminfoTest.HsaSystemAttributes"
            COMMAND
                dbt_guest_rocminfo_test
                --gtest_filter=RocminfoTest.HsaSystemAttributes
            WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}
        )
        add_test(
            NAME "DbtGuestRocminfoTest.DetectsGpuAgent"
            COMMAND
                dbt_guest_rocminfo_test
                --gtest_filter=RocminfoTest.DetectsGpuAgent
            WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}
        )
        add_test(
            NAME "DbtGuestRocminfoTest.ReportsGfx950"
            COMMAND
                dbt_guest_rocminfo_test
                --gtest_filter=RocminfoTest.ReportsGfx950
            WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}
        )
        add_test(
            NAME "DbtGuestRocminfoTest.ReportsWavefrontSize"
            COMMAND
                dbt_guest_rocminfo_test
                --gtest_filter=RocminfoTest.ReportsWavefrontSize
            WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}
        )
        foreach(
            _dbt_guest_rocminfo_test
            IN
            ITEMS
                "DbtGuestRocminfoTest.ExitsSuccessfully"
                "DbtGuestRocminfoTest.InterposerActive"
                "DbtGuestRocminfoTest.HsaSystemAttributes"
                "DbtGuestRocminfoTest.DetectsGpuAgent"
                "DbtGuestRocminfoTest.ReportsGfx950"
                "DbtGuestRocminfoTest.ReportsWavefrontSize"
        )
            rj_set_default_runtime_dir("${_dbt_guest_rocminfo_test}")
            if(RJ_DBT_GUEST_ASAN_ENV OR RJ_DBT_GUEST_TSAN_ENV)
                get_property(
                    _dbt_guest_rocminfo_env
                    TEST "${_dbt_guest_rocminfo_test}"
                    PROPERTY ENVIRONMENT
                )
                if(RJ_DBT_GUEST_ASAN_ENV)
                    list(
                        APPEND _dbt_guest_rocminfo_env
                        "${RJ_DBT_GUEST_ASAN_ENV}"
                    )
                endif()
                if(RJ_DBT_GUEST_TSAN_ENV)
                    list(
                        APPEND _dbt_guest_rocminfo_env
                        "${RJ_DBT_GUEST_TSAN_ENV}"
                    )
                endif()
                set_tests_properties(
                    "${_dbt_guest_rocminfo_test}"
                    PROPERTIES ENVIRONMENT "${_dbt_guest_rocminfo_env}"
                )
            endif()
        endforeach()
        message(
            STATUS
            "DBT guest rocminfo tests enabled (gfx1201 host GPU detected)"
        )
    else()
        message(
            STATUS
            "DBT guest rocminfo tests built but NOT registered with CTest "
            "(no gfx1201 KFD host GPU)"
        )
    endif()
    message(STATUS "rocminfo test enabled (found ${ROCMINFO_EXECUTABLE})")
elseif(ROCMINFO_EXECUTABLE)
    message(
        STATUS
        "rocminfo test disabled (/dev/kfd not found; rocminfo exits before "
        "simulated KFD discovery)"
    )
else()
    message(STATUS "rocminfo test disabled (rocminfo not found)")
endif()

# --- HSA init test (requires ROCm HSA runtime + CLI launcher) ---

rj_find_rocm_library(HSA_RUNTIME64 hsa-runtime64)
if(HSA_RUNTIME64)
    get_filename_component(RJ_HSA_LIBRARY_DIR "${HSA_RUNTIME64}" DIRECTORY)
    add_executable(hsa_init_test hsa_init_test.cpp)
    target_include_directories(hsa_init_test PRIVATE ${ROCJITSU_SRC_DIR})
    target_link_libraries(
        hsa_init_test
        PRIVATE rocm_runtime::runtime_headers ${HSA_RUNTIME64} GTest::gtest
    )
    target_link_options(hsa_init_test PRIVATE -Wl,-rpath,${RJ_HSA_LIBRARY_DIR})
    add_dependencies(hsa_init_test rocjitsu_bin rocjitsu_shared)
    if(RJ_INSTALL_TESTS)
        rj_install_test_target(hsa_init_test)
    endif()
    set(_rj_hsa_tests InitSucceeded GpuAgentFound)
    # The prebuilt ROCr runtime owns the direct queue's write-pointer release
    # and read-pointer acquire. TSan cannot observe those uninstrumented
    # operations, so it reports unordered packet and result accesses here.
    # Keep the public API regressions in regular and ASan/UBSan builds; the
    # instrumented Gfx1250SdmaTest.ConcurrentPublicationAcross32BitBoundary
    # regression validates the simulator's acquire edge under TSan.
    if(NOT RJ_ENABLE_TSAN)
        list(
            APPEND _rj_hsa_tests
            InactivateCancelsUseOnceScratchDispatch
            SdmaPublishesCompletePackets
            SdmaSwapExchangesBuffersAndCompletes
        )
        rj_add_test(
            REQUIRES_INTERPOSER
            NAME "HsaTest.SdmaSwapExchangesBuffersAndCompletes.Gfx1250"
            COMMAND
                ${RJ_CLI}
                --config
                ${_rj_gfx1250_config}
                --
                $<TARGET_FILE:hsa_init_test>
                "--gtest_filter=HsaTest.SdmaSwapExchangesBuffersAndCompletes"
            WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}
            SKIP_REGULAR_EXPRESSION "\\[  SKIPPED \\]"
            INSTALL_COMMAND
                "\${RJ_INSTALLED_BINDIR}/rocjitsu"
                "--config"
                "\${RJ_INSTALLED_CONFIG_DIR}/gfx1250_mi455x.json"
                "--"
                "bin/hsa_init_test"
                "--gtest_filter=HsaTest.SdmaSwapExchangesBuffersAndCompletes"
        )
    endif()
    foreach(_hsa_test IN LISTS _rj_hsa_tests)
        set(_hsa_timeout)
        if(_hsa_test STREQUAL "InactivateCancelsUseOnceScratchDispatch")
            # A regression could make inactivation wait indefinitely for the host flag.
            set(_hsa_timeout TIMEOUT 60)
            set(_hsa_config ${RJ_CDNA3_KMD_CONFIG})
        else()
            set(_hsa_config ${RJ_CDNA4_KMD_CONFIG})
        endif()
        get_filename_component(_hsa_config_name "${_hsa_config}" NAME)
        rj_add_test(
            REQUIRES_INTERPOSER
            NAME "HsaTest.${_hsa_test}"
            ${_hsa_timeout}
            COMMAND
                ${RJ_CLI}
                --config
                ${_hsa_config}
                --
                $<TARGET_FILE:hsa_init_test>
                "--gtest_filter=HsaTest.${_hsa_test}"
            WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}
            SKIP_REGULAR_EXPRESSION "\\[  SKIPPED \\]"
            INSTALL_COMMAND
                "\${RJ_INSTALLED_BINDIR}/rocjitsu"
                "--config"
                "\${RJ_INSTALLED_CONFIG_DIR}/${_hsa_config_name}"
                "--"
                "bin/hsa_init_test"
                "--gtest_filter=HsaTest.${_hsa_test}"
        )
    endforeach()
    message(STATUS "HSA init test enabled (found ${HSA_RUNTIME64})")

    add_executable(
        hsa_signal_wait_watchdog_test
        hsa_signal_wait_watchdog_test.cpp
    )
    target_link_libraries(
        hsa_signal_wait_watchdog_test
        PRIVATE
            rocm_runtime::runtime_headers
            ${HSA_RUNTIME64}
            ${CMAKE_DL_LIBS}
            GTest::gtest_main
    )
    target_link_options(
        hsa_signal_wait_watchdog_test
        PRIVATE -Wl,-rpath,${RJ_HSA_LIBRARY_DIR}
    )
    add_dependencies(hsa_signal_wait_watchdog_test rocjitsu_bin rocjitsu_shared)
    if(RJ_INSTALL_TESTS)
        rj_install_test_target(hsa_signal_wait_watchdog_test)
    endif()
    foreach(
        _hsa_test
        VariableSetOnlyAroundInitAborts
        ReloadWithVariableAborts
        HandleInitThenLinkedInitAborts
        HandleReloadWithVariableAborts
        WaitSleepsWithoutWatchdog
        WaitSleepsAfterHandleLoad
    )
        rj_add_test(
            REQUIRES_INTERPOSER
            NAME "HsaSignalWaitWatchdogTest.${_hsa_test}"
            COMMAND
                ${RJ_CLI}
                --config
                ${RJ_CDNA4_KMD_CONFIG}
                --
                $<TARGET_FILE:hsa_signal_wait_watchdog_test>
                "--gtest_filter=HsaSignalWaitWatchdogTest.${_hsa_test}"
            WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}
            TIMEOUT 120
            INSTALL_COMMAND
                "\${RJ_INSTALLED_BINDIR}/rocjitsu"
                "--config"
                "\${RJ_INSTALLED_CONFIG_DIR}/${RJ_CDNA4_KMD_CONFIG_NAME}"
                "--"
                "bin/hsa_signal_wait_watchdog_test"
                "--gtest_filter=HsaSignalWaitWatchdogTest.${_hsa_test}"
        )
    endforeach()

    # --- HSA translate test: CDNA4→RDNA4 on-device verification ---
    # Requires both compiled device kernels AND an RDNA4 GPU on the host.
    if(HAS_DEVICE_KERNELS)
        # Detect supported DBT host GPUs at configure time via rocm_agent_enumerator.
        find_program(
            ROCM_AGENT_ENUM
            rocm_agent_enumerator
            HINTS "${ROCM_PATH}"
            PATH_SUFFIXES bin
        )
        set(HAS_DBT_VECTOR_ADD_GPU FALSE)
        set(HAS_CDNA3_GPU FALSE)
        set(HAS_RDNA4_GPU FALSE)
        set(HAS_GFX1201_GPU FALSE)
        set(HAS_CDNA2_GPU FALSE)
        set(HAS_CDNA4_GPU FALSE)
        if(ROCM_AGENT_ENUM)
            execute_process(
                COMMAND ${ROCM_AGENT_ENUM}
                OUTPUT_VARIABLE _agents
                OUTPUT_STRIP_TRAILING_WHITESPACE
                ERROR_QUIET
                RESULT_VARIABLE _agent_rc
            )
            if(
                _agent_rc EQUAL 0
                AND _agents MATCHES "gfx94[012]|gfx1100|gfx120[01]"
            )
                set(HAS_DBT_VECTOR_ADD_GPU TRUE)
            endif()
            if(_agent_rc EQUAL 0 AND _agents MATCHES "gfx94[012]")
                set(HAS_CDNA3_GPU TRUE)
            endif()
            if(_agent_rc EQUAL 0 AND _agents MATCHES "gfx120[01]")
                set(HAS_RDNA4_GPU TRUE)
            endif()
            if(_agent_rc EQUAL 0 AND _agents MATCHES "gfx1201")
                set(HAS_GFX1201_GPU TRUE)
            endif()
            if(_agent_rc EQUAL 0 AND _agents MATCHES "gfx90a")
                set(HAS_CDNA2_GPU TRUE)
            endif()
            # gfx950 is the only CDNA4 target the tree supports, so match it
            # literally rather than as a family range.
            if(_agent_rc EQUAL 0 AND _agents MATCHES "gfx950")
                set(HAS_CDNA4_GPU TRUE)
            endif()
        endif()

        add_executable(hsa_translate_test dbt/hsa_translate_test.cpp)
        target_include_directories(
            hsa_translate_test
            PRIVATE
                ${PROJECT_SOURCE_DIR}/lib/rocjitsu/include
                ${PROJECT_SOURCE_DIR}/lib/rocjitsu/src
        )
        target_link_libraries(
            hsa_translate_test
            PRIVATE
                ${RJ_DBT_TEST_LIBS}
                ${HSA_RUNTIME64}
                GTest::gtest
                GTest::gtest_main
        )
        target_link_options(
            hsa_translate_test
            PRIVATE -Wl,-rpath,${RJ_HSA_LIBRARY_DIR}
        )
        target_compile_definitions(hsa_translate_test PRIVATE HAS_HOST_AMDGPU=1)
        rj_add_test_path(hsa_translate_test KERNEL_DIR "${KERNEL_OUTPUT_DIR}")
        add_dependencies(hsa_translate_test device_kernels)
        rj_configure_target(hsa_translate_test TEST)
        if(RJ_INSTALL_TESTS)
            rj_install_test_target(hsa_translate_test)
        endif()

        add_executable(hsa_hooks_test dbt/hsa_hooks_test.cpp)
        target_include_directories(
            hsa_hooks_test
            PRIVATE
                ${PROJECT_SOURCE_DIR}/lib/rocjitsu/include
                ${PROJECT_SOURCE_DIR}/lib/rocjitsu/src
        )
        target_link_libraries(
            hsa_hooks_test
            PRIVATE
                ${RJ_DBT_TEST_LIBS}
                ${HSA_RUNTIME64}
                GTest::gtest
                GTest::gtest_main
        )
        target_link_options(
            hsa_hooks_test
            PRIVATE -Wl,-rpath,${RJ_HSA_LIBRARY_DIR}
        )
        target_compile_definitions(hsa_hooks_test PRIVATE HAS_HOST_AMDGPU=1)
        rj_add_test_path(hsa_hooks_test KERNEL_DIR "${KERNEL_OUTPUT_DIR}")
        add_dependencies(
            hsa_hooks_test
            device_kernels
            rocjitsu_bin
            rocjitsu_hooks
        )
        rj_configure_target(hsa_hooks_test TEST)
        if(RJ_INSTALL_TESTS)
            rj_install_test_target(hsa_hooks_test)
        endif()

        if(HAS_RDNA4_GPU)
            rj_add_test(
                NAME "HsaTranslateTest.TranslateAndDispatchVectorAdd"
                COMMAND hsa_translate_test --gtest_filter=*VectorAdd*
                WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}
                INSTALL_COMMAND
                    "bin/hsa_translate_test"
                    "--gtest_filter=*VectorAdd*"
            )
        endif()

        if(HAS_GFX1201_GPU)
            rj_add_test(
                REQUIRES_INTERPOSER
                NAME "HsaHooksTest.TranslateGfx950Mfma16x16ThroughToolsLib"
                COMMAND
                    $<TARGET_FILE:rocjitsu_bin>
                    --config
                    ${PROJECT_SOURCE_DIR}/configs/guest_gfx950_on_gfx1201.json
                    --
                    $<TARGET_FILE:hsa_hooks_test>
                    --gtest_filter=HsaHooksTest.TranslateGfx950Mfma16x16ThroughToolsLib
                WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}
                TIMEOUT 60
                ENVIRONMENT ${RJ_DBT_GUEST_ASAN_ENV}
                INSTALL_COMMAND
                    "\${RJ_INSTALLED_BINDIR}/rocjitsu"
                    "--config"
                    "\${RJ_INSTALLED_CONFIG_DIR}/guest_gfx950_on_gfx1201.json"
                    "--"
                    "bin/hsa_hooks_test"
                    "--gtest_filter=HsaHooksTest.TranslateGfx950Mfma16x16ThroughToolsLib"
                INSTALL_ENVIRONMENT ${RJ_DBT_GUEST_ASAN_ENV}
            )
        endif()

        if(HAS_RDNA4_GPU)
            rj_add_test(
                NAME "HsaTranslateTest.TranslateAndDispatchMfma16x16"
                COMMAND hsa_translate_test --gtest_filter=*Mfma16x16*
                WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}
                INSTALL_COMMAND
                    "bin/hsa_translate_test"
                    "--gtest_filter=*Mfma16x16*"
            )
            message(STATUS "HSA translate test enabled (RDNA4 GPU detected)")
        else()
            message(
                STATUS
                "HSA translate test built but NOT registered with CTest (no RDNA4 GPU)"
            )
        endif()

        set(RJ_CDNA4_TO_CDNA3_DISPATCH_TEST_EXE cdna4_to_cdna3_dispatch_test)
        add_executable(
            ${RJ_CDNA4_TO_CDNA3_DISPATCH_TEST_EXE}
            dbt/cdna4_to_cdna3_dispatch_test.cpp
        )
        target_include_directories(
            ${RJ_CDNA4_TO_CDNA3_DISPATCH_TEST_EXE}
            PRIVATE
                ${PROJECT_SOURCE_DIR}/lib/rocjitsu/include
                ${PROJECT_SOURCE_DIR}/lib/rocjitsu/src
        )
        target_link_libraries(
            ${RJ_CDNA4_TO_CDNA3_DISPATCH_TEST_EXE}
            PRIVATE
                ${RJ_DBT_TEST_LIBS}
                ${HSA_RUNTIME64}
                GTest::gtest
                GTest::gtest_main
        )
        target_link_options(
            ${RJ_CDNA4_TO_CDNA3_DISPATCH_TEST_EXE}
            PRIVATE -Wl,-rpath,${RJ_HSA_LIBRARY_DIR}
        )
        target_compile_definitions(
            ${RJ_CDNA4_TO_CDNA3_DISPATCH_TEST_EXE}
            PRIVATE HAS_HOST_AMDGPU=1
        )
        rj_add_test_path(${RJ_CDNA4_TO_CDNA3_DISPATCH_TEST_EXE} KERNEL_DIR "${KERNEL_OUTPUT_DIR}")
        add_dependencies(
            ${RJ_CDNA4_TO_CDNA3_DISPATCH_TEST_EXE}
            device_kernels
            rocjitsu_bin
            rocjitsu_shared
            rocjitsu_hooks
        )
        rj_configure_target(${RJ_CDNA4_TO_CDNA3_DISPATCH_TEST_EXE} TEST)
        if(RJ_INSTALL_TESTS)
            rj_install_test_target(${RJ_CDNA4_TO_CDNA3_DISPATCH_TEST_EXE})
        endif()

        set(RJ_CDNA4_TO_CDNA3_TRANSLATE_TESTS
            DynamicCopyLoopTranslates
            VCvtPkBf16F32Translates
            VirtualLdsSmokeTranslatesWithSidecarMetadata
            TritonDynamicMatmulTranslates
            TritonBufferAsyncMatmulTranslates
            TritonFlashAttentionNoAsyncTranslates
            TritonFlashAttentionBufferAsyncTranslates
            HipKittensBf16Matmul16x32TranslatesWithVirtualLdsMetadata
            HipKittensBf16Matmul32x16TranslatesWithVirtualLdsMetadata
        )
        foreach(_test_name IN LISTS RJ_CDNA4_TO_CDNA3_TRANSLATE_TESTS)
            rj_add_test(
                NAME "Cdna4ToCdna3DispatchTest.${_test_name}"
                COMMAND
                    ${RJ_CDNA4_TO_CDNA3_DISPATCH_TEST_EXE}
                    --gtest_filter=Cdna4ToCdna3DispatchTest.${_test_name}
                WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}
                TIMEOUT 120
                INSTALL_COMMAND
                    "bin/${RJ_CDNA4_TO_CDNA3_DISPATCH_TEST_EXE}"
                    "--gtest_filter=Cdna4ToCdna3DispatchTest.${_test_name}"
            )
        endforeach()

        set(RJ_CDNA4_TO_CDNA3_DISPATCH_RUN_TESTS
            DynamicCopyLoopDispatchAndRun
            VCvtPkBf16F32DispatchAndRun
            VirtualLdsSmokeDispatchAndRun
            TritonDynamicMatmulDispatchAndRun
            TritonBufferAsyncMatmulDispatchAndRun
            TritonBufferAsyncMatmulConservativeLivenessDispatchAndRun
            TritonFlashAttentionNoAsyncDispatchAndRun
            TritonFlashAttentionBufferAsyncDispatchAndRun
        )
        foreach(_test_name IN LISTS RJ_CDNA4_TO_CDNA3_DISPATCH_RUN_TESTS)
            rj_add_test(
                REQUIRES_INTERPOSER
                NAME "Cdna4ToCdna3SimulatedDispatchTest.${_test_name}"
                COMMAND
                    ${RJ_CLI}
                    --config
                    ${RJ_CDNA3_KMD_CONFIG}
                    --
                    $<TARGET_FILE:${RJ_CDNA4_TO_CDNA3_DISPATCH_TEST_EXE}>
                    --gtest_filter=Cdna4ToCdna3DispatchTest.${_test_name}
                WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}
                TIMEOUT 300
                INSTALL_COMMAND
                    "\${RJ_INSTALLED_BINDIR}/rocjitsu"
                    "--config"
                    "\${RJ_INSTALLED_CONFIG_DIR}/${RJ_CDNA3_KMD_CONFIG_NAME}"
                    "--"
                    "bin/${RJ_CDNA4_TO_CDNA3_DISPATCH_TEST_EXE}"
                    "--gtest_filter=Cdna4ToCdna3DispatchTest.${_test_name}"
            )
        endforeach()
        message(STATUS "CDNA4->CDNA3 simulator dispatch tests enabled")

        set(RJ_CDNA4_TO_CDNA3_DBT_GUEST_TESTS
            DynamicCopyLoopDispatchAndRun
            TritonDynamicMatmulDispatchAndRun
            TritonBufferAsyncMatmulDispatchAndRun
            TritonFlashAttentionNoAsyncDispatchAndRun
            TritonFlashAttentionBufferAsyncDispatchAndRun
        )
        # The conservative-liveness variant injects BinaryTranslatorOptions
        # directly and cannot be expressed through the public DBT hook. Running
        # it here would duplicate the default buffer-async guest path.
        foreach(_test_name IN LISTS RJ_CDNA4_TO_CDNA3_DBT_GUEST_TESTS)
            rj_add_test(
                REQUIRES_INTERPOSER
                NAME "Cdna4ToCdna3DbtGuestTest.${_test_name}"
                COMMAND
                    ${RJ_CLI}
                    --config
                    ${RJ_CDNA4_TO_CDNA3_SIM_DBT_CONFIG}
                    --
                    $<TARGET_FILE:${RJ_CDNA4_TO_CDNA3_DISPATCH_TEST_EXE}>
                    --gtest_filter=Cdna4ToCdna3DbtGuestTest.${_test_name}
                WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}
                TIMEOUT 300
                ENVIRONMENT ${RJ_DBT_GUEST_ASAN_ENV}
                INSTALL_COMMAND
                    "\${RJ_INSTALLED_BINDIR}/rocjitsu"
                    "--config"
                    "\${RJ_INSTALLED_CONFIG_DIR}/${RJ_CDNA4_TO_CDNA3_SIM_DBT_CONFIG_NAME}"
                    "--"
                    "bin/${RJ_CDNA4_TO_CDNA3_DISPATCH_TEST_EXE}"
                    "--gtest_filter=Cdna4ToCdna3DbtGuestTest.${_test_name}"
                INSTALL_ENVIRONMENT ${RJ_DBT_GUEST_ASAN_ENV}
            )
        endforeach()

        if(HAS_CDNA3_GPU)
            foreach(_test_name IN LISTS RJ_CDNA4_TO_CDNA3_DISPATCH_RUN_TESTS)
                rj_add_test(
                    NAME "Cdna4ToCdna3DispatchTest.${_test_name}"
                    COMMAND
                        ${RJ_CDNA4_TO_CDNA3_DISPATCH_TEST_EXE}
                        --gtest_filter=Cdna4ToCdna3DispatchTest.${_test_name}
                    WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}
                    TIMEOUT 120
                    INSTALL_COMMAND
                        "bin/${RJ_CDNA4_TO_CDNA3_DISPATCH_TEST_EXE}"
                        "--gtest_filter=Cdna4ToCdna3DispatchTest.${_test_name}"
                )
            endforeach()
            message(
                STATUS
                "CDNA4->CDNA3 dispatch tests enabled (CDNA3 GPU detected)"
            )
        else()
            message(
                STATUS
                "CDNA4->CDNA3 hardware dispatch tests built but NOT registered with CTest "
                "(no CDNA3 GPU)"
            )
        endif()

        # --- HSA DBI nop-asm test: gfx90a kernel patched with inlined nop ---
        # Build always; register with CTest only when a gfx90a GPU is present.
        add_executable(hsa_dbi_nop_asm_test dbi/hsa_dbi_nop_asm_test.cpp)
        target_include_directories(
            hsa_dbi_nop_asm_test
            PRIVATE
                ${PROJECT_SOURCE_DIR}/lib/rocjitsu/include
                ${PROJECT_SOURCE_DIR}/lib/rocjitsu/src
        )
        target_link_libraries(
            hsa_dbi_nop_asm_test
            PRIVATE
                ${RJ_DBT_TEST_LIBS}
                ${HSA_RUNTIME64}
                GTest::gtest
                GTest::gtest_main
        )
        target_link_options(
            hsa_dbi_nop_asm_test
            PRIVATE -Wl,-rpath,${RJ_HSA_LIBRARY_DIR}
        )
        target_compile_definitions(
            hsa_dbi_nop_asm_test
            PRIVATE HAS_HOST_AMDGPU=1
        )
        rj_add_test_path(hsa_dbi_nop_asm_test KERNEL_DIR "${KERNEL_OUTPUT_DIR}")
        # rocjitsu_bin/rocjitsu_shared are needed by the Sim registrations
        # below, which launch this binary through the CLI. A generator
        # expression in a test COMMAND does not create a build dependency.
        add_dependencies(
            hsa_dbi_nop_asm_test
            device_kernels
            rocjitsu_bin
            rocjitsu_shared
        )
        rj_configure_target(hsa_dbi_nop_asm_test TEST)
        if(RJ_INSTALL_TESTS)
            rj_install_test_target(hsa_dbi_nop_asm_test)
        endif()

        # Local helper: register one TEST_F case from hsa_dbi_nop_asm_test as a
        # CTest entry. The gtest suite is HsaDbiNopAsm<arch><policy>, where
        # <arch> names the target (Cdna2, ...) and <policy> is Static or
        # Hardware. Scoped here because it's only used by the calls immediately
        # below.
        #
        # SIM runs the same gtest case through the rocjitsu CLI against a
        # simulated agent instead of the host GPU; it requires CONFIG and
        # CONFIG_NAME naming that target's KMD config, so a new target cannot
        # silently inherit another's. find_gpu_agent() matches on the ISA name, so the
        # fixture binds to whichever agent the launcher supplies and the test
        # source needs no backend knowledge. Only the CTest name encodes the
        # backend; the gtest filter still names the <arch><policy> fixture, as
        # with Cdna4ToCdna3SimulatedDispatchTest.
        function(register_hsa_dbi_nop_asm_case arch policy case)
            cmake_parse_arguments(
                RJ_DBI
                "SIM"
                "TIMEOUT;CONFIG;CONFIG_NAME"
                ""
                ${ARGN}
            )
            set(name "HsaDbiNopAsm${arch}${policy}.${case}")
            if(RJ_DBI_SIM AND (NOT RJ_DBI_CONFIG OR NOT RJ_DBI_CONFIG_NAME))
                message(
                    FATAL_ERROR
                    "register_hsa_dbi_nop_asm_case(${arch} ${policy} ${case} SIM) "
                    "requires CONFIG and CONFIG_NAME"
                )
            endif()
            if(RJ_DBI_SIM)
                if(NOT ROCJITSU_ENABLE_INTERPOSER)
                    return()
                endif()
                set(_ctest_name "HsaDbiNopAsm${arch}Sim.${case}")
                set(_command
                    ${CMAKE_COMMAND}
                    "-DTEST_EXECUTABLE=$<TARGET_FILE:hsa_dbi_nop_asm_test>"
                    "-DTEST_FILTER=${name}"
                    "-DTEST_LAUNCHER=${RJ_CLI}"
                    "-DTEST_CONFIG=${RJ_DBI_CONFIG}"
                    "-DFAIL_ON_SKIP=ON"
                    -P
                    "${PROJECT_SOURCE_DIR}/cmake/rj_run_filtered_gtest.cmake"
                )
                set(_install_command
                    "${CMAKE_COMMAND}"
                    "-DTEST_EXECUTABLE=bin/hsa_dbi_nop_asm_test"
                    "-DTEST_FILTER=${name}"
                    "-DTEST_LAUNCHER=\${RJ_INSTALLED_BINDIR}/rocjitsu"
                    "-DTEST_CONFIG=\${RJ_INSTALLED_CONFIG_DIR}/${RJ_DBI_CONFIG_NAME}"
                    "-DFAIL_ON_SKIP=ON"
                    "-P"
                    "rj_run_filtered_gtest.cmake"
                )
            else()
                set(_ctest_name "${name}")
                set(_command hsa_dbi_nop_asm_test --gtest_filter=${name})
                set(_install_command
                    "bin/hsa_dbi_nop_asm_test"
                    "--gtest_filter=${name}"
                )
            endif()
            set(_timeout)
            if(RJ_DBI_TIMEOUT)
                set(_timeout TIMEOUT ${RJ_DBI_TIMEOUT})
            endif()
            set(_run_serial)
            if(
                policy STREQUAL "Hardware"
                AND (
                    NOT RJ_DBI_SIM
                    OR RJ_ENABLE_ASAN
                    OR RJ_ENABLE_UBSAN
                    OR RJ_ENABLE_TSAN
                    OR RJ_ENABLE_MSAN
                )
            )
                # Real-device queue teardown is unsafe to overlap across these
                # short-lived processes. Sanitized simulator dispatches are
                # CPU-heavy enough that suite-wide parallelism can starve one
                # past its otherwise generous timeout.
                set(_run_serial RUN_SERIAL)
            endif()
            rj_add_test(
                NAME "${_ctest_name}"
                COMMAND ${_command}
                WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}
                INSTALL_COMMAND ${_install_command} ${_timeout} ${_run_serial}
            )
        endfunction()

        # gfx90a / CDNA2.

        # Static-only test: no GPU needed, runs anywhere the binary is built.
        register_hsa_dbi_nop_asm_case(Cdna2 Static PatchedElfActuallyContainsInstrumentation)

        # The same three cases on the simulator. Registered unconditionally so
        # CI covers the DBI dispatch path without a CDNA2 host; the timeouts are
        # the hardware ones scaled for simulated execution.
        register_hsa_dbi_nop_asm_case(
            Cdna2
            Hardware
            PatchedElfLoadsAndValidatesInHsaExecutable
            SIM
            CONFIG ${RJ_CDNA2_KMD_CONFIG}
            CONFIG_NAME ${RJ_CDNA2_KMD_CONFIG_NAME}
            TIMEOUT 300
        )
        register_hsa_dbi_nop_asm_case(
            Cdna2
            Hardware
            PatchedKernelDispatchMatchesOriginal
            SIM
            CONFIG ${RJ_CDNA2_KMD_CONFIG}
            CONFIG_NAME ${RJ_CDNA2_KMD_CONFIG_NAME}
            TIMEOUT 300
        )
        register_hsa_dbi_nop_asm_case(
            Cdna2
            Hardware
            TrampolineIsActuallyExecutedByGpu
            SIM
            CONFIG ${RJ_CDNA2_KMD_CONFIG}
            CONFIG_NAME ${RJ_CDNA2_KMD_CONFIG_NAME}
            TIMEOUT 300
        )

        register_hsa_dbi_nop_asm_case(
            Cdna2
            Hardware
            RejectsAppendedCodePastFileBackedLoad
            SIM
            CONFIG ${RJ_CDNA2_KMD_CONFIG}
            CONFIG_NAME ${RJ_CDNA2_KMD_CONFIG_NAME}
            TIMEOUT 300
        )
        register_hsa_dbi_nop_asm_case(
            Cdna2
            Hardware
            AcceptsAppendedCodeAtFileBackedLoadEnd
            SIM
            CONFIG ${RJ_CDNA2_KMD_CONFIG}
            CONFIG_NAME ${RJ_CDNA2_KMD_CONFIG_NAME}
            TIMEOUT 300
        )

        if(HAS_CDNA2_GPU)
            # Hardware-gated tests. The two that dispatch get an explicit
            # timeout; the load+validate one runs quickly enough for the
            # default.
            register_hsa_dbi_nop_asm_case(
                Cdna2
                Hardware
                PatchedElfLoadsAndValidatesInHsaExecutable
            )
            register_hsa_dbi_nop_asm_case(
                Cdna2
                Hardware
                PatchedKernelDispatchMatchesOriginal
                TIMEOUT 30
            )
            register_hsa_dbi_nop_asm_case(
                Cdna2
                Hardware
                TrampolineIsActuallyExecutedByGpu
                TIMEOUT 30
            )
            message(STATUS "HSA DBI nop-asm test enabled (gfx90a detected)")
        else()
            message(
                STATUS
                "HSA DBI nop-asm hardware cases NOT registered with CTest "
                "(no gfx90a); the Sim cases still run"
            )
        endif()

        # gfx950 / CDNA4.
        #
        # The Sim cases register unconditionally; the bare hardware cases
        # below additionally need HAS_CDNA4_GPU, which no CI runner sets yet.
        # Both select the Cdna4Hardware gtest suite by filter, the same way the
        # CDNA2 ones do.
        register_hsa_dbi_nop_asm_case(Cdna4 Static PatchedElfActuallyContainsInstrumentation)
        register_hsa_dbi_nop_asm_case(
            Cdna4
            Hardware
            PatchedElfLoadsAndValidatesInHsaExecutable
            SIM
            CONFIG ${RJ_CDNA4_KMD_CONFIG}
            CONFIG_NAME ${RJ_CDNA4_KMD_CONFIG_NAME}
            TIMEOUT 300
        )
        register_hsa_dbi_nop_asm_case(
            Cdna4
            Hardware
            PatchedKernelDispatchMatchesOriginal
            SIM
            CONFIG ${RJ_CDNA4_KMD_CONFIG}
            CONFIG_NAME ${RJ_CDNA4_KMD_CONFIG_NAME}
            TIMEOUT 300
        )
        register_hsa_dbi_nop_asm_case(
            Cdna4
            Hardware
            TrampolineIsActuallyExecutedByGpu
            SIM
            CONFIG ${RJ_CDNA4_KMD_CONFIG}
            CONFIG_NAME ${RJ_CDNA4_KMD_CONFIG_NAME}
            TIMEOUT 300
        )

        if(HAS_CDNA4_GPU)
            register_hsa_dbi_nop_asm_case(
                Cdna4
                Hardware
                PatchedElfLoadsAndValidatesInHsaExecutable
            )
            register_hsa_dbi_nop_asm_case(
                Cdna4
                Hardware
                PatchedKernelDispatchMatchesOriginal
                TIMEOUT 30
            )
            register_hsa_dbi_nop_asm_case(
                Cdna4
                Hardware
                TrampolineIsActuallyExecutedByGpu
                TIMEOUT 30
            )
            message(STATUS "HSA DBI nop-asm test enabled (gfx950 detected)")
        else()
            message(
                STATUS
                "HSA DBI nop-asm hardware cases NOT registered with CTest "
                "(no gfx950); the Sim cases still run"
            )
        endif()

        # gfx1201 / RDNA4. First RDNA target through the CLI launcher; the DBI
        # envelope itself is already RDNA4-validated by dbi_spill_sim_test.
        register_hsa_dbi_nop_asm_case(Rdna4 Static PatchedElfActuallyContainsInstrumentation)
        register_hsa_dbi_nop_asm_case(
            Rdna4
            Hardware
            PatchedElfLoadsAndValidatesInHsaExecutable
            SIM
            CONFIG ${RJ_RDNA4_KMD_CONFIG}
            CONFIG_NAME ${RJ_RDNA4_KMD_CONFIG_NAME}
            TIMEOUT 300
        )
        register_hsa_dbi_nop_asm_case(
            Rdna4
            Hardware
            PatchedKernelDispatchMatchesOriginal
            SIM
            CONFIG ${RJ_RDNA4_KMD_CONFIG}
            CONFIG_NAME ${RJ_RDNA4_KMD_CONFIG_NAME}
            TIMEOUT 300
        )
        register_hsa_dbi_nop_asm_case(
            Rdna4
            Hardware
            TrampolineIsActuallyExecutedByGpu
            SIM
            CONFIG ${RJ_RDNA4_KMD_CONFIG}
            CONFIG_NAME ${RJ_RDNA4_KMD_CONFIG_NAME}
            TIMEOUT 300
        )

        if(HAS_GFX1201_GPU)
            register_hsa_dbi_nop_asm_case(
                Rdna4
                Hardware
                PatchedElfLoadsAndValidatesInHsaExecutable
            )
            register_hsa_dbi_nop_asm_case(
                Rdna4
                Hardware
                PatchedKernelDispatchMatchesOriginal
                TIMEOUT 30
            )
            register_hsa_dbi_nop_asm_case(
                Rdna4
                Hardware
                TrampolineIsActuallyExecutedByGpu
                TIMEOUT 30
            )
            message(STATUS "HSA DBI nop-asm test enabled (gfx1201 detected)")
        else()
            message(
                STATUS
                "HSA DBI nop-asm hardware cases NOT registered with CTest "
                "(no gfx1201); the Sim cases still run"
            )
        endif()

        # Pin the FAIL_ON_SKIP guard, the way GtestFilterGuard.RejectsMissingTest
        # pins the zero-test guard. Launching the gfx90a fixture against a
        # simulated gfx942 selects one test, find_gpu_agent() finds no match,
        # and GoogleTest exits 0 after skipping it -- so success here means the
        # wrapper turned that skip into a failure instead of a false pass.
        add_test(
            NAME GtestFilterGuard.RejectsSkippedTest
            COMMAND
                ${CMAKE_COMMAND}
                "-DTEST_EXECUTABLE=$<TARGET_FILE:hsa_dbi_nop_asm_test>"
                "-DTEST_FILTER=HsaDbiNopAsmCdna2Hardware.PatchedElfLoadsAndValidatesInHsaExecutable"
                "-DTEST_LAUNCHER=${RJ_CLI}"
                "-DTEST_CONFIG=${RJ_CDNA3_KMD_CONFIG}" -DFAIL_ON_SKIP=ON -P
                "${PROJECT_SOURCE_DIR}/cmake/rj_run_filtered_gtest.cmake"
        )
        set_tests_properties(
            GtestFilterGuard.RejectsSkippedTest
            PROPERTIES WILL_FAIL TRUE TIMEOUT 300
        )
        if(NOT ROCJITSU_ENABLE_INTERPOSER)
            set_tests_properties(
                GtestFilterGuard.RejectsSkippedTest
                PROPERTIES DISABLED TRUE
            )
        endif()

        # --- HSA DBI nop-probe smoke test: gfx90a kernel patched to CALL the
        # compiled rj_nop_probe via an s_swappc_b64 trampoline (PC01-B). Needs
        # the compiled probe fixture (amdclang++ + clang-offload-bundler), so it
        # is built only when HAS_PROBE_FIXTURES. Static case registers anywhere;
        # hardware cases register only with a gfx90a GPU.
        if(HAS_PROBE_FIXTURES)
            add_executable(
                hsa_dbi_nop_probe_test
                dbi/hsa_dbi_nop_probe_test.cpp
            )
            target_include_directories(
                hsa_dbi_nop_probe_test
                PRIVATE
                    ${PROJECT_SOURCE_DIR}/lib/rocjitsu/include
                    ${PROJECT_SOURCE_DIR}/lib/rocjitsu/src
            )
            target_link_libraries(
                hsa_dbi_nop_probe_test
                PRIVATE
                    ${RJ_DBT_TEST_LIBS}
                    ${HSA_RUNTIME64}
                    GTest::gtest
                    GTest::gtest_main
            )
            target_link_options(
                hsa_dbi_nop_probe_test
                PRIVATE -Wl,-rpath,${RJ_HSA_LIBRARY_DIR}
            )
            target_compile_definitions(
                hsa_dbi_nop_probe_test
                PRIVATE HAS_HOST_AMDGPU=1
            )
            rj_add_test_path(hsa_dbi_nop_probe_test KERNEL_DIR "${KERNEL_OUTPUT_DIR}")
            # rocjitsu_bin/rocjitsu_shared are needed by the Sim registrations
            # below, which launch this binary through the CLI. A generator
            # expression in a test COMMAND does not create a build dependency.
            add_dependencies(
                hsa_dbi_nop_probe_test
                device_kernels
                probe_rj_nop_probe_gfx90a
                probe_rj_nop_probe_gfx950
                probe_rj_nop_probe_gfx1201
                rocjitsu_bin
                rocjitsu_shared
            )
            rj_configure_target(hsa_dbi_nop_probe_test TEST)
            if(RJ_INSTALL_TESTS)
                rj_install_test_target(hsa_dbi_nop_probe_test)
            endif()

            # Local helper: register one TEST_F case as a CTest entry, in both the
            # build tree and (under RJ_INSTALL_TESTS) the installed CTest tree.
            # The gtest suite is HsaDbiNopProbe<arch><policy>, as in
            # register_hsa_dbi_nop_asm_case above; SIM likewise requires CONFIG
            # and CONFIG_NAME.
            function(register_hsa_dbi_nop_probe_case arch policy case)
                cmake_parse_arguments(
                    RJ_DBIP
                    "SIM"
                    "TIMEOUT;CONFIG;CONFIG_NAME"
                    ""
                    ${ARGN}
                )
                set(name "HsaDbiNopProbe${arch}${policy}.${case}")
                if(
                    RJ_DBIP_SIM
                    AND (NOT RJ_DBIP_CONFIG OR NOT RJ_DBIP_CONFIG_NAME)
                )
                    message(
                        FATAL_ERROR
                        "register_hsa_dbi_nop_probe_case(${arch} ${policy} ${case} SIM) "
                        "requires CONFIG and CONFIG_NAME"
                    )
                endif()
                if(RJ_DBIP_SIM)
                    if(NOT ROCJITSU_ENABLE_INTERPOSER)
                        return()
                    endif()
                    set(_ctest_name "HsaDbiNopProbe${arch}Sim.${case}")
                    set(_command
                        ${CMAKE_COMMAND}
                        "-DTEST_EXECUTABLE=$<TARGET_FILE:hsa_dbi_nop_probe_test>"
                        "-DTEST_FILTER=${name}"
                        "-DTEST_LAUNCHER=${RJ_CLI}"
                        "-DTEST_CONFIG=${RJ_DBIP_CONFIG}"
                        "-DFAIL_ON_SKIP=ON"
                        -P
                        "${PROJECT_SOURCE_DIR}/cmake/rj_run_filtered_gtest.cmake"
                    )
                    set(_install_command
                        "${CMAKE_COMMAND}"
                        "-DTEST_EXECUTABLE=bin/hsa_dbi_nop_probe_test"
                        "-DTEST_FILTER=${name}"
                        "-DTEST_LAUNCHER=\${RJ_INSTALLED_BINDIR}/rocjitsu"
                        "-DTEST_CONFIG=\${RJ_INSTALLED_CONFIG_DIR}/${RJ_DBIP_CONFIG_NAME}"
                        "-DFAIL_ON_SKIP=ON"
                        "-P"
                        "rj_run_filtered_gtest.cmake"
                    )
                else()
                    set(_ctest_name "${name}")
                    set(_command hsa_dbi_nop_probe_test --gtest_filter=${name})
                    set(_install_command
                        "bin/hsa_dbi_nop_probe_test"
                        "--gtest_filter=${name}"
                    )
                endif()
                set(_timeout)
                if(RJ_DBIP_TIMEOUT)
                    set(_timeout TIMEOUT ${RJ_DBIP_TIMEOUT})
                endif()
                set(_run_serial)
                if(
                    policy STREQUAL "Hardware"
                    AND (
                        NOT RJ_DBIP_SIM
                        OR RJ_ENABLE_ASAN
                        OR RJ_ENABLE_UBSAN
                        OR RJ_ENABLE_TSAN
                        OR RJ_ENABLE_MSAN
                    )
                )
                    set(_run_serial RUN_SERIAL)
                endif()
                rj_add_test(
                    NAME "${_ctest_name}"
                    COMMAND ${_command}
                    WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}
                    INSTALL_COMMAND
                        ${_install_command}
                        ${_timeout}
                        ${_run_serial}
                )
            endfunction()

            # gfx90a / CDNA2.

            # Static-only test: no GPU needed, runs anywhere the binary builds.
            register_hsa_dbi_nop_probe_case(
                Cdna2
                Static
                PatchedElfContainsProbeCallInstrumentation
            )

            # The same three cases on the simulator, registered unconditionally
            # so CI covers the probe-call dispatch path without a CDNA2 host.
            register_hsa_dbi_nop_probe_case(
                Cdna2
                Hardware
                PatchedElfLoadsAndValidatesInHsaExecutable
                SIM
                CONFIG ${RJ_CDNA2_KMD_CONFIG}
                CONFIG_NAME ${RJ_CDNA2_KMD_CONFIG_NAME}
                TIMEOUT 300
            )
            register_hsa_dbi_nop_probe_case(
                Cdna2
                Hardware
                PatchedKernelDispatchMatchesOriginal
                SIM
                CONFIG ${RJ_CDNA2_KMD_CONFIG}
                CONFIG_NAME ${RJ_CDNA2_KMD_CONFIG_NAME}
                TIMEOUT 300
            )
            register_hsa_dbi_nop_probe_case(
                Cdna2
                Hardware
                ProbeBodyIsActuallyCalledByGpu
                SIM
                CONFIG ${RJ_CDNA2_KMD_CONFIG}
                CONFIG_NAME ${RJ_CDNA2_KMD_CONFIG_NAME}
                TIMEOUT 300
            )

            if(HAS_CDNA2_GPU)
                register_hsa_dbi_nop_probe_case(
                    Cdna2
                    Hardware
                    PatchedElfLoadsAndValidatesInHsaExecutable
                )
                # The dispatch + sabotage cases prove the probe executes on the
                # GPU. They (temporarily) require the register-padded fixture
                # kernel vector_add_probe, granting the s[30:31] link pair
                register_hsa_dbi_nop_probe_case(
                    Cdna2
                    Hardware
                    PatchedKernelDispatchMatchesOriginal
                    TIMEOUT 30
                )
                register_hsa_dbi_nop_probe_case(
                    Cdna2
                    Hardware
                    ProbeBodyIsActuallyCalledByGpu
                    TIMEOUT 30
                )
                message(
                    STATUS
                    "HSA DBI nop-probe smoke test enabled (gfx90a detected)"
                )
            else()
                message(
                    STATUS
                    "HSA DBI nop-probe hardware cases NOT registered with "
                    "CTest (no gfx90a); the Sim cases still run"
                )
            endif()

            # gfx950 / CDNA4. Gated as for the nop-asm test above.
            register_hsa_dbi_nop_probe_case(
                Cdna4
                Static
                PatchedElfContainsProbeCallInstrumentation
            )
            register_hsa_dbi_nop_probe_case(
                Cdna4
                Hardware
                PatchedElfLoadsAndValidatesInHsaExecutable
                SIM
                CONFIG ${RJ_CDNA4_KMD_CONFIG}
                CONFIG_NAME ${RJ_CDNA4_KMD_CONFIG_NAME}
                TIMEOUT 300
            )
            register_hsa_dbi_nop_probe_case(
                Cdna4
                Hardware
                PatchedKernelDispatchMatchesOriginal
                SIM
                CONFIG ${RJ_CDNA4_KMD_CONFIG}
                CONFIG_NAME ${RJ_CDNA4_KMD_CONFIG_NAME}
                TIMEOUT 300
            )
            register_hsa_dbi_nop_probe_case(
                Cdna4
                Hardware
                ProbeBodyIsActuallyCalledByGpu
                SIM
                CONFIG ${RJ_CDNA4_KMD_CONFIG}
                CONFIG_NAME ${RJ_CDNA4_KMD_CONFIG_NAME}
                TIMEOUT 300
            )

            if(HAS_CDNA4_GPU)
                register_hsa_dbi_nop_probe_case(
                    Cdna4
                    Hardware
                    PatchedElfLoadsAndValidatesInHsaExecutable
                )
                register_hsa_dbi_nop_probe_case(
                    Cdna4
                    Hardware
                    PatchedKernelDispatchMatchesOriginal
                    TIMEOUT 30
                )
                register_hsa_dbi_nop_probe_case(
                    Cdna4
                    Hardware
                    ProbeBodyIsActuallyCalledByGpu
                    TIMEOUT 30
                )
                message(
                    STATUS
                    "HSA DBI nop-probe smoke test enabled (gfx950 detected)"
                )
            else()
                message(
                    STATUS
                    "HSA DBI nop-probe hardware cases NOT registered with "
                    "CTest (no gfx950); the Sim cases still run"
                )
            endif()

            # gfx1201 / RDNA4, gated as for the nop-asm test above.
            register_hsa_dbi_nop_probe_case(
                Rdna4
                Static
                PatchedElfContainsProbeCallInstrumentation
            )
            register_hsa_dbi_nop_probe_case(
                Rdna4
                Hardware
                PatchedElfLoadsAndValidatesInHsaExecutable
                SIM
                CONFIG ${RJ_RDNA4_KMD_CONFIG}
                CONFIG_NAME ${RJ_RDNA4_KMD_CONFIG_NAME}
                TIMEOUT 300
            )
            register_hsa_dbi_nop_probe_case(
                Rdna4
                Hardware
                PatchedKernelDispatchMatchesOriginal
                SIM
                CONFIG ${RJ_RDNA4_KMD_CONFIG}
                CONFIG_NAME ${RJ_RDNA4_KMD_CONFIG_NAME}
                TIMEOUT 300
            )
            register_hsa_dbi_nop_probe_case(
                Rdna4
                Hardware
                ProbeBodyIsActuallyCalledByGpu
                SIM
                CONFIG ${RJ_RDNA4_KMD_CONFIG}
                CONFIG_NAME ${RJ_RDNA4_KMD_CONFIG_NAME}
                TIMEOUT 300
            )

            if(HAS_GFX1201_GPU)
                register_hsa_dbi_nop_probe_case(
                    Rdna4
                    Hardware
                    PatchedElfLoadsAndValidatesInHsaExecutable
                )
                register_hsa_dbi_nop_probe_case(
                    Rdna4
                    Hardware
                    PatchedKernelDispatchMatchesOriginal
                    TIMEOUT 30
                )
                register_hsa_dbi_nop_probe_case(
                    Rdna4
                    Hardware
                    ProbeBodyIsActuallyCalledByGpu
                    TIMEOUT 30
                )
                message(
                    STATUS
                    "HSA DBI nop-probe smoke test enabled (gfx1201 detected)"
                )
            else()
                message(
                    STATUS
                    "HSA DBI nop-probe hardware cases NOT registered with "
                    "CTest (no gfx1201); the Sim cases still run"
                )
            endif()
        else()
            message(
                STATUS
                "HSA DBI nop-probe smoke test disabled (no probe fixtures; "
                "needs amdclang++ + clang-offload-bundler)"
            )
        endif()
    endif()
else()
    message(STATUS "HSA init test disabled (libhsa-runtime64 not found)")
endif()

# --- HIP tests (requires amdclang++ + CLI launcher) ---

rj_amdcxx_supports_arch(RJ_AMDCXX_SUPPORTS_GFX1250 "${AMDCXX}" gfx1250)
set(RJ_ENABLE_HIP_TESTS ON)
rj_find_rocm_library(HIP_RUNTIME64 amdhip64)
set(RJ_HIP_RUNTIME_SUPPORTS_TEST_ARCH FALSE)
set(RJ_HIP_RUNTIME_SUPPORTS_GFX950 FALSE)
set(RJ_HIP_RUNTIME_SUPPORTS_GFX942 FALSE)
set(RJ_HIP_RUNTIME_SUPPORTS_GFX1250 FALSE)

function(rj_hip_runtime_supports_arch out_var arch)
    set(_supports FALSE)
    if(HIP_RUNTIME64)
        # Recent HIP runtimes reject agents whose PCI ID/ISA are not in their
        # device table, even when ROCR can enumerate the agent. Gate CTest
        # registration by the user-space runtime's advertised architectures so
        # unsupported targets do not fail before exercising rocjitsu.
        file(STRINGS "${HIP_RUNTIME64}" _rj_hip_arch_strings REGEX "${arch}")
        if(_rj_hip_arch_strings)
            set(_supports TRUE)
        endif()
    endif()
    set(${out_var} "${_supports}" PARENT_SCOPE)
endfunction()

if(NOT AMDCXX)
    set(RJ_ENABLE_HIP_TESTS OFF)
    message(STATUS "HIP tests disabled (amdclang++ not found)")
elseif(NOT RJ_HAS_HIP_KERNEL_TOOLCHAIN)
    set(RJ_ENABLE_HIP_TESTS OFF)
    message(STATUS "HIP tests disabled (HIP compilation probe failed)")
elseif(NOT HSA_RUNTIME64)
    set(RJ_ENABLE_HIP_TESTS OFF)
    message(STATUS "HIP tests disabled (libhsa-runtime64 not found)")
elseif(NOT HIP_RUNTIME64)
    set(RJ_ENABLE_HIP_TESTS OFF)
    message(STATUS "HIP tests disabled (libamdhip64 not found)")
elseif(CMAKE_CXX_COMPILER_ID STREQUAL "GNU" AND RJ_SANITIZER_LINK_OPTIONS)
    set(RJ_ENABLE_HIP_TESTS OFF)
    message(STATUS "HIP tests disabled (GNU host compiler with sanitizers)")
endif()

if(RJ_ENABLE_HIP_TESTS)
    rj_hip_runtime_supports_arch(
        RJ_HIP_RUNTIME_SUPPORTS_TEST_ARCH
        "${RJ_HIP_TEST_ARCH}"
    )
    rj_hip_runtime_supports_arch(RJ_HIP_RUNTIME_SUPPORTS_GFX950 "gfx950")
    rj_hip_runtime_supports_arch(RJ_HIP_RUNTIME_SUPPORTS_GFX942 "gfx942")
    rj_hip_runtime_supports_arch(RJ_HIP_RUNTIME_SUPPORTS_GFX1250 "gfx1250")
    rj_hip_runtime_supports_arch(RJ_HIP_RUNTIME_SUPPORTS_GFX1251 "gfx1251")
endif()

if(RJ_ENABLE_HIP_TESTS)
    set(GTEST_INC ${googletest_SOURCE_DIR}/googletest/include)
    set(GTEST_LIB_DIR ${CMAKE_BINARY_DIR}/lib)
    set(RJ_HIP_SANITIZER_FLAGS)
    foreach(_rj_sanitizer_flag IN LISTS RJ_SANITIZER_COMPILE_OPTIONS)
        list(APPEND RJ_HIP_SANITIZER_FLAGS -Xarch_host ${_rj_sanitizer_flag})
    endforeach()
    set(RJ_HIP_SANITIZER_LINK_FLAGS)
    foreach(_rj_sanitizer_flag IN LISTS RJ_SANITIZER_LINK_OPTIONS)
        list(
            APPEND RJ_HIP_SANITIZER_LINK_FLAGS
            -Xarch_host
            ${_rj_sanitizer_flag}
        )
    endforeach()

    # Helper: build a HIP test binary with amdclang++ + gtest.
    function(rj_add_hip_test TEST_NAME)
        cmake_parse_arguments(
            ARG
            ""
            "ARCH;SOURCE"
            "DEPENDENCIES;EXTRA_LIBS"
            ${ARGN}
        )
        if(NOT ARG_ARCH)
            set(ARG_ARCH ${RJ_HIP_TEST_ARCH})
        endif()
        if(ARG_SOURCE)
            set(HIP_TEST_SRC ${CMAKE_CURRENT_SOURCE_DIR}/${ARG_SOURCE})
        else()
            set(HIP_TEST_SRC ${CMAKE_CURRENT_SOURCE_DIR}/${TEST_NAME}.cpp)
        endif()
        set(HIP_TEST_BIN ${CMAKE_CURRENT_BINARY_DIR}/${TEST_NAME})
        set(HIP_EXTRA_LIBS)
        if(ARG_EXTRA_LIBS)
            set(HIP_EXTRA_LIBS -x none ${ARG_EXTRA_LIBS})
        endif()
        add_custom_command(
            OUTPUT ${HIP_TEST_BIN}
            COMMAND
                ${AMDCXX} -x hip --offload-arch=${ARG_ARCH}
                --rocm-path=${ROCM_PATH} -std=c++20 -O2 -fno-exceptions
                ${RJ_HIP_SANITIZER_FLAGS} -isystem ${GTEST_INC}
                -I${CMAKE_CURRENT_SOURCE_DIR}
                -I${PROJECT_SOURCE_DIR}/lib/util/include -o ${HIP_TEST_BIN}
                ${HIP_TEST_SRC} ${HIP_EXTRA_LIBS} -L${GTEST_LIB_DIR} -lgtest
                -lpthread -Wl,-rpath,${GTEST_LIB_DIR}
                -Wl,-rpath,${RJ_HSA_LIBRARY_DIR} ${RJ_HIP_SANITIZER_LINK_FLAGS}
            DEPENDS
                ${HIP_TEST_SRC}
                ${AMDCXX}
                ${ARG_DEPENDENCIES}
                GTest::gtest
                GTest::gtest_main
            COMMENT "Building ${TEST_NAME} with amdclang++ -x hip (${ARG_ARCH})"
            VERBATIM
        )
        add_custom_target(${TEST_NAME}_target ALL DEPENDS ${HIP_TEST_BIN})
        add_dependencies(${TEST_NAME}_target rocjitsu_bin rocjitsu_shared)
        if(RJ_INSTALL_TESTS)
            rj_install_test_program(${HIP_TEST_BIN})
        endif()
    endfunction()

    # Helper: register a HIP test case run through the CLI launcher.
    function(rj_add_hip_test_case TEST_BIN TEST_CASE)
        cmake_parse_arguments(
            ARG
            ""
            "CONFIG;INSTALL_CONFIG;NAME;TIMEOUT"
            "ENVIRONMENT"
            ${ARGN}
        )
        if(NOT ARG_CONFIG)
            set(ARG_CONFIG ${RJ_CDNA4_KMD_CONFIG})
        endif()
        if(NOT ARG_NAME)
            set(ARG_NAME ${TEST_CASE})
        endif()
        if(RJ_HIP_ASAN_ENV)
            set(_has_asan_options FALSE)
            foreach(_env_entry IN LISTS ARG_ENVIRONMENT)
                if(_env_entry MATCHES "^ASAN_OPTIONS=")
                    set(_has_asan_options TRUE)
                    break()
                endif()
            endforeach()
            if(NOT _has_asan_options)
                list(APPEND ARG_ENVIRONMENT ${RJ_HIP_ASAN_ENV})
            endif()
        endif()
        if(RJ_HIP_TSAN_ENV)
            set(_has_tsan_options FALSE)
            foreach(_env_entry IN LISTS ARG_ENVIRONMENT)
                if(_env_entry MATCHES "^TSAN_OPTIONS=")
                    set(_has_tsan_options TRUE)
                    break()
                endif()
            endforeach()
            if(NOT _has_tsan_options)
                list(APPEND ARG_ENVIRONMENT ${RJ_HIP_TSAN_ENV})
            endif()
        endif()
        if(ARG_INSTALL_CONFIG)
            set(_install_config "${ARG_INSTALL_CONFIG}")
        else()
            get_filename_component(_install_config_name "${ARG_CONFIG}" NAME)
            set(_install_config
                "\${RJ_INSTALLED_CONFIG_DIR}/${_install_config_name}"
            )
        endif()
        set(_install_env)
        foreach(_env_entry IN LISTS ARG_ENVIRONMENT)
            if(_env_entry MATCHES "^ROCJITSU_HIPKITTENS_KERNEL_DIR=")
                # The build-tree value points at KERNEL_OUTPUT_DIR, which does not
                # exist in an install tree. The hipkittens .hsaco fixtures are
                # installed alongside the other kernels, so point the installed
                # test at the installed kernel directory instead.
                list(
                    APPEND _install_env
                    "ROCJITSU_HIPKITTENS_KERNEL_DIR=\${RJ_INSTALLED_KERNEL_DIR}"
                )
            elseif(
                _env_entry MATCHES "^(ROCJITSU_RUNTIME_DIR|RJ_SINK_DIR)=(.*)$"
            )
                set(_env_name "${CMAKE_MATCH_1}")
                set(_env_value "${CMAKE_MATCH_2}")
                if(IS_ABSOLUTE "${_env_value}")
                    file(
                        RELATIVE_PATH
                        _env_relpath
                        "${CMAKE_CURRENT_BINARY_DIR}"
                        "${_env_value}"
                    )
                    if(_env_relpath MATCHES "^\\.\\.")
                        get_filename_component(
                            _env_relpath
                            "${_env_value}"
                            NAME
                        )
                    endif()
                    list(
                        APPEND _install_env
                        "${_env_name}=runtime/${_env_relpath}"
                    )
                else()
                    list(APPEND _install_env "${_env_entry}")
                endif()
            elseif(_env_entry STREQUAL "${RJ_HIP_TSAN_ENV}")
                list(APPEND _install_env "${RJ_HIP_TSAN_INSTALL_ENV}")
            else()
                list(APPEND _install_env "${_env_entry}")
            endif()
        endforeach()
        set(_test_args
            NAME
            ${ARG_NAME}
            COMMAND
            ${CMAKE_COMMAND}
            "-DTEST_EXECUTABLE=${CMAKE_CURRENT_BINARY_DIR}/${TEST_BIN}"
            "-DTEST_FILTER=${TEST_CASE}"
            "-DTEST_LAUNCHER=${RJ_CLI}"
            "-DTEST_CONFIG=${ARG_CONFIG}"
            -P
            "${PROJECT_SOURCE_DIR}/cmake/rj_run_filtered_gtest.cmake"
            INSTALL_COMMAND
            "${CMAKE_COMMAND}"
            "-DTEST_EXECUTABLE=bin/${TEST_BIN}"
            "-DTEST_FILTER=${TEST_CASE}"
            "-DTEST_LAUNCHER=\${RJ_INSTALLED_BINDIR}/rocjitsu"
            "-DTEST_CONFIG=${_install_config}"
            "-P"
            "rj_run_filtered_gtest.cmake"
        )
        if(RJ_INSTALL_TESTS AND _install_env)
            list(APPEND _test_args INSTALL_ENVIRONMENT ${_install_env})
        endif()
        if(ARG_ENVIRONMENT)
            list(APPEND _test_args ENVIRONMENT ${ARG_ENVIRONMENT})
        endif()
        if(ARG_TIMEOUT)
            list(APPEND _test_args TIMEOUT ${ARG_TIMEOUT})
        endif()
        rj_add_test(REQUIRES_INTERPOSER ${_test_args})
    endfunction()

    if(RJ_HIP_RUNTIME_SUPPORTS_TEST_ARCH)
        rj_add_hip_test(hip_statistics_shutdown ARCH ${RJ_HIP_TEST_ARCH})
        rj_add_test(
            REQUIRES_INTERPOSER
            NAME ProviderShutdownTest.Hip
            COMMAND
                ${RJ_PROVIDER_SHUTDOWN_TEST} ${RJ_HIP_TEST_CONFIG}
                --hip ${CMAKE_CURRENT_BINARY_DIR}/hip_statistics_shutdown
            ENVIRONMENT ${RJ_HIP_ASAN_ENV} ${RJ_HIP_TSAN_ENV}
            TIMEOUT 300
        )
        rj_add_test(
            REQUIRES_INTERPOSER
            NAME StatisticsShutdownTest
            COMMAND
                ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/stats/test_statistics_shutdown.py
                --launcher $<TARGET_FILE:rocjitsu_bin>
                --fixture ${CMAKE_CURRENT_BINARY_DIR}/hip_statistics_shutdown
                --config ${RJ_HIP_TEST_CONFIG}
                --converter ${PROJECT_SOURCE_DIR}/scripts/rocjitsu-stats.py
            ENVIRONMENT ${RJ_HIP_ASAN_ENV} ${RJ_HIP_TSAN_ENV}
            TIMEOUT 300
        )
        rj_add_hip_test(hip_memcpy_test ARCH ${RJ_HIP_TEST_ARCH})
        rj_add_hip_test_case(
            hip_memcpy_test
            "HipMemcpyTest.RoundTripFloat"
            CONFIG ${RJ_HIP_TEST_CONFIG}
        )
        rj_add_hip_test_case(
            hip_memcpy_test
            "HipMemcpyTest.RoundTripInt"
            CONFIG ${RJ_HIP_TEST_CONFIG}
        )
        rj_add_hip_test_case(
            hip_memcpy_test
            "HipMemcpyTest.VmmShareableAliasesRoundTrip"
            CONFIG ${RJ_HIP_TEST_CONFIG}
        )
        # These cases reach ROCr's pinned SDMA blit, and both sanitizers
        # report that library rather than rocjitsu. TSan sees the blit's memcpy
        # into the ring but not the release store on the doorbell that follows
        # it, because libhsa-runtime64 is not instrumented; the pair it forms
        # with the acquire load in poll_doorbells() is therefore invisible and
        # the fetch looks unordered. LSan reports ~5.7 KB allocated entirely
        # within that library, in frames with no rocjitsu caller. Neither is
        # actionable from here, and suppressing them by file would hide the same
        # classes of defect on the paths rocjitsu does own. The cases still run
        # in regular builds, in both local and daemon mode, to cover transfers
        # and LDS reuse.
        if(NOT RJ_ENABLE_ASAN AND NOT RJ_ENABLE_TSAN)
            rj_add_test(
                REQUIRES_INTERPOSER
                NAME HipMemcpyTest.RegisteredCopyDuringStandardClose
                COMMAND
                    $<TARGET_FILE:rocjitsu_test_bin> --config ${RJ_HIP_TEST_CONFIG} --
                    ${CMAKE_CURRENT_BINARY_DIR}/hip_memcpy_test
                    --gtest_filter=HipMemcpyTest.RegisteredCopyDuringStandardClose
                TIMEOUT 120
            )
            rj_add_hip_test_case(
                hip_memcpy_test
                "HipMemcpyTest.MaskedStreamLdsReuse"
                CONFIG ${RJ_HIP_TEST_CONFIG}
            )
            rj_add_hip_test_case(
                hip_memcpy_test
                "HipMemcpyTest.RoundTripPageableAbovePinThreshold"
                CONFIG ${RJ_HIP_TEST_CONFIG}
            )
        endif()
        rj_add_hip_test_case(
            hip_memcpy_test
            "HipMemcpyTest.DeviceToDevice"
            CONFIG ${RJ_HIP_TEST_CONFIG}
        )
        rj_add_hip_test(hip_vector_add_test ARCH ${RJ_HIP_TEST_ARCH})
        rj_add_hip_test_case(
            hip_vector_add_test
            "HipVectorAddTest.CorrectResult"
            CONFIG ${RJ_HIP_TEST_CONFIG}
        )
        rj_add_hip_test(hip_local_rank_device_test ARCH ${RJ_HIP_TEST_ARCH})
        rj_add_test(
            REQUIRES_INTERPOSER
            NAME RocjitsuProcessGridLocalRankDevice
            COMMAND
                ${CMAKE_COMMAND} -E env
                ROCJITSU_RUNTIME_DIR=${CMAKE_CURRENT_BINARY_DIR}/runtime/RocjitsuProcessGridLocalRankDevice
                $<TARGET_FILE:rocjitsu_bin> --profile mi350x --gpus-per-node 2
                --nproc-per-node 2 --
                ${CMAKE_CURRENT_BINARY_DIR}/hip_local_rank_device_test
                --gtest_filter=HipLocalRankDeviceTest.LocalRankNamesVisibleDevice
            ENVIRONMENT ${RJ_HIP_ASAN_ENV} ${RJ_HIP_TSAN_ENV}
            TIMEOUT 120
        )
        set_tests_properties(
            RocjitsuProcessGridLocalRankDevice
            PROPERTIES
                ENVIRONMENT_MODIFICATION "${_rj_process_grid_unset_visibility}"
        )
        if(TARGET rocjitsu_plugin_instruction-mix_so)
            add_dependencies(
                hip_vector_add_test_target
                rocjitsu_plugin_instruction-mix_so
            )
        endif()
        if(ROCJITSU_ENABLE_INTERPOSER)
            add_test(
                NAME RocjitsuPluginRepeatedMissingHipLaunch
                COMMAND
                    ${CMAKE_COMMAND}
                    "-DTEST_EXECUTABLE=$<TARGET_FILE:rocjitsu_bin>"
                    "-DTEST_ARGS=--config;${RJ_HIP_TEST_CONFIG};--plugin;missing;--plugin;instruction-mix;--;${CMAKE_CURRENT_BINARY_DIR}/hip_vector_add_test;--gtest_filter=HipVectorAddTest.CorrectResult"
                    "-DTEST_REGEX=required plugin 'missing' failed to load" -P
                    ${_rj_cli_failure_script}
            )
        endif()
        if(RJ_HIP_TEST_ARCH MATCHES "^(gfx942|gfx950)$")
            rj_add_hip_test(
                hip_instruction_failure_test
                ARCH ${RJ_HIP_TEST_ARCH}
                DEPENDENCIES
                    instruction_failure_test_util.h
                    sanitizer_diagnostic_test_util.h
            )
            rj_add_hip_test_case(
                hip_instruction_failure_test
                "HipInstructionFailureTest.UnsupportedInstructionExitsWithFailure"
                CONFIG ${RJ_HIP_TEST_CONFIG}
                TIMEOUT 20
            )
            rj_add_hip_test_case(
                hip_instruction_failure_test
                "HipInstructionFailureTest.DecodeFailureExitsWithFailure"
                CONFIG ${RJ_HIP_TEST_CONFIG}
                TIMEOUT 20
            )
        endif()

        # --- Daemon RPC tests (gtest-driven) ---
        # A gtest fixture manages the daemon lifecycle: fork+exec the daemon in
        # SetUp, run the HIP test binary as a subprocess, tear down in TearDown.
        _rj_path_from_installed_test_bin(
            _rj_installed_daemon_config
            "${CMAKE_INSTALL_DATADIR}/rocjitsu/configs"
            "${RJ_HIP_TEST_CONFIG_NAME}"
        )
        _rj_path_from_installed_test_bin(
            _rj_installed_preload_lib
            "${RJ_INSTALL_TEST_BIN_DIR}"
            "${CMAKE_SHARED_LIBRARY_PREFIX}rocjitsu_test_interposer${CMAKE_SHARED_LIBRARY_SUFFIX}"
        )
        if(RJ_INSTALL_TESTS)
            install(
                TARGETS rocjitsu_test_interposer
                LIBRARY DESTINATION ${RJ_INSTALL_TEST_BIN_DIR}
            )
        endif()

        # Daemon-mode plugin coverage uses a placeholder sink directory that
        # the test rewrites to a private runtime path.
        set(RJ_TEST_SINK_DIR "__RJ_DAEMON_SINK_DIR__")
        configure_file(
            ${CMAKE_CURRENT_SOURCE_DIR}/logging/logging_test_config.json.in
            ${CMAKE_CURRENT_BINARY_DIR}/daemon_logging_config.json
            @ONLY
        )
        rj_add_test_path(rocjitsu_tests RJ_DAEMON_LOGGING_CONFIG_PATH "${CMAKE_CURRENT_BINARY_DIR}/daemon_logging_config.json")
        if(RJ_INSTALL_TESTS)
            install(
                FILES ${CMAKE_CURRENT_BINARY_DIR}/daemon_logging_config.json
                DESTINATION ${CMAKE_INSTALL_DATADIR}/rocjitsu/configs
            )
        endif()
        _rj_path_from_installed_test_bin(
            _rj_installed_daemon_logging_config
            "${CMAKE_INSTALL_DATADIR}/rocjitsu/configs"
            "daemon_logging_config.json"
        )

        add_executable(daemon_test daemon_test.cpp)
        target_include_directories(
            daemon_test
            PRIVATE ${PROJECT_SOURCE_DIR}/lib/rocjitsu/src
        )
        target_compile_definitions(
            daemon_test
            PRIVATE RJ_DAEMON_LOGGING_SINK_TOKEN="__RJ_DAEMON_SINK_DIR__"
        )
        rj_add_test_path(daemon_test RJ_DAEMON_BIN "$<TARGET_FILE:rocjitsu_bin>")
        rj_add_test_path(daemon_test RJ_DAEMON_CONFIG "${RJ_HIP_TEST_CONFIG}")
        rj_add_test_path(daemon_test RJ_DAEMON_SANITIZER_PRELOAD "${RJ_SANITIZER_PRELOAD_PREFIX}")
        rj_add_test_path(daemon_test RJ_PRELOAD_LIB "$<TARGET_FILE:rocjitsu_test_interposer>")
        rj_add_test_path(daemon_test RJ_HIP_VECTOR_ADD_BIN "${CMAKE_CURRENT_BINARY_DIR}/hip_vector_add_test")
        rj_add_test_path(daemon_test RJ_HIP_MEMCPY_BIN "${CMAKE_CURRENT_BINARY_DIR}/hip_memcpy_test")
        rj_add_test_path(daemon_test RJ_HIP_INSTRUCTION_FAILURE_BIN "${CMAKE_CURRENT_BINARY_DIR}/hip_instruction_failure_test")
        rj_add_test_path(daemon_test RJ_INTERPOSER_DUP_BIN "$<TARGET_FILE:interposer_dup_test>")
        rj_add_test_path(daemon_test RJ_DAEMON_LOGGING_CONFIG "${CMAKE_CURRENT_BINARY_DIR}/daemon_logging_config.json")
        rj_add_test_path(daemon_test RJ_INSTALLED_DAEMON_BIN "${_rj_installed_rocjitsu_bin}")
        rj_add_test_path(daemon_test RJ_INSTALLED_DAEMON_CONFIG "${_rj_installed_daemon_config}")
        rj_add_test_path(daemon_test RJ_INSTALLED_PRELOAD_LIB "${_rj_installed_preload_lib}")
        rj_add_test_path(daemon_test RJ_INSTALLED_HIP_VECTOR_ADD_BIN "hip_vector_add_test")
        rj_add_test_path(daemon_test RJ_INSTALLED_HIP_MEMCPY_BIN "hip_memcpy_test")
        rj_add_test_path(daemon_test RJ_INSTALLED_HIP_INSTRUCTION_FAILURE_BIN "hip_instruction_failure_test")
        rj_add_test_path(daemon_test RJ_INSTALLED_INTERPOSER_DUP_BIN "interposer_dup_test")
        rj_add_test_path(daemon_test RJ_INSTALLED_DAEMON_LOGGING_CONFIG "${_rj_installed_daemon_logging_config}")
        target_link_libraries(daemon_test PRIVATE GTest::gtest_main flatbuffers)
        add_dependencies(
            daemon_test
            rocjitsu_bin
            rocjitsu_plugin_logging_so
            rocjitsu_test_interposer
            hip_vector_add_test_target
            hip_memcpy_test_target
            interposer_dup_test
        )
        if(RJ_INSTALL_TESTS)
            rj_install_test_target(daemon_test)
        endif()
        set(RJ_DAEMON_HSA_TESTS
            RocjitsuCliDaemon.LaunchesApplicationAfterDaemonIsReady
            RocjitsuCliDaemon.VacantStandardSlotsRemainVacantOnlyInTheApplication
            DaemonTest.HipVectorAdd
            DaemonTest.HipMemcpyRoundTripFloat
            DaemonTest.HipMemcpyRoundTripInt
            DaemonTest.HipVmmShareableAliasesRoundTrip
            DaemonTest.HipMemcpyDeviceToDevice
            DaemonTest.TwoIndependentClients
            DaemonTest.TwoIndependentVmmClients
        )
        set(RJ_DAEMON_FAILURE_TESTS)
        if(TARGET hip_instruction_failure_test_target)
            target_compile_definitions(
                daemon_test
                PRIVATE RJ_HAS_INSTRUCTION_FAILURE_TEST
            )
            add_dependencies(daemon_test hip_instruction_failure_test_target)
            set(RJ_DAEMON_FAILURE_TESTS
                DaemonTest.HipUnsupportedInstructionExitsWithFailure
                DaemonTest.HipDecodeFailureExitsWithFailure
                DaemonTest.HipFatalDecodeDisconnectsValidClient
            )
            list(APPEND RJ_DAEMON_HSA_TESTS ${RJ_DAEMON_FAILURE_TESTS})
        endif()
        set(RJ_DAEMON_TESTS
            ${RJ_DAEMON_HSA_TESTS}
            DaemonTest.ForkserverChildrenInitializeIndependentBackends
            DaemonTest.AttachExecFailurePreservesDaemonSocket
            DaemonTest.InterposerDupReopenAfterPrimaryOverwriteRemote
            DaemonTest.InterposerDupSerializedReopenUnderContentionRemote
            DaemonTest.InterposerDupKeepsRoutingAfterPrimaryCloseRemote
            DaemonTest.InterposerDup2OverPrimaryInvalidatesRemote
            DaemonTest.InterposerProcMapsNamesRemoteKfdMarker
            DaemonTest.ShortHugeReplacementClearsSvmTail
            DaemonTest.ClientHostChangesClearOnlyReplacedSvmPolicy
            DaemonTest.InterposerStartupDuringNativeFifoWait
            DaemonTest.RemoteRenderGrowthPreservesBacking
            DaemonTest.RemotePrimeImportRetainsExportedBacking
            TokenBackingDaemonTest.RemotePrimeImportRetainsExportedBacking
            DaemonTest.RemoteGemVaPartialClearKeepsRemainingRange
            DaemonTest.RemoteGemVaRejectedReplacePreservesOriginal
            DaemonTest.RemoteGemVaReplacePreservesOriginalTail
        )
        if(NOT RJ_ENABLE_TSAN)
            list(
                APPEND RJ_DAEMON_TESTS
                DaemonTest.InterposerEventWaitThreadExitRemote
                DaemonTest.InterposerKfdOverwriteRaceRemote
            )
        endif()
        if(NOT (RJ_ENABLE_UBSAN AND RJ_UBSAN_VPTR))
            list(
                APPEND RJ_DAEMON_TESTS
                DaemonTest.InterposerKfdExhaustionRemote
                DaemonTest.InterposerRemoteOpenAvoidsPendingTargets
                DaemonTest.InterposerKfdOpenReplacesStaleDrmTrackingRemote
            )
        endif()
        # ROCr leaks also affect masked LDS reuse in daemon mode. Its TSan
        # case passes, so keep that coverage as well as regular builds.
        if(NOT RJ_ENABLE_ASAN)
            list(APPEND RJ_DAEMON_HSA_TESTS DaemonTest.HipMaskedStreamLdsReuse)
            list(APPEND RJ_DAEMON_TESTS DaemonTest.HipMaskedStreamLdsReuse)
        endif()
        # Excluded under sanitizers for the reason given at its local-mode
        # registration above: the pinned SDMA path this case exists to cover
        # runs inside an uninstrumented libhsa-runtime64, and both the race TSan
        # infers and the allocations LSan finds are that library's.
        if(NOT RJ_ENABLE_ASAN AND NOT RJ_ENABLE_TSAN)
            list(
                APPEND RJ_DAEMON_HSA_TESTS
                DaemonTest.HipMemcpyRoundTripPageableAbovePinThreshold
            )
            list(
                APPEND RJ_DAEMON_TESTS
                DaemonTest.HipMemcpyRoundTripPageableAbovePinThreshold
            )
        endif()
        # The harness passes these options to HIP clients without applying
        # runtime suppressions to the daemon's simulator threads.
        string(
            REPLACE
            "TSAN_OPTIONS="
            "ROCJITSU_TEST_HIP_TSAN_OPTIONS="
            _daemon_hip_tsan_env
            "${RJ_HIP_TSAN_ENV}"
        )
        string(
            REPLACE
            "TSAN_OPTIONS="
            "ROCJITSU_TEST_HIP_TSAN_OPTIONS="
            _daemon_hip_tsan_install_env
            "${RJ_HIP_TSAN_INSTALL_ENV}"
        )
        foreach(TC IN LISTS RJ_DAEMON_TESTS)
            set(_daemon_test_env)
            set(_daemon_test_install_env)
            set(_daemon_test_timeout 120)
            if(TC IN_LIST RJ_DAEMON_FAILURE_TESTS)
                set(_daemon_test_timeout 20)
            endif()
            if(TC IN_LIST RJ_DAEMON_HSA_TESTS)
                list(
                    APPEND _daemon_test_env
                    ${RJ_HIP_ASAN_ENV}
                    ${_daemon_hip_tsan_env}
                )
                list(
                    APPEND _daemon_test_install_env
                    ${RJ_HIP_ASAN_ENV}
                    ${_daemon_hip_tsan_install_env}
                )
            endif()
            rj_add_test(
                REQUIRES_INTERPOSER
                NAME ${TC}
                COMMAND daemon_test --gtest_filter=${TC}
                TIMEOUT ${_daemon_test_timeout}
                LABELS daemon
                ENVIRONMENT ${_daemon_test_env}
                INSTALL_COMMAND "bin/daemon_test" "--gtest_filter=${TC}"
                INSTALL_ENVIRONMENT ${_daemon_test_install_env}
            )
        endforeach()

        rj_add_test(
            REQUIRES_INTERPOSER
            NAME DaemonTest.LoggingPlugin
            COMMAND
                daemon_test
                --gtest_filter=DaemonPluginTest.LoggingPluginDispatchLogged
            TIMEOUT 120
            LABELS daemon
            ENVIRONMENT ${RJ_HIP_ASAN_ENV} ${_daemon_hip_tsan_env}
            INSTALL_COMMAND
                "bin/daemon_test"
                "--gtest_filter=DaemonPluginTest.LoggingPluginDispatchLogged"
            INSTALL_ENVIRONMENT ${RJ_HIP_ASAN_ENV} ${_daemon_hip_tsan_install_env}
        )

        # --- RCCL collective test ---
        # Split TheRock wheels can install the RCCL host library without its GPU
        # code. In that case the first collective fails even though HIP and RCCL
        # initialization succeed. Check the SDK's default archive locations when
        # the library refers to those archives and the caller has not supplied
        # an explicit search path.
        set(RJ_RCCL_HAS_GFX950_DEVICE_CODE TRUE)
        if(
            RCCL_LIB
            AND RJ_HIP_RUNTIME_SUPPORTS_GFX950
            AND "$ENV{ROCM_KPACK_PATH}" STREQUAL ""
            AND "$ENV{ROCM_KPACK_PATH_PREFIX}" STREQUAL ""
        )
            file(
                STRINGS "${RCCL_LIB}"
                _rj_rccl_archive_ref
                LIMIT_COUNT 1
                REGEX "rccl_lib_@GFXARCH@[.]kpack"
            )
            if(_rj_rccl_archive_ref)
                get_filename_component(_rj_rccl_lib_dir "${RCCL_LIB}" DIRECTORY)
                file(
                    GLOB _rj_rccl_archives
                    LIST_DIRECTORIES false
                    "${_rj_rccl_lib_dir}/../.kpack/rccl_lib_*.kpack"
                    "${_rj_rccl_lib_dir}/.kpack/rccl_lib_*.kpack"
                )
                list(
                    FILTER _rj_rccl_archives
                    INCLUDE
                    REGEX
                        "/rccl_lib_(gfx950|gfx9-4-generic)(:sramecc[+])?(:xnack-)?[.]kpack$"
                )
                if(NOT _rj_rccl_archives)
                    set(RJ_RCCL_HAS_GFX950_DEVICE_CODE FALSE)
                endif()
            endif()
        endif()

        if(
            RCCL_LIB
            AND RJ_HIP_RUNTIME_SUPPORTS_GFX950
            AND RJ_RCCL_HAS_GFX950_DEVICE_CODE
        )
            rj_add_hip_test(hip_rccl_test ARCH gfx950 EXTRA_LIBS ${RCCL_LIB})
            if(ROCJITSU_ENABLE_INTERPOSER AND NOT RJ_ENABLE_TSAN)
                add_test(
                    NAME RocjitsuProcessGridRcclAllReduce
                    COMMAND
                        ${CMAKE_COMMAND}
                        "-DTEST_EXECUTABLE=$<TARGET_FILE:rocjitsu_bin>"
                        "-DTEST_RCCL_EXECUTABLE=${CMAKE_CURRENT_BINARY_DIR}/hip_rccl_test"
                        "-DTEST_RUNTIME_DIR=${CMAKE_CURRENT_BINARY_DIR}/runtime/RocjitsuProcessGridRcclAllReduce"
                        "-DTEST_SHARED_DIR=${CMAKE_CURRENT_BINARY_DIR}/process-grid/RocjitsuProcessGridRcclAllReduce"
                        -P ${_rj_process_grid_rccl_script}
                )
                set_tests_properties(
                    RocjitsuProcessGridRcclAllReduce
                    PROPERTIES
                        TIMEOUT 180
                        LABELS "rccl;process-grid"
                        ENVIRONMENT_MODIFICATION
                            "${_rj_process_grid_unset_visibility}"
                )
                set(_rj_process_grid_rccl_environment ${RJ_RCCL_ASAN_ENV})
                if(_rj_process_grid_rccl_environment)
                    set_tests_properties(
                        RocjitsuProcessGridRcclAllReduce
                        PROPERTIES
                            ENVIRONMENT "${_rj_process_grid_rccl_environment}"
                    )
                endif()
            endif()
            message(STATUS "RCCL collective test enabled (found ${RCCL_LIB})")
        elseif(RCCL_LIB AND NOT RJ_HIP_RUNTIME_SUPPORTS_GFX950)
            message(
                STATUS
                "RCCL collective test disabled (libamdhip64 does not advertise gfx950 support)"
            )
        elseif(RCCL_LIB)
            message(
                STATUS
                "RCCL collective test disabled (install the gfx950 device package for this SDK)"
            )
        else()
            message(STATUS "RCCL collective test disabled (librccl not found)")
        endif()
    else()
        message(
            STATUS
            "HIP smoke/daemon tests disabled (libamdhip64 does not advertise ${RJ_HIP_TEST_ARCH} support)"
        )
    endif()

    if(RJ_HIP_RUNTIME_SUPPORTS_GFX942)
        rj_add_hip_test(hip_hw_id_gfx942_test ARCH gfx942 SOURCE hip_hw_id_test.cpp)
        rj_add_hip_test_case(
            hip_hw_id_gfx942_test
            "HipHwIdTest.MultiXcdDispatchReportsConsistentLocation"
            NAME "HipHwIdTest.MultiXcdDispatchReportsConsistentLocation.Gfx942"
            CONFIG ${RJ_CDNA3_KMD_CONFIG}
            ENVIRONMENT "RJ_HW_ID_XCDS=8" "RJ_HW_ID_SHADER_ENGINES=4" "RJ_HW_ID_CUS_PER_SE=10"
            TIMEOUT 120
        )
    endif()

    if(HAS_GFX1251_DEVICE_KERNELS AND RJ_HIP_RUNTIME_SUPPORTS_GFX1251)
        rj_add_hip_test(hip_vector_add_gfx1251_test ARCH gfx1251 SOURCE hip_vector_add_test.cpp)
        rj_add_hip_test_case(
            hip_vector_add_gfx1251_test
            "HipVectorAddTest.PackedF64"
            NAME "HipVectorAddTest.PackedF64.Gfx1251"
            CONFIG ${PROJECT_SOURCE_DIR}/configs/gfx1251_synthetic.json
            TIMEOUT 60
        )
    endif()

    if(RJ_HIP_RUNTIME_SUPPORTS_GFX950)
        if(HSA_RUNTIME64)
            rj_add_hip_test(hip_shader_rtc_test ARCH gfx950 EXTRA_LIBS ${HSA_RUNTIME64})
            rj_add_hip_test_case(hip_shader_rtc_test "HipShaderRtcTest.AqlKernelReadsTheCalibratedGpuClock")
        endif()
        rj_add_hip_test(hip_hw_id_test ARCH gfx950)
        rj_add_hip_test_case(
            hip_hw_id_test
            "HipHwIdTest.FourWaveWorkgroupPreservesSimdIdsAcrossBarrier"
            TIMEOUT 120
        )

        rj_add_hip_test_case(
            hip_hw_id_test
            "HipHwIdTest.MultiXcdDispatchReportsConsistentLocation"
            NAME "HipHwIdTest.MultiXcdDispatchReportsConsistentLocation.Gfx950"
            ENVIRONMENT "RJ_HW_ID_XCDS=8" "RJ_HW_ID_SHADER_ENGINES=4" "RJ_HW_ID_CUS_PER_SE=9"
            TIMEOUT 120
        )

        # This test exercises CDNA ACCVGPR/DS transpose instructions directly
        # in inline assembly, so it must stay on a CDNA target even when the
        # generic HIP smoke tests are built for a local RDNA host such as
        # gfx1201.
        rj_add_hip_test(hip_ds_transpose_acc_test ARCH gfx950)

        rj_add_hip_test(
            cdna4_to_cdna3_lds_hip_test
            ARCH gfx950
            SOURCE dbt/cdna4_to_cdna3_lds_hip_test.cpp
        )
        add_dependencies(cdna4_to_cdna3_lds_hip_test_target rocjitsu_hooks)
        rj_add_hip_test(
            cdna4_to_cdna3_hipkittens_test
            ARCH gfx950
            SOURCE dbt/cdna4_to_cdna3_hipkittens_test.cpp
        )
        add_dependencies(
            cdna4_to_cdna3_hipkittens_test_target
            device_kernels
            rocjitsu_hooks
        )
        if(DEFINED HAS_CDNA3_GPU AND HAS_CDNA3_GPU)
            foreach(
                TC
                IN
                ITEMS
                    LargeStaticLdsCopyLowOffset
                    LargeStaticLdsCopyHighOffset
                    LargeStaticLdsCopyHighOffsetWithBorrowedHighSgpr
                    LargeStaticLdsReverseHighOffset
                    LargeStaticLdsMultiBlockHighOffset
                    LargeStaticLdsCrossWaveExchangeHighOffset
                    LargeStaticLdsB128ReverseHighOffset
                    LargeStaticLdsB128ReverseImmediateOffset
                    LargeStaticLdsReadB64TrB16
                    LargeStaticLdsZeroKernargWrapperState
                    Static64Dynamic64ZeroKernargWrapperState
                    Static64Dynamic64ZeroKernargWrapperStateWithBorrowedHighSgpr
                    MiopenC220ZeroKernargWrapperState
                    MiopenC220ZeroKernargWrapperStateWithBorrowedHighSgpr
                    MiopenC220V116ZeroKernargWrapperState
                    MiopenC220V116ZeroKernargWrapperStateWithBorrowedHighSgpr
                    Static64Dynamic64DispatchPointerWrapperState
                    Static64Dynamic64DispatchPointerWrapperStateWithBorrowedHighSgpr
            )
                rj_add_hip_test_case(
                    cdna4_to_cdna3_lds_hip_test
                    "HipLdsCopyDbtTest.${TC}"
                    CONFIG ${PROJECT_SOURCE_DIR}/configs/guest_gfx950_on_gfx942.json
                    NAME "HipLdsCopyDbtTest.${TC}"
                    TIMEOUT 120
                    ENVIRONMENT ${RJ_DBT_GUEST_ASAN_ENV}
                )
            endforeach()
            foreach(
                TC
                IN
                ITEMS
                    With16x32DispatchesAndMatchesReference
                    With32x16DispatchesAndMatchesReference
            )
                rj_add_hip_test_case(
                    cdna4_to_cdna3_hipkittens_test
                    "HipKittensBf16MatmulDbtTest.${TC}"
                    CONFIG ${PROJECT_SOURCE_DIR}/configs/guest_gfx950_on_gfx942.json
                    NAME "HipKittensBf16MatmulDbtTest.${TC}"
                    TIMEOUT 240
                    ENVIRONMENT
                        ${RJ_DBT_GUEST_ASAN_ENV}
                        "ROCJITSU_HIPKITTENS_KERNEL_DIR=${KERNEL_OUTPUT_DIR}"
                )
            endforeach()
        endif()

        rj_add_hip_test(hip_bfe_2d_test ARCH gfx950)
        rj_add_hip_test_case(hip_bfe_2d_test "BfeRegressionTest.ThreadIdxY")

        # --- Logging plugin end-to-end test ---
        rj_add_hip_test(
            hip_logging_test
            ARCH gfx950
            SOURCE logging/hip_logging_test.hip
        )
        set(LOGGING_SINK_DIR ${CMAKE_CURRENT_BINARY_DIR}/logging_test_output)
        set(LOGGING_RUNTIME_DIR ${LOGGING_SINK_DIR}/runtime)
        file(MAKE_DIRECTORY ${LOGGING_SINK_DIR})
        file(MAKE_DIRECTORY ${LOGGING_RUNTIME_DIR})
        set(RJ_TEST_SINK_DIR ${LOGGING_SINK_DIR})
        configure_file(
            ${CMAKE_CURRENT_SOURCE_DIR}/logging/logging_test_config.json.in
            ${LOGGING_SINK_DIR}/config.json
            @ONLY
        )
        set(RJ_TEST_SINK_DIR runtime/logging_test_output)
        set(LOGGING_INSTALLED_CONFIG_DIR
            ${CMAKE_CURRENT_BINARY_DIR}/install-configs
        )
        set(LOGGING_INSTALLED_CONFIG
            ${LOGGING_INSTALLED_CONFIG_DIR}/logging.json
        )
        file(MAKE_DIRECTORY ${LOGGING_INSTALLED_CONFIG_DIR})
        configure_file(
            ${CMAKE_CURRENT_SOURCE_DIR}/logging/logging_test_config.json.in
            ${LOGGING_INSTALLED_CONFIG}
            @ONLY
        )
        rj_add_test_path(rocjitsu_tests RJ_LOGGING_CONFIG_PATH "${LOGGING_SINK_DIR}/config.json")
        rj_add_test_path(rocjitsu_tests RJ_INSTALLED_LOGGING_CONFIG_PATH "${LOGGING_INSTALLED_CONFIG}")
        if(RJ_INSTALL_TESTS)
            install(
                FILES ${LOGGING_INSTALLED_CONFIG}
                DESTINATION ${CMAKE_INSTALL_DATADIR}/rocjitsu/configs/tests
            )
        endif()
        rj_add_hip_test_case(
            hip_logging_test "LoggingTest.dispatch_logged"
            CONFIG ${LOGGING_SINK_DIR}/config.json
            INSTALL_CONFIG "\${RJ_INSTALLED_CONFIG_DIR}/tests/logging.json"
            TIMEOUT 30
            ENVIRONMENT
                "ROCJITSU_RUNTIME_DIR=${LOGGING_RUNTIME_DIR}"
                "RJ_SINK_DIR=${LOGGING_SINK_DIR}"
        )
    else()
        message(
            STATUS
            "CDNA4 HIP tests disabled (libamdhip64 does not advertise gfx950 support)"
        )
    endif()

    message(STATUS "HIP tests enabled (found ${AMDCXX})")
endif()

# --- Narrow conversion HIP CTS tests ---
# Uses the same HIP compiler path as the other CDNA4 HIP tests.
if(RJ_ENABLE_HIP_TESTS AND RJ_HIP_RUNTIME_SUPPORTS_GFX950)
    set(CVT_NARROW_BIN ${CMAKE_CURRENT_BINARY_DIR}/hip_cvt_narrow_test)
    add_custom_command(
        OUTPUT ${CVT_NARROW_BIN}
        COMMAND
            ${AMDCXX} -x hip --offload-arch=gfx950 --rocm-path=${ROCM_PATH}
            -std=c++20 -fno-exceptions ${RJ_HIP_SANITIZER_FLAGS}
            "-I$<JOIN:$<TARGET_PROPERTY:util,INTERFACE_INCLUDE_DIRECTORIES>,;-I>"
            -o ${CVT_NARROW_BIN}
            ${CMAKE_CURRENT_SOURCE_DIR}/hip_cvt_narrow_test.cpp
            ${RJ_HIP_SANITIZER_LINK_FLAGS}
        DEPENDS
            ${CMAKE_CURRENT_SOURCE_DIR}/hip_cvt_narrow_test.cpp
            ${CMAKE_CURRENT_SOURCE_DIR}/float_format_reference.h
            ${CMAKE_CURRENT_SOURCE_DIR}/../lib/util/include/util/data_types.h
            ${AMDCXX}
        COMMENT "Building hip_cvt_narrow_test with amdclang++ -x hip (gfx950)"
        VERBATIM
    )
    add_custom_target(hip_cvt_narrow_test_target ALL DEPENDS ${CVT_NARROW_BIN})
    add_dependencies(hip_cvt_narrow_test_target rocjitsu_bin rocjitsu_shared)
    if(RJ_INSTALL_TESTS)
        rj_install_test_program(${CVT_NARROW_BIN})
    endif()

    rj_add_test(
        REQUIRES_INTERPOSER
        NAME "CvtNarrow.AllTests"
        COMMAND ${RJ_CLI} --config ${RJ_CDNA4_KMD_CONFIG} -- ${CVT_NARROW_BIN}
        TIMEOUT 300
        ENVIRONMENT ${RJ_HIP_ASAN_ENV} ${RJ_HIP_TSAN_ENV}
        INSTALL_COMMAND
            "\${RJ_INSTALLED_BINDIR}/rocjitsu"
            "--config"
            "\${RJ_INSTALLED_CONFIG_DIR}/${RJ_CDNA4_KMD_CONFIG_NAME}"
            "--"
            "bin/hip_cvt_narrow_test"
        INSTALL_ENVIRONMENT ${RJ_HIP_ASAN_ENV} ${RJ_HIP_TSAN_INSTALL_ENV}
    )
endif()

# --- rocgdb wave-debugging smoke test (requires rocgdb + hipcc + mirage) ---
# Drives real ROCgdb through `mirage run` to set a GPU kernel breakpoint, stop,
# inspect wave registers, and continue to a correct result (see
# tests/rocgdb/debug_kernel.sh). Gated on the debugger and HIP compiler being
# present; the harness itself skips (printing "SKIP:") if mirage is not found.
find_program(
    ROCGDB_EXECUTABLE
    NAMES rocgdb
    HINTS "${ROCM_PATH}"
    PATH_SUFFIXES bin
)
find_program(
    HIPCC_EXECUTABLE
    NAMES hipcc
    HINTS "${ROCM_PATH}"
    PATH_SUFFIXES bin
)
# NO_DEFAULT_PATH: only an in-tree Mirage qualifies. An unrelated one installed
# on PATH would be a different build than the librocjitsu.so staged below, and
# the mismatch surfaces as an opaque "enable_debug failed (STATUS_ERROR)" rather
# than as a version error.
#
# A fresh cache entry name (not MIRAGE_EXECUTABLE) is deliberate: find_program is
# a no-op when its cache variable is already set, so any build tree configured
# while this used HINTS -- which does not suppress the default PATH search --
# would keep an out-of-tree hit forever and NO_DEFAULT_PATH would never apply to
# the very trees it was added for.
#
# build/manylinux/bin is where emulation/mirage/scripts/mirage.sh installs, so it
# belongs beside the two cargo target dirs; PATH_SUFFIXES covers it without
# reopening the default search.
find_program(
    RJ_MIRAGE_EXECUTABLE
    NAMES mirage
    PATHS
        "${PROJECT_SOURCE_DIR}/../mirage/target/release"
        "${PROJECT_SOURCE_DIR}/../mirage/target/debug"
        "${PROJECT_SOURCE_DIR}/../mirage/build/manylinux"
    PATH_SUFFIXES bin
    NO_DEFAULT_PATH
)
set(MIRAGE_EXECUTABLE "${RJ_MIRAGE_EXECUTABLE}")
# Mirage is as much a prerequisite as rocgdb and hipcc: without it the harness
# has nothing to run the debuggee under. Registering the test anyway produced a
# test that could only skip, or -- worse -- one that ran a Mirage which then
# loaded whatever librocjitsu.so it happened to find, or none at all and exited
# 127 long before reaching ROCgdb.
# A Mirage binary older than Mirage's own sources is not usable here: this
# branch changes the ctl and rocjitsu_sys crates, and a prebuilt binary that
# predates them fails attachment with an opaque "enable_debug failed
# (STATUS_ERROR)". CMake deliberately does not drive cargo, so refuse to
# register rather than test a binary that does not match the tree, and say what
# to run. Configure-time only, so `cargo build` needs a re-run of cmake -- which
# the message states.
#
# No CONFIGURE_DEPENDS: it re-runs cmake when the *set* of matched files changes,
# never when an existing file's mtime does, which is the only thing this gate
# reads -- so it cannot fire for the case that matters and costs a recursive walk
# of the whole mirage tree on every build.
set(_rocgdb_mirage_stale FALSE)
if(MIRAGE_EXECUTABLE)
    # mirage is a workspace whose root package is the `mirage` binary itself
    # (src/main.rs, declared by the top-level Cargo.toml), so the per-crate
    # patterns alone would miss the entry point most likely to change.
    file(
        GLOB_RECURSE _rocgdb_mirage_sources
        "${PROJECT_SOURCE_DIR}/../mirage/*/src/*.rs"
        "${PROJECT_SOURCE_DIR}/../mirage/*/Cargo.toml"
        "${PROJECT_SOURCE_DIR}/../mirage/src/*.rs"
        "${PROJECT_SOURCE_DIR}/../mirage/build.rs"
        "${PROJECT_SOURCE_DIR}/../mirage/Cargo.toml"
        "${PROJECT_SOURCE_DIR}/../mirage/Cargo.lock"
    )
    # Phrased as "the binary is not newer than the source" rather than the
    # reverse: CMake's IS_NEWER_THAN is also true when the two timestamps are
    # *equal*, so testing the source directly calls a tie stale. Ties are the
    # common case after a checkout, a container copy, or a CI cache restore, and
    # calling them stale silently deregisters the test with a message telling the
    # developer to run a build they already ran.
    foreach(_src IN LISTS _rocgdb_mirage_sources)
        if(NOT "${MIRAGE_EXECUTABLE}" IS_NEWER_THAN "${_src}")
            set(_rocgdb_mirage_stale TRUE)
            break()
        endif()
    endforeach()
endif()

if(
    ROCGDB_EXECUTABLE
    AND HIPCC_EXECUTABLE
    AND MIRAGE_EXECUTABLE
    AND NOT _rocgdb_mirage_stale
)
    # Stage the librocjitsu.so this build just produced into a stub ROCm root
    # and point Mirage at it. $ROCM_HOME/lib is one of Mirage's documented
    # search locations (emulation/mirage/core/src/discovery.rs, module docs),
    # and the search is additive, so a stub root cannot shadow anything else.
    set(_rocgdb_rocm_home ${CMAKE_CURRENT_BINARY_DIR}/rocgdb_rocm_home)
    # Stage Mirage next to the library as <prefix>/bin/mirage + <prefix>/lib.
    # The search (emulation/mirage/core/src/discovery.rs search_dirs, with the
    # rocjitsu build shapes from emulation/mirage/rocjitsu/src/lib.rs
    # in_tree_relative_dirs) probes <prefix>/lib beside the binary first, then
    # <exe_dir>/../..{,/..}/rocjitsu/build, and $ROCM_HOME/lib after both. Run
    # in place from emulation/mirage/target/debug there is no <prefix>/lib, so
    # the rocjitsu/build probes resolve to emulation/rocjitsu/build -- the
    # developer's own tree -- and ROCM_HOME never gets a look in. Running the
    # staged copy puts none of the rocjitsu/build probes on a real directory,
    # and <prefix>/lib is this build's staged librocjitsu.so, which is why the
    # staged copy is what the test runs.
    add_custom_command(
        OUTPUT
            ${_rocgdb_rocm_home}/lib/librocjitsu.so
            ${_rocgdb_rocm_home}/bin/mirage
        COMMAND ${CMAKE_COMMAND} -E make_directory ${_rocgdb_rocm_home}/lib
        COMMAND ${CMAKE_COMMAND} -E make_directory ${_rocgdb_rocm_home}/bin
        COMMAND
            ${CMAKE_COMMAND} -E copy_if_different $<TARGET_FILE:rocjitsu_shared>
            ${_rocgdb_rocm_home}/lib/librocjitsu.so
        COMMAND
            ${CMAKE_COMMAND} -E copy_if_different ${MIRAGE_EXECUTABLE}
            ${_rocgdb_rocm_home}/bin/mirage
        # copy_if_different leaves the destination's mtime alone when the bytes
        # already match, so without this the outputs stay older than their inputs
        # and the generator re-issues all four commands -- a byte-compare of a
        # 69 MB binary and the shared library -- on every incremental build.
        COMMAND
            ${CMAKE_COMMAND} -E touch ${_rocgdb_rocm_home}/lib/librocjitsu.so
            ${_rocgdb_rocm_home}/bin/mirage
        DEPENDS rocjitsu_shared ${MIRAGE_EXECUTABLE}
        COMMENT
            "Staging mirage + librocjitsu.so for the rocgdb debug smoke test"
        VERBATIM
    )
    add_custom_target(
        rocgdb_demo_rocm_home
        ALL
        DEPENDS
            ${_rocgdb_rocm_home}/lib/librocjitsu.so
            ${_rocgdb_rocm_home}/bin/mirage
    )

    rj_add_test(
        NAME "RocgdbDebug.KernelBreakpoint"
        COMMAND bash "${CMAKE_CURRENT_SOURCE_DIR}/rocgdb/debug_kernel.sh"
        WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}
        TIMEOUT 300
        ENVIRONMENT
            "MIRAGE_BIN=${_rocgdb_rocm_home}/bin/mirage"
            "ROCM_HOME=${_rocgdb_rocm_home}"
            "MIRAGE_PROFILE=mi350x"
            "OFFLOAD_ARCH=gfx950"
            "XDG_CONFIG_HOME=${CMAKE_CURRENT_BINARY_DIR}/rocgdb_mirage_gfx950/config"
            "XDG_STATE_HOME=${CMAKE_CURRENT_BINARY_DIR}/rocgdb_mirage_gfx950/state"
        SKIP_REGULAR_EXPRESSION "SKIP:"
    )
    rj_add_test(
        NAME "RocgdbDebug.Gfx1250KernelBreakpoint"
        COMMAND bash "${CMAKE_CURRENT_SOURCE_DIR}/rocgdb/debug_kernel.sh"
        WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}
        TIMEOUT 300
        ENVIRONMENT
            "MIRAGE_BIN=${_rocgdb_rocm_home}/bin/mirage"
            "ROCM_HOME=${_rocgdb_rocm_home}"
            "MIRAGE_PROFILE=mi450x"
            "OFFLOAD_ARCH=gfx1250"
            "XDG_CONFIG_HOME=${CMAKE_CURRENT_BINARY_DIR}/rocgdb_mirage_gfx1250/config"
            "XDG_STATE_HOME=${CMAKE_CURRENT_BINARY_DIR}/rocgdb_mirage_gfx1250/state"
        SKIP_REGULAR_EXPRESSION "SKIP:"
    )
    message(
        STATUS
        "rocgdb debug smoke test enabled (found ${ROCGDB_EXECUTABLE})"
    )
else()
    # One message naming every unmet reason. Reporting only staleness when rocgdb
    # is also missing sends the developer to `cargo build`, after which the test
    # still does not register and nothing new is printed to say why.
    set(_rocgdb_missing "")
    if(NOT ROCGDB_EXECUTABLE)
        list(APPEND _rocgdb_missing "rocgdb")
    endif()
    if(NOT HIPCC_EXECUTABLE)
        list(APPEND _rocgdb_missing "hipcc")
    endif()
    if(NOT MIRAGE_EXECUTABLE)
        list(APPEND _rocgdb_missing "mirage")
    endif()
    if(_rocgdb_mirage_stale)
        list(
            APPEND _rocgdb_missing
            "a mirage newer than its sources (run `cargo build` in emulation/mirage, then re-run cmake)"
        )
    endif()
    list(JOIN _rocgdb_missing ", " _rocgdb_missing)
    message(STATUS "rocgdb debug smoke test disabled (need ${_rocgdb_missing})")
endif()

if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
    string(
        CONCAT _rocjitsu_token_filter
        "KfdIoctlTest.*"
        ":DaemonApi.DmabufImportRetainsBackingAtDistinctGpuVa"
        ":DaemonApi.ReadOnlyPrimeImportPreservesPublicModeAtDistinctGpuVa"
    )
    gtest_discover_tests(
        rocjitsu_tests
        TEST_FILTER "${_rocjitsu_token_filter}"
        TEST_SUFFIX .token
        TEST_LIST rocjitsu_token_tests
        PROPERTIES ENVIRONMENT "RJ_TEST_FORCE_TOKEN_BACKING=1"
    )
    if(RJ_INSTALL_TESTS)
        rj_install_gtest_cases(
            rocjitsu_tests
            TEST_FILTER "${_rocjitsu_token_filter}"
            TEST_SUFFIX .token
            ENVIRONMENT "RJ_TEST_FORCE_TOKEN_BACKING=1"
        )
        file(
            APPEND "${RJ_INSTALL_CTEST_FILE}"
            "include(\"rocjitsu_tests.token.cmake\")\n"
        )
    endif()
endif()

# Coalescing exercises the real header-only caller without linking the whole VM.
add_executable(
    rocjitsu_coalesced_lane_runs_test
    coalesced_lane_runs_test.cpp
    ../lib/rocjitsu/src/rocjitsu/vm/amdgpu/coalesced_lane_runs.cpp
)
target_link_libraries(
    rocjitsu_coalesced_lane_runs_test
    PRIVATE rj_array rocjitsu_host_cpu GTest::gtest_main
)
target_include_directories(
    rocjitsu_coalesced_lane_runs_test
    PRIVATE ${PROJECT_SOURCE_DIR}/lib/rocjitsu/include
)
rj_configure_target(rocjitsu_coalesced_lane_runs_test WARNINGS)
rj_add_gtest_tests(rocjitsu_coalesced_lane_runs_test)
if(RJ_INSTALL_TESTS)
    file(
        APPEND "${RJ_INSTALL_CTEST_FILE}"
        "include(\"rocjitsu_coalesced_lane_runs_test.cmake\")\n"
    )
endif()
if(TARGET rj_array_test_dispatch)
    target_link_libraries(
        rocjitsu_coalesced_lane_runs_test
        PRIVATE rj_array_test_dispatch
    )
    target_compile_definitions(
        rocjitsu_coalesced_lane_runs_test
        PRIVATE RJ_COALESCING_TRACE=1
    )
    target_link_options(
        rocjitsu_coalesced_lane_runs_test
        PRIVATE -Wl,--wrap=rj_internal_array_strided_prefix_u64
    )
endif()
