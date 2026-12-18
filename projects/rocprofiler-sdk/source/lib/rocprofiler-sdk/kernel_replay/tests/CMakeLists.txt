rocprofiler_deactivate_clang_tidy()

if(NOT CMAKE_HIP_COMPILER)
    find_program(
        amdclangpp_EXECUTABLE
        NAMES amdclang++
        HINTS ${ROCM_PATH} ENV ROCM_PATH /opt/rocm
        PATHS ${ROCM_PATH} ENV ROCM_PATH /opt/rocm
        PATH_SUFFIXES bin llvm/bin NO_CACHE)
    mark_as_advanced(amdclangpp_EXECUTABLE)

    if(amdclangpp_EXECUTABLE)
        set(CMAKE_HIP_COMPILER "${amdclangpp_EXECUTABLE}")
    endif()
endif()

# C is enabled for the ABI test's C translation unit: the public headers are consumed by C
# tools, and nothing else in the tree compiles them as C.
project(rocprofiler-sdk-kernel-replay-tests LANGUAGES C CXX HIP)

# Inherit the CXX per-config flags for HIP when unset.
foreach(_TYPE DEBUG MINSIZEREL RELEASE RELWITHDEBINFO)
    if("${CMAKE_HIP_FLAGS_${_TYPE}}" STREQUAL "")
        set(CMAKE_HIP_FLAGS_${_TYPE} "${CMAKE_CXX_FLAGS_${_TYPE}}")
    endif()
endforeach()

# Coverage instruments host code built with GCC. Clang rejects -fprofile-abs-path, and
# instrumented device code does not link, so HIP takes the coverage flags without them.
# With no flags at all, the kernels keep the device heap and hostcall arguments, and HIP
# allocates memory for them that the snapshot tests then capture.
if("${CMAKE_HIP_FLAGS_COVERAGE}" STREQUAL "")
    separate_arguments(_coverage_flags NATIVE_COMMAND "${CMAKE_CXX_FLAGS_COVERAGE}")
    list(FILTER _coverage_flags EXCLUDE REGEX
         "^(-fprofile-.*|-ftest-coverage|--coverage)$")
    list(JOIN _coverage_flags " " CMAKE_HIP_FLAGS_COVERAGE)
endif()

set(CMAKE_HIP_STANDARD 17)
set(CMAKE_HIP_EXTENSIONS OFF)
set(CMAKE_HIP_STANDARD_REQUIRED ON)

include(GoogleTest)

# The GPU kernels are the only HIP code in this test. They are built into their own static
# library so the test executable itself has no HIP sources and therefore links as CXX.
# That matters because ensure_live_tracking() -> rocprofiler_force_configure() runs a
# register scan that dlopens this statically-linked executable for
# rocprofiler_set_api_table; the SDK exports that symbol via the rocprofiler-sdk-dl
# interface's -rdynamic, which is gated on a C/CXX link language. A HIP-linked executable
# misses it (and would need a manual -rdynamic); a CXX-linked one inherits it.
set(KERNEL_REPLAY_SNAP_KERNEL_SOURCES snap_kernels.cpp)
set_source_files_properties(${KERNEL_REPLAY_SNAP_KERNEL_SOURCES} PROPERTIES LANGUAGE HIP)

add_library(kernel-replay-snapshot-test-kernels STATIC
            ${KERNEL_REPLAY_SNAP_KERNEL_SOURCES})
target_link_libraries(kernel-replay-snapshot-test-kernels
                      PRIVATE rocprofiler-sdk::rocprofiler-sdk-hip)

set(KERNEL_REPLAY_SNAP_RESTORE_SOURCES snap_restore.cpp snap_bandwidth.cpp)

add_executable(kernel-replay-snapshot-test)
target_sources(kernel-replay-snapshot-test PRIVATE ${KERNEL_REPLAY_SNAP_RESTORE_SOURCES})

target_link_libraries(
    kernel-replay-snapshot-test
    PRIVATE kernel-replay-snapshot-test-kernels
            rocprofiler-sdk::rocprofiler-sdk-hsa-runtime
            rocprofiler-sdk::rocprofiler-sdk-hip
            rocprofiler-sdk::rocprofiler-sdk-common-library
            rocprofiler-sdk::rocprofiler-sdk-static-library
            rocprofiler-sdk::counter-test-constants
            GTest::gtest
            GTest::gtest_main)

# Linking the HIP kernel library would otherwise make CMake pick the HIP linker for this
# executable, which drops it back into the HIP link language and misses the C/CXX
# -rdynamic described above. The kernel objects are non-rdc (each carries a
# self-contained, self-registering fatbin), so a plain CXX link resolves and registers the
# device code correctly. Force the CXX linker so the dl interface's
# $<LINK_LANGUAGE:CXX>:-rdynamic applies in every build configuration (not just Debug).
set_target_properties(kernel-replay-snapshot-test PROPERTIES LINKER_LANGUAGE CXX)

# RESOURCE_LOCK serializes these snapshot tests against each other: gtest_add_tests
# registers each TEST() as its own ctest process, and each allocates several device
# buffers plus matching host snapshot copies. Under `ctest --parallel`, running them
# concurrently stacked their GPU/host footprint and intermittently OOM'd/partial-copied
# the largest (multi-buffer) test on shared CI GPUs. The lock keeps them sequential
# without forcing the whole suite serial.
rocprofiler_add_unit_test(
    TARGET kernel-replay-snapshot-test
    SOURCES ${KERNEL_REPLAY_SNAP_RESTORE_SOURCES}
    TIMEOUT 240
    ENVIRONMENT
        "LD_LIBRARY_PATH=${PROJECT_BINARY_DIR}/${CMAKE_INSTALL_LIBDIR}:${CMAKE_LIBRARY_OUTPUT_DIRECTORY}:${CMAKE_INSTALL_PREFIX}/lib:${ROCM_PATH}/lib:$ENV{LD_LIBRARY_PATH}"
        RESOURCE_LOCK
        "rocprofiler_kernel_replay"
    FAIL_REGULAR_EXPRESSION "${ROCPROFILER_DEFAULT_FAIL_REGEX}")

# snap/restore bandwidth tests allocate up to 128 MB ballast plus host snapshot copies.
# (thread-local override state) with no GPU or rocprofiler runtime dependency, so it is a
# plain CXX unit test that runs unconditionally.
add_executable(kernel-replay-local-context-test)
target_sources(kernel-replay-local-context-test PRIVATE local_context.cpp)

target_link_libraries(
    kernel-replay-local-context-test
    PRIVATE rocprofiler-sdk::rocprofiler-sdk-common-library
            rocprofiler-sdk::rocprofiler-sdk-static-library GTest::gtest
            GTest::gtest_main)

rocprofiler_add_unit_test(
    TARGET kernel-replay-local-context-test
    SOURCES local_context.cpp
    TIMEOUT 60
    ENVIRONMENT
        "LD_LIBRARY_PATH=${PROJECT_BINARY_DIR}/${CMAKE_INSTALL_LIBDIR}:${CMAKE_LIBRARY_OUTPUT_DIRECTORY}:${CMAKE_INSTALL_PREFIX}/lib:${ROCM_PATH}/lib:$ENV{LD_LIBRARY_PATH}"
    FAIL_REGULAR_EXPRESSION "${ROCPROFILER_DEFAULT_FAIL_REGEX}")

# Classification of kernel-argument words and run-once decisions for memory outside the
# snapshot. Pointer lookups are injected, so no GPU is needed.
add_executable(kernel-replay-untracked-memory-test)
target_sources(kernel-replay-untracked-memory-test PRIVATE untracked_memory.cpp)

target_link_libraries(
    kernel-replay-untracked-memory-test
    PRIVATE rocprofiler-sdk::rocprofiler-sdk-common-library
            rocprofiler-sdk::rocprofiler-sdk-static-library GTest::gtest
            GTest::gtest_main)

rocprofiler_add_unit_test(
    TARGET kernel-replay-untracked-memory-test
    SOURCES untracked_memory.cpp
    TIMEOUT 60
    ENVIRONMENT
        "LD_LIBRARY_PATH=${PROJECT_BINARY_DIR}/${CMAKE_INSTALL_LIBDIR}:${CMAKE_LIBRARY_OUTPUT_DIRECTORY}:${CMAKE_INSTALL_PREFIX}/lib:${ROCM_PATH}/lib:$ENV{LD_LIBRARY_PATH}"
    FAIL_REGULAR_EXPRESSION "${ROCPROFILER_DEFAULT_FAIL_REGEX}")

# The tile arithmetic the blit kernels share with the host, and the code objects built
# into the library, checked without a GPU.
add_executable(kernel-replay-blit-copy-test)
target_sources(kernel-replay-blit-copy-test PRIVATE blit_copy.cpp)

string(REPLACE ";" "," kernel_replay_blit_gpu_names "${kernel_replay_blit_targets}")
target_compile_definitions(
    kernel-replay-blit-copy-test
    PRIVATE KERNEL_REPLAY_BLIT_GPU_NAMES="${kernel_replay_blit_gpu_names}")
target_link_libraries(
    kernel-replay-blit-copy-test
    PRIVATE rocprofiler-sdk::rocprofiler-sdk-common-library
            rocprofiler-sdk::rocprofiler-sdk-static-library GTest::gtest
            GTest::gtest_main)

rocprofiler_add_unit_test(
    TARGET kernel-replay-blit-copy-test
    SOURCES blit_copy.cpp
    TIMEOUT 60
    ENVIRONMENT
        "LD_LIBRARY_PATH=${PROJECT_BINARY_DIR}/${CMAKE_INSTALL_LIBDIR}:${CMAKE_LIBRARY_OUTPUT_DIRECTORY}:${CMAKE_INSTALL_PREFIX}/lib:${ROCM_PATH}/lib:$ENV{LD_LIBRARY_PATH}"
    FAIL_REGULAR_EXPRESSION "${ROCPROFILER_DEFAULT_FAIL_REGEX}")

# How replays choose between full and hashed restores, checked without a GPU.
add_executable(kernel-replay-restore-policy-test)
target_sources(kernel-replay-restore-policy-test PRIVATE restore_policy.cpp)

target_link_libraries(
    kernel-replay-restore-policy-test
    PRIVATE rocprofiler-sdk::rocprofiler-sdk-common-library
            rocprofiler-sdk::rocprofiler-sdk-static-library GTest::gtest
            GTest::gtest_main)

rocprofiler_add_unit_test(
    TARGET kernel-replay-restore-policy-test
    SOURCES restore_policy.cpp
    TIMEOUT 60
    ENVIRONMENT
        "LD_LIBRARY_PATH=${PROJECT_BINARY_DIR}/${CMAKE_INSTALL_LIBDIR}:${CMAKE_LIBRARY_OUTPUT_DIRECTORY}:${CMAKE_INSTALL_PREFIX}/lib:${ROCM_PATH}/lib:$ENV{LD_LIBRARY_PATH}"
    FAIL_REGULAR_EXPRESSION "${ROCPROFILER_DEFAULT_FAIL_REGEX}")

# Runs the blit's code object on the first GPU through raw AQL dispatches, as the SDK
# does, and checks every layout byte for byte, and the digests and changed tiles the
# restore kernels find. It only needs HSA, and skips without a GPU or a code object for
# it. It does not link the SDK, so the SDK cannot intercept its queue.
add_executable(kernel-replay-blit-kernels-test)
target_sources(kernel-replay-blit-kernels-test PRIVATE blit_kernels.cpp)
target_include_directories(kernel-replay-blit-kernels-test
                           PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/../../../..)
target_compile_definitions(
    kernel-replay-blit-kernels-test
    PRIVATE KERNEL_REPLAY_BLIT_CODE_OBJECT_DIR="${kernel_replay_blit_dir}")
target_link_libraries(
    kernel-replay-blit-kernels-test PRIVATE rocprofiler-sdk::rocprofiler-sdk-hsa-runtime
                                            GTest::gtest GTest::gtest_main)
add_dependencies(kernel-replay-blit-kernels-test kernel-replay-blit-code-objects)

rocprofiler_add_unit_test(
    TARGET kernel-replay-blit-kernels-test
    SOURCES blit_kernels.cpp
    TIMEOUT 120
    ENVIRONMENT
        "LD_LIBRARY_PATH=${PROJECT_BINARY_DIR}/${CMAKE_INSTALL_LIBDIR}:${CMAKE_LIBRARY_OUTPUT_DIRECTORY}:${CMAKE_INSTALL_PREFIX}/lib:${ROCM_PATH}/lib:$ENV{LD_LIBRARY_PATH}"
        RESOURCE_LOCK
        "rocprofiler_kernel_replay"
    FAIL_REGULAR_EXPRESSION "${ROCPROFILER_DEFAULT_FAIL_REGEX}")

# Planning, variadic fallback, commit/rollback, and backing allocator composition are
# deliberately GPU-independent.
add_executable(kernel-replay-snapshot-storage-test)
target_sources(kernel-replay-snapshot-storage-test PRIVATE snapshot_storage.cpp)

target_link_libraries(
    kernel-replay-snapshot-storage-test
    PRIVATE rocprofiler-sdk::rocprofiler-sdk-common-library
            rocprofiler-sdk::rocprofiler-sdk-static-library GTest::gtest
            GTest::gtest_main)

rocprofiler_add_unit_test(
    TARGET kernel-replay-snapshot-storage-test
    SOURCES snapshot_storage.cpp
    TIMEOUT 60
    ENVIRONMENT
        "LD_LIBRARY_PATH=${PROJECT_BINARY_DIR}/${CMAKE_INSTALL_LIBDIR}:${CMAKE_LIBRARY_OUTPUT_DIRECTORY}:${CMAKE_INSTALL_PREFIX}/lib:${ROCM_PATH}/lib:$ENV{LD_LIBRARY_PATH}"
    FAIL_REGULAR_EXPRESSION "${ROCPROFILER_DEFAULT_FAIL_REGEX}")

# Layout and C/C++ agreement checks for the public kernel-replay header. These are
# properties of the header alone: no GPU, no HSA, and no link against the SDK, so the test
# runs anywhere.
#
# The C source is half the point of the target. The public headers are consumed by C tools
# but nothing else in the tree compiles them as C, so a C++-only construct reaching one of
# them would otherwise go unnoticed until a downstream tool failed to build. Compiling
# this file is that check, and it also lets the test compare C's view of the record layout
# against C++'s.
set(KERNEL_REPLAY_ABI_SOURCES replay_abi.cpp replay_abi_c.c)

add_executable(kernel-replay-abi-test)
target_sources(kernel-replay-abi-test PRIVATE ${KERNEL_REPLAY_ABI_SOURCES})

set_source_files_properties(replay_abi_c.c PROPERTIES LANGUAGE C)

# Pin the C dialect rather than inheriting whatever the toolchain defaults to, so the
# check means the same thing everywhere. aqlprofile-core-tests mixes a C translation unit
# into a gtest executable the same way (source/lib/aqlprofile/core/tests,
# aql_profile_v2_c_test.c).
set_target_properties(kernel-replay-abi-test PROPERTIES C_STANDARD 11 C_STANDARD_REQUIRED
                                                                      ON)

target_link_libraries(
    kernel-replay-abi-test PRIVATE rocprofiler-sdk::rocprofiler-sdk-headers GTest::gtest
                                   GTest::gtest_main)

rocprofiler_add_unit_test(
    TARGET kernel-replay-abi-test
    SOURCES ${KERNEL_REPLAY_ABI_SOURCES}
    TIMEOUT 60
    FAIL_REGULAR_EXPRESSION "${ROCPROFILER_DEFAULT_FAIL_REGEX}")

# Exercises only the configuration path via rocprofiler_force_configure (no GPU / HSA), so
# it is a plain CXX unit test that runs unconditionally.
add_executable(kernel-replay-configure-test)
target_sources(kernel-replay-configure-test PRIVATE replay_configure.cpp)

target_link_libraries(
    kernel-replay-configure-test
    PRIVATE rocprofiler-sdk::rocprofiler-sdk-common-library
            rocprofiler-sdk::rocprofiler-sdk-static-library GTest::gtest
            GTest::gtest_main)

rocprofiler_add_unit_test(
    TARGET kernel-replay-configure-test
    SOURCES replay_configure.cpp
    TIMEOUT 60
    ENVIRONMENT
        "LD_LIBRARY_PATH=${PROJECT_BINARY_DIR}/${CMAKE_INSTALL_LIBDIR}:${CMAKE_LIBRARY_OUTPUT_DIRECTORY}:${CMAKE_INSTALL_PREFIX}/lib:${ROCM_PATH}/lib:$ENV{LD_LIBRARY_PATH}"
    FAIL_REGULAR_EXPRESSION "${ROCPROFILER_DEFAULT_FAIL_REGEX}")

# CONFIG/PASS PHASE ENTER/EXIT callback user_data lifecycle
add_executable(kernel-replay-phases-test)
target_sources(kernel-replay-phases-test PRIVATE replay_phases.cpp)

target_link_libraries(
    kernel-replay-phases-test
    PRIVATE rocprofiler-sdk::rocprofiler-sdk-common-library
            rocprofiler-sdk::rocprofiler-sdk-static-library GTest::gtest
            GTest::gtest_main)

rocprofiler_add_unit_test(
    TARGET kernel-replay-phases-test
    SOURCES replay_phases.cpp
    TIMEOUT 60
    ENVIRONMENT
        "LD_LIBRARY_PATH=${PROJECT_BINARY_DIR}/${CMAKE_INSTALL_LIBDIR}:${CMAKE_LIBRARY_OUTPUT_DIRECTORY}:${CMAKE_INSTALL_PREFIX}/lib:${ROCM_PATH}/lib:$ENV{LD_LIBRARY_PATH}"
    FAIL_REGULAR_EXPRESSION "${ROCPROFILER_DEFAULT_FAIL_REGEX}")

# How a tool's replay_options choose where the snapshot lives
add_executable(kernel-replay-options-test)
target_sources(kernel-replay-options-test PRIVATE replay_options.cpp)

target_link_libraries(
    kernel-replay-options-test
    PRIVATE rocprofiler-sdk::rocprofiler-sdk-common-library
            rocprofiler-sdk::rocprofiler-sdk-static-library GTest::gtest
            GTest::gtest_main)

rocprofiler_add_unit_test(
    TARGET kernel-replay-options-test
    SOURCES replay_options.cpp
    TIMEOUT 60
    ENVIRONMENT
        "LD_LIBRARY_PATH=${PROJECT_BINARY_DIR}/${CMAKE_INSTALL_LIBDIR}:${CMAKE_LIBRARY_OUTPUT_DIRECTORY}:${CMAKE_INSTALL_PREFIX}/lib:${ROCM_PATH}/lib:$ENV{LD_LIBRARY_PATH}"
    FAIL_REGULAR_EXPRESSION "${ROCPROFILER_DEFAULT_FAIL_REGEX}")

# RCCL collective kernel-replay coordination (kernel matching, process-local clique
# tracking, all-or-nothing plan negotiation, and multi-agent collective kernarg span
# checks). GPU-free.
add_executable(kernel-replay-rccl-collective-test)
target_sources(kernel-replay-rccl-collective-test PRIVATE rccl_collective.cpp)

target_link_libraries(
    kernel-replay-rccl-collective-test
    PRIVATE rocprofiler-sdk::rocprofiler-sdk-common-library
            rocprofiler-sdk::rocprofiler-sdk-static-library GTest::gtest
            GTest::gtest_main)

rocprofiler_add_unit_test(
    TARGET kernel-replay-rccl-collective-test
    SOURCES rccl_collective.cpp
    TIMEOUT 60
    ENVIRONMENT
        "LD_LIBRARY_PATH=${PROJECT_BINARY_DIR}/${CMAKE_INSTALL_LIBDIR}:${CMAKE_LIBRARY_OUTPUT_DIRECTORY}:${CMAKE_INSTALL_PREFIX}/lib:${ROCM_PATH}/lib:$ENV{LD_LIBRARY_PATH}"
    FAIL_REGULAR_EXPRESSION "${ROCPROFILER_DEFAULT_FAIL_REGEX}")
