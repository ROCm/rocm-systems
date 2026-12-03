#
# rocprofv3 tool test
#
cmake_minimum_required(VERSION 3.24 FATAL_ERROR)

project(
    rocprofiler-sdk-tests-rocattach
    LANGUAGES C CXX
    VERSION 0.0.0)

find_package(rocprofiler-sdk REQUIRED)
find_package(rocprofiler-sdk-rocattach REQUIRED)
find_package(rocprofiler-register QUIET)
find_package(hsa-runtime64 REQUIRED CONFIG)
find_package(Python3 REQUIRED COMPONENTS Interpreter)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# TODO: sanitizer tests do not cooperate with attachment code injection
set(ROCPROFILER_MEMCHECK_TYPES "AddressSanitizer" "UndefinedBehaviorSanitizer"
                               "ThreadSanitizer")

if(ROCPROFILER_MEMCHECK AND ROCPROFILER_MEMCHECK IN_LIST ROCPROFILER_MEMCHECK_TYPES)
    set(IS_DISABLED ON)
else()
    set(IS_DISABLED OFF)
endif()

if(ROCPROFILER_MEMCHECK STREQUAL "LeakSanitizer")
    set(LOG_LEVEL "warning") # info produces memory leak
else()
    set(LOG_LEVEL "trace")
endif()

set(DEFAULT_TOOL_SONAME_TEST_DISABLED ${IS_DISABLED})
if(ROCPROFILER_MEMCHECK STREQUAL "LeakSanitizer")
    # This test requires trace output, which is intentionally disabled under LSan.
    set(DEFAULT_TOOL_SONAME_TEST_DISABLED ON)
endif()

set(rocattach-test-env
    "ROCP_TOOL_ATTACH=1"
    "ROCPROFILER_REGISTER_LOG_LEVEL=${LOG_LEVEL}"
    "ROCPROFILER_LOG_LEVEL=${LOG_LEVEL}"
    "ROCATTACH_LOG_LEVEL=${LOG_LEVEL}"
    "LD_LIBRARY_PATH=$<TARGET_FILE_DIR:rocprofiler-sdk::rocprofiler-sdk-shared-library>:$ENV{LD_LIBRARY_PATH}"
    )

add_executable(rocattach-parallel-attach-test)
target_sources(rocattach-parallel-attach-test PRIVATE main.cpp)
target_link_libraries(
    rocattach-parallel-attach-test
    PRIVATE rocprofiler-sdk::rocprofiler-sdk rocprofiler-sdk::tests-build-flags
            rocprofiler-sdk::tests-common-library
            rocprofiler-sdk::rocprofiler-sdk-rocattach-shared-library)

add_library(rocattach-attachment-lifecycle-tool SHARED)
target_sources(rocattach-attachment-lifecycle-tool PRIVATE attachment_lifecycle_tool.cpp)
target_link_libraries(
    rocattach-attachment-lifecycle-tool PRIVATE rocprofiler-sdk::rocprofiler-sdk-headers
                                                rocprofiler-sdk::tests-build-flags)

add_library(rocattach-code-object-startup-tool SHARED)
target_sources(rocattach-code-object-startup-tool PRIVATE code_object_replay_tool.cpp)
target_link_libraries(
    rocattach-code-object-startup-tool
    PRIVATE rocprofiler-sdk::rocprofiler-sdk-shared-library
            rocprofiler-sdk::tests-build-flags)

add_library(rocattach-code-object-attachment-tool SHARED)
target_sources(rocattach-code-object-attachment-tool PRIVATE code_object_replay_tool.cpp)
target_link_libraries(
    rocattach-code-object-attachment-tool
    PRIVATE rocprofiler-sdk::rocprofiler-sdk-shared-library
            rocprofiler-sdk::tests-build-flags)

add_executable(rocattach-code-object-replay-test)
target_sources(rocattach-code-object-replay-test PRIVATE code_object_replay_test.cpp)
target_link_libraries(
    rocattach-code-object-replay-test
    PRIVATE rocprofiler-sdk::rocprofiler-sdk-headers rocprofiler-sdk::tests-build-flags
            ${CMAKE_DL_LIBS})

add_executable(rocattach-descriptor-queue-startup-test)
target_sources(rocattach-descriptor-queue-startup-test
               PRIVATE descriptor_queue_startup_test.cpp)
target_link_libraries(
    rocattach-descriptor-queue-startup-test
    PRIVATE rocprofiler-sdk::tests-build-flags hsa-runtime64::hsa-runtime64
            ${CMAKE_DL_LIBS})

add_library(rocattach-c-attachment-tool SHARED)
target_sources(rocattach-c-attachment-tool PRIVATE c_attachment_tool.c)
target_link_libraries(
    rocattach-c-attachment-tool PRIVATE rocprofiler-sdk::rocprofiler-sdk-headers
                                        rocprofiler-sdk::tests-build-flags)

add_library(rocattach-declined-intercept-tool SHARED)
target_sources(rocattach-declined-intercept-tool PRIVATE declined_intercept_tool.c)
target_link_libraries(
    rocattach-declined-intercept-tool PRIVATE rocprofiler-sdk::rocprofiler-sdk-headers
                                              rocprofiler-sdk::tests-build-flags)

add_library(rocattach-record-startup-tool SHARED)
target_sources(rocattach-record-startup-tool PRIVATE record_coexistence_tool.cpp)
target_link_libraries(
    rocattach-record-startup-tool PRIVATE rocprofiler-sdk::rocprofiler-sdk-shared-library
                                          rocprofiler-sdk::tests-build-flags)

add_library(rocattach-record-attachment-tool SHARED)
target_sources(rocattach-record-attachment-tool PRIVATE record_coexistence_tool.cpp)
target_link_libraries(
    rocattach-record-attachment-tool
    PRIVATE rocprofiler-sdk::rocprofiler-sdk-shared-library
            rocprofiler-sdk::tests-build-flags)

add_library(rocattach-anytime-replay-tool SHARED)
target_sources(rocattach-anytime-replay-tool PRIVATE anytime_replay_tool.cpp)
target_link_libraries(
    rocattach-anytime-replay-tool PRIVATE rocprofiler-sdk::rocprofiler-sdk-headers
                                          rocprofiler-sdk::tests-build-flags)

add_library(rocattach-startup-lifecycle-tool SHARED)
target_sources(rocattach-startup-lifecycle-tool PRIVATE attachment_lifecycle_tool.cpp)
target_compile_definitions(rocattach-startup-lifecycle-tool
                           PRIVATE ROCPROFILER_TEST_STARTUP_CLIENT=1)
target_link_libraries(
    rocattach-startup-lifecycle-tool PRIVATE rocprofiler-sdk::rocprofiler-sdk-headers
                                             rocprofiler-sdk::tests-build-flags)

add_library(rocattach-callbackless-lifecycle-tool SHARED)
target_sources(rocattach-callbackless-lifecycle-tool
               PRIVATE attachment_lifecycle_tool.cpp)
target_compile_definitions(rocattach-callbackless-lifecycle-tool
                           PRIVATE ROCPROFILER_TEST_CALLBACKLESS_CLIENT=1)
target_link_libraries(
    rocattach-callbackless-lifecycle-tool
    PRIVATE rocprofiler-sdk::rocprofiler-sdk-shared-library
            rocprofiler-sdk::tests-build-flags)

if(rocprofiler-register_FOUND)
    add_executable(rocattach-direct-attachment-lifecycle-test)
    target_sources(rocattach-direct-attachment-lifecycle-test
                   PRIVATE direct_attachment_lifecycle.cpp)
    target_link_libraries(
        rocattach-direct-attachment-lifecycle-test
        PRIVATE rocprofiler-sdk::rocprofiler-sdk-shared-library
                rocprofiler-sdk::tests-build-flags
                rocprofiler-register::rocprofiler-register ${CMAKE_DL_LIBS})
endif()

add_executable(rocattach-tool-path-validation-test)
target_sources(rocattach-tool-path-validation-test PRIVATE tool_path_validation.cpp)
target_link_libraries(
    rocattach-tool-path-validation-test
    PRIVATE rocprofiler-sdk::tests-build-flags
            rocprofiler-sdk::rocprofiler-sdk-rocattach-shared-library)

add_executable(rocattach-register-library-alias-test)
target_sources(rocattach-register-library-alias-test
               PRIVATE register_library_alias_test.cpp)
target_link_libraries(
    rocattach-register-library-alias-test
    PRIVATE rocprofiler-sdk::rocprofiler-sdk-shared-library
            rocprofiler-sdk::tests-build-flags)

add_executable(rocattach-tool-attach-error-test)
target_sources(rocattach-tool-attach-error-test PRIVATE tool_attach_error_test.cpp)
target_link_libraries(
    rocattach-tool-attach-error-test
    PRIVATE rocprofiler-sdk::rocprofiler-sdk-shared-library
            rocprofiler-sdk::tests-build-flags ${CMAKE_DL_LIBS})

if(TARGET rocprofiler-sdk::rocprofiler-sdk-build-flags
   AND TARGET rocprofiler-sdk::rocprofiler-sdk-common-library)
    set(ROCATTACH_SYMBOL_LOOKUP_SOURCE_ROOT "${CMAKE_CURRENT_LIST_DIR}/../../source")
    set(ROCATTACH_SYMBOL_LOOKUP_SOURCE
        "${ROCATTACH_SYMBOL_LOOKUP_SOURCE_ROOT}/lib/rocprofiler-sdk-rocattach/symbol_lookup.cpp"
        )

    if(NOT EXISTS "${ROCATTACH_SYMBOL_LOOKUP_SOURCE}")
        message(
            FATAL_ERROR
                "Missing rocattach symbol lookup source: ${ROCATTACH_SYMBOL_LOOKUP_SOURCE}"
            )
    endif()

    function(rocattach_add_symbol_lookup_fixture NAME VALUE HASH_STYLE)
        add_library(${NAME} SHARED)
        target_sources(${NAME} PRIVATE symbol_lookup_fixture.cpp)
        target_compile_definitions(${NAME} PRIVATE ROCATTACH_FIXTURE_VALUE=${VALUE})
        target_link_libraries(${NAME} PRIVATE rocprofiler-sdk::tests-build-flags)
        target_link_options(${NAME} PRIVATE "LINKER:--build-id")
        set_target_properties(${NAME} PROPERTIES OUTPUT_NAME
                                                 "rocprofiler-register.so.${NAME}")
        if(HASH_STYLE)
            target_link_options(${NAME} PRIVATE "LINKER:--hash-style=${HASH_STYLE}")
        endif()
    endfunction()

    rocattach_add_symbol_lookup_fixture(rocattach-symbol-lookup-fixture-normal 1 "")
    rocattach_add_symbol_lookup_fixture(rocattach-symbol-lookup-fixture-gnu 2 "gnu")
    rocattach_add_symbol_lookup_fixture(rocattach-symbol-lookup-fixture-sysv 3 "sysv")
    rocattach_add_symbol_lookup_fixture(rocattach-symbol-lookup-fixture-shifted 6 "")
    target_compile_definitions(rocattach-symbol-lookup-fixture-shifted
                               PRIVATE ROCATTACH_FIXTURE_PADDED=1)
    rocattach_add_symbol_lookup_fixture(rocattach-symbol-lookup-fixture-no-build-id 7 "")
    # rocattach_add_symbol_lookup_fixture links with "--build-id". This appends after it,
    # and the last --build-id flag on the link line wins.
    target_link_options(rocattach-symbol-lookup-fixture-no-build-id PRIVATE
                        "LINKER:--build-id=none")
    rocattach_add_symbol_lookup_fixture(rocattach-symbol-lookup-fixture-ambiguous-a 4 "")
    rocattach_add_symbol_lookup_fixture(rocattach-symbol-lookup-fixture-ambiguous-b 5 "")

    add_executable(rocattach-symbol-lookup-test)
    target_sources(rocattach-symbol-lookup-test
                   PRIVATE symbol_lookup_test.cpp "${ROCATTACH_SYMBOL_LOOKUP_SOURCE}")
    target_include_directories(
        rocattach-symbol-lookup-test
        PRIVATE "${ROCATTACH_SYMBOL_LOOKUP_SOURCE_ROOT}"
                "${ROCATTACH_SYMBOL_LOOKUP_SOURCE_ROOT}/lib/rocprofiler-sdk-rocattach")
    target_link_libraries(
        rocattach-symbol-lookup-test
        PRIVATE rocprofiler-sdk::rocprofiler-sdk-shared-library
                rocprofiler-sdk::rocprofiler-sdk-headers
                rocprofiler-sdk::rocprofiler-sdk-build-flags
                rocprofiler-sdk::rocprofiler-sdk-common-library
                rocprofiler-sdk::tests-common-library
                ${CMAKE_DL_LIBS})
    add_dependencies(
        rocattach-symbol-lookup-test
        rocattach-symbol-lookup-fixture-normal
        rocattach-symbol-lookup-fixture-gnu
        rocattach-symbol-lookup-fixture-sysv
        rocattach-symbol-lookup-fixture-shifted
        rocattach-symbol-lookup-fixture-no-build-id
        rocattach-symbol-lookup-fixture-ambiguous-a
        rocattach-symbol-lookup-fixture-ambiguous-b)

    rocprofiler_add_integration_execute_test(
        rocattach-symbol-lookup-test-execute
        TARGET rocattach-symbol-lookup-test
        ARGS $<TARGET_FILE:rocattach-symbol-lookup-fixture-normal>
             $<TARGET_FILE:rocattach-symbol-lookup-fixture-gnu>
             $<TARGET_FILE:rocattach-symbol-lookup-fixture-sysv>
             $<TARGET_FILE:rocattach-symbol-lookup-fixture-shifted>
             $<TARGET_FILE:rocattach-symbol-lookup-fixture-no-build-id>
             $<TARGET_FILE:rocattach-symbol-lookup-fixture-ambiguous-a>
             $<TARGET_FILE:rocattach-symbol-lookup-fixture-ambiguous-b>
        TIMEOUT 30
        LABELS "attachment"
        ENVIRONMENT "${rocattach-test-env}"
        PASS_REGULAR_EXPRESSION
            "Test PASSED: target ELF resolver resolved exact mapped libraries and rejected ambiguous and malformed mappings"
        FAIL_REGULAR_EXPRESSION "${ROCPROFILER_DEFAULT_FAIL_REGEX}")
else()
    message(
        STATUS
            "Skipping rocattach-symbol-lookup-test: internal rocprofiler-sdk targets are unavailable"
        )
endif()

# Utilize rocattach to use a valid C attachment tool in a basic app
rocprofiler_add_integration_execute_test(
    rocattach-parallel-attach-test-execute
    COMMAND $<TARGET_FILE:rocattach-parallel-attach-test> $<TARGET_FILE:attachment-test>
            $<TARGET_FILE:rocattach-c-attachment-tool>
    DEPENDS rocattach-parallel-attach-test rocattach-c-attachment-tool
    TIMEOUT 45
    LABELS "attachment"
    ENVIRONMENT "${rocattach-test-env}"
    DISABLED ${IS_DISABLED}
    PRELOAD "${ROCPROFILER_MEMCHECK_PRELOAD_ENV_VALUE}"
    PASS_REGULAR_EXPRESSION
        "Test C attachment tool \\(priority=0\\) is using rocprofiler-sdk"
    FAIL_REGULAR_EXPRESSION "${ROCPROFILER_DEFAULT_FAIL_REGEX}")

rocprofiler_add_integration_execute_test(
    rocattach-attachment-lifecycle-test-execute
    COMMAND $<TARGET_FILE:rocattach-parallel-attach-test> $<TARGET_FILE:attachment-test>
            $<TARGET_FILE:rocattach-attachment-lifecycle-tool>
    DEPENDS rocattach-parallel-attach-test rocattach-attachment-lifecycle-tool
    TIMEOUT 45
    LABELS "attachment"
    ENVIRONMENT "${rocattach-test-env}" "ROCPROFILER_TEST_EXPECT_ATTACH_COUNT=1"
    DISABLED ${IS_DISABLED}
    PRELOAD "${ROCPROFILER_MEMCHECK_PRELOAD_ENV_VALUE}"
    PASS_REGULAR_EXPRESSION "Attachment lifecycle test PASSED: 1 session"
    FAIL_REGULAR_EXPRESSION
        "${ROCPROFILER_DEFAULT_FAIL_REGEX}|Attachment lifecycle test FAILED")

rocprofiler_add_integration_execute_test(
    rocattach-attachment-force-load-zero-lifecycle-test-execute
    COMMAND $<TARGET_FILE:rocattach-parallel-attach-test> $<TARGET_FILE:attachment-test>
            $<TARGET_FILE:rocattach-attachment-lifecycle-tool>
    DEPENDS rocattach-parallel-attach-test rocattach-attachment-lifecycle-tool
    TIMEOUT 45
    LABELS "attachment"
    ENVIRONMENT "${rocattach-test-env}" "ROCPROFILER_REGISTER_FORCE_LOAD=0"
                "ROCPROFILER_TEST_EXPECT_ATTACH_COUNT=1"
    DISABLED ${IS_DISABLED}
    PRELOAD "${ROCPROFILER_MEMCHECK_PRELOAD_ENV_VALUE}"
    PASS_REGULAR_EXPRESSION "Attachment lifecycle test PASSED: 1 session"
    FAIL_REGULAR_EXPRESSION
        "${ROCPROFILER_DEFAULT_FAIL_REGEX}|Attachment lifecycle test FAILED")

rocprofiler_add_integration_execute_test(
    rocattach-attachment-reattach-lifecycle-test-execute
    COMMAND $<TARGET_FILE:rocattach-parallel-attach-test> $<TARGET_FILE:attachment-test>
            $<TARGET_FILE:rocattach-attachment-lifecycle-tool> --reattach
    DEPENDS rocattach-parallel-attach-test rocattach-attachment-lifecycle-tool
    TIMEOUT 45
    LABELS "attachment"
    ENVIRONMENT "${rocattach-test-env}" "ROCPROFILER_TEST_EXPECT_ATTACH_COUNT=2"
    DISABLED ${IS_DISABLED}
    PRELOAD "${ROCPROFILER_MEMCHECK_PRELOAD_ENV_VALUE}"
    PASS_REGULAR_EXPRESSION "Attachment lifecycle test PASSED: 2 session"
    FAIL_REGULAR_EXPRESSION
        "${ROCPROFILER_DEFAULT_FAIL_REGEX}|Attachment lifecycle test FAILED")

rocprofiler_add_integration_execute_test(
    rocattach-attachment-failure-retry-test-execute
    COMMAND $<TARGET_FILE:rocattach-parallel-attach-test> $<TARGET_FILE:attachment-test>
            $<TARGET_FILE:rocattach-attachment-lifecycle-tool> --retry-failed-attach
    DEPENDS rocattach-parallel-attach-test rocattach-attachment-lifecycle-tool
    TIMEOUT 45
    LABELS "attachment"
    ENVIRONMENT "${rocattach-test-env}"
    DISABLED ${IS_DISABLED}
    PRELOAD "${ROCPROFILER_MEMCHECK_PRELOAD_ENV_VALUE}"
    PASS_REGULAR_EXPRESSION "Attachment lifecycle test PASSED: 2 session"
    FAIL_REGULAR_EXPRESSION
        "Attachment lifecycle test FAILED|initial attachment unexpectedly succeeded|Segmentation fault|Subprocess aborted"
    )

rocprofiler_add_integration_execute_test(
    rocattach-startup-client-coexistence-test-execute
    COMMAND $<TARGET_FILE:rocattach-parallel-attach-test> $<TARGET_FILE:attachment-test>
            $<TARGET_FILE:rocattach-attachment-lifecycle-tool>
    DEPENDS rocattach-parallel-attach-test rocattach-attachment-lifecycle-tool
            rocattach-startup-lifecycle-tool
    TIMEOUT 45
    LABELS "attachment"
    ENVIRONMENT
        "${rocattach-test-env}" "ROCPROFILER_TEST_EXPECT_ATTACH_COUNT=1"
        "ROCPROFILER_TEST_EXPECT_CLIENT_PRIORITY=1"
        "ROCP_TOOL_LIBRARIES=$<TARGET_FILE:rocattach-startup-lifecycle-tool>"
    DISABLED ${IS_DISABLED}
    PRELOAD "${ROCPROFILER_MEMCHECK_PRELOAD_ENV_VALUE}"
    PASS_REGULAR_EXPRESSION "Attachment lifecycle test PASSED: 1 session"
    FAIL_REGULAR_EXPRESSION
        "${ROCPROFILER_DEFAULT_FAIL_REGEX}|Attachment lifecycle test FAILED")

# These tests require the matching rocprofiler-register anytime-attachment implementation.
# Standalone SDK builds skip them when using an older installed register package.
if(rocprofiler-register_FOUND AND rocprofiler-register_HAS_ANYTIME_ATTACHMENT)
    set(rocattach-hsa-test-env
        "ROCP_TOOL_ATTACH=1"
        "ROCPROFILER_REGISTER_LOG_LEVEL=warning"
        "ROCPROFILER_LOG_LEVEL=warning"
        "ROCATTACH_LOG_LEVEL=warning"
        "LD_LIBRARY_PATH=$<TARGET_FILE_DIR:rocprofiler-sdk::rocprofiler-sdk-shared-library>:$ENV{LD_LIBRARY_PATH}"
        )

    rocprofiler_add_integration_execute_test(
        rocattach-hsa-handoff-test-execute
        COMMAND
            ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/record_coexistence_test.py
            --hsa-handoff --rocattach
            $<TARGET_FILE:rocprofiler-sdk::rocprofiler-sdk-rocattach-shared-library>
            --kernels $<TARGET_FILE:python-hip-kernels> --startup-tool
            $<TARGET_FILE:rocattach-record-startup-tool> --attachment-tool
            $<TARGET_FILE:rocattach-record-attachment-tool> --sync-dir
            ${CMAKE_CURRENT_BINARY_DIR}/hsa-handoff
        DEPENDS rocprofiler-sdk::rocprofiler-sdk-rocattach-shared-library
                python-hip-kernels rocattach-record-startup-tool
                rocattach-record-attachment-tool
        TIMEOUT 120
        LABELS "attachment"
        ENVIRONMENT "${rocattach-hsa-test-env}"
        DISABLED ${IS_DISABLED}
        PASS_REGULAR_EXPRESSION "Attachment record coexistence test PASSED"
        SKIP_REGULAR_EXPRESSION "no ROCm-capable device is detected"
        FAIL_REGULAR_EXPRESSION "${ROCPROFILER_DEFAULT_FAIL_REGEX}")

endif()

rocprofiler_add_integration_execute_test(
    rocattach-record-coexistence-test-execute
    COMMAND
        ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/record_coexistence_test.py
        --rocattach
        $<TARGET_FILE:rocprofiler-sdk::rocprofiler-sdk-rocattach-shared-library> --kernels
        $<TARGET_FILE:python-hip-kernels> --startup-tool
        $<TARGET_FILE:rocattach-record-startup-tool> --attachment-tool
        $<TARGET_FILE:rocattach-record-attachment-tool> --sync-dir
        ${CMAKE_CURRENT_BINARY_DIR}/record-coexistence
    DEPENDS rocprofiler-sdk::rocprofiler-sdk-rocattach-shared-library python-hip-kernels
            rocattach-record-startup-tool rocattach-record-attachment-tool
    TIMEOUT 120
    LABELS "attachment"
    ENVIRONMENT "${rocattach-test-env}"
    DISABLED ${IS_DISABLED}
    PASS_REGULAR_EXPRESSION "Attachment record coexistence test PASSED"
    SKIP_REGULAR_EXPRESSION "no ROCm-capable device is detected"
    FAIL_REGULAR_EXPRESSION "${ROCPROFILER_DEFAULT_FAIL_REGEX}")

rocprofiler_add_integration_execute_test(
    rocattach-reconfiguration-rejection-test-execute
    COMMAND
        ${Python3_EXECUTABLE}
        ${CMAKE_CURRENT_SOURCE_DIR}/reconfiguration_rejection_test.py --rocattach
        $<TARGET_FILE:rocprofiler-sdk::rocprofiler-sdk-rocattach-shared-library> --kernels
        $<TARGET_FILE:python-hip-kernels> --tool $<TARGET_FILE:rocprofiler-sdk-tool>
        --output-dir ${CMAKE_CURRENT_BINARY_DIR}/reconfiguration-rejection
    DEPENDS rocprofiler-sdk::rocprofiler-sdk-rocattach-shared-library rocprofiler-sdk-tool
            python-hip-kernels
    TIMEOUT 120
    LABELS "attachment"
    ENVIRONMENT "${rocattach-test-env}"
    DISABLED ${IS_DISABLED}
    PASS_REGULAR_EXPRESSION "Attachment reconfiguration rejection test PASSED"
    SKIP_REGULAR_EXPRESSION "no ROCm-capable device is detected|No HIP devices found"
    FAIL_REGULAR_EXPRESSION "FATAL|Segmentation fault|Subprocess aborted")

rocprofiler_add_integration_execute_test(
    rocattach-async-detach-output-test-execute
    COMMAND
        ${Python3_EXECUTABLE}
        ${CMAKE_CURRENT_SOURCE_DIR}/reconfiguration_rejection_test.py --scenario
        async-detach --rocattach
        $<TARGET_FILE:rocprofiler-sdk::rocprofiler-sdk-rocattach-shared-library> --kernels
        $<TARGET_FILE:python-hip-kernels> --tool $<TARGET_FILE:rocprofiler-sdk-tool>
        --output-dir ${CMAKE_CURRENT_BINARY_DIR}/async-detach-output
    DEPENDS rocprofiler-sdk::rocprofiler-sdk-rocattach-shared-library rocprofiler-sdk-tool
            python-hip-kernels
    TIMEOUT 120
    LABELS "attachment"
    ENVIRONMENT "${rocattach-test-env}"
    DISABLED ${IS_DISABLED}
    PASS_REGULAR_EXPRESSION "Attachment asynchronous detach output test PASSED"
    SKIP_REGULAR_EXPRESSION "no ROCm-capable device is detected|No HIP devices found"
    FAIL_REGULAR_EXPRESSION "FATAL|Segmentation fault|Subprocess aborted")

rocprofiler_add_integration_execute_test(
    rocattach-active-exit-output-test-execute
    COMMAND
        ${Python3_EXECUTABLE}
        ${CMAKE_CURRENT_SOURCE_DIR}/reconfiguration_rejection_test.py --scenario
        exit-attached --rocattach
        $<TARGET_FILE:rocprofiler-sdk::rocprofiler-sdk-rocattach-shared-library> --kernels
        $<TARGET_FILE:python-hip-kernels> --tool $<TARGET_FILE:rocprofiler-sdk-tool>
        --output-dir ${CMAKE_CURRENT_BINARY_DIR}/active-exit-output
    DEPENDS rocprofiler-sdk::rocprofiler-sdk-rocattach-shared-library rocprofiler-sdk-tool
            python-hip-kernels
    TIMEOUT 120
    LABELS "attachment"
    ENVIRONMENT "${rocattach-test-env}"
    DISABLED ${IS_DISABLED}
    PASS_REGULAR_EXPRESSION "Attachment active-exit output test PASSED"
    SKIP_REGULAR_EXPRESSION "no ROCm-capable device is detected|No HIP devices found"
    FAIL_REGULAR_EXPRESSION "FATAL|Segmentation fault|Subprocess aborted")

# Verify a framework-owned rocprofiler_configure client can initialize normally while the
# attachment listener remains available. Standalone SDK builds skip this cross-component
# test when using an older rocprofiler-register package.
if(rocprofiler-register_FOUND AND rocprofiler-register_HAS_ANYTIME_ATTACHMENT)
    rocprofiler_add_integration_execute_test(
        rocattach-hsa-replay-test-execute
        COMMAND
            ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/record_coexistence_test.py
            --runtime-replay --rocattach
            $<TARGET_FILE:rocprofiler-sdk::rocprofiler-sdk-rocattach-shared-library> --sdk
            $<TARGET_FILE:rocprofiler-sdk::rocprofiler-sdk-shared-library> --kernels
            $<TARGET_FILE:python-hip-kernels> --startup-tool
            $<TARGET_FILE:rocattach-record-startup-tool> --attachment-tool
            $<TARGET_FILE:rocattach-record-attachment-tool> --replay-tool
            $<TARGET_FILE:rocattach-anytime-replay-tool> --sync-dir
            ${CMAKE_CURRENT_BINARY_DIR}/hsa-replay
        DEPENDS rocprofiler-sdk::rocprofiler-sdk-rocattach-shared-library
                python-hip-kernels rocattach-record-startup-tool
                rocattach-record-attachment-tool rocattach-anytime-replay-tool
        TIMEOUT 120
        LABELS "attachment"
        ENVIRONMENT "${rocattach-hsa-test-env}"
        DISABLED ${IS_DISABLED}
        PASS_REGULAR_EXPRESSION "Attachment record coexistence test PASSED"
        SKIP_REGULAR_EXPRESSION "no ROCm-capable device is detected"
        FAIL_REGULAR_EXPRESSION "${ROCPROFILER_DEFAULT_FAIL_REGEX}")

    rocprofiler_add_integration_execute_test(
        rocattach-code-object-replay-test-execute
        TARGET rocattach-code-object-replay-test
        ARGS $<TARGET_FILE:python-hip-kernels>
             $<TARGET_FILE:rocattach-code-object-startup-tool>
             $<TARGET_FILE:rocattach-code-object-attachment-tool>
        DEPENDS python-hip-kernels rocattach-code-object-replay-test
                rocattach-code-object-startup-tool rocattach-code-object-attachment-tool
        TIMEOUT 120
        LABELS "attachment"
        ENVIRONMENT "${rocattach-hsa-test-env}"
        DISABLED ${IS_DISABLED}
        PASS_REGULAR_EXPRESSION "Code-object replay test PASSED"
        SKIP_REGULAR_EXPRESSION "no ROCm-capable device is detected"
        FAIL_REGULAR_EXPRESSION "${ROCPROFILER_DEFAULT_FAIL_REGEX}")

    rocprofiler_add_integration_execute_test(
        rocattach-descriptor-queue-startup-test-execute
        TARGET rocattach-descriptor-queue-startup-test
        ARGS $<TARGET_FILE:rocattach-record-startup-tool>
        DEPENDS rocattach-descriptor-queue-startup-test rocattach-record-startup-tool
        TIMEOUT 30
        LABELS "attachment"
        ENVIRONMENT "${rocattach-hsa-test-env}"
        DISABLED ${IS_DISABLED}
        PASS_REGULAR_EXPRESSION "Descriptor queue startup test PASSED"
        SKIP_REGULAR_EXPRESSION
            "hsa_amd_queue_create is unavailable|no ROCm-capable device is detected"
        FAIL_REGULAR_EXPRESSION "${ROCPROFILER_DEFAULT_FAIL_REGEX}")

    rocprofiler_add_integration_execute_test(
        rocattach-direct-attachment-lifecycle-test-execute
        TARGET rocattach-direct-attachment-lifecycle-test
        ARGS $<TARGET_FILE:rocattach-attachment-lifecycle-tool>
        DEPENDS rocattach-direct-attachment-lifecycle-test
                rocattach-attachment-lifecycle-tool
        TIMEOUT 15
        LABELS "attachment"
        ENVIRONMENT "${rocattach-test-env}"
        PASS_REGULAR_EXPRESSION "Attachment lifecycle test PASSED: 1 session"
        FAIL_REGULAR_EXPRESSION
            "${ROCPROFILER_DEFAULT_FAIL_REGEX}|Direct attachment lifecycle test FAILED|Attachment lifecycle test FAILED"
        )

    rocprofiler_add_integration_execute_test(
        rocattach-direct-anytime-client-coexistence-test-execute
        TARGET rocattach-direct-attachment-lifecycle-test
        ARGS $<TARGET_FILE:rocattach-startup-lifecycle-tool>
             $<TARGET_FILE:rocattach-attachment-lifecycle-tool>
        DEPENDS rocattach-direct-attachment-lifecycle-test
                rocattach-startup-lifecycle-tool rocattach-attachment-lifecycle-tool
        TIMEOUT 15
        LABELS "attachment"
        ENVIRONMENT "${rocattach-test-env}"
        PASS_REGULAR_EXPRESSION "Attachment lifecycle test PASSED: 1 session"
        FAIL_REGULAR_EXPRESSION
            "${ROCPROFILER_DEFAULT_FAIL_REGEX}|Direct attachment lifecycle test FAILED|Attachment lifecycle test FAILED"
        )

    rocprofiler_add_integration_execute_test(
        rocattach-direct-callbackless-lifecycle-test-execute
        TARGET rocattach-direct-attachment-lifecycle-test
        ARGS --expect-callbackless $<TARGET_FILE:rocattach-callbackless-lifecycle-tool>
        DEPENDS rocattach-direct-attachment-lifecycle-test
                rocattach-callbackless-lifecycle-tool
        TIMEOUT 15
        LABELS "attachment"
        ENVIRONMENT "${rocattach-test-env}"
        PASS_REGULAR_EXPRESSION "Callback-less attachment lifecycle test PASSED"
        FAIL_REGULAR_EXPRESSION
            "${ROCPROFILER_DEFAULT_FAIL_REGEX}|Direct attachment lifecycle test FAILED|Attachment lifecycle test FAILED"
        )

    rocprofiler_add_integration_execute_test(
        rocattach-direct-declined-client-test-execute
        TARGET rocattach-direct-attachment-lifecycle-test
        ARGS --expect-decline $<TARGET_FILE:rocprofiler-sdk-c-tool>
        DEPENDS rocattach-direct-attachment-lifecycle-test rocprofiler-sdk-c-tool
        TIMEOUT 15
        LABELS "attachment"
        ENVIRONMENT "${rocattach-test-env}"
        PASS_REGULAR_EXPRESSION "Declined attachment client test PASSED"
        FAIL_REGULAR_EXPRESSION
            "${ROCPROFILER_DEFAULT_FAIL_REGEX}|Direct attachment lifecycle test FAILED")

    rocprofiler_add_integration_execute_test(
        rocattach-direct-declined-client-recovery-test-execute
        TARGET rocattach-direct-attachment-lifecycle-test
        ARGS --decline-then-attach $<TARGET_FILE:rocprofiler-sdk-c-tool>
             $<TARGET_FILE:rocattach-attachment-lifecycle-tool>
        DEPENDS rocattach-direct-attachment-lifecycle-test rocprofiler-sdk-c-tool
                rocattach-attachment-lifecycle-tool
        TIMEOUT 15
        LABELS "attachment"
        ENVIRONMENT "${rocattach-test-env}"
        PASS_REGULAR_EXPRESSION "Attachment lifecycle test PASSED: 1 session"
        FAIL_REGULAR_EXPRESSION
            "${ROCPROFILER_DEFAULT_FAIL_REGEX}|Direct attachment lifecycle test FAILED|Attachment lifecycle test FAILED"
        )

    rocprofiler_add_integration_execute_test(
        rocattach-direct-declined-intercept-retention-test-execute
        TARGET rocattach-direct-attachment-lifecycle-test
        ARGS --expect-declined-retained $<TARGET_FILE:rocattach-declined-intercept-tool>
        DEPENDS rocattach-direct-attachment-lifecycle-test
                rocattach-declined-intercept-tool
        TIMEOUT 15
        LABELS "attachment"
        ENVIRONMENT "${rocattach-test-env}"
        PASS_REGULAR_EXPRESSION "Declined attachment client test PASSED"
        FAIL_REGULAR_EXPRESSION
            "${ROCPROFILER_DEFAULT_FAIL_REGEX}|Direct attachment lifecycle test FAILED")

    rocprofiler_add_integration_execute_test(
        rocattach-implicit-configure-test-execute
        COMMAND
            $<TARGET_FILE:rocattach-parallel-attach-test>
            $<TARGET_FILE:attachment-test-implicit-configure>
            $<TARGET_FILE:rocattach-c-attachment-tool>
        DEPENDS rocattach-parallel-attach-test rocattach-c-attachment-tool
        TIMEOUT 45
        LABELS "attachment"
        ENVIRONMENT "${rocattach-test-env}"
        DISABLED ${IS_DISABLED}
        PRELOAD "${ROCPROFILER_MEMCHECK_PRELOAD_ENV_VALUE}"
        PASS_REGULAR_EXPRESSION
            "Test C attachment tool \\(priority=1\\) is using rocprofiler-sdk"
        FAIL_REGULAR_EXPRESSION "${ROCPROFILER_DEFAULT_FAIL_REGEX}")

    # Runtime attachment explicitly loads the SDK and is independent of startup FORCE_LOAD
    # policy.
    rocprofiler_add_integration_execute_test(
        rocattach-implicit-configure-force-load-zero-test-execute
        COMMAND
            $<TARGET_FILE:rocattach-parallel-attach-test>
            $<TARGET_FILE:attachment-test-implicit-configure>
            $<TARGET_FILE:rocattach-c-attachment-tool>
        DEPENDS rocattach-parallel-attach-test rocattach-c-attachment-tool
        TIMEOUT 45
        LABELS "attachment"
        ENVIRONMENT "${rocattach-test-env}" "ROCPROFILER_REGISTER_FORCE_LOAD=0"
        DISABLED ${IS_DISABLED}
        PRELOAD "${ROCPROFILER_MEMCHECK_PRELOAD_ENV_VALUE}"
        PASS_REGULAR_EXPRESSION
            "Test C attachment tool \\(priority=1\\) is using rocprofiler-sdk"
        FAIL_REGULAR_EXPRESSION "${ROCPROFILER_DEFAULT_FAIL_REGEX}")

    rocprofiler_add_integration_execute_test(
        rocattach-implicit-configure-lifecycle-test-execute
        COMMAND
            $<TARGET_FILE:rocattach-parallel-attach-test>
            $<TARGET_FILE:attachment-test-implicit-configure>
            $<TARGET_FILE:rocattach-attachment-lifecycle-tool>
        DEPENDS rocattach-parallel-attach-test rocattach-attachment-lifecycle-tool
        TIMEOUT 45
        LABELS "attachment"
        ENVIRONMENT "${rocattach-test-env}" "ROCPROFILER_TEST_EXPECT_ATTACH_COUNT=1"
                    "ROCPROFILER_TEST_EXPECT_CLIENT_PRIORITY=1"
        DISABLED ${IS_DISABLED}
        PRELOAD "${ROCPROFILER_MEMCHECK_PRELOAD_ENV_VALUE}"
        PASS_REGULAR_EXPRESSION "Attachment lifecycle test PASSED: 1 session"
        FAIL_REGULAR_EXPRESSION
            "${ROCPROFILER_DEFAULT_FAIL_REGEX}|Attachment lifecycle test FAILED")

else()
    message(
        STATUS
            "Skipping rocattach-implicit-configure-test: rocprofiler-register lacks anytime attachment support"
        )
endif()

rocprofiler_add_integration_execute_test(
    rocattach-stale-register-library-test-execute
    COMMAND $<TARGET_FILE:rocattach-parallel-attach-test> $<TARGET_FILE:attachment-test>
            $<TARGET_FILE:rocattach-c-attachment-tool> --stale-register-library
    DEPENDS rocattach-parallel-attach-test rocattach-c-attachment-tool
    TIMEOUT 45
    LABELS "attachment"
    ENVIRONMENT "${rocattach-test-env}"
    DISABLED ${IS_DISABLED}
    PRELOAD "${ROCPROFILER_MEMCHECK_PRELOAD_ENV_VALUE}"
    PASS_REGULAR_EXPRESSION
        "Attachment test observed ROCPROFILER_TEST_FORWARDING=preserved"
    FAIL_REGULAR_EXPRESSION "${ROCPROFILER_DEFAULT_FAIL_REGEX}")

rocprofiler_add_integration_execute_test(
    rocattach-equivalent-register-library-test-execute
    TARGET rocattach-register-library-alias-test
    ARGS $<TARGET_FILE:rocprofiler-sdk::rocprofiler-sdk-shared-library>
    TIMEOUT 10
    LABELS "attachment"
    ENVIRONMENT
        "ROCPROFILER_LIBRARY_CTOR=0"
        "ROCPROFILER_LOG_LEVEL=${LOG_LEVEL}"
        "LD_LIBRARY_PATH=$<TARGET_FILE_DIR:rocprofiler-sdk::rocprofiler-sdk-shared-library>:$ENV{LD_LIBRARY_PATH}"
    PRELOAD "${ROCPROFILER_MEMCHECK_PRELOAD_ENV_VALUE}"
    PASS_REGULAR_EXPRESSION
        "Test PASSED: equivalent ROCPROFILER_REGISTER_LIBRARY alias accepted"
    FAIL_REGULAR_EXPRESSION
        "${ROCPROFILER_DEFAULT_FAIL_REGEX}|ROCPROFILER_REGISTER_LIBRARY is already set|Test FAILED"
    )

rocprofiler_add_integration_execute_test(
    rocattach-default-tool-soname-test-execute
    TARGET rocattach-tool-path-validation-test
    ARGS --default
    TIMEOUT 5
    LABELS "attachment"
    ENVIRONMENT "${rocattach-test-env}"
    DISABLED ${DEFAULT_TOOL_SONAME_TEST_DISABLED}
    PRELOAD "${ROCPROFILER_MEMCHECK_PRELOAD_ENV_VALUE}"
    PASS_REGULAR_EXPRESSION "Tool library path: librocprofiler-sdk-tool\\.so\\.[0-9]+"
    FAIL_REGULAR_EXPRESSION "Test FAILED")

# Verify absolute tool library paths fail early when target-side dlopen could not resolve
# them from the target mount namespace.
rocprofiler_add_integration_execute_test(
    rocattach-missing-tool-path-test-execute
    TARGET rocattach-tool-path-validation-test
    ARGS /tmp/rocattach-missing-tool-library-does-not-exist.so
    TIMEOUT 5
    LABELS "attachment"
    ENVIRONMENT "${rocattach-test-env}"
    DISABLED ${IS_DISABLED}
    PRELOAD "${ROCPROFILER_MEMCHECK_PRELOAD_ENV_VALUE}"
    PASS_REGULAR_EXPRESSION "is absolute but is not visible"
    FAIL_REGULAR_EXPRESSION "Expected ROCATTACH_STATUS_ERROR_INVALID_ARGUMENT")

rocprofiler_add_integration_execute_test(
    rocattach-nonregular-tool-path-test-execute
    TARGET rocattach-tool-path-validation-test
    ARGS /tmp
    TIMEOUT 5
    LABELS "attachment"
    ENVIRONMENT "${rocattach-test-env}"
    DISABLED ${IS_DISABLED}
    PRELOAD "${ROCPROFILER_MEMCHECK_PRELOAD_ENV_VALUE}"
    PASS_REGULAR_EXPRESSION "does not refer to a regular file"
    FAIL_REGULAR_EXPRESSION "Expected ROCATTACH_STATUS_ERROR_INVALID_ARGUMENT")

# Every library in a colon-delimited tool library list is validated
rocprofiler_add_integration_execute_test(
    rocattach-missing-last-tool-path-test-execute
    TARGET rocattach-tool-path-validation-test
    ARGS "$<TARGET_FILE:rocattach-tool-path-validation-test>:/tmp/rocattach-missing-tool-library-does-not-exist.so"
    TIMEOUT 5
    LABELS "attachment"
    ENVIRONMENT "${rocattach-test-env}"
    DISABLED ${IS_DISABLED}
    PRELOAD "${ROCPROFILER_MEMCHECK_PRELOAD_ENV_VALUE}"
    PASS_REGULAR_EXPRESSION
        "'/tmp/rocattach-missing-tool-library-does-not-exist.so' is absolute but is not visible"
    FAIL_REGULAR_EXPRESSION "Expected ROCATTACH_STATUS_ERROR_INVALID_ARGUMENT")

rocprofiler_add_integration_execute_test(
    rocattach-missing-first-tool-path-test-execute
    TARGET rocattach-tool-path-validation-test
    ARGS "/tmp/rocattach-missing-tool-library-does-not-exist.so:$<TARGET_FILE:rocattach-tool-path-validation-test>"
    TIMEOUT 5
    LABELS "attachment"
    ENVIRONMENT "${rocattach-test-env}"
    DISABLED ${IS_DISABLED}
    PRELOAD "${ROCPROFILER_MEMCHECK_PRELOAD_ENV_VALUE}"
    PASS_REGULAR_EXPRESSION
        "'/tmp/rocattach-missing-tool-library-does-not-exist.so' is absolute but is not visible"
    FAIL_REGULAR_EXPRESSION "Expected ROCATTACH_STATUS_ERROR_INVALID_ARGUMENT")

rocprofiler_add_integration_execute_test(
    rocattach-delimiter-only-tool-path-test-execute
    TARGET rocattach-tool-path-validation-test
    ARGS "::"
    TIMEOUT 5
    LABELS "attachment"
    ENVIRONMENT "${rocattach-test-env}"
    DISABLED ${IS_DISABLED}
    PRELOAD "${ROCPROFILER_MEMCHECK_PRELOAD_ENV_VALUE}"
    PASS_REGULAR_EXPRESSION "Tool library path must not be empty"
    FAIL_REGULAR_EXPRESSION "Expected ROCATTACH_STATUS_ERROR_INVALID_ARGUMENT")

rocprofiler_add_integration_execute_test(
    rocattach-empty-tool-path-test-execute
    TARGET rocattach-tool-path-validation-test
    ARGS --empty
    TIMEOUT 5
    LABELS "attachment"
    ENVIRONMENT "${rocattach-test-env}"
    DISABLED ${IS_DISABLED}
    PRELOAD "${ROCPROFILER_MEMCHECK_PRELOAD_ENV_VALUE}"
    PASS_REGULAR_EXPRESSION "Tool library path must not be empty"
    FAIL_REGULAR_EXPRESSION "Expected ROCATTACH_STATUS_ERROR_INVALID_ARGUMENT")

rocprofiler_add_integration_execute_test(
    rocattach-tool-attach-error-test-execute
    TARGET rocattach-tool-attach-error-test
    ARGS $<TARGET_FILE:rocprofiler-sdk-tool>
    DEPENDS rocprofiler-sdk-tool
    TIMEOUT 15
    LABELS "attachment"
    ENVIRONMENT "${rocattach-test-env}"
    PASS_REGULAR_EXPRESSION
        "Tool attach error test PASSED: invalid context rejected without aborting"
    FAIL_REGULAR_EXPRESSION
        "${ROCPROFILER_DEFAULT_FAIL_REGEX}|Tool attach error test FAILED")

# Utilize rocattach to verify signals are correctly forwarded to a target application
# during attachment
rocprofiler_add_integration_execute_test(
    rocattach-parallel-attach-test-signal-execute
    COMMAND $<TARGET_FILE:rocattach-parallel-attach-test> $<TARGET_FILE:attachment-test>
            $<TARGET_FILE:rocattach-c-attachment-tool> --send-signal
    DEPENDS rocattach-parallel-attach-test rocattach-c-attachment-tool
    TIMEOUT 45
    LABELS "attachment"
    ENVIRONMENT "${rocattach-test-env}"
    DISABLED ${IS_DISABLED}
    PRELOAD "${ROCPROFILER_MEMCHECK_PRELOAD_ENV_VALUE}"
    PASS_REGULAR_EXPRESSION "Attachment test process [0-9]+ received signal 28"
    FAIL_REGULAR_EXPRESSION "${ROCPROFILER_DEFAULT_FAIL_REGEX}")

add_executable(rocattach-attach-tree-test)
target_sources(rocattach-attach-tree-test PRIVATE attach_tree.cpp)
target_link_libraries(
    rocattach-attach-tree-test
    PRIVATE rocprofiler-sdk::rocprofiler-sdk rocprofiler-sdk::tests-build-flags
            rocprofiler-sdk::tests-common-library
            rocprofiler-sdk::rocprofiler-sdk-rocattach-shared-library)

rocprofiler_add_integration_execute_test(
    rocattach-attach-tree-test-execute
    TARGET rocattach-attach-tree-test
    ARGS $<TARGET_FILE:attachment-test> $<TARGET_FILE:rocattach-c-attachment-tool>
    DEPENDS rocattach-c-attachment-tool
    TIMEOUT 45
    LABELS "attachment"
    ENVIRONMENT "${rocattach-test-env}"
    DISABLED ${IS_DISABLED}
    PRELOAD "${ROCPROFILER_MEMCHECK_PRELOAD_ENV_VALUE}"
    PASS_REGULAR_EXPRESSION "verified: grandchild pid [0-9]+ loaded the tool library"
    FAIL_REGULAR_EXPRESSION "${ROCPROFILER_DEFAULT_FAIL_REGEX}")

# Test that attach fails gracefully when target process lacks ROCP_TOOL_ATTACH=1. Verifies
# that rocattach returns an error status without crashing the target.
add_executable(rocattach-without-env-test)
target_sources(rocattach-without-env-test PRIVATE attach_without_env.cpp)
target_link_libraries(
    rocattach-without-env-test
    PRIVATE rocprofiler-sdk::rocprofiler-sdk rocprofiler-sdk::tests-build-flags
            rocprofiler-sdk::tests-common-library
            rocprofiler-sdk::rocprofiler-sdk-rocattach-shared-library)

# Deliberately omit ROCP_TOOL_ATTACH=1 to test error handling
set(rocattach-without-env-test-env
    "ROCPROFILER_REGISTER_LOG_LEVEL=${LOG_LEVEL}"
    "ROCPROFILER_LOG_LEVEL=${LOG_LEVEL}"
    "ROCATTACH_LOG_LEVEL=${LOG_LEVEL}"
    "LD_LIBRARY_PATH=$<TARGET_FILE_DIR:rocprofiler-sdk::rocprofiler-sdk-shared-library>:$ENV{LD_LIBRARY_PATH}"
    )

rocprofiler_add_integration_execute_test(
    rocattach-without-env-test-execute
    TARGET rocattach-without-env-test
    ARGS $<TARGET_FILE:attachment-test> attach
    TIMEOUT 45
    DISABLED ${IS_DISABLED}
    LABELS "attachment"
    PRELOAD "${PRELOAD_ENV}"
    ENVIRONMENT "${rocattach-without-env-test-env}"
    PASS_REGULAR_EXPRESSION
        "Test PASSED: attach failed gracefully without crashing target"
    FAIL_REGULAR_EXPRESSION "Test FAILED|error: attach succeeded|unexpected attach status"
    )

rocprofiler_add_integration_execute_test(
    rocattach-without-env-tree-test-execute
    TARGET rocattach-without-env-test
    ARGS $<TARGET_FILE:attachment-test> attach-tree
    TIMEOUT 45
    DISABLED ${IS_DISABLED}
    LABELS "attachment"
    PRELOAD "${PRELOAD_ENV}"
    ENVIRONMENT "${rocattach-without-env-test-env}"
    PASS_REGULAR_EXPRESSION
        "Test PASSED: attach failed gracefully without crashing target"
    FAIL_REGULAR_EXPRESSION "Test FAILED|error: attach succeeded|unexpected attach status"
    )

# Test that a tool library the target cannot load fails the attach without bringing down
# the target. The rocprofiler-sdk under test is preloaded so that rocprofiler-register
# uses it instead of an SDK colocated with an installed rocprofiler-register.
if(ROCPROFILER_MEMCHECK_PRELOAD_ENV_VALUE)
    set(rocattach-missing-tool-library-preload
        "${ROCPROFILER_MEMCHECK_PRELOAD_ENV_VALUE}:$<TARGET_FILE:rocprofiler-sdk::rocprofiler-sdk-shared-library>"
        )
else()
    set(rocattach-missing-tool-library-preload
        "$<TARGET_FILE:rocprofiler-sdk::rocprofiler-sdk-shared-library>")
endif()

rocprofiler_add_integration_execute_test(
    rocattach-missing-tool-library-test-execute
    TARGET rocattach-without-env-test
    ARGS $<TARGET_FILE:attachment-test> attach-missing-tool
         $<TARGET_FILE:rocprofiler-sdk-c-tool>
    TIMEOUT 45
    DISABLED ${IS_DISABLED}
    LABELS "attachment"
    PRELOAD "${rocattach-missing-tool-library-preload}"
    ENVIRONMENT "${rocattach-test-env}"
    PASS_REGULAR_EXPRESSION
        "Test PASSED: attach failed gracefully without crashing target"
    FAIL_REGULAR_EXPRESSION "Test FAILED|error: attach succeeded|unexpected attach status"
    )
