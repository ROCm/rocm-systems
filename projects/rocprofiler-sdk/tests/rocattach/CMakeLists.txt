#
# rocprofv3 tool test
#
cmake_minimum_required(VERSION 3.24 FATAL_ERROR)

project(
    rocprofiler-sdk-tests-rocattach
    LANGUAGES CXX
    VERSION 0.0.0)

find_package(rocprofiler-sdk REQUIRED)
find_package(rocprofiler-sdk-rocattach REQUIRED)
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

add_library(rocattach-minimal-attachment-tool SHARED)
target_sources(rocattach-minimal-attachment-tool PRIVATE minimal_attachment_tool.cpp)
target_compile_definitions(rocattach-minimal-attachment-tool PRIVATE __HIP_PLATFORM_AMD__)
target_link_libraries(
    rocattach-minimal-attachment-tool PRIVATE rocprofiler-sdk::rocprofiler-sdk
                                              rocprofiler-sdk::tests-build-flags)

add_library(rocattach-minimal-startup-tool SHARED)
target_sources(rocattach-minimal-startup-tool PRIVATE minimal_attachment_tool.cpp)
target_compile_definitions(rocattach-minimal-startup-tool
                           PRIVATE ROCPROFILER_TEST_STARTUP_TOOL=1 __HIP_PLATFORM_AMD__)
target_link_libraries(
    rocattach-minimal-startup-tool PRIVATE rocprofiler-sdk::rocprofiler-sdk
                                           rocprofiler-sdk::tests-build-flags)

add_library(rocattach-minimal-rollback-tool SHARED)
target_sources(rocattach-minimal-rollback-tool PRIVATE minimal_attachment_tool.cpp)
target_compile_definitions(rocattach-minimal-rollback-tool
                           PRIVATE ROCPROFILER_TEST_ROLLBACK_TOOL=1 __HIP_PLATFORM_AMD__)
target_link_libraries(
    rocattach-minimal-rollback-tool PRIVATE rocprofiler-sdk::rocprofiler-sdk
                                            rocprofiler-sdk::tests-build-flags)

add_library(rocattach-minimal-callback-success-tool SHARED)
target_sources(rocattach-minimal-callback-success-tool
               PRIVATE minimal_attachment_tool.cpp)
target_compile_definitions(
    rocattach-minimal-callback-success-tool
    PRIVATE ROCPROFILER_TEST_CALLBACK_SUCCESS_TOOL=1 __HIP_PLATFORM_AMD__)
target_link_libraries(
    rocattach-minimal-callback-success-tool PRIVATE rocprofiler-sdk::rocprofiler-sdk
                                                    rocprofiler-sdk::tests-build-flags)

add_library(rocattach-minimal-callback-failure-tool SHARED)
target_sources(rocattach-minimal-callback-failure-tool
               PRIVATE minimal_attachment_tool.cpp)
target_compile_definitions(
    rocattach-minimal-callback-failure-tool
    PRIVATE ROCPROFILER_TEST_CALLBACK_FAILURE_TOOL=1 __HIP_PLATFORM_AMD__)
target_link_libraries(
    rocattach-minimal-callback-failure-tool PRIVATE rocprofiler-sdk::rocprofiler-sdk
                                                    rocprofiler-sdk::tests-build-flags)

add_library(rocattach-minimal-reattach-failure-tool SHARED)
target_sources(rocattach-minimal-reattach-failure-tool
               PRIVATE minimal_attachment_tool.cpp)
target_compile_definitions(
    rocattach-minimal-reattach-failure-tool
    PRIVATE ROCPROFILER_TEST_REATTACH_FAILURE_TOOL=1 __HIP_PLATFORM_AMD__)
target_link_libraries(
    rocattach-minimal-reattach-failure-tool PRIVATE rocprofiler-sdk::rocprofiler-sdk
                                                    rocprofiler-sdk::tests-build-flags)

add_library(rocattach-declining-tool SHARED)
target_sources(rocattach-declining-tool PRIVATE declining_attachment_tool.cpp)
target_link_libraries(
    rocattach-declining-tool PRIVATE rocprofiler-sdk::rocprofiler-sdk-headers
                                     rocprofiler-sdk::tests-build-flags)

add_library(rocattach-ambient-configure-fixture SHARED)
target_sources(rocattach-ambient-configure-fixture PRIVATE ambient_configure_fixture.cpp)
target_link_libraries(
    rocattach-ambient-configure-fixture PRIVATE rocprofiler-sdk::rocprofiler-sdk-headers
                                                rocprofiler-sdk::tests-build-flags)

set(rocattach-register-headers-target)
if(TARGET rocprofiler-register::headers)
    set(rocattach-register-headers-target rocprofiler-register::headers)
elseif(TARGET rocprofiler-register::rocprofiler-register-headers)
    set(rocattach-register-headers-target
        rocprofiler-register::rocprofiler-register-headers)
endif()

if(TARGET rocprofiler-sdk::rocprofiler-sdk-common-library
   AND rocattach-register-headers-target)
    add_executable(rocattach-queue-registration-test)
    target_sources(rocattach-queue-registration-test PRIVATE queue_registration_test.cpp)
    target_include_directories(rocattach-queue-registration-test
                               PRIVATE "${CMAKE_CURRENT_LIST_DIR}/../../source")
    target_link_libraries(
        rocattach-queue-registration-test
        PRIVATE rocprofiler-sdk::rocprofiler-sdk-headers
                rocprofiler-sdk::tests-build-flags
                rocprofiler-sdk::rocprofiler-sdk-memcheck
                rocprofiler-sdk::rocprofiler-sdk-common-library
                ${rocattach-register-headers-target})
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

# Utilize rocattach to use a generic C tool in a basic app
rocprofiler_add_integration_execute_test(
    rocattach-parallel-attach-test-execute
    COMMAND $<TARGET_FILE:rocattach-parallel-attach-test> $<TARGET_FILE:attachment-test>
            $<TARGET_FILE:rocprofiler-sdk-c-tool-configured>
    DEPENDS rocattach-parallel-attach-test
    TIMEOUT 45
    LABELS "attachment"
    ENVIRONMENT "${rocattach-test-env}"
    DISABLED ${IS_DISABLED}
    PRELOAD "${ROCPROFILER_MEMCHECK_PRELOAD_ENV_VALUE}"
    PASS_REGULAR_EXPRESSION "Test C tool \\(priority=0\\) is using rocprofiler-sdk v"
    FAIL_REGULAR_EXPRESSION "${ROCPROFILER_DEFAULT_FAIL_REGEX}")

rocprofiler_add_integration_execute_test(
    rocattach-ambient-persistent-stream-test-execute
    COMMAND
        ${Python3_EXECUTABLE}
        ${CMAKE_CURRENT_SOURCE_DIR}/ambient_persistent_stream_test.py --rocattach
        $<TARGET_FILE:rocprofiler-sdk::rocprofiler-sdk-rocattach-shared-library> --sdk
        $<TARGET_FILE:rocprofiler-sdk::rocprofiler-sdk-shared-library> --fixture
        $<TARGET_FILE:rocattach-ambient-configure-fixture> --kernels
        $<TARGET_FILE:python-hip-kernels> --tool
        $<TARGET_FILE:rocattach-minimal-attachment-tool> --sync-dir
        ${CMAKE_CURRENT_BINARY_DIR}/ambient-persistent-stream
    DEPENDS rocprofiler-sdk::rocprofiler-sdk-rocattach-shared-library
            rocprofiler-sdk::rocprofiler-sdk-shared-library python-hip-kernels
            rocattach-ambient-configure-fixture rocattach-minimal-attachment-tool
    TIMEOUT 120
    LABELS "attachment"
    ENVIRONMENT "${rocattach-test-env}"
    DISABLED ${IS_DISABLED}
    PASS_REGULAR_EXPRESSION "Ambient persistent-stream attachment test PASSED"
    SKIP_REGULAR_EXPRESSION "no ROCm-capable device is detected"
    FAIL_REGULAR_EXPRESSION
        "${ROCPROFILER_DEFAULT_FAIL_REGEX}|Minimal attachment tool FAILED|sdk-attach API table was registered after HSA|Queue controller was initialized before attach table"
    )

rocprofiler_add_integration_execute_test(
    rocattach-missing-startup-tool-test-execute
    COMMAND
        ${Python3_EXECUTABLE}
        ${CMAKE_CURRENT_SOURCE_DIR}/ambient_persistent_stream_test.py --rocattach
        $<TARGET_FILE:rocprofiler-sdk::rocprofiler-sdk-rocattach-shared-library> --sdk
        $<TARGET_FILE:rocprofiler-sdk::rocprofiler-sdk-shared-library> --fixture
        $<TARGET_FILE:rocattach-ambient-configure-fixture> --kernels
        $<TARGET_FILE:python-hip-kernels> --tool
        $<TARGET_FILE:rocattach-minimal-attachment-tool> --missing-startup-tool
        /tmp/rocattach-missing-startup-tool-does-not-exist.so --sync-dir
        ${CMAKE_CURRENT_BINARY_DIR}/missing-startup-tool
    DEPENDS rocprofiler-sdk::rocprofiler-sdk-rocattach-shared-library
            rocprofiler-sdk::rocprofiler-sdk-shared-library python-hip-kernels
            rocattach-ambient-configure-fixture rocattach-minimal-attachment-tool
    TIMEOUT 120
    LABELS "attachment"
    ENVIRONMENT "${rocattach-test-env}"
    DISABLED ${IS_DISABLED}
    PASS_REGULAR_EXPRESSION "Ambient persistent-stream attachment test PASSED"
    SKIP_REGULAR_EXPRESSION "no ROCm-capable device is detected"
    FAIL_REGULAR_EXPRESSION
        "threw an exception|Permission denied|Could not create logging file|Subprocess aborted|Minimal attachment tool FAILED|sdk-attach API table was registered after HSA|Queue controller was initialized before attach table"
    )

rocprofiler_add_integration_execute_test(
    rocattach-failed-callback-rollback-test-execute
    COMMAND
        ${Python3_EXECUTABLE}
        ${CMAKE_CURRENT_SOURCE_DIR}/ambient_persistent_stream_test.py --rocattach
        $<TARGET_FILE:rocprofiler-sdk::rocprofiler-sdk-rocattach-shared-library> --sdk
        $<TARGET_FILE:rocprofiler-sdk::rocprofiler-sdk-shared-library> --fixture
        $<TARGET_FILE:rocattach-ambient-configure-fixture> --kernels
        $<TARGET_FILE:python-hip-kernels> --tool
        $<TARGET_FILE:rocattach-minimal-attachment-tool> --startup-tool
        $<TARGET_FILE:rocattach-minimal-startup-tool> --callback-success-tool
        $<TARGET_FILE:rocattach-minimal-callback-success-tool> --callback-failure-tool
        $<TARGET_FILE:rocattach-minimal-callback-failure-tool> --sync-dir
        ${CMAKE_CURRENT_BINARY_DIR}/failed-callback-rollback
    DEPENDS rocprofiler-sdk::rocprofiler-sdk-rocattach-shared-library
            rocprofiler-sdk::rocprofiler-sdk-shared-library
            python-hip-kernels
            rocattach-ambient-configure-fixture
            rocattach-minimal-attachment-tool
            rocattach-minimal-startup-tool
            rocattach-minimal-callback-success-tool
            rocattach-minimal-callback-failure-tool
    TIMEOUT 120
    LABELS "attachment"
    ENVIRONMENT "${rocattach-test-env}"
    DISABLED ${IS_DISABLED}
    PASS_REGULAR_EXPRESSION "Ambient persistent-stream attachment test PASSED"
    SKIP_REGULAR_EXPRESSION "no ROCm-capable device is detected"
    FAIL_REGULAR_EXPRESSION
        "threw an exception|Permission denied|Could not create logging file|Subprocess aborted|Minimal attachment tool FAILED|sdk-attach API table was registered after HSA|Queue controller was initialized before attach table"
    )

rocprofiler_add_integration_execute_test(
    rocattach-partial-configuration-rollback-test-execute
    COMMAND
        ${Python3_EXECUTABLE}
        ${CMAKE_CURRENT_SOURCE_DIR}/ambient_persistent_stream_test.py --rocattach
        $<TARGET_FILE:rocprofiler-sdk::rocprofiler-sdk-rocattach-shared-library> --sdk
        $<TARGET_FILE:rocprofiler-sdk::rocprofiler-sdk-shared-library> --fixture
        $<TARGET_FILE:rocattach-ambient-configure-fixture> --kernels
        $<TARGET_FILE:python-hip-kernels> --tool
        $<TARGET_FILE:rocattach-minimal-attachment-tool> --rollback-tool
        $<TARGET_FILE:rocattach-minimal-rollback-tool> --declining-tool
        $<TARGET_FILE:rocattach-declining-tool> --startup-tool
        $<TARGET_FILE:rocattach-minimal-startup-tool> --sync-dir
        ${CMAKE_CURRENT_BINARY_DIR}/partial-configuration-rollback
    DEPENDS rocprofiler-sdk::rocprofiler-sdk-rocattach-shared-library
            rocprofiler-sdk::rocprofiler-sdk-shared-library
            python-hip-kernels
            rocattach-ambient-configure-fixture
            rocattach-minimal-attachment-tool
            rocattach-minimal-rollback-tool
            rocattach-declining-tool
            rocattach-minimal-startup-tool
    TIMEOUT 120
    LABELS "attachment"
    ENVIRONMENT "${rocattach-test-env}"
    DISABLED ${IS_DISABLED}
    PASS_REGULAR_EXPRESSION "Ambient persistent-stream attachment test PASSED"
    SKIP_REGULAR_EXPRESSION "no ROCm-capable device is detected"
    FAIL_REGULAR_EXPRESSION
        "threw an exception|Permission denied|Could not create logging file|Subprocess aborted|Minimal attachment tool FAILED|sdk-attach API table was registered after HSA|Queue controller was initialized before attach table"
    )

rocprofiler_add_integration_execute_test(
    rocattach-failed-reattach-retry-test-execute
    COMMAND
        ${Python3_EXECUTABLE}
        ${CMAKE_CURRENT_SOURCE_DIR}/ambient_persistent_stream_test.py --rocattach
        $<TARGET_FILE:rocprofiler-sdk::rocprofiler-sdk-rocattach-shared-library> --sdk
        $<TARGET_FILE:rocprofiler-sdk::rocprofiler-sdk-shared-library> --fixture
        $<TARGET_FILE:rocattach-ambient-configure-fixture> --kernels
        $<TARGET_FILE:python-hip-kernels> --tool
        $<TARGET_FILE:rocattach-minimal-reattach-failure-tool> --reattach-failure
        --sync-dir ${CMAKE_CURRENT_BINARY_DIR}/failed-reattach-retry
    DEPENDS rocprofiler-sdk::rocprofiler-sdk-rocattach-shared-library
            rocprofiler-sdk::rocprofiler-sdk-shared-library python-hip-kernels
            rocattach-ambient-configure-fixture rocattach-minimal-reattach-failure-tool
    TIMEOUT 120
    LABELS "attachment"
    ENVIRONMENT "${rocattach-test-env}"
    DISABLED ${IS_DISABLED}
    PASS_REGULAR_EXPRESSION "Ambient persistent-stream attachment test PASSED"
    SKIP_REGULAR_EXPRESSION "no ROCm-capable device is detected"
    FAIL_REGULAR_EXPRESSION
        "threw an exception|Permission denied|Could not create logging file|Subprocess aborted|Minimal attachment tool FAILED|sdk-attach API table was registered after HSA|Queue controller was initialized before attach table"
    )

rocprofiler_add_integration_execute_test(
    rocattach-startup-client-coexistence-test-execute
    COMMAND
        ${Python3_EXECUTABLE}
        ${CMAKE_CURRENT_SOURCE_DIR}/ambient_persistent_stream_test.py --rocattach
        $<TARGET_FILE:rocprofiler-sdk::rocprofiler-sdk-rocattach-shared-library> --sdk
        $<TARGET_FILE:rocprofiler-sdk::rocprofiler-sdk-shared-library> --fixture
        $<TARGET_FILE:rocattach-ambient-configure-fixture> --kernels
        $<TARGET_FILE:python-hip-kernels> --tool
        $<TARGET_FILE:rocattach-minimal-attachment-tool> --startup-tool
        $<TARGET_FILE:rocattach-minimal-startup-tool> --sync-dir
        ${CMAKE_CURRENT_BINARY_DIR}/startup-client-coexistence
    DEPENDS rocprofiler-sdk::rocprofiler-sdk-rocattach-shared-library
            rocprofiler-sdk::rocprofiler-sdk-shared-library
            python-hip-kernels
            rocattach-ambient-configure-fixture
            rocattach-minimal-attachment-tool
            rocattach-minimal-startup-tool
    TIMEOUT 120
    LABELS "attachment"
    ENVIRONMENT "${rocattach-test-env}"
    DISABLED ${IS_DISABLED}
    PASS_REGULAR_EXPRESSION "Ambient persistent-stream attachment test PASSED"
    SKIP_REGULAR_EXPRESSION "no ROCm-capable device is detected"
    FAIL_REGULAR_EXPRESSION
        "${ROCPROFILER_DEFAULT_FAIL_REGEX}|Minimal attachment tool FAILED|sdk-attach API table was registered after HSA|Queue controller was initialized before attach table"
    )

rocprofiler_add_integration_execute_test(
    rocattach-anytime-client-coexistence-test-execute
    COMMAND
        ${Python3_EXECUTABLE}
        ${CMAKE_CURRENT_SOURCE_DIR}/ambient_persistent_stream_test.py --rocattach
        $<TARGET_FILE:rocprofiler-sdk::rocprofiler-sdk-rocattach-shared-library> --sdk
        $<TARGET_FILE:rocprofiler-sdk::rocprofiler-sdk-shared-library> --fixture
        $<TARGET_FILE:rocattach-ambient-configure-fixture> --kernels
        $<TARGET_FILE:python-hip-kernels> --tool
        $<TARGET_FILE:rocattach-minimal-attachment-tool> --startup-tool
        $<TARGET_FILE:rocattach-minimal-startup-tool> --force-startup-tool --sync-dir
        ${CMAKE_CURRENT_BINARY_DIR}/anytime-client-coexistence
    DEPENDS rocprofiler-sdk::rocprofiler-sdk-rocattach-shared-library
            rocprofiler-sdk::rocprofiler-sdk-shared-library
            python-hip-kernels
            rocattach-ambient-configure-fixture
            rocattach-minimal-attachment-tool
            rocattach-minimal-startup-tool
    TIMEOUT 120
    LABELS "attachment"
    ENVIRONMENT "${rocattach-test-env}"
    DISABLED ${IS_DISABLED}
    PASS_REGULAR_EXPRESSION "Ambient persistent-stream attachment test PASSED"
    SKIP_REGULAR_EXPRESSION "no ROCm-capable device is detected"
    FAIL_REGULAR_EXPRESSION
        "${ROCPROFILER_DEFAULT_FAIL_REGEX}|Minimal attachment tool FAILED|sdk-attach API table was registered after HSA|Queue controller was initialized before attach table"
    )

if(TARGET rocattach-queue-registration-test)
    rocprofiler_add_integration_execute_test(
        rocattach-queue-registration-test-execute
        TARGET rocattach-queue-registration-test
        DEPENDS rocattach-queue-registration-test
        TIMEOUT 30
        LABELS "attachment"
        ENVIRONMENT "${rocattach-test-env}"
        DISABLED ${IS_DISABLED}
        PASS_REGULAR_EXPRESSION "Queue registration test PASSED"
        FAIL_REGULAR_EXPRESSION
            "${ROCPROFILER_DEFAULT_FAIL_REGEX}|Queue registration test FAILED")
endif()

rocprofiler_add_integration_execute_test(
    rocattach-stale-register-library-test-execute
    COMMAND $<TARGET_FILE:rocattach-parallel-attach-test> $<TARGET_FILE:attachment-test>
            $<TARGET_FILE:rocprofiler-sdk-c-tool-configured> --stale-register-library
    DEPENDS rocattach-parallel-attach-test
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

# Utilize rocattach to verify signals are correctly forwarded to a target application
# during attachment
rocprofiler_add_integration_execute_test(
    rocattach-parallel-attach-test-signal-execute
    COMMAND $<TARGET_FILE:rocattach-parallel-attach-test> $<TARGET_FILE:attachment-test>
            $<TARGET_FILE:rocprofiler-sdk-c-tool-configured> --send-signal
    DEPENDS rocattach-parallel-attach-test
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
    ARGS $<TARGET_FILE:attachment-test> $<TARGET_FILE:rocprofiler-sdk-c-tool-configured>
    TIMEOUT 45
    LABELS "attachment"
    ENVIRONMENT "${rocattach-test-env}"
    DISABLED ${IS_DISABLED}
    PRELOAD "${ROCPROFILER_MEMCHECK_PRELOAD_ENV_VALUE}"
    PASS_REGULAR_EXPRESSION "verified: grandchild pid [0-9]+ loaded the tool library"
    FAIL_REGULAR_EXPRESSION "${ROCPROFILER_DEFAULT_FAIL_REGEX}")

if(TARGET rocprofiler-sdk::rocprofiler-sdk-build-flags)
    add_executable(rocattach-listener-scan-test)
    target_sources(rocattach-listener-scan-test PRIVATE attach_thread_test.cpp)
    target_include_directories(rocattach-listener-scan-test
                               PRIVATE "${CMAKE_CURRENT_LIST_DIR}/../../source")
    target_link_libraries(
        rocattach-listener-scan-test
        PRIVATE rocprofiler-sdk::rocprofiler-sdk-build-flags
                rocprofiler-sdk::rocprofiler-sdk-headers
                rocprofiler-sdk::tests-build-flags)

    rocprofiler_add_integration_execute_test(
        rocattach-listener-scan-test-execute
        TARGET rocattach-listener-scan-test
        TIMEOUT 5
        LABELS "attachment")
endif()

# A fork-only child created after attachment initialization does not inherit the parent's
# listener. Tree attach should warn and skip that child while profiling the root and a
# later listener-capable sibling.
add_executable(rocattach-tree-listenerless-child-test)
target_sources(rocattach-tree-listenerless-child-test
               PRIVATE attach_tree_listenerless_child.cpp)
target_link_libraries(
    rocattach-tree-listenerless-child-test
    PRIVATE rocprofiler-sdk::tests-build-flags
            rocprofiler-sdk::rocprofiler-sdk-rocattach-shared-library)

rocprofiler_add_integration_execute_test(
    rocattach-tree-listenerless-child-test-execute
    TARGET rocattach-tree-listenerless-child-test
    ARGS $<TARGET_FILE:attachment-test> $<TARGET_FILE:rocprofiler-sdk-c-tool-configured>
    TIMEOUT 45
    LABELS "attachment"
    ENVIRONMENT "${rocattach-test-env}"
    DISABLED ${IS_DISABLED}
    PRELOAD "${ROCPROFILER_MEMCHECK_PRELOAD_ENV_VALUE}"
    PASS_REGULAR_EXPRESSION
        "Skipping process [0-9]+ because it has no 'rocp-bg-attach' thread"
    FAIL_REGULAR_EXPRESSION "${ROCPROFILER_DEFAULT_FAIL_REGEX}|Test FAILED")

# A launcher without a listener can serve as the traversal root. Verify that detach finds
# the successfully attached descendant even though the root did not attach.
add_executable(rocattach-tree-listenerless-root-test)
target_sources(rocattach-tree-listenerless-root-test
               PRIVATE test_attach_tree_listenerless_root.cpp)
target_link_libraries(
    rocattach-tree-listenerless-root-test
    PRIVATE rocprofiler-sdk::tests-build-flags
            rocprofiler-sdk::rocprofiler-sdk-rocattach-shared-library)

rocprofiler_add_integration_execute_test(
    rocattach-tree-listenerless-root-test-execute
    TARGET rocattach-tree-listenerless-root-test
    ARGS $<TARGET_FILE:attachment-test> $<TARGET_FILE:rocprofiler-sdk-c-tool-configured>
    TIMEOUT 45
    LABELS "attachment"
    ENVIRONMENT "${rocattach-test-env}"
    DISABLED ${IS_DISABLED}
    PRELOAD "${ROCPROFILER_MEMCHECK_PRELOAD_ENV_VALUE}"
    FAIL_REGULAR_EXPRESSION "Test FAILED")

# setup() inserts a session before ptrace injection completes. Verify a later failure
# removes that session so detach reports no active entry and a retry performs fresh setup.
add_executable(rocattach-setup-failure-rollback-test)
target_sources(rocattach-setup-failure-rollback-test
               PRIVATE test_setup_failure_rollback.cpp)
target_link_libraries(
    rocattach-setup-failure-rollback-test
    PRIVATE rocprofiler-sdk::tests-build-flags
            rocprofiler-sdk::rocprofiler-sdk-rocattach-shared-library)

rocprofiler_add_integration_execute_test(
    rocattach-setup-failure-rollback-test-execute
    TARGET rocattach-setup-failure-rollback-test
    TIMEOUT 15
    LABELS "attachment"
    ENVIRONMENT "${rocattach-test-env}"
    DISABLED ${IS_DISABLED}
    PRELOAD "${ROCPROFILER_MEMCHECK_PRELOAD_ENV_VALUE}"
    FAIL_REGULAR_EXPRESSION "Test FAILED")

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
