#
# Host function id assignment test
#
cmake_minimum_required(VERSION 3.24 FATAL_ERROR)

project(rocprofiler-sdk-tests-code-object-host-symbols LANGUAGES CXX HIP)

find_package(rocprofiler-sdk REQUIRED)

# Build the client tool library
add_library(code-object-host-symbols-client SHARED)
target_sources(code-object-host-symbols-client PRIVATE client.cpp)
target_link_libraries(code-object-host-symbols-client
                      PRIVATE rocprofiler-sdk::rocprofiler-sdk)

# Register the test with CTest. The helper supplies the sanitizer preload, the
# integration-tests label and LD_LIBRARY_PATH.
rocprofiler_add_integration_execute_test(
    test-code-object-host-symbols
    COMMAND $<TARGET_FILE:vector-ops>
    DEPENDS code-object-host-symbols-client
    TIMEOUT 120
    PRELOAD "$<TARGET_FILE:code-object-host-symbols-client>"
    PASS_REGULAR_EXPRESSION
        "Test PASSED: Successfully verified host function id assignment!"
    FAIL_REGULAR_EXPRESSION
        "${ROCPROFILER_DEFAULT_FAIL_REGEX}|SEGFAULT|Failed to \.*|Context is not valid|ERROR: \.*"
    )

# Same checks with HIP compiler API tracing enabled. The tracing wrappers on the HIP
# compiler dispatch table must chain into the code object wrappers that collect the host
# symbols rather than bypassing them.
add_library(code-object-host-symbols-hip-compiler-client SHARED)
target_sources(code-object-host-symbols-hip-compiler-client PRIVATE client.cpp)
target_compile_definitions(code-object-host-symbols-hip-compiler-client
                           PRIVATE CODE_OBJECT_HOST_SYMBOLS_TRACE_HIP_COMPILER_API=1)
target_link_libraries(code-object-host-symbols-hip-compiler-client
                      PRIVATE rocprofiler-sdk::rocprofiler-sdk)

rocprofiler_add_integration_execute_test(
    test-code-object-host-symbols-hip-compiler-trace
    COMMAND $<TARGET_FILE:vector-ops>
    DEPENDS code-object-host-symbols-hip-compiler-client
    TIMEOUT 120
    PRELOAD "$<TARGET_FILE:code-object-host-symbols-hip-compiler-client>"
    PASS_REGULAR_EXPRESSION
        "Test PASSED: Successfully verified host function id assignment!"
    FAIL_REGULAR_EXPRESSION
        "${ROCPROFILER_DEFAULT_FAIL_REGEX}|SEGFAULT|Failed to \.*|Context is not valid|ERROR: \.*"
    )

# Register the host function only when the replay test dlopens this module.
add_library(code-object-late-kernel MODULE late-kernel.hip)
add_dependencies(code-object-context-replay code-object-late-kernel)

rocprofiler_add_integration_execute_test(
    code-object-late-host-registration
    TARGET code-object-context-replay
    ARGS $<TARGET_FILE:code-object-late-kernel> ${GPU_TARGETS}
    WORKING_DIRECTORY ${ROCPROFILER_SDK_TESTS_BINARY_DIR}/bin/hsa-code-object
    ENVIRONMENT "ROCPROFILER_LIBRARY_CTOR=0" "HIP_ENABLE_DEFERRED_LOADING=1"
    SKIP_REGULAR_EXPRESSION "SKIP: no GPU matching the built HSA fixtures")
