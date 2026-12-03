#
# rocprofv3 tool test
#
cmake_minimum_required(VERSION 3.24 FATAL_ERROR)

project(
    rocprofiler-sdk-tests-rocprofv3-hsa-queue-tracing
    LANGUAGES CXX
    VERSION 0.0.0)

string(REPLACE "LD_PRELOAD=" "--preload;" PRELOAD_ARGS
               "${ROCPROFILER_MEMCHECK_PRELOAD_ENV}")

find_package(rocprofiler-sdk REQUIRED)

# hsa multiqueue dependency test
rocprofiler_add_integration_execute_test(
    rocprofv3-test-hsa-multiqueue
    COMMAND
        $<TARGET_FILE:rocprofiler-sdk::rocprofv3> --hsa-trace --kernel-trace -d
        ${CMAKE_CURRENT_BINARY_DIR}/%argt%-trace -o out --output-format json csv pftrace
        ${PRELOAD_ARGS} -- $<TARGET_FILE:multiqueue_testapp>
    DEPENDS multiqueue_testapp
    TIMEOUT 45
    LABELS "integration-tests"
    FIXTURES_SETUP rocprofv3-test-hsa-multiqueue
    FAIL_REGULAR_EXPRESSION "HSA_API|HIP_API")

rocprofiler_add_integration_validate_test(
    rocprofv3-test-hsa-multiqueue
    TEST_PATHS validate.py
    COPY conftest.py
    CONFIG pytest.ini
    ARGS --hsa-trace-input
         ${CMAKE_CURRENT_BINARY_DIR}/multiqueue_testapp-trace/out_hsa_api_trace.csv
         --kernel-trace-input
         ${CMAKE_CURRENT_BINARY_DIR}/multiqueue_testapp-trace/out_kernel_trace.csv
         --json-input
         ${CMAKE_CURRENT_BINARY_DIR}/multiqueue_testapp-trace/out_results.json
         --pftrace-input
         ${CMAKE_CURRENT_BINARY_DIR}/multiqueue_testapp-trace/out_results.pftrace
    TIMEOUT 45
    LABELS "integration-tests"
    FIXTURES_REQUIRED rocprofv3-test-hsa-multiqueue)

# The descriptor API is unavailable on older ROCr builds.
find_package(hsa-runtime64 REQUIRED CONFIG)
include(CheckCXXSymbolExists)
include(CMakePushCheckState)
cmake_push_check_state(RESET)
set(CMAKE_REQUIRED_LIBRARIES hsa-runtime64::hsa-runtime64)
check_cxx_symbol_exists(hsa_amd_queue_create "hsa/hsa_ext_amd.h" HAS_AMD_QUEUE_CREATE)
cmake_pop_check_state()

if(HAS_AMD_QUEUE_CREATE AND CMAKE_SYSTEM_NAME STREQUAL "Linux")
    find_package(rocprofiler-register REQUIRED CONFIG)
    add_executable(mask-intersection mask_intersection.cpp)
    target_link_libraries(mask-intersection PRIVATE hsa-runtime64::hsa-runtime64)

    add_executable(replacement-cleanup replacement_cleanup.cpp)
    set_target_properties(replacement-cleanup PROPERTIES ENABLE_EXPORTS ON)
    target_compile_definitions(replacement-cleanup PRIVATE AMD_INTERNAL_BUILD)
    target_link_libraries(
        replacement-cleanup PRIVATE hsa-runtime64::hsa-runtime64
                                    rocprofiler-register::rocprofiler-register-headers
                                    ${CMAKE_DL_LIBS})

    rocprofiler_add_integration_execute_test(
        hsa-mask-intersection-native
        COMMAND $<TARGET_FILE:mask-intersection>
        ENVIRONMENT "HSA_CU_MASK=0:0-1" "ROCR_VISIBLE_DEVICES=0"
        DEPENDS mask-intersection
        LABELS "integration-tests")

    foreach(app mask-intersection replacement-cleanup)
        set(mask_env "")
        if(app STREQUAL "mask-intersection")
            set(mask_env "HSA_CU_MASK=0:0-1")
        endif()
        rocprofiler_add_integration_execute_test(
            rocprofv3-test-${app}
            COMMAND
                $<TARGET_FILE:rocprofiler-sdk::rocprofv3> --sys-trace -d
                ${CMAKE_CURRENT_BINARY_DIR}/${app}-trace --output-format csv ${PRELOAD_ARGS}
                -- $<TARGET_FILE:${app}>
            ENVIRONMENT "ROCR_VISIBLE_DEVICES=0" ${mask_env}
            DEPENDS ${app}
            LABELS "integration-tests")
    endforeach()
endif()
