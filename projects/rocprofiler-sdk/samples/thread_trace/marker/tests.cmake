# SPDX-License-Identifier: MIT
add_executable(marker-trace-stream-test stream_test.cpp)
target_compile_features(marker-trace-stream-test PRIVATE cxx_std_17)
target_link_libraries(marker-trace-stream-test PRIVATE rocprofiler-sdk::rocprofiler-sdk
                                                       nlohmann_json::nlohmann_json Threads::Threads)

set(test_prefix tests.integration.execute.marker-trace)
add_test(NAME ${test_prefix}-stream COMMAND marker-trace-stream-test)
set_tests_properties(${test_prefix}-stream PROPERTIES TIMEOUT 60)
set(marker_tests ${test_prefix}-stream)

if(TARGET markers_app)
    rocprofiler_sdk_get_gfx_architectures(marker_gfx)
    foreach(mode capture multibuffer demo spm)
        set(app markers_demo)
        if(mode STREQUAL "capture" OR mode STREQUAL "multibuffer")
            set(app markers_app)
        endif()
        add_test(
            NAME ${test_prefix}-${mode}
            COMMAND
                "${CMAKE_COMMAND}" "-DMODE=${mode}" "-DAPP=$<TARGET_FILE:${app}>"
                "-DTOOL=$<TARGET_FILE:rocprof-marker-trace>"
                "-DDECODE=$<TARGET_FILE:marker-trace-decode>"
                "-DDECODER_DIR=$<TARGET_FILE_DIR:rocprof-trace-decoder::rocprof-trace-decoder>"
                "-DOUT=${CMAKE_CURRENT_BINARY_DIR}/${mode}-test"
                "-DPRELOAD=$<TARGET_FILE:rocprofiler-sdk::rocprofiler-sdk-shared-library>"
                -P "${CMAKE_CURRENT_SOURCE_DIR}/capture.cmake")
        set_tests_properties(${test_prefix}-${mode} PROPERTIES RUN_SERIAL ON TIMEOUT 300)
        if(NOT "${marker_gfx}" MATCHES "^gfx(94[0-9]|95[0-9]|12[0-9][0-9])"
           OR (mode STREQUAL "spm" AND NOT "${marker_gfx}" MATCHES "^gfx(120[01]|1250)"))
            set_tests_properties(${test_prefix}-${mode} PROPERTIES DISABLED ON)
        endif()
        list(APPEND marker_tests ${test_prefix}-${mode})
    endforeach()
endif()

set_tests_properties(${marker_tests} PROPERTIES LABELS "samples;thread-trace;integration-tests;execution")
if(ROCPROFILER_MEMCHECK_PRELOAD_ENV)
    set_tests_properties(${marker_tests} PROPERTIES ENVIRONMENT "${ROCPROFILER_MEMCHECK_PRELOAD_ENV}")
endif()
