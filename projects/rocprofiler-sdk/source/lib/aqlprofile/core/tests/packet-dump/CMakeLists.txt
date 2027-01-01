set(AQLPROFILE_PACKET_GOLDEN_TEST_SOURCES
    packet_golden_tests.cpp packet_golden_spm_tests.cpp packet_golden_att_tests.cpp
    packet_golden_main.cpp packet_golden_utils.cpp packet_golden_json.cpp
    packet_golden_spm_json.cpp packet_golden_att_json.cpp)

find_package(Python3 COMPONENTS Interpreter)
if(Python3_Interpreter_FOUND)
    execute_process(
        COMMAND ${Python3_EXECUTABLE} -c "import yaml"
        RESULT_VARIABLE AQLPROFILE_PACKET_YAML_RESULT
        OUTPUT_QUIET ERROR_QUIET)
endif()
if(NOT Python3_Interpreter_FOUND OR NOT AQLPROFILE_PACKET_YAML_RESULT EQUAL 0)
    message(
        WARNING
            "[aqlprofile-packet-golden-tests] skipped: packet_args.py needs Python 3 with PyYAML"
        )
    return()
endif()

set(AQLPROFILE_PACKET_ARGS_OUTPUT)
foreach(AQLPROFILE_PACKET_KIND pmc spm)
    foreach(AQLPROFILE_PACKET_GFX gfx1201 gfx942)
        execute_process(
            COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_LIST_DIR}/packet_args.py --kind
                    ${AQLPROFILE_PACKET_KIND} --gfx ${AQLPROFILE_PACKET_GFX}
            RESULT_VARIABLE AQLPROFILE_PACKET_ARGS_RESULT
            OUTPUT_VARIABLE AQLPROFILE_PACKET_GFX_ARGS
            ERROR_VARIABLE AQLPROFILE_PACKET_ARGS_LOG
            OUTPUT_STRIP_TRAILING_WHITESPACE ERROR_STRIP_TRAILING_WHITESPACE)
        if(NOT AQLPROFILE_PACKET_ARGS_RESULT EQUAL 0)
            message(
                FATAL_ERROR
                    "Failed to resolve ${AQLPROFILE_PACKET_KIND} ${AQLPROFILE_PACKET_GFX} packet arguments:\n${AQLPROFILE_PACKET_GFX_ARGS}${AQLPROFILE_PACKET_ARGS_LOG}"
                )
        endif()
        if(AQLPROFILE_PACKET_ARGS_LOG)
            message(
                STATUS "[aqlprofile-packet-golden-tests] ${AQLPROFILE_PACKET_ARGS_LOG}")
        endif()
        string(APPEND AQLPROFILE_PACKET_ARGS_OUTPUT " ${AQLPROFILE_PACKET_GFX_ARGS}")
    endforeach()
endforeach()
string(APPEND AQLPROFILE_PACKET_ARGS_OUTPUT " --kind att --gfx gfx1201 --gfx gfx942")
string(STRIP "${AQLPROFILE_PACKET_ARGS_OUTPUT}" AQLPROFILE_PACKET_ARGS_OUTPUT)
separate_arguments(AQLPROFILE_PACKET_ARGS UNIX_COMMAND "${AQLPROFILE_PACKET_ARGS_OUTPUT}")

set_property(
    DIRECTORY
    APPEND
    PROPERTY CMAKE_CONFIGURE_DEPENDS ${CMAKE_CURRENT_LIST_DIR}/packet_args.py
             ${PROJECT_SOURCE_DIR}/source/share/rocprofiler-sdk/config.yaml)

add_executable(aqlprofile-packet-golden-tests)
target_sources(aqlprofile-packet-golden-tests
               PRIVATE ${AQLPROFILE_PACKET_GOLDEN_TEST_SOURCES})

target_link_libraries(
    aqlprofile-packet-golden-tests
    PRIVATE -Wl,--start-group
            rocprofiler-sdk::rocprofiler-sdk-static-library
            rocprofiler-sdk::rocprofiler-sdk-common-library
            rocprofiler-sdk::rocprofiler-sdk-aqlprofile
            -Wl,--end-group
            rocprofiler-sdk::rocprofiler-sdk-amd-comgr
            rocprofiler-sdk::rocprofiler-sdk-drm
            aqlprofile-core-tests-flags
            GTest::gtest
            nlohmann_json::nlohmann_json)

# ThreadSanitizer only accepts mappings inside its own application ranges, none of which
# can hold the fixed allocation addresses these tests reserve.
if(ROCPROFILER_MEMCHECK STREQUAL "ThreadSanitizer")
    set(AQLPROFILE_PACKET_GOLDEN_DISABLED ON)
else()
    set(AQLPROFILE_PACKET_GOLDEN_DISABLED OFF)
endif()

set(AQLPROFILE_PACKET_DUMP_DIR ${CMAKE_RUNTIME_OUTPUT_DIRECTORY}/packet-dumps)

rocprofiler_add_unit_test(
    TARGET aqlprofile-packet-golden-tests
    SOURCES ${AQLPROFILE_PACKET_GOLDEN_TEST_SOURCES}
    TEST_PREFIX "aqlprofile.packet-golden."
    TEST_LIST aqlprofile_packet_golden_TESTS ARGS ${AQLPROFILE_PACKET_ARGS}
    DISABLED ${AQLPROFILE_PACKET_GOLDEN_DISABLED}
    TIMEOUT 30
    LABELS "unittests;aqlprofile"
    DATA "fixtures"
    FAIL_REGULAR_EXPRESSION "${ROCPROFILER_DEFAULT_FAIL_REGEX}")

# rocprofiler_add_unit_test bakes ENVIRONMENT into the installed tests, which run without
# the build tree, so only the build-tree tests get a dump path.
set_property(
    TEST ${aqlprofile_packet_golden_TESTS}
    APPEND
    PROPERTY ENVIRONMENT_MODIFICATION
             "AQLPROFILE_PACKET_DUMP_PATH=set:${AQLPROFILE_PACKET_DUMP_DIR}")

# golden/ only receives formatted dumps from the current run: the build-tree dumps are
# cleared before the dump tests and copied over after the last one finishes.
add_test(NAME unit.aqlprofile.packet-golden.clear_dumps
         COMMAND ${CMAKE_COMMAND} -E rm -rf ${AQLPROFILE_PACKET_DUMP_DIR})
add_test(NAME unit.aqlprofile.packet-golden.format_dumps
         COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/format_dumps.py
                 ${AQLPROFILE_PACKET_DUMP_DIR} ${CMAKE_CURRENT_SOURCE_DIR}/golden)
set_tests_properties(unit.aqlprofile.packet-golden.clear_dumps
                     PROPERTIES FIXTURES_SETUP aqlprofile-packet-golden)
set_tests_properties(unit.aqlprofile.packet-golden.format_dumps
                     PROPERTIES FIXTURES_CLEANUP aqlprofile-packet-golden)
set_tests_properties(${aqlprofile_packet_golden_TESTS}
                     PROPERTIES FIXTURES_REQUIRED aqlprofile-packet-golden)
