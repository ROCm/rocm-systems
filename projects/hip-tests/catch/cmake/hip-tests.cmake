# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
#
# SPDX-License-Identifier: MIT

include(Catch)

# Captured here (not inside a function) so it reflects this file's own directory
# regardless of which subdirectory later calls hip_gen_exe_target().
set(_HIPTESTS_CMAKE_DIR "${CMAKE_CURRENT_LIST_DIR}")

#-----------------------------------------------------------------------------
# Host-side code coverage (via llvm-cov)
#
# Pairs with THEROCK_HIP_CODE_COVERAGE in projects/clr/hipamd/src/CMakeLists.txt,
# which instruments libamdhip64 itself. This option gives each discovered test
# case its own LLVM_PROFILE_FILE so ctest runs don't clobber each other's
# .profraw data; merge/report with tools/llvm-coverage.sh afterward.
#-----------------------------------------------------------------------------
option(THEROCK_HIPTESTS_CODE_COVERAGE "Give each test its own LLVM_PROFILE_FILE for llvm-cov coverage (pairs with THEROCK_HIP_CODE_COVERAGE)" OFF)

# Registers a deferred ctest include (resolved at test-discovery time, since
# PRE_TEST-mode test names aren't known at configure time) that assigns each test
# case in test_list_name its own LLVM_PROFILE_FILE.
function(hiptests_wire_coverage test_list_name)
  if(NOT THEROCK_HIPTESTS_CODE_COVERAGE)
    return()
  endif()
  set(coverage_include_file "${CMAKE_CURRENT_BINARY_DIR}/${test_list_name}_coverage_include.cmake")
  set_property(
    DIRECTORY APPEND PROPERTY
    TEST_INCLUDE_FILES
    "${_HIPTESTS_CMAKE_DIR}/HipTestsSetCoverageFile.cmake"
    "${coverage_include_file}"
  )
  file(WRITE "${coverage_include_file}"
    "hiptests_set_coverage_file(\"${test_list_name}\" \"${CMAKE_CURRENT_BINARY_DIR}\")"
  )
endfunction()

###############################################################################
# current staging
# function to be called by all tests
function(hip_add_exe_to_target)
  set(options)
  set(args NAME TEST_TARGET_NAME PLATFORM COMPILE_OPTIONS)
  set(list_args TEST_SRC LINKER_LIBS COMMON_SHARED_SRC PROPERTY)
  cmake_parse_arguments(
    PARSE_ARGV 0
    "" # variable prefix
    "${options}"
    "${args}"
    "${list_args}"
  )
  hip_gen_exe_target(
    NAME ${_NAME}
    TEST_TARGET_NAME ${_TEST_TARGET_NAME}
    TEST_SRC ${_TEST_SRC}
    LINKER_LIBS ${_LINKER_LIBS}
    COMMON_SHARED_SRC ${_COMMON_SHARED_SRC}
    COMPILE_OPTIONS ${_COMPILE_OPTIONS}
    PROPERTY ${_PROPERTY}
    STANDALONE_FLAG 0
  )
  if(STANDALONE_TESTS)
    # Generate per-file targets
    hip_gen_exe_target(
      NAME ${_NAME}
      TEST_TARGET_NAME ${_TEST_TARGET_NAME}
      TEST_SRC ${_TEST_SRC}
      LINKER_LIBS ${_LINKER_LIBS}
      COMMON_SHARED_SRC ${_COMMON_SHARED_SRC}
      COMPILE_OPTIONS ${_COMPILE_OPTIONS}
      PROPERTY ${_PROPERTY}
      STANDALONE_FLAG 1
    )
  endif()

endfunction()

function(hip_gen_exe_target)
  set(options)
  set(args NAME TEST_TARGET_NAME PLATFORM COMPILE_OPTIONS STANDALONE_FLAG)
  set(list_args TEST_SRC LINKER_LIBS COMMON_SHARED_SRC PROPERTY)
  cmake_parse_arguments(
    PARSE_ARGV 0
    "" # variable prefix
    "${options}"
    "${args}"
    "${list_args}"
  )
  foreach(SRC_NAME ${_TEST_SRC})

    if(NOT _STANDALONE_FLAG EQUAL "1")
      set(_EXE_NAME ${_NAME})
      set(SRC_NAME ${_TEST_SRC})
    else()
      # strip extension of src and use exe name as src name
      get_filename_component(_EXE_NAME ${SRC_NAME} NAME_WLE)
      if(TARGET ${_EXE_NAME})
        message(WARNING "Duplicate per-file target name detected: ${_EXE_NAME}. Skipping this target!")
        continue()
      endif()
    endif()

    # Create shared lib of all tests
    set_source_files_properties(${SRC_NAME} PROPERTIES LANGUAGE ${GPGPU_LANGUAGE})
    set_source_files_properties(${COMMON_SHARED_SRC} PROPERTIES LANGUAGE ${GPGPU_LANGUAGE})
    if(NOT RTC_TESTING)
      add_executable(${_EXE_NAME} EXCLUDE_FROM_ALL ${SRC_NAME} ${COMMON_SHARED_SRC} $<TARGET_OBJECTS:Main_Object> $<TARGET_OBJECTS:KERNELS>)
    else ()
      add_executable(${_EXE_NAME} EXCLUDE_FROM_ALL ${SRC_NAME} ${COMMON_SHARED_SRC} $<TARGET_OBJECTS:Main_Object>)
      if(HIP_PLATFORM STREQUAL "amd")
        target_link_libraries(${_EXE_NAME} hiprtc::hiprtc)
      else()
        target_link_libraries(${_EXE_NAME} nvrtc)
      endif()
    endif()
    set_target_properties(${_EXE_NAME} PROPERTIES LINKER_LANGUAGE ${GPGPU_LANGUAGE})

    if (DEFINED _PROPERTY)
      set_property(TARGET ${_EXE_NAME} PROPERTY ${_PROPERTY})
    endif()
    if(UNIX)
      set(_LINKER_LIBS ${_LINKER_LIBS} stdc++fs)
      set(_LINKER_LIBS ${_LINKER_LIBS} -ldl)
      set(_LINKER_LIBS ${_LINKER_LIBS} pthread)
      set(_LINKER_LIBS ${_LINKER_LIBS} rt)
    else()
      # res files are built resource files using rc files.
      # use llvm-rc exe to build the res files
      # Thes are used to populate the properties of the built executables
      if(EXISTS "${PROP_RC}/catchProp.res")
        set(_LINKER_LIBS ${_LINKER_LIBS} "${PROP_RC}/catchProp.res")
      endif()
      #set_property(TARGET ${_EXE_NAME} PROPERTY MSVC_RUNTIME_LIBRARY "MultiThreaded")
    endif()

    if(DEFINED _LINKER_LIBS)
      target_link_libraries(${_EXE_NAME} ${_LINKER_LIBS})
    endif()

    # Add dependency on build_tests to build it on this custom target
    add_dependencies(${_TEST_TARGET_NAME} ${_EXE_NAME})
    # Test deprecated functions too. We would like to stay on the
    # latest API, so define HIP_ABI_IMPL to access deprecated
    # APIs. The cost of this is that we lose access to wrapper
    # functions.
    target_compile_definitions(${_EXE_NAME} PRIVATE HIP_ABI_IMPL)

    if (DEFINED _COMPILE_OPTIONS)
      target_compile_options(${_EXE_NAME} PUBLIC ${_COMPILE_OPTIONS})
    endif()
    target_link_libraries(${_EXE_NAME} Catch2::Catch2 ${GPGPU_LINKER_LIBRARIES})

    foreach(arg IN LISTS _UNPARSED_ARGUMENTS)
      message(WARNING "Unparsed arguments: ${arg}")
    endforeach()
    # add binary to global list of binaries to install
    set_property(GLOBAL APPEND PROPERTY G_INSTALL_EXE_TARGETS ${_EXE_NAME})
    set(_DISCOVER_PROPERTIES "")
    if (DEFINED HIP_TEST_LABELS)
      list(APPEND _DISCOVER_PROPERTIES LABELS "${HIP_TEST_LABELS}")
    endif()
    if(HIP_TESTS_RUN_DISABLED)
      # ON: register all tests (including [disabled]-tagged ones) as enabled in ctest.
      # Binary tags are unchanged; ctest just does not set DISABLED TRUE for them.
      catch_discover_tests("${_EXE_NAME}"
        TEST_LIST "${_EXE_NAME}_TESTS"
        DISCOVERY_MODE PRE_TEST
        ADD_TAGS_AS_LABELS
        PROPERTIES ${_DISCOVER_PROPERTIES}
      )
      hiptests_wire_coverage("${_EXE_NAME}_TESTS")
    else()
      # Default: exclude [disabled] from enabled set, register separately as DISABLED TRUE.
      catch_discover_tests("${_EXE_NAME}"
        TEST_SPEC "~[disabled]"
        TEST_LIST "${_EXE_NAME}_TESTS"
        DISCOVERY_MODE PRE_TEST
        ADD_TAGS_AS_LABELS
        PROPERTIES ${_DISCOVER_PROPERTIES}
      )
      hiptests_wire_coverage("${_EXE_NAME}_TESTS")
      catch_discover_tests("${_EXE_NAME}"
        TEST_SPEC "[disabled]"
        TEST_LIST "${_EXE_NAME}_DISABLED_TESTS"
        DISCOVERY_MODE PRE_TEST
        ADD_TAGS_AS_LABELS
        PROPERTIES ${_DISCOVER_PROPERTIES} DISABLED TRUE
      )
      hiptests_wire_coverage("${_EXE_NAME}_DISABLED_TESTS")
    endif()
    file(GLOB CTEST_INC_FILES "${CMAKE_CURRENT_BINARY_DIR}/${_EXE_NAME}-*_include.cmake")
    set_property(GLOBAL APPEND PROPERTY G_INSTALL_CTEST_INCLUDE_FILES ${CTEST_INC_FILES})

    add_dependencies(${_EXE_NAME} hip_tests_config)

    if(NOT _STANDALONE_FLAG EQUAL "1")
      break()
    endif()
  endforeach()
endfunction()
