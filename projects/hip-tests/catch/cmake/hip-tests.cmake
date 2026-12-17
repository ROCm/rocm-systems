# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
#
# SPDX-License-Identifier: MIT

include(Catch)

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

# Registers a ctest that runs one Catch2 test case of TARGET with ENVIRONMENT set, for flags
# that must be in place before HIP init. The test is added to the build tree and to the
# installed package. catch_discover_tests can't express this: the same test case is often
# registered more than once with different values, and its include file name ignores both
# TEST_SUFFIX and PROPERTIES.
function(hip_add_env_test)
  cmake_parse_arguments(PARSE_ARGV 0 ARG "" "NAME;TARGET;TEST_CASE" "ENVIRONMENT")
  add_test(NAME ${ARG_NAME}
    COMMAND ${CMAKE_COMMAND} -E env ${ARG_ENVIRONMENT}
      $<TARGET_FILE:${ARG_TARGET}> "${ARG_TEST_CASE}")
  if(DEFINED HIP_TEST_LABELS)
    set_tests_properties(${ARG_NAME} PROPERTIES LABELS "${HIP_TEST_LABELS}")
  endif()

  # Must not match the "<target>-*_include.cmake" glob in hip_gen_exe_target, or a stale copy
  # would be installed twice. EXE_PATH and LIB_PATH are defined by the header that
  # relative_paths.py prepends at install time.
  set(include_file "${CMAKE_CURRENT_BINARY_DIR}/${ARG_TARGET}_env_include.cmake")
  get_property(include_files GLOBAL PROPERTY G_HIP_ENV_TEST_INCLUDE_FILES)
  if(NOT include_file IN_LIST include_files)
    file(WRITE "${include_file}" [=[
set(_env_test_dl_mods)
foreach(_path IN LISTS LIB_PATH)
  list(PREPEND _env_test_dl_mods "LD_LIBRARY_PATH=path_list_prepend:${_path}")
endforeach()
]=])
    set_property(GLOBAL APPEND PROPERTY G_HIP_ENV_TEST_INCLUDE_FILES "${include_file}")
    set_property(GLOBAL APPEND PROPERTY G_INSTALL_CTEST_INCLUDE_FILES "${include_file}")
  endif()

  set(EXE_NAME "${ARG_TARGET}${CMAKE_EXECUTABLE_SUFFIX}")
  set(LABELS "${HIP_TEST_LABELS}")
  string(CONFIGURE [=[
add_test([==[@ARG_NAME@]==] "${EXE_PATH}/@EXE_NAME@" [==[@ARG_TEST_CASE@]==])
set_tests_properties([==[@ARG_NAME@]==] PROPERTIES
  WORKING_DIRECTORY "${EXE_PATH}"
  ENVIRONMENT [==[@ARG_ENVIRONMENT@]==]
  ENVIRONMENT_MODIFICATION "${_env_test_dl_mods}"
  LABELS [==[@LABELS@]==])
]=] test_commands @ONLY)
  file(APPEND "${include_file}" "${test_commands}")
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
        DISCOVERY_MODE PRE_TEST
        ADD_TAGS_AS_LABELS
        PROPERTIES ${_DISCOVER_PROPERTIES}
      )
    else()
      # Default: exclude [disabled] from enabled set, register separately as DISABLED TRUE.
      catch_discover_tests("${_EXE_NAME}"
        TEST_SPEC "~[disabled]"
        DISCOVERY_MODE PRE_TEST
        ADD_TAGS_AS_LABELS
        PROPERTIES ${_DISCOVER_PROPERTIES}
      )
      catch_discover_tests("${_EXE_NAME}"
        TEST_SPEC "[disabled]"
        TEST_LIST "${_EXE_NAME}_DISABLED_TESTS"
        DISCOVERY_MODE PRE_TEST
        ADD_TAGS_AS_LABELS
        PROPERTIES ${_DISCOVER_PROPERTIES} DISABLED TRUE
      )
    endif()
    file(GLOB CTEST_INC_FILES "${CMAKE_CURRENT_BINARY_DIR}/${_EXE_NAME}-*_include.cmake")
    set_property(GLOBAL APPEND PROPERTY G_INSTALL_CTEST_INCLUDE_FILES ${CTEST_INC_FILES})

    add_dependencies(${_EXE_NAME} hip_tests_config)

    if(NOT _STANDALONE_FLAG EQUAL "1")
      break()
    endif()
  endforeach()
endfunction()
