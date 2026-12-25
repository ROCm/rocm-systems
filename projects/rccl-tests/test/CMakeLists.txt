# Copyright (c) 2026 Advanced Micro Devices, Inc.

# CPU-only host unit tests for rccl-tests helpers (no GPU/MPI).
# Parent CMakeLists.txt skips this directory in TheRock super-project builds.
if(DEFINED THEROCK_STAGE_INSTALL_ROOT)
  message(STATUS "rccl-tests: host unit tests unavailable in TheRock build")
  return()
endif()

if(NOT BUILD_RCCL_TESTS_HOST_UNIT_TESTS)
  return()
endif()

find_package(GTest QUIET)
if(GTest_FOUND)
  set(_RCCL_TESTS_GTEST_LIB GTest::gtest)
  set(_RCCL_TESTS_GTEST_MAIN GTest::gtest_main)
else()
  include(FetchContent)
  message(STATUS "rccl-tests: downloading GTest via FetchContent")
  FetchContent_Declare(googletest
    GIT_REPOSITORY https://github.com/google/googletest.git
    GIT_TAG        v1.14.0
    GIT_SHALLOW    TRUE
  )
  FetchContent_MakeAvailable(googletest)
  set(_RCCL_TESTS_GTEST_LIB gtest)
  set(_RCCL_TESTS_GTEST_MAIN gtest_main)
endif()

add_executable(rccl-tests-GinSdmaDevtimeHostUnit gin_sdma_devtime_host_test.cpp)
target_include_directories(rccl-tests-GinSdmaDevtimeHostUnit PRIVATE
  ${CMAKE_CURRENT_SOURCE_DIR}/../src)
target_link_libraries(rccl-tests-GinSdmaDevtimeHostUnit PRIVATE
  ${_RCCL_TESTS_GTEST_LIB} ${_RCCL_TESTS_GTEST_MAIN})
set_target_properties(rccl-tests-GinSdmaDevtimeHostUnit PROPERTIES
  RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/test")
add_test(NAME rccl-tests-GinSdmaDevtimeHostUnit
         COMMAND rccl-tests-GinSdmaDevtimeHostUnit)
set_tests_properties(rccl-tests-GinSdmaDevtimeHostUnit PROPERTIES LABELS "unit")

add_executable(rccl-tests-AllToAllHierHostUnit alltoall_hier_host_test.cpp)
target_include_directories(rccl-tests-AllToAllHierHostUnit PRIVATE
  ${CMAKE_CURRENT_SOURCE_DIR}/../src)
target_compile_definitions(rccl-tests-AllToAllHierHostUnit PRIVATE ALLTOALL_HIER_HOST_ONLY)
target_link_libraries(rccl-tests-AllToAllHierHostUnit PRIVATE
  ${_RCCL_TESTS_GTEST_LIB} ${_RCCL_TESTS_GTEST_MAIN})
set_target_properties(rccl-tests-AllToAllHierHostUnit PROPERTIES
  RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/test")
add_test(NAME rccl-tests-AllToAllHierHostUnit
         COMMAND rccl-tests-AllToAllHierHostUnit)
set_tests_properties(rccl-tests-AllToAllHierHostUnit PROPERTIES LABELS "unit")

add_executable(rccl-tests-AllToAllLsaLaneHostUnit alltoall_lsa_lane_host_test.cpp)
target_include_directories(rccl-tests-AllToAllLsaLaneHostUnit PRIVATE
  ${CMAKE_CURRENT_SOURCE_DIR}/../src)
target_compile_definitions(rccl-tests-AllToAllLsaLaneHostUnit PRIVATE ALLTOALL_LSA_LANE_HOST_ONLY)
target_link_libraries(rccl-tests-AllToAllLsaLaneHostUnit PRIVATE
  ${_RCCL_TESTS_GTEST_LIB} ${_RCCL_TESTS_GTEST_MAIN})
set_target_properties(rccl-tests-AllToAllLsaLaneHostUnit PROPERTIES
  RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/test")
add_test(NAME rccl-tests-AllToAllLsaLaneHostUnit
         COMMAND rccl-tests-AllToAllLsaLaneHostUnit)
set_tests_properties(rccl-tests-AllToAllLsaLaneHostUnit PROPERTIES LABELS "unit")

add_executable(rccl-tests-CollectorHostUnit collector_host_test.cpp)
target_include_directories(rccl-tests-CollectorHostUnit PRIVATE
  ${CMAKE_CURRENT_SOURCE_DIR}/../src)
target_link_libraries(rccl-tests-CollectorHostUnit PRIVATE
  ${_RCCL_TESTS_GTEST_LIB} ${_RCCL_TESTS_GTEST_MAIN})
set_target_properties(rccl-tests-CollectorHostUnit PROPERTIES
  RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/test")
add_test(NAME rccl-tests-CollectorHostUnit
         COMMAND rccl-tests-CollectorHostUnit)
set_tests_properties(rccl-tests-CollectorHostUnit PROPERTIES LABELS "unit")

foreach(coverage_mode IN ITEMS Available Missing)
  set(coverage_target rccl-tests-Coverage${coverage_mode}HostUnit)
  add_executable(${coverage_target} coverage_host_test.cpp)
  target_include_directories(${coverage_target} PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/../src)
  target_link_libraries(${coverage_target} PRIVATE
    ${_RCCL_TESTS_GTEST_LIB} ${_RCCL_TESTS_GTEST_MAIN} ${CMAKE_DL_LIBS})
  if(coverage_mode STREQUAL "Available")
    target_compile_definitions(${coverage_target} PRIVATE RCCL_TEST_EXPORT_COVERAGE)
    set_target_properties(${coverage_target} PROPERTIES ENABLE_EXPORTS ON)
  endif()
  set_target_properties(${coverage_target} PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/test")
  add_test(NAME ${coverage_target} COMMAND ${coverage_target})
  set_tests_properties(${coverage_target} PROPERTIES LABELS "unit")
endforeach()

add_executable(rccl-tests-TimingDiagHostUnit timing_diag_host_test.cpp)
target_include_directories(rccl-tests-TimingDiagHostUnit PRIVATE
  ${CMAKE_CURRENT_SOURCE_DIR}/../src)
target_link_libraries(rccl-tests-TimingDiagHostUnit PRIVATE
  ${_RCCL_TESTS_GTEST_LIB} ${_RCCL_TESTS_GTEST_MAIN})
set_target_properties(rccl-tests-TimingDiagHostUnit PROPERTIES
  RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/test")
add_test(NAME rccl-tests-TimingDiagHostUnit
         COMMAND rccl-tests-TimingDiagHostUnit)
set_tests_properties(rccl-tests-TimingDiagHostUnit PROPERTIES LABELS "unit")
