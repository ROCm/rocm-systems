# ########################################################################
# Copyright 2022-2026 Advanced Micro Devices, Inc.
# ########################################################################

function(add_rccl_test TEST)
    set(TEST_SOURCE "${TEST}.cu")
    set_property(SOURCE ${TEST_SOURCE} PROPERTY LANGUAGE CXX)

    # Check that file exists
    if (NOT EXISTS ${SOURCE_DIR}/${TEST_SOURCE})
        message(FATAL_ERROR "Unable to find file listed in CMakeLists.txt: ${SOURCE_DIR}/${TEST_SOURCE}")
    endif()

    # Establish hipified copy of the source file
    set(HIP_FILE "${HIPIFY_DIR}/${TEST_SOURCE}")
    get_filename_component(HIP_FILE_DIR ${HIP_FILE} DIRECTORY)

    # Convert .cu files to .cpp so that they get processed properly
    string(REPLACE "\.cu" "\.cu.cpp" HIP_FILE ${HIP_FILE})

    # Create a custom command to create hipified source code
    add_custom_command(
        OUTPUT ${HIP_FILE}
        COMMAND mkdir -p ${HIP_FILE_DIR} && $ ${hipify-perl_executable} -quiet-warnings ${SOURCE_DIR}/${TEST_SOURCE} -o ${HIP_FILE}
        MAIN_DEPENDENCY ${TEST_SOURCE}
        COMMENT "Hipifying ${TEST_SOURCE} -> ${HIP_FILE}"
    )

    set(TEST_TARGET "${TEST}_perf")
    add_executable(${TEST_TARGET} ${HIP_FILE})
    target_link_libraries(
        ${TEST_TARGET}
        PRIVATE
            rccl_common
    )
    set_target_properties(
        ${TEST_TARGET}
        PROPERTIES
            RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}"
            # LINKER_LANGUAGE CXX
    )
    add_relative_test(${TEST} ${TEST_TARGET})
    rocm_install(TARGETS ${TEST_TARGET})
    # TODO: copy/install DLLs on Windows
    set_target_properties(
        ${TEST_TARGET} PROPERTIES
        INSTALL_RPATH "${CMAKE_INSTALL_PREFIX}/lib;${ROCM_PATH}/lib"
    )
endfunction()

function(add_relative_test test_name test_target)
    get_target_property(EXE_PATH ${test_target} RUNTIME_OUTPUT_DIRECTORY)
    if(EXE_PATH STREQUAL "EXE_PATH-NOTFOUND")
        set(EXE_PATH ".")
    endif()
    get_filename_component(EXE_PATH "${EXE_PATH}" ABSOLUTE BASE_DIR "${CMAKE_CURRENT_BINARY_DIR}")
    get_target_property(EXE_NAME ${test_target} RUNTIME_OUTPUT_NAME)
    if(EXE_NAME STREQUAL "EXE_NAME-NOTFOUND")
        get_target_property(EXE_NAME ${test_target} OUTPUT_NAME)
        if(EXE_NAME STREQUAL "EXE_NAME-NOTFOUND")
            set(EXE_NAME "${test_target}")
        endif()
    endif()
    file(RELATIVE_PATH rel_path "${CMAKE_CURRENT_BINARY_DIR}" "${EXE_PATH}/${EXE_NAME}")
    add_test(NAME "${test_name}" COMMAND "./${rel_path}")
endfunction()

# Collect list of common source files
#==================================================================================================
set(COMMON_FILES
  git_version.h
  collector.h
  collector.cu
  alltoall_hier_policy.h
  alltoall_lsa_lane.h
  alltoall_lsa_lane_policy.h
  common.h
  common.cu
  gin_sdma_allgather_policy.h
  gin_sdma_allgather_reqs.h
  gin_sdma_broadcast_policy.h
  gin_sdma_devtime.h
  gin_sdma_devtime_host.h
  gin_resource_sharing.h
  nccl1_compat.h
  rccl_compat.h
  rccl_float8.h
  rccl_vector_types.h
  multimem_ops.h
  timer.h
  timer.cc
  util.h
  util.cu
)

# Hipify common files (copy of source generated into hipify directory)
#==================================================================================================
find_program(hipify-perl_executable hipify-perl)
set(HIPIFY_DIR "${CMAKE_CURRENT_BINARY_DIR}/hipify")
set(SOURCE_DIR "${CMAKE_SOURCE_DIR}/src")

## Loop over each common file to hipify
foreach(COMMON_FILE ${COMMON_FILES})
  # Check that file exists
  if (NOT EXISTS ${SOURCE_DIR}/${COMMON_FILE})
    message(FATAL_ERROR "Unable to find file listed in CMakeLists.txt: ${SOURCE_DIR}/${COMMON_FILE}")
  endif()

  # Establish hipified copy of the common file
  get_filename_component(HIP_FILE_NAME ${HIPIFY_DIR}/${COMMON_FILE} NAME)
  set(HIP_FILE "${HIPIFY_DIR}/${HIP_FILE_NAME}")

  # Convert .cu files to .cpp so that they get processed properly
  string(REPLACE "\.cu" "\.cu.cpp" HIP_FILE ${HIP_FILE})
  list(APPEND HIP_COMMON_SOURCES ${HIP_FILE})

  # Create a custom command to create hipified source code
  add_custom_command(
    OUTPUT ${HIP_FILE}
    COMMAND mkdir -p ${HIPIFY_DIR} && $ ${hipify-perl_executable} -quiet-warnings ${SOURCE_DIR}/${COMMON_FILE} -o ${HIP_FILE}
    MAIN_DEPENDENCY ${COMMON_FILE}
    COMMENT "Hipifying ${COMMON_FILE} -> ${HIP_FILE}"
  )
endforeach()

# Create an initial git_version.cpp file (that will be updated with latest git version)
#==================================================================================================
file(WRITE ${CMAKE_CURRENT_BINARY_DIR}/git_version.cpp "")
list(APPEND HIP_COMMON_SOURCES ${CMAKE_CURRENT_BINARY_DIR}/git_version.cpp)

#Create a custom target that updates git_version.cpp and executes whenever rccl is built
add_custom_target(git_version_check
  COMMENT "Updating git_version.cpp if necessary"
  COMMAND ${CMAKE_COMMAND} -P ${CMAKE_CURRENT_SOURCE_DIR}/cmake/git_version.cmake
  VERBATIM
)

# Compile common object library
#==================================================================================================
add_custom_target(hipify DEPENDS ${HIP_COMMON_SOURCES})
add_library(rccl_common OBJECT ${HIP_COMMON_SOURCES})
add_dependencies(rccl_common hipify git_version_check)
target_link_libraries(rccl_common roc::rccl hip::device Threads::Threads dl nccl_test_os nccl_tests_options verifiable)
# dlsym(RTLD_DEFAULT) cannot see symbols of a statically linked RCCL.
get_target_property(RCCL_LIBRARY_TYPE roc::rccl TYPE)
if(RCCL_LIBRARY_TYPE STREQUAL "STATIC_LIBRARY")
  target_compile_definitions(rccl_common PRIVATE RCCL_TESTS_STATIC_RCCL)
endif()
if(USE_MPI)
  target_link_libraries(rccl_common MPI::MPI_CXX)
endif()

# Compile tests
#==================================================================================================
add_rccl_test(all_gather)
add_rccl_test(all_reduce)
add_rccl_test(alltoall)
add_rccl_test(alltoallv)
add_rccl_test(broadcast)
add_rccl_test(gather)
add_rccl_test(hypercube)
add_rccl_test(reduce_scatter)
add_rccl_test(reduce)
add_rccl_test(scatter)
add_rccl_test(sendrecv)

# The 11 binaries test_rccl.py launched with no arguments. Defaults are
# 1 GPU, one 32 MiB buffer, ncclFloat, ncclSum. They are not gtest cases, so
# the same command is labeled both standard and comprehensive.
set(_rccl_perf_tests
  all_gather
  all_reduce
  alltoall
  alltoallv
  broadcast
  gather
  hypercube
  reduce_scatter
  reduce
  scatter
  sendrecv
)
set(_rccl_perf_labels "rccl;standard;comprehensive")
foreach(_perf IN LISTS _rccl_perf_tests)
  set_tests_properties(${_perf} PROPERTIES LABELS "${_rccl_perf_labels}")
endforeach()

include(GNUInstallDirs)
set(_rccl_perf_ctest "${CMAKE_CURRENT_BINARY_DIR}/rccl_perf_tests.cmake")
file(WRITE "${_rccl_perf_ctest}"
  "# Installed next to rccl's CTestTestfile.cmake. Commands are relative to bin/rccl.\n")
foreach(_perf IN LISTS _rccl_perf_tests)
  file(APPEND "${_rccl_perf_ctest}"
    "add_test(NAME rccl-perf-${_perf} COMMAND ../${_perf}_perf)\n"
    "set_tests_properties(rccl-perf-${_perf} PROPERTIES LABELS \"${_rccl_perf_labels}\")\n")
endforeach()
install(
  FILES "${_rccl_perf_ctest}"
  DESTINATION "${CMAKE_INSTALL_BINDIR}/rccl"
  COMPONENT tests
)

add_rccl_test(all_reduce_bias)

if (ENABLE_DEVICE_API)
    set(_rccl_device_inc "")
    get_filename_component(_rccl_pkg_prefix "${RCCL_DIR}/../../.." ABSOLUTE)
    if (DEFINED ENV{RCCL_INSTALL_PREFIX})
        set(_rccl_device_inc "$ENV{RCCL_INSTALL_PREFIX}/include")
    elseif (RCCL_DIR AND EXISTS "${_rccl_pkg_prefix}/include/nccl.h")
        # Prefer the RCCL that find_package() resolved. ROCM_PATH is prepended
        # to CMAKE_PREFIX_PATH, so scanning that list first would pick ROCm's
        # own (possibly older) nccl_device headers.
        set(_rccl_device_inc "${_rccl_pkg_prefix}/include")
    else()
        foreach(_rccl_prefix IN LISTS CMAKE_PREFIX_PATH)
            if (EXISTS "${_rccl_prefix}/include/nccl.h")
                set(_rccl_device_inc "${_rccl_prefix}/include")
                break()
            endif()
        endforeach()
    endif()
    # rccl_common and every *_perf test read ncclDevComm and the nccl_device
    # headers, and all of them must see the layout librccl was built with. Keep
    # the install prefix ahead of hip::device's /opt/rocm. Do not add
    # ${RCCL_SOURCE_DIR}/src/include: it shadows rccl-tests os.h.
    if (_rccl_device_inc)
        get_property(_rccl_dir_targets DIRECTORY PROPERTY BUILDSYSTEM_TARGETS)
        list(FILTER _rccl_dir_targets INCLUDE REGEX "_perf$")
        foreach(_rccl_dev_tgt rccl_common ${_rccl_dir_targets})
            target_include_directories(${_rccl_dev_tgt} BEFORE PRIVATE "${_rccl_device_inc}")
        endforeach()
    endif()
endif()

if (ENABLE_ROCSHMEM_GIN AND RCCL_SOURCE_DIR)
    add_executable(gin_rocshmem_gda_factory_test ${CMAKE_CURRENT_SOURCE_DIR}/gin_rocshmem_gda_factory_test.cu)
    set_source_files_properties(${CMAKE_CURRENT_SOURCE_DIR}/gin_rocshmem_gda_factory_test.cu PROPERTIES LANGUAGE CXX)
    target_include_directories(gin_rocshmem_gda_factory_test PRIVATE
        ${ROCM_PATH}/include
        ${RCCL_SOURCE_DIR}/src/include
    )
    target_compile_options(gin_rocshmem_gda_factory_test PRIVATE -xhip)
    target_link_libraries(gin_rocshmem_gda_factory_test PRIVATE
        roc::rccl
        $<TARGET_NAME_IF_EXISTS:MPI::MPI_CXX>)
    set_target_properties(gin_rocshmem_gda_factory_test PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")
endif()
