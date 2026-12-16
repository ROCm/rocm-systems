# ########################################################################
# Copyright 2026 Advanced Micro Devices, Inc.
# ########################################################################

# GIN device API point-to-point microbenchmarks. Like the rest of rccl-tests,
# every source and header is hipified into the build tree before compiling.

if(NOT USE_MPI OR NOT ENABLE_DEVICE_API)
    return()
endif()

# The GIN device API requirements these benchmarks fill in are only available
# from NCCL 2.30.7 onwards. An undetermined version is not treated as too old,
# so a missing nccl.h fails at compile time like every other test.
set(DEVICE_API_GIN_MIN_NCCL_VERSION 23007)
set(DEVICE_API_GIN_NCCL_VERSION "")
foreach(INC_DIR ${_rccl_device_inc} ${RCCL_INCLUDE_DIRS})
    foreach(HEADER nccl.h rccl/rccl.h)
        if(NOT DEVICE_API_GIN_NCCL_VERSION AND EXISTS "${INC_DIR}/${HEADER}")
            file(STRINGS "${INC_DIR}/${HEADER}" NCCL_VERSION_LINE
                 REGEX "^#define[ \t]+NCCL_VERSION_CODE[ \t]+[0-9]+")
            string(REGEX MATCH "[0-9]+$" DEVICE_API_GIN_NCCL_VERSION "${NCCL_VERSION_LINE}")
        endif()
    endforeach()
endforeach()

if(DEVICE_API_GIN_NCCL_VERSION AND
   DEVICE_API_GIN_NCCL_VERSION LESS DEVICE_API_GIN_MIN_NCCL_VERSION)
    message(STATUS "Skipping GIN device API performance tests: NCCL version code "
                   "${DEVICE_API_GIN_NCCL_VERSION} is older than ${DEVICE_API_GIN_MIN_NCCL_VERSION}")
    return()
endif()

set(GIN_SOURCE_DIR ${CMAKE_CURRENT_SOURCE_DIR})
set(GIN_HIPIFY_DIR ${CMAKE_CURRENT_BINARY_DIR}/hipify)

# Hipifies SRC into GIN_HIPIFY_DIR, keeping its path relative to this directory
# so that quoted includes of sibling headers resolve to the hipified copies.
function(gin_perf_hipify SRC OUT_VAR)
    file(RELATIVE_PATH REL_PATH ${GIN_SOURCE_DIR} ${SRC})
    string(REGEX REPLACE "\\.cu$" ".cu.cpp" HIP_FILE "${GIN_HIPIFY_DIR}/${REL_PATH}")
    get_filename_component(HIP_FILE_DIR ${HIP_FILE} DIRECTORY)
    add_custom_command(
        OUTPUT ${HIP_FILE}
        COMMAND ${CMAKE_COMMAND} -E make_directory ${HIP_FILE_DIR}
        COMMAND ${hipify-perl_executable} -quiet-warnings ${SRC} -o ${HIP_FILE}
        MAIN_DEPENDENCY ${SRC}
        COMMENT "Hipifying device_api/gin/${REL_PATH} -> ${HIP_FILE}"
    )
    set(${OUT_VAR} ${HIP_FILE} PARENT_SCOPE)
endfunction()

file(GLOB GIN_HEADERS CONFIGURE_DEPENDS ${GIN_SOURCE_DIR}/*/*.h)
set(GIN_HIP_HEADERS "")
foreach(HEADER ${GIN_HEADERS})
    gin_perf_hipify(${HEADER} HIP_HEADER)
    list(APPEND GIN_HIP_HEADERS ${HIP_HEADER})
endforeach()
add_custom_target(gin_perf_hipify_headers DEPENDS ${GIN_HIP_HEADERS})

function(gin_perf_target_setup TARGET_NAME)
    add_dependencies(${TARGET_NAME} gin_perf_hipify_headers)
    # Same RCCL device headers as the rest of the device API build; see src/CMakeLists.txt.
    if(_rccl_device_inc)
        target_include_directories(${TARGET_NAME} BEFORE PRIVATE "${_rccl_device_inc}")
    endif()
    target_include_directories(${TARGET_NAME} PRIVATE ${GIN_HIPIFY_DIR}/utils)
    target_compile_definitions(${TARGET_NAME} PRIVATE NCCL_DEVICE_PERMIT_EXPERIMENTAL_CODE=1)
    target_link_libraries(${TARGET_NAME}
        PRIVATE
        nccl_tests_options
        roc::rccl
        hip::device
        MPI::MPI_CXX
    )
endfunction()

file(GLOB GIN_UTILS_SOURCES CONFIGURE_DEPENDS ${GIN_SOURCE_DIR}/utils/*.cc)
set(GIN_UTILS_HIP_SOURCES "")
foreach(SRC ${GIN_UTILS_SOURCES})
    gin_perf_hipify(${SRC} HIP_SRC)
    list(APPEND GIN_UTILS_HIP_SOURCES ${HIP_SRC})
endforeach()
add_library(ginPerfUtils OBJECT ${GIN_UTILS_HIP_SOURCES})
gin_perf_target_setup(ginPerfUtils)

# Each category archives its operation sources once and links that archive into
# every *_main.cu runner of the category.
function(add_gin_perf_category CATEGORY_DIR)
    set(CATEGORY_PATH ${GIN_SOURCE_DIR}/${CATEGORY_DIR})
    if(NOT EXISTS ${CATEGORY_PATH})
        return()
    endif()

    file(GLOB RUNNER_SOURCES CONFIGURE_DEPENDS ${CATEGORY_PATH}/*_main.cu)
    file(GLOB TEST_SOURCES CONFIGURE_DEPENDS ${CATEGORY_PATH}/*.cu)
    if(RUNNER_SOURCES)
        list(REMOVE_ITEM TEST_SOURCES ${RUNNER_SOURCES})
    endif()
    if(NOT TEST_SOURCES OR NOT RUNNER_SOURCES)
        return()
    endif()

    set(HIP_TEST_SOURCES "")
    foreach(SRC ${TEST_SOURCES})
        gin_perf_hipify(${SRC} HIP_SRC)
        list(APPEND HIP_TEST_SOURCES ${HIP_SRC})
    endforeach()

    set(TESTS_LIB ginPerf${CATEGORY_DIR})
    add_library(${TESTS_LIB} STATIC ${HIP_TEST_SOURCES})
    gin_perf_target_setup(${TESTS_LIB})

    foreach(RUNNER_FILE ${RUNNER_SOURCES})
        get_filename_component(RUNNER_NAME ${RUNNER_FILE} NAME_WE)
        string(REGEX REPLACE "_main$" "" TEST_NAME ${RUNNER_NAME})
        set(TARGET_NAME ${TEST_NAME}_perf)

        gin_perf_hipify(${RUNNER_FILE} HIP_RUNNER)
        add_executable(${TARGET_NAME} ${HIP_RUNNER} $<TARGET_OBJECTS:ginPerfUtils>)
        gin_perf_target_setup(${TARGET_NAME})
        target_link_libraries(${TARGET_NAME} PRIVATE ${TESTS_LIB})
        set_target_properties(${TARGET_NAME} PROPERTIES
            RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/device_api/gin/${CATEGORY_DIR}
            # Same rpath as the other rccl-tests binaries (add_rccl_test in src/CMakeLists.txt).
            INSTALL_RPATH "${CMAKE_INSTALL_PREFIX}/lib;${ROCM_PATH}/lib"
        )
        rocm_install(TARGETS ${TARGET_NAME})
    endforeach()
endfunction()

add_gin_perf_category(latency)
add_gin_perf_category(throughput)
