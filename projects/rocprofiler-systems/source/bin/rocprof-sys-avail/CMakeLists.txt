# Copyright (c) Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

# ------------------------------------------------------------------------------#
#
# rocprofiler-systems-avail target
#
# ------------------------------------------------------------------------------#

add_executable(rocprofiler-systems-avail)

target_sources(
    rocprofiler-systems-avail
    PRIVATE
        ${CMAKE_CURRENT_LIST_DIR}/avail.cpp
        ${CMAKE_CURRENT_LIST_DIR}/avail.hpp
        ${CMAKE_CURRENT_LIST_DIR}/common.cpp
        ${CMAKE_CURRENT_LIST_DIR}/common.hpp
        ${CMAKE_CURRENT_LIST_DIR}/component_categories.hpp
        ${CMAKE_CURRENT_LIST_DIR}/cpu_hw_counter_rows.cpp
        ${CMAKE_CURRENT_LIST_DIR}/cpu_hw_counter_rows.hpp
        ${CMAKE_CURRENT_LIST_DIR}/defines.hpp
        ${CMAKE_CURRENT_LIST_DIR}/enumerated_list.hpp
        ${CMAKE_CURRENT_LIST_DIR}/generate_config.cpp
        ${CMAKE_CURRENT_LIST_DIR}/generate_config.hpp
        ${CMAKE_CURRENT_LIST_DIR}/get_availability.hpp
        ${CMAKE_CURRENT_LIST_DIR}/get_categories.hpp
        ${CMAKE_CURRENT_LIST_DIR}/hw_counter_query.cpp
        ${CMAKE_CURRENT_LIST_DIR}/hw_counter_query.hpp
        ${CMAKE_CURRENT_LIST_DIR}/info_type.cpp
        ${CMAKE_CURRENT_LIST_DIR}/info_type.hpp
)

target_include_directories(rocprofiler-systems-avail PRIVATE ${CMAKE_CURRENT_LIST_DIR})
target_link_libraries(
    rocprofiler-systems-avail
    PRIVATE
        rocprofiler-systems::rocprofiler-systems-compile-definitions
        rocprofiler-systems::rocprofiler-systems-interface-library
        rocprofiler-systems::rocprofiler-systems-core
        rocprofiler-systems::rocprofiler-systems-cpu-hw-counter-service
        rocprofiler-systems::rocprofiler-systems-bin-common
        rocprofiler-systems::rocprofiler-systems-json
        rocprofiler-systems::rocprofiler-systems-posix-backend
)
set_target_properties(
    rocprofiler-systems-avail
    PROPERTIES
        BUILD_RPATH "\$ORIGIN:\$ORIGIN/../${CMAKE_INSTALL_LIBDIR}"
        INSTALL_RPATH "${ROCPROFSYS_EXE_INSTALL_RPATH}"
        OUTPUT_NAME ${BINARY_NAME_PREFIX}-avail
)

rocprofiler_systems_strip_target(rocprofiler-systems-avail)

install(TARGETS rocprofiler-systems-avail DESTINATION ${CMAKE_INSTALL_BINDIR} OPTIONAL)

if(ROCPROFSYS_BUILD_TESTING)
    add_subdirectory(tests)
endif()
