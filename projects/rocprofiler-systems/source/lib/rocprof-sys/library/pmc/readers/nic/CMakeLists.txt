# Copyright (c) Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

# Add tests subdirectory
if(ROCPROFSYS_BUILD_TESTING)
    add_subdirectory(tests)
endif()

# PMC NIC Reader Sources
set(pmc_nic_sources
    ${CMAKE_CURRENT_LIST_DIR}/types.hpp
    ${CMAKE_CURRENT_LIST_DIR}/counter_selection.hpp
    ${CMAKE_CURRENT_LIST_DIR}/device.hpp
    ${CMAKE_CURRENT_LIST_DIR}/nic_traits.hpp
)

# Add to parent variable (will be used by readers CMakeLists.txt)
set(pmc_nic_sources ${pmc_nic_sources} PARENT_SCOPE)
