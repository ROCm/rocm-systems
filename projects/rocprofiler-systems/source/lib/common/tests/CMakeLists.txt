# Copyright (c) Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

add_library(
    lib-common-tests
    OBJECT
    test_clocks.cpp
    test_delimit.cpp
    test_discover_llvm_libdir.cpp
    test_environment.cpp
    test_join.cpp
    test_path.cpp
    test_pci_bdf.cpp
    test_regex_utility.cpp
    test_remove_env.cpp
    test_result.cpp
    test_spin_mutex.cpp
    test_static_object.cpp
    test_synchronized.cpp
    test_to_bool.cpp
    test_update_env.cpp
    test_string_utility.cpp
)

target_link_libraries(
    lib-common-tests
    PRIVATE rocprofiler-systems-common-library rocprofiler-systems-googletest-library
)
