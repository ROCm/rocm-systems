# Copyright (c) Advanced Micro Devices, Inc. All rights reserved.
#
# SPDX-License-Identifier: MIT

# ctest reads this file, through the TEST_INCLUDE_FILES directory property,
# after gtest_discover_tests() has added the tests it discovered.

include_guard(GLOBAL)

# Sets ENVIRONMENT_MODIFICATION on each test in the list named test_list_name.
# Every test gets the entries in environment. If coverage_directory isn't
# empty, each test also writes its own LLVM profile there.
function(hipfile_set_test_environment test_list_name environment coverage_directory)
    set(test_counter 0)
    set(test_list "${${test_list_name}}")
    foreach(test IN LISTS test_list)
        set(test_environment "${environment}")
        if(NOT coverage_directory STREQUAL "")
            list(APPEND test_environment
                "LLVM_PROFILE_FILE=set:${coverage_directory}/${test_list_name}.${test_counter}.profraw")
        endif()
        set_tests_properties(
            ${test}
            PROPERTIES ENVIRONMENT_MODIFICATION "${test_environment}")
        math(EXPR test_counter "${test_counter}+1")
    endforeach()
endfunction()
