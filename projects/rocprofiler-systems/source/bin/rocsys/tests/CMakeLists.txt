# Copyright (c) Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

add_library(
    rocsys-tests
    OBJECT
    test_cli_dispatcher.cpp
    test_options.cpp
    test_schema.cpp
    test_option_export.cpp
    test_verb_help.cpp
    test_verb_parse.cpp
    test_profile_schema.cpp
)

target_link_libraries(
    rocsys-tests
    PUBLIC
        rocprofiler-systems::rocprofiler-systems-rocsys-core
        rocprofiler-systems-googletest-library
)
