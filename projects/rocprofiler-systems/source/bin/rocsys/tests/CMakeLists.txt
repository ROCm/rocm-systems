# Copyright (c) Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

add_library(rocsys-tests OBJECT test_cli_dispatcher.cpp test_options.cpp test_schema.cpp)

target_link_libraries(
    rocsys-tests
    PRIVATE
        rocprofiler-systems::rocprofiler-systems-rocsys-core
        rocprofiler-systems::rocprofiler-systems-common-library
        rocprofiler-systems-googletest-library
)
