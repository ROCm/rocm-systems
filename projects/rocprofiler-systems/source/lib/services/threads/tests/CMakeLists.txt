# Copyright (c) Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

add_library(
    threads-service-tests
    OBJECT
    test_application_thread_list.cpp
    test_internal_thread_list.cpp
    test_scoped_thread_registration.cpp
    test_thread_registry.cpp
)

target_link_libraries(
    threads-service-tests
    PRIVATE
        rocprofiler-systems-googletest-library
        rocprofiler-systems::rocprofiler-systems-threads-service
)
