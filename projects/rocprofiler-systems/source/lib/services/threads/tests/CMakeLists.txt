# Copyright (c) Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

add_library(
    threads-service-tests
    OBJECT
    test_internal_thread_list.cpp
    test_task_reader.cpp
    test_thread_monitor.cpp
    test_thread_watcher.cpp
)

target_link_libraries(
    threads-service-tests
    PRIVATE
        rocprofiler-systems-googletest-library
        rocprofiler-systems::rocprofiler-systems-threads-service
)
