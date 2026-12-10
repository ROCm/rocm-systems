# Copyright (c) Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

add_executable(ph-writer-example example.cpp)

target_link_libraries(ph-writer-example PRIVATE profiler-hub)

target_compile_features(ph-writer-example PRIVATE cxx_std_20)

add_executable(ph-writer-usage usage.cpp)

# profiler-hub-sqlite3 is for the text dump of the files.
target_link_libraries(ph-writer-usage PRIVATE profiler-hub profiler-hub-sqlite3)

target_compile_features(ph-writer-usage PRIVATE cxx_std_20)
