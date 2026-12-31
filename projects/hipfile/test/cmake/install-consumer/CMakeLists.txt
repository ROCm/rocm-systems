# Copyright (c) Advanced Micro Devices, Inc. All rights reserved.
#
# SPDX-License-Identifier: MIT

# A C program that uses an installed hipFile
#
# The hipfile_install tests in test/CMakeLists.txt install hipFile into
# HIPFILE_TEST_INSTALL_PREFIX and build this project against it. It finds
# only the hipfile package and links only hip::hipfile, so it builds only if
# the package brings in everything that hipfile.h and the library need. It's
# C, so it also builds only if the package asks for nothing that only a C++
# program has.

cmake_minimum_required(VERSION 3.25.2)

project(hipfile_install_consumer LANGUAGES C)

find_package(hipfile REQUIRED CONFIG)

# Fail if another hipFile was found, such as one that came with ROCm
cmake_path(IS_PREFIX HIPFILE_TEST_INSTALL_PREFIX "${hipfile_DIR}" NORMALIZE
    found_test_install)
if(NOT found_test_install)
    message(FATAL_ERROR
        "Found hipfile in ${hipfile_DIR}, not in ${HIPFILE_TEST_INSTALL_PREFIX}")
endif()

add_executable(hipfile-install-consumer install-consumer.c)
set_target_properties(hipfile-install-consumer PROPERTIES
    C_STANDARD 11
    C_STANDARD_REQUIRED ON
    C_EXTENSIONS OFF
)
target_compile_options(hipfile-install-consumer
    PRIVATE -Wall -Wextra -Werror -pedantic
)
target_link_libraries(hipfile-install-consumer PRIVATE hip::hipfile)
