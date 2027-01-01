// Copyright (c) Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// A shared library that the tests load with dlopen(). The unit test binary does not link
// it. In C: clang-tidy takes the flags for the headers beside it from a C++ file, and
// this one has no include directories.

// The project builds with hidden visibility.
__attribute__((visibility("default"))) int
callstack_test_module_function(void)
{
    return 1;
}
