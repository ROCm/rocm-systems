/*
 * Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
 *
 * SPDX-License-Identifier: MIT
 */

#ifndef OS_POSIX_HPP_
#define OS_POSIX_HPP_

// Helpers that os_posix.cpp needs but that differ between POSIX systems. Each system implements
// them in its own file (os_linux.cpp, os_freebsd.cpp), which CMake picks for the target.

#include "top.hpp"

#include <pthread.h>
#include <ucontext.h>

#include <cstddef>

namespace amd {

// Get or set the calling thread's CPU affinity mask, a bitmask of size bytes. Return 0 on
// success, -1 with errno set on failure.
int GetAffinityMask(size_t size, void* mask);
int SetAffinityMask(size_t size, const void* mask);

// Get the attributes of a running thread into an uninitialized attr. Return 0 or an error number.
int GetThreadAttributes(pthread_t thread, pthread_attr_t* attr);

#if defined(ATI_ARCH_X86)
// Get or set the interrupted instruction pointer in a signal context.
address GetInstructionPointer(const ucontext_t* uc);
void SetInstructionPointer(ucontext_t* uc, address ip);
#endif

}  // namespace amd

#endif  // OS_POSIX_HPP_
