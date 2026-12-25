# MIT License
#
# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.

#
# Kernel replay of RCCL collective kernels (ncclGroupStart + ncclAllReduce + ncclGroupEnd)
# across participating GPUs in a single process. Guarded by rccl_FOUND in
# tests/CMakeLists.txt so builds without RCCL are unaffected.
#
cmake_minimum_required(VERSION 3.21.0 FATAL_ERROR)

if(NOT CMAKE_HIP_COMPILER)
    find_program(
        amdclangpp_EXECUTABLE
        NAMES amdclang++
        HINTS ${ROCM_PATH} ENV ROCM_PATH /opt/rocm
        PATHS ${ROCM_PATH} ENV ROCM_PATH /opt/rocm
        PATH_SUFFIXES bin llvm/bin NO_CACHE)
    mark_as_advanced(amdclangpp_EXECUTABLE)

    if(amdclangpp_EXECUTABLE)
        set(CMAKE_HIP_COMPILER "${amdclangpp_EXECUTABLE}")
    endif()
endif()

project(rocprofiler-sdk-tests-kernel-replay-rccl LANGUAGES CXX HIP)

foreach(_TYPE DEBUG MINSIZEREL RELEASE RELWITHDEBINFO)
    if("${CMAKE_HIP_FLAGS_${_TYPE}}" STREQUAL "")
        set(CMAKE_HIP_FLAGS_${_TYPE} "${CMAKE_CXX_FLAGS_${_TYPE}}")
    endif()
endforeach()

set(CMAKE_HIP_STANDARD 17)
set(CMAKE_HIP_EXTENSIONS OFF)
set(CMAKE_HIP_STANDARD_REQUIRED ON)

find_package(rocprofiler-sdk REQUIRED)
find_package(rccl REQUIRED CONFIG)

add_library(kernel-replay-rccl-client SHARED)
target_sources(kernel-replay-rccl-client PRIVATE client.cpp)
target_link_libraries(kernel-replay-rccl-client PRIVATE rocprofiler-sdk::rocprofiler-sdk)

set_source_files_properties(main.cpp PROPERTIES LANGUAGE HIP)
add_executable(kernel-replay-rccl-testapp)
target_sources(kernel-replay-rccl-testapp PRIVATE main.cpp)
target_link_libraries(kernel-replay-rccl-testapp PRIVATE roc::rccl)

set(KR_RCCL_LAUNCHES 3)

rocprofiler_add_integration_execute_test(
    test-kernel-replay-rccl
    COMMAND $<TARGET_FILE:kernel-replay-rccl-testapp> ${KR_RCCL_LAUNCHES}
    DEPENDS kernel-replay-rccl-client
    TIMEOUT 180
    LABELS "integration-tests;kernel-replay;rccl"
    PRELOAD "$<TARGET_FILE:kernel-replay-rccl-client>"
    ENVIRONMENT "KR_RCCL_LAUNCHES=${KR_RCCL_LAUNCHES}" "NCCL_CUMEM_ENABLE=0"
    SKIP_REGULAR_EXPRESSION "no HIP GPUs available")
