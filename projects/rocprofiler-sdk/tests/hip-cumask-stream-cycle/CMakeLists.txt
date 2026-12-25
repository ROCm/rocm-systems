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
# The intercepted hsa_queue_destroy returned success without destroying the queue, so
# every queue HIP destroyed under kernel tracing stayed allocated. A CU-masked HIP stream
# owns its own hardware queue, and creating more of them than the kernel driver allows per
# process (127 or 255) failed with hipErrorOutOfMemory. The execute step creates and
# destroys more CU-masked streams than that and must exit successfully; the validate step
# checks every kernel was traced.
#
cmake_minimum_required(VERSION 3.21.0 FATAL_ERROR)

project(
    rocprofiler-sdk-tests-hip-cumask-stream-cycle
    LANGUAGES CXX
    VERSION 0.0.0)

find_package(rocprofiler-sdk REQUIRED)

set(CUMASK_STREAM_CYCLES 300)

rocprofiler_add_integration_execute_test(
    hip-cumask-stream-cycle
    COMMAND
        $<TARGET_FILE:rocprofiler-sdk::rocprofv3> --kernel-trace -d
        ${CMAKE_CURRENT_BINARY_DIR}/out -o out --output-format csv --
        $<TARGET_FILE:hip-cumask-stream-cycle> ${CUMASK_STREAM_CYCLES}
    DEPENDS hip-cumask-stream-cycle
    TIMEOUT 120
    WSL_TIMEOUT_SCALE
    LABELS "integration-tests"
    FIXTURES_SETUP hip-cumask-stream-cycle)

rocprofiler_add_integration_validate_test(
    hip-cumask-stream-cycle
    TEST_PATHS validate.py
    COPY conftest.py
    CONFIG pytest.ini
    LABELS "integration-tests"
    TIMEOUT 45
    FIXTURES_REQUIRED hip-cumask-stream-cycle
    ARGS --kernel-trace ${CMAKE_CURRENT_BINARY_DIR}/out/out_kernel_trace.csv --cycles
         ${CUMASK_STREAM_CYCLES})
