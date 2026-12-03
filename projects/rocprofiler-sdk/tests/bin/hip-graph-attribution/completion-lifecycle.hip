/*
Copyright (c) 2015-2025 Advanced Micro Devices, Inc. All rights reserved.

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in
all copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT.  IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
THE SOFTWARE.
*/

#include <hip/hip_runtime.h>
#include <rocprofiler-sdk/registration.h>
#include <rocprofiler-sdk/rocprofiler.h>

#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <future>
#include <string_view>

namespace
{
rocprofiler_context_id_t      context{};
rocprofiler_buffer_id_t       buffer{};
rocprofiler_client_finalize_t finalize_client{};
rocprofiler_client_id_t*      client{};
std::promise<void>            stopped;
std::atomic<size_t>           records{0};
std::atomic<bool>             teardown{false};

void
check(hipError_t status)
{
    if(status == hipSuccess) return;
    std::fprintf(stderr, "%s\n", hipGetErrorString(status));
    std::abort();
}

void
check(rocprofiler_status_t status)
{
    if(status == ROCPROFILER_STATUS_SUCCESS) return;
    std::fprintf(stderr, "%s\n", rocprofiler_get_status_string(status));
    std::abort();
}

void
complete(rocprofiler_callback_tracing_record_t, rocprofiler_user_data_t*, void*)
{
    if(teardown.load()) return;
    check(rocprofiler_stop_context(context));
    check(rocprofiler_flush_buffer(buffer));
    stopped.set_value();
}

int
initialize(rocprofiler_client_finalize_t finalize, void*)
{
    finalize_client = finalize;
    check(rocprofiler_create_context(&context));
    auto collect = [](rocprofiler_context_id_t,
                      rocprofiler_buffer_id_t,
                      rocprofiler_record_header_t**,
                      size_t count,
                      void*,
                      uint64_t) { records += count; };
    check(rocprofiler_create_buffer(
        context, 4096, 4096, ROCPROFILER_BUFFER_POLICY_LOSSLESS, collect, nullptr, &buffer));
    check(rocprofiler_configure_buffer_tracing_service(
        context, ROCPROFILER_BUFFER_TRACING_KERNEL_DISPATCH, nullptr, 0, buffer));
    rocprofiler_tracing_operation_t op = ROCPROFILER_KERNEL_DISPATCH_COMPLETE;
    check(rocprofiler_configure_callback_tracing_service(
        context, ROCPROFILER_CALLBACK_TRACING_KERNEL_DISPATCH, &op, 1, complete, nullptr));
    return 0;
}

__global__ void
gate(unsigned* release)
{
    while(!__hip_atomic_load(release, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM))
    {}
}

__global__ void
increment(unsigned* count)
{
    atomicAdd(count, 1u);
}
}  // namespace

extern "C" rocprofiler_tool_configure_result_t*
rocprofiler_configure(uint32_t, const char*, uint32_t, rocprofiler_client_id_t* id)
{
    client = id;
    static rocprofiler_tool_configure_result_t config{sizeof(config), initialize, nullptr, nullptr};
    return &config;
}

int
main(int argc, char** argv)
{
    if(argc != 2) return EXIT_FAILURE;
    teardown = std::string_view{argv[1]} == "teardown";
    check(hipInit(0));
    if(!finalize_client) return EXIT_FAILURE;
    hipStream_t stream{}, side{};
    check(hipStreamCreate(&stream));
    check(hipStreamCreate(&side));
    unsigned *release{}, *count{};
    check(hipHostMalloc(&release, sizeof(*release), hipHostMallocCoherent));
    check(hipHostMalloc(&count, sizeof(*count), hipHostMallocCoherent));
    *release = *count = 0;
    if(teardown)
    {
        hipEvent_t fork{}, join{};
        check(hipEventCreateWithFlags(&fork, hipEventDisableTiming));
        check(hipEventCreateWithFlags(&join, hipEventDisableTiming));
        check(hipStreamBeginCapture(stream, hipStreamCaptureModeGlobal));
        constexpr unsigned stages = 3;
        for(unsigned i = 0; i < stages; ++i)
        {
            gate<<<1, 1, 0, stream>>>(release);
            check(hipEventRecord(fork, stream));
            check(hipStreamWaitEvent(side, fork, 0));
            increment<<<1, 1, 0, side>>>(count);
            check(hipEventRecord(join, side));
            increment<<<1, 1, 0, stream>>>(count);
            check(hipStreamWaitEvent(stream, join, 0));
        }
        increment<<<1, 1, 0, stream>>>(count);
        hipGraph_t     graph{};
        hipGraphExec_t exec{};
        check(hipStreamEndCapture(stream, &graph));
        check(hipGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
        check(rocprofiler_start_context(context));
        check(hipGraphLaunch(exec, stream));
        finalize_client(*client);
        __atomic_store_n(release, 1u, __ATOMIC_RELEASE);
        check(hipStreamSynchronize(stream));
        if(*count != 2 * stages + 1) return EXIT_FAILURE;
        check(hipGraphExecDestroy(exec));
        check(hipGraphDestroy(graph));
        check(hipEventDestroy(join));
        check(hipEventDestroy(fork));
    }
    else
    {
        check(rocprofiler_start_context(context));
        increment<<<1, 1, 0, stream>>>(count);
        check(hipStreamSynchronize(stream));
        stopped.get_future().get();
        check(rocprofiler_flush_buffer(buffer));
        if(records != 1) return EXIT_FAILURE;
    }
    check(hipFreeHost(count));
    check(hipFreeHost(release));
    check(hipStreamDestroy(side));
    check(hipStreamDestroy(stream));
}
