// MIT License
//
// Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
//
// Permission is hereby granted, free of charge, to any person obtaining a copy
// of this software and associated documentation files (the "Software"), to deal
// in the Software without restriction, including without limitation the rights
// to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
// copies of the Software, and to permit persons to whom the Software is
// furnished to do so, subject to the following conditions:
//
// The above copyright notice and this permission notice shall be included in
// all copies or substantial portions of the Software.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT.  IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
// THE SOFTWARE.

// A HIP application in the style of the BabelStream benchmark: five kernels (copy, mul, add, triad
// and dot) over three device arrays, run for a number of time steps. The time-step loop is marked
// as one replay range, so a profiler that uses range replay can run the loop once per counter
// group in one run of the application. Without such a profiler the loop runs once.
//
// Usage: range-replay-stream [array size] [time steps]

#include <rocprofiler-sdk/experimental/range_replay.h>

#include <hip/hip_runtime.h>

#include <dlfcn.h>
#include <setjmp.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

#define HIP_CHECK(call)                                                                            \
    do                                                                                             \
    {                                                                                              \
        hipError_t _err = (call);                                                                  \
        if(_err != hipSuccess)                                                                     \
        {                                                                                          \
            fprintf(                                                                               \
                stderr, "HIP error '%s' at %s:%d\n", hipGetErrorString(_err), __FILE__, __LINE__); \
            return EXIT_FAILURE;                                                                   \
        }                                                                                          \
    } while(0)

// Every kernel uses a grid-stride loop, so the launch dimensions are the same for any array size.
constexpr unsigned int kBlocks    = 256;
constexpr unsigned int kBlockSize = 256;
constexpr size_t       kThreads   = size_t{kBlocks} * kBlockSize;

constexpr double kStartA = 0.1;
constexpr double kStartB = 0.2;
constexpr double kStartC = 0.0;
constexpr double kScalar = 0.4;

__global__ void
stream_init(double* a, double* b, double* c, int n)
{
    const int stride = blockDim.x * gridDim.x;
    for(int i = blockDim.x * blockIdx.x + threadIdx.x; i < n; i += stride)
    {
        a[i] = kStartA;
        b[i] = kStartB;
        c[i] = kStartC;
    }
}

// c = a
__global__ void
stream_copy(const double* a, double* c, int n)
{
    const int stride = blockDim.x * gridDim.x;
    for(int i = blockDim.x * blockIdx.x + threadIdx.x; i < n; i += stride)
        c[i] = a[i];
}

// b = scalar * c
__global__ void
stream_mul(double* b, const double* c, int n)
{
    const int stride = blockDim.x * gridDim.x;
    for(int i = blockDim.x * blockIdx.x + threadIdx.x; i < n; i += stride)
        b[i] = kScalar * c[i];
}

// c = a + b
__global__ void
stream_add(const double* a, const double* b, double* c, int n)
{
    const int stride = blockDim.x * gridDim.x;
    for(int i = blockDim.x * blockIdx.x + threadIdx.x; i < n; i += stride)
        c[i] = a[i] + b[i];
}

// a = b + scalar * c
__global__ void
stream_triad(double* a, const double* b, const double* c, int n)
{
    const int stride = blockDim.x * gridDim.x;
    for(int i = blockDim.x * blockIdx.x + threadIdx.x; i < n; i += stride)
        a[i] = b[i] + kScalar * c[i];
}

// partial[thread] = the part of sum(a * b) that this thread visits. The host adds the parts.
__global__ void
stream_dot(const double* a, const double* b, double* partial, int n)
{
    const int thread = blockDim.x * blockIdx.x + threadIdx.x;
    const int stride = blockDim.x * gridDim.x;
    double    sum    = 0.0;
    for(int i = thread; i < n; i += stride)
        sum += a[i] * b[i];
    partial[thread] = sum;
}

namespace
{
// Host state that the time-step loop reads and writes. It is registered with the profiler, which
// restores it before every pass after the first, so that each pass starts from the same values.
// It has static storage because execution jumps back over the loop: a local variable of main()
// that the loop modifies would not have a defined value after the jump.
struct host_state_t
{
    int    steps = 0;    // time steps completed
    double dot   = 0.0;  // result of the last dot kernel
};

host_state_t g_host = {};

// Not registered, so the profiler leaves it alone: it counts every run of the loop.
int g_loop_runs = 0;

// The range replay functions. The application does not link ROCprofiler-SDK. It looks the
// functions up at run time: they are present when a profiler built on the SDK is loaded into the
// process, and absent otherwise.
struct range_replay_api_t
{
    decltype(&rocprofiler_range_replay_begin)             begin  = nullptr;
    decltype(&rocprofiler_range_replay_end)               end    = nullptr;
    decltype(&rocprofiler_range_replay_host_jmpbuf)       jmpbuf = nullptr;
    decltype(&rocprofiler_range_replay_host_track_memory) track  = nullptr;
    decltype(&rocprofiler_range_replay_get_host_pass)     pass   = nullptr;

    bool available() const { return begin && end && jmpbuf && track && pass; }
};

template <typename Tp>
void
lookup(Tp& function, const char* name)
{
    function = reinterpret_cast<Tp>(dlsym(RTLD_DEFAULT, name));
}

range_replay_api_t
find_range_replay()
{
    auto api = range_replay_api_t{};
    lookup(api.begin, "rocprofiler_range_replay_begin");
    lookup(api.end, "rocprofiler_range_replay_end");
    lookup(api.jmpbuf, "rocprofiler_range_replay_host_jmpbuf");
    lookup(api.track, "rocprofiler_range_replay_host_track_memory");
    lookup(api.pass, "rocprofiler_range_replay_get_host_pass");
    return api;
}

// One time step: the five kernels, then the dot product, which the host reduces.
int
time_step(double* a, double* b, double* c, double* partial, double* host_partial, int n)
{
    stream_copy<<<kBlocks, kBlockSize>>>(a, c, n);
    stream_mul<<<kBlocks, kBlockSize>>>(b, c, n);
    stream_add<<<kBlocks, kBlockSize>>>(a, b, c, n);
    stream_triad<<<kBlocks, kBlockSize>>>(a, b, c, n);
    stream_dot<<<kBlocks, kBlockSize>>>(a, b, partial, n);
    HIP_CHECK(hipGetLastError());

    // A synchronous copy, so it also waits for the five kernels.
    HIP_CHECK(hipMemcpy(host_partial, partial, kThreads * sizeof(double), hipMemcpyDeviceToHost));

    double sum = 0.0;
    for(size_t i = 0; i < kThreads; ++i)
        sum += host_partial[i];

    g_host.dot = sum;
    g_host.steps += 1;
    return EXIT_SUCCESS;
}

bool
close_to(double got, double want)
{
    return std::fabs(got - want) <= 1.0e-8 * std::fabs(want);
}
}  // namespace

int
main(int argc, char** argv)
{
    const int n     = (argc > 1) ? atoi(argv[1]) : (1 << 20);
    const int steps = (argc > 2) ? atoi(argv[2]) : 4;
    if(n <= 0 || steps <= 0)
    {
        fprintf(stderr, "usage: %s [array size] [time steps]\n", argv[0]);
        return EXIT_FAILURE;
    }

    const size_t bytes = static_cast<size_t>(n) * sizeof(double);
    double *     a = nullptr, *b = nullptr, *c = nullptr, *partial = nullptr;
    HIP_CHECK(hipMalloc(&a, bytes));
    HIP_CHECK(hipMalloc(&b, bytes));
    HIP_CHECK(hipMalloc(&c, bytes));
    HIP_CHECK(hipMalloc(&partial, kThreads * sizeof(double)));

    // Pinned host memory for the parts of the dot product. Every pass writes all of it before the
    // host reads it, so it does not have to be registered with the profiler.
    double* host_partial = nullptr;
    HIP_CHECK(hipHostMalloc(&host_partial, kThreads * sizeof(double), hipHostMallocDefault));

    // Warm-up: launch every kernel of the loop once, so that HIP has loaded them before the range
    // opens. Then set the arrays and the host state to their start values.
    if(time_step(a, b, c, partial, host_partial, n) != EXIT_SUCCESS) return EXIT_FAILURE;
    stream_init<<<kBlocks, kBlockSize>>>(a, b, c, n);
    HIP_CHECK(hipGetLastError());
    g_host = host_state_t{};

    // All GPU work has to be complete before the range opens.
    HIP_CHECK(hipDeviceSynchronize());

    const auto replay = find_range_replay();

    // Open the range. This is ROCPROFILER_RANGE_REPLAY_HOST_BEGIN from range_replay.h, written out
    // because the functions are looked up at run time. The sigsetjmp is the point that execution
    // returns to for every pass after the first, so it has to be in this function. Written after
    // the sigsetjmp and read after the jump, so range_open is volatile.
    volatile bool range_open = false;
    if(replay.available())
    {
        replay.track(&g_host, sizeof(g_host));
        if(sigsetjmp(*static_cast<sigjmp_buf*>(replay.jmpbuf()), 1) == 0)
            range_open = (replay.begin(1) == ROCPROFILER_STATUS_SUCCESS);
    }

    // The range: this code runs once per pass.
    for(int step = 0; step < steps; ++step)
    {
        if(time_step(a, b, c, partial, host_partial, n) != EXIT_SUCCESS) return EXIT_FAILURE;
    }
    g_loop_runs += 1;

    // The pass that is running: 0 for the application's own run, then 1, 2, and so on.
    uint64_t pass = 0;
    if(range_open) replay.pass(&pass);
    printf("[stream] pass %lu: %d time steps, dot = %.9e\n",
           static_cast<unsigned long>(pass),
           g_host.steps,
           g_host.dot);
    fflush(stdout);

    // All GPU work has to be complete before the range closes, on every pass. When the profiler
    // wants another pass, this call restores the memory and jumps back to the sigsetjmp. It
    // returns after the last pass.
    HIP_CHECK(hipDeviceSynchronize());
    if(range_open) replay.end();

    // What one run of the loop produces, computed on the host.
    double want_a = kStartA, want_b = kStartB, want_c = kStartC;
    for(int step = 0; step < steps; ++step)
    {
        want_c = want_a;
        want_b = kScalar * want_c;
        want_c = want_a + want_b;
        want_a = want_b + kScalar * want_c;
    }
    const double want_dot = want_a * want_b * n;

    auto host_a = std::vector<double>(n), host_b = std::vector<double>(n);
    auto host_c = std::vector<double>(n);
    HIP_CHECK(hipMemcpy(host_a.data(), a, bytes, hipMemcpyDeviceToHost));
    HIP_CHECK(hipMemcpy(host_b.data(), b, bytes, hipMemcpyDeviceToHost));
    HIP_CHECK(hipMemcpy(host_c.data(), c, bytes, hipMemcpyDeviceToHost));
    HIP_CHECK(hipFree(a));
    HIP_CHECK(hipFree(b));
    HIP_CHECK(hipFree(c));
    HIP_CHECK(hipFree(partial));
    HIP_CHECK(hipHostFree(host_partial));

    bool arrays_ok = true;
    for(int i = 0; i < n && arrays_ok; ++i)
    {
        arrays_ok = close_to(host_a[i], want_a) && close_to(host_b[i], want_b) &&
                    close_to(host_c[i], want_c);
    }
    const bool host_ok = g_host.steps == steps && close_to(g_host.dot, want_dot);

    printf("[stream] the time-step loop ran %d time(s)\n", g_loop_runs);
    printf("[stream] a[0] = %.9e (expected %.9e)\n", host_a[0], want_a);
    printf("[stream] dot  = %.9e (expected %.9e)\n", g_host.dot, want_dot);
    if(!arrays_ok || !host_ok)
    {
        fprintf(stderr,
                "[stream] FAIL: the results are not those of one run of the loop (arrays %s, "
                "steps %d of %d)\n",
                arrays_ok ? "match" : "differ",
                g_host.steps,
                steps);
        return EXIT_FAILURE;
    }
    printf("[stream] PASS: the results are those of one run of the loop\n");
    return EXIT_SUCCESS;
}
