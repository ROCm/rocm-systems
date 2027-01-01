// MIT License
//
// Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.

// A HIP application in the style of the BabelStream benchmark: six kernels (copy, mul, add,
// triad, nstream and dot) over three device arrays, run for a number of time steps. It contains
// no profiler code. A tool that uses kernel replay runs each kernel launch several times and
// restores device memory in between, so the application's results are those of one run.
//
// Usage: kernel-replay-stream [array size] [time steps]

#include <hip/hip_runtime.h>

#include <cmath>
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

// a = a + b + scalar * c. This kernel reads the array that it writes, so running it twice without
// restoring a in between gives a different result than running it once.
__global__ void
stream_nstream(double* a, const double* b, const double* c, int n)
{
    const int stride = blockDim.x * gridDim.x;
    for(int i = blockDim.x * blockIdx.x + threadIdx.x; i < n; i += stride)
        a[i] += b[i] + kScalar * c[i];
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
bool
close_to(double got, double want)
{
    return std::fabs(got - want) <= 1.0e-8 * std::fabs(want);
}
}  // namespace

int
main(int argc, char** argv)
{
    const int n     = (argc > 1) ? std::atoi(argv[1]) : 1048576;
    const int steps = (argc > 2) ? std::atoi(argv[2]) : 2;
    if(n < 1 || steps < 1)
    {
        fprintf(stderr, "usage: %s [array size] [time steps]\n", argv[0]);
        return EXIT_FAILURE;
    }
    const size_t bytes = static_cast<size_t>(n) * sizeof(double);

    HIP_CHECK(hipSetDevice(0));
    HIP_CHECK(hipDeviceSynchronize());

    double* a       = nullptr;
    double* b       = nullptr;
    double* c       = nullptr;
    double* partial = nullptr;
    HIP_CHECK(hipMalloc(&a, bytes));
    HIP_CHECK(hipMalloc(&b, bytes));
    HIP_CHECK(hipMalloc(&c, bytes));
    HIP_CHECK(hipMalloc(&partial, kThreads * sizeof(double)));
    HIP_CHECK(hipDeviceSynchronize());

    stream_init<<<kBlocks, kBlockSize>>>(a, b, c, n);
    HIP_CHECK(hipGetLastError());
    HIP_CHECK(hipDeviceSynchronize());

    // The time-step loop: six kernel launches per step. The host adds up the dot product.
    auto   host_partial = std::vector<double>(kThreads);
    double dot          = 0.0;
    for(int step = 0; step < steps; ++step)
    {
        stream_copy<<<kBlocks, kBlockSize>>>(a, c, n);
        stream_mul<<<kBlocks, kBlockSize>>>(b, c, n);
        stream_add<<<kBlocks, kBlockSize>>>(a, b, c, n);
        stream_triad<<<kBlocks, kBlockSize>>>(a, b, c, n);
        stream_nstream<<<kBlocks, kBlockSize>>>(a, b, c, n);
        stream_dot<<<kBlocks, kBlockSize>>>(a, b, partial, n);
        HIP_CHECK(hipGetLastError());

        // A synchronous copy, so it also waits for the six kernels.
        HIP_CHECK(hipMemcpy(
            host_partial.data(), partial, kThreads * sizeof(double), hipMemcpyDeviceToHost));
        dot = 0.0;
        for(double part : host_partial)
            dot += part;
    }

    // What one run of every kernel produces, computed on the host.
    double want_a = kStartA;
    double want_b = kStartB;
    double want_c = kStartC;
    for(int step = 0; step < steps; ++step)
    {
        want_c = want_a;
        want_b = kScalar * want_c;
        want_c = want_a + want_b;
        want_a = want_b + kScalar * want_c;
        want_a += want_b + kScalar * want_c;
    }
    const double want_dot = want_a * want_b * n;

    auto host_a = std::vector<double>(n);
    auto host_b = std::vector<double>(n);
    auto host_c = std::vector<double>(n);
    HIP_CHECK(hipMemcpy(host_a.data(), a, bytes, hipMemcpyDeviceToHost));
    HIP_CHECK(hipMemcpy(host_b.data(), b, bytes, hipMemcpyDeviceToHost));
    HIP_CHECK(hipMemcpy(host_c.data(), c, bytes, hipMemcpyDeviceToHost));
    HIP_CHECK(hipFree(a));
    HIP_CHECK(hipFree(b));
    HIP_CHECK(hipFree(c));
    HIP_CHECK(hipFree(partial));

    bool arrays_ok = true;
    for(int i = 0; i < n && arrays_ok; ++i)
    {
        arrays_ok = close_to(host_a[i], want_a) && close_to(host_b[i], want_b) &&
                    close_to(host_c[i], want_c);
    }

    printf("[stream] array size %d, %d time steps, %d kernel launches\n", n, steps, 1 + 6 * steps);
    printf("[stream] a[0] = %.9e (expected %.9e)\n", host_a[0], want_a);
    printf("[stream] dot  = %.9e (expected %.9e)\n", dot, want_dot);
    if(!arrays_ok || !close_to(dot, want_dot))
    {
        fprintf(stderr,
                "[stream] FAIL: the results are not those of one run of each kernel (arrays %s)\n",
                arrays_ok ? "match" : "differ");
        return EXIT_FAILURE;
    }
    printf("[stream] PASS: the results are those of one run of each kernel\n");
    return EXIT_SUCCESS;
}
