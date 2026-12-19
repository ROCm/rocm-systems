// SPDX-License-Identifier: MIT
// Test application for marker-trace: each launch runs a known number of waves,
// each of which emits a fixed marker sequence. The expected totals are printed so
// a test can compare them with the decoded markers.
#include <amd_sqtt_marker/sqtt_marker.h>
#include <hip/hip_runtime.h>

#include <cstdio>
#include <cstdlib>

#define CHECK(expr)                                                                                \
    do                                                                                             \
    {                                                                                              \
        hipError_t status_ = (expr);                                                               \
        if(status_ != hipSuccess)                                                                  \
        {                                                                                          \
            std::fprintf(stderr, "%s failed: %s\n", #expr, hipGetErrorString(status_));            \
            std::exit(1);                                                                          \
        }                                                                                          \
    } while(0)

// Per wave: enter "outer", point "start", `iterations` x (enter "inner",
// data "value", exit), exit. "start" is a plain point; "value" a point with a payload.
__global__ void
work(float* out, int iterations, int launch)
{
    sqtt_marker_enter("outer");
    sqtt_marker_point("start");
    float acc = threadIdx.x;
    for(int i = 0; i < iterations; ++i)
    {
        sqtt_marker_enter("inner");
        for(int j = 0; j < 64; ++j)
            acc = acc * 1.0001f + j;
        sqtt_marker_data("value", uint32_t(launch) * 1000u + uint32_t(i));
        sqtt_marker_exit("inner");
    }
    sqtt_marker_exit("outer");
    out[size_t{blockIdx.x} * blockDim.x + threadIdx.x] = acc;
}

int
main()
{
    constexpr int launches = 4, blocks = 512, iterations = 8, threads = 64;

    int wave_size = 0;
    CHECK(hipDeviceGetAttribute(&wave_size, hipDeviceAttributeWarpSize, 0));
    const int waves_per_block = (threads + wave_size - 1) / wave_size;

    const long waves = static_cast<long>(launches) * blocks * waves_per_block;
    float*     out   = nullptr;
    CHECK(hipMalloc(&out, sizeof(float) * blocks * threads));
    for(int launch = 0; launch < launches; ++launch)
    {
        work<<<blocks, threads>>>(out, iterations, launch);
        CHECK(hipGetLastError());
    }
    CHECK(hipDeviceSynchronize());
    CHECK(hipFree(out));

    // Markers per wave: outer enter/exit, the start point, plus enter, data,
    // exit per iteration.
    std::printf("expected_waves=%ld expected_markers=%ld expected_data=%ld\n",
                waves,
                waves * (3 + 3L * iterations),
                waves * iterations);
    return 0;
}
