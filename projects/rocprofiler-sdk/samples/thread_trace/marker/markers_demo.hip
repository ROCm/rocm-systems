// SPDX-License-Identifier: MIT
// Demonstration workload for marker-trace: several kernels with different
// scope structures, two concurrent streams, async copies, events and a HIP
// graph launched repeatedly. The results are checked on the host.
//
// The small kernels loop over tiles with 128-thread blocks, two per WGP. Each
// block reserves the maximum per-block LDS, so a WGP holds at most two blocks:
// with one wave32 wave per SIMD per block, that is two waves per SIMD, which
// keeps the per-wave view readable. The FP8 GEMM (a warp-specialized
// producer/consumer kernel) uses 16-wave blocks by design; it runs persistently
// with one block per WGP, i.e. four waves per SIMD. There are no point
// markers; the capture test covers those.
#include <amd_sqtt_marker/sqtt_marker.h>
#include "hip_check.hpp"

#include <hip/amd_detail/amd_hip_bf16.h>
#include <hip/amd_detail/amd_hip_fp8.h>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

constexpr int Threads = 128;

__device__ __noinline__ float
hash(uint32_t x)
{
    sqtt_marker_enter("hash");
    for(int i = 0; i < 16; ++i)
        x = (x ^ (x >> 15)) * 0x2C1B3C6Du + i;
    sqtt_marker_exit("hash");
    return static_cast<float>(x & 0xFFFF) / 65536.0f;
}

// Fills the input; each tile spends its time in one device function.
__global__ void
generate(float* out, int n, uint32_t seed)
{
    sqtt_marker_enter("generate");
    for(int base = blockIdx.x * Threads; base < n; base += gridDim.x * Threads)
    {
        sqtt_marker_enter("tile");
        const int   i     = base + threadIdx.x;
        const float value = hash(seed + i);
        if(i < n) out[i] = value;
        sqtt_marker_exit("tile");
    }
    sqtt_marker_exit("generate");
}

// Three phases per tile separated by barriers, so the counters show load,
// compute and store taking turns.
__global__ void
stencil(const float* in, float* out, int n)
{
    __shared__ float tile[Threads + 2];
    sqtt_marker_enter("stencil");
    for(int base = blockIdx.x * Threads; base < n; base += gridDim.x * Threads)
    {
        const int i = base + threadIdx.x;
        sqtt_marker_enter("load");
        tile[threadIdx.x + 1] = i < n ? in[i] : 0.0f;
        if(threadIdx.x == 0) tile[0] = i > 0 ? in[i - 1] : 0.0f;
        if(threadIdx.x == Threads - 1) tile[Threads + 1] = i + 1 < n ? in[i + 1] : 0.0f;
        sqtt_marker_exit("load");
        __syncthreads();

        sqtt_marker_enter("compute");
        float value = 0.25f * tile[threadIdx.x] + 0.5f * tile[threadIdx.x + 1] +
                      0.25f * tile[threadIdx.x + 2];
        for(int k = 0; k < 32; ++k)
            value = value * 0.999f + 0.0005f;
        sqtt_marker_exit("compute");

        sqtt_marker_enter("store");
        if(i < n) out[i] = value;
        sqtt_marker_exit("store");
        __syncthreads();
    }
    sqtt_marker_exit("stencil");
}

// Per-block partial sums. The work per tile grows with the block index, so
// late blocks form a visible tail.
__global__ void
imbalanced_reduce(const float* in, float* partial, int n)
{
    __shared__ float sums[Threads];
    sqtt_marker_enter("reduce");
    const int repeats = 1 + (blockIdx.x * 8) / gridDim.x;
    float     sum     = 0.0f;
    sqtt_marker_enter("accumulate");
    for(int base = blockIdx.x * Threads; base < n; base += gridDim.x * Threads)
        for(int r = 0; r < repeats; ++r)
            if(base + static_cast<int>(threadIdx.x) < n) sum += in[base + threadIdx.x] / repeats;
    sums[threadIdx.x] = sum;
    sqtt_marker_exit("accumulate");
    __syncthreads();

    sqtt_marker_enter("tree");
    for(int stride = Threads / 2; stride > 0; stride /= 2)
    {
        if(threadIdx.x < stride) sums[threadIdx.x] += sums[threadIdx.x + stride];
        __syncthreads();
    }
    sqtt_marker_exit("tree");
    if(threadIdx.x == 0) partial[blockIdx.x] = sums[0];
    sqtt_marker_exit("reduce");
}

// Scales the data; runs on the second stream concurrently with the reduction.
__global__ void
scale(float* data, int n, float factor)
{
    sqtt_marker_enter("scale");
    for(int i = blockIdx.x * Threads + threadIdx.x; i < n; i += gridDim.x * Threads)
        data[i] *= factor;
    sqtt_marker_exit("scale");
}

// ---- FP8 "GEMM" (from heavy.cpp): a realistic producer/consumer workload ----
// Producer waves stage tiles in LDS while consumer waves run WMMA. It is not a
// functional GEMM; it only provides a representative marker trace.

#define SHMBLOCK 64
#define TBLOCK   16

using float16  = __hip_bfloat16;
using float8x8 = __attribute__((__vector_size__(8 * sizeof(uint8_t)))) uint8_t;
using Vec4     = __attribute__((__vector_size__(4 * sizeof(float)))) float;
using IVec4    = __attribute__((__vector_size__(4 * sizeof(uint32_t)))) uint32_t;
using Vec16    = __attribute__((__vector_size__(16 * sizeof(float)))) float;
using Vec8     = __attribute__((__vector_size__(8 * sizeof(float)))) float;
using IVec2    = __attribute__((__vector_size__(2 * sizeof(int)))) int;
using IVec8    = __attribute__((__vector_size__(8 * sizeof(int)))) int;

#if defined(__gfx942__) || defined(__gfx950__)
inline __device__ uint64_t
castfrom8x8(const float8x8& f)
{
    return *reinterpret_cast<const uint64_t*>(&f);
}
inline __device__ Vec4
mfma(const float8x8& a, const float8x8& b, const Vec4& initial = Vec4{})
{
    return __builtin_amdgcn_mfma_f32_16x16x32_fp8_fp8(
        castfrom8x8(a), castfrom8x8(b), initial, 0, 0, 0);
}
inline __device__ Vec4
mfma(const float8x8& a0, const float8x8& a1, const float8x8& b0, const float8x8& b1)
{
    Vec4 ret = mfma(a0, b0);
    return mfma(a1, b1, ret);
}
#else
#    if defined(__gfx1200__) || defined(__gfx1201__)
inline __device__ IVec2
castfrom8x8(const float8x8& f)
{
    return *reinterpret_cast<const IVec2*>(&f);
}
inline __device__ Vec8
mfma(const IVec2& a, const IVec2& b, const Vec8& initial = Vec8{})
{
    return __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(a, b, initial);
}
#    elif defined(__gfx1250__)
inline __device__ IVec8
castfrom8x8(const float8x8& f)
{
    return *reinterpret_cast<const IVec8*>(&f);
}
inline __device__ Vec8
mfma(const IVec8& a, const IVec8& b, const Vec8& initial = Vec8{})
{
    return __builtin_amdgcn_wmma_f32_16x16x64_fp8_fp8(a, b, 0, initial, 0, 0);
}
#    else
// No matrix instructions (e.g. an integrated GPU picked up by
// --offload-arch=native): keep the kernel compilable; its results are unused.
inline __device__ IVec2
castfrom8x8(const float8x8& f)
{
    return *reinterpret_cast<const IVec2*>(&f);
}
inline __device__ Vec8
mfma(const IVec2& a, const IVec2& b, const Vec8& initial = Vec8{})
{
    Vec8 out = initial;
    for(int i = 0; i < 8; ++i)
        out[i] += static_cast<float>((a[0] & b[0]) & 0xff);
    return out;
}
#    endif
inline __device__ Vec4
mfma(const float8x8& a0, const float8x8& a1, const float8x8& b0, const float8x8& b1)
{
    Vec8 ret = mfma(castfrom8x8(a0), castfrom8x8(b0));
    ret      = mfma(castfrom8x8(a1), castfrom8x8(b1), ret);
    return {ret[0], ret[1], ret[2], ret[3]};
}
#endif

template <int WIDTH, int HEIGHT = 4>
__global__ void
__launch_bounds__(TBLOCK* TBLOCK * 2, 2) fp8_gemm_kernel(const uint8_t* __restrict__ a,
                                                         const uint8_t* __restrict__ b,
                                                         float16* __restrict__ c,
                                                         const float* __restrict__ scale_a,
                                                         const float* __restrict__ scale_b,
                                                         int MDIM,
                                                         int NDIM,
                                                         int KDIM)
{
    // Persistent: one block per WGP (16 waves, four per SIMD) loops over the
    // output tiles instead of launching one block per tile.
    const int tiles_x = (MDIM + SHMBLOCK * WIDTH - 1) / (SHMBLOCK * WIDTH);
    const int tiles   = tiles_x * (NDIM / (TBLOCK * HEIGHT));
    for(int tile = blockIdx.x; tile < tiles; tile += gridDim.x)
    {
        const int X = (tile % tiles_x) * SHMBLOCK * WIDTH;
        const int Y = (tile / tiles_x) * TBLOCK * HEIGHT;

        const int TX  = threadIdx.x % TBLOCK;
        const int TY  = threadIdx.y % 4;
        const int TZ  = (threadIdx.y / 4) % 4;
        const int TYZ = threadIdx.y % 16;
        const int TW  = (threadIdx.y / 16) % 2;

        __shared__ uint8_t a_shared[WIDTH][4][4][4][TBLOCK][4];
        __shared__ uint8_t b_shared[4][HEIGHT][4][TBLOCK][4];
        __shared__ float   scalar[4][TBLOCK][WIDTH];

        if(TW != 0)
        {
            sqtt_marker_enter("Producer Thread");

            for(int k1 = 0; k1 < KDIM; k1 += 2 * SHMBLOCK)
                for(int k2 = 0; k2 < 2 * SHMBLOCK; k2 += SHMBLOCK)
                {
                    sqtt_marker_enter("VRAM matrix load");

                    int   k0 = k1 + k2;
                    IVec4 temp_a[WIDTH], temp_b;

                    int tx3 = (TX & 3) << 2;
                    int i1  = TX >> 2;

#pragma unroll
                    for(int j1 = 0; j1 < 4; j1++)
                        if(k0 + j1 * TBLOCK < KDIM && Y + 4 * TX < NDIM)
                            temp_b[j1] = *reinterpret_cast<const uint32_t*>(
                                &b[(k0 + TZ * TBLOCK + TY + 4 * j1) * NDIM + Y + 4 * TX]);

#pragma unroll
                    for(int j1 = 0; j1 < 4; j1++)
                        if(k0 + j1 * TBLOCK < KDIM && X < MDIM)
#pragma unroll
                            for(int n = 0; n < WIDTH; n++)
                                temp_a[n][j1] = (X + n * SHMBLOCK < MDIM)
                                                    ? *reinterpret_cast<const uint32_t*>(
                                                          &a[(k0 + j1 * TBLOCK + TYZ) * MDIM + X +
                                                             4 * TX + n * SHMBLOCK])
                                                    : 0;

                    sqtt_marker_exit("VRAM matrix load");

                    if(k0 != 0) __syncthreads();

                    sqtt_marker_enter("Store matrix to DS");

                    if(i1 < HEIGHT)
#pragma unroll
                        for(int j1 = 0; j1 < 4; j1++)
#pragma unroll
                            for(int m = 0; m < 4; m++)
                                b_shared[TZ][i1][TY][tx3 + m][j1] = (temp_b[j1] >> (8 * m)) & 0xFF;

#pragma unroll
                    for(int j1 = 0; j1 < 4; j1++)
#pragma unroll
                        for(int m = 0; m < 4; m++)
#pragma unroll
                            for(int n = 0; n < WIDTH; n++)
                                a_shared[n][i1][TZ][TY][tx3 + m][j1] =
                                    (temp_a[n][j1] >> (8 * m)) & 0xFF;

                    sqtt_marker_exit("Store matrix to DS");

                    __syncthreads();
                }

            sqtt_marker_exit("Producer Thread");
            // Pairs with the consumers' last barrier of the tile. The original
            // kernel returns here instead, which drops these waves from barriers.
            __syncthreads();
            continue;
        }

        sqtt_marker_enter("Consumer Thread");

        Vec16 reg_res[WIDTH];
#pragma unroll
        for(int n = 0; n < WIDTH; n++)
            reg_res[n] = {};

        float tmp_a[WIDTH];
        float tmp_b;
        if(TZ == 0)
        {
            sqtt_marker_enter("Preload scale");
#pragma unroll
            for(int n = 0; n < WIDTH; n++)
                tmp_a[n] = (X + TY * TBLOCK + n * SHMBLOCK < MDIM)
                               ? scale_a[X + TY * TBLOCK + TX + n * SHMBLOCK]
                               : 0;
            tmp_b = scale_b[Y / 128];
            sqtt_marker_exit("Preload scale");
        }

        for(int k1 = 0; k1 < KDIM; k1 += 2 * SHMBLOCK)
        {
            if(TZ == 0)
            {
                sqtt_marker_enter("Preload scale");
                for(int n = 0; n < WIDTH; n++)
                    scalar[TY][TX][n] = tmp_b * tmp_a[n];

                if(k1 + 2 * SHMBLOCK < KDIM)
                {
#pragma unroll
                    for(int n = 0; n < WIDTH; n++)
                        tmp_a[n] = (X + TY * TBLOCK + n * SHMBLOCK < MDIM)
                                       ? scale_a[(k1 / 128 + 1) * MDIM + X + TY * TBLOCK + TX +
                                                 n * SHMBLOCK]
                                       : 0;
                    tmp_b = scale_b[(k1 / 128 + 1) * ((NDIM + 127) / 128) + (Y / 128)];
                }
                sqtt_marker_exit("Preload scale");
            }
            for(int k2 = 0; k2 < 2 * SHMBLOCK; k2 += SHMBLOCK)
            {
                sqtt_marker_enter("Wait for producer");
                __syncthreads();
                sqtt_marker_exit("Wait for producer");
                sqtt_marker_enter("Load matrix from DS");

                float8x8 a0_load[WIDTH], a1_load[WIDTH];
                float8x8 b0_load[HEIGHT], b1_load[HEIGHT];

#pragma unroll
                for(int m = 0; m < 8; m++)
#pragma unroll
                    for(int n = 0; n < HEIGHT; n++)
                    {
                        b0_load[n][m] = b_shared[m / 4 + 0][n][TY][TX][m % 4];
                        b1_load[n][m] = b_shared[m / 4 + 2][n][TY][TX][m % 4];
                    }

#pragma unroll
                for(int m = 0; m < 8; m++)
#pragma unroll
                    for(int r = 0; r < WIDTH; r++)
                    {
                        a0_load[r][m] = a_shared[r][TZ][m % 4][TY][TX][m / 4 + 0];
                        a1_load[r][m] = a_shared[r][TZ][m % 4][TY][TX][m / 4 + 2];
                    }

                Vec4 scal[WIDTH];
#pragma unroll
                for(int n = 0; n < WIDTH; n++)
#pragma unroll
                    for(int m = 0; m < 4; m++)
                        scal[n][m] = scalar[TZ][TY * 4 + m][n];

                sqtt_marker_exit("Load matrix from DS");
                sqtt_marker_enter("Wait for producer");

                __syncthreads();

                sqtt_marker_exit("Wait for producer");
                sqtt_marker_enter("MFMA Section");

#pragma unroll
                for(int n = 0; n < HEIGHT; n++)
#pragma unroll
                    for(int r1 = 0; r1 < WIDTH; r1++)
                    {
                        Vec4 res = mfma(a0_load[r1], a1_load[r1], b0_load[n], b1_load[n]);

                        for(int m = 0; m < 4; m++)
                            reg_res[r1][m * HEIGHT + n] += scal[r1][m] * res[m];
                    }

                sqtt_marker_exit("MFMA Section");
            }
        }

        for(int j = 0; j < 4; j++)
            for(int i = 0; i < HEIGHT; i++)
                for(int r1 = 0; r1 < WIDTH; r1++)
                    if(Y + i * TBLOCK < NDIM && 4 * TYZ + X + r1 * SHMBLOCK < MDIM)
                        c[(4 * TYZ + j + X + r1 * SHMBLOCK) * NDIM + Y + i * TBLOCK + TX] =
                            (float16) reg_res[r1][j * HEIGHT + i];

        sqtt_marker_exit("Consumer Thread");
    }
}

struct Gemm
{
    static constexpr int M = 1024, N = 1024, K = 1024;
    uint8_t *            a, *b;
    float16*             c;
    float *              scale_a, *scale_b;

    Gemm()
    {
        CHECK(hipMalloc(&a, size_t{K} * M));
        CHECK(hipMalloc(&b, size_t{K} * N));
        CHECK(hipMalloc(&c, sizeof(float16) * M * N));
        CHECK(hipMemset(c, 0, sizeof(float16) * M * N));
        CHECK(hipMalloc(&scale_a, sizeof(float) * (K / 128) * M));
        CHECK(hipMalloc(&scale_b, sizeof(float) * (K / 128) * (N / 128)));
        // All ones, so every output element has the same nonzero value.
        CHECK(hipMemset(a, 0x38, size_t{K} * M));  // fp8 e4m3 1.0
        CHECK(hipMemset(b, 0x38, size_t{K} * N));
        const std::vector<float> ones(size_t{K / 128} * M, 1.0f);
        CHECK(
            hipMemcpy(scale_a, ones.data(), sizeof(float) * (K / 128) * M, hipMemcpyHostToDevice));
        CHECK(hipMemcpy(
            scale_b, ones.data(), sizeof(float) * (K / 128) * (N / 128), hipMemcpyHostToDevice));
    }
    ~Gemm()
    {
        for(void* p : {static_cast<void*>(a),
                       static_cast<void*>(b),
                       static_cast<void*>(c),
                       static_cast<void*>(scale_a),
                       static_cast<void*>(scale_b)})
            CHECK(hipFree(p));
    }

    int blocks = 0;  ///< One per WGP.

    /// The kernel is a realistic load, not a functional GEMM. This only checks
    /// that the persistent loop wrote every tile once: with uniform inputs, all
    /// outputs are equal and nonzero.
    bool verify() const
    {
        std::vector<float16> host(size_t{M} * N);
        CHECK(hipMemcpy(host.data(), c, sizeof(float16) * host.size(), hipMemcpyDeviceToHost));
        const float first = static_cast<float>(host[0]);
        size_t      bad   = 0;
        for(const auto& value : host)
            bad += static_cast<float>(value) != first;
        if(bad || first == 0.0f)
            std::printf("GEMM: %zu outputs differ from c[0,0] = %g\n", bad, first);
        return bad == 0 && first != 0.0f;
    }

    void launch(hipStream_t stream) const
    {
        const dim3 block(TBLOCK, 32, 1);
        fp8_gemm_kernel<4><<<blocks, block, 0, stream>>>(a, b, c, scale_a, scale_b, M, N, K);
    }
};

int
main(int argc, char** argv)
{
    const int n              = argc > 1 ? positive_argument(argv[1]) : 1 << 20;
    const int graph_launches = argc > 2 ? positive_argument(argv[2]) : 4;

    hipDeviceProp_t prop{};
    CHECK(hipGetDeviceProperties(&prop, 0));
    // Two blocks per WGP; the dynamic LDS reservation keeps a third one out.
    const int blocks = 2 * prop.multiProcessorCount;
    if(n > INT_MAX - blocks * Threads)
    {
        std::fprintf(stderr, "input exceeds the kernel index range\n");
        return 2;
    }
    const size_t reserve = prop.sharedMemPerBlock - 4096;  // Leave room for static LDS.

    std::vector<float> host(n);
    float *            input, *smooth, *copy, *partial;
    CHECK(hipMalloc(&input, sizeof(float) * n));
    CHECK(hipMalloc(&smooth, sizeof(float) * n));
    CHECK(hipMalloc(&copy, sizeof(float) * n));
    CHECK(hipMalloc(&partial, sizeof(float) * blocks));
    std::vector<float> partial_host(blocks);

    hipStream_t main_stream, side_stream;
    CHECK(hipStreamCreate(&main_stream));
    CHECK(hipStreamCreate(&side_stream));
    hipEvent_t generated;
    CHECK(hipEventCreate(&generated));
    Gemm gemm;
    gemm.blocks = prop.multiProcessorCount;

    // Eager phase: generate, then two independent consumers on two streams.
    generate<<<blocks, Threads, reserve, main_stream>>>(input, n, 1234);
    CHECK(hipEventRecord(generated, main_stream));
    CHECK(hipStreamWaitEvent(side_stream, generated, 0));
    CHECK(hipMemcpyAsync(copy, input, sizeof(float) * n, hipMemcpyDeviceToDevice, side_stream));
    scale<<<blocks, Threads, reserve, side_stream>>>(copy, n, 2.0f);
    stencil<<<blocks, Threads, reserve, main_stream>>>(input, smooth, n);
    imbalanced_reduce<<<blocks, Threads, reserve, main_stream>>>(smooth, partial, n);
    CHECK(hipGetLastError());

    // Graph phase: capture stencil -> reduce -> GEMM -> copy-back and launch it repeatedly.
    hipGraph_t     graph;
    hipGraphExec_t exec;
    CHECK(hipStreamBeginCapture(main_stream, hipStreamCaptureModeGlobal));
    stencil<<<blocks, Threads, reserve, main_stream>>>(input, smooth, n);
    imbalanced_reduce<<<blocks, Threads, reserve, main_stream>>>(smooth, partial, n);
    gemm.launch(main_stream);
    CHECK(hipMemcpyAsync(
        partial_host.data(), partial, sizeof(float) * blocks, hipMemcpyDeviceToHost, main_stream));
    CHECK(hipStreamEndCapture(main_stream, &graph));
    CHECK(hipGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
    for(int i = 0; i < graph_launches; ++i)
        CHECK(hipGraphLaunch(exec, main_stream));
    CHECK(hipStreamSynchronize(main_stream));
    CHECK(hipStreamSynchronize(side_stream));

    // Check: the reduction equals the host sum of the smoothed data, and the
    // scaled copy is twice the input.
    std::vector<float> smooth_host(n), copy_host(n);
    CHECK(hipMemcpy(host.data(), input, sizeof(float) * n, hipMemcpyDeviceToHost));
    CHECK(hipMemcpy(smooth_host.data(), smooth, sizeof(float) * n, hipMemcpyDeviceToHost));
    CHECK(hipMemcpy(copy_host.data(), copy, sizeof(float) * n, hipMemcpyDeviceToHost));
    double expected = 0, total = 0;
    for(float v : smooth_host)
        expected += v;
    for(float v : partial_host)
        total += v;
    bool ok = std::fabs(total - expected) <= 1e-3 * std::fabs(expected);
    for(int i = 0; i < n && ok; ++i)
        ok = copy_host[i] == 2.0f * host[i];
    ok = ok && gemm.verify();

    CHECK(hipGraphExecDestroy(exec));
    CHECK(hipGraphDestroy(graph));
    CHECK(hipEventDestroy(generated));
    CHECK(hipStreamDestroy(side_stream));
    CHECK(hipStreamDestroy(main_stream));
    for(float* p : {input, smooth, copy, partial})
        CHECK(hipFree(p));

    std::printf("%s: n=%d blocks=%d lds_reserve=%zu graph_launches=%d sum=%.3f\n",
                ok ? "PASSED" : "FAILED",
                n,
                blocks,
                reserve,
                graph_launches,
                total);
    return ok ? 0 : 1;
}
