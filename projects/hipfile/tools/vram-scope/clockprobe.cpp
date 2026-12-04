// Probe: rate of the GPU's steady counter and cycle counter, and the cost of loads
#include <hip/hip_runtime.h>
#include <chrono>
#include <cstdio>
#include <cstdint>
#include <thread>
#include <atomic>

struct Out {
    alignas(64) uint64_t steady;
    uint64_t cycles;
    alignas(64) uint32_t seq;
    alignas(64) uint32_t stop;
    alignas(64) uint64_t load_ticks_vram_atomic;
    uint64_t load_ticks_vram_plain;
    uint64_t load_ticks_host;
    uint64_t min_delta;
    uint64_t back_to_back[8];
};

static __global__ void
probe(Out *out, const uint32_t *vram)
{
    // back-to-back reads of the steady counter
    for (int i = 0; i < 8; i++)
        out->back_to_back[i] = __builtin_readsteadycounter();
    uint64_t t0  = __builtin_readsteadycounter();
    uint32_t sum = 0;
    for (int i = 0; i < 100000; i++)
        sum += __hip_atomic_load(vram + (i & 1023), __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
    uint64_t t1 = __builtin_readsteadycounter();
    for (int i = 0; i < 100000; i++) {
        __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "");
        sum += vram[i & 1023];
    }
    uint64_t t2 = __builtin_readsteadycounter();
    for (int i = 0; i < 10000; i++)
        sum += __hip_atomic_load(&out->stop, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
    uint64_t t3                 = __builtin_readsteadycounter();
    out->load_ticks_vram_atomic = t1 - t0;
    out->load_ticks_vram_plain  = t2 - t1;
    out->load_ticks_host        = t3 - t2;
    out->min_delta              = sum;
    for (uint32_t seq = 1;; seq++) {
        out->steady = __builtin_readsteadycounter();
        out->cycles = __builtin_readcyclecounter();
        __hip_atomic_store(&out->seq, seq, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
        if (__hip_atomic_load(&out->stop, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM))
            return;
    }
}

int
main()
{
    void       *host = nullptr, *vram = nullptr;
    hipStream_t stream;
    if (hipHostMalloc(&host, sizeof(Out), hipHostMallocCoherent) != hipSuccess)
        return 2;
    if (hipExtMallocWithFlags(&vram, 4096, hipDeviceMallocUncached) != hipSuccess)
        return 2;
    hipMemset(vram, 0, 4096);
    hipDeviceSynchronize();
    hipStreamCreateWithFlags(&stream, hipStreamNonBlocking);
    Out *out = new (host) Out{};
    probe<<<1, 1, 0, stream>>>(out, (const uint32_t *)vram);
    auto wait = [&] {
        uint32_t s = std::atomic_ref<uint32_t>{out->seq}.load();
        while (std::atomic_ref<uint32_t>{out->seq}.load() == s) {
        }
    };
    wait();
    wait();
    auto     c0 = std::chrono::steady_clock::now();
    uint64_t s0 = out->steady, y0 = out->cycles;
    uint32_t q0 = out->seq;
    std::this_thread::sleep_for(std::chrono::seconds(2));
    wait();
    auto     c1 = std::chrono::steady_clock::now();
    uint64_t s1 = out->steady, y1 = out->cycles;
    uint32_t q1  = out->seq;
    double   sec = std::chrono::duration<double>(c1 - c0).count();
    printf("steady counter: %.3f MHz (raw %#lx)\n", (s1 - s0) / sec / 1e6, s1);
    printf("cycle counter:  %.3f MHz (raw %#lx)\n", (y1 - y0) / sec / 1e6, y1);
    printf("loop rate: %.0f iterations/s\n", (q1 - q0) / sec);
    printf("back-to-back steady reads:");
    for (int i = 0; i < 8; i++)
        printf(" %lu", out->back_to_back[i] - out->back_to_back[0]);
    printf("\nticks per load: vram atomic %.2f, vram fence+plain %.2f, host atomic %.2f\n",
           out->load_ticks_vram_atomic / 1e5, out->load_ticks_vram_plain / 1e5, out->load_ticks_host / 1e4);
    std::atomic_ref<uint32_t>{out->stop}.store(1);
    hipStreamSynchronize(stream);
    return 0;
}
