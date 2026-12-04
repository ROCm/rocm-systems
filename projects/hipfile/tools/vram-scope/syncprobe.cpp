// Dumps the rounds of the clock handshake
#include <hip/hip_runtime.h>
#include <atomic>
#include <cstdio>
#include <cstdint>
#include <ctime>
#include <new>
#include <vector>
#include <algorithm>
constexpr uint32_t SYNC_STOP{UINT32_MAX};
struct Sync {
    alignas(64) uint32_t ping;
    alignas(64) uint32_t pong;
    uint64_t before;
    uint64_t after;
    uint64_t loads;
    uint64_t entry;
};
static __global__ void
answerPings(Sync *sync)
{
    for (uint32_t round{1};; round++) {
        const uint64_t entry{__builtin_readsteadycounter()};
        uint64_t       before_last_old{entry};
        uint64_t       before{entry};
        uint64_t       after{};
        uint64_t       loads{0};
        for (;;) {
            const uint32_t ping{__hip_atomic_load(&sync->ping, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM)};
            if (ping == SYNC_STOP)
                return;
            after = __builtin_readsteadycounter();
            loads++;
            if (ping == round)
                break;
            before_last_old = before;
            before          = after;
        }
        sync->before = before_last_old;
        sync->after  = after;
        sync->loads  = loads;
        sync->entry  = entry;
        __hip_atomic_store(&sync->pong, round, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
    }
}
static int64_t
cpuNow()
{
    timespec t{};
    clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec * 1000000000LL + t.tv_nsec;
}
int
main(int argc, char **argv)
{
    const int64_t spin{argc > 1 ? atoll(argv[1]) : 2000};
    void         *mem{};
    hipStream_t   stream{};
    if (hipHostMalloc(&mem, sizeof(Sync), hipHostMallocCoherent) != hipSuccess)
        return 2;
    if (hipStreamCreateWithFlags(&stream, hipStreamNonBlocking) != hipSuccess)
        return 2;
    Sync *sync{new (mem) Sync{}};
    answerPings<<<1, 1, 0, stream>>>(sync);
    struct R {
        int64_t  cb, ca, cp;
        uint64_t gb, ga, loads, entry;
    };
    std::vector<R> rounds;
    for (uint32_t round{1}; round <= 2000; round++) {
        const int64_t until{cpuNow() + spin};
        while (cpuNow() < until) {
        }
        R r{};
        r.cb = cpuNow();
        std::atomic_ref<uint32_t>{sync->ping}.store(round, std::memory_order_seq_cst);
        r.ca = cpuNow();
        while (std::atomic_ref<uint32_t>{sync->pong}.load(std::memory_order_acquire) != round) {
        }
        r.cp    = cpuNow();
        r.gb    = sync->before;
        r.ga    = sync->after;
        r.loads = sync->loads;
        r.entry = sync->entry;
        rounds.push_back(r);
    }
    std::atomic_ref<uint32_t>{sync->ping}.store(SYNC_STOP);
    (void)hipStreamSynchronize(stream);
    const R     &z{rounds[0]};
    const double tick{double(rounds.back().ca - z.ca) / double(rounds.back().ga - z.ga)};
    printf("tick %.6f ns over %.2f ms\n", tick, (rounds.back().ca - z.ca) / 1e6);
    printf("round  cpu_before  store_ns  pong_after_store  | gpu_entry  gpu_before  gpu_after  (ns, same "
           "origin by first round)  loads | low  high\n");
    double lo{-1e30}, hi{1e30};
    for (size_t i{0}; i < rounds.size(); i++) {
        const R     &r{rounds[i]};
        const double low{double(r.cb - z.cb) - double(r.ga - z.ga) * tick};
        const double high{double(r.ca - z.cb) - double(r.gb - z.ga) * tick};
        lo = std::max(lo, low);
        hi = std::min(hi, high);
        if (i < 12 || i % 250 == 0)
            printf("%5zu %10ld %8ld %10ld | %10.0f %10.0f %10.0f  %5lu | %8.0f %8.0f\n", i, r.cb - z.cb,
                   r.ca - r.cb, r.cp - r.ca, double(int64_t(r.entry - z.ga)) * tick,
                   double(int64_t(r.gb - z.ga)) * tick, double(int64_t(r.ga - z.ga)) * tick, r.loads, low,
                   high);
    }
    std::vector<double> rt, gw;
    for (const R &r : rounds) {
        rt.push_back(double(r.cp - r.ca));
        gw.push_back(double(r.ga - r.gb) * tick);
    }
    std::sort(rt.begin(), rt.end());
    std::sort(gw.begin(), gw.end());
    printf("pong after store: min %.0f median %.0f ns; gpu window (after-before): min %.0f median %.0f max "
           "%.0f ns\n",
           rt[0], rt[rt.size() / 2], gw[0], gw[gw.size() / 2], gw.back());
    printf("intersection: low %.0f high %.0f width %.0f ns\n", lo, hi, hi - lo);
    return 0;
}
