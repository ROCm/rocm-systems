/*
Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.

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

// Standalone microbenchmark: sub-block ("warp span") barrier on gfx1250, with switchable patterns
// that mimic the span usage of the hierarchical symmetric kernels.
//
//   SW : RCCL's ncclCoopWarpSpan::sync() on AMD -- sense-reversing counter in LDS, one lane per wave
//        spins with s_sleep (same structure as src/include/nccl_device/coop.h).
//   HW : gfx1250 named workgroup barrier (s_barrier_join / s_barrier_signal_var / s_barrier_wait),
//        as in ncclSymkWarpSpan (src/device/symmetric/symk.cuh).
//
// A block's warps are split into spans (one barrier id each). Every "round" a span does
// syncs[span] times { `work` 16 B stores per thread; span barrier }. The spans run independently
// (the real kernels couple them through global flags, which this does not model), so the kernel time
// per round is set by the span that has the most barrier + work time.
//
// Patterns (span splits use the real kernels' formulas for 8 ranks, scaleIn=2, scaleUp=4):
//   ag        2 equal spans (pusher/forwarder),            syncs {1,1}    all_gather.cuh agHierPush
//   rs        2 spans (sender/finisher, uneven split),     syncs {3,2}    reduce_scatter.cuh hier RS
//   ar        3 spans (send/finish/forward, uneven split), syncs {3,4,1}  all_reduce.cuh, pipeline on
//   ar-nopipe 1 span of every warp,                        syncs {8}      all_reduce.cuh, pipeline off
//   custom    --spans a,b,c --syncs x,y,z
//
// Build: make   (or: hipcc -x hip --offload-arch=gfx1250 -O3 span_barrier_bench.cc -o span_barrier_bench)
// Usage: span_barrier_bench [--pattern ag|rs|ar|ar-nopipe|tree|ring|all|custom] [--flavor auto|sym|prims|prims-full|prims-lds|prims-wait] [--warps 8,16] [--work 0,8,64]
//                           [--blocks N] [--rounds N] [--reps N] [--dev N] [--spans a,b,c --syncs x,y,z]

#include "span_barrier_bench.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#define CHECK(x) do { hipError_t _hip_err = (x); if (_hip_err != hipSuccess) { \
  fprintf(stderr, "%s:%d %s\n", __FILE__, __LINE__, hipGetErrorString(_hip_err)); exit(1); } } while (0)

// Check=true publishes each wave's sync count in LDS and verifies, after every barrier, that every
// wave of the span has reached it. Timing runs use Check=false so the checker adds no cost.
template <int M, bool Check, int F>
__global__ void kern(Pattern p, int rounds, int work, uint4* gbuf, uint32_t* errors, const uint32_t* abortFlag) {
  __shared__ SwSlot slots[kMaxSpans];
  __shared__ uint64_t pctr[kMaxSpans];
  __shared__ volatile uint32_t seen[64];
  uint64_t pnext = 0;
  const int w = threadIdx.x / WARP;
  const bool lane0 = (threadIdx.x % WARP) == 0;

  int id = -1, w0 = 0, nw = 0;
  for (int s = 0, acc = 0; s < p.nSpans; s++) {
    if (w >= acc && w < acc + p.warps[s]) { id = s; w0 = acc; nw = p.warps[s]; }
    acc += p.warps[s];
  }

  if (threadIdx.x < kMaxSpans) { slots[threadIdx.x].arrive = 0; slots[threadIdx.x].sense = 0; pctr[threadIdx.x] = 0; }
  if (threadIdx.x < 32) {
    for (int b = 0; b < kMaxSpans; b++) __builtin_amdgcn_s_barrier_init(namedBar(b), 1);
  }
  if (threadIdx.x < 64) seen[threadIdx.x] = 0;
  __syncthreads();
  if (id < 0) return;  // warps beyond the pattern's spans

  uint4* my = gbuf + size_t(blockIdx.x) * blockDim.x * kStoreWindow + threadIdx.x;
  const int nSyncs = p.syncs[id];
  uint32_t cnt = 0, bad = 0;
  for (int r = 0; r < rounds; r++) {
    for (int k = 0; k < nSyncs; k++) {
      for (int j = 0; j < work; j++) my[(j & (kStoreWindow - 1)) * blockDim.x] = make_uint4(r, k, j, cnt);
      ++cnt;
      if (Check && lane0) seen[w] = cnt;
      if constexpr (F == F_SYM) {
        if constexpr (M == SW) swSync(slots, id, nw);
        else hwSync(id, nw);
      } else {
        if constexpr (M == SW) primsSwSync<F>(&pctr[id], pnext, nw, abortFlag);
        else primsHwSync<F>(id, nw);
      }
      if (Check && lane0) {
        for (int q = w0; q < w0 + nw; q++) bad += (seen[q] < cnt);
      }
    }
  }
  if (Check && bad) atomicAdd(errors, bad);
}

struct Result { double nsRound; bool ok; uint32_t errs; };

template <int M, int F>
static Result run(const Pattern& p, int nWarps, int blocks, int rounds, int reps, int work, uint4* gbuf,
                  uint32_t* err, const uint32_t* abortFlag) {
  const int threads = nWarps * WARP;
  hipEvent_t a, b;
  CHECK(hipEventCreate(&a)); CHECK(hipEventCreate(&b));
  // Correctness pass (checker on), shorter.
  CHECK(hipMemset(err, 0, 4));
  kern<M, true, F><<<blocks, threads>>>(p, std::max(rounds / 20, 50), work, gbuf, err, abortFlag);
  CHECK(hipDeviceSynchronize());
  uint32_t e; CHECK(hipMemcpy(&e, err, 4, hipMemcpyDeviceToHost));

  kern<M, false, F><<<blocks, threads>>>(p, 200, work, gbuf, err, abortFlag);  // warmup
  CHECK(hipDeviceSynchronize());
  std::vector<float> ts;
  for (int r = 0; r < reps; r++) {
    CHECK(hipEventRecord(a));
    kern<M, false, F><<<blocks, threads>>>(p, rounds, work, gbuf, err, abortFlag);
    CHECK(hipEventRecord(b));
    CHECK(hipEventSynchronize(b));
    float ms; CHECK(hipEventElapsedTime(&ms, a, b));
    ts.push_back(ms);
  }
  std::sort(ts.begin(), ts.end());
  CHECK(hipEventDestroy(a)); CHECK(hipEventDestroy(b));
  return {ts[ts.size() / 2] * 1e6 / rounds, e == 0, e};
}

static std::vector<int> parseList(const char* s) {
  std::vector<int> v;
  for (const char* c = s; *c;) {
    v.push_back(atoi(c));
    while (*c && *c != ',') c++;
    if (*c == ',') c++;
  }
  return v;
}

static int clampi(int x, int lo, int hi) { return std::min(std::max(x, lo), hi); }

// Span splits follow the kernels' own formulas (8 ranks DPX: scaleIn=2, scaleUp=4, nPeers=3).
static bool makePattern(const std::string& name, int n, const std::vector<int>& cSpans,
                        const std::vector<int>& cSyncs, Pattern* p) {
  memset(p, 0, sizeof(*p));
  if (name == "ag") {
    p->nSpans = 2; p->warps[0] = n / 2; p->warps[1] = n - n / 2; p->syncs[0] = 1; p->syncs[1] = 1;
  } else if (name == "rs") {
    int sendReads = 2 * 3, allReads = sendReads + 2 + 3;
    int nSend = clampi((2 * n * sendReads + allReads) / (2 * allReads), 1, n - 1);
    p->nSpans = 2; p->warps[0] = nSend; p->warps[1] = n - nSend; p->syncs[0] = 3; p->syncs[1] = 2;
  } else if (name == "ar") {
    int sendW = (2 + 1) * 3, finishW = 2 * (2 + 4) - 1, fwdW = 2 * 3, allW = sendW + finishW + fwdW;
    int nSend = clampi((2 * n * sendW + allW) / (2 * allW), 1, n - 2);
    int nFwd = clampi((2 * n * fwdW + allW) / (2 * allW), 1, n - nSend - 1);
    p->nSpans = 3; p->warps[0] = nSend; p->warps[1] = n - nSend - nFwd; p->warps[2] = nFwd;
    p->syncs[0] = 3; p->syncs[1] = 4; p->syncs[2] = 1;
  } else if (name == "ar-nopipe") {
    p->nSpans = 1; p->warps[0] = n; p->syncs[0] = 8;
  } else if (name == "tree") {
    // Classic prims tree split (all_reduce.h runTreeSplit): two groups, split on whole waves.
    // Two barriers per group per step (Simple: step start + post), one for LL/LL128 (use --syncs to change).
    p->nSpans = 2; p->warps[0] = n / 2; p->warps[1] = n - n / 2;
    p->syncs[0] = cSyncs.size() > 0 ? cSyncs[0] : 2; p->syncs[1] = cSyncs.size() > 1 ? cSyncs[1] : p->syncs[0];
  } else if (name == "ring") {
    // Classic prims ring: one group owns the whole block, so both sides compile to s_barrier (control).
    p->nSpans = 1; p->warps[0] = n; p->syncs[0] = cSyncs.size() > 0 ? cSyncs[0] : 2;
  } else if (name == "custom") {
    if (cSpans.empty() || cSpans.size() != cSyncs.size() || (int)cSpans.size() > kMaxSpans) {
      fprintf(stderr, "custom needs --spans and --syncs of equal length <= %d\n", kMaxSpans); return false;
    }
    int sum = 0;
    for (size_t i = 0; i < cSpans.size(); i++) { p->warps[i] = cSpans[i]; p->syncs[i] = cSyncs[i]; sum += cSpans[i]; }
    p->nSpans = (int)cSpans.size();
    if (sum > n) { fprintf(stderr, "custom spans use %d warps, block has %d\n", sum, n); return false; }
  } else {
    fprintf(stderr, "unknown pattern %s\n", name.c_str()); return false;
  }
  return true;
}

static std::string fmt(const int* v, int n) {
  std::string s;
  for (int i = 0; i < n; i++) s += (i ? "," : "") + std::to_string(v[i]);
  return s;
}

int main(int argc, char** argv) {
  std::string pattern = "all", flavorArg = "auto";
  std::vector<int> warpsList = {8, 16}, workList = {0, 8, 64}, cSpans, cSyncs;
  int blocks = 0, rounds = 20000, reps = 7, dev = 0;
  for (int i = 1; i < argc; i++) {
    auto is = [&](const char* f) { return !strcmp(argv[i], f) && i + 1 < argc; };
    if (is("--pattern")) pattern = argv[++i];
    else if (is("--flavor")) flavorArg = argv[++i];  // auto|sym|prims-full|prims-lds|prims-wait|prims
    else if (is("--warps")) warpsList = parseList(argv[++i]);
    else if (is("--work")) workList = parseList(argv[++i]);
    else if (is("--blocks")) blocks = atoi(argv[++i]);
    else if (is("--rounds")) rounds = atoi(argv[++i]);
    else if (is("--reps")) reps = atoi(argv[++i]);
    else if (is("--dev")) dev = atoi(argv[++i]);
    else if (is("--spans")) cSpans = parseList(argv[++i]);
    else if (is("--syncs")) cSyncs = parseList(argv[++i]);
    else { fprintf(stderr, "bad arg %s\n", argv[i]); return 1; }
  }
  CHECK(hipSetDevice(dev));
  hipDeviceProp_t prop; CHECK(hipGetDeviceProperties(&prop, dev));
  if (blocks <= 0) blocks = prop.multiProcessorCount;
  printf("%s (%s), %d CUs; blocks=%d rounds=%d reps=%d (median)\n", prop.name, prop.gcnArchName,
         prop.multiProcessorCount, blocks, rounds, reps);

  uint4* gbuf; uint32_t* err; uint32_t* abortFlag;
  CHECK(hipMalloc(&gbuf, size_t(blocks) * 1024 * kStoreWindow * sizeof(uint4)));
  CHECK(hipMalloc(&err, 4));
  CHECK(hipMalloc(&abortFlag, 4));
  CHECK(hipMemset(abortFlag, 0, 4));

  std::vector<std::string> names;
  if (pattern == "all") names = {"ag", "rs", "ar", "ar-nopipe", "tree", "ring"};
  else names = {pattern};

  printf("\n%-10s %-10s %5s %-10s %-7s %4s | %10s %10s | %9s %7s | %s\n", "pattern", "flavor", "warps", "span-warps",
         "syncs", "work", "SW ns/rnd", "HW ns/rnd", "saved ns", "saved%", "check");
  for (auto& name : names) {
    const bool primsPattern = (name == "tree" || name == "ring");
    std::vector<int> flavors;
    if (flavorArg == "auto") flavors = primsPattern ? std::vector<int>{F_PRIMS_FULL, F_PRIMS_LDS, F_PRIMS_WAIT}
                                                    : std::vector<int>{F_SYM};
    else if (flavorArg == "prims") flavors = {F_PRIMS_FULL, F_PRIMS_LDS, F_PRIMS_WAIT};
    else {
      int f = -1;
      for (int i = 0; i < 4; i++) if (flavorArg == kFlavorName[i]) f = i;
      if (f < 0) { fprintf(stderr, "unknown flavor %s\n", flavorArg.c_str()); return 1; }
      flavors = {f};
    }
    for (int f : flavors) {
      for (int n : warpsList) {
        if (n > 32 || n < 2) continue;
        Pattern p;
        if (!makePattern(name, n, cSpans, cSyncs, &p)) return 1;
        for (int work : workList) {
          Result sw, hw;
          switch (f) {
            case F_SYM:        sw = run<SW, F_SYM>(p, n, blocks, rounds, reps, work, gbuf, err, abortFlag);
                               hw = run<HW, F_SYM>(p, n, blocks, rounds, reps, work, gbuf, err, abortFlag); break;
            case F_PRIMS_FULL: sw = run<SW, F_PRIMS_FULL>(p, n, blocks, rounds, reps, work, gbuf, err, abortFlag);
                               hw = run<HW, F_PRIMS_FULL>(p, n, blocks, rounds, reps, work, gbuf, err, abortFlag); break;
            case F_PRIMS_LDS:  sw = run<SW, F_PRIMS_LDS>(p, n, blocks, rounds, reps, work, gbuf, err, abortFlag);
                               hw = run<HW, F_PRIMS_LDS>(p, n, blocks, rounds, reps, work, gbuf, err, abortFlag); break;
            default:           sw = run<SW, F_PRIMS_WAIT>(p, n, blocks, rounds, reps, work, gbuf, err, abortFlag);
                               hw = run<HW, F_PRIMS_WAIT>(p, n, blocks, rounds, reps, work, gbuf, err, abortFlag); break;
          }
          printf("%-10s %-10s %5d %-10s %-7s %4d | %10.1f %10.1f | %9.1f %6.1f%% | %s\n", name.c_str(), kFlavorName[f], n,
                 fmt(p.warps, p.nSpans).c_str(), fmt(p.syncs, p.nSpans).c_str(), work, sw.nsRound, hw.nsRound,
                 sw.nsRound - hw.nsRound, 100.0 * (sw.nsRound - hw.nsRound) / sw.nsRound,
                 (sw.ok && hw.ok) ? "ok" : ("** FAILED sw=" + std::to_string(sw.errs) + " hw=" + std::to_string(hw.errs) + " **").c_str());
          fflush(stdout);
        }
      }
    }
  }
  return 0;
}
