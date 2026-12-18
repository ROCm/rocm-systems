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

/**
 * @file reduceOpBench.cpp
 *
 * Probe FP8 hardware intrinsics on each GPU.
 *
 * Default mode discovers builtins from the installed ROCm/LLVM BuiltinsAMDGPU
 * database (via gen_auto_probe.py → fp8_auto_probe.h) and reports whether each
 * is invocable on the compiled GPU target.
 *
 * Optional -f/--functional runs the hand-written execute+sanity suite in
 * fp8_probe.h for deeper validation of known reduction paths.
 *
 * Optional -b/--bench times each FP8 reduce path in reduceOpPerf.h and reports
 * which one the hardware runs fastest.
 */

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <string>
#include <vector>

#include <hip/hip_runtime.h>
#include <hip/hip_version.h>

#include "fp8_auto_probe.h"
#include "fp8_probe.h"
#include "reduceOpPerf.h"

#define HIPCHECK(cmd)                                                          \
  do {                                                                         \
    hipError_t err = (cmd);                                                    \
    if (err != hipSuccess) {                                                   \
      std::cerr << "HIP error " << hipGetErrorString(err) << " at " << __FILE__ \
                << ":" << __LINE__ << "\n";                                    \
      std::exit(1);                                                            \
    }                                                                          \
  } while (0)

struct IntrinsicInfo {
  Fp8HwIntrinsic id;
  const char* name;
  const char* desc;
};

// Benchmark shape. Threads and blocks-per-CU are sized to saturate the device;
// iters controls how long each timed launch runs.
static const int kDefaultIters = 2048;
static const int kBenchThreads = 256;
static const int kBlocksPerCu = 8;
static const int kBenchWarmup = 2;
static const int kBenchReps = 7;

static void printUsage(const char* prog) {
  std::printf(
      "Usage: %s [-d DEVICE] [-a] [-f] [-b] [-i] [--op OP] [--iters N] [-h]\n"
      "\n"
      "Probe FP8 hardware intrinsics on each GPU. Three modes answer three\n"
      "questions: what the toolchain can emit here, what executes correctly,\n"
      "and what is fastest.\n"
      "\n"
      "Running with no mode flag benchmarks. Naming any mode runs exactly the\n"
      "ones you name, so the flags combine freely.\n"
      "\n"
      "MODES\n"
      "  -b, --benchmark   Time each reduce path and rank by throughput.\n"
      "                    This is the default when no mode is given.\n"
      "                    Operands stay in registers, so the figure is\n"
      "                    conversion throughput, not memory bandwidth.\n"
      "                    Paths this GPU cannot run are listed as [n/a].\n"
      "  -a, --availability\n"
      "                    Which FP8/BF8 builtins are invocable, via\n"
      "                    __builtin_amdgcn_is_invocable(). The list is\n"
      "                    auto-discovered from the installed Clang, so it\n"
      "                    tracks the toolchain. Nothing is executed.\n"
      "                      [yes]  invocable for this offload target\n"
      "                      [n/a]  known to the toolchain, not this GPU\n"
      "  -f, --functional  Execute each path and check the result.\n"
      "                      [yes]  ran and matched\n"
      "                      [fail] ran and was wrong\n"
      "                      [n/a]  not invocable here\n"
      "\n"
      "OPTIONS\n"
      "  -d DEVICE         Probe one GPU by index (default: every visible GPU)\n"
      "  -i, --info        Under each benchmarked row, print what the path\n"
      "                    does and the builtins it calls. Both describe the\n"
      "                    source, so neither goes stale on new hardware.\n"
      "      --op OP       Which reduce operation to time:\n"
      "                      sum   packed add\n"
      "                      min   packed minimum\n"
      "                      max   packed maximum\n"
      "                      all   every operation (default)\n"
      "                    Each operation is ranked on its own, since a sum\n"
      "                    and a min do different work.\n"
      "      --iters N     Inner-loop iterations per thread (default %d).\n"
      "                    Throughput is flat in N; raise it to shrink launch\n"
      "                    overhead, lower it for a quick pass.\n"
      "  -h, --help        Show this help\n"
      "\n"
      "EXAMPLES\n"
      "  ./reduceOpBench                   every GPU, benchmark\n"
      "  ./reduceOpBench -d 0              one GPU, benchmark\n"
      "  ./reduceOpBench -d 0 --op min     one GPU, time the min paths\n"
      "  ./reduceOpBench -d 0 --op min -i  same, with the code path per row\n"
      "  ./reduceOpBench -a                every GPU, availability only\n"
      "  ./reduceOpBench -a -f             availability and correctness, no\n"
      "                                    timing\n"
      "  ./reduceOpBench -d 0 -a -f -b     one GPU, all three modes\n"
      "\n"
      "BUILD-TIME KNOBS (see the Makefile)\n"
      "  ROCM_PATH         ROCm install to read builtins from (default\n"
      "                    /opt/rocm)\n"
      "  AUTO_CATEGORIES   Builtin categories to probe: cvt (default), mfma,\n"
      "                    wmma, dot, other, all\n"
      "  make regen        Rebuild the builtin list after a ROCm change\n",
      prog, kDefaultIters);
}

static void probeAuto(int device) {
  HIPCHECK(hipSetDevice(device));

  Fp8AutoProbeResult hResult{};
  Fp8AutoProbeResult* dResult = nullptr;
  HIPCHECK(hipMalloc(&dResult, sizeof(Fp8AutoProbeResult)));
  hipLaunchKernelGGL(fp8AutoProbeKernel, dim3(1), dim3(1), 0, 0, dResult);
  HIPCHECK(hipDeviceSynchronize());
  HIPCHECK(hipMemcpy(&hResult, dResult, sizeof(Fp8AutoProbeResult),
                     hipMemcpyDeviceToHost));
  HIPCHECK(hipFree(dResult));

  hipDeviceProp_t prop;
  HIPCHECK(hipGetDeviceProperties(&prop, device));

  std::printf("================================================================\n");
  std::printf("GPU %d: %s (%s)\n", device, prop.name, prop.gcnArchName);
  std::printf("Auto-discovered from BuiltinsAMDGPU (%d builtins)\n\n",
              FP8_AUTO_NUM_INTRINSICS);

  // Prefer the toolchain's target-feature string; binary extraction cannot
  // recover it, so fall back to the name-derived group.
  auto keyOf = [](int i) {
    const Fp8AutoBuiltin& b = kFp8AutoBuiltins[i];
    return std::strcmp(b.feature, "unknown") ? b.feature : b.group;
  };
  const bool haveFeatures = std::strcmp(kFp8AutoBuiltins[0].feature, "unknown");

  std::vector<std::string> groups;
  for (int i = 0; i < FP8_AUTO_NUM_INTRINSICS; ++i) {
    const char* key = keyOf(i);
    bool seen = false;
    for (const auto& g : groups) {
      if (g == key) {
        seen = true;
        break;
      }
    }
    if (!seen) groups.emplace_back(key);
  }

  int nYes = 0, nNa = 0;
  for (const auto& group : groups) {
    std::printf("%s: %s\n", haveFeatures ? "Feature" : "Group", group.c_str());
    for (int i = 0; i < FP8_AUTO_NUM_INTRINSICS; ++i) {
      if (group != keyOf(i)) continue;
      const char* st = hResult.invocable[i] ? "yes" : "n/a ";
      if (hResult.invocable[i])
        ++nYes;
      else
        ++nNa;
      std::printf("  [%s] %-40s  (%s)\n", st, kFp8AutoBuiltins[i].name,
                  kFp8AutoBuiltins[i].category);
    }
    std::printf("\n");
  }
  std::printf("Summary: %d yes, %d n/a\n\n", nYes, nNa);
}

static const char* testStatus(const Fp8HwTestResult& t) {
  if (!t.ran) return "n/a ";
  if (t.ok) return "yes";
  return "fail";
}

static void printTestLine(const Fp8ProbeResult& r, Fp8HwIntrinsic id,
                          const char* name, const char* desc) {
  const Fp8HwTestResult& t = r.tests[id];
  std::printf("  [%s] %-32s  %s\n", testStatus(t), name, desc);
}

static void printSection(const Fp8ProbeResult& r, const char* title,
                         const IntrinsicInfo* items, int n) {
  std::printf("%s\n", title);
  for (int i = 0; i < n; ++i)
    printTestLine(r, items[i].id, items[i].name, items[i].desc);
  std::printf("\n");
}

static void probeFunctional(int device) {
  HIPCHECK(hipSetDevice(device));

  Fp8ProbeResult hResult{};
  Fp8ProbeResult* dResult = nullptr;
  HIPCHECK(hipMalloc(&dResult, sizeof(Fp8ProbeResult)));
  hipLaunchKernelGGL(fp8ProbeKernel, dim3(1), dim3(1), 0, 0, dResult);
  HIPCHECK(hipDeviceSynchronize());
  HIPCHECK(hipMemcpy(&hResult, dResult, sizeof(Fp8ProbeResult), hipMemcpyDeviceToHost));
  HIPCHECK(hipFree(dResult));

  hipDeviceProp_t prop;
  HIPCHECK(hipGetDeviceProperties(&prop, device));

  std::printf("================================================================\n");
  std::printf("GPU %d: %s (%s) — functional execute+sanity suite\n\n", device,
              prop.name, prop.gcnArchName);

  static const IntrinsicInfo kTypes[] = {
    {HW_HIP_FP8_E4M3, "__hip_fp8_e4m3", "HIP FP8 e4m3 type + host/device convert"},
    {HW_HIP_FP8_E5M2, "__hip_fp8_e5m2", "HIP FP8 e5m2 (bf8) type + convert"},
    {HW_HIP_FP8_E4M3_FNUZ, "__hip_fp8_e4m3_fnuz", "e4m3 fnuz variant"},
    {HW_HIP_FP8_E5M2_FNUZ, "__hip_fp8_e5m2_fnuz", "e5m2 fnuz variant"},
  };

  static const IntrinsicInfo kUpcastE4m3[] = {
    {HW_CVT_PK_F32_FP8, "cvt_pk_f32_fp8", "e4m3/fp8x2 -> packed float32"},
    {HW_CVT_F32_FP8, "v_cvt_f32_fp8", "e4m3 scalar -> float32"},
    {HW_CVT_SCALEF32_PK_F16_FP8, "cvt_scalef32_pk_f16_fp8", "e4m3 -> packed f16 (scalef32)"},
  };

  static const IntrinsicInfo kUpcastE5m2[] = {
    {HW_CVT_PK_F32_BF8, "cvt_pk_f32_bf8", "e5m2/bf8x2 -> packed float32"},
    {HW_CVT_F32_BF8, "v_cvt_f32_bf8", "e5m2 scalar -> float32"},
    {HW_CVT_SCALEF32_PK_F16_BF8, "cvt_scalef32_pk_f16_bf8", "e5m2 -> packed f16 (scalef32)"},
  };

  static const IntrinsicInfo kDowncastE4m3[] = {
    {HW_CVT_PK_FP8_F32, "cvt_pk_fp8_f32", "packed float32 -> e4m3/fp8x2 (RNE)"},
    {HW_CVT_SR_FP8_F32, "cvt_sr_fp8_f32", "float32 -> e4m3 (stochastic rounding)"},
    {HW_CVT_SCALEF32_PK_FP8_F16, "cvt_scalef32_pk_fp8_f16", "packed f16 -> e4m3 (scalef32)"},
  };

  static const IntrinsicInfo kDowncastE5m2[] = {
    {HW_CVT_PK_BF8_F32, "cvt_pk_bf8_f32", "packed float32 -> e5m2/bf8x2 (RNE)"},
    {HW_CVT_SR_BF8_F32, "cvt_sr_bf8_f32", "float32 -> e5m2 (stochastic rounding)"},
    {HW_CVT_SCALEF32_PK_BF8_F16, "cvt_scalef32_pk_bf8_f16", "packed f16 -> e5m2 (scalef32)"},
  };

  static const IntrinsicInfo kArith[] = {
    {HW_V_PK_ADD_F32, "v_pk_add_f32", "packed float32 add"},
    {HW_V_PK_ADD_F16, "v_pk_add_f16", "packed float16 add"},
    {HW_FMED3F, "fmed3f", "float clip / median-of-3"},
  };

  static const IntrinsicInfo kFp8Add[] = {
    {HW_FP8_E4M3_ADD_PK1, "fp8_e4m3_add_pk1", "device add 1+2 via HW path (scalar)"},
    {HW_FP8_E4M3_ADD_PK2, "fp8_e4m3_add_pk2", "device add via HW path (packed fp8x2)"},
    {HW_FP8_E5M2_ADD_PK1, "fp8_e5m2_add_pk1", "device bf8 add 1+2 (scalar)"},
    {HW_FP8_E5M2_ADD_PK2, "fp8_e5m2_add_pk2", "device bf8 add (packed)"},
  };

  printSection(hResult, "FP8 types (HIP)", kTypes, sizeof(kTypes) / sizeof(kTypes[0]));
  printSection(hResult, "Upcast — e4m3", kUpcastE4m3, sizeof(kUpcastE4m3) / sizeof(kUpcastE4m3[0]));
  printSection(hResult, "Upcast — e5m2", kUpcastE5m2, sizeof(kUpcastE5m2) / sizeof(kUpcastE5m2[0]));
  printSection(hResult, "Downcast — e4m3", kDowncastE4m3, sizeof(kDowncastE4m3) / sizeof(kDowncastE4m3[0]));
  printSection(hResult, "Downcast — e5m2", kDowncastE5m2, sizeof(kDowncastE5m2) / sizeof(kDowncastE5m2[0]));
  printSection(hResult, "Arithmetic", kArith, sizeof(kArith) / sizeof(kArith[0]));
  printSection(hResult, "End-to-end FP8 add on GPU", kFp8Add, sizeof(kFp8Add) / sizeof(kFp8Add[0]));
}

struct BenchResult {
  int idx;
  double gelemPerSec;
  double msBest;
};

// Wraps a long explanation under a fixed-width label, keeping continuation
// lines aligned with the first.
static void printWrapped(const char* label, const char* text) {
  const size_t indent = std::strlen(label);
  const size_t width = 78;
  size_t col = indent;
  std::printf("%s", label);
  for (const char* w = text; *w;) {
    const char* end = std::strchr(w, ' ');
    const size_t len = end ? (size_t)(end - w) : std::strlen(w);
    if (col > indent && col + 1 + len > width) {
      std::printf("\n%*s", (int)indent, "");
      col = indent;
    } else if (col > indent) {
      std::printf(" ");
      ++col;
    }
    std::printf("%.*s", (int)len, w);
    col += len;
    w = end ? end + 1 : w + len;
  }
  std::printf("\n");
}

// One newline-separated entry per line, aligned under the label.
static void printLines(const char* label, const char* text) {
  const size_t indent = std::strlen(label);
  std::printf("%s", label);
  for (const char* l = text; *l;) {
    const char* end = std::strchr(l, '\n');
    const size_t len = end ? (size_t)(end - l) : std::strlen(l);
    std::printf("%.*s\n", (int)len, l);
    l = end ? end + 1 : l + len;
    if (*l) std::printf("%*s", (int)indent, "");
  }
}

// opFilter < 0 means every operation.
static void runBench(int device, int iters, int opFilter, bool info) {
  HIPCHECK(hipSetDevice(device));

  hipDeviceProp_t prop;
  HIPCHECK(hipGetDeviceProperties(&prop, device));
  const int blocks = prop.multiProcessorCount * kBlocksPerCu;
  const int threads = kBenchThreads;
  const size_t nThreads = (size_t)blocks * threads;

  // Which paths can this target actually run?
  int hAvail[REDUCE_OP_NUM_VARIANTS] = {};
  int* dAvail = nullptr;
  HIPCHECK(hipMalloc(&dAvail, sizeof(hAvail)));
  hipLaunchKernelGGL(reduceOpAvailKernel, dim3(1), dim3(1), 0, 0, dAvail);
  HIPCHECK(hipDeviceSynchronize());
  HIPCHECK(hipMemcpy(hAvail, dAvail, sizeof(hAvail), hipMemcpyDeviceToHost));
  HIPCHECK(hipFree(dAvail));

  std::vector<uint32_t> hIn(nThreads);
  for (size_t i = 0; i < nThreads; ++i) {
    // Small magnitudes so repeated adds stay in range rather than pinning at inf.
    hIn[i] = 0x38383838u ^ (uint32_t)(i * 2654435761u);
  }

  uint32_t *dIn = nullptr, *dOut = nullptr;
  HIPCHECK(hipMalloc(&dIn, nThreads * sizeof(uint32_t)));
  HIPCHECK(hipMalloc(&dOut, nThreads * sizeof(uint32_t)));
  HIPCHECK(hipMemcpy(dIn, hIn.data(), nThreads * sizeof(uint32_t),
                     hipMemcpyHostToDevice));

  hipEvent_t evStart, evStop;
  HIPCHECK(hipEventCreate(&evStart));
  HIPCHECK(hipEventCreate(&evStop));

  std::printf("================================================================\n");
  std::printf("GPU %d: %s (%s) — reduce-op throughput\n", device, prop.name,
              prop.gcnArchName);
  std::printf("%d CUs, %d blocks x %d threads, %d iters, %d-way ILP\n",
              prop.multiProcessorCount, blocks, threads, iters,
              REDUCE_OP_ILP_WAYS);
  std::printf("Register-resident: measures conversion throughput, not bandwidth.\n\n");

  // One section per operation. Ranking across operations would invite
  // comparing a sum against a min, which measure different work.
  for (int k = 0; k < REDUCE_OP_NUM_KINDS; ++k) {
    if (opFilter >= 0 && k != opFilter) continue;

    std::vector<BenchResult> results;
    std::vector<int> skipped;
    for (int v = 0; v < REDUCE_OP_NUM_VARIANTS; ++v) {
      const ReduceOpVariant& var = kReduceOpVariants[v];
      if (var.kind != k) continue;
      if (!hAvail[v]) {
        skipped.push_back(v);
        continue;
      }

      for (int w = 0; w < kBenchWarmup; ++w)
        var.launch(dIn, dOut, iters, blocks, threads);
      HIPCHECK(hipDeviceSynchronize());

      // Best-of keeps clock ramp and stray interference out of the number.
      float best = 0.f;
      for (int r = 0; r < kBenchReps; ++r) {
        HIPCHECK(hipEventRecord(evStart));
        var.launch(dIn, dOut, iters, blocks, threads);
        HIPCHECK(hipEventRecord(evStop));
        HIPCHECK(hipEventSynchronize(evStop));
        float ms = 0.f;
        HIPCHECK(hipEventElapsedTime(&ms, evStart, evStop));
        if (r == 0 || ms < best) best = ms;
      }
      HIPCHECK(hipGetLastError());

      const double elems = (double)nThreads * REDUCE_OP_ILP_WAYS *
                           var.elemsPerStep * (double)iters;
      results.push_back({v, elems / (best * 1e-3) / 1e9, (double)best});
    }

    std::sort(results.begin(), results.end(),
              [](const BenchResult& a, const BenchResult& b) {
                return a.gelemPerSec > b.gelemPerSec;
              });

    std::printf("Operation: %s\n", kReduceOpKindName[k]);
    if (k == REDUCE_OP_MIN || k == REDUCE_OP_MAX)
      std::printf(
          "  Note: IEEE rules make every compare canonicalize both operands\n"
          "  first, so one min or max costs three instructions, not one.\n"
          "  -ffinite-math-only removes it. Affects all compare paths equally.\n");
    for (int v : skipped)
      std::printf("  %-30s  %s\n", kReduceOpVariants[v].name,
                  "[n/a on this target]");

    std::printf("  %-30s %10s %9s %8s\n", "path", "Gelem/s", "ms", "rel");
    const double top = results.empty() ? 1.0 : results[0].gelemPerSec;
    for (const auto& r : results) {
      const ReduceOpVariant& var = kReduceOpVariants[r.idx];
      std::printf("  %-30s %10.1f %9.3f %7.2fx%s\n", var.name, r.gelemPerSec,
                  r.msBest, r.gelemPerSec / top,
                  &r == &results[0] ? "  <- fastest" : "");
      if (!info) continue;
      printWrapped("      does:  ", var.detail);
      printLines("      uses:  ", var.uses);
      if (&r != &results.back()) std::printf("\n");
    }

    if (!info)
      std::printf("  (-i shows what each row does and the builtins it calls)\n");
    std::printf("\n");
  }

  HIPCHECK(hipEventDestroy(evStart));
  HIPCHECK(hipEventDestroy(evStop));
  HIPCHECK(hipFree(dIn));
  HIPCHECK(hipFree(dOut));
}

int main(int argc, char** argv) {
  int device = -1;
  bool avail = false;
  bool functional = false;
  bool bench = false;
  bool info = false;
  int iters = kDefaultIters;
  int opFilter = -1;

  for (int i = 1; i < argc; ++i) {
    if (!std::strcmp(argv[i], "-h") || !std::strcmp(argv[i], "--help")) {
      printUsage(argv[0]);
      return 0;
    }
    if (!std::strcmp(argv[i], "-a") || !std::strcmp(argv[i], "--availability")) {
      avail = true;
      continue;
    }
    if (!std::strcmp(argv[i], "-f") || !std::strcmp(argv[i], "--functional")) {
      functional = true;
      continue;
    }
    if (!std::strcmp(argv[i], "-b") || !std::strcmp(argv[i], "--bench") ||
        !std::strcmp(argv[i], "--benchmark")) {
      bench = true;
      continue;
    }
    if (!std::strcmp(argv[i], "-i") || !std::strcmp(argv[i], "--info")) {
      info = true;
      continue;
    }
    if (!std::strcmp(argv[i], "--op") && i + 1 < argc) {
      const char* want = argv[++i];
      if (!std::strcmp(want, "all")) {
        opFilter = -1;
        continue;
      }
      opFilter = -2;
      for (int k = 0; k < REDUCE_OP_NUM_KINDS; ++k)
        if (!std::strcmp(want, kReduceOpKindName[k])) opFilter = k;
      if (opFilter == -2) {
        std::cerr << "--op must be one of: all";
        for (int k = 0; k < REDUCE_OP_NUM_KINDS; ++k)
          std::cerr << ", " << kReduceOpKindName[k];
        std::cerr << "\n";
        return 1;
      }
      continue;
    }
    if (!std::strcmp(argv[i], "--iters") && i + 1 < argc) {
      iters = std::atoi(argv[++i]);
      if (iters < 1) {
        std::cerr << "--iters must be >= 1\n";
        return 1;
      }
      continue;
    }
    if (!std::strcmp(argv[i], "-d") && i + 1 < argc) {
      device = std::atoi(argv[++i]);
      continue;
    }
    std::cerr << "Unknown argument: " << argv[i] << "\n";
    printUsage(argv[0]);
    return 1;
  }

  // A bare run benchmarks. Naming any mode selects exactly those instead, so
  // -a or -f on its own is a quick check with no timing pass.
  if (!avail && !functional && !bench) bench = true;

  int nGpus = 0;
  HIPCHECK(hipGetDeviceCount(&nGpus));
  if (nGpus < 1) {
    std::cerr << "No HIP devices found\n";
    return 1;
  }

  std::printf("reduceOpBench GPU hardware probe (HIP %d, %d GPU(s))\n", HIP_VERSION, nGpus);
  std::printf("Mode:");
  const char* sep = " ";
  if (avail) { std::printf("%savailability", sep); sep = " + "; }
  if (functional) { std::printf("%sfunctional suite", sep); sep = " + "; }
  if (bench) std::printf("%sthroughput benchmark", sep);
  std::printf("\n");
  std::printf("Note: rebuild with --offload-arch=native if GPU arch differs.\n\n");

  auto runOne = [&](int d) {
    if (avail) probeAuto(d);
    if (functional) probeFunctional(d);
    if (bench) runBench(d, iters, opFilter, info);
  };

  if (device >= 0) {
    if (device >= nGpus) {
      std::cerr << "Invalid device " << device << " (have " << nGpus << " GPU(s))\n";
      return 1;
    }
    runOne(device);
  } else {
    for (int i = 0; i < nGpus; ++i) runOne(i);
  }

  return 0;
}
