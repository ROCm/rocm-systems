// Async-MMA ceiling kernel (gfx950 under rocjitsu): a clean case where the only thing that can
// make the kernel faster is running MFMAs concurrently.
//
//   async_ceiling acc<N> <iters> [out.bin]       N in {1,2,4,8,16}
//
// Each wave owns a private 64x64 output tile (4x4 tiles of v_mfma_scale_f32_16x16x128_f8f6f4,
// MXFP4 A and B with per-32 E8M0 scales). Per K tile it copies one record from global memory
// into its own LDS region, then sweeps that LDS panel ACE_REUSE times. Every k-step is one
// straight-line block:
//
//     8x ds_read_b128 (A, B fragments)  2x ds_read_b32 (packed scales)
//     s_waitcnt
//     16x v_mfma_scale ...              <- the window async MMA can parallelize
//     loop counter + branch
//
// No fragment VGPR is overwritten inside the block (the k-step loop is not unrolled), so there is
// no WAR to snapshot, and no memory or VALU work sits between the MFMAs.
//
// acc<N> keeps the instruction stream identical and only changes the dependence structure:
// MFMA (i,j) accumulates into acc[(4*i + j) % N], issued round-robin, so a block holds N
// independent chains of 16/N MFMAs. acc1 is a single serial RAW chain (control: async MMA must
// not help); acc16 has 16 independent MFMAs per block (ceiling ~ min(16, helpers + 1)).
//
// Knobs (environment):
//   ACE_WGS    workgroups              (default 1)
//   ACE_WAVES  waves per workgroup     (default 1, max 4: LDS is 34 KB per wave)
//   ACE_TILES  K tiles loaded from global per wave (default 2; K = 512 per tile)
//   ACE_REUSE  sweeps of each LDS panel (default 8; arithmetic-intensity dial)
//
// Prints one RESULT line in mma_bench format (FNV-1a hash of the output + per-iteration wall ms)
// and a CHECK line comparing against a double-precision host reference (layout sanity, not the
// bit-exact gate; the gate is hash equality against async_helper_threads=0).
#include <hip/hip_runtime.h>

#include <cmath>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

#define CHECK(x)                                                                                   \
  do {                                                                                             \
    hipError_t e = (x);                                                                            \
    if (e != hipSuccess) {                                                                         \
      std::fprintf(stderr, "%s:%d %s: %s\n", __FILE__, __LINE__, #x, hipGetErrorString(e));      \
      std::exit(2);                                                                                \
    }                                                                                              \
  } while (0)

typedef int v8i __attribute__((ext_vector_type(8)));
typedef float v4f __attribute__((ext_vector_type(4)));

constexpr int kSteps = 4;   // k-steps of K=128 per tile
constexpr int kTiles = 4;   // 4x4 16x16 output tiles per wave
constexpr int kFragU4 = kSteps * kTiles * 64;         // uint4 per operand per record
constexpr int kScaleU4 = kSteps * 64 / 4;             // one dword per lane per k-step
constexpr int kRecU4 = 2 * kFragU4 + 2 * kScaleU4;    // A frags, B frags, A scales, B scales
constexpr int kRecBytes = kRecU4 * 16;                // 34816
constexpr int kMaxWaves = 4;

// Record layout (uint4 units), fragment-major so each lane reads 16 contiguous bytes:
//   A[s][i][lane]  B[s][j][lane]  SA[s][lane] (byte i = scale for tile i)  SB[s][lane]
__host__ __device__ constexpr int a_idx(int s, int i, int lane) { return (s * kTiles + i) * 64 + lane; }
__host__ __device__ constexpr int b_idx(int s, int j, int lane) { return kFragU4 + a_idx(s, j, lane); }
constexpr int kScaleBaseDw = 2 * kFragU4 * 4;
__host__ __device__ constexpr int sa_dw(int s, int lane) { return kScaleBaseDw + s * 64 + lane; }
__host__ __device__ constexpr int sb_dw(int s, int lane) { return kScaleBaseDw + kSteps * 64 + s * 64 + lane; }

template <int NACC>
__global__ __launch_bounds__(256) void ace_kernel(const uint4 *__restrict g, float *__restrict c,
                                                  int tiles, int reuse) {
  extern __shared__ uint4 lds[];
  const int lane = threadIdx.x & 63, wave = threadIdx.x >> 6;
  const int gw = blockIdx.x * (blockDim.x >> 6) + wave;
  uint4 *my = lds + wave * kRecU4;
  const uint32_t *my_dw = reinterpret_cast<const uint32_t *>(my);

  v4f acc[NACC];
#pragma unroll
  for (int n = 0; n < NACC; ++n)
    acc[n] = v4f{0, 0, 0, 0};

#pragma unroll 1
  for (int t = 0; t < tiles; ++t) {
    const uint4 *src = g + (size_t(gw) * tiles + t) * kRecU4;
#pragma unroll 1
    for (int x = lane; x < kRecU4; x += 64)
      my[x] = src[x];
    // Each wave reads only its own region, and DS ops from one wave complete in order.
#pragma unroll 1
    for (int r = 0; r < reuse; ++r) {
#pragma unroll 1
      for (int s = 0; s < kSteps; ++s) {
        v8i af[kTiles], bf[kTiles];
#pragma unroll
        for (int i = 0; i < kTiles; ++i) {
          const uint4 x = my[a_idx(s, i, lane)];
          const uint4 y = my[b_idx(s, i, lane)];
          af[i] = v8i{int(x.x), int(x.y), int(x.z), int(x.w), 0, 0, 0, 0};
          bf[i] = v8i{int(y.x), int(y.y), int(y.z), int(y.w), 0, 0, 0, 0};
        }
        const int sa = my_dw[sa_dw(s, lane)], sb = my_dw[sb_dw(s, lane)];
        // Keep every LDS read ahead of the MFMA run and nothing between the MFMAs.
        __builtin_amdgcn_sched_barrier(0);
#define ACE_MMA(I, J)                                                                              \
  acc[(4 * I + J) % NACC] = __builtin_amdgcn_mfma_scale_f32_16x16x128_f8f6f4(                      \
      af[I], bf[J], acc[(4 * I + J) % NACC], 4, 4, I, sa, J, sb)
        ACE_MMA(0, 0); ACE_MMA(0, 1); ACE_MMA(0, 2); ACE_MMA(0, 3);
        ACE_MMA(1, 0); ACE_MMA(1, 1); ACE_MMA(1, 2); ACE_MMA(1, 3);
        ACE_MMA(2, 0); ACE_MMA(2, 1); ACE_MMA(2, 2); ACE_MMA(2, 3);
        ACE_MMA(3, 0); ACE_MMA(3, 1); ACE_MMA(3, 2); ACE_MMA(3, 3);
#undef ACE_MMA
        __builtin_amdgcn_sched_barrier(0);
      }
    }
  }
  // Output: per wave NACC 16x16 tiles, row = (lane/16)*4 + e, col = lane%16.
  float *out = c + size_t(gw) * NACC * 256;
#pragma unroll
  for (int n = 0; n < NACC; ++n)
#pragma unroll
    for (int e = 0; e < 4; ++e)
      out[n * 256 + ((lane >> 4) * 4 + e) * 16 + (lane & 15)] = acc[n][e];
}

static int env_int(const char *name, int dflt) {
  const char *v = std::getenv(name);
  return v ? std::atoi(v) : dflt;
}

static uint64_t fnv(const void *p, size_t n) {
  uint64_t h = 1469598103934665603ull;
  auto *b = static_cast<const uint8_t *>(p);
  for (size_t i = 0; i < n; ++i)
    h = (h ^ b[i]) * 1099511628211ull;
  return h;
}

static double fp4(unsigned v) {
  static const double mag[8] = {0, 0.5, 1, 1.5, 2, 3, 4, 6};
  return (v & 8) ? -mag[v & 7] : mag[v & 7];
}

// Element n (0..31) of a lane's 16-byte FP4 fragment; low nibble first.
static double frag_elem(const uint4 &f, int n) {
  const uint32_t w[4] = {f.x, f.y, f.z, f.w};
  return fp4((w[n / 8] >> (4 * (n % 8))) & 15);
}

// Host reference for one wave: ref[n][row][col], accumulated in double.
static void reference(const uint4 *rec0, int tiles, int reuse, int nacc, std::vector<double> &ref,
                      std::vector<double> &mag) {
  ref.assign(size_t(nacc) * 256, 0.0);
  mag.assign(ref.size(), 0.0);
  for (int t = 0; t < tiles; ++t) {
    const uint4 *rec = rec0 + size_t(t) * kRecU4;
    const uint32_t *dw = reinterpret_cast<const uint32_t *>(rec);
    for (int s = 0; s < kSteps; ++s)
      for (int i = 0; i < kTiles; ++i)
        for (int j = 0; j < kTiles; ++j) {
          const int n = (4 * i + j) % nacc;
          for (int row = 0; row < 16; ++row)
            for (int col = 0; col < 16; ++col) {
              double sum = 0, abs_sum = 0;
              for (int g = 0; g < 4; ++g) { // K group of 32 lives in lane row + 16*g
                const int la = row + 16 * g, lb = col + 16 * g;
                const double sa = std::ldexp(1.0, int((dw[sa_dw(s, la)] >> (8 * i)) & 255) - 127);
                const double sb = std::ldexp(1.0, int((dw[sb_dw(s, lb)] >> (8 * j)) & 255) - 127);
                for (int e = 0; e < 32; ++e) {
                  const double p = frag_elem(rec[a_idx(s, i, la)], e) * sa *
                                   frag_elem(rec[b_idx(s, j, lb)], e) * sb;
                  sum += p;
                  abs_sum += std::fabs(p);
                }
              }
              ref[size_t(n) * 256 + row * 16 + col] += reuse * sum;
              mag[size_t(n) * 256 + row * 16 + col] += reuse * abs_sum;
            }
        }
  }
}

template <int NACC>
static void launch(int wgs, int waves, const uint4 *g, float *c, int tiles, int reuse) {
  hipLaunchKernelGGL(ace_kernel<NACC>, dim3(wgs), dim3(64 * waves), waves * kRecBytes, 0, g, c,
                     tiles, reuse);
}

int main(int argc, char **argv) {
  if (argc < 3) {
    std::fprintf(stderr, "usage: async_ceiling acc1|acc2|acc4|acc8|acc16 iters [out.bin]\n");
    return 1;
  }
  const std::string mode = argv[1];
  const int iters = std::atoi(argv[2]);
  const int nacc = mode.rfind("acc", 0) == 0 ? std::atoi(mode.c_str() + 3) : 0;
  if (nacc != 1 && nacc != 2 && nacc != 4 && nacc != 8 && nacc != 16) {
    std::fprintf(stderr, "unknown mode %s\n", mode.c_str());
    return 1;
  }
  const int wgs = env_int("ACE_WGS", 1), waves = env_int("ACE_WAVES", 1);
  const int tiles = env_int("ACE_TILES", 2), reuse = env_int("ACE_REUSE", 8);
  if (waves < 1 || waves > kMaxWaves || wgs < 1 || tiles < 1 || reuse < 1) {
    std::fprintf(stderr, "bad ACE_* knobs\n");
    return 1;
  }
  const int nwaves = wgs * waves;

  // Random MXFP4 data; E8M0 scales in 2^-2 .. 2^2 keep every product a short dyadic value.
  std::mt19937 rng(0xACE5u);
  std::vector<uint4> host(size_t(nwaves) * tiles * kRecU4);
  for (size_t r = 0; r < size_t(nwaves) * tiles; ++r) {
    uint4 *rec = host.data() + r * kRecU4;
    uint32_t *dw = reinterpret_cast<uint32_t *>(rec);
    for (int x = 0; x < 2 * kFragU4 * 4; ++x)
      dw[x] = rng();
    for (int x = kScaleBaseDw; x < kRecU4 * 4; ++x) {
      uint32_t v = 0;
      for (int b = 0; b < 4; ++b)
        v |= uint32_t(125 + rng() % 5) << (8 * b);
      dw[x] = v;
    }
  }
  const size_t out_floats = size_t(nwaves) * nacc * 256;
  uint4 *dg;
  float *dc;
  CHECK(hipMalloc(&dg, host.size() * sizeof(uint4)));
  CHECK(hipMalloc(&dc, out_floats * 4));
  CHECK(hipMemcpy(dg, host.data(), host.size() * sizeof(uint4), hipMemcpyHostToDevice));

  std::vector<double> ms;
  for (int it = 0; it < iters; ++it) {
    CHECK(hipMemset(dc, 0x7f, out_floats * 4));
    CHECK(hipDeviceSynchronize());
    const auto t0 = std::chrono::steady_clock::now();
    switch (nacc) {
    case 1: launch<1>(wgs, waves, dg, dc, tiles, reuse); break;
    case 2: launch<2>(wgs, waves, dg, dc, tiles, reuse); break;
    case 4: launch<4>(wgs, waves, dg, dc, tiles, reuse); break;
    case 8: launch<8>(wgs, waves, dg, dc, tiles, reuse); break;
    default: launch<16>(wgs, waves, dg, dc, tiles, reuse); break;
    }
    CHECK(hipGetLastError());
    CHECK(hipDeviceSynchronize());
    ms.push_back(
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
  }
  std::vector<float> out(out_floats);
  CHECK(hipMemcpy(out.data(), dc, out_floats * 4, hipMemcpyDeviceToHost));

  // Reference check on the first and last wave (cost is ~tiles * 1 M multiply-adds per wave).
  double worst = 0;
  int bad = 0;
  for (int w : {0, nwaves - 1}) {
    std::vector<double> ref, mag;
    reference(host.data() + size_t(w) * tiles * kRecU4, tiles, reuse, nacc, ref, mag);
    for (size_t x = 0; x < ref.size(); ++x) {
      const double err = std::fabs(out[size_t(w) * nacc * 256 + x] - ref[x]);
      const double tol = 1e-6 * mag[x] + 1e-30;
      worst = std::max(worst, err / tol);
      bad += err > tol;
    }
  }
  const long mfma_per_wave = long(tiles) * reuse * kSteps * 16;
  std::printf("CHECK mode=%s wgs=%d waves=%d tiles=%d reuse=%d mfma_per_wave=%ld bad=%d "
              "worst_err_over_tol=%.3g\n",
              mode.c_str(), wgs, waves, tiles, reuse, mfma_per_wave, bad, worst);
  if (argc > 3) {
    FILE *f = std::fopen(argv[3], "wb");
    std::fwrite(out.data(), 4, out.size(), f);
    std::fclose(f);
  }
  std::printf("RESULT mode=%s hash=%016llx ms=", mode.c_str(),
              (unsigned long long)fnv(out.data(), out.size() * 4));
  for (size_t i = 0; i < ms.size(); ++i)
    std::printf("%s%.2f", i ? "," : "", ms[i]);
  std::printf("\n");
  return bad ? 3 : 0;
}
