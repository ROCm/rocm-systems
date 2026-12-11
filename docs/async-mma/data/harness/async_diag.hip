// Async-MMA diagnostic kernels (gfx950 under rocjitsu). Each mode changes one thing relative to
// async_ceiling.hip and answers one design question.
//
//   async_diag <mode> <iters> [out.bin]
//
// Common shape: each wave owns 2x4 16x16 output tiles = 8 independent accumulators, one MFMA per
// tile per k-step. A k-step block is
//
//     ds_read fragments + scales; s_waitcnt; 8 independent MFMAs; (mode-specific tail); branch
//
// 8 independent MFMAs fit the planner's 7 helper slots plus the issuer exactly, so no block ever
// joins a helper mid-block or loses chaining to slot reuse (async_ceiling acc8/acc16 do).
//
// Modes:
//   op:<f16|bf16|fp4|fp8|fp6|fp8fp6>   1. op_weight: same block, different MFMA weight.
//        f16/bf16 = v_mfma_f32_16x16x32_{f16,bf16}; the rest = v_mfma_scale_f32_16x16x128_f8f6f4
//        with cbsz/blgp FP4, FP8 E4M3, FP6 E2M3, or FP8 A x FP6 B.
//   war                                 2. war_interleaved (FP4): two k-steps per block. After the
//        last MFMA reading af[0], a ds_read overwrites af[0]; after the last reading af[1], a v_xor
//        rewrites af[1] in place, ds_reads overwrite bf[0..3], and s_mov m0 runs; then the second
//        k-step's 8 MFMAs. Compare RJ_MMA_PLAN_SNAPSHOT=1 (copy factors) against =0 (join).
//   gap:<valu|lds|bar>                  3. gap_sweep (FP4): ACE_GAP_OPS instructions of VALU fma,
//        ds_read_b32 or s_barrier after every block, i.e. helper idle time between bursts.
//   epi:<2|4|8>                         5. epilogue_chain (FP4): after the MFMAs, a chain of N
//        dependent VALU instructions per accumulator (v_fma, v_max, v_cvt f32->f16->f32, ...,
//        final v_add) reads each accumulator's result.
//   Mode 4 (wg_and_wave_sweep) runs op:fp4 under sweep_wg.sh with ACE_WGS x ACE_WAVES.
//
// Knobs (environment): ACE_WGS (1), ACE_WAVES (1; max depends on the op's LDS record),
// ACE_TILES (2), ACE_REUSE (64), ACE_GAP_OPS (0, rounded up to a multiple of 8).
//
// Output per wave: 8 accumulator tiles, then 8 epilogue values per lane, then one gap value per
// lane. CHECK compares the accumulator tiles against a double-precision host reference (layout
// sanity); the bit-exact gate is the RESULT hash against async_helper_threads=0.
#include <hip/hip_runtime.h>

#include <chrono>
#include <cmath>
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
typedef int v4i __attribute__((ext_vector_type(4)));
typedef float v4f __attribute__((ext_vector_type(4)));
typedef _Float16 v8h __attribute__((ext_vector_type(8)));
typedef __bf16 v8bf __attribute__((ext_vector_type(8)));

// ------------------------------------------------------------------------------ shape and formats
constexpr int kSteps = 4; // k-steps per K tile
constexpr int kTA = 2, kTB = 4, kAcc = kTA * kTB;
constexpr int kLdsBytes = 160 * 1024;

enum Fmt : int { kFp8 = 0, kFp6 = 2, kFp4 = 4, kF16 = 16, kBf16 = 17 };
enum Op : int { OpF16, OpBf16, OpFp4, OpFp8, OpFp6, OpFp8Fp6 };
enum Mode : int { Plain, War, GapValu, GapLds, GapBar, Epi };

struct OpInfo {
  int fmt_a, fmt_b; // MFMA cbsz / blgp for the scaled op
  int fd_a, fd_b;   // fragment dwords per lane
  int kl;           // K elements per lane per MFMA
  bool scaled;
};
__host__ __device__ constexpr OpInfo op_info(Op op) {
  switch (op) {
  case OpF16: return {kF16, kF16, 4, 4, 8, false};
  case OpBf16: return {kBf16, kBf16, 4, 4, 8, false};
  case OpFp4: return {kFp4, kFp4, 4, 4, 32, true};
  case OpFp8: return {kFp8, kFp8, 8, 8, 32, true};
  case OpFp6: return {kFp6, kFp6, 6, 6, 32, true};
  default: return {kFp8, kFp6, 8, 6, 32, true};
  }
}

// One K-tile record per wave, in dwords. A fragment is two planes so every LDS read is aligned:
// plane 0 = 4 dwords per lane, plane 1 = fd-4 dwords per lane (absent for fd == 4).
struct Layout {
  int fa, fb;
  __host__ __device__ constexpr int a(int s, int i) const { return (s * kTA + i) * 64 * fa; }
  __host__ __device__ constexpr int b(int s, int j) const {
    return kSteps * kTA * 64 * fa + (s * kTB + j) * 64 * fb;
  }
  __host__ __device__ constexpr int sa(int s) const {
    return kSteps * 64 * (kTA * fa + kTB * fb) + s * 64;
  }
  __host__ __device__ constexpr int sb(int s) const { return sa(0) + kSteps * 64 + s * 64; }
  __host__ __device__ constexpr int size() const { return sa(0) + 2 * kSteps * 64; }
};
__host__ __device__ constexpr Layout layout(Op op) { return {op_info(op).fd_a, op_info(op).fd_b}; }

constexpr int kOutPerWave = kAcc * 256 + kAcc * 64 + 64;

// ---------------------------------------------------------------------------------------- device
template <int FD> __device__ inline v8i load_frag(const uint32_t *lds, int base, int lane) {
  const uint4 p = *reinterpret_cast<const uint4 *>(lds + base + lane * 4);
  v8i r = {int(p.x), int(p.y), int(p.z), int(p.w), 0, 0, 0, 0};
  if constexpr (FD == 6) {
    const uint2 q = *reinterpret_cast<const uint2 *>(lds + base + 256 + lane * 2);
    r[4] = int(q.x);
    r[5] = int(q.y);
  } else if constexpr (FD == 8) {
    const uint4 q = *reinterpret_cast<const uint4 *>(lds + base + 256 + lane * 4);
    r[4] = int(q.x);
    r[5] = int(q.y);
    r[6] = int(q.z);
    r[7] = int(q.w);
  }
  return r;
}

template <Op OP, int I, int J>
__device__ inline v4f mma(const v8i &a, const v8i &b, v4f c, int sa, int sb) {
  constexpr OpInfo o = op_info(OP);
  if constexpr (OP == OpF16) {
    const v4i x = a.lo, y = b.lo;
    return __builtin_amdgcn_mfma_f32_16x16x32_f16(__builtin_bit_cast(v8h, x),
                                                  __builtin_bit_cast(v8h, y), c, 0, 0, 0);
  } else if constexpr (OP == OpBf16) {
    const v4i x = a.lo, y = b.lo;
    return __builtin_amdgcn_mfma_f32_16x16x32_bf16(__builtin_bit_cast(v8bf, x),
                                                   __builtin_bit_cast(v8bf, y), c, 0, 0, 0);
  } else {
    return __builtin_amdgcn_mfma_scale_f32_16x16x128_f8f6f4(a, b, c, o.fmt_a, o.fmt_b, I, sa, J,
                                                            sb);
  }
}

// Row i of the 2x4 tile: 4 MFMAs into acc[4i .. 4i+3].
template <Op OP, int I>
__device__ inline void mma_row(v4f *acc, const v8i &af, const v8i *bf, int sa, int sb) {
  acc[4 * I + 0] = mma<OP, I, 0>(af, bf[0], acc[4 * I + 0], sa, sb);
  acc[4 * I + 1] = mma<OP, I, 1>(af, bf[1], acc[4 * I + 1], sa, sb);
  acc[4 * I + 2] = mma<OP, I, 2>(af, bf[2], acc[4 * I + 2], sa, sb);
  acc[4 * I + 3] = mma<OP, I, 3>(af, bf[3], acc[4 * I + 3], sa, sb);
}

// Dependent VALU chain of exactly N instructions on one accumulator element; the last is the add
// into e. Pattern: fma, max, cvt f32->f16, cvt f16->f32, repeat; a cvt pair never splits.
template <int LEFT, int P> __device__ inline float epi_ops(float t, float k0, float k1) {
  if constexpr (LEFT <= 0) {
    return t;
  } else if constexpr (P % 3 == 2 && LEFT >= 2) {
    return epi_ops<LEFT - 2, P + 1>(float(_Float16(t)), k0, k1);
  } else if constexpr (P % 3 == 1) {
    return epi_ops<LEFT - 1, P + 1>(__builtin_fmaxf(t, k1), k0, k1);
  } else {
    return epi_ops<LEFT - 1, P + 1>(__builtin_fmaf(t, k0, k1), k0, k1);
  }
}
template <int N> __device__ inline void epilogue(float x, float &e, float k0, float k1) {
  e += epi_ops<N - 1, 0>(x, k0, k1);
}

template <Op OP, int MODE, int EPI>
__global__ __launch_bounds__(256) void diag_kernel(const uint32_t *__restrict g,
                                                   float *__restrict out, int tiles, int reuse,
                                                   int gap, float k0, float k1, int m0_tag) {
  extern __shared__ uint32_t lds_all[];
  constexpr OpInfo o = op_info(OP);
  constexpr Layout L = layout(OP);
  const int lane = threadIdx.x & 63, wave = threadIdx.x >> 6;
  const int gw = blockIdx.x * (blockDim.x >> 6) + wave;
  uint32_t *my = lds_all + wave * L.size();

  v4f acc[kAcc];
  float e[kAcc];
#pragma unroll
  for (int n = 0; n < kAcc; ++n) {
    acc[n] = v4f{0, 0, 0, 0};
    e[n] = 0;
  }
  float dummy = k0;

#pragma unroll 1
  for (int t = 0; t < tiles; ++t) {
    const uint4 *src = reinterpret_cast<const uint4 *>(g + (size_t(gw) * tiles + t) * L.size());
    uint4 *dst = reinterpret_cast<uint4 *>(my);
#pragma unroll 1
    for (int x = lane; x < L.size() / 4; x += 64)
      dst[x] = src[x];
#pragma unroll 1
    for (int r = 0; r < reuse; ++r) {
      if constexpr (MODE == War) {
#pragma unroll 1
        for (int s = 0; s < kSteps; s += 2) {
          v8i af[kTA], bf[kTB];
          af[0] = load_frag<o.fd_a>(my, L.a(s, 0), lane);
          af[1] = load_frag<o.fd_a>(my, L.a(s, 1), lane);
#pragma unroll
          for (int j = 0; j < kTB; ++j)
            bf[j] = load_frag<o.fd_b>(my, L.b(s, j), lane);
          const int sa0 = my[L.sa(s) + lane], sb0 = my[L.sb(s) + lane];
          const int sa1 = my[L.sa(s + 1) + lane], sb1 = my[L.sb(s + 1) + lane];
          __builtin_amdgcn_sched_barrier(0);
          mma_row<OP, 0>(acc, af[0], bf, sa0, sb0);
          __builtin_amdgcn_sched_barrier(0);
          af[0] = load_frag<o.fd_a>(my, L.a(s + 1, 0), lane); // LDS overwrites a live factor
          __builtin_amdgcn_sched_barrier(0);
          mma_row<OP, 1>(acc, af[1], bf, sa0, sb0);
          __builtin_amdgcn_sched_barrier(0);
          af[1][0] ^= int(0x88888888u); // VALU rewrites a live factor in place (negates 8 FP4)
#pragma unroll
          for (int j = 0; j < kTB; ++j)
            bf[j] = load_frag<o.fd_b>(my, L.b(s + 1, j), lane);
          // gfx950 LDS instructions do not read M0 and this kernel has no other M0 user.
          asm volatile("s_mov_b32 m0, %0" : : "s"(m0_tag));
          __builtin_amdgcn_sched_barrier(0);
          mma_row<OP, 0>(acc, af[0], bf, sa1, sb1);
          mma_row<OP, 1>(acc, af[1], bf, sa1, sb1);
          __builtin_amdgcn_sched_barrier(0);
        }
      } else {
#pragma unroll 1
        for (int s = 0; s < kSteps; ++s) {
          v8i af[kTA], bf[kTB];
#pragma unroll
          for (int i = 0; i < kTA; ++i)
            af[i] = load_frag<o.fd_a>(my, L.a(s, i), lane);
#pragma unroll
          for (int j = 0; j < kTB; ++j)
            bf[j] = load_frag<o.fd_b>(my, L.b(s, j), lane);
          int sa = 0, sb = 0;
          if constexpr (o.scaled) {
            sa = my[L.sa(s) + lane];
            sb = my[L.sb(s) + lane];
          }
          // One wait ahead of the burst so no wait-count step lands between the MFMAs.
          __builtin_amdgcn_s_waitcnt(0xc07f); // lgkmcnt(0)
          __builtin_amdgcn_sched_barrier(0);
          mma_row<OP, 0>(acc, af[0], bf, sa, sb);
          mma_row<OP, 1>(acc, af[1], bf, sa, sb);
          __builtin_amdgcn_sched_barrier(0);
          if constexpr (MODE == Epi) {
#pragma unroll
            for (int n = 0; n < kAcc; ++n)
              epilogue<EPI>(acc[n][0], e[n], k0, k1);
            __builtin_amdgcn_sched_barrier(0);
          } else if constexpr (MODE == GapValu) {
#pragma unroll 1
            for (int q = 0; q < gap; q += 8) {
#pragma unroll
              for (int u = 0; u < 8; ++u)
                dummy = __builtin_fmaf(dummy, k0, k1);
            }
          } else if constexpr (MODE == GapLds) {
#pragma unroll 1
            for (int q = 0; q < gap; q += 8) {
#pragma unroll
              for (int u = 0; u < 8; ++u)
                dummy += __uint_as_float(my[(lane + 64 * u + q) & 1023] & 0x3fffffffu);
            }
          } else if constexpr (MODE == GapBar) {
#pragma unroll 1
            for (int q = 0; q < gap; q += 8) {
#pragma unroll
              for (int u = 0; u < 8; ++u)
                __builtin_amdgcn_s_barrier();
            }
          }
        }
      }
    }
  }
  float *w = out + size_t(gw) * kOutPerWave;
#pragma unroll
  for (int n = 0; n < kAcc; ++n)
#pragma unroll
    for (int x = 0; x < 4; ++x)
      w[n * 256 + ((lane >> 4) * 4 + x) * 16 + (lane & 15)] = acc[n][x];
#pragma unroll
  for (int n = 0; n < kAcc; ++n)
    w[kAcc * 256 + n * 64 + lane] = e[n];
  w[kAcc * 256 + kAcc * 64 + lane] = dummy;
}

// ------------------------------------------------------------------------------------------ host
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

static double dec_fp4(unsigned v) {
  static const double mag[8] = {0, 0.5, 1, 1.5, 2, 3, 4, 6};
  return (v & 8) ? -mag[v & 7] : mag[v & 7];
}
static double dec_fp8(unsigned v) { // OCP E4M3FN, bias 7
  const int s = v >> 7, e = (v >> 3) & 15, m = v & 7;
  const double x = e ? std::ldexp(1.0 + m / 8.0, e - 7) : std::ldexp(m / 8.0, -6);
  return s ? -x : x;
}
static double dec_fp6(unsigned v) { // E2M3, bias 1
  const int s = v >> 5, e = (v >> 3) & 3, m = v & 7;
  const double x = e ? std::ldexp(1.0 + m / 8.0, e - 1) : m / 8.0;
  return s ? -x : x;
}
static double dec_f16(unsigned v) {
  _Float16 h;
  uint16_t b = uint16_t(v);
  std::memcpy(&h, &b, 2);
  return double(h);
}
static double dec_bf16(unsigned v) {
  uint32_t b = v << 16;
  float f;
  std::memcpy(&f, &b, 4);
  return f;
}

// Element n of a lane's fragment given its logical dwords.
static double elem(int fmt, const uint32_t *w, int n) {
  switch (fmt) {
  case kF16: return dec_f16(w[n / 2] >> (16 * (n % 2)) & 0xffff);
  case kBf16: return dec_bf16(w[n / 2] >> (16 * (n % 2)) & 0xffff);
  case kFp4: return dec_fp4(w[n / 8] >> (4 * (n % 8)) & 15);
  case kFp8: return dec_fp8(w[n / 4] >> (8 * (n % 4)) & 255);
  default: { // FP6: bits [6n, 6n+6) of the little-endian 192-bit fragment
    const uint64_t lo = w[(6 * n) / 32], hi = (6 * n) / 32 + 1 < 6 ? w[(6 * n) / 32 + 1] : 0;
    return dec_fp6(unsigned(((hi << 32 | lo) >> ((6 * n) % 32)) & 63));
  }
  }
}

// Lane and per-lane element index holding K index k of row/column i (rocjitsu input_loc for one
// 16x16 block on wave64): 8-bit formats at 32 elements per lane use 16-element chunks spread across
// the four lane groups; sub-byte and 16-bit formats pack K contiguously per lane group.
static void kloc(int fmt, int kl, int k, int i, int &lane, int &n) {
  if (fmt == kFp8 && kl > 16) {
    const int chunk = k / 16;
    lane = i + 16 * (chunk % 4);
    n = (chunk / 4) * 16 + k % 16;
  } else {
    lane = i + 16 * (k / kl);
    n = k % kl;
  }
}

static void frag_dwords(const uint32_t *rec, int base, int fd, int lane, uint32_t *w) {
  for (int d = 0; d < 4; ++d)
    w[d] = rec[base + lane * 4 + d];
  for (int d = 0; d < fd - 4; ++d)
    w[4 + d] = rec[base + 256 + lane * (fd - 4) + d];
}

static void random_frag_word(std::mt19937 &rng, int fmt, uint32_t &w) {
  if (fmt == kF16 || fmt == kBf16) { // small dyadic values keep products exact
    uint32_t v = 0;
    for (int h = 0; h < 2; ++h) {
      const float f = float(int(rng() % 17) - 8) / 4.0f;
      uint16_t bits;
      if (fmt == kF16) {
        _Float16 x = _Float16(f);
        std::memcpy(&bits, &x, 2);
      } else {
        uint32_t fb;
        std::memcpy(&fb, &f, 4);
        bits = uint16_t(fb >> 16);
      }
      v |= uint32_t(bits) << (16 * h);
    }
    w = v;
  } else if (fmt == kFp8) {
    uint32_t v = 0;
    for (int b = 0; b < 4; ++b) {
      uint32_t x = rng() & 255;
      if ((x & 0x7f) == 0x7f) // NaN encodings
        x = 0;
      v |= x << (8 * b);
    }
    w = v;
  } else {
    w = rng(); // FP4 and FP6 have no NaN or Inf encodings
  }
}

struct Spec {
  std::string name;
  Op op;
  Mode mode;
  int epi = 0;
};

static bool parse(std::string m, Spec &s) {
  // "op-fp4" is accepted for "op:fp4" so modes survive colon-separated arm lists in scripts.
  if (const auto dash = m.find('-'); dash != std::string::npos && m.find(':') == std::string::npos)
    m[dash] = ':';
  s.name = m;
  const auto op_of = [](const std::string &x, Op &op) {
    static const std::pair<const char *, Op> ops[] = {{"f16", OpF16}, {"bf16", OpBf16},
                                                      {"fp4", OpFp4}, {"fp8", OpFp8},
                                                      {"fp6", OpFp6}, {"fp8fp6", OpFp8Fp6}};
    for (auto &[n, o] : ops)
      if (x == n) {
        op = o;
        return true;
      }
    return false;
  };
  if (m.rfind("op:", 0) == 0) {
    s.mode = Plain;
    return op_of(m.substr(3), s.op);
  }
  s.op = OpFp4;
  if (m == "war")
    return s.mode = War, true;
  if (m == "gap:valu")
    return s.mode = GapValu, true;
  if (m == "gap:lds")
    return s.mode = GapLds, true;
  if (m == "gap:bar")
    return s.mode = GapBar, true;
  if (m.rfind("epi:", 0) == 0) {
    s.mode = Epi;
    s.epi = std::atoi(m.c_str() + 4);
    return s.epi == 2 || s.epi == 4 || s.epi == 8;
  }
  return false;
}

using KernelFn = void (*)(const uint32_t *, float *, int, int, int, float, float, int);

static KernelFn pick(const Spec &s) {
  switch (s.mode) {
  case Plain:
    switch (s.op) {
    case OpF16: return diag_kernel<OpF16, Plain, 0>;
    case OpBf16: return diag_kernel<OpBf16, Plain, 0>;
    case OpFp4: return diag_kernel<OpFp4, Plain, 0>;
    case OpFp8: return diag_kernel<OpFp8, Plain, 0>;
    case OpFp6: return diag_kernel<OpFp6, Plain, 0>;
    default: return diag_kernel<OpFp8Fp6, Plain, 0>;
    }
  case War: return diag_kernel<OpFp4, War, 0>;
  case GapValu: return diag_kernel<OpFp4, GapValu, 0>;
  case GapLds: return diag_kernel<OpFp4, GapLds, 0>;
  case GapBar: return diag_kernel<OpFp4, GapBar, 0>;
  default:
    return s.epi == 2 ? diag_kernel<OpFp4, Epi, 2>
                      : s.epi == 4 ? diag_kernel<OpFp4, Epi, 4> : diag_kernel<OpFp4, Epi, 8>;
  }
}

// Reference for one wave's accumulator tiles, ref[n*256 + row*16 + col], plus sum |product|.
static void reference(const Spec &spec, const uint32_t *recs, int tiles, int reuse,
                      std::vector<double> &ref, std::vector<double> &mag) {
  const OpInfo o = op_info(spec.op);
  const Layout L = layout(spec.op);
  ref.assign(kAcc * 256, 0.0);
  mag.assign(ref.size(), 0.0);
  std::vector<uint32_t> rec(L.size());
  for (int t = 0; t < tiles; ++t) {
    std::memcpy(rec.data(), recs + size_t(t) * L.size(), L.size() * 4);
    if (spec.mode == War) // the odd k-step's A tile 1 is the even one with word 0 negated
      for (int s = 0; s < kSteps; s += 2)
        for (int lane = 0; lane < 64; ++lane) {
          for (int d = 0; d < 4; ++d)
            rec[L.a(s + 1, 1) + lane * 4 + d] = rec[L.a(s, 1) + lane * 4 + d];
          rec[L.a(s + 1, 1) + lane * 4] ^= 0x88888888u;
        }
    for (int s = 0; s < kSteps; ++s)
      for (int i = 0; i < kTA; ++i)
        for (int j = 0; j < kTB; ++j)
          for (int row = 0; row < 16; ++row)
            for (int col = 0; col < 16; ++col) {
              double sum = 0, abs_sum = 0;
              for (int k = 0; k < 4 * o.kl; ++k) {
                int la, na, lb, nb;
                kloc(o.fmt_a, o.kl, k, row, la, na);
                kloc(o.fmt_b, o.kl, k, col, lb, nb);
                uint32_t wa[8], wb[8];
                frag_dwords(rec.data(), L.a(s, i), o.fd_a, la, wa);
                frag_dwords(rec.data(), L.b(s, j), o.fd_b, lb, wb);
                double sc = 1;
                if (o.scaled) { // one E8M0 scale per 32 K, held by lane row/col + 16 * (k / 32)
                  const int sla = row + 16 * (k / 32), slb = col + 16 * (k / 32);
                  sc = std::ldexp(1.0, int((rec[L.sa(s) + sla] >> (8 * i)) & 255) - 127 +
                                           int((rec[L.sb(s) + slb] >> (8 * j)) & 255) - 127);
                }
                const double p = elem(o.fmt_a, wa, na) * elem(o.fmt_b, wb, nb) * sc;
                sum += p;
                abs_sum += std::fabs(p);
              }
              const size_t x = size_t(4 * i + j) * 256 + row * 16 + col;
              ref[x] += reuse * sum;
              mag[x] += reuse * abs_sum;
            }
  }
}

int main(int argc, char **argv) {
  Spec spec;
  if (argc < 3 || !parse(argv[1], spec)) {
    std::fprintf(stderr, "usage: async_diag op:<f16|bf16|fp4|fp8|fp6|fp8fp6>|war|"
                         "gap:<valu|lds|bar>|epi:<2|4|8> iters [out.bin]\n");
    return 1;
  }
  const int iters = std::atoi(argv[2]);
  const OpInfo o = op_info(spec.op);
  const Layout L = layout(spec.op);
  const int rec_bytes = L.size() * 4;
  const int max_waves = std::min(4, kLdsBytes / rec_bytes);
  const int wgs = env_int("ACE_WGS", 1), waves = env_int("ACE_WAVES", 1);
  const int tiles = env_int("ACE_TILES", 2), reuse = env_int("ACE_REUSE", 64);
  const int gap = (env_int("ACE_GAP_OPS", 0) + 7) / 8 * 8;
  if (waves < 1 || waves > max_waves || wgs < 1 || tiles < 1 || reuse < 1 || gap < 0) {
    std::fprintf(stderr, "bad ACE_* knobs (max waves for %s: %d)\n", argv[1], max_waves);
    return 1;
  }
  const int nwaves = wgs * waves;

  std::mt19937 rng(0xD1A6u);
  std::vector<uint32_t> host(size_t(nwaves) * tiles * L.size());
  for (size_t r = 0; r < size_t(nwaves) * tiles; ++r) {
    uint32_t *rec = host.data() + r * L.size();
    for (int x = 0; x < L.b(0, 0); ++x)
      random_frag_word(rng, o.fmt_a, rec[x]);
    for (int x = L.b(0, 0); x < L.sa(0); ++x)
      random_frag_word(rng, o.fmt_b, rec[x]);
    for (int x = L.sa(0); x < L.size(); ++x) { // E8M0 2^-2 .. 2^2 per byte
      uint32_t v = 0;
      for (int b = 0; b < 4; ++b)
        v |= uint32_t(125 + rng() % 5) << (8 * b);
      rec[x] = v;
    }
  }
  const size_t out_floats = size_t(nwaves) * kOutPerWave;
  uint32_t *dg;
  float *dc;
  CHECK(hipMalloc(&dg, host.size() * 4));
  CHECK(hipMalloc(&dc, out_floats * 4));
  CHECK(hipMemcpy(dg, host.data(), host.size() * 4, hipMemcpyHostToDevice));

  const KernelFn fn = pick(spec);
  const size_t lds = size_t(waves) * rec_bytes;
  CHECK(hipFuncSetAttribute(reinterpret_cast<const void *>(fn),
                            hipFuncAttributeMaxDynamicSharedMemorySize, int(lds)));
  std::vector<double> ms;
  for (int it = 0; it < iters; ++it) {
    CHECK(hipMemset(dc, 0x7f, out_floats * 4));
    CHECK(hipDeviceSynchronize());
    const auto t0 = std::chrono::steady_clock::now();
    hipLaunchKernelGGL(fn, dim3(wgs), dim3(64 * waves), lds, 0, dg, dc, tiles, reuse, gap,
                       0.999f, 0.001f, 0x1234);
    CHECK(hipGetLastError());
    CHECK(hipDeviceSynchronize());
    ms.push_back(
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
  }
  std::vector<float> out(out_floats);
  CHECK(hipMemcpy(out.data(), dc, out_floats * 4, hipMemcpyDeviceToHost));

  double worst = 0;
  int bad = 0;
  for (int w : {0, nwaves - 1}) {
    std::vector<double> ref, mag;
    reference(spec, host.data() + size_t(w) * tiles * L.size(), tiles, reuse, ref, mag);
    for (size_t x = 0; x < ref.size(); ++x) {
      const double err = std::fabs(out[size_t(w) * kOutPerWave + x] - ref[x]);
      const double tol = 1e-4 * mag[x] + 1e-30;
      worst = std::max(worst, err / tol);
      bad += err > tol;
    }
  }
  const int mfma_per_block = kAcc * (spec.mode == War ? 2 : 1);
  const long blocks_per_wave = long(tiles) * reuse * kSteps / (spec.mode == War ? 2 : 1);
  std::printf("CHECK mode=%s wgs=%d waves=%d tiles=%d reuse=%d gap=%d mfma_per_block=%d "
              "blocks_per_wave=%ld bad=%d worst_err_over_tol=%.3g\n",
              spec.name.c_str(), wgs, waves, tiles, reuse, gap, mfma_per_block, blocks_per_wave,
              bad, worst);
  if (argc > 3) {
    FILE *f = std::fopen(argv[3], "wb");
    std::fwrite(out.data(), 4, out.size(), f);
    std::fclose(f);
  }
  std::printf("RESULT mode=%s hash=%016llx ms=", spec.name.c_str(),
              (unsigned long long)fnv(out.data(), out.size() * 4));
  for (size_t i = 0; i < ms.size(); ++i)
    std::printf("%s%.2f", i ? "," : "", ms[i]);
  std::printf("\n");
  return bad ? 3 : 0;
}
