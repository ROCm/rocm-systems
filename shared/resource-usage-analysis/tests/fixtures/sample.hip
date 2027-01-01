#include <hip/hip_runtime.h>

// Non-inlined helpers so the assembly keeps per-function resource symbols.
__device__ __attribute__((noinline)) float heavy(const float* p, int n) {
  float acc[24];
#pragma unroll
  for (int i = 0; i < 24; ++i) acc[i] = p[i * n];
  float s = 0.f;
#pragma unroll
  for (int i = 0; i < 24; ++i) s += acc[i] * acc[(i + 7) % 24];
  return s;
}

__device__ __attribute__((noinline)) float light(float x) { return x * 2.f + 1.f; }

__device__ __attribute__((noinline)) int fact(int n) { return n <= 1 ? n : fact(n - 1) + fact(n - 2); }

__device__ __attribute__((noinline)) float viaptr(float (*fp)(float), float x) { return fp(x); }

__device__ __attribute__((noinline)) float with_alloca(int n, const float* p) {
  float* buf = static_cast<float*>(__builtin_alloca(n * sizeof(float)));
  for (int i = 0; i < n; ++i) buf[i] = p[i];
  float s = 0.f;
  for (int i = 0; i < n; ++i) s += buf[n - 1 - i];
  return s;
}

extern "C" __global__ void k_heavy(const float* p, float* out, int n) {
  out[threadIdx.x] = heavy(p + threadIdx.x, n) + light(p[0]);
}

extern "C" __global__ void k_light(const float* p, float* out) {
  out[threadIdx.x] = light(p[threadIdx.x]);
}

extern "C" __global__ void k_recursive(int* out, int n) { out[threadIdx.x] = fact(n); }

extern "C" __global__ void k_indirect(const float* p, float* out, int sel) {
  out[threadIdx.x] = viaptr(sel ? light : static_cast<float (*)(float)>(nullptr), p[0]);
}

extern "C" __global__ void k_alloca(const float* p, float* out, int n) {
  out[threadIdx.x] = with_alloca(n, p);
}

#if defined(__gfx908__) || defined(__gfx90a__) || defined(__gfx942__) || defined(__gfx950__)
typedef float f32x16 __attribute__((ext_vector_type(16)));
__device__ __attribute__((noinline)) f32x16 mfma_chain(float a, float b, f32x16 c) {
  for (int i = 0; i < 4; ++i) c = __builtin_amdgcn_mfma_f32_32x32x2f32(a, b, c, 0, 0, 0);
  return c;
}
extern "C" __global__ void k_mfma(const float* p, float* out) {
  f32x16 c = {};
  c = mfma_chain(p[0], p[1], c);
  for (int i = 0; i < 16; ++i) out[threadIdx.x * 16 + i] = c[i];
}
#endif

namespace {
template <typename T>
__global__ void k_intern(T* out) { out[threadIdx.x] = static_cast<T>(light(1.f)); }
}  // namespace

template <typename T>
__global__ void k_templ(T* out, const T* in) { out[threadIdx.x] = in[threadIdx.x] * T(3); }

void launch(float* f, int* i) {
  k_intern<float><<<1, 1>>>(f);
  k_templ<float><<<1, 1>>>(f, f);
  k_templ<int><<<1, 1>>>(i, i);
}
