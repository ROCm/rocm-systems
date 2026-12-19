#include <hip/hip_runtime.h>

// Calls that LLVM's per-function resource symbols only partly record (see
// README.md). noinline keeps each function's own symbols.
__device__ __attribute__((noinline)) float big(const float* p, int n) {
  float acc[40];
#pragma unroll
  for (int i = 0; i < 40; ++i) acc[i] = p[i * n];
  float s = 0.f;
#pragma unroll
  for (int i = 0; i < 40; ++i) s += acc[i] * acc[(i + 11) % 40];
  return s;
}

__device__ __attribute__((noinline)) float stacky(int n) {
  volatile float buf[200];
  for (int i = 0; i < 200; ++i) buf[i] = i * n;
  return buf[n & 127];
}

__device__ __attribute__((noinline)) float sq(float x) { return x * x; }

// Direct calls to big() and stacky() next to an indirect call.
__device__ __attribute__((noinline)) float mixed(float (*fp)(float), const float* p, int n) {
  return fp(p[0]) + big(p, n) + stacky(n);
}

// Mutual recursion with a VGPR-heavy pong().
__device__ __attribute__((noinline)) float ping(const float* p, int n);
__device__ __attribute__((noinline)) float pong(const float* p, int n) {
  if (n <= 0) return 0.f;
  float acc[48];
#pragma unroll
  for (int i = 0; i < 48; ++i) acc[i] = p[i * n];
  float s = 0.f;
#pragma unroll
  for (int i = 0; i < 48; ++i) s += acc[i] * acc[(i + 13) % 48];
  return s + ping(p, n - 1);
}
__device__ __attribute__((noinline)) float ping(const float* p, int n) {
  return n <= 0 ? 1.f : pong(p + 1, n - 2) * 2.f;
}

// Defined in another translation unit. leaf makes clang mark the
// declaration nocallback.
extern __device__ float ext_fn(float);
extern __device__ __attribute__((leaf)) float ext_leaf(float);

extern "C" __global__ void k_mixed(const float* p, float* out, int n, int sel) {
  out[threadIdx.x] = mixed(sel ? sq : nullptr, p, n);
}

extern "C" __global__ void k_mutual(const float* p, float* out, int n) {
  out[threadIdx.x] = ping(p, n);
}

extern "C" __global__ void k_ext(const float* p, float* out) { out[threadIdx.x] = ext_fn(p[0]); }

extern "C" __global__ void k_leaf(const float* p, float* out) { out[threadIdx.x] = ext_leaf(p[0]); }

extern "C" __global__ void k_big(const float* p, float* out, int n) { out[threadIdx.x] = big(p, n); }
