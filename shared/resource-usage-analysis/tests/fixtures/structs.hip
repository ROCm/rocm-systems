// Calls whose return type is a named LLVM type (%struct.S). -fgpu-rdc keeps
// the functions external, so LLVM keeps their struct return type; without
// it, they become internal and return a literal { float, float, float }.
// No HIP headers (-nogpuinc): with -fgpu-rdc, every function a header
// defines would stay in the module.
#define __device__ __attribute__((device))
#define __global__ __attribute__((global))

struct S {
  float a, b, c;
};

// Internal, with inline asm: LLVM cannot infer norecurse bottom-up, and
// its callers, which are not norecurse, block the top-down inference.
static __device__ __attribute__((noinline)) float twice(float x) {
  asm volatile("s_nop 0");
  return x * 2.f;
}

// Mutual recursion through calls that return S: the call that closes the
// cycle is left out of the resource symbols.
__device__ __attribute__((noinline)) S mk(const float* p, int n);
__device__ __attribute__((noinline)) S other(const float* p, int n) {
  if (n <= 0) return S{p[0], p[1], p[2]};
  S s = mk(p + 1, n - 1);
  s.a += twice(p[0]);
  s.b *= p[1];
  s.c -= p[2];
  return s;
}
__device__ __attribute__((noinline)) S mk(const float* p, int n) {
  float acc[48];
#pragma unroll
  for (int i = 0; i < 48; ++i) acc[i] = p[i * n];
  float t = 0.f;
#pragma unroll
  for (int i = 0; i < 48; ++i) t += acc[i] * acc[(i + 13) % 48];
  S r = other(p, n - 2);
  r.b += t;
  r.a *= t;
  r.c += 1.f;
  return r;
}

// Defined in another translation unit.
extern __device__ S ext_s(float);

// An indirect call that returns S.
__device__ __attribute__((noinline)) S via(S (*fp)(float), float x) { return fp(x); }
__device__ __attribute__((noinline)) S trio(float x) { return S{x, x * x, 1.f}; }

extern "C" __global__ void k_cycle(const float* p, float* out, int n) {
  S s = mk(p, n);
  out[__builtin_amdgcn_workitem_id_x()] = s.a + s.b * s.c;
}

extern "C" __global__ void k_decl(const float* p, float* out) {
  S s = ext_s(p[0]);
  out[__builtin_amdgcn_workitem_id_x()] = s.a + s.b * s.c;
}

extern "C" __global__ void k_ptr(const float* p, float* out, int sel) {
  S s = via(sel ? trio : nullptr, p[0]);
  out[__builtin_amdgcn_workitem_id_x()] = s.a + s.b * s.c;
}
