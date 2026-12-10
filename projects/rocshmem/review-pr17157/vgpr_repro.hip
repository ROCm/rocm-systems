// Register footprint of kernels that call one rocSHMEM device function.
// Compile-only; see vgpr_repro.sh. No GPU needed.
#include <rocshmem/rocshmem.hpp>
using namespace rocshmem;

// Reference: a kernel that does the same job by hand through the peer pointer.
__global__ void k_reference(char* dst, const char* src, size_t n) {
  for (size_t i = threadIdx.x; i < n; i += blockDim.x) dst[i] = src[i];
}

__global__ void k_putmem(char* dst, const char* src, size_t n, int pe) {
  if (threadIdx.x == 0) rocshmem_putmem(dst, src, n, pe);
}

__global__ void k_putmem_nbi(char* dst, const char* src, size_t n, int pe) {
  if (threadIdx.x == 0) rocshmem_putmem_nbi(dst, src, n, pe);
}

__global__ void k_getmem(char* dst, const char* src, size_t n, int pe) {
  if (threadIdx.x == 0) rocshmem_getmem(dst, src, n, pe);
}

__global__ void k_putmem_signal_nbi(char* dst, const char* src, size_t n, uint64_t* sig, int pe) {
  if (threadIdx.x == 0) rocshmem_putmem_signal_nbi(dst, src, n, sig, 1, ROCSHMEM_SIGNAL_SET, pe);
}

__global__ void k_quiet() {
  if (threadIdx.x == 0) rocshmem_quiet();
}

__global__ void k_wait_until(uint64_t* sig) {
  if (threadIdx.x == 0) rocshmem_uint64_wait_until(sig, ROCSHMEM_CMP_EQ, 1);
}

// ---- extra probes (not in the ticket) ----
__global__ void k_putmem_all(char* dst, const char* src, size_t n, int pe) {
  rocshmem_putmem(dst + threadIdx.x * n, src + threadIdx.x * n, n, pe);
}
__global__ void k_putmem_nbi_wave(char* dst, const char* src, size_t n, int pe) {
  rocshmem_putmem_nbi_wave(dst, src, n, pe);
}
__global__ void k_putmem_wg(char* dst, const char* src, size_t n, int pe) {
  rocshmem_putmem_wg(dst, src, n, pe);
}
__global__ void k_getmem_wg(char* dst, const char* src, size_t n, int pe) {
  rocshmem_getmem_wg(dst, src, n, pe);
}
__global__ void k_int_p(int* dst, int v, int pe) {
  if (threadIdx.x == 0) rocshmem_int_p(dst, v, pe);
}
__global__ void k_atomic_fetch_add(uint64_t* dst, uint64_t* out, int pe) {
  if (threadIdx.x == 0) *out = rocshmem_uint64_atomic_fetch_add(dst, 1, pe);
}
__global__ void k_signal_op(uint64_t* sig, int pe) {
  if (threadIdx.x == 0) rocshmem_signal_add(sig, 1, pe);
}
__global__ void k_barrier_all() {
  rocshmem_barrier_all();
}
__global__ void k_fence() {
  if (threadIdx.x == 0) rocshmem_fence();
}
