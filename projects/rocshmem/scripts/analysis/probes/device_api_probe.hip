/******************************************************************************
 * Copyright (c) Advanced Micro Devices, Inc. All rights reserved.
 *
 * SPDX-License-Identifier: MIT
 *****************************************************************************/

// Probe kernels for resource_call_tree.py: one kernel per device API call, so
// each kernel's VGPR/SGPR/scratch/dynamic-stack footprint is that API's cost
// when linked from librocshmem_device_<arch>.bc. Compile-only; no GPU needed.
//
// The first group mirrors the ROCM-35690 reproducer (lane-0 calls) so the
// numbers are directly comparable to the ticket.

#include <rocshmem/rocshmem.hpp>

using namespace rocshmem;

// Baseline: the same job done by hand, no rocSHMEM.
__global__ void k_reference(char* dst, const char* src, size_t n) {
  for (size_t i = threadIdx.x; i < n; i += blockDim.x) dst[i] = src[i];
}

// ---- ROCM-35690 set ---------------------------------------------------------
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

// ---- more lane-scope APIs -------------------------------------------------
__global__ void k_getmem_nbi(char* dst, const char* src, size_t n, int pe) {
  if (threadIdx.x == 0) rocshmem_getmem_nbi(dst, src, n, pe);
}

__global__ void k_putmem_signal(char* dst, const char* src, size_t n, uint64_t* sig, int pe) {
  if (threadIdx.x == 0) rocshmem_putmem_signal(dst, src, n, sig, 1, ROCSHMEM_SIGNAL_ADD, pe);
}

__global__ void k_int_p(int* dst, int v, int pe) {
  if (threadIdx.x == 0) rocshmem_int_p(dst, v, pe);
}

__global__ void k_int_g(int* out, const int* src, int pe) {
  if (threadIdx.x == 0) *out = rocshmem_int_g(src, pe);
}

__global__ void k_int_atomic_add(int* dst, int v, int pe) {
  if (threadIdx.x == 0) rocshmem_int_atomic_add(dst, v, pe);
}

__global__ void k_int_atomic_fetch_add(int* out, int* dst, int v, int pe) {
  if (threadIdx.x == 0) *out = rocshmem_int_atomic_fetch_add(dst, v, pe);
}

__global__ void k_uint64_atomic_fetch_add(uint64_t* out, uint64_t* dst, uint64_t v, int pe) {
  if (threadIdx.x == 0) *out = rocshmem_uint64_atomic_fetch_add(dst, v, pe);
}

__global__ void k_fence() {
  if (threadIdx.x == 0) rocshmem_fence();
}

// ---- wave / work-group scope (every lane calls) --------------------------
__global__ void k_putmem_wave(char* dst, const char* src, size_t n, int pe) {
  rocshmem_putmem_wave(dst, src, n, pe);
}

__global__ void k_putmem_nbi_wave(char* dst, const char* src, size_t n, int pe) {
  rocshmem_putmem_nbi_wave(dst, src, n, pe);
}

__global__ void k_putmem_wg(char* dst, const char* src, size_t n, int pe) {
  rocshmem_putmem_wg(dst, src, n, pe);
}

__global__ void k_putmem_nbi_wg(char* dst, const char* src, size_t n, int pe) {
  rocshmem_putmem_nbi_wg(dst, src, n, pe);
}

__global__ void k_getmem_wg(char* dst, const char* src, size_t n, int pe) {
  rocshmem_getmem_wg(dst, src, n, pe);
}

__global__ void k_barrier_all() { rocshmem_barrier_all(); }
