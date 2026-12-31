/*
 * Copyright © Advanced Micro Devices, Inc., or its affiliates.
 *
 * SPDX-License-Identifier: MIT
 */

/**
 * @file self_modifying_code_kernels.cl
 * @brief Kernel whose machine code is rewritten by the host between dispatches
 *
 * Every work item stores the 32-bit literal of one s_mov_b32 instruction to
 * out[global id]. The host test finds that literal in the loaded kernel by
 * its initial value (0x5ca1ab1e, see kSmcMarker in self_modifying_code.cc),
 * overwrites it and dispatches the kernel again.
 *
 * ROCr invalidates the GPU code caches only when it loads code, so a wave
 * that should see the rewritten literal must run s_icache_inv first. When
 * invalidate is zero the instruction is skipped and the wave may execute the
 * literal that was cached by an earlier dispatch.
 */
__kernel void self_modifying_code(__global uint* out, uint invalidate) {
  uint value;

  if (invalidate) {
    __asm__ volatile("s_icache_inv");
  }

  // The literal is the patch site. Keep it in sync with kSmcMarker.
  __asm__ volatile("s_mov_b32 %0, 0x5ca1ab1e" : "=s"(value));

  out[get_global_id(0)] = value;
}
