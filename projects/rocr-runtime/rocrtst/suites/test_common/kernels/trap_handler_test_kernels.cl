/*
 * Copyright © Advanced Micro Devices, Inc., or its affiliates.
 *
 * SPDX-License-Identifier: MIT
 */

/**
 * @file trap_handler_test_kernels.cl
 * @brief Test kernels for validating ROCr trap handler functionality
 *
 * These kernels intentionally trigger various GPU exceptions to test
 * the trap handler's ability to:
 * - Report queue errors via callback
 * - Map hardware exceptions to correct HSA status codes
 * - Handle S_TRAP instructions with different trap IDs
 */

/**
 * Test 1: S_TRAP Abort (trap_id = 2)
 *
 * Triggers s_trap 2 which maps to EC_QUEUE_WAVE_ABORT.
 * Expected HSA status: HSA_STATUS_ERROR_EXCEPTION
 */
__kernel void trap_abort(__global int *out) {
  int gid = get_global_id(0);
  out[gid] = gid;

  // s_trap 2 causes queue abort (EC_QUEUE_WAVE_ABORT)
  __asm__ volatile("s_trap 2");
}

/**
 * Test 2: Debugger Trap (trap_id = 3 / llvm.debugtrap)
 *
 * Triggers __builtin_debugtrap() which generates s_trap 3.
 * With no debugger attached, the trap handler advances the PC past the
 * instruction and resumes, so the kernel runs to completion and no queue
 * error is raised. A second store after the trap proves the wave actually
 * resumed and kept executing, rather than merely reaching the trap: a
 * handler that failed to advance the PC would re-enter the trap and the
 * dispatch would time out instead of completing with the wrong value.
 * Expected HSA status: HSA_STATUS_SUCCESS
 */
__kernel void trap_debugger(__global int *out) {
  int gid = get_global_id(0);
  out[gid] = gid;

  // __builtin_debugtrap generates s_trap 3
  __builtin_debugtrap();

  out[gid] = gid * 3;
}

/**
 * Test 3: Generic Trap (__builtin_trap)
 *
 * Triggers __builtin_trap(). The lowering is not the same everywhere: on the
 * gfx11.0 family, and on gfx11-generic, PRIV=1 makes the hardware treat
 * s_trap 2 as a no-op, so
 * LLVM emits a simulated trap - s_trap 2 followed by a doorbell query, an
 * explicit wave-abort interrupt and a halt loop - while every other
 * generation gets a bare s_trap 2. trap_abort pins the handler behaviour for
 * a raw s_trap 2; this kernel pins the compiler lowering contract, so the two
 * cover different regressions. Because the simulated trap raises the abort
 * interrupt itself, this kernel - unlike trap_abort - also reports on
 * gfx110X.
 * Expected HSA status: HSA_STATUS_ERROR_EXCEPTION
 */
__kernel void trap_generic(__global int *out) {
  int gid = get_global_id(0);
  out[gid] = gid;

  // __builtin_trap lowers to s_trap 2
  __builtin_trap();
}

/**
 * Test: Other Trap (s_trap 1)
 *
 * Triggers s_trap 1. Any trap ID other than 2 (abort) and 3 (debugtrap) is
 * reported as EC_QUEUE_WAVE_TRAP, so this distinguishes a non-abort trap from an
 * abort without needing a debugger. Like trap_abort, a bare s_trap is a no-op on
 * the gfx11.0 family, so the host test skips gfx110X.
 * Expected HSA status: HSA_STATUS_ERROR_EXCEPTION
 */
__kernel void trap_other(__global int *out) {
  int gid = get_global_id(0);
  out[gid] = gid;

  __asm__ volatile("s_trap 1");
}

/**
 * Test 4: Memory Violation (NULL pointer dereference)
 *
 * Dereferences a NULL pointer to trigger XNACK_ERROR or MEM_VIOL.
 * Expected HSA status: HSA_STATUS_ERROR_MEMORY_FAULT
 *
 * Note: The kernel argument 'ptr' should be passed as NULL from host.
 */
__kernel void trap_memory_violation(__global int *ptr, __global int *out) {
  int gid = get_global_id(0);

  // Write to output first so we can verify partial execution
  out[gid] = gid;

  // Dereference NULL pointer - triggers memory violation
  // ptr should be NULL when called for this test
  volatile int x = ptr[gid];
  out[gid] = x;
}

/**
 * Test 5: Illegal Instruction
 *
 * Executes an architecturally-illegal code word to raise the illegal
 * instruction exception.
 * Expected HSA status: HSA_STATUS_ERROR_ILLEGAL_INSTRUCTION
 *
 * The shader programming guide designates 0xFFFFFFFF illegal, and it is
 * unallocated on gfx9 through gfx12.5. Comprehensive opcode checking is a
 * gfx12 property, so an enumerated code word is required rather than an
 * arbitrary unallocated one. The test must not assert a PC value: the trap
 * is imprecise and the wave cannot resume.
 */
__kernel void trap_illegal_instruction(__global int *out) {
  int gid = get_global_id(0);
  out[gid] = gid;

  __asm__ volatile(".long 0xFFFFFFFF");
}

/**
 * Test 6: Aperture Violation (address outside every aperture)
 *
 * Accesses an address in the "hole" - outside the shared and private
 * apertures on gfx9 through gfx12.5.
 *
 * The outcome is not the same on both paths the hardware may take. The hole
 * check raises MEMVIOL, which the trap handler maps to an aperture violation
 * delivered through the queue error callback; address translation instead
 * raises XNACK_ERROR, which becomes a VM fault that never reaches that
 * callback and is only observable as a system fault event. The shader
 * programming guide documents both for a hole access, so the test runs in a
 * forked child and accepts either.
 */
__kernel void trap_aperture_violation(__global int *out) {
  int gid = get_global_id(0);
  out[gid] = gid;

  // Access a wild pointer address outside valid GPU memory
  // This address is intentionally invalid
  volatile __global int *wild_ptr = (__global int *)0xDEADBEEF00000000UL;
  volatile int x = wild_ptr[gid];
  out[gid] = x;
}

/**
 * Helper kernel: No trap (control test)
 *
 * Simple kernel that completes without triggering any trap.
 * Used as a control to verify the test infrastructure works.
 */
__kernel void trap_none(__global int *out) {
  int gid = get_global_id(0);
  out[gid] = gid * 2;
}
