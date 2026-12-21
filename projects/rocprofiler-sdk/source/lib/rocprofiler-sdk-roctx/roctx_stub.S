// MIT License
//
// Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
//
// Permission is hereby granted, free of charge, to any person obtaining a copy
// of this software and associated documentation files (the "Software"), to deal
// in the Software without restriction, including without limitation the rights
// to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
// copies of the Software, and to permit persons to whom the Software is
// furnished to do so, subject to the following conditions:
//
// The above copyright notice and this permission notice shall be included in all
// copies or substantial portions of the Software.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
// SOFTWARE.

#if defined(__has_include)
#    if __has_include(<cet.h>)
#        include <cet.h>
#    endif
#endif
#ifndef _CET_ENDBR
#    define _CET_ENDBR
#endif

// int roctxRangePushAReplayable(const char* message): explicit host-replay entry (and optional
// ROCTX_RANGE_REPLAY_ALIAS target for the C name roctxRangePushA)
// when built against the replay-aware roctx.h (declared returns_twice). x86-64 SysV ABI.
//
// Reads the hidden roctx_range_replay_table_ptr and calls its roctxRangePushAReplayable_fn (at
// offset 8) with a stack slot for a sigjmp_buf*. On the very first roctx call in the process,
// roctx_range_replay_table_ptr points to an init table whose push initializes rocprofiler-register
// and atomically publishes the live table. If a profiler armed host replay, this stub restores
// %rsp to the caller's exact call-site state and tail-calls glibc's __sigsetjmp@PLT so
// roctxRangePop's siglongjmp returns directly into the caller. Otherwise it returns the nesting
// level from push, like the plain roctxRangePushA.

    .text
    .globl  roctxRangePushAReplayable
    .type   roctxRangePushAReplayable, @function
roctxRangePushAReplayable:
    .cfi_startproc
    _CET_ENDBR
    sub     $24, %rsp                   // jmpbuf slot at 8(%rsp); keeps %rsp 16-byte aligned
    .cfi_adjust_cfa_offset 24
    movq    $0, 8(%rsp)
    lea     8(%rsp), %rsi               // arg2: &jmpbuf (arg1: message is already in %rdi)
    mov     roctx_range_replay_table_ptr(%rip), %rax
    call    *8(%rax)                    // roctxRangePushAReplayable_fn(message, &jmpbuf)
    mov     8(%rsp), %rdi
    add     $24, %rsp                   // restore stack to caller's call-site state
    .cfi_adjust_cfa_offset -24
    test    %rdi, %rdi
    jz      1f                          // not replayed: return push's nesting level in %eax
    mov     $1, %esi                    // savemask = 1
    jmp     __sigsetjmp@PLT             // returns 0 on pass 0, pass number on each replay
1:
    ret
    .cfi_endproc
    .size   roctxRangePushAReplayable, .-roctxRangePushAReplayable

    .section .note.GNU-stack,"",@progbits
