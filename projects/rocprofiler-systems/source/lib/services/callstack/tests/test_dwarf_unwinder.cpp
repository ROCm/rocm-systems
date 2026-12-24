// Copyright (c) Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#include "services/callstack/dl_module_watcher.hpp"
#include "services/callstack/dwarf_unwinder.hpp"
#include "services/callstack/machine_snapshot.hpp"
#include "services/callstack/module_map.hpp"
#include "services/callstack/perf_regs.hpp"
#include "services/callstack/tests/captured_stack.hpp"

#include <gtest/gtest.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <span>
#include <vector>

#include <asm/perf_regs.h>
#include <sys/ucontext.h>
#include <ucontext.h>

// Functions that are never run: the unwinder gets their addresses as the RIP of a
// snapshot.
//
// Without .cfi_* directives: no unwind rule covers it. The nops in front of its label
// keep the bytes before it from being those of a `ret` or of a call.
// The other one has the rules that clang writes around an epilogue: at the `ret` they
// still say that rbp is at CFA-16, below the stack pointer.
asm(R"(
    .pushsection .text
    .skip 8, 0x90
    .globl k_callstack_test_leaf_without_cfi
    .hidden k_callstack_test_leaf_without_cfi
    .type k_callstack_test_leaf_without_cfi, @function
k_callstack_test_leaf_without_cfi:
    nop
    ret
    .size k_callstack_test_leaf_without_cfi, . - k_callstack_test_leaf_without_cfi

    .globl callstack_test_function_with_cfi
    .hidden callstack_test_function_with_cfi
    .globl k_callstack_test_ret_with_cfi
    .hidden k_callstack_test_ret_with_cfi
    .type callstack_test_function_with_cfi, @function
callstack_test_function_with_cfi:
    .cfi_startproc
    pushq %rbp
    .cfi_def_cfa_offset 16
    .cfi_offset %rbp, -16
    popq %rbp
    .cfi_def_cfa %rsp, 8
k_callstack_test_ret_with_cfi:
    ret
    .cfi_endproc
    .size callstack_test_function_with_cfi, . - callstack_test_function_with_cfi
    .popsection
)");

// Call instructions that are never run, and ones that only look like a call. Each
// label is behind the instruction: where its return address would point. The nops keep
// the bytes of one from belonging to the next.
asm(R"(
    .macro callstack_test_site name, instruction:vararg
    .skip 8, 0x90
    \instruction
    .globl k_callstack_test_\name
    .hidden k_callstack_test_\name
k_callstack_test_\name:
    .endm

    .pushsection .text
    callstack_test_site call_register, call *%rax
    callstack_test_site call_extended_register, call *%r8
    // The low bits of r12 and r13 are those of rsp and rbp, which in the memory forms
    // announce a SIB byte and a displacement.
    callstack_test_site call_register_r12, call *%r12
    callstack_test_site call_register_r13, call *%r13
    callstack_test_site call_memory, call *(%rax)
    callstack_test_site call_memory_disp8, call *8(%rbx)
    callstack_test_site call_memory_sib, call *(%rsp)
    callstack_test_site call_memory_sib_disp8, call *8(%rsp)
    callstack_test_site call_memory_rip, call *0x100(%rip)
    callstack_test_site call_memory_disp32, call *0x100(%rbx)
    callstack_test_site call_memory_sib_disp32, call *0x100(%rsp)
    callstack_test_site call_memory_sib_no_base, call *0x100(,%rax,8)
    callstack_test_site jump_memory, jmp *8(%rbx)
    callstack_test_site push_memory, pushq 8(%rbx)
    // call *disp8(%rbx) without its displacement.
    callstack_test_site call_cut_short, .byte 0xff, 0x53
    // call *(%rax), and one byte behind it.
    callstack_test_site call_with_a_byte_more, .byte 0xff, 0x10, 0x00
    // call *(%rsp), and four bytes behind it: only a SIB without base has a disp32.
    callstack_test_site call_sib_with_a_disp32, .byte 0xff, 0x14, 0x24, 0, 0, 0, 0
    .popsection
    .purgem callstack_test_site
)");

extern "C" const char k_callstack_test_call_register[];
extern "C" const char k_callstack_test_call_extended_register[];
extern "C" const char k_callstack_test_call_register_r12[];
extern "C" const char k_callstack_test_call_register_r13[];
extern "C" const char k_callstack_test_call_memory[];
extern "C" const char k_callstack_test_call_memory_disp8[];
extern "C" const char k_callstack_test_call_memory_sib[];
extern "C" const char k_callstack_test_call_memory_sib_disp8[];
extern "C" const char k_callstack_test_call_memory_rip[];
extern "C" const char k_callstack_test_call_memory_disp32[];
extern "C" const char k_callstack_test_call_memory_sib_disp32[];
extern "C" const char k_callstack_test_call_memory_sib_no_base[];
extern "C" const char k_callstack_test_jump_memory[];
extern "C" const char k_callstack_test_push_memory[];
extern "C" const char k_callstack_test_call_cut_short[];
extern "C" const char k_callstack_test_call_with_a_byte_more[];
extern "C" const char k_callstack_test_call_sib_with_a_disp32[];
extern "C" const char k_callstack_test_leaf_without_cfi[];
extern "C" const char k_callstack_test_ret_with_cfi[];

namespace rocprofsys::services::callstack
{
namespace
{
/// A snapshot of level_3(), which level_2() and level_1() called.
struct call_chain
{
    captured_stack stack;
    // The return address of level_1, level_2 and level_3.
    std::array<std::uint64_t, 3> returns{};
    // Where level_2 keeps its return address.
    std::uint64_t level_2_return_at = 0;
    // The frame pointer of level_3.
    std::uint64_t level_3_frame = 0;
};

std::uint64_t
address_of(const void* code)
{
    // The unwinder works with addresses as numbers.
    return reinterpret_cast<std::uint64_t>(code);
}

// The asm statement after each call keeps it from becoming a tail call.
__attribute__((noinline)) void
level_3(call_chain& chain)
{
    chain.returns[2] = address_of(__builtin_return_address(0));
    // Asking for the frame address makes the compiler keep a frame pointer here, also
    // in an optimized build: level_3 cannot be unwound without the right rbp.
    chain.level_3_frame = address_of(__builtin_frame_address(0));
    ucontext_t context{};
    getcontext(&context);
    chain.stack = capture_stack(context);
    asm volatile("" ::: "memory");
}

__attribute__((noinline)) void
level_2(call_chain& chain)
{
    chain.returns[1] = address_of(__builtin_return_address(0));
    // The frame pointer points at the saved one, and the return address follows it.
    chain.level_2_return_at =
        address_of(__builtin_frame_address(0)) + sizeof(std::uint64_t);
    level_3(chain);
    asm volatile("" ::: "memory");
}

__attribute__((noinline)) void
level_1(call_chain& chain)
{
    chain.returns[0] = address_of(__builtin_return_address(0));
    level_2(chain);
    asm volatile("" ::: "memory");
}

/**
 * @brief The state at the entry of a function that level_3() would call: the captured
 *        RIP, which follows a call, is the return address on the stack.
 */
captured_stack
entered_from(const captured_stack& caller, std::uint64_t instruction)
{
    constexpr std::size_t k_word = sizeof(std::uint64_t);

    captured_stack entered = caller;
    entered.stack.insert(entered.stack.begin(), k_word, std::byte{ 0 });
    std::memcpy(entered.stack.data(), &caller.regs[k_perf_slot_rip], k_word);
    entered.stack_addr -= k_word;
    entered.regs[k_perf_slot_rsp] -= k_word;
    entered.regs[k_perf_slot_rip] = instruction;
    return entered;
}

class dwarf_unwinder_test_interface : public ::testing::Test
{
protected:
    static constexpr std::size_t k_max_frames = 64;

    void SetUp() override
    {
        const auto list = dl_module_watcher{}.snapshot();
        m_loaded_ns     = list.wall_ns;
        m_modules.apply(list);
        m_unwinder.set_time(m_loaded_ns);
        level_1(m_chain);
        ASSERT_FALSE(m_chain.stack.stack.empty());
    }

    std::vector<std::uint64_t> unwind(const machine_snapshot& snap,
                                      std::size_t             limit = k_max_frames)
    {
        std::array<std::uint64_t, k_max_frames> frames{};
        const auto count = m_unwinder.unwind(snap, std::span{ frames }.first(limit));
        return { frames.begin(), frames.begin() + static_cast<std::ptrdiff_t>(count) };
    }

    /// The first frames of the chain: the captured RIP, then the calls in level_2(),
    /// level_1() and the test.
    [[nodiscard]] std::vector<std::uint64_t> chain_frames() const
    {
        return { m_chain.stack.regs[k_perf_slot_rip], m_chain.returns[2] - 1,
                 m_chain.returns[1] - 1, m_chain.returns[0] - 1 };
    }

    /// The first @p count frames of @p frames.
    static std::vector<std::uint64_t> first(const std::vector<std::uint64_t>& frames,
                                            std::size_t                       count)
    {
        if(frames.size() < count)
        {
            return frames;
        }
        return { frames.begin(), frames.begin() + static_cast<std::ptrdiff_t>(count) };
    }

    /// Frames of a sample at the entry of the leaf without CFI, with
    /// @p return_address on top of its stack.
    std::vector<std::uint64_t> unwind_leaf(std::uint64_t return_address)
    {
        const auto leaf    = address_of(k_callstack_test_leaf_without_cfi);
        auto       entered = entered_from(m_chain.stack, leaf);
        std::memcpy(entered.stack.data(), &return_address, sizeof(return_address));
        return unwind(entered.view());
    }

    module_map     m_modules;
    dwarf_unwinder m_unwinder{ m_modules };
    std::uint64_t  m_loaded_ns = 0;
    call_chain     m_chain;
};
}  // namespace

TEST_F(dwarf_unwinder_test_interface, own_stack_gives_the_call_chain_innermost_first)
{
    const auto frames = unwind(m_chain.stack.view());

    EXPECT_GT(frames.size(), chain_frames().size());
    EXPECT_EQ(first(frames, chain_frames().size()), chain_frames());
}

TEST_F(dwarf_unwinder_test_interface, frame_limit_cuts_the_outermost_frames)
{
    EXPECT_EQ(unwind(m_chain.stack.view(), 2), first(chain_frames(), 2));
    EXPECT_EQ(unwind(m_chain.stack.view(), 1), first(chain_frames(), 1));
    EXPECT_TRUE(unwind(m_chain.stack.view(), 0).empty());
}

TEST_F(dwarf_unwinder_test_interface, short_stack_copy_ends_the_chain)
{
    auto snap = m_chain.stack.view();
    ASSERT_GT(unwind(snap).size(), 2U);

    // Up to the return address of level_2(), which is left out.
    snap.stack = snap.stack.first(m_chain.level_2_return_at - snap.stack_addr);

    EXPECT_EQ(unwind(snap), first(chain_frames(), 2));
}

TEST_F(dwarf_unwinder_test_interface, sample_on_a_ret_continues_at_the_caller)
{
    const auto ret     = address_of(k_callstack_test_ret_with_cfi);
    const auto entered = entered_from(m_chain.stack, ret);
    ASSERT_EQ(m_chain.stack.regs[perf_slot_of(PERF_REG_X86_BP)], m_chain.level_3_frame);

    // The `ret`, the call in level_3() that the pushed address follows, and its chain.
    auto expected = chain_frames();
    expected.front() -= 1;
    expected.insert(expected.begin(), ret);

    EXPECT_EQ(first(unwind(entered.view()), expected.size()), expected);
    EXPECT_EQ(unwind(entered.view(), 2), first(expected, 2));
}

TEST_F(dwarf_unwinder_test_interface, leaf_without_cfi_continues_at_the_caller)
{
    const auto leaf    = address_of(k_callstack_test_leaf_without_cfi);
    const auto entered = entered_from(m_chain.stack, leaf);

    auto expected = chain_frames();
    expected.front() -= 1;
    expected.insert(expected.begin(), leaf);

    EXPECT_EQ(first(unwind(entered.view()), expected.size()), expected);
    EXPECT_EQ(unwind(entered.view(), 2), first(expected, 2));
}

TEST_F(dwarf_unwinder_test_interface,
       leaf_without_cfi_ignores_a_top_of_stack_that_follows_no_call)
{
    const auto leaf    = address_of(k_callstack_test_leaf_without_cfi);
    auto       entered = entered_from(m_chain.stack, leaf);
    // An address in code with only nops before it.
    const std::uint64_t no_return_address = leaf + 1;
    std::memcpy(entered.stack.data(), &no_return_address, sizeof(no_return_address));

    const auto frames = unwind(entered.view());

    ASSERT_GE(frames.size(), 2U);
    EXPECT_EQ(frames[0], leaf);
    EXPECT_NE(frames[1], no_return_address - 1);
}

TEST_F(dwarf_unwinder_test_interface,
       leaf_without_cfi_keeps_a_caller_that_calls_indirectly)
{
    const auto       leaf = address_of(k_callstack_test_leaf_without_cfi);
    const std::array k_sites{
        k_callstack_test_call_register,
        k_callstack_test_call_extended_register,
        k_callstack_test_call_register_r12,
        k_callstack_test_call_register_r13,
        k_callstack_test_call_memory,
        k_callstack_test_call_memory_disp8,
        k_callstack_test_call_memory_sib,
        k_callstack_test_call_memory_sib_disp8,
        k_callstack_test_call_memory_rip,
        k_callstack_test_call_memory_disp32,
        k_callstack_test_call_memory_sib_disp32,
        k_callstack_test_call_memory_sib_no_base,
    };

    for(std::size_t i = 0; i < k_sites.size(); ++i)
    {
        SCOPED_TRACE(i);
        const auto        return_address = address_of(k_sites[i]);
        const std::vector expected{ leaf, return_address - 1 };

        EXPECT_EQ(first(unwind_leaf(return_address), expected.size()), expected);
    }
}

TEST_F(dwarf_unwinder_test_interface,
       leaf_without_cfi_ignores_bytes_that_only_look_like_a_call)
{
    const std::array k_sites{
        k_callstack_test_jump_memory,
        k_callstack_test_push_memory,
        k_callstack_test_call_cut_short,
        k_callstack_test_call_with_a_byte_more,
        k_callstack_test_call_sib_with_a_disp32,
    };

    for(std::size_t i = 0; i < k_sites.size(); ++i)
    {
        SCOPED_TRACE(i);
        const auto return_address = address_of(k_sites[i]);

        const auto frames = unwind_leaf(return_address);

        ASSERT_GE(frames.size(), 1U);
        EXPECT_EQ(frames.front(), address_of(k_callstack_test_leaf_without_cfi));
        EXPECT_TRUE(frames.size() == 1 || frames[1] != return_address - 1);
    }
}

TEST_F(dwarf_unwinder_test_interface, no_module_at_the_time_gives_no_frames)
{
    // A good unwind first: the change of modules then replaces what it has set up.
    EXPECT_EQ(first(unwind(m_chain.stack.view()), chain_frames().size()), chain_frames());

    m_unwinder.set_time(m_loaded_ns - 1);
    EXPECT_TRUE(unwind(m_chain.stack.view()).empty());

    m_unwinder.set_time(m_loaded_ns);
    EXPECT_EQ(first(unwind(m_chain.stack.view()), chain_frames().size()), chain_frames());
}
}  // namespace rocprofsys::services::callstack
