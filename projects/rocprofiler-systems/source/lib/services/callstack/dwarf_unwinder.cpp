// Copyright (c) Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// libdwfl-based DWARF stack unwinder; see header for the contract.
// The class body lives in `impl` here so that the public header does not
// pull <elfutils/libdw.h> or <elfutils/libdwfl.h> into the files that
// include it.

#include "services/callstack/dwarf_unwinder.hpp"
#include "services/callstack/machine_snapshot.hpp"
#include "services/callstack/module_map.hpp"
#include "services/callstack/perf_regs.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <unordered_map>

#include <elfutils/libdw.h>
#include <elfutils/libdwfl.h>
#include <gelf.h>
#include <libelf.h>

#include <asm/perf_regs.h>
#include <elf.h>
#include <fcntl.h>
#include <sys/types.h>
#include <unistd.h>

namespace rocprofsys::services::callstack
{

namespace
{

namespace detail
{
/** Number of registers libdwfl needs from us (RAX..R15 + RIP per SysV). */
inline constexpr std::uint32_t k_dwarf_n_regs_x86_64 = 17;

/** DWARF x86_64 register number (System V ABI fig 3.36) and its perf slot. */
struct reg_pair
{
    std::uint32_t dwarf;
    std::uint32_t slot;
};

inline constexpr std::array<reg_pair, k_dwarf_n_regs_x86_64> k_reg_map = { {
    { .dwarf = 0, .slot = perf_slot_of(PERF_REG_X86_AX) },
    { .dwarf = 1, .slot = perf_slot_of(PERF_REG_X86_DX) },
    { .dwarf = 2, .slot = perf_slot_of(PERF_REG_X86_CX) },
    { .dwarf = 3, .slot = perf_slot_of(PERF_REG_X86_BX) },
    { .dwarf = 4, .slot = perf_slot_of(PERF_REG_X86_SI) },
    { .dwarf = 5, .slot = perf_slot_of(PERF_REG_X86_DI) },
    { .dwarf = 6, .slot = perf_slot_of(PERF_REG_X86_BP) },
    { .dwarf = 7, .slot = perf_slot_of(PERF_REG_X86_SP) },
    { .dwarf = 8, .slot = perf_slot_of(PERF_REG_X86_R8) },
    { .dwarf = 9, .slot = perf_slot_of(PERF_REG_X86_R9) },
    { .dwarf = 10, .slot = perf_slot_of(PERF_REG_X86_R10) },
    { .dwarf = 11, .slot = perf_slot_of(PERF_REG_X86_R11) },
    { .dwarf = 12, .slot = perf_slot_of(PERF_REG_X86_R12) },
    { .dwarf = 13, .slot = perf_slot_of(PERF_REG_X86_R13) },
    { .dwarf = 14, .slot = perf_slot_of(PERF_REG_X86_R14) },
    { .dwarf = 15, .slot = perf_slot_of(PERF_REG_X86_R15) },
    { .dwarf = 16, .slot = perf_slot_of(PERF_REG_X86_IP) },
} };

}  // namespace detail

}  // namespace

class dwarf_unwinder::impl
{
public:
    // The Dwfl is built on the first unwind, for the snapshot's time.
    explicit impl(const module_map& modules) noexcept
    : m_modules{ modules }
    , m_dwfl_callbacks{ make_callbacks() }
    {}

    ~impl()
    {
        if(m_dwfl != nullptr)
        {
            dwfl_end(m_dwfl);
        }
    }

    impl(const impl&)            = delete;
    impl& operator=(const impl&) = delete;
    impl(impl&&)                 = delete;
    impl& operator=(impl&&)      = delete;

    std::uint32_t unwind(const machine_snapshot& snap, std::uint64_t* out,
                         std::uint32_t max_frames) noexcept
    {
        refresh_modules();
        return unwind_frames(snap, out, max_frames);
    }

    void set_time(std::uint64_t timestamp_ns) noexcept { m_time_ns = timestamp_ns; }

private:
    std::uint32_t unwind_frames(const machine_snapshot& snap, std::uint64_t* out,
                                std::uint32_t max_frames) noexcept
    {
        if(m_dwfl == nullptr || out == nullptr || max_frames == 0 || snap.regs == nullptr)
        {
            return 0;
        }

        // A sample taken on a `ret` has already run the epilogue, but the
        // CFI for that address (clang emits `.cfi_def_cfa %rsp, 8` without
        // cancelling the "rbp saved at CFA-16" rule) still claims rbp is on
        // the stack. libdwfl would reload rbp from the popped slot and derail
        // on the next frame, so unwind from the state after the return.
        if(max_frames > 1 && is_return_instruction(snap.regs[k_perf_slot_rip]))
        {
            if(const std::uint32_t written = unwind_from_return(snap, out, max_frames);
               written != 0)
            {
                return written;
            }
        }
        // Code without CFI (PLT stub, ld.so, hand-written asm) cannot be unwound
        // by rule. libdwfl then falls back to the rbp chain, which stops after
        // one frame or yields a garbage return address. When the top of the
        // stack is a return address after a call, the leaf is still at its entry
        // and the caller chain is intact, so continue from that return address.
        const std::uint32_t walked = walk(snap, out, max_frames);
        if(max_frames > 1 && !has_cfi(snap.regs[k_perf_slot_rip]))
        {
            if(const std::uint32_t written =
                   unwind_from_return(snap, out, max_frames, true);
               written > 1)
            {
                return written;
            }
        }
        return walked;
    }

    /**
     * @brief Unwind a snapshot whose rip is on a return instruction.
     *
     * Emits rip as the first frame, then walks from the state the `ret`
     * produces: rip = [rsp], rsp += 8, every other register unchanged.
     * The caller walk starts at return_addr - 1 (inside the call), which is
     * also the call-site address every non-leaf frame is reported as.
     *
     * @param require_call Accept only a return address preceded by a call.
     * @return Number of frames written, or 0 when the return address cannot
     *         be read from the snapshot or is rejected (caller falls back to a
     *         plain walk).
     */
    std::uint32_t unwind_from_return(const machine_snapshot& snap, std::uint64_t* out,
                                     std::uint32_t max_frames,
                                     bool          require_call = false) noexcept
    {
        constexpr std::uint64_t k_word = sizeof(std::uint64_t);
        const std::uint64_t     rsp    = snap.regs[k_perf_slot_rsp];
        if(snap.stack.size() < k_word || rsp < snap.stack_addr ||
           rsp - snap.stack_addr > snap.stack.size() - k_word)
        {
            return 0;
        }
        std::uint64_t return_addr = 0;
        std::memcpy(&return_addr, snap.stack.data() + (rsp - snap.stack_addr), k_word);
        if(return_addr == 0 || (require_call && !follows_call(return_addr)))
        {
            return 0;
        }

        std::array<std::uint64_t, k_perf_dwarf_n_regs_x86_64> caller_regs{};
        std::copy_n(snap.regs, caller_regs.size(), caller_regs.begin());
        caller_regs[k_perf_slot_rip] = return_addr - 1;
        caller_regs[k_perf_slot_rsp] = rsp + k_word;
        const machine_snapshot caller_snap{ .regs       = caller_regs.data(),
                                            .stack_addr = snap.stack_addr,
                                            .stack      = snap.stack };

        out[0]                      = snap.regs[k_perf_slot_rip];
        const std::uint32_t written = walk(caller_snap, out + 1, max_frames - 1);
        if(written == 0)
        {
            return 0;
        }
        return written + 1;
    }

    /** True when the eh_frame or DWARF CFI of the module has a row for @p address. */
    bool has_cfi(std::uint64_t address) const noexcept
    {
        Dwfl_Module* const module = dwfl_addrmodule(m_dwfl, address);
        if(module == nullptr)
        {
            return false;
        }
        const auto covers = [address](Dwarf_CFI* cfi, Dwarf_Addr bias) {
            if(cfi == nullptr)
            {
                return false;
            }
            Dwarf_Frame* frame = nullptr;
            if(dwarf_cfi_addrframe(cfi, address - bias, &frame) != 0)
            {
                return false;
            }
            const std::unique_ptr<Dwarf_Frame, decltype(&::free)> owner{ frame, &::free };
            return true;
        };
        // libdwfl sets `bias`, so it is read only after the call has returned: as two
        // arguments of one call, the compiler may read it first.
        Dwarf_Addr       bias   = 0;
        Dwarf_CFI* const eh_cfi = dwfl_module_eh_cfi(module, &bias);
        if(covers(eh_cfi, bias))
        {
            return true;
        }
        Dwarf_CFI* const debug_cfi = dwfl_module_dwarf_cfi(module, &bias);
        return covers(debug_cfi, bias);
    }

    /**
     * @brief Length of the `FF /2` instruction, a call through a register or through
     *        memory, that starts with these ModRM and SIB bytes.
     *
     * @return Length from the FF opcode on, or 0 when ModRM is not that of a call.
     */
    static std::size_t indirect_call_bytes(std::uint8_t modrm, std::uint8_t sib) noexcept
    {
        constexpr std::uint8_t k_reg_mask = 0x38;
        constexpr std::uint8_t k_reg_call = 2U << 3U;
        constexpr std::uint8_t k_rm_mask  = 0x07;
        constexpr std::uint8_t k_rm_sib   = 4;
        constexpr std::uint8_t k_rm_disp  = 5;
        constexpr unsigned     k_mod_shift{ 6 };
        constexpr std::size_t  k_disp32_bytes = 4;

        if((modrm & k_reg_mask) != k_reg_call)
        {
            return 0;
        }
        const unsigned     mod      = modrm >> k_mod_shift;
        const std::uint8_t rm_field = modrm & k_rm_mask;
        // The opcode and ModRM, then SIB and the displacement.
        std::size_t length = 2;
        if(mod != 3 && rm_field == k_rm_sib)
        {
            ++length;
        }
        if(mod == 1)
        {
            length += 1;
        }
        // Mod 0 has a disp32 for RIP-relative operands and for a SIB without base.
        else if(mod == 2 ||
                (mod == 0 && (rm_field == k_rm_disp ||
                              (rm_field == k_rm_sib && (sib & k_rm_mask) == k_rm_disp))))
        {
            length += k_disp32_bytes;
        }
        return length;
    }

    /** True when the bytes before `return_addr` end a call instruction. */
    bool follows_call(std::uint64_t return_addr) const noexcept
    {
        constexpr std::uint8_t k_call_rel32 = 0xE8;
        constexpr std::uint8_t k_group5     = 0xFF;
        constexpr std::size_t  k_rel32_bytes{ 5 };
        // The longest of the call forms: FF, ModRM, SIB and disp32.
        constexpr std::size_t k_call_window_bytes = 7;

        std::array<std::uint8_t, k_call_window_bytes> code{};
        if(!read_code(return_addr - code.size(), code))
        {
            return false;
        }
        if(code[code.size() - k_rel32_bytes] == k_call_rel32)
        {
            return true;
        }
        // Prefixes precede the FF opcode, so they are of no concern here.
        for(std::size_t length = 2; length <= code.size(); ++length)
        {
            const std::size_t start = code.size() - length;
            // A 2-byte call has no SIB byte, and its value is then not used.
            const std::uint8_t sib = length > 2 ? code[start + 2] : 0;
            if(code[start] == k_group5 &&
               indirect_call_bytes(code[start + 1], sib) == length)
            {
                return true;
            }
        }
        return false;
    }

    /** True for ret, ret imm16 and their rep/bnd-prefixed forms. */
    bool is_return_instruction(std::uint64_t address) const noexcept
    {
        constexpr std::uint8_t k_ret_near     = 0xC3;
        constexpr std::uint8_t k_ret_near_imm = 0xC2;
        constexpr std::uint8_t k_prefix_rep   = 0xF3;
        constexpr std::uint8_t k_prefix_bnd   = 0xF2;

        std::array<std::uint8_t, 2> code{};
        if(!read_code(address, code))
        {
            return false;
        }
        const std::uint8_t opcode =
            (code[0] == k_prefix_rep || code[0] == k_prefix_bnd) ? code[1] : code[0];
        return opcode == k_ret_near || opcode == k_ret_near_imm;
    }

    /** Instruction bytes at @p addr, from the file of the module that holds it. */
    bool read_code(std::uint64_t addr, std::span<std::uint8_t> out) const noexcept
    {
        Dwfl_Module* const module = dwfl_addrmodule(m_dwfl, addr);
        Dwarf_Addr         bias   = 0;
        Elf* const  elf = module == nullptr ? nullptr : dwfl_module_getelf(module, &bias);
        std::size_t segments = 0;
        if(elf == nullptr || elf_getphdrnum(elf, &segments) != 0)
        {
            return false;
        }
        const std::uint64_t vaddr = addr - bias;
        for(std::size_t i = 0; i < segments; ++i)
        {
            GElf_Phdr segment{};
            if(gelf_getphdr(elf, static_cast<int>(i), &segment) == nullptr ||
               segment.p_type != PT_LOAD || vaddr < segment.p_vaddr ||
               vaddr + out.size() > segment.p_vaddr + segment.p_filesz)
            {
                continue;
            }
            const std::uint64_t file_offset =
                segment.p_offset + (vaddr - segment.p_vaddr);
            std::size_t       file_size = 0;
            const char* const file      = elf_rawfile(elf, &file_size);
            if(file == nullptr || file_offset + out.size() > file_size)
            {
                return false;
            }
            std::memcpy(out.data(), file + file_offset, out.size());
            return true;
        }
        return false;
    }

    /** Page-aligned address, in the file at @p path, of its first executable segment:
     *  the part of a module record's base_va that is not the load bias. */
    std::optional<std::uint64_t> exec_segment_vaddr(const std::string& path)
    {
        const auto [entry, is_new] = m_exec_vaddr.try_emplace(path);
        if(is_new)
        {
            entry->second = read_exec_segment_vaddr(path);
        }
        return entry->second;
    }

    static std::optional<std::uint64_t> read_exec_segment_vaddr(
        const std::string& path) noexcept
    {
        const int descriptor = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
        if(descriptor < 0)
        {
            return std::nullopt;
        }
        (void) elf_version(EV_CURRENT);
        Elf* const elf   = elf_begin(descriptor, ELF_C_READ_MMAP, nullptr);
        const auto vaddr = first_exec_segment_vaddr(elf);
        elf_end(elf);
        ::close(descriptor);
        return vaddr;
    }

    /** Page-aligned address of the first executable segment of @p elf, which may be
     *  null. */
    static std::optional<std::uint64_t> first_exec_segment_vaddr(Elf* elf) noexcept
    {
        std::size_t segments = 0;
        if(elf == nullptr || elf_getphdrnum(elf, &segments) != 0)
        {
            return std::nullopt;
        }
        const auto page_size = static_cast<std::uint64_t>(::sysconf(_SC_PAGESIZE));
        for(std::size_t i = 0; i < segments; ++i)
        {
            GElf_Phdr segment{};
            if(gelf_getphdr(elf, static_cast<int>(i), &segment) != nullptr &&
               segment.p_type == PT_LOAD && (segment.p_flags & PF_X) != 0)
            {
                return segment.p_vaddr & ~(page_size - 1);
            }
        }
        return std::nullopt;
    }

    /** The modules loaded at m_time_ns, each at its load bias. */
    void report_modules(Dwfl* dwfl)
    {
        for(const auto& mod : m_modules.loaded_at(m_time_ns))
        {
            if(mod.path.empty() || mod.path.front() != '/')
            {
                continue;
            }
            const auto vaddr = exec_segment_vaddr(mod.path);
            if(!vaddr.has_value() || *vaddr > mod.base_va)
            {
                continue;
            }
            (void) dwfl_report_elf(dwfl, mod.path.c_str(), mod.path.c_str(), /*fd=*/-1,
                                   static_cast<GElf_Addr>(mod.base_va - *vaddr),
                                   /*add_p_vaddr=*/true);
        }
    }

    /** A new Dwfl when other modules were loaded at m_time_ns. */
    void refresh_modules() noexcept
    {
        const auto set_id = m_modules.set_id_at(m_time_ns);
        if(m_dwfl != nullptr && set_id == m_set_id)
        {
            return;
        }
        m_set_id    = set_id;
        Dwfl* fresh = build_dwfl();
        if(fresh == nullptr)
        {
            return;
        }
        if(m_dwfl != nullptr)
        {
            dwfl_end(m_dwfl);
        }
        m_dwfl     = fresh;
        m_attached = false;
    }

    bool attach() noexcept
    {
        if(!m_attached)
        {
            m_attached =
                dwfl_attach_state(m_dwfl, /*elf=*/nullptr, /*pid=*/k_synthetic_tid,
                                  &k_thread_callbacks, &m_ts);
        }
        return m_attached;
    }

    std::uint32_t walk(const machine_snapshot& snap, std::uint64_t* out,
                       std::uint32_t max_frames) noexcept
    {
        if(m_dwfl == nullptr || out == nullptr || max_frames == 0 || snap.regs == nullptr)
        {
            return 0;
        }

        // dwfl_attach_state binds thread state to the Dwfl and may be called
        // only ONCE per session; a second call fails and would yield 0 frames
        // on every sample after the first. Attach once with a STABLE arg
        // (&m_ts) and reuse it: each unwind swaps the per-call snapshot/output
        // into m_ts and reruns dwfl_getthread_frames. This keeps the reported
        // modules / .eh_frame cached across the many samples it unwinds.
        if(!attach())
        {
            return 0;
        }

        m_ts.snap     = &snap;
        m_ts.out      = out;
        m_ts.cap      = max_frames;
        m_ts.n        = 0;
        m_ts.iterated = false;

        // dwfl_getthread_frames returns 0 on full success, -1 on partial
        // (returned via callback ABORT or libdw error). Either way m_ts.n
        // holds whatever frames libdwfl produced before stopping.
        (void) dwfl_getthread_frames(m_dwfl, k_synthetic_tid, &frame_cb, &m_ts);
        return m_ts.n;
    }

    // The kernel never assigns tid 0 to userspace; we pass 1 as a
    // synthetic id so libdwfl's per-thread iteration terminates after
    // the single snapshot we want to unwind.
    static constexpr pid_t k_synthetic_tid = 1;

    struct thread_state
    {
        const machine_snapshot* snap     = nullptr;
        std::uint64_t*          out      = nullptr;
        std::uint32_t           cap      = 0;
        std::uint32_t           n        = 0;
        bool                    iterated = false;
    };

    static Dwfl_Callbacks make_callbacks() noexcept
    {
        Dwfl_Callbacks callbacks{};
        callbacks.find_elf        = &dwfl_linux_proc_find_elf;
        callbacks.find_debuginfo  = &dwfl_standard_find_debuginfo;
        callbacks.section_address = &dwfl_offline_section_address;
        callbacks.debuginfo_path  = nullptr;
        return callbacks;
    }

    Dwfl* build_dwfl() noexcept
    {
        Dwfl* dwfl = dwfl_begin(&m_dwfl_callbacks);
        if(dwfl == nullptr)
        {
            return nullptr;
        }
        report_modules(dwfl);
        if(dwfl_report_end(dwfl, nullptr, nullptr) != 0)
        {
            dwfl_end(dwfl);
            return nullptr;
        }
        return dwfl;
    }

    static int frame_cb(Dwfl_Frame* state, void* arg) noexcept
    {
        auto* thread = static_cast<thread_state*>(arg);
        if(thread->n >= thread->cap)
        {
            return DWARF_CB_ABORT;
        }

        Dwarf_Addr program_counter = 0;
        bool       is_activation   = false;
        if(!dwfl_frame_pc(state, &program_counter, &is_activation))
        {
            return DWARF_CB_ABORT;
        }

        // A caller frame's pc is a return address; report the call site.
        auto frame_address = static_cast<std::uint64_t>(program_counter);
        if(!is_activation && frame_address != 0)
        {
            --frame_address;
        }
        thread->out[thread->n++] = frame_address;
        return (thread->n >= thread->cap) ? DWARF_CB_ABORT : DWARF_CB_OK;
    }

    static pid_t cb_next_thread(Dwfl* /*dwfl*/, void* dwfl_arg,
                                void** thread_argp) noexcept
    {
        auto* thread = static_cast<thread_state*>(dwfl_arg);
        if(thread->iterated)
        {
            *thread_argp = nullptr;
            return 0;
        }
        thread->iterated = true;
        *thread_argp     = thread;
        return k_synthetic_tid;
    }

    static bool cb_get_thread(Dwfl* /*dwfl*/, pid_t tid, void* dwfl_arg,
                              void** thread_argp) noexcept
    {
        if(tid != k_synthetic_tid)
        {
            return false;
        }
        *thread_argp = dwfl_arg;
        return true;
    }

    static bool cb_memory_read(Dwfl* /*dwfl*/, Dwarf_Addr addr, Dwarf_Word* result,
                               void* dwfl_arg) noexcept
    {
        const machine_snapshot* current = static_cast<thread_state*>(dwfl_arg)->snap;

        // The snapshot holds all the memory there is: a read outside it fails and ends
        // the stack.
        const auto offset =
            snapshot_word_offset(*current, static_cast<std::uint64_t>(addr));
        if(!offset)
        {
            return false;
        }
        std::memcpy(result, current->stack.data() + *offset, sizeof(Dwarf_Word));
        return true;
    }

    static bool cb_set_initial_registers(Dwfl_Thread* thread, void* thread_arg) noexcept
    {
        const auto*             current = static_cast<const thread_state*>(thread_arg);
        const machine_snapshot* snap    = current->snap;

        std::array<Dwarf_Word, detail::k_dwarf_n_regs_x86_64> dwarf_regs{};
        for(const auto& [dwarf, slot] : detail::k_reg_map)
        {
            dwarf_regs[dwarf] = snap->regs[slot];
        }

        return dwfl_thread_state_registers(thread, /*firstreg=*/0,
                                           /*nregs=*/detail::k_dwarf_n_regs_x86_64,
                                           dwarf_regs.data());
    }

    static inline const Dwfl_Thread_Callbacks k_thread_callbacks = {
        .next_thread           = &cb_next_thread,
        .get_thread            = &cb_get_thread,
        .memory_read           = &cb_memory_read,
        .set_initial_registers = &cb_set_initial_registers,
        .detach                = nullptr,
        .thread_detach         = nullptr
    };

    const module_map&                                             m_modules;
    std::uint64_t                                                 m_time_ns = 0;
    module_map::set_id                                            m_set_id;
    std::unordered_map<std::string, std::optional<std::uint64_t>> m_exec_vaddr;

    Dwfl_Callbacks m_dwfl_callbacks;
    Dwfl*          m_dwfl = nullptr;

    // Thread state bound once by dwfl_attach_state and reused for every
    // unwind() (see the comment in walk). cb_next_thread reads and sets
    // m_ts.iterated; the other callbacks use m_ts.snap/out/cap/n.
    thread_state m_ts{};
    bool         m_attached = false;
};

// ----- public delegating wrapper ------------------------------------------

dwarf_unwinder::dwarf_unwinder(const module_map& modules) noexcept
{
    // Any allocation failure leaves m_impl null; unwind() then returns 0 just as it
    // does when the underlying Dwfl* failed to initialize.
    try
    {
        m_impl = std::make_unique<impl>(modules);
    } catch(...)  // out of memory only (noexcept ctor contract)
    {
        m_impl.reset();
    }
}

void
dwarf_unwinder::set_time(std::uint64_t timestamp_ns) noexcept
{
    if(m_impl != nullptr)
    {
        m_impl->set_time(timestamp_ns);
    }
}

dwarf_unwinder::~dwarf_unwinder() = default;

std::size_t
dwarf_unwinder::unwind(const machine_snapshot&  snap,
                       std::span<std::uint64_t> out) noexcept
{
    if(m_impl == nullptr)
    {
        return 0;
    }
    return m_impl->unwind(snap, out.data(), static_cast<std::uint32_t>(out.size()));
}

}  // namespace rocprofsys::services::callstack
