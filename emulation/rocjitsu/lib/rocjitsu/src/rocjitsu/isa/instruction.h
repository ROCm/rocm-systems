// Copyright (c) 2025-2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

/// @file instruction.h
/// @brief Abstract instruction representation with operands, flags, and dynamic state.

#ifndef ROCJITSU_ISA_INSTRUCTION_H_
#define ROCJITSU_ISA_INSTRUCTION_H_

#include "rocjitsu/isa/arch/amdgpu/shared/execution_block.h"
#include "rocjitsu/isa/arch/amdgpu/shared/instruction_encoding.h"
#include "rocjitsu/isa/arch/amdgpu/shared/instruction_metadata.h"
#include "rocjitsu/isa/arch/amdgpu/shared/memory_issue.h"
#include "rocjitsu/isa/isa_family.h"
#include "rocjitsu/isa/operand.h"
#include "rocjitsu/result.h"
#include "util/intrusive_list.h"

#include <array>
#include <cassert>
#include <concepts>
#include <cstdint>
#include <initializer_list>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <type_traits>
#include <typeinfo>
#include <utility>
#include <vector>

namespace rocjitsu {

namespace amdgpu {
enum class WaitCounterKind : uint8_t;
}

/// @brief Instruction property flags.
enum InstFlags : uint64_t {
  /// @brief Unconditional branch.
  BRANCH = 1,
  /// @brief Conditional branch.
  COND_BRANCH = (1ULL << 1),
  /// @brief Indirect branch (target from register).
  INDIRECT_BRANCH = (1ULL << 2),
  /// @brief Indirect call (target from register, returns to fallthrough).
  INDIRECT_CALL = (1ULL << 3),
  /// @brief Terminates the program.
  PROGRAM_TERMINATOR = (1ULL << 4),
  /// @brief Executes immediately without scheduling latency.
  IMMEDIATELY_EXECUTED = (1ULL << 5),
  /// @brief Memory operation (load or store).
  MEMORY_OP = (1ULL << 6),
  /// @brief Wait-counter instruction (s_waitcnt, s_wait_loadcnt, s_wait_storecnt, etc.).
  WAITCNT = (1ULL << 7),
  /// @brief Barrier instruction (s_barrier, s_barrier_signal, s_barrier_wait).
  BARRIER = (1ULL << 8),
  /// @brief Matrix FMA instruction (v_mfma_*, v_smfmac_*).
  MFMA = (1ULL << 9),
  /// @brief AccVGPR move instruction (v_accvgpr_write, v_accvgpr_read, v_accvgpr_mov).
  ACCVGPR = (1ULL << 10),
  /// @brief Destination update is conditional and must not kill the old value.
  PREDICATED_DEF = (1ULL << 11),
  /// @brief Executes regardless of the EXEC mask (e.g. branches).
  IGNORES_EXEC = (1ULL << 12),
  /// @brief May write the EXEC mask regardless of DST operands.
  WRITES_EXEC = (1ULL << 13),
  /// @brief The destination value is a scalar plain copy of a single source operand
  /// (e.g. s_mov). Lets EXEC-state analysis prove an all-ones EXEC write from an
  /// all-ones source.
  RESULT_COPY = (1ULL << 14),
  /// @brief The destination value is the scalar bitwise pure OR of the source operands
  /// (e.g. s_or, s_or_saveexec). Pure OR with an all-ones operand is all-ones
  /// regardless of the others.
  RESULT_OR = (1ULL << 15),
  /// @brief Candidate for an asynchronous memory completion counter, including
  /// instructions with no memory payload or register result.
  MEMORY_WAIT_PRODUCER = (1ULL << 16),
  /// @brief Instruction contains an embedded memory-completion wait field.
  EMBEDDED_MEMORY_WAIT = (1ULL << 17),
  /// @brief Non-control-flow instruction that implicitly drains gfx1250 XCNT.
  XCNT_DRAIN = (1ULL << 19),
  /// @brief This ISA suppresses issue of this instruction while MODE.VSKIP is set.
  VSKIP_AFFECTED = (1ULL << 20),
  /// @brief Probe listed operands for VGPR accesses, including partial writes.
  /// Built-in execution decoders clear this flag for a wider tied input.
  DIRECT_REGISTER_ACCESSES = (1ULL << 21),
  /// @brief Unconditional full-dword memory results described by the decoded destinations.
  SIMPLE_MEMORY_RESULT = (1ULL << 22),
  /// @brief Uses the CDNA1-4 conditional branch stack (S_CBRANCH_{G,I}_FORK,
  /// S_CBRANCH_JOIN). Its entries live in SGPRs selected by MODE.CSP at run time;
  /// uniform forks and joins that fall through leave the stack unchanged.
  /// @details implicit_uses() and implicit_defs() report the static s[0:31] superset
  /// for analysis. fork_stack_access() and join_stack_access() in shared/branch_stack.h
  /// report the entry touched by one execution for the memory-wait scoreboard.
  BRANCH_STACK = (1ULL << 23),
  /// @brief Memory result lanes depend on controls beyond EXEC and issue masking.
  CONDITIONAL_MEMORY_LANES = (1ULL << 24),
  /// @brief Matrix execution accesses register lanes independently of EXEC.
  MATRIX_REGISTER_ACCESSES = (1ULL << 25),
  /// @brief Decoded MFMA broadcast size exceeds its architectural block count.
  INVALID_MFMA_BROADCAST = (1ULL << 26),
  /// @brief Decoded VOPD operands violate a qualified bank or source restriction.
  INVALID_VOPD_OPERANDS = (1ULL << 27),
  /// @brief IU DOT/WMMA has undefined NEG[2] or NEG_HI modifiers.
  INVALID_IU_MODIFIERS = (1ULL << 28),
  /// @brief A qualified scalar data tuple violates its ISA alignment requirement.
  MISALIGNED_SCALAR_DATA = (1ULL << 29),
  /// @brief Encoded for the scalar ALU (SOP1, SOP2, SOPC, SOPK, SOPP), including
  /// waits, barriers, messages, no-ops and the PC writers.
  /// @details SALU, VALU, SMEM, VMEM and LDS classify the encoding: the generator
  /// sets at most one of them, from the encoding alone. amdgpu_execution_block()
  /// applies policy on top of them; see amdgpu::ExecutionBlock.
  SALU = (1ULL << 30),
  /// @brief Encoded for the vector ALU (VOP*, VOPD, VINTERP), including matrix and
  /// transcendental operations.
  VALU = (1ULL << 31),
  /// @brief Encoded for scalar memory (SMEM), including scalar cache maintenance
  /// and the SMEM timestamp reads.
  SMEM = (1ULL << 32),
  /// @brief Encoded for vector memory: buffer, flat, global, scratch, image and
  /// tensor.
  VMEM = (1ULL << 33),
  /// @brief Encoded for LDS (DS, LDS-direct), including GWS and the DS no-op.
  LDS = (1ULL << 34),
  /// @brief Evaluated by the VALU transcendental unit: rcp, rsq, sqrt, exp, log,
  /// sin, cos and tanh, including their pseudo-scalar forms.
  /// @details An operation (unit) classification, not the S_DELAY_ALU TRANS
  /// dependency class. It covers every data width, so F64 forms such as
  /// v_rcp_f64 are included although the ISA tracks them as ordinary VALU for
  /// delay purposes, and matrix operations are excluded although CDNA5 tracks
  /// small-data WMMA as TRANS. A consumer that needs the delay class must apply
  /// those target-specific rules itself.
  TRANSCENDENTAL = (1ULL << 35),
  /// @brief May sleep or halt its wave (s_sleep, s_sleep_var, s_monitor_sleep,
  /// s_sethalt, s_sendmsghalt).
  /// @details Whether it does depends on operands and execution state; for
  /// example, s_sethalt 0 clears the halt bit.
  SUSPENDS_WAVE = (1ULL << 36),
  /// @brief Marks architectural PC writers, including trap entry and return.
  /// @details Direct conditional branches additionally carry COND_BRANCH and a
  /// decoded displacement. Query writes_pc() for the combined classification.
  WRITES_PC = (1ULL << 37),
  /// @brief Software trap instruction (s_trap).
  SOFTWARE_TRAP = (1ULL << 38),
  /// @brief The trailing DWORD of the VGPR result can preserve the shader's incoming value,
  /// even at full EXEC. Memory feedback writes only lanes with a fault or warning.
  CONDITIONAL_LAST_VGPR_DEF = (1ULL << 44),
  /// @brief The memory result requires one additional allocated VGPR which it never writes.
  /// A dropped texture fetch with TFE and no LWE checks this slot at issue.
  RESERVES_UNWRITTEN_VGPR = (1ULL << 39),
  /// Ordinary indexed GFX11 GDS reads inputs and writes results in the first active lane.
  FIRST_ACTIVE_MEMORY_LANE = (1ULL << 40),
  /// Global transpose addresses come from lanes 0-31. Each wave64 lane gets half the encoded width.
  COMPACT_WAVE64_MEMORY_RESULT = (1ULL << 41),
  /// Global load-transpose instructions acquire no register operands when EXEC is zero.
  GLOBAL_TRANSPOSE_LOAD = (1ULL << 43),
  /// The decoded VDATA tuple includes a trailing allocation-only status word.
  /// RESERVES_UNWRITTEN_VGPR instead extends the decoded tuple for allocation.
  INCLUDES_UNWRITTEN_LAST_VGPR = (1ULL << 42),
  /// CDNA5 packed widening disallows overlap after applying each operand's VGPR bank.
  CHECK_CVT_SCALE_OVERLAP = (1ULL << 45),
  /// CDNA5 Table 37 reserves FP8/BF8 scale selectors 12..15.
  RESERVED_CVT_SCALE_SELECTOR = (1ULL << 46),
  /// @brief Matrix arithmetic, including MFMA, WMMA and their sparse forms.
  MATRIX_OP = (1ULL << 47),
  /// @brief Reads the current PC as an input, including PC-relative calculations.
  READS_PC = (1ULL << 48),
  /// @brief Interpolation operation with interpolation-specific register rules.
  INTERPOLATION = (1ULL << 49),
  /// @brief M0-relative scalar source or destination register addressing.
  RELATIVE_SGPR_SOURCE = (1ULL << 50),
  RELATIVE_SGPR_DESTINATION = (1ULL << 51),
  /// @brief M0-relative vector source or destination register addressing.
  RELATIVE_VGPR_SOURCE = (1ULL << 52),
  RELATIVE_VGPR_DESTINATION = (1ULL << 53),
  /// @brief A transfer into or out of LDS using another memory address space.
  MEMORY_TO_LDS = (1ULL << 54),
  MEMORY_FROM_LDS = (1ULL << 55),
  /// @brief Memory data uses D16 register packing, including whole packed tuples.
  /// @details This describes register data layout, not whether a particular
  /// destination preserves bytes. A packed pair can write a complete DWORD.
  D16_MEMORY_DATA = (1ULL << 56),
  /// The target cannot supply a repeatable value for an explicit VALU source.
  NONDETERMINISTIC_VALU_SOURCE = (1ULL << 57),
  /// @brief On a validated target decode, listed operands cover every register
  /// access except implicit EXEC, VCC, SCC and M0. Dynamic addressing,
  /// allocation and delegates still require issue-time checks.
  EXPLICIT_REGISTER_ACCESSES = (1ULL << 58)
};

class BasicBlock;

/// @brief Base class for opaque per-instruction dynamic state.
///
/// @details ISA backends attach subclasses to carry mutable pipeline state (e.g.,
/// computed addresses, response buffers) that lives outside the autogenerated
/// encoding classes. The base class is ISA-neutral.
class DynamicInstState {
public:
  virtual ~DynamicInstState() = default;

  /// @brief Backend-defined tag for pipeline routing or dispatch.
  /// @returns Tag value.
  uint8_t tag() const { return tag_; }
  void set_tag(uint8_t t) { tag_ = t; }

  /// @brief Release operation-scoped ownership after successful completion.
  /// @details Return true only when this state supports reset_for_reuse() and
  /// retains no external resources. Instruction hides retired storage until
  /// the next execution explicitly acquires, resets, and publishes it.
  virtual bool retire_for_reuse() noexcept { return false; }

protected:
  uint8_t tag_ = 0;

private:
  friend class Instruction;
  bool active_ = true;
};

/// @brief Abstract base class that defines the API for an instruction.
class Instruction : public util::IListNode<Instruction, util::IListParent<BasicBlock>> {
public:
  /// @brief Function pointer type for direct (non-virtual) execute dispatch.
  /// @param self The instruction instance.
  /// @param ctx  ISA-specific execution context (cast to concrete type by impl).
  using ExecuteFn = void (*)(Instruction &self, void *ctx);

  /// @brief Construct an instruction with the given mnemonic.
  /// @param[in] mnemonic Human-readable mnemonic (must point to static storage
  ///            or storage that outlives the instruction — typically a string
  ///            literal or a member of the encoding base class).
  Instruction(std::string_view mnemonic, ExecuteFn exec, uint64_t src_loc = 0)
      : execute(exec), src_loc_(src_loc), mnemonic_(mnemonic) {}
  virtual ~Instruction() = default;

  /// @brief Pool allocator hooks, set by the decoder's enable_pool().
  /// @details Pool users must allocate and free on the bound thread while their
  /// pool is active, with the decoder outliving its pooled instructions.
  /// CU execution instead forces heap allocation so instructions can survive
  /// quanta and worker migration.
  using AllocFn = void *(*)(void *pool, size_t size);
  using DeallocFn = void (*)(void *pool, void *ptr);
  static thread_local inline AllocFn alloc_fn_;
  static thread_local inline DeallocFn dealloc_fn_;
  static thread_local inline void *alloc_pool_;

  /// @brief Temporarily force instruction allocations onto the heap.
  ///
  /// @details C ABI entry points use this guard when instructions can outlive
  /// the decoder that produced them. It preserves the ambient allocator hooks
  /// and restores them on scope exit. Decoder destruction invalidates matching
  /// saved hooks so a scope never restores a pointer to a dead pool.
  class ScopedHeapAllocation {
  public:
    ScopedHeapAllocation()
        : saved_alloc_fn_(alloc_fn_), saved_dealloc_fn_(dealloc_fn_),
          saved_alloc_pool_(alloc_pool_), previous_scope_(active_scope_) {
      active_scope_ = this;
      alloc_fn_ = nullptr;
      dealloc_fn_ = nullptr;
      alloc_pool_ = nullptr;
    }

    ~ScopedHeapAllocation() {
      assert(active_scope_ == this && "allocation guards must be destroyed in stack order");
      alloc_fn_ = saved_alloc_fn_;
      dealloc_fn_ = saved_dealloc_fn_;
      alloc_pool_ = saved_alloc_pool_;
      active_scope_ = previous_scope_;
    }

    ScopedHeapAllocation(const ScopedHeapAllocation &) = delete;
    ScopedHeapAllocation &operator=(const ScopedHeapAllocation &) = delete;
    ScopedHeapAllocation(ScopedHeapAllocation &&) = delete;
    ScopedHeapAllocation &operator=(ScopedHeapAllocation &&) = delete;

  private:
    friend class Instruction;

    static thread_local inline ScopedHeapAllocation *active_scope_;
    AllocFn saved_alloc_fn_;
    DeallocFn saved_dealloc_fn_;
    void *saved_alloc_pool_;
    ScopedHeapAllocation *previous_scope_;
  };

  /// @brief Remove every active or saved reference to an allocator pool.
  /// @param[in] pool Pool that is being disabled or destroyed.
  static void invalidate_allocator_pool(void *pool) {
    if (alloc_pool_ == pool) {
      alloc_fn_ = nullptr;
      dealloc_fn_ = nullptr;
      alloc_pool_ = nullptr;
    }
    for (auto *scope = ScopedHeapAllocation::active_scope_; scope; scope = scope->previous_scope_) {
      if (scope->saved_alloc_pool_ != pool) {
        continue;
      }
      scope->saved_alloc_fn_ = nullptr;
      scope->saved_dealloc_fn_ = nullptr;
      scope->saved_alloc_pool_ = nullptr;
    }
  }

  static void *operator new(size_t size) {
    if (alloc_fn_) {
      return alloc_fn_(alloc_pool_, size);
    }
    return ::operator new(size);
  }

  static void operator delete(void *ptr) noexcept {
    if (dealloc_fn_) {
      dealloc_fn_(alloc_pool_, ptr);
      return;
    }
    ::operator delete(ptr);
  }

  Instruction(const Instruction &) = delete;
  Instruction &operator=(const Instruction &) = delete;
  Instruction(Instruction &&) = delete;
  Instruction &operator=(Instruction &&) = delete;

  /// @brief Direct execute dispatch.  Callers invoke as:
  ///   ``inst->execute(*inst, &ctx)``
  /// Each derived instruction class sets this to a trampoline that calls
  /// its ``execute_impl()`` method. In a model-only DBT image this is nullptr
  /// and must not be called. No virtual dispatch.
  /// This is a low-level backend callback. AMDGPU callers should use the CU's
  /// execute_instruction() API to reset and check simulator execution failures.
  /// @details Decoded operands are immutable after construction, except for
  /// temporary read delegation through ScopedOperandDelegate on the execution
  /// thread. The decoded instruction must not execute concurrently while bound.
  /// Completed heap-allocated decodes may outlive the decoder and CU that
  /// produced them and run on other CUs of the same ISA family and target.
  /// Do not retain references to an issuing CU or wave. Read register values,
  /// EXEC and other execution state from the current context, and restore any
  /// temporary operand delegates before returning. Put persistent per-issue
  /// state in DynamicInstState; retire_data() must hide completed state before
  /// reuse, and acquire_data() must reset retained state before preparation. Any
  /// per-execution member flags must be assigned on every execution.
  const ExecuteFn execute;

  /// @brief Access the active dynamic state, or nullptr if none.
  /// @returns Pointer to the active state; retired storage remains hidden.
  DynamicInstState *data() { return data_ && data_->active_ ? data_.get() : nullptr; }
  /// @copydoc data()
  const DynamicInstState *data() const { return data_ && data_->active_ ? data_.get() : nullptr; }

  /// @brief Typed convenience accessor (unchecked static_cast).
  /// @tparam T Concrete DynamicInstState subclass.
  /// @returns Pointer to the dynamic state cast to @p T.
  template <typename T> T *data_as() {
    assert(dynamic_cast<T *>(data()) != nullptr);
    return static_cast<T *>(data());
  }
  /// @copydoc data_as()
  template <typename T> const T *data_as() const {
    assert(dynamic_cast<const T *>(data()) != nullptr);
    return static_cast<const T *>(data());
  }

  /// @brief Attach dynamic state to this instruction (transfers ownership).
  /// @details Published state excludes decoded caching until retire_data().
  /// @param[in] d Dynamic state (ownership transferred).
  void set_data(std::unique_ptr<DynamicInstState> d) {
    if (d) {
      d->active_ = true;
    }
    data_ = std::move(d);
  }

  /// @brief Acquire exclusively owned state with fresh constructor semantics.
  /// @details Reusable state types implement reset_for_reuse(args...) to restore
  /// all defaults while preserving bounded buffers. Exact type matching keeps
  /// this downcast safe even if callers change the requested state type.
  /// Preparation can fail before set_data(): the local owner then destroys the
  /// unpublished state, just as a freshly allocated state would be destroyed.
  template <typename State, typename... Args>
    requires std::derived_from<State, DynamicInstState>
  std::unique_ptr<State> acquire_data(Args &&...args) {
    DynamicInstState *retained = data_.get();
    if (retained && !retained->active_ && typeid(*retained) == typeid(State)) {
      auto state = std::unique_ptr<State>(static_cast<State *>(data_.release()));
      state->reset_for_reuse(std::forward<Args>(args)...);
      return state;
    }
    return std::make_unique<State>(std::forward<Args>(args)...);
  }

  /// @brief Hide completed state, retaining only storage that opts into reuse.
  /// @details Call after successful synchronous writeback and counter release.
  /// Deferred and retry owners destroy their instructions normally. Retiring
  /// an already inactive state is harmless, including after an EXEC-zero issue.
  void retire_data() {
    if (data_ && data_->active_) {
      if (data_->retire_for_reuse()) {
        data_->active_ = false;
      } else {
        data_.reset();
      }
    }
  }

  /// @brief Share one retired allocation across decoded instructions.
  /// @details Only transfer ownership of hidden storage. acquire_data() checks
  /// its concrete type and resets it before the next preparation.
  class RetiredStorage {
  public:
    void offer(Instruction &inst) noexcept {
      if (!inst.data_) {
        data_.swap(inst.data_);
      }
    }

    void collect(Instruction &inst) noexcept {
      if (inst.data_ && !inst.data_->active_) {
        data_ = std::move(inst.data_);
      }
    }

  private:
    std::unique_ptr<DynamicInstState> data_;
  };

  /// @brief Human-readable instruction identity for textual interfaces and diagnostics.
  /// @details Behavior is described by decoded metadata. The spelling can include
  /// encoding decorations and is not a semantic classification interface.
  std::string_view mnemonic() const { return mnemonic_; }

  /// @brief Whether a qualified built-in decoder supplied this operand layout.
  /// @details Custom instructions may describe encoded inputs as implicit uses
  /// even with a known operation, valid bytes and a complete list of VGPRs.
  [[nodiscard]] bool has_builtin_operands(IsaFamily family) const {
    return family != IsaFamily::Invalid &&
           static_cast<IsaFamily>(builtin_operand_family_) == family;
  }

  /// @brief Listed SGPRs for SALU or VGPRs for VALU, before wave-dependent remapping.
  /// Implicit and fieldless accesses require separate checks. Zero width is an empty range.
  class AluOperandSpan {
  public:
    static constexpr unsigned kMaxWidth = sizeof(uint64_t);
    bool known() const { return width <= kMaxWidth; }
    uint8_t first = 0;
    uint8_t width = UINT8_MAX;
  };
  [[nodiscard]] const AluOperandSpan &alu_operand_span() const { return alu_span_; }

  /// @brief A single memory counter with a statically decoded threshold.
  struct ImmediateWait {
    amdgpu::WaitCounterKind counter{};
    uint8_t threshold = UINT8_MAX;
    bool known() const { return threshold != UINT8_MAX; }
  };
  [[nodiscard]] ImmediateWait immediate_wait() const { return immediate_wait_; }

  /// @brief Canonical AMDGPU operation, independent of display encoding suffixes.
  /// @details VOPD exposes the X operation here and the Y operation separately.
  /// Unknown represents a synthetic or custom operation outside the generated
  /// canonical catalog; it never implies that the instruction has no effects.
  [[nodiscard]] amdgpu::Operation amdgpu_operation() const { return operation_; }
  [[nodiscard]] amdgpu::Operation amdgpu_secondary_operation() const {
    return secondary_operation_;
  }
  [[nodiscard]] amdgpu::MemoryAddressing amdgpu_memory_addressing() const {
    return memory_addressing_;
  }
  [[nodiscard]] amdgpu::MemoryKind amdgpu_memory_kind() const { return memory_kind_; }
  [[nodiscard]] bool is_matrix() const { return flags_ & MATRIX_OP; }
  [[nodiscard]] bool reads_pc() const { return flags_ & READS_PC; }
  [[nodiscard]] bool is_interpolation() const { return flags_ & INTERPOLATION; }
  [[nodiscard]] bool transfers_to_lds() const { return flags_ & MEMORY_TO_LDS; }
  [[nodiscard]] bool transfers_from_lds() const { return flags_ & MEMORY_FROM_LDS; }
  [[nodiscard]] bool has_d16_memory_data() const { return flags_ & D16_MEMORY_DATA; }

  /// @brief The instruction's total number of operands.
  /// @returns Sum of source and destination operand counts.
  int num_operands() const { return num_src_operands() + num_dst_operands(); }

  /// @brief The instruction's number of source operands.
  /// @returns Source operand count.
  int num_src_operands() const { return num_src_; }

  /// @brief The instruction's number of destination operands.
  /// @returns Destination operand count.
  int num_dst_operands() const { return num_dst_; }

  /// @brief Access a source operand by index.
  /// @param i  Operand index (0-based, must be < num_src_operands()).
  /// @returns Pointer to the operand, or nullptr if index out of range.
  [[nodiscard]] const Operand *src_operand(int i) const {
    return (i >= 0 && i < num_src_) ? src_operands_[i] : nullptr;
  }

  /// @brief Access a destination operand by index.
  /// @param i  Operand index (0-based, must be < num_dst_operands()).
  /// @returns Pointer to the operand, or nullptr if index out of range.
  [[nodiscard]] const Operand *dst_operand(int i) const {
    return (i >= 0 && i < num_dst_) ? dst_operands_[i] : nullptr;
  }

  /// @brief Size of the instruction's encoding in bytes.
  /// @returns Encoding size in bytes.
  int size() const { return size_; }

  /// @brief Previous decoded instruction in the same basic block.
  /// @returns The preceding instruction, or nullptr at the block boundary.
  [[nodiscard]] const Instruction *previous_instruction() const {
    if (parent_ == nullptr || prev_ == nullptr || prev_->parent_ != parent_) {
      return nullptr;
    }
    return static_cast<const Instruction *>(prev_);
  }

  /// @brief Next decoded instruction in the same basic block.
  /// @returns The following instruction, or nullptr at the block boundary.
  [[nodiscard]] const Instruction *next_instruction() const {
    if (parent_ == nullptr || next_ == nullptr || next_->parent_ != parent_) {
      return nullptr;
    }
    return static_cast<const Instruction *>(next_);
  }

  /// @brief Source byte offset of this instruction in the decoded text section.
  ///
  /// @details Most decoder users only care about the instruction encoding and
  /// leave this as zero. CFG builders decode from a text stream and pass the
  /// stream offset through Decoder::decode() so analyses can carry instruction
  /// pointers without a parallel offset wrapper.
  [[nodiscard]] uint64_t src_loc() const { return src_loc_; }

  /// @brief Whether this instruction is a direct branch.
  /// @retval true The instruction has BRANCH or COND_BRANCH metadata.
  /// @retval false The instruction is not a direct branch.
  bool is_branch() const { return flags_ & (BRANCH | COND_BRANCH); }

  /// @brief Whether this instruction is a memory operation.
  /// @retval true The instruction has the MEMORY_OP flag set.
  /// @retval false The instruction is not a memory operation.
  bool is_memory_op() const { return flags_ & MEMORY_OP; }
  /// @brief Whether MODE.VSKIP prevents this instruction from being issued.
  bool is_vskip_affected() const { return flags_ & VSKIP_AFFECTED; }
  /// An empty transpose suppresses register and memory accesses but can occupy LOADCNT.
  bool is_empty_global_transpose(uint64_t exec) const {
    return (flags_ & GLOBAL_TRANSPOSE_LOAD) && !exec;
  }
  /// @brief Whether this instruction can increment a memory completion counter.
  bool is_memory_wait_producer() const { return flags_ & MEMORY_WAIT_PRODUCER; }
  /// @brief Whether the instruction includes a memory completion wait field.
  bool has_embedded_memory_wait() const { return flags_ & EMBEDDED_MEMORY_WAIT; }

  /// @brief Return decoded AMDGPU memory-issue metadata, when present.
  /// @details AMDGPU generated memory-instruction constructors populate this
  /// descriptor. Other architectures and non-memory instructions return nullptr.
  [[nodiscard]] const amdgpu::MemoryIssueInfo *amdgpu_memory_issue_info() const {
    return memory_issue_info_.empty() ? nullptr : &memory_issue_info_;
  }

  uint64_t flags() const { return flags_; }

  /// Size an explicit destination according to the issuing wave's width.
  RegisterRef wave_sized_destination(const Operand &op, RegisterRef ref, uint8_t wave_size) const {
    if (ref.cls == RegClass::VGPR && wave_size == 64 && (flags_ & COMPACT_WAVE64_MEMORY_RESULT)) {
      ref.width /= 2;
    }
    if (ref.cls == RegClass::VGPR && (flags_ & INCLUDES_UNWRITTEN_LAST_VGPR)) {
      --ref.width;
    }
    return wave_sized_register(op, ref, wave_size);
  }

  bool is_waitcnt() const { return flags_ & WAITCNT; }

  bool is_barrier() const { return flags_ & BARRIER; }

  bool is_mfma() const { return flags_ & MFMA; }

  bool is_accvgpr() const { return flags_ & ACCVGPR; }

  /// @brief Whether this instruction ends the program (e.g. s_endpgm).
  bool is_program_terminator() const { return flags_ & PROGRAM_TERMINATOR; }

  /// @brief Whether this instruction may leave the PC somewhere other than the
  /// next instruction.
  /// @details The control-flow flags plus WRITES_PC. s_setpc, s_swappc and
  /// s_call carry INDIRECT_BRANCH or INDIRECT_CALL.
  bool writes_pc() const {
    constexpr uint64_t pc_flags =
        BRANCH | COND_BRANCH | INDIRECT_BRANCH | INDIRECT_CALL | PROGRAM_TERMINATOR | WRITES_PC;
    return (flags_ & pc_flags) != 0;
  }

  /// @brief Whether this is an AMDGPU VALU transcendental. See TRANSCENDENTAL.
  bool is_transcendental() const { return flags_ & TRANSCENDENTAL; }

  /// @brief Whether this instruction may sleep or halt its wave. See SUSPENDS_WAVE.
  bool suspends_wave() const { return flags_ & SUSPENDS_WAVE; }

  /// @brief The AMDGPU block this instruction issues to.
  /// @details The generated encoding sets exactly one of the block flags, or
  /// none for exports. Every PC writer reports BRANCH, overriding its SALU
  /// encoding; see amdgpu::ExecutionBlock for that contract and for when to use
  /// plugins::classify_instruction() instead.
  [[nodiscard]] amdgpu::ExecutionBlock amdgpu_execution_block() const {
    using amdgpu::ExecutionBlock;
    if (flags_ & LDS) {
      return ExecutionBlock::LDS;
    }
    if (flags_ & VMEM) {
      return ExecutionBlock::VMEM;
    }
    if (flags_ & SMEM) {
      return ExecutionBlock::SMEM;
    }
    if (writes_pc()) {
      return ExecutionBlock::BRANCH;
    }
    if (flags_ & SALU) {
      return ExecutionBlock::SALU;
    }
    if (flags_ & VALU) {
      return ExecutionBlock::VALU;
    }
    return ExecutionBlock::UNKNOWN;
  }

  /// @brief Signed byte offset for a direct branch target.
  ///
  /// @details Generated ISA subclasses override this for direct branches whose
  /// label operand is a signed instruction-count delta. Indirect branches and
  /// non-branches return nullopt.
  [[nodiscard]] virtual std::optional<int64_t> branch_offset_bytes() const { return std::nullopt; }

  /// @brief Whether an explicit source operand contributes its ordinary register dependency.
  /// @details Encodings with non-contiguous source tuples can suppress the
  /// placeholder tuple and report the actual registers through implicit_uses().
  /// An instruction that ignores an encoded source (s_rfe_restore_b64's second
  /// operand) suppresses it here too.
  [[nodiscard]] virtual bool tracks_explicit_source(uint8_t /*operand_index*/) const {
    return true;
  }

  /// @brief Add registers implicitly read by this instruction.
  ///
  /// @details Used for encoded fields that affect execution but are not part of
  /// the printed operand list, such as FLAT/GLOBAL `saddr` addressing fields.
  virtual void implicit_uses(RegisterSet & /*uses*/) const {}

  /// @brief Report operands that are implicitly read, preserving their identity.
  ///
  /// @details Complements implicit_uses(): where that flattens hidden reads into
  /// a RegisterSet (losing operand role and width), this appends the source
  /// Operand pointers so a caller can resolve each with its own VGPR-MSB role and
  /// width — needed on gfx1250, where a partial-write/RMW op preserve-reads its
  /// destination and a swap preserve-reads both operands, each in its own bank.
  /// Only register-bearing implicit reads that originate from a decoded operand
  /// are reported here; encoded-field reads with no Operand (e.g. FLAT `saddr`)
  /// remain exclusive to implicit_uses(). The pointed-to Operands share this
  /// instruction's lifetime.
  virtual void implicit_use_operands(std::vector<const Operand *> & /*operands*/) const {}

  /// @brief Add implicit uses that only preserve an unwritten destination portion.
  ///
  /// @details These uses matter to liveness but do not consume a pending memory
  /// result. Keeping them separate lets memory-wait checking retain genuine
  /// implicit reads, such as image coordinate registers.
  /// @returns True when the instruction distinguishes preservation-only uses
  /// from genuine implicit reads, even if this encoding has no preservation use.
  virtual bool implicit_preservation_uses(RegisterSet & /*uses*/) const { return false; }

  /// @brief Query already-decoded modifiers only when a register may be pending.
  virtual void amdgpu_register_modifiers(amdgpu::RegisterModifiers & /*modifiers*/) const {}

  /// @brief Add registers implicitly written by this instruction.
  virtual void implicit_defs(RegisterSet & /*defs*/) const {}

  /// @brief Raw encoding words of this instruction.
  /// @returns Pointer to the encoding words (size()/4 words), or nullptr if not set.
  const uint32_t *raw_encoding() const { return raw_encoding_; }

  /// @brief Encoding format ID (the encoding prefix from the machine instruction).
  [[nodiscard]] uint16_t encoding_id() const { return encoding_id_; }

  /// @brief Opcode within the encoding format.
  [[nodiscard]] uint16_t opcode() const { return opcode_; }

  /// @brief Target feature bits required to decode this instruction form.
  ///
  /// The generated constructor records both mnemonic-wide and encoding-form
  /// requirements. Decoder instances compare this mask with the immutable
  /// feature set of their concrete GPU target before exposing the instruction.
  [[nodiscard]] uint64_t required_isa_features() const { return required_isa_features_; }

  /// @brief Produce the disassembly string for this instruction.
  ///
  /// @returns Text owned by the caller, independent of this instruction's lifetime.
  virtual std::string disassemble() const {
    std::string out;
    append_mnemonic(out);
    bool first = true;
    // TODO: Include explicit fieldless operands (and/or implicit ones too).
    for (uint8_t operand_index = 0; operand_index < num_dst_; ++operand_index) {
      if (!should_print_dst_operand(operand_index)) {
        continue;
      }
      out += (first ? " " : ", ");
      append_dst_operand(out, operand_index);
      first = false;
    }
    for (uint8_t operand_index = 0; operand_index < num_src_; ++operand_index) {
      if (!should_print_src_operand(operand_index)) {
        continue;
      }
      if (omit_repeated_destination_sources_) {
        bool repeats_dst = false;
        for (uint8_t dst_index = 0; dst_index < num_dst_; ++dst_index) {
          repeats_dst |= should_print_dst_operand(dst_index) &&
                         src_operands_[operand_index] == dst_operands_[dst_index];
        }
        if (repeats_dst) {
          continue;
        }
      }
      out += (first ? " " : ", ");
      append_src_operand(out, operand_index);
      first = false;
    }
    build_modifiers(out);
    return out;
  }

protected:
  friend class Decoder;

  /// @brief Set immutable operation identity during instruction construction.
  void set_amdgpu_operation(amdgpu::Operation operation,
                            amdgpu::Operation secondary = amdgpu::Operation::Unknown) {
    operation_ = operation;
    secondary_operation_ = secondary;
  }

  /// @brief Set decoded memory facts without advertising an execution pipeline.
  void set_amdgpu_memory(amdgpu::MemoryAddressing addressing, amdgpu::MemoryKind kind) {
    memory_addressing_ = addressing;
    memory_kind_ = kind;
  }

  void
  set_memory_issue_info(std::initializer_list<amdgpu::MemoryCounterObligation> counter_obligations,
                        bool exec_masked = true, bool counts_with_empty_exec = false) {
    memory_issue_info_ = {};
    memory_issue_info_.exec_masked = exec_masked;
    memory_issue_info_.counts_with_empty_exec = counts_with_empty_exec;
    for (const auto obligation : counter_obligations) {
      if (!obligation.valid()) {
        continue;
      }
      if (memory_issue_info_.num_counter_obligations_ ==
          amdgpu::MemoryIssueInfo::MAX_COUNTER_OBLIGATIONS) {
        assert(false && "too many memory counter obligations");
        break;
      }
      memory_issue_info_.counter_obligations_[memory_issue_info_.num_counter_obligations_++] =
          obligation;
    }
    assert(!memory_issue_info_.empty());
    flags_ |= MEMORY_OP;
  }

  /// @brief Size of the instruction's encoding in bytes.
  int size_ = 0;

private:
  // Keep both summaries in the padding before the operand pointers.
  static_assert(sizeof(AluOperandSpan) + sizeof(ImmediateWait) <= 4);
  AluOperandSpan alu_span_;
  ImmediateWait immediate_wait_;

protected:
  /// @brief Instruction's source operands (max 6). KEEP IN SYNC with
  /// CodeGenerator._SRC_OPERANDS_CAPACITY (the generator's overflow tripwire
  /// mirrors this size); resize both together.
  std::array<Operand *, 6> src_operands_{};
  uint8_t num_src_ = 0;
  // These fixed-width facts occupy the existing padding before dst_operands_
  // on supported 64-bit hosts. Keep their payload within this byte budget.
  static_assert(2 * sizeof(amdgpu::Operation) + sizeof(amdgpu::MemoryAddressing) +
                        sizeof(amdgpu::MemoryKind) <=
                    6,
                "decoded identity and memory facts must remain compact");
  amdgpu::MemoryAddressing memory_addressing_ = amdgpu::MemoryAddressing::None;
  amdgpu::MemoryKind memory_kind_ = amdgpu::MemoryKind::None;

private:
  template <typename Isa, IsaFamily Family> friend class IsaDecoder;
  static_assert(static_cast<unsigned>(IsaFamily::Invalid) <= UINT8_MAX);
  uint8_t builtin_operand_family_ = static_cast<uint8_t>(IsaFamily::Invalid);

protected:
  amdgpu::Operation operation_ = amdgpu::Operation::Unknown;
  amdgpu::Operation secondary_operation_ = amdgpu::Operation::Unknown;
  /// @brief Instruction's destination operands (max 3). KEEP IN SYNC with
  /// CodeGenerator._DST_OPERANDS_CAPACITY; resize both together.
  std::array<Operand *, 3> dst_operands_{};
  uint8_t num_dst_ = 0;
  /// @brief Whether read/write operands are rendered only in destination position.
  bool omit_repeated_destination_sources_ = false;
  static_assert(sizeof(amdgpu::MemoryIssueInfo) <= 6,
                "memory issue metadata must fit Instruction's existing padding");
  /// @brief AMDGPU issue metadata; kept here to use padding before flags_.
  amdgpu::MemoryIssueInfo memory_issue_info_;
  /// @brief Append the encoding-specific mnemonic spelling used by disassembly.
  /// The default matches mnemonic(); encoding decorations may override it.
  virtual void append_mnemonic(std::string &out) const { out += mnemonic_; }
  /// @brief Append encoding attributes to the disassembly string (e.g. cache flags or DPP state).
  /// Overridden by encoding bases that have instruction attributes to display.
  /// Default: no modifiers. Called lazily by disassemble().
  virtual void build_modifiers(std::string & /*out*/) const {}
  /// @brief Whether a destination has its own textual operand.
  /// Analysis-only result views may share an encoded source operand.
  virtual bool should_print_dst_operand(uint8_t operand_index) const {
    return !dst_operands_[operand_index]->is_fieldless();
  }
  /// @brief Append one destination operand to textual disassembly.
  virtual void append_dst_operand(std::string &out, uint8_t operand_index) const {
    out += dst_operands_[operand_index]->name();
  }
  /// @brief Whether a source has its own textual operand.
  /// Encoding-specific overrides may expose a decoded view of a fieldless source.
  virtual bool should_print_src_operand(uint8_t operand_index) const {
    return src_operands_[operand_index]->size_bits() != 0 &&
           !src_operands_[operand_index]->is_fieldless();
  }
  /// @brief Append one source operand to textual disassembly.
  virtual void append_src_operand(std::string &out, uint8_t operand_index) const {
    out += src_operands_[operand_index]->name();
  }

  /// @brief Instruction property flags bitmask.
  uint64_t flags_ = 0;
  std::unique_ptr<DynamicInstState> data_;
  /// @brief Pointer to the raw encoding words (set by encoding base class constructors).
  const uint32_t *raw_encoding_ = nullptr;
  /// @brief Encoding format ID (the encoding prefix from the machine instruction).
  uint16_t encoding_id_ = 0;
  /// @brief Opcode within the encoding format.
  uint16_t opcode_ = 0;
  /// @brief Feature mask emitted from the ISA-variant manifest.
  // A 32-bit mask fits in the alignment padding before src_loc_. Keep this
  // compact: Instruction is on decode/simulation hot paths and every generated
  // instruction derives from it.
  uint32_t required_isa_features_ = 0;
  /// @brief Source byte offset assigned at construction or by Decoder::decode().
  uint64_t src_loc_ = 0;

protected:
  std::string_view mnemonic_;

public:
  /// Layout of a plain full-dword LDS transfer, if described by the decoder.
  [[nodiscard]] virtual const amdgpu::LdsLoad *amdgpu_lds_load() const { return nullptr; }
};

/// @brief Return a callback from the per-ISA backend active during decoding.
Instruction::ExecuteFn current_instruction_execute(size_t instruction_id) noexcept;

/// @brief Abstract class that holds static ISA state for a specific instruction instance.
///
/// @details Provides a typed execute() taking the ISA-specific context. Subclasses override
/// this.
/// @tparam Isa ISA traits type providing a Context type alias.
template <typename Isa> class IsaInstruction : public Instruction {
public:
  using IsaType = Isa;

  /// @brief Construct an ISA instruction with the given mnemonic.
  /// @param[in] mnemonic Human-readable mnemonic string.
  IsaInstruction(std::string_view mnemonic, ExecuteFn exec_fn, uint64_t src_loc = 0)
      : Instruction(mnemonic, exec_fn, src_loc) {}

  /// @brief Accept encodings for formats without additional validation.
  template <typename... Args>
  static constexpr Result validate_encoding([[maybe_unused]] Args &&...args) noexcept {
    return Result::success();
  }

  /// @brief Helper to create an execute dispatch trampoline for a concrete type.
  ///
  /// The returned function pointer casts the base ``Instruction&`` to the
  /// concrete ``Derived&`` and calls ``execute_impl()`` on it.
  ///
  /// Usage in a constructor init-list:
  /// @code
  ///   AddInst(...) : RType("add", raw, make_exec_fn<AddInst>()) {}
  /// @endcode
  template <typename Derived> static constexpr ExecuteFn make_exec_fn() {
    return [](Instruction &self, void *ctx) {
      static_cast<Derived &>(self).execute_impl(*static_cast<typename Isa::Context *>(ctx));
    };
  }

  /// @brief Select a callback from the active immutable per-ISA table.
  static ExecuteFn selected_exec_fn(size_t instruction_id) {
    return current_instruction_execute(instruction_id);
  }

  /// @brief Select a callback using a generated, named execution ID.
  template <typename ExecutionId>
    requires std::is_enum_v<ExecutionId>
  static ExecuteFn selected_exec_fn(ExecutionId instruction_id) {
    return current_instruction_execute(static_cast<size_t>(instruction_id));
  }
};

} // namespace rocjitsu

#endif // ROCJITSU_ISA_INSTRUCTION_H_
