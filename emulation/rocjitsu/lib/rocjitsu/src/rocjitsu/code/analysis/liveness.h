// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

/// @file liveness.h
/// @brief Kernel-scoped CFG-aware register liveness for DBT/DBI analyses.
///
/// @details Each LivenessAnalysis instance models one kernel CFG scope: callers
/// provide only the BasicBlocks reachable from a single kernel descriptor entry,
/// and successor/predecessor edges outside that scope are ignored. The analysis
/// currently tracks only ordinary SGPRs, VGPRs, and ACC_VGPRs through
/// RegisterSet; special state such as EXEC, SCC, VCC, and FLAT_SCRATCH is not
/// part of the dataflow model. Semantic translation uses this to verify that
/// scratch registers introduced by lowerings do not clobber live values.

#pragma once

#include "rocjitsu/code/rj_code.h"
#include "rocjitsu/isa/isa_family.h"
#include "rocjitsu/isa/register_set.h"
#include "rocjitsu/result.h"
#include "rocjitsu/vm/amdgpu/cu/vgpr_msb.h"

#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace rocjitsu {

class BasicBlock;
class ExecMaskAnalysis;
class Gfx1250VgprMsbAnalysis;
class Instruction;

/// @brief Whether an instruction may enable displaced VGPR addressing.
/// @details Returns false for unrelated instructions or a MODE write proven to
/// clear GPR_IDX_EN, and true for an enabling or unknown write. Missing required
/// operands or literal bytes return true. Text is the entire .text section;
/// instruction_offset is its byte offset, defaulting to inst.src_loc(). Direct
/// decoder callers must supply the offset when src_loc() does not describe text.
[[nodiscard]] bool
may_enable_gpr_indexing(const Instruction &inst, std::span<const uint8_t> text,
                        rocjitsu::IsaFamily arch,
                        std::optional<uint64_t> instruction_offset = std::nullopt);

/// @brief Whether an instruction may enable vector-instruction suppression.
/// @details The result and .text offset convention match may_enable_gpr_indexing.
[[nodiscard]] bool may_enable_vskip(const Instruction &inst, std::span<const uint8_t> text,
                                    rocjitsu::IsaFamily arch,
                                    std::optional<uint64_t> instruction_offset = std::nullopt);

/// @brief The basic blocks reachable from one kernel entry.
using KernelBlockScope = std::span<BasicBlock *const>;

/// @brief Extra edge in a kernel-scoped analysis graph.
///
/// @details BasicBlock::successors() stores context-free local CFG edges only.
/// DBT can provide scoped call and return edges here when translating one
/// kernel body, so liveness sees the callee and the correct call-site return
/// continuation without making those edges globally visible to other kernels.
struct ScopedCfgEdge {
  BasicBlock *from = nullptr;
  BasicBlock *to = nullptr;
};

/// @brief Caller-supplied ordinary-register reads around an instruction.
struct AdditionalRegisterUse {
  const Instruction *instruction = nullptr;
  RegisterSet registers;
  /// False reads the input value; true reads the result after the instruction.
  bool after_instruction = false;
};

/// @brief Block-level dataflow state for one kernel scope.
///
/// @details `gen` is the upward-exposed use set: registers read in the block
/// before any local definition. `kill` is the set of registers defined in the
/// block. The standard backward equations are:
///   live_out(B) = union(live_in(S) for S in successors(B))
///   live_in(B)  = gen(B) union (live_out(B) - kill(B))
///
/// All four sets are ordinary-register-only; special singletons are projected
/// out of each instruction's def/use before the transfer function runs.
struct BlockLiveness {
  // Align hot worklist fields without padding every RegisterSet in maps or events.
  // This costs 32 bytes per block and keeps aligned 32-byte loads inside one cache line during
  // repeated updates.
  alignas(32) RegisterSet live_in;
  alignas(32) RegisterSet live_out;
  alignas(32) RegisterSet gen;
  alignas(32) RegisterSet kill;
};

/// @brief Optional controls for liveness construction.
struct LivenessAnalysisOptions {
  /// @brief Architecture whose register semantics should be analyzed.
  ///
  /// @details INVALID preserves the legacy ISA-independent behavior. DBT sets
  /// this to gfx1250 together with entry_block so VGPR_MSB state can resolve
  /// encoded vector operands to physical VGPRs.
  rocjitsu::IsaFamily arch = rocjitsu::IsaFamily::Invalid;

  /// @brief Concrete decoding target whose shared-instruction behavior applies.
  ///
  /// @details INVALID selects the architecture default, preserving gfx1250 as
  /// the fail-closed CDNA5 behavior.
  rj_code_target_id_t target = ROCJITSU_CODE_TARGET_INVALID;

  /// @brief Kernel entry block where architectural VGPR_MSB state is zero.
  BasicBlock *entry_block = nullptr;

  /// @brief Further blocks entered with the ABI's VGPR_MSB bank-zero state.
  ///
  /// @details These are address-taken device functions adopted into this scope. They are reached
  /// by a call through a pointer rather than by a decoded edge, so without seeding their blocks
  /// stay unreachable and every VGPR_MSB query over them answers nullopt. The VGPR-bank ABI
  /// seeds them with bank zero, as for entry_block. This option supplies no VSKIP-clear proof:
  /// Incoming VSKIP is unknown unless the block is also listed in vskip_clear_entry_blocks.
  std::span<BasicBlock *const> additional_entry_blocks;

  /// @brief Entries whose incoming VSKIP is proven clear, such as dispatch roots.
  /// @details Other entries have unknown VSKIP. These seeds are merged with
  /// backedges; they do not override state from an earlier loop iteration.
  /// Construction copies the span. This proof is independent of EXEC fullness
  /// and of entry_block's VGPR-bank contract.
  std::span<const BasicBlock *const> vskip_clear_entry_blocks = {};

  /// @brief Lowest VGPR index that a VGPR scratch query may return.
  ///
  /// @details This is a debug-oriented allocation floor, not a dataflow fact.
  /// The computed live-before sets remain the normal kernel liveness result,
  /// while scratch allocation can be forced above a descriptor-declared VGPR
  /// range to test whether semantic lowerings clobber guest registers.
  uint16_t min_free_vgpr = 0;

  /// @brief Exclusive destination-ISA limit for all VGPR scratch queries.
  ///
  /// @details RegisterSet may track more VGPR indices than a particular
  /// destination encoding can name. Keeping this allocation ceiling separate
  /// prevents 8-bit destination fields from truncating v256 and above.
  uint16_t max_free_vgpr = static_cast<uint16_t>(
      std::min(amdgpu::CdnaIsaBase::MAX_VGPRS_PER_WF, amdgpu::RdnaIsaBase::MAX_VGPRS_PER_WF));

  /// @brief Treat an EXEC-masked vector def as a kill.
  ///
  /// @details Defaults to false: a masked vector def preserves inactive lanes'
  /// old values, so it is a kill only where an ExecMaskAnalysis proves EXEC
  /// full, and a scope with no such analysis kills no VGPR at all. That is the
  /// right conservatism for a whole kernel, whose divergence the caller does not
  /// control while allocating registers around it.
  ///
  /// Set this when the analyzed body is responsible for its own EXEC. The
  /// obligation that carries is that no read sees lanes no def in the body
  /// wrote: narrowing EXEC keeps it, widening between a def and a read of that
  /// register breaks it, and either way this option calls the register dead.
  ///
  /// An ExecMaskAnalysis, if supplied, takes precedence — where it reports
  /// `Unknown` the result is the conservative one, so do not supply one
  /// alongside this flag. This option does not override VSKIP suppression;
  /// affected definitions still require VSKIP to be proven clear.
  bool exec_masked_defs_kill = false;

  /// @brief Restrict instruction-level live-before materialization to selected instructions.
  ///
  /// @details When a query first requests CFG liveness, block-level dataflow
  /// analyzes every instruction in the kernel scope. This option only controls
  /// which per-instruction RegisterSet snapshots are then stored for
  /// live_before()/find_free_*() queries.
  bool restrict_live_before_to_instructions = false;

  /// @brief Instruction pointers that need live-before snapshots when filtering is enabled.
  ///
  /// @details Semantic DBT lowerings need live-before snapshots only at the
  /// handful of instructions that may allocate scratch registers. Materializing
  /// snapshots for every instruction in a large kernel is expensive and does
  /// not help lowerings that never query them. Callers can pass an empty span
  /// together with restrict_live_before_to_instructions=true to request no
  /// instruction-level snapshots. Pointers outside the analyzed block scope are
  /// ignored.
  std::span<const Instruction *const> live_before_instructions = {};

  /// @brief Raw .text image for the analyzed kernel scope.
  ///
  /// @details Used for VGPR_MSB and VSKIP effects of S_SETREG_IMM32_B32.
  /// Literal-dependent effects are captured at construction, so deferred
  /// liveness does not borrow this span. Missing literals leave state unknown.
  std::span<const uint8_t> text = {};

  /// @brief Additional ordinary-register reads around the specified instructions.
  ///
  /// @details Before reads precede the instruction's definitions. After reads
  /// follow them and can be satisfied by that instruction's proven full write.
  /// Both placements participate in eager global usage and full CFG dataflow,
  /// independently of snapshot filtering. Construction copies the sets, merges
  /// duplicate entries at the same instruction and placement, projects out
  /// special registers and ignores instructions outside the analyzed scope.
  /// The option span need not outlive construction.
  std::span<const AdditionalRegisterUse> additional_uses = {};
};

/// @brief Reverse-post-order traversal of one kernel's implicit CFG.
///
/// @details The CFG is embedded in the BasicBlock objects returned by
/// BasicBlock::build(); no separate graph object is needed. Traversal is
/// constrained to the block span, so callers can analyze one kernel without
/// walking into other decoded code.
[[nodiscard]] std::vector<const BasicBlock *> reverse_post_order(KernelBlockScope blocks);

/// @brief One past the highest ordinary SGPR named by an explicit operand in
///        @p blocks, counting wave-adjusted operand width, or 0 if the scope
///        names none.
///
/// @details An allocation floor for callers placing new scalar storage, computed
/// without dataflow or a LivenessAnalysis instance. A wave-mask SGPR operand
/// counts as one register at Wave32; otherwise its decoded width is preserved
/// (see @ref wave_sized_register). Implicit operands are excluded: an ordinary
/// SGPR reached implicitly is also named explicitly (FLAT/GLOBAL `saddr` is
/// both), so only special state would come in, which is not allocatable. Indices
/// at or past REGISTER_SET_ALLOCATABLE_SGPRS are excluded as unreachable by any
/// caller bound.
///
/// A partial scope understates the result and the gap it reports may hold
/// registers the kernel is using.
[[nodiscard]] uint32_t explicit_ordinary_sgpr_bound(KernelBlockScope blocks, uint8_t wave_size);

/// @brief Whether any instruction in @p blocks is an `s_movrel*` form.
///
/// @details M0 displaces the encoded SGPR index at runtime. LivenessAnalysis
/// detects these instructions and marks global SGPR usage incomplete because
/// the physical register depends on M0. Callers using
/// @ref explicit_ordinary_sgpr_bound must check for these instructions separately.
///
/// Matches by prefix: that covers the load, the store (`s_movreld_*`) and the
/// RDNA `s_movrelsd_2_b32` pair form. Any other scalar indirection would need
/// its own scan.
[[nodiscard]] bool accesses_sgprs_indirectly_via_movrel(KernelBlockScope blocks);

/// @brief Kernel-global register usage plus deferred backward CFG liveness.
///
/// @details Construction eagerly resolves gfx1250 VGPR banks and scans global
/// register usage. The backward CFG fixed point and live-before snapshots are
/// materialized on the first query that needs them. Queries on one analysis
/// object are not thread-safe because const query methods may populate that
/// deferred cache. All FailureOr query methods return failure when analysis was
/// intentionally omitted. A successful false or nullopt is an ordinary query
/// answer, not an unavailable-analysis error. Borrowed query results remain valid
/// for the lifetime of the analysis.
class LivenessAnalysis {
public:
  /// @brief Prepare register analysis for one kernel's block set.
  ///
  /// @details Successor/predecessor edges that leave @p blocks are ignored.
  /// DBT callers must pass only the blocks reachable from the kernel descriptor
  /// entry being translated, not every block decoded from the containing code
  /// object. The pointed-to BasicBlocks and their Instructions must outlive this
  /// analysis because deferred CFG queries retain and later dereference them.
  /// @param blocks Blocks in one kernel CFG scope.
  /// @param wave_size Wave width in lanes the scope executes at, 32 or 64.
  /// Forwarded to @ref InstDefUse. A Wave32 RDNA scope analyzed at 64 can report a
  /// live SGPR dead.
  /// @param exec Optional program-point EXEC-state analysis over the same
  /// @p blocks scope and @p wave_size; lets EXEC-masked vector defs count as
  /// kills where EXEC is provably full. Ownership is moved into the analysis.
  /// Defaults to null: with no EXEC analysis every EXEC-masked vector def is
  /// treated as `Unknown`, so the conservative behavior (never promote such a
  /// def to a kill) is preserved.
  LivenessAnalysis(KernelBlockScope blocks, uint8_t wave_size,
                   std::unique_ptr<ExecMaskAnalysis> exec = nullptr,
                   LivenessAnalysisOptions options = {},
                   std::span<const ScopedCfgEdge> extra_edges = {},
                   uint64_t cpu_flags = resolve_host_cpu_flags());
  ~LivenessAnalysis();

  LivenessAnalysis(const LivenessAnalysis &) = delete;
  LivenessAnalysis &operator=(const LivenessAnalysis &) = delete;
  LivenessAnalysis(LivenessAnalysis &&) noexcept;
  LivenessAnalysis &operator=(LivenessAnalysis &&) noexcept;

  /// @brief Create a fail-closed sentinel for a scope that does not need liveness.
  ///
  /// @details BinaryTranslator uses this when every matching semantic expansion
  /// rule is marked liveness-free. Guarded queries return failure so an incorrectly
  /// classified rule cannot silently use missing liveness data. Successful
  /// false or nullopt results retain their ordinary query-specific meaning.
  [[nodiscard]] static LivenessAnalysis unavailable();

  /// @brief Whether a query has materialized the deferred backward CFG state.
  ///
  /// @details This is useful for qualification and tests that must verify the
  /// kernel-unused allocation path did not force the expensive fixed point.
  [[nodiscard]] bool has_materialized_cfg_liveness() const { return analyzed_; }

  /// @brief Block liveness by block object.
  /// @pre @p block must be one of the BasicBlock objects passed to the constructor.
  /// @details Passing a block outside that scope violates an internal contract
  /// and is asserted in assertion-enabled builds. Returns failure when
  /// the analysis is unavailable, matching live_before().
  FailureOr<const BlockLiveness *> block_liveness(const BasicBlock &block) const;

  /// @brief Whether a live-before snapshot was materialized for @p inst.
  /// @details Returns false when @p inst was not part of the analyzed scope.
  ///          Returns failure when the analysis is unavailable,
  ///          matching live_before().
  FailureOr<bool> has_live_before(const Instruction &inst) const;

  /// @brief Registers live immediately before @p inst executes.
  ///
  /// @details Ordinary registers only. Special singletons (EXEC/M0/PC/...) are
  /// deliberately excluded: implicit special uses are not yet fully modeled, so
  /// this analysis does not answer special-register liveness. Returns failure
  /// when the analysis is unavailable.
  FailureOr<const RegisterSet *> live_before(const Instruction &inst) const;

  /// @brief Convenience predicate for one register reference. Only meaningful
  /// for ordinary classes; special-register liveness is not tracked (see
  /// live_before()).
  FailureOr<bool> is_live_before(const Instruction &inst, RegisterRef ref) const;

  /// @brief The VGPR_MSB analysis this liveness owns, or nullptr when it has none.
  ///
  /// @details Exposed so a caller that needs the same dataflow does not build a second one over
  /// the same scope: the fixpoint is superlinear in scope size, and on a large object the two
  /// copies were the same computation run twice.
  [[nodiscard]] const Gfx1250VgprMsbAnalysis *gfx1250_vgpr_msb() const {
    return gfx1250_vgpr_msb_.get();
  }

  /// @brief gfx1250 VGPR bank selected for @p role before @p inst.
  /// @returns Failure when unavailable; successful nullopt when this is not a
  /// gfx1250 analysis or the state is ambiguous.
  FailureOr<std::optional<uint8_t>> vgpr_msb_bank_before(const Instruction &inst,
                                                         amdgpu::VgprMsbRole role) const;

  /// @brief Whether statically decoded operands cover every VGPR access in the scope.
  ///
  /// @returns Failure when analysis is unavailable; successful false when
  /// decoded VGPR usage is incomplete. Callers must reject both before relying
  /// on physical VGPR ranges.
  /// @details False when relative addressing or runtime GPR indexing can redirect
  /// an encoded VGPR operand. Transformations that compare or reuse physical
  /// VGPR ranges must fail closed when this query returns false.
  FailureOr<bool> global_vgpr_usage_is_complete() const;

  /// @brief Whether explicit operands cover SGPR usage in the decoded scope.
  /// @returns Failure if analysis is unavailable, or false if an `s_movrel*`
  /// instruction can redirect an SGPR access through M0. A whole-kernel
  /// conclusion requires a scope that includes all reachable callees.
  FailureOr<bool> global_sgpr_usage_is_complete() const;

  /// @brief Whether VSKIP is proven clear immediately before an instruction.
  /// @details Unknown state or an instruction outside the scope answers false;
  /// unavailable analysis returns failure. Calls invalidate the proof.
  FailureOr<bool> vskip_clear_before(const Instruction &inst) const;

  /// @brief Find an even ordinary SGPR pair unused throughout the decoded scope.
  /// @details The scope must include reachable callees. The search spans
  /// REGISTER_SET_ALLOCATABLE_SGPRS. Callers using a pair beyond the current
  /// kernel descriptor allocation must grow it with require_sgprs(). The query
  /// does not reserve the pair. Repeated queries may return the same registers.
  /// @returns Failure if analysis is unavailable. A successful empty result
  /// means SGPR usage is incomplete, @p inst is outside the scope (or null),
  /// or no pair is free.
  FailureOr<std::optional<uint16_t>> find_globally_unused_sgpr_pair(const Instruction *inst) const;

  /// @brief Find a VGPR tuple that no instruction in the kernel reads or writes.
  ///
  /// @details This query is cheaper and stronger than point liveness: the
  /// selected tuple is unused everywhere, so it is dead at every instruction
  /// in the decoded source scope. It does not force the deferred CFG
  /// live-before computation. This conclusion requires a complete decoded
  /// kernel scope, including reachable callees supplied through scoped edges.
  /// Scopes with relative or GPR-indexed VGPR access fail closed because encoded
  /// operands do not identify every physical register they may touch.
  ///
  /// @param inst Instruction that will use the tuple. It must belong to the
  ///        analyzed scope.
  /// @param count Number of consecutive VGPRs required. Runs wider than a
  ///        RegisterRef can name (255) fail closed, since the search tests a
  ///        candidate run as one RegisterRef.
  /// @param search_start Lowest candidate base requested by the caller.
  /// @param base_alignment Required tuple-base alignment.
  /// @param available_count Exclusive upper bound imposed by the current
  ///        descriptor allocation.
  FailureOr<std::optional<uint16_t>> find_globally_unused_vgpr_run(
      const Instruction *inst, uint16_t count, uint16_t search_start = 0,
      uint16_t base_alignment = 1,
      uint16_t available_count = static_cast<uint16_t>(REGISTER_SET_MAX_VGPRS)) const;

  /// @brief Find N consecutive dead VGPRs immediately before an instruction.
  ///
  /// @details Semantic lowerings use this to allocate temporary VGPRs while
  /// replacing one guest instruction with a host instruction sequence. The
  /// selected registers are dead at the replacement point according to this
  /// kernel-scope live-before set. Some host operands also require the base of
  /// a register tuple to be aligned; @p base_alignment lets those lowerings ask
  /// liveness for a power-of-two-aligned dead run that is also encodable for
  /// the target instruction. Runs wider than a RegisterRef can name (255) fail
  /// closed, since the search tests a candidate run as one RegisterRef.
  FailureOr<std::optional<uint16_t>> find_free_run(const Instruction *inst, uint16_t count,
                                                   uint16_t search_start = 0,
                                                   uint16_t base_alignment = 1) const;

  /// @brief Find an even-aligned dead SGPR pair immediately before an instruction.
  ///
  /// @details Even alignment is required for pair operations such as saving EXEC
  /// with an s_mov_b64-style scalar move.
  FailureOr<std::optional<uint16_t>> find_free_sgpr_pair(const Instruction *inst,
                                                         uint16_t search_start = 0) const;

  /// @brief Find one dead SGPR immediately before an instruction.
  FailureOr<std::optional<uint16_t>> find_free_sgpr(const Instruction *inst,
                                                    uint16_t search_start = 0) const;

private:
  /// @brief Tag selecting the unavailable sentinel constructor.
  struct UnavailableTag {};

  /// @brief Construct an unavailable sentinel without running dataflow.
  explicit LivenessAnalysis(UnavailableTag);

  /// @brief Reject a query when this object is the unavailable sentinel.
  /// @returns Failure if liveness data was intentionally not built.
  Result require_available() const;

  /// @brief Materialize CFG live-before state on the first query that needs it.
  Result ensure_analyzed() const;

  /// @brief Collect whole-kernel register use without running backward dataflow.
  void collect_global_register_usage(KernelBlockScope blocks, std::span<const uint8_t> text,
                                     rocjitsu::IsaFamily arch,
                                     std::span<const AdditionalRegisterUse> additional_uses);

  void analyze(KernelBlockScope blocks, bool restrict_live_before_to_instructions,
               std::span<const Instruction *const> live_before_instructions,
               std::span<const ScopedCfgEdge> extra_edges) const;

  uint64_t cpu_flags_ = 0;
  bool available_ = true;
  mutable bool analyzed_ = false;
  bool exec_masked_defs_kill_ = false;
  bool tracks_vskip_ = false;
  bool global_vgpr_usage_is_complete_ = true;
  bool global_sgpr_usage_is_complete_ = true;
  uint16_t min_free_vgpr_ = 0;
  uint16_t max_free_vgpr_ = 0;
  uint8_t wave_size_ = 0;
  std::unique_ptr<Gfx1250VgprMsbAnalysis> gfx1250_vgpr_msb_;
  // EXEC-state analysis over the same scope, captured at construction so the
  // deferred backward dataflow can treat an EXEC-masked vector def as a kill
  // where EXEC is provably full.
  std::unique_ptr<ExecMaskAnalysis> exec_;
  RegisterSet globally_used_registers_;
  std::unordered_map<const Instruction *, RegisterSet> additional_uses_before_;
  std::unordered_map<const Instruction *, RegisterSet> additional_uses_after_;
  // Only state-changing instructions are stored: true means possibly set,
  // false means proven clear. Capture literal-dependent effects before deferral.
  std::unordered_map<const Instruction *, bool> vskip_writes_;
  std::unordered_set<const BasicBlock *> vskip_clear_entry_blocks_;
  std::unordered_set<const BasicBlock *> vskip_entry_blocks_;
  mutable std::unordered_set<const Instruction *> vskip_clear_before_;
  std::vector<BasicBlock *> deferred_blocks_;
  std::unordered_set<const BasicBlock *> scoped_blocks_;
  bool deferred_restrict_live_before_to_instructions_ = false;
  std::vector<const Instruction *> deferred_live_before_instructions_;
  std::vector<ScopedCfgEdge> deferred_extra_edges_;
  mutable std::vector<BlockLiveness> liveness_;
  mutable std::unordered_map<const BasicBlock *, size_t> block_index_;
  mutable std::unordered_map<const Instruction *, RegisterSet> live_before_;
  static constexpr RegisterSet empty_{};
};

} // namespace rocjitsu
