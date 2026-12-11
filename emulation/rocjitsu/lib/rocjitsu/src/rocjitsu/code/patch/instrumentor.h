// Copyright (c) 2025-2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

/// @file instrumentor.h
/// @brief DBI orchestrator: resolves InstrumentationPoints to .text-relative
///        anchors, validates them, and drives byte-level patching via
///        TrampolineBuilder and CodeObjectPatcher.
///
/// Mental model
/// ------------
/// The Instrumentor is the central hub. Callers queue InstrumentationPoints
/// (the requests). Observation and replacement share the trampoline pipeline:
/// replacement omits the original instruction and supplies its effective guest body.
///
///   InstrumentationPoint        -- request: "instrument here, with this body"
///         |  validate_points()
///         v
///   ResolvedInstrumentationSite -- one validated anchor + snapshot of the
///         |                        original bytes (captured before mutation)
///         |  make_trampoline_plan() + TrampolineBuilder::build()
///         v
///   (preflight: per-site plan + built bytes, accumulated locally)
///         |  KernelEntry callbacks: retarget only the entry-stub branch
///         |  checked transaction into the private original-text buffer
///         |  append probe bodies, entry stub and trampolines to .text
///         |  replace_text() + finalize ELF/resource updates
///         v
///   InstrumentedCodeObject      -- patch(): patched ELF + diagnostics
///   InstrumentedCodeObjectDebug -- patch_with_debug_summaries(): same result
///                                  + per-site InstrumentationPatch (test/debug)
///
/// Current pipeline is all-or-nothing across all queued points: any per-site
/// failure aborts the whole patch. Replacements and probes can share a site;
/// all mutations are reflected in a private guest layout for fresh CFG/liveness
/// before a probe envelope is planned. The final output uses one checked writer.
/// Future work: predicate-based anchor selection (Instrumentor walks blocks
/// itself), per-site failure tolerance,
/// BlockEntry / BlockExit kinds.
/// As that lands the per-stage types will thicken
/// (e.g. ResolvedInstrumentationSite probably gains an ordered list of bodies)
/// and a layout/negotiation stage will appear between planning and splicing.
///
/// Layer split: this file is the orchestrator. TrampolineBuilder
/// (trampoline_builder.h) is the generic byte emitter — it knows nothing
/// about points or milestones. CodeObjectPatcher (code_object_patcher.h)
/// owns ELF mutation.

#pragma once

#include "rocjitsu/code/analysis/instruction_boundaries.h"
#include "rocjitsu/code/analysis/pc_links.h"
#include "rocjitsu/code/kernel_descriptor_scan.h"
#include "rocjitsu/code/patch/patch_refusal.h"
#include "rocjitsu/code/patch/probe_callable.h"
#include "rocjitsu/code/patch/probe_clobber.h"
#include "rocjitsu/code/patch/spill_manager.h"
#include "rocjitsu/code/patch/text_edit_error.h"
#include "rocjitsu/code/patch/trampoline_builder.h"
#include "rocjitsu/code/rj_code.h"
#include "rocjitsu/isa/isa_family.h"
#include "rocjitsu/isa/register_set.h"
#include "rocjitsu/result.h"

#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace rocjitsu {

enum class TrampolineBuildErrorCode;

class AmdGpuCodeObject;
class BasicBlock;
class Decoder;
class Instruction;
class LivenessAnalysis;
struct SourceTextFacts;

/// @brief The getpc chains in the source .text whose value is allocated data and whose literals
/// can be rebased, and the getpcs that are neither that nor code.
struct PcDataReferences {
  struct Reference {
    uint64_t getpc_offset = 0;
    PcLiteralOperands literals;
    uint64_t target_vaddr = 0;
    /// The source delta's high 32 bits when the chain's addc takes an inline constant, which no
    /// rebase can change.
    std::optional<uint32_t> fixed_high_half;
  };
  std::vector<Reference> references;
  std::vector<uint64_t> unsupported;
  /// False when the source .text does not decode end to end, so neither list is known.
  bool decoded = false;
};

/// @brief Where the instrumentation should attach relative to the anchor.
///
/// Internal enum mirroring the future public `rj_code_instrument_kind_t`.
/// BeforeInst relocates an ordinary instruction. KernelEntry runs once through
/// the descriptor's dispatch-only stub; KernelExit runs before s_endpgm. Both
/// boundary kinds require a callable probe. AfterInst calls a probe after a
/// relocated instruction, observing its resulting state. Anchors changing VGPR
/// addressing or allocation state, enabling VSKIP, or deallocating VGPRs and
/// scratch are rejected. BlockEntry and BlockExit remain reserved.
/// ReplaceWithInst executes a replacement sequence in the trampoline instead
/// of the original instruction; an optional probe runs before that sequence.
enum class InstrumentationKind {
  BeforeInst,
  AfterInst,
  BlockEntry,
  BlockExit,
  KernelEntry,
  KernelExit,
  ReplaceWithInst,
};

/// @brief Complete source encoding and its replacement trampoline body.
/// @details Expected bytes identify one complete 4/8/12-byte source instruction.
/// The replacement is an independently sized sequence of complete instructions;
/// empty means deletion. PC-dependent instructions and clauses are unsupported
/// because the body moves to a cave. A final s_endpgm is permitted; otherwise
/// the source extent must have a decoded continuation. Both vectors are owned
/// by the queued request and the source instruction is never replayed.
struct InstructionReplacement {
  std::vector<uint8_t> expected_bytes;
  std::vector<uint8_t> replacement_bytes;
};

/// @brief A request to instrument one site.
///
/// The anchor is identified by @ref anchor_offset (a .text-relative byte
/// offset). The orchestrator looks up the decoded Instruction at that offset
/// during validation.
struct InstrumentationPoint {
  uint64_t anchor_offset = 0;

  InstrumentationKind kind = InstrumentationKind::BeforeInst;

  // filter_flags is not used yet. The validator rejects any non-default value
  // to keep the contract honest until the field is actually implemented.
  // TODO: consume filter_flags to filter based on InstFlags.
  uint32_t filter_flags = 0;
  // probe_obj / probe_symbol are consumed: set both to request a probe-call
  // trampoline, or leave both empty for the observation inline nop / supplied
  // replacement body.
  const AmdGpuCodeObject *probe_obj = nullptr;
  std::string probe_symbol;
  // Argument dwords to hand the probe, one per VGPR from the ABI's
  // arg_vgpr_base. Each names where the trampoline gets the value; use
  // probe_arg_imm() for a constant. Empty means a probe called with no
  // arguments. Only meaningful alongside probe_obj / probe_symbol.
  //
  // The list's *shape* (its size and each slot's source) belongs to the probe,
  // not to this point, which is only the channel the declaration arrives
  // through until a probe descriptor carries it. Two points
  // naming one probe and describing it differently is an error, not two probes.
  // Immediate values and the source indices of guest-register arguments are per-site.
  std::vector<ProbeArgValue> probe_args;
  // Run the probe body with every lane enabled rather than under EXEC at the
  // selected observation point. For AfterInst, the default mask is the EXEC
  // produced by the anchor. Intended for uniform probes; probes reading per-lane
  // guest state want the default observation mask instead. Declared per probe,
  // like the argument shape, and relayed through this point for the same reason.
  //
  // The envelope already widens EXEC around the spill and argument writes; this
  // holds that window open across the call instead of closing it first.
  bool force_full_exec = false;
  /// Required for ReplaceWithInst. An optional callable probe runs before the
  /// replacement; a separate same-site callable BeforeInst can also be coalesced.
  std::optional<InstructionReplacement> replacement = std::nullopt;
  // TODO: SCC will eventually need a per-point knob mirroring force_full_exec
  // (e.g. probe_consumes_scc) since the probe call clobbers it
};

/// @brief Per-site record produced after validation and byte capture.
struct ResolvedInstrumentationSite {
  InstrumentationKind kind = InstrumentationKind::BeforeInst;
  uint64_t anchor_offset = 0;
  uint32_t original_size = 0;
  std::vector<uint8_t> original_bytes;
  std::string mnemonic; // Diagnostic/debug only.

  // Index into the probe registry produced by resolve_points()
  // (ResolvedPoints::probes); nullopt if no probes
  std::optional<size_t> probe_index;

  // Argument values for this site, copied from the request. Constants and guest
  // register indices may differ between sites calling one body. The source
  // shape they must conform to, and the mask policy, live on the
  // ProbeCallable that probe_index names.
  std::vector<ProbeArgValue> probe_args;
  std::vector<uint32_t> replacement_words = {};
  bool replacement_terminates = false;

  [[nodiscard]] bool is_probe_call() const { return probe_index.has_value(); }
};

/// @brief Per-site patch record, for testing and debugging.
///
/// Returned from Instrumentor::patch_with_debug_summaries(), not from the
/// regular patch() entry point. The schema is not yet stable; the same
/// information is also recoverable from a fresh disassembly of the emitted
/// ELF.
struct InstrumentationPatch {
  uint64_t anchor_offset;
  uint32_t original_size;
  uint64_t trampoline_offset; // .text-relative.
  /// Target of the emitted return branch; absent for terminal bodies/callbacks.
  std::optional<uint64_t> return_target;
  std::vector<uint8_t> original_bytes;
  std::vector<uint8_t> patched_anchor_bytes;

  // Probe-call details, populated for probe-call sites
  bool is_probe_call = false;
  std::string probe_symbol;
  uint64_t probe_target_offset = 0; // .text-relative offset of the copied body.
  uint16_t link_pair_base = 0;      // cc-derived return-link pair.
  uint16_t target_pair_base = 0;    // dead pair holding the materialized address.
};

/// @brief Production attribution from an original anchor to its emitted bytes.
/// @details Offsets are relative to .text. The guest range is the effective
/// sequence: original replay for observations, replacement bytes for replacement.
/// KernelEntry and empty deletion have zero guest_size. For callable sites,
/// instrumentation_offset and instrumentation_size cover the call envelope and
/// exclude the effective guest sequence and resume branch. AfterInst maps the
/// relocated guest before its instrumentation range; ordinary BeforeInst maps
/// it after that range. Probe bodies are shared separately. An inline observation
/// reports its nop; replacement without a probe has an empty instrumentation range.
/// Return branches follow the guest and instrumentation ranges and are described
/// by the debug patch.
struct InstrumentedSite {
  InstrumentationKind kind = InstrumentationKind::BeforeInst;
  uint64_t original_offset = 0;
  uint32_t original_size = 0;
  uint64_t guest_offset = 0;
  uint32_t guest_size = 0;
  uint64_t instrumentation_offset = 0;
  uint32_t instrumentation_size = 0;
};

/// @brief Runtime obligation for the entry-prologue wrapper declared in the ELF.
enum class DbiKernargBinding { None, CallerSuppliedWrapper };
/// @brief Whether growth preserves live values or every originally declared GPR.
enum class GuestStatePreservation { LiveRegisters, DeclaredRegisters };

/// @brief Opt-in spacing before callable envelopes on CDNA5.
/// ConservativeKnownProducers admits dense F16 WMMA and decoded TRANS producers,
/// with eight independent V_NOPs before any envelope VGPR access. Unknown matrix
/// families and packed-permute adjacency remain excluded.
enum class Cdna5CallableSpacing { Default, ConservativeKnownProducers };

/// @brief A recognized guest capability unsupported by callable preservation.
enum class CallableCapabilityError { UnsupportedProducer, UnsupportedSpacing };

/// @brief Original SGPR/VGPR metadata counts needed to request register growth.
struct OriginalRegisterCounts {
  uint32_t sgprs = 0;
  uint32_t vgprs = 0;
};

struct InstrumentationResources {
  uint32_t sgprs = 0;
  uint32_t vgprs = 0;
  uint32_t kernarg_bytes = 0;
};

/// @brief Source-bound attribution and resources for one explicitly selected entry.
struct InstrumentedEntry {
  uint64_t original_descriptor_offset = 0;
  uint64_t prepared_descriptor_offset = 0;
  uint64_t original_entry_offset = 0;
  uint64_t prepared_entry_offset = 0;
  InstrumentationResources resources;
  std::vector<InstrumentedSite> sites = {};
};

/// @brief All-or-nothing result: failures publish neither ELF bytes nor sites.
struct InstrumentedCodeObject {
  std::vector<uint8_t> elf_bytes;
  std::vector<std::string> errors;
  /// Present for source-facts or checked-edit failures; errors retains the diagnostic.
  /// Request-shape and option errors use errors only.
  std::optional<TextEditError> edit_error;
  /// Present only when every accumulated failure is the same typed branch-capacity limit.
  std::optional<TrampolineBuildErrorCode> trampoline_error;
  /// Present only when every accumulated error is a known guest capability rejection.
  /// Identifies the first kind; callback, ABI and preservation errors remain untyped.
  std::optional<CallableCapabilityError> callable_capability_error;
  /// Present when patch() declines an input form it does not support; errors retains the message.
  std::optional<PatchRefusal> refusal;
  std::vector<std::string> warnings;
  std::vector<InstrumentedSite> sites;
  /// Legacy-path resources; zero for explicit entry requests, even one selection.
  InstrumentationResources resources;
  /// Explicit-entry results sorted by original_descriptor_offset. Find the
  /// requested descriptor here and read its resources for the kernarg wrapper size.
  std::vector<InstrumentedEntry> entries;
};

/// @brief Per-entry options keyed to a descriptor in the immutable input image.
struct EntryInstrumentationOptions {
  uint64_t descriptor_file_offset = 0;
  DbiKernargBinding kernarg_binding = DbiKernargBinding::None;
  GuestStatePreservation preservation = GuestStatePreservation::LiveRegisters;
  std::optional<OriginalRegisterCounts> register_growth;
  Cdna5CallableSpacing cdna5_spacing = Cdna5CallableSpacing::Default;
};

struct InstrumentationOptions {
  DbiKernargBinding kernarg_binding = DbiKernargBinding::None;
  GuestStatePreservation preservation = GuestStatePreservation::LiveRegisters;
  /// Original SGPR/VGPR metadata counts, already qualified by the consumer. Requests
  /// register-to-register preservation and bounded allocation growth; absent
  /// means the existing allocation/scratch policy.
  std::optional<OriginalRegisterCounts> register_growth;
  /// Explicit disjoint-entry observations; cannot be combined with legacy options.
  /// ReplaceWithInst is unsupported: ownership is proved on the original CFG.
  /// Every queued point must belong to exactly one requested entry scope.
  std::vector<EntryInstrumentationOptions> entries = {};
  Cdna5CallableSpacing cdna5_spacing = Cdna5CallableSpacing::Default;
};

/// @brief Result of Instrumentor::patch_with_debug_summaries().
///
/// Extends InstrumentedCodeObject with one InstrumentationPatch per applied
/// trampoline site, including replacement/deletion. Test / debug surface only;
/// the schema is unstable.
struct InstrumentedCodeObjectDebug : InstrumentedCodeObject {
  std::vector<InstrumentationPatch> patches;
};

/// @brief Permanent structural checks: would @p anchor work as a trampoline
///        anchor at @p anchor_offset?
///
/// Pure predicate. Does not look at any InstrumentationPoint. Answers only
/// "can the trampoline machinery splice an `s_branch` here and relocate the
/// original safely?"
///
/// Rules enforced (last two will eventually be relaxed):
///   - @p anchor_offset is dword aligned.
///   - anchor.size() is 4, 8 or 12 and fits inside @p text_bytes.
///   - anchor.raw_encoding() is non-null.
///   - anchor is not a branch/cond branch/indirect branch/indirect call/
///     program terminator, and branch_offset_bytes() is nullopt.
///   - the anchor operation has no prohibited PC-relative semantics
///     (s_getpc_b64, s_call_b64, s_setpc_b64, s_swappc_b64, s_rfe_*).
///   - anchor is not s_clause. Because this predicate has no surrounding
///     instruction-stream context, Instrumentor additionally rejects anchors
///     among the following instructions covered by an s_clause.
///
/// @p arch is accepted now so a future denylist can grow ISA-specific entries
/// without an API change; today's checks are uniform across all AMDGPU ISAs.
[[nodiscard]] bool is_relocatable_anchor(const Instruction &anchor, uint64_t anchor_offset,
                                         std::span<const uint8_t> text_bytes,
                                         rocjitsu::IsaFamily arch,
                                         std::string *error_out = nullptr);

/// @brief Validate that @p anchor is a legal trampoline anchor for @p pt.
///
/// Called by Instrumentor::validate_points() and also directly by tests
/// (the free-function form lets test fixtures use synthetic TestInstruction
/// objects without standing up an AmdGpuCodeObject). The anchor identity is
/// already resolved by the caller; @p pt is read for `filter_flags`, `kind`,
/// and the probe fields. See is_relocatable_anchor for rules.
///
/// Temporary rules enforced here:
///   - @p pt.replacement is absent; replacement requests use a separate path.
///   - @p pt.filter_flags is zero.
///   - @p pt.kind is BeforeInst, AfterInst, KernelEntry, or KernelExit. Boundaries require
///     a probe; KernelExit must name s_endpgm. The orchestrator separately checks
///     that KernelEntry names the sole kernel's descriptor entry.
///   - AfterInst requires a callable probe and a supported post-anchor state.
///     See emulation/rocjitsu/docs/dbi-design.md, "Key design constraint", for
///     the complete admission rules. Liveness proves addressing state before
///     the anchor.
///     @p setreg_vgpr_msb_fixup selects the concrete target's MODE-write behavior;
///     the default conservatively applies gfx1250's clobber semantics on CDNA5.
///   - @p pt.probe_obj and @p pt.probe_symbol are consistent: both set (a probe
///     call) or both empty (the inline nop). Setting only one is rejected.
///   - @p pt.probe_args is empty without a probe: an inline-nop site has
///     nowhere to put arguments.
///   - @p pt.force_full_exec is not set without a probe: an inline-nop site
///     has no call envelope whose mask could be widened.
[[nodiscard]] std::optional<ResolvedInstrumentationSite>
validate_anchor(const Instruction &anchor, uint64_t anchor_offset,
                std::span<const uint8_t> text_bytes, const InstrumentationPoint &pt,
                rocjitsu::IsaFamily arch, std::string *error_out = nullptr,
                bool setreg_vgpr_msb_fixup = true);

/// @brief Build a TrampolinePlan from a validated site.
///
/// Observation plans emit an inline nop before replaying the original.
/// Replacement plans omit the original and emit their supplied body (or empty
/// deletion) after any probe envelope. Probe-call plans share the base fields.
/// The caller chooses @p trampoline_offset (typically `patcher.text_size()`).
/// @returns std::nullopt for an unsupported architecture; writes the reason to
/// @p error_out when supplied.
[[nodiscard]] std::optional<TrampolinePlan>
make_trampoline_plan(const ResolvedInstrumentationSite &site, rocjitsu::IsaFamily arch,
                     uint64_t trampoline_offset, std::string *error_out = nullptr);

/// @brief Verify @p plan matches the inline-nop observation body shape:
///        exactly one `before_items` entry containing `s_nop 0`, empty
///        `after_items`, and `emit_original == true`.
///
/// This observation-specific guard lives at the orchestrator boundary so the
/// builder also accepts replacement and probe-call plans. Instrumentor::patch()
/// invokes it only for inline-nop observations; tests exercise it directly.
[[nodiscard]] bool validate_inline_nop_plan(const TrampolinePlan &plan,
                                            std::string *error_out = nullptr);

//==============================================================================
// Spill formula and policy (orchestrator-owned).
//
// The probe-call spill set is the live registers an instrumentation envelope
// would clobber:
//
//   instrument_clobbers = probe_clobbers | builder_clobbers
//   spill_set           = live_at_anchor & instrument_clobbers
//
// The two inputs come from different owners: `probe_clobbers` is the callee fact
// from ProbeClobberSummary (probe_clobber.h); `builder_clobbers` is the
// call-envelope fact the builder's resource plan reports (link pair,
// target-address pair, SCC temp, ...). These helpers take `builder_clobbers` as
// a plain RegisterSet rather than reaching into the builder's plan, so the
// formula is testable on its own. Combining the two and applying policy is the
// Instrumentor's job, so it lives here rather than in the callee-only
// probe_clobber unit.
//==============================================================================

/// @brief instrument_clobbers = probe body clobbers | builder envelope clobbers.
[[nodiscard]] RegisterSet compute_instrumentation_clobbers(const ProbeClobberSummary &probe_summary,
                                                           const RegisterSet &builder_clobbers);

/// @brief Registers a probe call overwrites independently of any per-site
///        choice: every probe body's ordinary clobbers, plus the link pair each
///        one returns through.
///
/// @details The set framework storage that must outlive a probe call has to
/// avoid. The envelope's own temps are absent because they are picked per site,
/// after this set has already constrained such storage.
///
/// Unioned over *every* probe in the patch rather than the ones a given site
/// calls: storage written at kernel entry and read at a later site has to
/// survive each probe call in between, whichever probe that is.
///
/// @param probes    The patch's probe registry.
/// @param summaries One clobber summary per entry of @p probes, in the same
///                  order. A size mismatch is a caller error and fails closed.
/// @param out       Filled with the union on success; untouched on failure.
/// @returns false when the inputs disagree in size or a probe's ABI names no
///          usable link pair.
[[nodiscard]] bool compute_probe_reserved_registers(std::span<const ProbeCallable> probes,
                                                    std::span<const ProbeClobberSummary> summaries,
                                                    RegisterSet &out,
                                                    std::string *error_out = nullptr);

/// @brief spill_set = live_at_anchor & instrumentation_clobbers.
[[nodiscard]] RegisterSet compute_spill_set(const RegisterSet &live_at_anchor,
                                            const RegisterSet &instrumentation_clobbers);

/// @brief Reserve a scratch slot per VGPR in @p spill_set and fill @p out.
///
/// Fails closed (returns false, @p out empty) on a non-VGPR register, an arch
/// with no scratch emitter, a slot past the scratch limit, or an offset that
/// does not fit the scratch offset field.
[[nodiscard]] bool plan_vgpr_spills(const RegisterSet &spill_set, SpillManager &spills,
                                    rocjitsu::IsaFamily arch, std::vector<SpillSlot> &out,
                                    std::string *error_out = nullptr);

/// @brief Reserve a scratch slot per SGPR in @p spill_set, pick a bridge VGPR
///        (lowest of the @p kernel_vgpr_count allocated VGPRs that is in neither
///        @p bridge_unavailable nor @p vgpr_spills), and fill @p out and
///        @p out_bridge.
///
/// @p bridge_unavailable is the set the bridge must avoid, and it **must include
/// everything live at the anchor**. The prologue's `v_writelane` destroys the
/// bridge's incoming value, and the epilogue reloads the *spilled SGPR's* slot
/// into it, not its own -- so a bridge that was live and is not itself in
/// @p vgpr_spills is never restored. Callers may pass a superset (registers the
/// envelope will write, say), never a subset.
///
/// Fails closed (returns false, @p out empty) on a non-SGPR register, no free
/// bridge VGPR within the kernel's allocation, an arch with no scratch emitter, a
/// slot past the scratch limit, or an offset that does not fit the offset field.
[[nodiscard]] bool plan_sgpr_spills(const RegisterSet &spill_set,
                                    const RegisterSet &bridge_unavailable,
                                    const std::vector<SpillSlot> &vgpr_spills,
                                    uint32_t kernel_vgpr_count, SpillManager &spills,
                                    rocjitsu::IsaFamily arch, std::vector<SpillSlot> &out,
                                    uint16_t &out_bridge, std::string *error_out = nullptr);

/// @brief Reserve a scratch slot per AccVGPR in @p spill_set and fill @p out.
///
/// AccVGPRs store/load directly out of the accumulator file via the CDNA scratch
/// `acc` bit -- no bridge VGPR needed. @p acc_count is the kernel's allocated
/// AccVGPR count (unified VGPR budget minus the ACCUM_OFFSET window base); an index
/// at or past it is rejected so we never spill an AGPR the kernel did not allocate.
///
/// Fails closed (returns false, @p out empty) on a non-AccVGPR register, a target
/// with no AccVGPR file (non-CDNA), an AGPR index past @p acc_count, an arch with no
/// scratch emitter, a slot past the scratch limit, or an offset that does not fit the
/// scratch offset field.
[[nodiscard]] bool plan_acc_spills(const RegisterSet &spill_set, uint32_t acc_count,
                                   SpillManager &spills, rocjitsu::IsaFamily arch,
                                   std::vector<SpillSlot> &out, std::string *error_out = nullptr);

/// @brief Does a kernel that allocates @p kernel_sgpr_count SGPRs own the fixed
///        return-link pair s[link_base : link_base+1]?
///
/// The probe-call trampoline returns through a link pair fixed by the calling
/// convention (s[30:31] today). A kernel only owns SGPRs [0, sgpr_count), so it
/// is possible that it does not own the registers even if they look dead from
/// liveness. This coarse gate fails such a kernel closed early.
///
/// With explicit register growth, the orchestrator first widens the allocation
/// to include this fixed pair. Otherwise the original allocation must own it.
[[nodiscard]] constexpr bool probe_link_pair_fits_in_kernel(uint32_t kernel_sgpr_count,
                                                            uint16_t link_base) {
  return kernel_sgpr_count >= static_cast<uint32_t>(link_base) + 2;
}

/// @brief Does a kernel whose ordinary VGPRs end at @p ordinary_vgpr_bound own
///        the argument VGPRs @p abi names?
///
/// The same coarse ownership question as probe_link_pair_fits_in_kernel, for the
/// other set of registers the ABI fixes rather than picks. An index at or past
/// the bound is either unallocated or aliases an AGPR, and the envelope would
/// write it before the call. The orchestrator may explicitly grow the allocation;
/// otherwise a site that does not fit fails closed.
///
/// An @p abi passing no arguments always fits.
[[nodiscard]] constexpr bool probe_args_fit_in_kernel(uint32_t ordinary_vgpr_bound,
                                                      const ProbeAbi &abi) {
  return ordinary_vgpr_bound >=
         static_cast<uint32_t>(abi.arg_vgpr_base) + static_cast<uint32_t>(abi.num_arg_vgprs);
}

/// @brief DBI orchestrator. Resolves observation/replacement sites, plans and
///        builds their trampolines, and uses CodeObjectPatcher to emit a new ELF.
///
/// Single-attempt: each Instrumentor instance owns one call to patch() or
/// patch_with_debug_summaries(), success or failure. Could expand to allow
/// calls again upon failure. Re-instrumenting and already instrumented code
/// is a much more difficult task.
///
/// Block decoding is lazy so the CFG is built on the first call that needs
/// it (validate_points / find_instruction_at_offset). Structural facts are also
/// lazy; queries and probe-free replacements without resource growth normally
/// need no CFG or liveness. Sized RDNA4 function alignment requires the original
/// CFG to qualify the gaps. Mixed batches analyze the effective replacement program.
class Instrumentor {
public:
  /// @param obj  The code object to instrument. Borrowed; must outlive the
  ///             Instrumentor and must remain immutable and unmoved.
  /// @param arch The ISA used to decode @p obj. An arch that has no
  ///             registered Decoder (RV32I/RV64I/INVALID/etc.) surfaces as
  ///             a ValidationResult / InstrumentedCodeObject error at
  ///             validate_points() / patch() time rather than at construction.
  Instrumentor(const AmdGpuCodeObject &obj, rocjitsu::IsaFamily arch,
               InstrumentationOptions options = {});
  ~Instrumentor();

  Instrumentor(const Instrumentor &) = delete;
  Instrumentor &operator=(const Instrumentor &) = delete;

  /// @brief Queue a point. The point is not validated until validate_points().
  void add_point(InstrumentationPoint pt);

  /// @brief Convenience: queue a point identified by its .text-relative byte
  ///        offset. Equivalent to constructing an InstrumentationPoint with
  ///        anchor_offset set. Handy when callers walk basic blocks themselves
  ///        and already have the offset of each candidate instruction.
  void add_point_by_offset(uint64_t anchor_offset,
                           InstrumentationKind kind = InstrumentationKind::BeforeInst);

  struct ValidationResult {
    std::vector<ResolvedInstrumentationSite> sites;
    std::vector<std::string> errors; // Fatal; sites is empty when non-empty.
    /// Present for source-facts or structural replacement-batch failures.
    /// Request-shape and option errors use errors only, as in the patch result.
    std::optional<TextEditError> edit_error;
    std::optional<CallableCapabilityError> callable_capability_error;
    /// Present when patch() would decline the code object, as in the patch result.
    std::optional<PatchRefusal> refusal;
  };

  /// @brief Look up each queued point's anchor and validate it.
  ///
  /// Currently all-or-nothing: on any failure, `sites` is empty and `errors`
  /// lists every fatal diagnostic encountered. On success, `sites` contains
  /// one record per resolved site and `errors` is empty. A same-site
  /// BeforeInst/probe plus replacement pair becomes one site in the replacement
  /// request's position; other points retain insertion order.
  /// Observation success establishes per-site eligibility; final encoded-batch
  /// reference and layout checks run in patch(). Replacement validation checks
  /// source extents and complete bodies; final anchor edits are checked before writing.
  [[nodiscard]] ValidationResult validate_points();

  /// @brief Full-source instruction, clause and direct-reference facts.
  /// @details Performs shared structural admission, using the original CFG to
  /// qualify sized RDNA4 function alignment when present. No liveness is required.
  /// Returns null and sets error on failure. The borrowed result must not outlive
  /// the last Instrumentor sharing these facts or the immutable, unmoved source.
  [[nodiscard]] const InstructionBoundaries *instruction_boundaries(TextEditError &error);

  /// @brief Create an empty single-attempt queue for the same source and options.
  /// @details Initializes and shares immutable full-text structural facts only;
  /// queued points, patch-attempt state, CFG and liveness are never inherited.
  /// This works before or after the parent's patch attempt. The child may outlive
  /// the parent, but the borrowed source must outlive both and remain immutable
  /// and unmoved. A different source or architecture requires a new Instrumentor.
  [[nodiscard]] FailureOr<std::unique_ptr<Instrumentor>> fork(TextEditError &error);

  /// @brief Validate, plan, build, and apply the queued points; emit a
  ///        patched ELF.
  ///
  /// All per-site validation and builder output is preflighted before any
  /// patcher mutation, so a late failure (e.g. branch-range overflow) can't
  /// leak a half-built ELF. Thus `elf_bytes` is either fully populated or empty
  /// with diagnostics in `errors`.
  ///
  /// Requires at least one queued InstrumentationPoint; queuing zero is a fatal
  /// error. Shares the single-attempt budget with patch_with_debug_summaries();
  /// see the class-level note.
  ///
  /// Entry-storage arguments require CallerSuppliedWrapper. The caller must
  /// bind that wrapper for every instrumented dispatch. Resource edits require
  /// an existing supported AMDHSA metadata note. ReplaceWithInst shares probe
  /// and resource planning with observations. One replacement can carry a probe
  /// directly, or coalesce a callable BeforeInst at the same offset in either
  /// request order. Conflicting duplicate operations are rejected. The private
  /// mutation layout supplies fresh CFG/liveness for the whole mixed batch.
  [[nodiscard]] InstrumentedCodeObject patch();

  /// @brief Same as patch(), plus per-site InstrumentationPatch summaries.
  ///
  /// Refuses the same points patch() does.
  ///
  /// Currently intended for tests and debugging, although could eventually
  /// be used to communicate important information for the host (an ordering
  /// of which instructions were instrumented and should be analyzed further
  /// for post-processing. Per-site info not yet stable.
  [[nodiscard]] InstrumentedCodeObjectDebug patch_with_debug_summaries();

private:
  const AmdGpuCodeObject &obj_;
  rocjitsu::IsaFamily arch_;
  InstrumentationOptions options_;
  std::vector<InstrumentationPoint> points_;
  bool patched_ = false;

  struct EntryPatchPlan;
  EntryPatchPlan *entry_plan_ = nullptr;
  ValidationResult *entry_validation_ = nullptr;
  std::optional<uint64_t> planning_descriptor_offset_;
  std::optional<uint64_t> planning_cave_offset_;
  [[nodiscard]] InstrumentedCodeObjectDebug patch_entries();

  // Tests can bypass runtime-binding gates to inspect a plan or supply their own
  // dispatch support. Planner validation still runs; production callers cannot
  // bypass the gates.
  friend struct InstrumentorTestAccess;
  bool skip_patch_gates_ = false;
  // Tests can leave PC-relative data literals unrebased to observe the stale reads they prevent.
  bool skip_pc_relative_rebase_ = false;

  // Lazily populated.
  std::unique_ptr<Decoder> decoder_;
  // Private mutation-only layout used to analyze effective guest semantics
  // before planning any probe. Owns its bytes; never emitted or shared.
  std::unique_ptr<AmdGpuCodeObject> analysis_object_;
  std::vector<std::unique_ptr<BasicBlock>> blocks_;
  std::unique_ptr<LivenessAnalysis> liveness_;
  class CallableStateAnalysis;
  std::unique_ptr<CallableStateAnalysis> callable_state_analysis_;
  // .text-relative byte offset -> decoded Instruction. Populated alongside
  // blocks_ so find_instruction_at_offset is O(1). Pointers are stable for
  // the lifetime of blocks_ (BasicBlock owns the Instructions via unique_ptr).
  std::unordered_map<uint64_t, const Instruction *> offset_to_inst_;
  // Full-section index for the current CFG, possibly the private mutation layout.
  // Source facts retain their own immutable pristine index; source writes never
  // use an effective-program index as proof of original instruction extents.
  InstructionBoundaries instruction_boundaries_;
  std::shared_ptr<const SourceTextFacts> source_facts_;
  // Computed once from the source .text and shared with fork()s.
  std::shared_ptr<const PcDataReferences> pc_data_references_;
  bool blocks_built_ = false;

  // Returns false if no decoder exists for arch_ (RV32I/RV64I/INVALID/etc.);
  // in that case *error_out is set and blocks_built_ stays false so the failure
  // is reported instead of crashing in BasicBlock::build.
  [[nodiscard]] bool ensure_blocks_built(std::string *error_out = nullptr);
  [[nodiscard]] bool ensure_decoder(std::string *error_out = nullptr);
  [[nodiscard]] bool ensure_source_facts(TextEditError &error);
  [[nodiscard]] const PcDataReferences &ensure_pc_data_references();
  // A getpc that patch() can neither rebase nor leave alone, or a data literal that one of
  // @p replacements removes, once growth moves storage.
  [[nodiscard]] std::optional<PatchRefusal>
  pc_relative_refusal(std::span<const ResolvedInstrumentationSite> replacements);
  [[nodiscard]] bool ensure_liveness_built(uint8_t wave_size,
                                           std::span<const KernelDescriptorInfo> kernels,
                                           std::string *error_out = nullptr,
                                           std::span<const InstrumentationPoint> observations = {});
  [[nodiscard]] const Instruction *find_instruction_at_offset(uint64_t anchor_offset) const;

  // The DBI entry prologue as a dispatch-only stub in the cave: the descriptor
  // is redirected to it, and it branches to the untouched original entry. Not
  // one of the caller's points: it exists because a probe asked for the
  // framework's entry storage, and it is what defines that storage.
  struct EntryProloguePatch {
    uint64_t padding_bytes = 0;           ///< s_nop fill ahead of the stub, for entry alignment.
    uint64_t stub_offset = 0;             ///< .text offset the descriptor enters at.
    std::optional<uint16_t> storage_base; ///< Persistent pair, when context is requested.
    std::vector<EntryRegisterCapture> captured_registers;
    std::vector<uint32_t> words; ///< Prologue, then s_branch to the original entry.
  };

  // Gate the kernel, choose the storage, and build the stub for a cave that
  // currently ends at @p cave_offset. Fails closed with a diagnostic rather
  // than patching a kernel the prologue could not cover.
  [[nodiscard]] std::optional<EntryProloguePatch> plan_entry_prologue(
      const std::vector<KernelDescriptorInfo> &kernels, std::optional<uint32_t> kernel_sgpr_count,
      const std::vector<BasicBlock *> &scope, const std::vector<ProbeCallable> &probes,
      const std::vector<ProbeClobberSummary> &summaries, uint64_t cave_offset,
      std::string *error_out, TrampolineBuildErrorCode *error_code = nullptr);

  // Everything one resolution pass produces.
  struct ResolvedPoints;

  // Validate and resolve every queued point in one pass.
  [[nodiscard]] ResolvedPoints resolve_points();
  [[nodiscard]] bool
  prepare_mutation_analysis(std::span<const ResolvedInstrumentationSite> replacements,
                            TextEditError &error);
};

} // namespace rocjitsu
