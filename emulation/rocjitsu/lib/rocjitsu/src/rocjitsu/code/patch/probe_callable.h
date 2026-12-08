// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

/// @file probe_callable.h
/// @brief Turn a resolved probe symbol into a self-contained, callable probe
///        body: its instruction words plus its verified ABI.

#pragma once

#include "rocjitsu/code/rj_code.h"
#include "rocjitsu/isa/isa_family.h"
#include "rocjitsu/isa/register_set.h"

#include <cstdint>
#include <optional>
#include <span>
#include <string>
#include <vector>

namespace rocjitsu {

class AmdGpuCodeObject;
class Instruction;
struct ResolvedProbeSymbol;

/// @brief Whether a CDNA5 instruction may need software-managed VALU spacing.
/// @details Includes scaled matrix families without MATRIX_REGISTER_ACCESSES.
[[nodiscard]] bool may_require_cdna5_valu_spacing(const Instruction &inst);

/// @brief Whether a CDNA5 producer exceeds the bounded callable spacing policy.
[[nodiscard]] bool is_unsupported_cdna5_valu_producer(const Instruction &inst);

/// @brief Whether a CDNA5 packed permute requires an immediately issuing VALU.
[[nodiscard]] bool requires_cdna5_valu_follower(const Instruction &inst);

/// @brief The return-link rule a verified probe body conforms to.
///
/// @details Names only how the body returns. The registers a convention
/// implies are reported by derive_probe_abi(), so this enum does not carry one
/// enumerator per combination of the properties an ABI has.
enum class ProbeCallingConvention {
  Unknown,                ///< Not yet verified / unrecognized.
  AmdGpuFuncReturnS30S31, ///< Returns via s_setpc_b64 s[30:31].
};

/// @brief A link-pair base no calling convention can select.
///
/// @details A 64-bit scalar operand must name an even-aligned register pair, so
/// an odd base is invalid by construction rather than by convention. Used as
/// ProbeAbi's default so the field reads as obviously unset to anyone inspecting
/// one, rather than plausible. Validity does not turn on it -- that is
/// is_valid_probe_abi()'s job.
inline constexpr uint16_t kUnsetLinkPairBase = 1;

/// @brief The most argument dwords a probe can be handed in registers.
///
/// @details Arguments are delivered one dword per VGPR from arg_vgpr_base. The
/// convention fills v0 upward through v30 -- v31 is reserved for the packed
/// workitem id -- so 31 dwords is the most that arrive in registers.
///
/// 16 is an arbitrary cap well inside that: the free-register search would
/// refuse an argument block near 31 long before the convention did, and only
/// single-dword integer arguments have been measured. Raising it toward 31
/// needs no ABI change.
inline constexpr uint8_t kMaxProbeArgVgprs = 16;

/// @brief Where the trampoline gets an argument dword it hands the probe.
///
/// @details Each source names one dword. The framework must be able to produce
/// the value at the site, so this is a closed set, not an operand the caller
/// can point anywhere.
///
/// The EXEC sources read the observation mask (after the anchor for AfterInst)
/// out of the dead SGPR pair the envelope
/// saved it into, not out of `exec`: argument writes run under a forced full
/// mask, so by then `exec` no longer holds the value the guest had. Passing one
/// therefore requires a site that saves EXEC, which every argument-passing site
/// already does.
///
/// The log-buffer sources read the framework's persistent entry-storage SGPR
/// pair, which the kernel-entry prologue loaded out of the rocjitsu kernarg
/// wrapper.
enum class ProbeArgSource {
  Immediate,      ///< A build-time constant carried in ProbeArgValue::immediate.
  AnchorExecLo,   ///< Low dword of EXEC at the selected observation point.
  AnchorExecHi,   ///< High dword of that mask. Wave64 only.
  LogBufferPtrLo, ///< Low dword of the pointer in the entry-storage pair.
  LogBufferPtrHi, ///< High dword of that pointer.
  AnchorVgpr,     ///< Guest VGPR value at the selected observation point.
  EntryVgprLane0, ///< Lane zero of a VGPR, captured once at dispatch entry.
  EntrySgpr,      ///< Original guest SGPR, captured after wrapper restoration.
  EntryTtmp,      ///< Original guest trap-temporary register, indexed from zero.
  AnchorSgpr,     ///< Ordinary guest SGPR at the selected observation point.
};

/// @brief One argument dword: where it comes from, and its value when that is a
///        build-time constant.
struct ProbeArgValue {
  ProbeArgSource source = ProbeArgSource::Immediate;
  uint32_t immediate = 0;      ///< Read only when source is Immediate.
  uint16_t register_index = 0; ///< Register index for a register-sourced argument.

  constexpr bool operator==(const ProbeArgValue &) const = default;
};

/// @brief A ProbeArgValue carrying the constant @p imm.
///
/// @details The common case, and the one a caller writes inline, so it gets a
/// name rather than a two-field aggregate at every site.
[[nodiscard]] inline constexpr ProbeArgValue probe_arg_imm(uint32_t imm) {
  return ProbeArgValue{.source = ProbeArgSource::Immediate, .immediate = imm};
}

/// @brief Capture a guest VGPR before any argument destination is overwritten.
[[nodiscard]] inline constexpr ProbeArgValue probe_arg_vgpr(uint16_t index) {
  return ProbeArgValue{.source = ProbeArgSource::AnchorVgpr, .register_index = index};
}

/// @brief Broadcast an ordinary guest SGPR at the observation point to all probe lanes.
[[nodiscard]] inline constexpr ProbeArgValue probe_arg_sgpr(uint16_t index) {
  return ProbeArgValue{.source = ProbeArgSource::AnchorSgpr, .register_index = index};
}

/// @brief Registers an observation requires in addition to the guest's own uses.
/// @details Callers must validate indices against the kernel's ordinary register
/// allocations before using the set for resource planning.
[[nodiscard]] inline RegisterSet probe_argument_registers(std::span<const ProbeArgValue> args) {
  RegisterSet registers;
  for (const ProbeArgValue &arg : args) {
    if (arg.source == ProbeArgSource::AnchorVgpr && arg.register_index < 256) {
      registers.expand(RegisterRef{RegClass::VGPR, arg.register_index, 1});
    } else if (arg.source == ProbeArgSource::AnchorSgpr &&
               arg.register_index < REGISTER_SET_MAX_SGPRS) {
      registers.expand(RegisterRef{RegClass::SGPR, arg.register_index, 1});
    }
  }
  return registers;
}

/// @brief Does @p source read the saved anchor EXEC pair?
[[nodiscard]] inline constexpr bool reads_anchor_exec(ProbeArgSource source) {
  return source == ProbeArgSource::AnchorExecLo || source == ProbeArgSource::AnchorExecHi;
}

/// @brief The register class captured at guest entry, or nullopt for other sources.
[[nodiscard]] inline constexpr std::optional<RegClass> entry_register_class(ProbeArgSource source) {
  switch (source) {
  case ProbeArgSource::EntrySgpr:
    return RegClass::SGPR;
  case ProbeArgSource::EntryTtmp:
    return RegClass::TTMP;
  case ProbeArgSource::EntryVgprLane0:
    return RegClass::VGPR;
  default:
    return std::nullopt;
  }
}

/// @brief Whether entry-TTMP capture supports @p arch without trap-handler privilege.
/// @details RDNA4 and CDNA5 permit user reads of TTMP0-15. Keep the supported
/// set explicit: CDNA4 reads return zero, and an unclassified target must not
/// silently expose unavailable entry inputs.
[[nodiscard]] inline constexpr bool supports_entry_ttmp_capture(rocjitsu::IsaFamily arch) {
  return arch == rocjitsu::IsaFamily::Rdna4 || arch == rocjitsu::IsaFamily::Cdna5;
}

/// @brief Does @p source read the framework's persistent entry-storage pair?
[[nodiscard]] inline constexpr bool reads_entry_storage(ProbeArgSource source) {
  return source == ProbeArgSource::LogBufferPtrLo || source == ProbeArgSource::LogBufferPtrHi ||
         entry_register_class(source).has_value();
}

/// @brief Is @p source one of the values ProbeArgSource declares?
///
/// @details A scoped enum still holds whatever a cast puts in it. The planner
/// counts the words an argument costs and the emitter produces them, so a value
/// neither of them has a case for would be counted one way and emitted another,
/// and the plan/emit drift guard is the only thing that would notice. Both paths
/// screen the source instead of assuming the type did.
[[nodiscard]] inline constexpr bool is_declared_probe_arg_source(ProbeArgSource source) {
  switch (source) {
  case ProbeArgSource::Immediate:
  case ProbeArgSource::AnchorExecLo:
  case ProbeArgSource::AnchorExecHi:
  case ProbeArgSource::LogBufferPtrLo:
  case ProbeArgSource::LogBufferPtrHi:
  case ProbeArgSource::AnchorVgpr:
  case ProbeArgSource::AnchorSgpr:
  case ProbeArgSource::EntryVgprLane0:
  case ProbeArgSource::EntrySgpr:
  case ProbeArgSource::EntryTtmp:
    return true;
  }
  return false;
}

/// @brief Where a verified convention places the values the framework, rather
///        than the probe body, is responsible for producing.
///
/// @details Derived from the convention and the declared argument count by
/// derive_probe_abi(). A POD, so a caller can still build one by hand — the
/// fail-closed tests rely on being able to — which is why consumers ask
/// is_valid_probe_abi() rather than trusting the fields.
struct ProbeAbi {
  ProbeCallingConvention cc = ProbeCallingConvention::Unknown;
  uint16_t link_pair_base = kUnsetLinkPairBase; ///< Base of the return-link SGPR pair.
  uint16_t arg_vgpr_base = 0;                   ///< First VGPR holding an argument dword.
  uint8_t num_arg_vgprs = 0;                    ///< Argument dwords passed, one per VGPR.

  constexpr bool operator==(const ProbeAbi &) const = default;
};

/// @brief The ABI @p cc implies when the probe is called with @p num_arg_dwords
///        argument dwords, or std::nullopt if that pairing is not supported.
///
/// @details The count is an input, not a property of the convention: one
/// convention covers probes of any supported arity.
[[nodiscard]] inline constexpr std::optional<ProbeAbi>
derive_probe_abi(ProbeCallingConvention cc, uint8_t num_arg_dwords = 0) {
  if (num_arg_dwords > kMaxProbeArgVgprs) {
    return std::nullopt;
  }
  // No default case: a convention added to the enum should fail the build here
  // rather than silently derive to nullopt. The trailing return keeps a value
  // cast from outside the enumerators from running off the end.
  switch (cc) {
  case ProbeCallingConvention::AmdGpuFuncReturnS30S31:
    return ProbeAbi{
        .cc = cc, .link_pair_base = 30, .arg_vgpr_base = 0, .num_arg_vgprs = num_arg_dwords};
  case ProbeCallingConvention::Unknown:
    break;
  }
  return std::nullopt;
}

/// @brief Could @p abi have come out of derive_probe_abi()?
///
/// @details Answered by re-deriving and comparing, so the question the name asks
/// is the question that gets tested. A weaker screen -- "recognized convention,
/// even-aligned pair" -- would admit an ABI whose link pair or argument window
/// its own convention never chooses, which is the shape a hand-built one takes.
/// Re-derives from @p abi's own count: deriving from a fixed count would accept
/// any num_arg_vgprs.
[[nodiscard]] inline constexpr bool is_valid_probe_abi(const ProbeAbi &abi) {
  return derive_probe_abi(abi.cc, abi.num_arg_vgprs) == abi;
}

/// @brief The return-link register pair @p abi returns through.
///
/// @details Meaningful only for an @p abi that passes is_valid_probe_abi(),
/// like the field it wraps. Exists so consumers reason about "the link pair"
/// rather than re-deriving that it is two SGPRs starting at link_pair_base.
[[nodiscard]] inline constexpr RegisterRef probe_link_pair(const ProbeAbi &abi) {
  return RegisterRef{RegClass::SGPR, abi.link_pair_base, 2};
}

/// @brief The VGPRs @p abi delivers argument dwords in, empty when it passes
///        none.
///
/// @details Separate from supplied_registers(), which also covers the link pair.
/// This is the set the trampoline writes at the call site, so argument
/// materialization and its clobber accounting key on it.
///
/// An @p abi that fails is_valid_probe_abi() passes nothing.
[[nodiscard]] RegisterSet arg_registers(const ProbeAbi &abi);

/// @brief The registers @p abi has the framework supply to the probe body.
///
/// @details A body that reads one of these is not depending on state that only
/// exists at kernel entry, so a live-in analysis subtracts this set before
/// concluding a probe cannot be called from an arbitrary site. Collecting the
/// per-convention register knowledge behind one query keeps that analysis from
/// having to enumerate the conventions itself.
///
/// An @p abi that fails is_valid_probe_abi() supplies nothing.
[[nodiscard]] RegisterSet supplied_registers(const ProbeAbi &abi);

/// @brief A probe body extracted from a code object and verified to be safe to
///        relocate verbatim into the instrumented code object.
struct ProbeCallable {
  std::string symbol;                                        ///< Resolved symbol name.
  rocjitsu::IsaFamily arch = rocjitsu::IsaFamily::Invalid;   ///< ISA the body decodes as.
  rj_code_target_id_t target = ROCJITSU_CODE_TARGET_INVALID; ///< Concrete ISA target, if known.
  std::vector<uint32_t> body_words; ///< The body's instruction words, in order.
  ProbeAbi abi;                     ///< Verified convention and the registers it implies.

  /// Where the framework sources each argument dword, one entry per
  /// abi.num_arg_vgprs. Declared by the caller, like the count the ABI came
  /// from: a body that reads v0 cannot say whether it wants a constant or the
  /// anchor EXEC mask. Immediate values and the guest register selected by an
  /// AnchorVgpr slot can vary per site; the source kinds describe the shared body.
  std::vector<ProbeArgSource> arg_sources;

  /// Run the body with every lane enabled rather than under the mask the guest
  /// had at the anchor. A property of what the probe computes, so it is fixed
  /// here for every site that calls this probe.
  ///
  /// Declared rather than derived, and nothing in the body can be checked
  /// against it. build_probe_callable() therefore does not take it; the caller
  /// that owns the declaration fills it in. A descriptor carried by the probe
  /// object would own it instead; there is none today.
  bool force_full_exec = false;

  /// Byte offset of the body once it has been laid out in the instrumented
  /// code object's text.
  /// Currently zero here because that placement depends on the trampoline
  /// size and the final cave-placement API, neither of which exists yet.
  uint64_t output_text_offset = 0;
};

/// @brief Extract and verify the body of @p sym (already resolved out of
///        @p probe_obj) as a self-contained callable probe decoded for @p arch.
///
/// Verification is intentionally conservative (fail-closed). The body must:
///   - copy in-bounds out of the code object image,
///   - have no relocation applied anywhere inside it,
///   - decode cleanly as a sequence of @p arch instructions that exactly tiles
///     the body (no instruction running past its end),
///   - contain no call (s_swappc_b64 / s_call_b64) and no explicit scratch
///     access (FLAT scratch_* / SMEM s_scratch_*); note private access via FLAT
///     addressing, or via a buffer instruction given a scratch resource
///     descriptor, is not statically detectable here and is not rejected,
///   - contain no MFMA/SMFMAC, or CDNA5 matrix/transcendental instruction:
///     completion before state restoration is not yet proven, even with padding,
///   - contain no RDNA4 image instruction (VIMAGE / VSAMPLE), whose decoded
///     operands do not name every register it reads and writes,
///   - on CDNA1-4, contain no instruction that may enable MODE.VSKIP
///     (s_setvskip or an overlapping s_setreg* write), because the call
///     envelope's vector restores require VSKIP clear; provably clearing
///     writes are permitted,
///   - on CDNA5, contain no s_setreg* or s_set_vgpr_msb* instruction, to
///     conservatively preserve the VGPR-bank state required by the call ABI, and
///   - end in `s_setpc_b64 s[30:31]`.
///
/// On success the returned ProbeCallable carries the ABI derived from
/// AmdGpuFuncReturnS30S31 and @p num_arg_dwords. Returns std::nullopt (with a
/// reason written to @p error_out, if non-null) on any failure.
///
/// @param num_arg_dwords How many argument dwords the caller intends to pass.
///   Declared, not inferred: nothing in a body distinguishes "reads v0 as its
///   first argument" from "reads v0 uninitialized". A count over
///   kMaxProbeArgVgprs is rejected. Whether the body agrees with the
///   declaration is decided by analyze_probe_live_ins(), which subtracts what
///   this ABI supplies.
[[nodiscard]] std::optional<ProbeCallable> build_probe_callable(const AmdGpuCodeObject &probe_obj,
                                                                const ResolvedProbeSymbol &sym,
                                                                rocjitsu::IsaFamily arch,
                                                                uint8_t num_arg_dwords = 0,
                                                                std::string *error_out = nullptr);

} // namespace rocjitsu
