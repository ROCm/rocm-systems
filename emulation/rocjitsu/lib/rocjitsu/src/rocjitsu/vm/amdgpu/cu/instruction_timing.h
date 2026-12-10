// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

/// @file instruction_timing.h
/// @brief The static view of a decoded instruction a cycle-level sequencer needs.

#pragma once

#include "rocjitsu/isa/arch/amdgpu/shared/vgpr_msb.h"
#include "rocjitsu/isa/instruction.h"
#include "rocjitsu/isa/isa_family.h"
#include "rocjitsu/isa/register_set.h"
#include "rocjitsu/vm/amdgpu/cu/memory_pipeline.h"

#include <cstdint>
#include <memory>
#include <optional>

namespace rocjitsu::amdgpu {

/// @brief What a cycle-level sequencer needs to know about one decoded instruction.
/// @details Derived once, when a sequencer decodes the instruction ahead of
/// the CU, and holds that decoded Instruction. Flags the Instruction already
/// carries are read through it; this keeps only what is costly to derive:
/// register hazards and the wait-counter increments. The CU decodes the
/// instruction again when it executes, so this copy is never executed.
struct InstructionTiming {
  /// Registers whose pending writes this instruction must wait for: its
  /// reads (RAW) and its writes (WAW).
  RegisterSet hazards;
  /// Registers this instruction writes.
  RegisterSet writes;
  /// The decoded instruction. Null only in a record built by hand, which has
  /// no flags: every accessor below requires it. Immutable and independent of
  /// where the code lives, so copies of a record share it, and a sequencer may
  /// copy an earlier record of the same code instead of decoding it again. The
  /// copy keeps the earlier pc, which the sequencer must rewrite, and its reuse
  /// must be keyed by everything classification depends on: the code words,
  /// the wave size, and any state the sequencer's decoding adds, such as the
  /// VGPR bank gfx1250's MODE.VGPR_MSB selects.
  std::shared_ptr<const Instruction> inst;
  /// Byte address the instruction was fetched from.
  uint64_t pc = 0;
  /// Every wait-counter increment the instruction can make at issue, one entry
  /// per increment: the counter capacity to reserve before it issues. For FLAT
  /// this is an upper bound covering every memory domain the decoder allows;
  /// the counters actually charged are known only once the CU routes the
  /// addresses, and may be fewer (see WavefrontSlot::issued_memory()).
  MemoryPipeline::WaitCounterTokens counters;

  /// @brief The decoded instruction.
  const Instruction &instruction() const { return *inst; }
  /// @brief Encoded size in bytes.
  uint32_t size() const { return static_cast<uint32_t>(inst->size()); }
  /// @brief The block the instruction issues to.
  ExecutionBlock block() const { return inst->amdgpu_execution_block(); }
  /// @brief Whether fetch stops after this instruction until it issues and the
  /// wave's next PC is known.
  bool redirects_fetch() const { return inst->writes_pc(); }
  /// @brief Whether no younger instruction of the wave issues until this one
  /// has: control flow, waits, barriers, sleeps and the end of the program.
  bool serializing() const {
    return inst->writes_pc() || inst->is_waitcnt() || inst->is_barrier() || inst->suspends_wave();
  }

  /// @brief Every wait-counter increment @p inst can make at issue on @p arch:
  /// the counters classify() reserves for it.
  /// @details They come from the decoder's memory-issue obligations. An
  /// instruction without them counts what the wait checker's per-operation
  /// rules (WaitcheckTarget::classify_events()) say it does, in the units
  /// MemoryWaitScoreboard::issue_units() gives. On RDNA4, `s_sendmsg`,
  /// `s_get_barrier_state` and `s_barrier_signal_isfirst` count KMCNT,
  /// `s_sendmsg_rtn_*` two KMCNT units (the send and the returned value),
  /// `global_wb` and `global_wbinv` STORECNT, `ds_param_load` EXPCNT, and
  /// `s_prefetch_data` nothing; on CDNA3 `s_sendmsg` counts LGKMCNT.
  /// Counters without a memory-pipeline equivalent, such as XCNT, are left
  /// out. On an architecture the wait checker does not model, the block
  /// decides. These are simulator approximations.
  /// ComputeUnitCore::issue_charges() reports these for an instruction that
  /// completes outside the memory pipeline.
  /// @param inst Decoded instruction.
  /// @param arch The architecture @p inst was decoded for.
  /// @returns One entry per increment; empty for an instruction that counts none.
  static MemoryPipeline::WaitCounterTokens issue_counters(const Instruction &inst,
                                                          rocjitsu::IsaFamily arch);

  /// @brief Classify a decoded instruction, taking ownership of it.
  /// @details Register hazards come from InstDefUse at @p wave_size, so a
  /// wave-mask SGPR operand covers one SGPR in Wave32 and a pair in Wave64.
  /// On gfx1250 a VGPR operand is the physical register of the bank
  /// MODE.VGPR_MSB selects for its role:
  ///
  /// @code
  ///   s_set_vgpr_msb 0x50          ; dst bank 1, src2 bank 1
  ///   v_wmma ... v[0:7] ... v[0:7] ; writes v[256:263], reads v[256:263]
  /// @endcode
  ///
  /// With @p vgpr_msb, the banks a caller followed in program order, the same
  /// encoded index in different banks is a different register; an operand
  /// whose bank is unknown, after a MODE write from an SGPR, reads and writes
  /// all four. Without it a VGPR is compared by its encoded index: every
  /// access to a physical VGPR encodes the same index, so a dependency is
  /// never missed, but the same index in different banks aliases.
  /// Selector-encoded special registers (e.g.
  /// `s_mov_b32 exec_lo, ...`) are not visible to InstDefUse. Counters come
  /// from issue_counters().
  /// @param inst Decoded instruction.
  /// @param arch The architecture @p inst was decoded for.
  /// @param pc Byte address the instruction was fetched from.
  /// @param wave_size Lanes in the wave that executes it, 32 or 64.
  /// @param vgpr_msb The VGPR bank of each operand role before the instruction
  ///        executes, in S_SET_VGPR_MSB field order (src0, src1, src2, dst):
  ///        for a wave about to execute it, unpack_vgpr_msb_banks() of
  ///        Wavefront::vgpr_msb_mode(). Null for an architecture without VGPR
  ///        banks, or to compare VGPRs by encoded index.
  /// @returns The timing view, or nullopt for an instruction in no execution block.
  static std::optional<InstructionTiming> classify(std::unique_ptr<const Instruction> inst,
                                                   rocjitsu::IsaFamily arch, uint64_t pc,
                                                   uint8_t wave_size,
                                                   const VgprMsbBanks *vgpr_msb = nullptr);
};

} // namespace rocjitsu::amdgpu
