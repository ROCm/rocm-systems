// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#pragma once

#include "rocjitsu/code/analysis/waitcheck/target.h"
#include "rocjitsu/isa/instruction.h"

#include <bitset>
#include <functional>
#include <map>
#include <unordered_map>

namespace rocjitsu::waitcheck_detail {

/// A representative instruction location used to explain a scheduling hazard.
/// Joins can retain either incoming witness for the same hazard; the chosen
/// location affects diagnostics, not the hazard's completion guarantee.
struct SgprHazardProducer {
  std::string section_name;
  uint64_t section_offset = 0;
  uint64_t file_offset = 0;
  std::string instruction;

  auto operator<=>(const SgprHazardProducer &) const = default;
};

constexpr uint8_t kSgprHazardSalu = 1u << 0u;
constexpr uint8_t kSgprHazardValu = 1u << 1u;

/// Scalar-register scheduling hazards and progress toward clearing them.
/// tracked_pairs/tracked_vcc record scalar sources whose later writes may need
/// a dependency wait; SALU
/// and VALU hazard bits select lanes requiring the corresponding wait.
/// Sparse producer maps retain diagnostic witnesses. Joins union possible hazards
/// and take the minimum guaranteed consecutive DS-NOP progress.
struct SgprHazardState {
  std::bitset<64> tracked_pairs;
  bool tracked_vcc = false;
  std::bitset<128> salu_hazards;
  std::bitset<128> valu_hazards;
  uint8_t vcc_hazard = 0;
  std::unordered_map<uint16_t, SgprHazardProducer> salu_producers;
  std::unordered_map<uint16_t, SgprHazardProducer> valu_producers;
  std::optional<SgprHazardProducer> salu_vcc_producer;
  std::optional<SgprHazardProducer> valu_vcc_producer;
  uint8_t consecutive_ds_nops = 0;

  bool operator==(const SgprHazardState &) const = default;
};

// RDNA3 allows at most five intervening VALUs and one intervening TRANS.
// Keep remaining slots separate by TRANS count so CFG joins cannot combine
// distances from incompatible paths. CDNA5 only uses the first window.
inline constexpr uint8_t kGfx11TransValuDistance = 6;

struct TransResultHazard {
  /// Credit one guaranteed issue. A second intervening TRANS retires
  /// the older result even inside the six-VALU window.
  bool advance(bool trans) {
    if (trans) {
      slots_after_trans = std::exchange(slots, 0);
    }
    if (slots)
      --slots;
    if (slots_after_trans)
      --slots_after_trans;
    return slots || slots_after_trans;
  }
  uint8_t slots = 0;
  uint8_t slots_after_trans = 0;
  bool implies_active_exec = true;
  // While this result is live, EXEC_LO or this SGPR contains an active lane.
  std::optional<uint16_t> nonzero_if_exec_empty;

  bool operator==(const TransResultHazard &) const = default;
};
// Reachability and lane overlap depend on the producer, even when several
// possible writes target the same physical 16-bit VGPR half.
using TransResultHazards = std::map<std::pair<uint16_t, SgprHazardProducer>, TransResultHazard>;

enum class SpacingRule : uint8_t {
  VectorResult,
  ScalarResult,
  ExecResult,
  TransResult,
  ShiftedResult,
  DotResult,
  MfmaResult,
  AccWrite,
  ComparePermlane,
  FpAtomicDenorm,
  M0Write,
  SetVskip,
  SetregVskip,
  SetregMode,
  WideStore,
  TransCoexecution,
  WmmaCoexecution,
};

/// Keep accesses together for wide matrix tuples and unknown GPR indices.
struct SpacingWindow {
  SpacingRule rule;
  uint8_t remaining;
  /// Deficit on paths where the current EXEC is nonempty.
  uint8_t active_remaining;
  bool implies_active_exec;
  SgprHazardProducer producer;
  RegisterSet defs;
  RegisterSet inputs;
  // Different consumers of one producer can have different deadlines.
  uint8_t duration = remaining;
  amdgpu::Operation operation{};
  uint8_t vcc_words = 0;
  bool via_dgemm = false;   // gfx90a DGEMM between a VALU write and a memory read.
  bool named_vcc = false;   // The producer wrote VCC by name, including an implicit mask.
  uint8_t matrix_width = 0; // Encoded D width, unchanged by joining possible indices.
  // For unary true16 TRANS these masks are fixed by the encoding,
  // including when a join adds possible words from other banks.
  uint8_t result_bytes = 0xf;
  uint8_t input_bytes = 0xf;
  bool drained_by_va_vdst() const {
    return rule == SpacingRule::TransCoexecution || rule == SpacingRule::WmmaCoexecution;
  }
  bool operator==(const SpacingWindow &) const = default;
};
using SpacingWindows = std::vector<SpacingWindow>;

/// Collect subregister reads only while a true16 TRANS result is live.
struct HalfReads {
  RegisterSet low;
  RegisterSet high;
  void add(RegisterRef ref, uint8_t bytes) {
    if (bytes & 3)
      low.expand(ref);
    if (bytes & 12)
      high.expand(ref);
  }
  static bool needed(const SpacingWindows &windows, const Instruction &inst);
};

/// Physical operands after indexing and allocation fallback. A factor may
/// alias C, so subtracting the C tuple from all reads does not recover A/B.
struct MatrixInputs {
  RegisterSet factors;
  RegisterSet accumulator;

  template <typename Resolve>
  void collect(const Instruction &inst, IsaFamily arch, Resolve resolve) {
    // Dense MFMA and DOT list A, B, C. In a tied VOP3 DOT2C/DOT4C
    // the decoder lists the destination first, then A and B.
    const bool tied_first = inst.src_operand(0) == inst.dst_operand(0);
    for (int i = 0; i < inst.num_src_operands(); ++i) {
      const bool c = tied_first ? i == 0 : i >= 2;
      if (c && arch == IsaFamily::Cdna5)
        continue;
      resolve(i, c ? accumulator : factors);
    }
  }
};

struct SpacingIssue {
  bool may_issue;
  bool must_issue;
  bool writes_exec;
  bool active_exec;
  // Descriptor bounds on the movable legacy SGPR aliases. Equal for a wave.
  uint32_t min_sgprs = 0;
  uint32_t max_sgprs = 0;
  const MatrixInputs *matrix = nullptr;
  const HalfReads *half_reads = nullptr;
  bool empty_exec = false; // Proven empty, distinct from an unknown mask.
};

struct SpacingViolation {
  SgprHazardProducer producer;
  std::string_view rule;
  RegisterRef reg;
  bool overwrite;
  uint8_t remaining;
  enum class Unit : uint8_t { WaitState, Valu, NonNopValu, ValuWithNonNop };
  Unit unit = Unit::WaitState;
  std::string message() const;
};

/// Shared policy for software-managed dependencies. Register sets are physical
/// words. The caller supplies possible or concrete accesses and issue facts.
struct InstructionHazards : WaitcheckTarget {
  // The caller proves that base points at immutable HSA kernel arguments.
  struct KernargRead {
    uint32_t offset;
    RegisterRef destination;
    // The positive immediate fits in 20 bits.
    uint32_t end() const { return offset + 4u * destination.width; }
    bool operator==(const KernargRead &) const = default;
  };
  static std::optional<KernargRead> cdna3_kernarg_read(const Instruction &inst, RegisterRef base,
                                                       uint32_t num_sgprs);

  static std::string reg_name(RegisterRef ref);
  /// Cheap producer filter. Existing windows must see every intervening issue.
  static bool starts_spacing(const Instruction &inst, IsaFamily arch);
  /// A vector destination wait drains co-execution, not VCMPX/PERMLANE.
  static void drain_va_vdst(SpacingWindows &windows);
  /// Waiting for idle completes pending work but cannot issue a VALU.
  static void drain_idle(SpacingWindows &windows);
  static bool needs_matrix_inputs(const Instruction &inst, IsaFamily arch,
                                  rj_code_target_id_t target);
  /// A vector operation can encounter a stale MODE bit even if VSKIP
  /// suppresses its issue. It then has no further effects.
  static std::optional<SpacingViolation> check_vskip(const SpacingWindows &windows,
                                                     const Instruction &inst);
  static void merge_spacing(SpacingWindows &dst, const SpacingWindows &src);
  static std::optional<SpacingViolation>
  step_spacing(SpacingWindows &windows, const Instruction &inst, const RegisterSet &defs,
               const RegisterSet &uses, IsaFamily arch, rj_code_target_id_t target,
               SpacingIssue issue, uint64_t pc, const std::string *section = nullptr,
               uint64_t file_offset = 0);
  static uint8_t trans_window(IsaFamily arch);
  static bool trans_conflict(IsaFamily arch, uint8_t half, uint8_t read, uint8_t partial_write);
  static void clear_all_sgpr_hazards(SgprHazardState &state);
  static void clear_salu_sgpr_hazards(SgprHazardState &state);

  static void clear_valu_sgpr_hazards(SgprHazardState &state);

  static void clear_valu_vcc_hazard(SgprHazardState &state);

  static bool drains_sa_sdst(uint32_t depctr) { return depctr_field(depctr, 0, 1) == 0; }
  static void apply_sgpr_hazard_wait(SgprHazardState &state, uint32_t depctr);
  [[nodiscard]] static std::optional<RegClass> mask_branch_class(std::string_view mnemonic);
  [[nodiscard]] static bool is_va_vdst_expiring_instruction(const Instruction &inst);
  [[nodiscard]] static bool is_nonflat_vmem_op(std::string_view mnemonic) {
    return mnemonic.starts_with("global_") || mnemonic.starts_with("buffer_") ||
           mnemonic.starts_with("tbuffer_") || mnemonic.starts_with("image_");
  }

  static void apply_sgpr_hazard_memory_cull(SgprHazardState &state, const Instruction &inst);
  [[nodiscard]] static bool apply_sgpr_hazard_ds_nop_cull(SgprHazardState &state,
                                                          std::string_view mnemonic);
  [[nodiscard]] static bool is_scalar_alu(const Instruction &inst);
  static bool has_implicit_registers(const Instruction &inst);
  [[nodiscard]] static bool instruction_has_register_operand(const Instruction &inst);
  [[nodiscard]] static bool is_sgpr_hazard_control_transfer(const Instruction &inst) {
    constexpr uint64_t kControlTransferFlags = INDIRECT_CALL | INDIRECT_BRANCH;
    return (inst.flags() & kControlTransferFlags) != 0;
  }

  [[nodiscard]] static bool instruction_waits_for_valu_sgpr_writes(const Instruction &inst);
  [[nodiscard]] static bool is_vector_alu(const Instruction &inst) {
    const auto mnemonic = inst.mnemonic();
    return mnemonic.starts_with("v_") && !inst.is_memory_op();
  }

  [[nodiscard]] static uint16_t sgpr_pair(RegisterRef ref) {
    return static_cast<uint16_t>((ref.index >> 1u) & 0x3fu);
  }

  static void track_sgpr_uses(SgprHazardState &state, const RegisterSet &uses);
  [[nodiscard]] static bool operand_is_vcc(const Operand *op);
  [[nodiscard]] static bool instruction_uses_vcc_explicit(const Instruction &inst);
  [[nodiscard]] static bool instruction_defines_vcc_explicit(const Instruction &inst);
  [[nodiscard]] static bool has_sgpr_def(const RegisterSet &defs);
  [[nodiscard]] static bool instruction_uses_vcc_implicit(const Instruction &inst);
  [[nodiscard]] static bool instruction_defines_vcc_implicit(const Instruction &inst,
                                                             const RegisterSet &defs);
  [[nodiscard]] static bool instruction_uses_vcc(const Instruction &inst);
  [[nodiscard]] static bool instruction_defines_vcc(const Instruction &inst,
                                                    const RegisterSet &defs) {
    return defs.contains({RegClass::VCC, 0, 1}) || instruction_defines_vcc_explicit(inst) ||
           instruction_defines_vcc_implicit(inst, defs);
  }

  static void set_sgpr_hazard(SgprHazardState &state, RegisterRef ref, bool is_valu,
                              const SgprHazardProducer &producer);
  static void set_vcc_hazard(SgprHazardState &state, bool is_valu,
                             const SgprHazardProducer &producer);
  using SgprReport = std::function<void(const SgprHazardProducer *, RegisterRef, std::string_view)>;
  static void step_sgpr(SgprHazardState &state, const Instruction &inst, const RegisterSet &defs,
                        const RegisterSet &uses, const SgprHazardProducer &producer,
                        const SgprReport &report);
};

} // namespace rocjitsu::waitcheck_detail
