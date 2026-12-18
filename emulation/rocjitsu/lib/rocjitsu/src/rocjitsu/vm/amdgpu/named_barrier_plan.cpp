// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#include "rocjitsu/isa/arch/amdgpu/shared/instruction_encoding.h"
#include "rocjitsu/isa/arch/amdgpu/shared/scalar_operand_selectors.h"
#include "rocjitsu/isa/decoder.h"
#include "rocjitsu/isa/instruction.h"
#include "rocjitsu/isa/operand.h"
#include "rocjitsu/isa/target_registry.h"
#include "rocjitsu/vm/amdgpu/named_barrier_protocol.h"

#include <algorithm>
#include <array>
#include <bitset>
#include <cstring>
#include <optional>

namespace rocjitsu {
namespace {
using Op = amdgpu::Operation;
using Value = std::optional<uint32_t>;
// Indices of ProjectionState::words. Scalar registers use their selectors.
constexpr unsigned kVcc = amdgpu::kVccSelectorFirst;
constexpr unsigned kM0 = amdgpu::kModernM0Selector;
constexpr unsigned kExec = amdgpu::kExecSelectorFirst;
constexpr unsigned kScc = 128;
/// Lane zero of v0, which holds the workitem ID of the wave's first lane at entry.
constexpr unsigned kV0LaneZero = 129;
/// Any register whose value the analysis does not track.
constexpr unsigned kUntracked = 130;
/// The most barrier instructions one wave's path may contain.
constexpr size_t kMaxPathActions = 64;
/// The most unresolved branches one wave may leave to explore.
constexpr size_t kMaxPendingBranches = 16;
/// Instructions the analysis may visit across all waves of a dispatch.
constexpr unsigned kInstructionBudget = 32768;
/// The S_SETREG_IMM32_B32 destination for HW_REG_WAVE_MODE, offset 25, size 1.
constexpr int kWaveModeBit25 = 1601;
/// Member counts assigned through M0[22:16] are seven bits wide.
constexpr uint32_t kMemberCountMask = 0x7f;
using Path = NamedBarrierPath;

// Only v0's entry value at lane zero can become a known vector value.
// Scalar source and destination selectors have different decoded operand types.
unsigned tracked_register(const Operand *operand) {
  if (!operand) {
    return kUntracked;
  }
  if (const auto ref = operand->to_register_ref()) {
    if (ref->cls == RegClass::SGPR && ref->index <= amdgpu::kScalarSgprSelectorLast) {
      return ref->index;
    }
    if (ref->cls == RegClass::VGPR) {
      return ref->index == 0 ? kV0LaneZero : kUntracked;
    }
    if (ref->cls == RegClass::EXEC && !ref->index) {
      return kExec;
    }
    if (ref->cls == RegClass::VCC && !ref->index) {
      return kVcc;
    }
  }
  const auto special = operand->to_special_reg_class();
  if (special == RegClass::EXEC) {
    return kExec;
  }
  if (special == RegClass::VCC) {
    return kVcc;
  }
  if (special == RegClass::SCC) {
    return kScc;
  }
  if (operand->has_register_selector()) {
    const unsigned selector = operand->encoding_value();
    if (selector == kExec || selector == kM0 || selector == kVcc) {
      return selector;
    }
  }
  return kUntracked;
}

/// What the analysis knows about one wave along one path.
struct ProjectionState {
  /// Known register values, indexed by tracked_register().
  std::array<Value, kUntracked> words{};
  /// A result that S_WAIT_KMCNT 0 makes visible.
  struct PendingWrite {
    unsigned destination;
    Value value;
  };
  std::vector<PendingWrite> pending;
  /// Whether s[0:1] still hold the kernel argument pointer.
  bool kernarg = true;
  /// The barrier instructions executed so far.
  Path sync;
};

Value operand_value(const ProjectionState &state, const Operand *operand) {
  if (!operand) {
    return {};
  }
  if (const auto constant = operand->const_value()) {
    return static_cast<uint32_t>(*constant);
  }
  const unsigned index = tracked_register(operand);
  return index == kUntracked ? Value{} : state.words[index];
}

// Apply one non-branch instruction to the wave's state. Returns false for an
// instruction the analysis does not support.
bool transfer(const Instruction &inst, ProjectionState &state, std::span<const std::byte> args) {
  using enum Op;
  const Op op = inst.amdgpu_operation();
  const Operand *src = inst.src_operand(0);
  const Operand *dst = inst.dst_operand(0);
  const Value src0 = operand_value(state, src);
  const Value src1 = operand_value(state, inst.src_operand(1));
  const unsigned dst_index = tracked_register(dst);
  const Value old_exec = state.words[kExec], old_scc = state.words[kScc];
  const bool kernarg = state.kernarg;

  if (op == S_WAIT_KMCNT) {
    if (src->encoding_value() == 0) {
      for (const ProjectionState::PendingWrite &write : state.pending) {
        state.words[write.destination] = write.value;
      }
      state.pending.clear();
    }
    return true;
  }

  for (int i = 0; i < inst.num_dst_operands(); ++i) {
    const Operand *operand = inst.dst_operand(i);
    const unsigned first = tracked_register(operand);
    if (first == kUntracked) {
      continue;
    }
    const unsigned word_count =
        first <= amdgpu::kScalarSgprSelectorLast ? (operand->size_bits() + 31) / 32 : 1;
    if (first <= amdgpu::kScalarSgprSelectorLast &&
        first + word_count > amdgpu::kScalarSgprSelectorLast + 1) {
      return false;
    }
    for (unsigned index = first; index < first + word_count; ++index) {
      if (std::ranges::find(state.pending, index, &ProjectionState::PendingWrite::destination) !=
          state.pending.end()) {
        return false;
      }
      state.words[index].reset();
      if (index < 2) {
        state.kernarg = false;
      }
    }
  }
  auto assign = [&](Value result) {
    if (dst_index != kUntracked) {
      state.words[dst_index] = result;
    }
  };
  Value result;
  switch (op) {
  case S_SETREG_IMM32_B32:
    // HW_REG_WAVE_MODE bit 25 has no effect on these wave identifiers or branches.
    return dst->encoding_value() == kWaveModeBit25 && src0 == 1;
  case S_BARRIER_SIGNAL:
  case S_BARRIER_INIT:
  case S_BARRIER_JOIN:
  case S_BARRIER_WAIT:
  case S_BARRIER_LEAVE: {
    int id = 0;
    unsigned count = 0;
    if (op != S_BARRIER_LEAVE) {
      if (!src0) {
        return false;
      }
      const bool from_m0 = tracked_register(src) == kM0;
      id = op == S_BARRIER_WAIT ? static_cast<int16_t>(*src0)
                                : amdgpu::barrier_operand_id(*src0, from_m0);
      if (op == S_BARRIER_INIT || (op == S_BARRIER_SIGNAL && from_m0)) {
        if (!state.words[kM0]) {
          return false;
        }
        count = (*state.words[kM0] >> 16) & kMemberCountMask;
      }
    }
    if (state.sync.size() == kMaxPathActions) {
      return false;
    }
    state.sync.push_back({op, id, count, inst.src_loc()});
    return true;
  }
  case V_READFIRSTLANE_B32:
    if (inst.size() == 4 && old_exec == UINT32_MAX) {
      assign(src0);
    }
    return true;
  case S_MOV_B32:
    assign(src0);
    return true;
  case S_CSELECT_B32:
    if (old_scc) {
      assign(*old_scc ? src0 : src1);
    }
    return true;
  case S_AND_SAVEEXEC_B32:
    assign(old_exec);
    state.words[kExec] = src0 && old_exec ? Value(*src0 & *old_exec) : Value{};
    state.words[kScc] = state.words[kExec] ? Value(*state.words[kExec] != 0) : Value{};
    return true;
  case S_CMP_GT_U32:
    if (src0 && src1) {
      result = *src0 > *src1;
    }
    break;
  case S_CMP_LT_U32:
    if (src0 && src1) {
      result = *src0 < *src1;
    }
    break;
  case S_CMP_EQ_U32:
    if (src0 && src1) {
      result = *src0 == *src1;
    }
    break;
  case S_CMP_LG_U32:
    if (src0 && src1) {
      result = *src0 != *src1;
    }
    break;
  case S_CMP_GT_I32:
    if (src0 && src1) {
      result = int32_t(*src0) > int32_t(*src1);
    }
    break;
  case S_CMP_LT_I32:
    if (src0 && src1) {
      result = int32_t(*src0) < int32_t(*src1);
    }
    break;
  case S_ADD_CO_I32:
    if (src0 && src1) {
      assign(*src0 + *src1);
    }
    return true;
  case S_AND_B32:
    if (src0 && src1) {
      result = *src0 & *src1;
    }
    break;
  case S_AND_NOT1_B32:
    if (src0 && src1) {
      result = *src0 & ~*src1;
    }
    break;
  case S_OR_B32:
    if (src0 == UINT32_MAX || src1 == UINT32_MAX) {
      result = UINT32_MAX;
    } else if (src0 && src1) {
      result = *src0 | *src1;
    }
    break;
  case S_LSHL_B32:
    if (src0 && src1) {
      result = *src0 << (*src1 & 31);
    }
    break;
  case S_LSHR_B32:
    if (src0 && src1) {
      result = *src0 >> (*src1 & 31);
    }
    break;
  case S_ASHR_I32:
    if (src0 && src1) {
      result = int32_t(*src0) >> (*src1 & 31);
    }
    break;
  case S_GET_BARRIER_STATE:
    // A wave that reads a named barrier's signal count acquires the signals
    // counted so far in this run, which only the observed-round policy tracks.
    if (!src0 || amdgpu::barrier_operand_id(*src0, tracked_register(src) == kM0) > 0) {
      return false;
    }
    [[fallthrough]];
  case S_LOAD_B32:
  case S_LOAD_B64:
  case S_LOAD_B96:
  case S_LOAD_B128:
  case S_SENDMSG_RTN_B64: {
    if (dst_index > amdgpu::kScalarSgprSelectorLast) {
      return false;
    }
    const Operand *offset_operand = inst.src_operand(1);
    const bool scalar_load =
        op == S_LOAD_B32 || op == S_LOAD_B64 || op == S_LOAD_B96 || op == S_LOAD_B128;
    std::span<const std::byte> arg_bytes;
    if (scalar_load && kernarg && tracked_register(src) == 0 && offset_operand &&
        !offset_operand->has_register_selector()) {
      if (const auto offset = offset_operand->const_value();
          offset && *offset % sizeof(uint32_t) == 0 && *offset <= args.size()) {
        arg_bytes = args.subspan(*offset);
      }
    }
    for (int i = 0; i < dst->size_bits() / 32; ++i) {
      Value word;
      if ((i + 1) * sizeof(uint32_t) <= arg_bytes.size()) {
        uint32_t data;
        std::memcpy(&data, arg_bytes.data() + i * sizeof(data), sizeof(data));
        word = data;
      }
      state.pending.push_back({dst_index + static_cast<unsigned>(i), word});
    }
    return true;
  }
  case V_DUAL_LSHLREV_B32:
  case V_DUAL_MOV_B32:
    // VOPD also writes its Y destination. Both are in dst_operands().
    return inst.amdgpu_secondary_operation() == V_DUAL_BITOP2_B32 ||
           inst.amdgpu_secondary_operation() == V_DUAL_MOV_B32 ||
           inst.amdgpu_secondary_operation() == V_DUAL_LSHLREV_B32;
  case V_CMP_EQ_U32:
  case V_CMPX_EQ_U32:
  case S_BFE_U32:
  case S_GETREG_B32:
  case S_MUL_I32:
  case V_LSHL_OR_B32:
  case S_LSHL_B64:
  case S_MOV_B64:
  case S_ADD_NC_U64:
  case V_AND_OR_B32:
  case V_MOV_B64:
  case V_CNDMASK_B32:
  case V_OR_B32:
  case V_MOV_B32:
  case V_AND_B32:
  case V_LSHLREV_B32:
  case V_ADD_NC_U32:
  case DS_LOAD_B32:
  case DS_STORE_B32:
  case GLOBAL_PREFETCH_B8:
  case GLOBAL_STORE_B32:
  case GLOBAL_STORE_B64:
  case GLOBAL_STORE_B128:
    return true;
  default:
    return false;
  }
  assign(result);
  state.words[kScc] = result ? Value(*result != 0) : Value{};
  return true;
}

// Zero marks a literal or extension word. A neutral instruction keeps its valid
// branch target but advances directly to the next instruction that affects the proof.
struct Word {
  unsigned next = 0;
  std::unique_ptr<Instruction> instruction;
};

bool decode_program(Decoder &decoder, std::span<const uint32_t> words, uint64_t entry,
                    std::span<Word> code) {
  using enum Op;
  const auto lookahead = decoder.max_instruction_words();
  for (size_t i = 0; i < words.size();) {
    auto decoded = decoder.decode_window(words.subspan(i), entry + 4 * i);
    if (decoded.failed()) {
      return false;
    }
    const Instruction &inst = *decoded.value();
    const auto width = static_cast<size_t>(inst.size()) / sizeof(uint32_t);
    const Op op = inst.amdgpu_operation();
    const bool neutral = op == S_NOP || op == S_CLAUSE || op == S_DELAY_ALU || op == V_NOP ||
                         op == S_WAIT_DSCNT || op == S_WAIT_XCNT;
    if (!neutral) {
      code[i].instruction = std::move(decoded.value());
      code[i].next = i + width;
      i += width;
      continue;
    }
    const size_t first = i;
    do {
      code[i].next = i + width;
      i += width;
    } while (words.size() - i >= lookahead &&
             std::ranges::equal(words.subspan(first, lookahead), words.subspan(i, lookahead)));
  }
  for (size_t i = code.size(); i-- > 0;) {
    Word &word = code[i];
    if (!word.instruction && word.next && word.next < code.size() && !code[word.next].instruction) {
      word.next = code[word.next].next;
    }
  }
  return true;
}

// Follow one wave from entry to S_ENDPGM. Returns its barrier instructions,
// which every path through unresolved branches must agree on.
std::optional<Path> project(std::span<const Word> code, unsigned wave,
                            std::span<const std::byte> args, unsigned &budget) {
  using enum Op;
  struct Branch {
    size_t word;
    ProjectionState state;
    std::bitset<kMaxNamedBarrierCodeWords> visited;
  };
  std::vector<Branch> branches(1);
  branches.front().state.words[kExec] = UINT32_MAX;
  branches.front().state.words[kV0LaneZero] = 32 * wave;
  std::optional<Path> answer;
  while (!branches.empty()) {
    auto [position, state, visited] = std::move(branches.back());
    branches.pop_back();
    while (true) {
      if (position >= code.size() || !code[position].next || !budget || visited.test(position)) {
        return {};
      }
      visited.set(position);
      --budget;
      const Word &word = code[position];
      position = word.next;
      if (!word.instruction) {
        continue;
      }
      const Instruction &inst = *word.instruction;
      const Op op = inst.amdgpu_operation();
      if (op == S_ENDPGM) {
        if (answer && *answer != state.sync) {
          return {};
        }
        answer = std::move(state.sync);
        break;
      }
      if (const auto delta = inst.branch_offset_bytes()) {
        if (*delta % 4) {
          return {};
        }
        const size_t target = static_cast<int64_t>(position) + *delta / 4;
        if (target >= code.size() || !code[target].next) {
          return {};
        }
        Value condition;
        bool nonzero = true;
        switch (op) {
        case S_BRANCH:
          condition = 1;
          break;
        case S_CBRANCH_SCC0:
          nonzero = false;
          [[fallthrough]];
        case S_CBRANCH_SCC1:
          condition = state.words[kScc];
          break;
        case S_CBRANCH_VCCZ:
          nonzero = false;
          [[fallthrough]];
        case S_CBRANCH_VCCNZ:
          condition = state.words[kVcc];
          break;
        case S_CBRANCH_EXECZ:
          nonzero = false;
          [[fallthrough]];
        case S_CBRANCH_EXECNZ:
          condition = state.words[kExec];
          break;
        default:
          return {};
        }
        if (!condition) {
          if (branches.size() >= kMaxPendingBranches) {
            return {};
          }
          branches.push_back({target, state, visited});
        } else if ((*condition != 0) == nonzero) {
          position = target;
        }
      } else if (!transfer(inst, state, args)) {
        return {};
      }
    }
  }
  return answer;
}

} // namespace

std::shared_ptr<const NamedBarrierPlan> analyze_named_barriers(std::span<const uint32_t> words,
                                                               uint64_t entry, unsigned waves,
                                                               unsigned allocated,
                                                               std::span<const std::byte> kernarg) {
  if (words.empty() || words.size() > kMaxNamedBarrierCodeWords || waves < 2 ||
      waves > kMaxNamedBarrierWaves || !allocated || allocated > kMaxNamedBarrierId) {
    return {};
  }
  auto decoder = Decoder::create(default_isa_target_registry(), ROCJITSU_CODE_TARGET_GFX1250);
  if (!decoder) {
    return {};
  }
  std::vector<Word> code(words.size());
  if (!decode_program(*decoder, words, entry, code)) {
    return {};
  }
  unsigned budget = kInstructionBudget;
  std::vector<Path> paths;
  paths.reserve(waves);
  for (unsigned wave = 0; wave < waves; ++wave) {
    std::optional<Path> path = project(code, wave, kernarg, budget);
    if (!path) {
      return {};
    }
    paths.push_back(std::move(*path));
  }
  return analyze_named_barrier_protocol(paths, allocated);
}
} // namespace rocjitsu
