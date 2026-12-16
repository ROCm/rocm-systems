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
constexpr unsigned vcc = amdgpu::kVccSelectorFirst, m0 = amdgpu::kModernM0Selector,
                   exec = amdgpu::kExecSelectorFirst, scc = 128, lane0 = 129;
constexpr unsigned unknown = 130;
using Path = NamedBarrierPath;

// Only v0's entry value at lane zero can become a known vector value.
// Scalar source and destination selectors have different decoded operand types.
unsigned reg(const Operand *o) {
  if (!o) {
    return unknown;
  }
  if (auto ref = o->to_register_ref()) {
    if (ref->cls == RegClass::SGPR && ref->index <= amdgpu::kScalarSgprSelectorLast) {
      return ref->index;
    }
    if (ref->cls == RegClass::VGPR) {
      return ref->index == 0 ? lane0 : unknown;
    }
    if (ref->cls == RegClass::EXEC && !ref->index) {
      return exec;
    }
    if (ref->cls == RegClass::VCC && !ref->index) {
      return vcc;
    }
  }
  const auto special = o->to_special_reg_class();
  if (special == RegClass::EXEC) {
    return exec;
  }
  if (special == RegClass::VCC) {
    return vcc;
  }
  if (special == RegClass::SCC) {
    return scc;
  }
  if (o->has_register_selector()) {
    unsigned sel = o->encoding_value();
    if (sel == exec || sel == m0 || sel == vcc) {
      return sel;
    }
  }
  return unknown;
}

struct State {
  std::array<Value, unknown> words{};
  struct Pending {
    unsigned dst;
    Value value;
  };
  std::vector<Pending> pending;
  bool kernarg = true;
  Path sync;

  Value read(const Operand *o) const {
    if (!o) {
      return {};
    }
    if (auto c = o->const_value()) {
      return static_cast<uint32_t>(*c);
    }
    auto key = reg(o);
    return key == unknown ? Value{} : words[key];
  }
};

bool transfer(const Instruction &inst, State &s, std::span<const std::byte> args) {
  using enum Op;
  const auto op = inst.amdgpu_operation();
  auto *src = inst.src_operand(0);
  auto *dst = inst.dst_operand(0);
  const auto a = s.read(src), b = s.read(inst.src_operand(1));
  const auto key = reg(dst);
  const auto old_exec = s.words[exec], old_scc = s.words[scc];
  const bool kernarg = s.kernarg;

  if (op == S_WAIT_KMCNT) {
    if (src->encoding_value() == 0) {
      for (const auto &p : s.pending) {
        s.words[p.dst] = p.value;
      }
      s.pending.clear();
    }
    return true;
  }

  for (int i = 0; i < inst.num_dst_operands(); ++i) {
    auto *operand = inst.dst_operand(i);
    unsigned first = reg(operand);
    if (first == unknown) {
      continue;
    }
    unsigned n = first <= amdgpu::kScalarSgprSelectorLast ? (operand->size_bits() + 31) / 32 : 1;
    if (first <= amdgpu::kScalarSgprSelectorLast &&
        first + n > amdgpu::kScalarSgprSelectorLast + 1) {
      return false;
    }
    for (unsigned j = first; j < first + n; ++j) {
      if (std::ranges::find(s.pending, j, &State::Pending::dst) != s.pending.end()) {
        return false;
      }
      s.words[j].reset();
      if (j < 2) {
        s.kernarg = false;
      }
    }
  }
  auto assign = [&](Value result) {
    if (key != unknown) {
      s.words[key] = result;
    }
  };
  Value result;
  switch (op) {
  case S_SETREG_IMM32_B32:
    // HW_REG_WAVE_MODE bit 25 has no effect on these wave identifiers or branches.
    return dst->encoding_value() == 1601 && a == 1;
  case S_BARRIER_SIGNAL:
  case S_BARRIER_INIT:
  case S_BARRIER_JOIN:
  case S_BARRIER_WAIT:
  case S_BARRIER_LEAVE: {
    int id = 0;
    unsigned count = 0;
    if (op != S_BARRIER_LEAVE) {
      if (!a) {
        return false;
      }
      const bool from_m0 = reg(src) == m0;
      id =
          op == S_BARRIER_WAIT ? static_cast<int16_t>(*a) : amdgpu::barrier_operand_id(*a, from_m0);
      if (op == S_BARRIER_INIT || (op == S_BARRIER_SIGNAL && from_m0)) {
        if (!s.words[m0]) {
          return false;
        }
        count = (*s.words[m0] >> 16) & 127;
      }
    }
    if (s.sync.size() == 64) {
      return false;
    }
    s.sync.push_back({op, id, count, inst.src_loc()});
    return true;
  }
  case V_READFIRSTLANE_B32:
    if (inst.size() == 4 && old_exec == UINT32_MAX) {
      assign(a);
    }
    return true;
  case S_MOV_B32:
    assign(a);
    return true;
  case S_CSELECT_B32:
    if (old_scc) {
      assign(*old_scc ? a : b);
    }
    return true;
  case S_AND_SAVEEXEC_B32:
    assign(old_exec);
    s.words[exec] = a && old_exec ? Value(*a & *old_exec) : Value{};
    s.words[scc] = s.words[exec] ? Value(*s.words[exec] != 0) : Value{};
    return true;
  case S_CMP_GT_U32:
    if (a && b) {
      result = *a > *b;
    }
    break;
  case S_CMP_LT_U32:
    if (a && b) {
      result = *a < *b;
    }
    break;
  case S_CMP_EQ_U32:
    if (a && b) {
      result = *a == *b;
    }
    break;
  case S_CMP_LG_U32:
    if (a && b) {
      result = *a != *b;
    }
    break;
  case S_CMP_GT_I32:
    if (a && b) {
      result = int32_t(*a) > int32_t(*b);
    }
    break;
  case S_CMP_LT_I32:
    if (a && b) {
      result = int32_t(*a) < int32_t(*b);
    }
    break;
  case S_ADD_CO_I32:
    if (a && b) {
      assign(*a + *b);
    }
    return true;
  case S_AND_B32:
    if (a && b) {
      result = *a & *b;
    }
    break;
  case S_AND_NOT1_B32:
    if (a && b) {
      result = *a & ~*b;
    }
    break;
  case S_OR_B32:
    if (a == UINT32_MAX || b == UINT32_MAX) {
      result = UINT32_MAX;
    } else if (a && b) {
      result = *a | *b;
    }
    break;
  case S_LSHL_B32:
    if (a && b) {
      result = *a << (*b & 31);
    }
    break;
  case S_LSHR_B32:
    if (a && b) {
      result = *a >> (*b & 31);
    }
    break;
  case S_ASHR_I32:
    if (a && b) {
      result = int32_t(*a) >> (*b & 31);
    }
    break;
  case S_GET_BARRIER_STATE:
    // A wave that reads a named barrier's signal count acquires the signals
    // counted so far in this run, which only the observed-round policy tracks.
    if (!a || amdgpu::barrier_operand_id(*a, reg(src) == m0) > 0) {
      return false;
    }
    [[fallthrough]];
  case S_LOAD_B32:
  case S_LOAD_B64:
  case S_LOAD_B96:
  case S_LOAD_B128:
  case S_SENDMSG_RTN_B64: {
    if (key > amdgpu::kScalarSgprSelectorLast) {
      return false;
    }
    const auto offset = inst.src_operand(1) ? inst.src_operand(1)->const_value() : std::nullopt;
    const bool scalar_arg =
        (op == S_LOAD_B32 || op == S_LOAD_B64 || op == S_LOAD_B96 || op == S_LOAD_B128) &&
        kernarg && reg(src) == 0 && offset && !inst.src_operand(1)->has_register_selector() &&
        *offset % sizeof(uint32_t) == 0 && *offset <= args.size();
    for (int i = 0; i < dst->size_bits() / 32; ++i) {
      Value word;
      if (scalar_arg && (i + 1) * sizeof(uint32_t) <= args.size() - *offset) {
        uint32_t data;
        std::memcpy(&data, args.data() + *offset + i * sizeof(data), sizeof(data));
        word = data;
      }
      s.pending.push_back({key + static_cast<unsigned>(i), word});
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
  s.words[scc] = result ? Value(*result != 0) : Value{};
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
    const auto &inst = *decoded.value();
    const auto width = static_cast<size_t>(inst.size()) / sizeof(uint32_t);
    const auto op = inst.amdgpu_operation();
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
    auto &word = code[i];
    if (!word.instruction && word.next && word.next < code.size() && !code[word.next].instruction) {
      word.next = code[word.next].next;
    }
  }
  return true;
}

std::optional<Path> project(std::span<const Word> code, unsigned wave,
                            std::span<const std::byte> args, unsigned &budget) {
  using enum Op;
  struct Branch {
    size_t word;
    State state;
    std::bitset<kMaxNamedBarrierCodeWords> visited;
  };
  std::vector<Branch> branches(1);
  branches.front().state.words[exec] = UINT32_MAX;
  branches.front().state.words[lane0] = 32 * wave;
  std::optional<Path> answer;
  while (!branches.empty()) {
    auto [pc, state, visited] = std::move(branches.back());
    branches.pop_back();
    while (true) {
      if (pc >= code.size() || !code[pc].next || !budget || visited.test(pc)) {
        return {};
      }
      visited.set(pc);
      --budget;
      const auto &word = code[pc];
      pc = word.next;
      if (!word.instruction) {
        continue;
      }
      const auto &inst = *word.instruction;
      const auto op = inst.amdgpu_operation();
      if (op == S_ENDPGM) {
        if (answer && *answer != state.sync) {
          return {};
        }
        answer = std::move(state.sync);
        break;
      }
      if (auto delta = inst.branch_offset_bytes()) {
        if (*delta % 4) {
          return {};
        }
        const size_t target = static_cast<int64_t>(pc) + *delta / 4;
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
          condition = state.words[scc];
          break;
        case S_CBRANCH_VCCZ:
          nonzero = false;
          [[fallthrough]];
        case S_CBRANCH_VCCNZ:
          condition = state.words[vcc];
          break;
        case S_CBRANCH_EXECZ:
          nonzero = false;
          [[fallthrough]];
        case S_CBRANCH_EXECNZ:
          condition = state.words[exec];
          break;
        default:
          return {};
        }
        if (!condition) {
          if (branches.size() >= 16) {
            return {};
          }
          branches.push_back({target, state, visited});
        } else if (bool(*condition) == nonzero) {
          pc = target;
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
      waves > kMaxNamedBarrierWaves || !allocated || allocated > 16) {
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
  unsigned budget = 32768;
  std::vector<Path> paths;
  paths.reserve(waves);
  for (unsigned w = 0; w < waves; ++w) {
    auto path = project(code, w, kernarg, budget);
    if (!path) {
      return {};
    }
    paths.push_back(std::move(*path));
  }
  return analyze_named_barrier_protocol(paths, allocated);
}
} // namespace rocjitsu
