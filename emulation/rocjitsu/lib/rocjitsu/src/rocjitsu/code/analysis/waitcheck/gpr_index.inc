// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// GFX9 indexed operands for Analyzer. Included inside its private section.

  // A loop can use one SGPR as an index and a different SGPR to count
  // iterations. Independent value sets lose that relation at the backedge.
  // Enumerate bounded scalar states for these kernels, retaining an upper
  // bound that covers every path to the same indexed move.
  [[nodiscard]] std::unordered_map<const Instruction *, uint8_t>
  indexed_move_bounds(const std::vector<BasicBlock *> &blocks,
                      const std::vector<std::vector<size_t>> &successors,
                      const std::vector<size_t> &roots, rocjitsu::IsaFamily arch) const {
    using amdgpu::Operation;
    const unsigned ordinary_sgprs = minimum_pc_sgprs(arch, current_kernel_);
    const auto scalar = [&](const Operand *op) -> std::optional<uint16_t> {
      if (!op) {
        return std::nullopt;
      }
      const auto reg = register_operand(*op, arch);
      if (reg && reg->cls == RegClass::SGPR && reg->width == 1 &&
          reg->index < ordinary_sgprs) {
        return reg->index;
      }
      return std::nullopt;
    };
    std::map<uint16_t, size_t> tracked;
    bool comparison = false;
    for (const auto *block : blocks) {
      for (const auto &inst : block->instructions()) {
        if (inst.flags() & (INDIRECT_BRANCH | INDIRECT_CALL) ||
            inst.mnemonic().starts_with("s_movrel") || inst.mnemonic() == "s_trap") {
          return {};
        }
        const auto op = inst.amdgpu_operation();
        const bool compare = op == Operation::S_CMPK_EQ_I32 || op == Operation::S_CMPK_LG_I32 ||
                             ((op == Operation::S_CMP_EQ_U32 || op == Operation::S_CMP_LG_U32) &&
                              inst.src_operand(1)->const_value().has_value());
        comparison |= compare;
        if (op == Operation::S_SET_GPR_IDX_ON || compare) {
          if (const auto reg = scalar(inst.src_operand(0))) {
            tracked.try_emplace(*reg, tracked.size());
          }
        }
      }
    }
    if (!comparison || tracked.empty() || tracked.size() > 32) {
      return {};
    }

    // Cache only instructions that affect the relevant scalar values, their
    // readiness, a branch condition, or the current indexed move.
    struct Step {
      const Instruction *inst;
      uint32_t writes;
      bool writes_scc;
      bool drain;
      bool clears_index;
    };
    std::vector<std::vector<Step>> steps(blocks.size());
    std::vector<uint32_t> live(blocks.size()), killed(blocks.size());
    for (size_t i = 0; i < blocks.size(); ++i) {
      bool indexed = false;
      for (const auto &inst : blocks[i]->instructions()) {
        const InstDefUse du(inst, wavefront_size_);
        uint32_t writes = 0;
        for (const auto &[reg, slot] : tracked) {
          if (du.defs.contains({RegClass::SGPR, reg, 1})) {
            writes |= 1u << slot;
          }
        }
        const auto op = inst.amdgpu_operation();
        const bool on = op == Operation::S_SET_GPR_IDX_ON;
        const bool clear = du.defs.contains({RegClass::M0, 0, 1}) ||
                           op == Operation::S_SET_GPR_IDX_IDX ||
                           op == Operation::S_SET_GPR_IDX_OFF ||
                           inst.mnemonic().starts_with("s_setreg");
        indexed = on || (indexed && !clear);
        const bool writes_scc = du.defs.contains({RegClass::SCC, 0, 1});
        const bool drain =
            op == Operation::S_WAITCNT && ((inst.src_operand(0)->encoding_value() >> 8) & 15u) == 0;
        if (writes || writes_scc || drain || on || clear ||
            (indexed && op == Operation::V_MOV_B32)) {
          steps[i].push_back({&inst, writes, writes_scc, drain, clear});
          for (int j = 0; j < inst.num_src_operands(); ++j) {
            if (const auto reg = scalar(inst.src_operand(j))) {
              if (const auto found = tracked.find(*reg); found != tracked.end()) {
                live[i] |= (1u << found->second) & ~killed[i];
              }
            }
          }
          killed[i] |= writes;
        }
      }
    }

    // Forget dead counters before entering an unrelated loop.
    for (bool changed = true; changed;) {
      changed = false;
      for (size_t i = blocks.size(); i-- > 0;) {
        for (size_t next : successors[i]) {
          const auto incoming = live[next] & ~killed[i];
          changed |= (incoming & ~live[i]) != 0;
          live[i] |= incoming;
        }
      }
    }

    // Nonnegative entries are exact unsigned 32-bit values. Even a literal
    // overwrite cannot establish a fact while a scalar memory write is pending.
    constexpr int64_t unknown = -1;
    constexpr int64_t pending = -2;
    using Values = std::vector<int64_t>;
    using Node = std::pair<size_t, Values>;
    std::deque<Node> work;
    for (const auto root : roots) {
      work.emplace_back(root, Values(tracked.size(), unknown));
    }
    std::vector<unsigned> visits(blocks.size());
    std::set<Node> seen;
    std::unordered_map<const Instruction *, uint8_t> limits;
    size_t budget = 1'000'000;
    while (!work.empty()) {
      auto [i, values] = std::move(work.front());
      work.pop_front();
      // Widen large state sets locally so an unbounded loop does not hide
      // facts established afresh after its exit. Preserve outstanding writes.
      for (size_t j = 0; j < values.size(); ++j) {
        if ((!(live[i] & (1u << j)) || visits[i] >= 64) && values[j] >= 0) {
          values[j] = unknown;
        }
      }
      if (!seen.emplace(i, values).second) {
        continue;
      }
      if (seen.size() > 8192 || steps[i].size() > budget) {
        return {};
      }
      ++visits[i];
      budget -= steps[i].size();
      std::optional<bool> condition;
      std::optional<uint8_t> limit;
      const auto read = [&](const Operand *op) -> std::optional<uint32_t> {
        if (const auto literal = op->const_value()) {
          return static_cast<uint32_t>(*literal);
        }
        const auto reg = scalar(op);
        const auto it = reg ? tracked.find(*reg) : tracked.end();
        if (it != tracked.end() && values[it->second] >= 0) {
          return static_cast<uint32_t>(values[it->second]);
        }
        return std::nullopt;
      };
      for (const auto &step : steps[i]) {
        const Instruction &inst = *step.inst;
        const auto op = inst.amdgpu_operation();
        if (step.drain) {
          std::replace(values.begin(), values.end(), pending, unknown);
        }
        if (step.clears_index) {
          limit.reset();
        }
        if (op == Operation::S_SET_GPR_IDX_ON) {
          limit = static_cast<uint8_t>(read(inst.src_operand(0)).value_or(255));
        } else if (limit && op == Operation::V_MOV_B32) {
          auto &bound = limits[&inst];
          bound = std::max(bound, *limit);
        }
        if (step.writes_scc) {
          condition.reset();
        }
        const auto imm16 = [&](int operand) {
          return static_cast<uint32_t>(
              static_cast<int16_t>(inst.src_operand(operand)->encoding_value()));
        };
        if (op == Operation::S_CMPK_EQ_I32 || op == Operation::S_CMPK_LG_I32) {
          if (const auto lhs = read(inst.src_operand(0))) {
            condition = (*lhs == imm16(1)) == (op == Operation::S_CMPK_EQ_I32);
          }
        }
        if (op == Operation::S_CMP_EQ_U32 || op == Operation::S_CMP_LG_U32) {
          const auto lhs = read(inst.src_operand(0));
          const auto rhs = read(inst.src_operand(1));
          if (lhs && rhs) {
            condition = (*lhs == *rhs) == (op == Operation::S_CMP_EQ_U32);
          }
        }
        if (!step.writes) {
          continue;
        }
        std::optional<uint32_t> value;
        if (op == Operation::S_MOV_B32) {
          value = read(inst.src_operand(0));
        } else if (op == Operation::S_MOVK_I32) {
          value = imm16(0);
        } else if (op == Operation::S_ADD_I32 || op == Operation::S_ADDK_I32) {
          const auto lhs = read(inst.src_operand(0));
          const auto rhs =
              op == Operation::S_ADDK_I32 ? std::optional{imm16(1)} : read(inst.src_operand(1));
          if (lhs && rhs) {
            value = *lhs + *rhs;
          }
        } else if (op == Operation::S_LSHL_B32) {
          const auto lhs = read(inst.src_operand(0));
          const auto rhs = read(inst.src_operand(1));
          if (lhs && rhs) {
            value = *lhs << (*rhs & 31u);
          }
        }
        for (auto w = step.writes; w; w &= w - 1u) {
          auto &dst = values[std::countr_zero(w)];
          if (inst.flags() & SMEM) {
            dst = pending;
          } else if (dst != pending) {
            dst = value ? static_cast<int64_t>(*value) : unknown;
          }
        }
      }
      const auto *term = blocks[i]->terminator();
      for (const size_t next : successors[i]) {
        if (term && condition && successors[i].size() == 2 &&
            (term->amdgpu_operation() == Operation::S_CBRANCH_SCC0 ||
             term->amdgpu_operation() == Operation::S_CBRANCH_SCC1)) {
          const bool taken = *condition == (term->amdgpu_operation() == Operation::S_CBRANCH_SCC1);
          const auto fallthrough = [&](size_t target) {
            return blocks[target]->start_offset() == term->src_loc() + term->size();
          };
          if (fallthrough(successors[i].front()) != fallthrough(successors[i].back()) &&
              taken == fallthrough(next)) {
            continue;
          }
        }
        work.emplace_back(next, values);
      }
    }
    return limits;
  }

  // Indexing uses the low eight bits of M0 for an offset and bits 15:12 to
  // select the VALU operands. The enable resides in MODE, independent of M0.
  static void update_gpr_index(PendingState &state, const Instruction &inst, const InstDefUse &du,
                               rocjitsu::IsaFamily arch) {
    auto &index = state.gpr_index;
    const auto source = [&]() -> std::optional<uint32_t> {
      const Operand *op = inst.src_operand(0);
      if (const auto value = op->const_value()) {
        return static_cast<uint32_t>(*value);
      }
      const auto reg = register_operand(*op, arch);
      if (reg && reg->cls == RegClass::SGPR) {
        const auto known = state.sgpr_offsets.find(reg->index);
        if (known != state.sgpr_offsets.end() && known->second.count == 1) {
          return known->second.literals.front();
        }
      }
      return std::nullopt;
    };
    using amdgpu::Operation;
    switch (inst.amdgpu_operation()) {
    case Operation::S_SET_GPR_IDX_ON:
      index.enabled = true;
      index.roles = inst.src_operand(1)->encoding_value() & 15u;
      [[fallthrough]];
    case Operation::S_SET_GPR_IDX_IDX:
      if (const auto value = source()) {
        index.offset = static_cast<uint8_t>(*value);
      } else {
        index.offset.reset();
      }
      return;
    case Operation::S_SET_GPR_IDX_MODE:
      index.roles = inst.src_operand(0)->encoding_value() & 15u;
      return;
    case Operation::S_SET_GPR_IDX_OFF:
      index.enabled = false;
      return;
    case Operation::S_SETREG_B32:
    case Operation::S_SETREG_IMM32_B32: {
      constexpr unsigned enable_bit = 27;
      const auto hwreg = static_cast<uint16_t>(inst.dst_operand(0)->encoding_value());
      if (amdgpu::hwreg_slice_overlaps_mode_bit(hwreg, enable_bit)) {
        if (const auto value = source()) {
          const auto slice = amdgpu::decode_hwreg_slice(hwreg);
          index.enabled = (*value >> (enable_bit - slice.begin)) & 1u;
        } else {
          index.enabled.reset();
        }
      }
      return;
    }
    default:
      if (du.defs.contains({RegClass::M0, 0, 1})) {
        if (state.m0.count == 1) {
          const uint32_t m0 = state.m0.literals.front();
          index.roles = (m0 >> 12) & 15u;
          index.offset = static_cast<uint8_t>(m0);
        } else {
          index.roles.reset();
          index.offset.reset();
        }
      }
    }
  }

  // An indexed dependency can block relaxation, but a possible register
  // overlap alone cannot establish a witnessed exact threshold.
  [[nodiscard]] static bool uncertain_indexed_access(const Instruction &inst, RegisterRef reg,
                                                     WaitcheckAccessKind access,
                                                     const GprIndexState &index) {
    if (index.enabled == false || !(inst.flags() & VALU) || reg.cls != RegClass::VGPR ||
        (index.enabled.has_value() && index.roles && index.offset)) {
      return false;
    }
    const bool reads = access == WaitcheckAccessKind::Use;
    const int count = reads ? inst.num_src_operands() : inst.num_dst_operands();
    for (int i = 0; i < count; ++i) {
      const Operand *op = reads ? inst.src_operand(i) : inst.dst_operand(i);
      if (!op || (reads && !inst.tracks_explicit_source(i))) {
        continue;
      }
      // A tied input may use the destination role. Inline constants and
      // SGPRs never acquire a VGPR index.
      const auto ref = op->to_register_ref();
      const auto role = amdgpu::vgpr_msb_role_index(op->vgpr_msb_role());
      if (ref && ref->cls == RegClass::VGPR && ref->index < amdgpu::ACC_VGPR_OFFSET && role &&
          (index.roles.value_or(15u) & (1u << *role))) {
        return true;
      }
    }
    return false;
  }

  [[nodiscard]] bool add_indexed_access(InstDefUse &du, const Instruction &inst, RegisterRef reg,
                                        const Operand &op, const GprIndexState &index, bool writes,
                                        rocjitsu::IsaFamily arch) const {
    if (index.enabled == false || !(inst.flags() & VALU) || reg.cls != RegClass::VGPR ||
        reg.index >= amdgpu::ACC_VGPR_OFFSET) {
      return false;
    }
    const auto role = amdgpu::vgpr_msb_role_index(op.vgpr_msb_role());
    if (!role || (index.roles && !(*index.roles & (1u << *role)))) {
      return false;
    }
    du.uses.expand({RegClass::M0, 0, 1});
    constexpr unsigned ordinary = amdgpu::ACC_VGPR_OFFSET;
    const unsigned limit = current_kernel_ && current_kernel_->max_vgprs
                               ? std::min<unsigned>(current_kernel_->max_vgprs, ordinary)
                               : ordinary;
    const auto add = [&](unsigned offset) {
      const unsigned base = reg.index + offset;
      if (writes) {
        if (base < limit) {
          du.defs.expand({RegClass::VGPR, static_cast<uint16_t>(base),
                          static_cast<uint8_t>(std::min<unsigned>(reg.width, limit - base))});
          du.has_exec_masked_vector_def = true;
        }
      } else if (base >= limit) {
        du.uses.expand({RegClass::VGPR, 0, 1});
      } else {
        add_source_use(du.uses, {RegClass::VGPR, static_cast<uint16_t>(base), reg.width}, op, inst,
                       {}, arch);
      }
    };
    if (!index.offset) {
      // Keep all possible in-range aliases and the simulator's v0 fallback.
      // Larger offsets add no more aliases.
      const auto proven = index_limits_.find(&inst);
      const unsigned bound = proven == index_limits_.end() ? 255u : proven->second;
      const unsigned last = std::min(bound, reg.index <= limit ? limit - reg.index : 0u);
      for (unsigned offset = 0; offset <= last; ++offset) {
        add(offset);
      }
    } else {
      if (!index.enabled.has_value() || !index.roles) {
        add(0);
      }
      add(*index.offset);
    }
    return true;
  }
