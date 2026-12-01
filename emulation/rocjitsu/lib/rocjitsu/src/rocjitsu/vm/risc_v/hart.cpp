// Copyright (c) 2025-2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#include "rocjitsu/vm/risc_v/hart.h"
#include "rocjitsu/isa/arch/risc_v/decoder.h"
#include "rocjitsu/isa/arch/risc_v/isa.h"
#include "rocjitsu/isa/instruction.h"

#include <cassert>

namespace rocjitsu {
namespace risc_v {

Hart::Hart(std::string name, const simdojo::ClockDomain &domain)
    : simdojo::Clocked<simdojo::Component>(std::move(name), domain) {
  state_.memory = &memory_;
}

bool Hart::advance(simdojo::Tick /*now*/) {
  if (state_.halted) {
    return false;
  }

  ++state_.cycle;
  uint32_t word = memory_.fetch32(state_.pc);
  auto inst = Decoder::decode(word);
  if (!inst) {
    state_.halted = true;
    return false;
  }

  state_.next_pc = state_.pc + static_cast<uint64_t>(inst->size());

  assert(inst->execute && "instruction execution backend is not linked");
  inst->execute(*inst, &state_);

  state_.pc = state_.next_pc;
  return !state_.halted;
}

void Hart::shutdown() {}

} // namespace risc_v
} // namespace rocjitsu
