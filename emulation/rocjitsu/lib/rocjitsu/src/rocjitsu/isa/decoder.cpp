// Copyright (c) 2025-2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#include "rocjitsu/isa/decoder.h"
#include "rocjitsu/isa/isa_family.h"

#include "rocjitsu/isa/instruction.h"
#include "rocjitsu/isa/target_registry.h"

#include <algorithm>
#include <format>
#include <vector>

namespace rocjitsu {

DecodeResult invalid_instruction_opcode(uint32_t opcode, const DecodeErrorEmitter &emit_error) {
  return emit_error.emit() << "Invalid instruction opcode: " << std::format("{:X}", opcode);
}

std::unique_ptr<Decoder> Decoder::create(const IsaTargetRegistry &registry,
                                         std::string_view target_id) {
  const IsaTargetDescriptor *target = registry.find(target_id);
  if (target == nullptr) {
    return nullptr;
  }
  const IsaTargetBinding *binding = registry.find_target(target_id);
  if (binding != nullptr && target->variant_decoder_factory != nullptr) {
    return target->variant_decoder_factory(*binding);
  }
  if (target->variant_decoder_factory != nullptr) {
    binding = registry.find_default_target(*target);
    return binding == nullptr ? nullptr : target->variant_decoder_factory(*binding);
  }
  return target->decoder_factory();
}

std::unique_ptr<Decoder> Decoder::create(const IsaTargetRegistry &registry,
                                         rj_code_target_id_t target_id) {
  const IsaTargetDescriptor *target = registry.find(target_id);
  const IsaTargetBinding *binding = registry.find_target(target_id);
  if (target == nullptr || binding == nullptr) {
    return nullptr;
  }
  return target->variant_decoder_factory == nullptr ? target->decoder_factory()
                                                    : target->variant_decoder_factory(*binding);
}

std::unique_ptr<Decoder> Decoder::create(const IsaTargetRegistry &registry,
                                         rocjitsu::IsaFamily arch) {
  const IsaTargetDescriptor *target = registry.find(arch);
  if (target == nullptr) {
    return nullptr;
  }
  if (target->variant_decoder_factory == nullptr) {
    return target->decoder_factory();
  }
  const IsaTargetBinding *binding = registry.find_default_target(*target);
  return binding == nullptr ? nullptr : target->variant_decoder_factory(*binding);
}

Decoder::~Decoder() {
  // Clear direct and temporarily suppressed references to this pool so no
  // later allocation scope can restore a pointer into a destroyed decoder.
  disable_pool();
}

void Decoder::disable_pool() {
  if (pool_) {
    Instruction::invalidate_allocator_pool(pool_.get());
  }
}

DecodeResult Decoder::decode(const rj_code_binary_inst_t *inst, uint64_t src_loc,
                             const DecodeErrorEmitter &emit_error) {
  DecodeResult decoded = decode(inst, emit_error);
  if (decoded.succeeded()) {
    decoded.value()->src_loc_ = src_loc;
  }
  return decoded;
}

DecodeResult Decoder::decode_window(std::span<const rj_code_binary_inst_t> words, uint64_t src_loc,
                                    const DecodeErrorEmitter &emit_error) {
  if (words.empty()) {
    return emit_error.emit() << "empty decode window";
  }
  const std::size_t maximum_words = max_instruction_words();
  if (maximum_words == 0) {
    return emit_error.emit() << "decoder reported a zero-width decode window";
  }

  // Allocate only at the tail; full windows keep the raw-pointer decode path.
  std::vector<rj_code_binary_inst_t> window;
  const bool needs_padding = words.size() < maximum_words;
  const rj_code_binary_inst_t *decode_words = words.data();
  if (needs_padding) {
    window.resize(maximum_words, 0);
    std::ranges::copy(words, window.begin());
    decode_words = window.data();
  }

  DecodeResult result = decode(decode_words, src_loc, emit_error);
  if (result.failed()) {
    return Result::failure();
  }
  Instruction &decoded = *result.value();
  const int decoded_size = decoded.size();
  if (decoded_size <= 0 || decoded_size % sizeof(rj_code_binary_inst_t) != 0 ||
      static_cast<std::size_t>(decoded_size) / sizeof(rj_code_binary_inst_t) > maximum_words) {
    return emit_error.emit() << "decoder exceeded the maximum instruction size";
  }
  if (static_cast<std::size_t>(decoded_size) > words.size_bytes()) {
    return emit_error.emit() << "truncated instruction encoding";
  }

  // External decoders can retain the input pointer. Preserve that contract
  // instead of returning a pointer into the tail buffer.
  if (needs_padding && decoded.raw_encoding_ == window.data()) {
    decoded.raw_encoding_ = words.data();
  }
  return result;
}

void Decoder::activate_pool(AllocFn alloc, DeallocFn dealloc, void *pool) {
  Instruction::alloc_fn_ = alloc;
  Instruction::dealloc_fn_ = dealloc;
  Instruction::alloc_pool_ = pool;
}

void Decoder::mark_nondeterministic_valu_source(Instruction &inst, uint32_t selector) {
  if (!(inst.flags() & VALU)) {
    return;
  }
  for (int index = 0; index < inst.num_src_operands(); ++index) {
    const auto *src = inst.src_operand(index);
    if (src && src->encoding_value() == static_cast<int>(selector) &&
        src->has_register_selector()) {
      inst.flags_ |= NONDETERMINISTIC_VALU_SOURCE;
      return;
    }
  }
}

void Decoder::qualify_matrix_registers(Instruction &inst) {
  // A native matrix can read more words than its listed result. Withdraw
  // the vector shortcut here so custom handlers retain their own declarations.
  amdgpu::RegisterModifiers modifiers;
  inst.amdgpu_register_modifiers(modifiers);
  if (modifiers.matrix_inputs == amdgpu::MatrixInputs::WiderTied) {
    inst.flags_ &= ~DIRECT_REGISTER_ACCESSES;
  }
}

Result Decoder::validate_instruction_operands(const Instruction &inst,
                                              const DecodeErrorEmitter &emit_error) {
  for (int index = 0; index < inst.num_src_operands(); ++index) {
    if (const Operand *operand = inst.src_operand(index)) {
      if (operand->validate_encoding(emit_error).failed()) [[unlikely]] {
        return Result::failure();
      }
    }
  }
  for (int index = 0; index < inst.num_dst_operands(); ++index) {
    if (const Operand *operand = inst.dst_operand(index)) {
      if (operand->validate_encoding(emit_error).failed()) [[unlikely]] {
        return Result::failure();
      }
    }
  }
  return Result::success();
}

} // namespace rocjitsu
