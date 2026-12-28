// Copyright (c) 2025-2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

/// @file decoder.h
/// @brief Instruction decoder with optional pool-backed allocation.

#ifndef ROCJITSU_ISA_DECODER_H_
#define ROCJITSU_ISA_DECODER_H_

#include "rocjitsu/base/api.h"
#include "rocjitsu/code/rj_code.h"
#include "rocjitsu/isa/decode_result.h"
#include "rocjitsu/isa/execution_backend.h"
#include "rocjitsu/isa/isa_family.h"
#include "rocjitsu/isa/isa_traits.h"
#include "util/arena_alloc.h"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <string_view>

namespace rocjitsu {

class Instruction;
class IsaTargetRegistry;
struct IsaExecutionBackend;

/// @brief Instruction decoder with optional pool allocator.
///
/// By default, decoded instructions are heap-allocated.  Call
/// ``enable_pool()`` to route Instruction::operator new/delete through
/// the decoder's O(1) free-list pool.  Only enable the pool when all
/// decoded instructions will be deleted on the bound thread with this pool
/// active, before the decoder is destroyed. CU execution uses heap storage
/// because decoded instructions can survive issue quanta and move between workers.
class Decoder {
public:
  using Pool = util::ArenaAlloc<512, 128>;

  virtual ~Decoder();

  /// @brief Decode a binary instruction.
  /// @param[in] inst Pointer to the binary instruction encoding.
  /// @param[in] emit_error Diagnostic destination for rejected encodings.
  /// @returns A decoded instruction (pool or heap allocated), or failure.
  virtual DecodeResult decode(const rj_code_binary_inst_t *inst,
                              const DecodeErrorEmitter &emit_error) = 0;

  /// @brief Decode silently, for expected speculative rejection.
  DecodeResult decode(const rj_code_binary_inst_t *inst) {
    return decode(inst, DecodeErrorEmitter{});
  }

  /// @brief Maximum encoded instruction width and decode lookahead, in 32-bit words.
  /// @returns A nonzero bound covering both every raw-pointer read and the size of every
  /// successfully decoded instruction.
  virtual std::size_t max_instruction_words() const = 0;

  /// @brief Decode a binary instruction and record its source text offset.
  ///
  /// @details The generated ISA decoders construct instructions from raw
  /// encoding words. This overload keeps source-location assignment in the
  /// decoder API, which is the boundary where callers know both the encoding and
  /// its location in a larger text stream.
  /// @param[in] inst Pointer to the binary instruction encoding.
  /// @param[in] src_loc Source byte offset in the decoded text stream.
  /// @param[in] emit_error Diagnostic destination for rejected encodings.
  /// @returns A decoded instruction (pool or heap allocated), or failure.
  DecodeResult decode(const rj_code_binary_inst_t *inst, uint64_t src_loc,
                      const DecodeErrorEmitter &emit_error = {});

  /// @brief Decode from a bounded instruction stream and record its source offset.
  ///
  /// @details Uses the original stream when it contains the decoder's maximum
  /// lookahead. At the tail, pads a temporary window with zeros and rejects any
  /// instruction whose encoded size exceeds the remaining input or the declared
  /// bound. Input-backed raw encodings retain the original stream's lifetime;
  /// callers must keep that stream alive while using the decoded instruction.
  /// @returns A decoded instruction, or failure with an optional diagnostic.
  DecodeResult decode_window(std::span<const rj_code_binary_inst_t> words, uint64_t src_loc = 0,
                             const DecodeErrorEmitter &emit_error = {});

  /// @brief Create a decoder for the given architecture.
  static std::unique_ptr<Decoder> create(rocjitsu::IsaFamily arch);

  /// @brief Create a decoder from an explicitly scoped registry and open ID.
  static std::unique_ptr<Decoder> create(const IsaTargetRegistry &registry,
                                         std::string_view target_id);

  /// @brief Create a decoder from a built-in architecture in a scoped registry.
  static std::unique_ptr<Decoder> create(const IsaTargetRegistry &registry,
                                         rocjitsu::IsaFamily arch);

  /// @brief Create a decoder for a concrete public GPU target.
  static std::unique_ptr<Decoder> create(const IsaTargetRegistry &registry,
                                         rj_code_target_id_t target);

  /// @brief Enable pool allocation for decoded instructions.
  ///
  /// @details Allocate the pool on first use and retain it across disable/enable
  /// cycles. Production decoders use heap storage and never enable pooling.
  /// Instruction::operator new/delete route through the active pool for O(1)
  /// alloc/free. Pooled instructions must be deleted on the bound thread while
  /// this pool is active, before the decoder is destroyed.
  void enable_pool() {
    if (!pool_) {
      pool_ = std::make_unique<Pool>();
    }
    activate_pool([](void *p, size_t s) -> void * { return static_cast<Pool *>(p)->allocate(s); },
                  [](void *p, void *ptr) { static_cast<Pool *>(p)->deallocate(ptr); }, pool_.get());
  }

  /// @brief Disable this pool's allocator hooks without releasing its storage.
  /// @details Re-enable this pool before deleting any outstanding pooled
  /// instructions. Later enable_pool() calls reuse the retained pool.
  void disable_pool();

protected:
  using AllocFn = void *(*)(void *, size_t);
  using DeallocFn = void (*)(void *, void *);

  static void activate_pool(AllocFn alloc, DeallocFn dealloc, void *pool);
  static void mark_nondeterministic_valu_source(Instruction &inst, uint32_t selector);
  static void qualify_matrix_registers(Instruction &inst);
  static void identify_wait_checks(Instruction &inst);
  static Result validate_instruction_operands(const Instruction &inst,
                                              const DecodeErrorEmitter &emit_error);

private:
  friend class DecoderPoolTestAccess;

  std::unique_ptr<Pool> pool_;
};

/// @brief ISA-parameterized decoder.
/// @tparam Family Set only by a built-in target provider supplying the matching
/// full execution backend. A custom backend may resolve register inputs differently.
template <typename Isa, IsaFamily Family = IsaFamily::Invalid>
class IsaDecoder final : public Decoder {
public:
  using Decoder::decode;

  explicit IsaDecoder(const IsaExecutionBackend *execution_backend = nullptr,
                      uint64_t isa_features = 0)
      : execution_backend_(execution_backend), isa_features_(isa_features) {}

  DecodeResult decode(const rj_code_binary_inst_t *inst,
                      const DecodeErrorEmitter &emit_error) override {
    ScopedIsaExecutionBackend scope(execution_backend_);
    DecodeResult result = Isa::Decoder::decode(inst, emit_error);
    if (result.failed()) [[unlikely]] {
      return Result::failure();
    }
    const uint64_t missing_features = result.value()->required_isa_features() & ~isa_features_;
    if (missing_features != 0) [[unlikely]] {
      return emit_error.emit() << "instruction requires unavailable target ISA features (mask "
                               << missing_features << ")";
    }
    if (validate_instruction_operands(*result.value(), emit_error).failed()) [[unlikely]] {
      return Result::failure();
    }
    if constexpr (requires { Isa::NONDETERMINISTIC_VALU_SELECTOR; }) {
      mark_nondeterministic_valu_source(*result.value(), Isa::NONDETERMINISTIC_VALU_SELECTOR);
    }
    // Mark only validated decodes. A custom subclass of a generated
    // instruction can expose a different set of explicit operands.
    if constexpr (Family != IsaFamily::Invalid) {
      static_assert(std::same_as<Isa, typename IsaTrait<Family>::type>);
      if (execution_backend_ && execution_backend_->operand_backend) {
        auto &decoded = *result.value();
        decoded.builtin_operand_family_ = static_cast<uint8_t>(Family);
        constexpr auto direct_matrix = DIRECT_REGISTER_ACCESSES | MATRIX_REGISTER_ACCESSES;
        if ((decoded.flags() & (direct_matrix | EXPLICIT_REGISTER_ACCESSES)) == direct_matrix) {
          qualify_matrix_registers(decoded);
        }
        if (decoded.flags() & (SALU | VALU | WAITCNT)) {
          identify_wait_checks(decoded);
        }
      }
    }
    return result;
  }

  std::size_t max_instruction_words() const override { return Isa::Decoder::kMaxInstructionWords; }

private:
  const IsaExecutionBackend *execution_backend_;
  const uint64_t isa_features_;
};

} // namespace rocjitsu

#endif // ROCJITSU_ISA_DECODER_H_
