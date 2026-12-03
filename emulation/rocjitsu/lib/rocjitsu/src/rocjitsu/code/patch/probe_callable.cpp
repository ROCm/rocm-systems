// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#include "rocjitsu/code/patch/probe_callable.h"
#include "rocjitsu/isa/isa_family.h"

#include "rocjitsu/code/amdgpu_code_object.h"
#include "rocjitsu/code/amdgpu_elf.h"
#include "rocjitsu/code/analysis/liveness.h"
#include "rocjitsu/code/file_io.h"
#include "rocjitsu/code/patch/error_report.h"
#include "rocjitsu/code/patch/probe_symbol.h"
#include "rocjitsu/isa/decoder.h"
#include "rocjitsu/isa/instruction.h"
#include "rocjitsu/isa/operand.h"
#include "rocjitsu/isa/target_registry.h"

#include <cstring>
#include <memory>
#include <span>
#include <string>
#include <string_view>

namespace rocjitsu {

namespace {

// Bounds-checked POD read out of the raw image. memcpy (not reinterpret_cast)
// because the image buffer is only byte-aligned and T may be stricter.
//
// TODO: read_pod / read_shdr here duplicate the same helpers in
// probe_symbol.cpp; both want the shared ELF visitor noted there.
template <typename T>
[[nodiscard]] bool read_pod(std::span<const uint8_t> image, uint64_t offset, T *out) {
  if (!detail::fits_in_bounds(offset, sizeof(T), image.size())) {
    return false;
  }
  std::memcpy(out, image.data() + offset, sizeof(T));
  return true;
}

[[nodiscard]] bool read_shdr(std::span<const uint8_t> image, const Elf64_Ehdr &ehdr, uint64_t index,
                             Elf64_Shdr *out) {
  return read_pod(image, ehdr.e_shoff + index * ehdr.e_shentsize, out);
}

// Reject if any relocation in the object applies inside the probe body's value
// range [st_value, st_value + body_size). Relocation r_offset and Elf64_Sym
// st_value share a coordinate space per object type (vaddr for ET_DYN,
// section-relative for ET_REL), so the same range comparison works for both.
//
// We only consult relocation sections whose sh_info names the body's owning
// section, plus dynamic-style sections (sh_info == 0) that apply globally by
// address. A reloc inside the body means the body is not self-contained.
[[nodiscard]] bool body_has_relocation(std::span<const uint8_t> image, const Elf64_Ehdr &ehdr,
                                       const ResolvedProbeSymbol &sym, bool *out_has,
                                       std::string *error_out) {
  *out_has = false;
  const uint64_t body_begin = sym.st_value;
  const uint64_t body_end = sym.st_value + sym.body_size; // caller guarded the sum vs overflow.

  for (uint64_t i = 0; i < ehdr.e_shnum; ++i) {
    Elf64_Shdr shdr;
    if (!read_shdr(image, ehdr, i, &shdr)) {
      report(error_out, "malformed ELF: section header out of range");
      return false;
    }
    const bool is_rela = shdr.sh_type == SHT_RELA;
    const bool is_rel = shdr.sh_type == SHT_REL;
    if (!is_rela && !is_rel) {
      continue;
    }
    if (shdr.sh_info != 0 && shdr.sh_info != sym.section_index) {
      continue;
    }

    const uint64_t entsize = is_rela ? sizeof(Elf64_Rela) : sizeof(Elf64_Rel);
    if (shdr.sh_entsize != 0 && shdr.sh_entsize != entsize) {
      report(error_out, "malformed ELF: unexpected relocation entry size");
      return false;
    }
    if (!detail::fits_in_bounds(shdr.sh_offset, shdr.sh_size, image.size())) {
      report(error_out, "malformed ELF: relocation table extends past end of image");
      return false;
    }
    const uint64_t count = shdr.sh_size / entsize;
    for (uint64_t e = 0; e < count; ++e) {
      uint64_t r_offset = 0;
      if (is_rela) {
        Elf64_Rela rela;
        if (!read_pod(image, shdr.sh_offset + e * entsize, &rela)) {
          report(error_out, "malformed ELF: relocation entry out of range");
          return false;
        }
        r_offset = rela.r_offset;
      } else {
        Elf64_Rel rel;
        if (!read_pod(image, shdr.sh_offset + e * entsize, &rel)) {
          report(error_out, "malformed ELF: relocation entry out of range");
          return false;
        }
        r_offset = rel.r_offset;
      }
      if (r_offset >= body_begin && r_offset < body_end) {
        *out_has = true;
        return true;
      }
    }
  }
  return true;
}

[[nodiscard]] bool is_call(const Instruction &inst) { return (inst.flags() & INDIRECT_CALL) != 0; }
// Quick check for explicit scratch access: FLAT scratch_* and SMEM s_scratch_*.
[[nodiscard]] bool is_scratch_access(const Instruction &inst) {
  return inst.amdgpu_memory_addressing() == amdgpu::MemoryAddressing::Scratch;
}
// RDNA4 image instructions (VIMAGE / VSAMPLE). Their decoders do not name every
// register they access: no address VGPR is reported, vdata is four registers
// whatever dmask selects (so a load can appear to write registers it does not),
// an atomic's data is reported only as written, and a tfe status register is not
// reported. The live-in and clobber analyses would get those registers wrong, so
// admitting these instructions is deferred until the decoder models the fields.
[[nodiscard]] bool is_unmodeled_image_access(rocjitsu::IsaFamily arch, const Instruction &inst) {
  return arch == rocjitsu::IsaFamily::Rdna4 &&
         inst.amdgpu_memory_addressing() == amdgpu::MemoryAddressing::Image;
}

} // namespace

bool may_require_cdna5_valu_spacing(const Instruction &inst) {
  // MATRIX_REGISTER_ACCESSES describes lane semantics, not every matrix family.
  // Scaled WMMA pairs need the same admission boundary despite lacking the flag.
  return (inst.flags() & MATRIX_REGISTER_ACCESSES) != 0 || inst.is_transcendental() ||
         inst.mnemonic().starts_with("v_wmma_") || inst.mnemonic().starts_with("v_swmmac_");
}

bool is_unsupported_cdna5_valu_producer(const Instruction &inst) {
  return may_require_cdna5_valu_spacing(inst) &&
         inst.amdgpu_operation() != amdgpu::Operation::V_WMMA_F32_16X16X32_F16 &&
         inst.amdgpu_operation() != amdgpu::Operation::V_WMMA_F32_16X16X4_F32 &&
         !inst.is_transcendental();
}

bool requires_cdna5_valu_follower(const Instruction &inst) {
  // These gfx1250/1251 permutes need an immediately issuing safe VALU.
  // https://github.com/llvm/llvm-project/commit/0c8e5777423c2e657d7e5c61b2cc812253f9b3ec
  const std::string_view mnemonic = inst.mnemonic();
  return mnemonic == "v_perm_pk16_b4_u4" || mnemonic == "v_perm_pk16_b6_u4" ||
         mnemonic == "v_perm_pk16_b8_u4";
}

RegisterSet arg_registers(const ProbeAbi &abi) {
  RegisterSet regs;
  if (!is_valid_probe_abi(abi) || abi.num_arg_vgprs == 0) {
    return regs;
  }
  // Guarded above rather than left to expand(), which floors a zero width at one
  // and would report v[arg_vgpr_base] for a probe passed no arguments at all.
  regs.expand(RegisterRef{RegClass::VGPR, abi.arg_vgpr_base, abi.num_arg_vgprs});
  return regs;
}

RegisterSet supplied_registers(const ProbeAbi &abi) {
  RegisterSet regs;
  // Report nothing rather than guess: a live-in subtraction that excused a
  // register this ABI never committed to writing would excuse the probe reading
  // it cold.
  if (!is_valid_probe_abi(abi)) {
    return regs;
  }
  regs.expand(probe_link_pair(abi));
  regs |= arg_registers(abi);
  return regs;
}

std::optional<ProbeCallable> build_probe_callable(const AmdGpuCodeObject &probe_obj,
                                                  const ResolvedProbeSymbol &sym,
                                                  rocjitsu::IsaFamily arch, uint8_t num_arg_dwords,
                                                  std::string *error_out) {
  // Screened before the body is read so an unsupported count is reported as
  // such, rather than as whatever the body scan trips over first.
  const std::optional<ProbeAbi> abi =
      derive_probe_abi(ProbeCallingConvention::AmdGpuFuncReturnS30S31, num_arg_dwords);
  if (!abi) {
    report(error_out, ("probe cannot be passed " + std::to_string(num_arg_dwords) +
                       " argument dwords; the limit is " + std::to_string(kMaxProbeArgVgprs))
                          .c_str());
    return std::nullopt;
  }

  const std::span<const uint8_t> image(reinterpret_cast<const uint8_t *>(probe_obj.image_data()),
                                       probe_obj.image_size());

  if (sym.body_size == 0 || sym.body_size % sizeof(uint32_t) != 0) {
    report(error_out, "probe body size is not a positive multiple of 4");
    return std::nullopt;
  }
  // Re-validate the body extent against the image even though the resolver
  // already did since it is taken by value
  if (!detail::fits_in_bounds(sym.body_file_offset, sym.body_size, image.size())) {
    report(error_out, "probe body extends past end of image");
    return std::nullopt;
  }
  // The relocation scan compares against [st_value, st_value + body_size). Guard
  // the sum so a hostile st_value cannot wrap it small and hide an in-body reloc.
  if (sym.st_value > UINT64_MAX - sym.body_size) {
    report(error_out, "probe symbol value would overflow the body range");
    return std::nullopt;
  }

  bool has_reloc = false;
  Elf64_Ehdr ehdr;
  if (!read_pod(image, 0, &ehdr)) {
    report(error_out, "ELF image too small for an ELF header");
    return std::nullopt;
  }
  // The resolver already validated the section header table extent to reach
  // this symbol; re-check defensively so the reloc scan's read_shdr is safe.
  if (ehdr.e_shentsize < sizeof(Elf64_Shdr) ||
      !detail::fits_in_bounds(ehdr.e_shoff, static_cast<uint64_t>(ehdr.e_shnum) * ehdr.e_shentsize,
                              image.size())) {
    report(error_out, "malformed ELF: section header table out of range");
    return std::nullopt;
  }
  if (!body_has_relocation(image, ehdr, sym, &has_reloc, error_out)) {
    return std::nullopt;
  }
  if (has_reloc) {
    report(error_out, "probe body has a relocation and is not self-contained");
    return std::nullopt;
  }

  // Copy the body into an aligned word buffer for the decoder.
  const size_t num_words = sym.body_size / sizeof(uint32_t);
  std::vector<uint32_t> words(num_words);
  std::memcpy(words.data(), image.data() + sym.body_file_offset, sym.body_size);

  const auto &registry = default_isa_target_registry();
  const rj_code_target_id_t target = probe_obj.target_id();
  if (target != ROCJITSU_CODE_TARGET_INVALID) {
    const IsaTargetDescriptor *descriptor = registry.find(target);
    if (descriptor == nullptr || descriptor->family != arch) {
      report(error_out, "probe code-object target does not match the requested architecture");
      return std::nullopt;
    }
  }
  auto decoder = target == ROCJITSU_CODE_TARGET_INVALID ? Decoder::create(arch)
                                                        : Decoder::create(registry, target);
  if (decoder == nullptr) {
    report(error_out, "no decoder for probe architecture");
    return std::nullopt;
  }

  // Keep value metadata after each decoded instruction is destroyed.
  amdgpu::Operation last_operation = amdgpu::Operation::Unknown;
  std::optional<RegisterRef> last_source;
  const std::span<const uint32_t> body(words);
  const std::span<const uint8_t> body_bytes(reinterpret_cast<const uint8_t *>(words.data()),
                                            words.size() * sizeof(uint32_t));
  size_t w = 0;
  while (w < num_words) {
    util::StringDiagnostic decode_error;
    // The window bounds both the decoder's reads and the decoded size by the
    // words left in the body, so an instruction running past the end fails here
    // as truncated.
    DecodeResult decoded =
        decoder->decode_window(body.subspan(w), w * sizeof(uint32_t), decode_error.emitter());
    if (decoded.failed()) {
      const std::string message = "probe body failed to decode at word " + std::to_string(w) +
                                  ": " + decode_error.message();
      report(error_out, message.c_str());
      return std::nullopt;
    }
    std::unique_ptr<Instruction> inst = std::move(decoded).value();
    const size_t inst_words = static_cast<size_t>(inst->size()) / sizeof(uint32_t);
    const std::string_view m = inst->mnemonic();
    // Memory waits do not prove these producers complete before guest restores.
    // Until return-path spacing is analyzed, reject them throughout the body.
    if (inst->is_mfma() ||
        (arch == rocjitsu::IsaFamily::Cdna5 && may_require_cdna5_valu_spacing(*inst))) {
      const std::string message = "probe body contains " + std::string(m) +
                                  " with unproven register completion before restoration";
      report(error_out, message.c_str());
      return std::nullopt;
    }
    const amdgpu::Operation operation = inst->amdgpu_operation();
    if (arch == rocjitsu::IsaFamily::Cdna5 && (operation == amdgpu::Operation::S_SETREG_B32 ||
                                               operation == amdgpu::Operation::S_SETREG_IMM32_B32 ||
                                               operation == amdgpu::Operation::S_SET_VGPR_MSB)) {
      report(error_out, "probe body may change the VGPR bank state required by its call ABI");
      return std::nullopt;
    }
    // SGPR restores also use vector instructions through the spill bridge.
    // Widening EXEC cannot make those instructions execute while VSKIP is set.
    if (may_enable_vskip(*inst, body_bytes, arch, w * sizeof(uint32_t))) {
      report(error_out, "probe body may enable VSKIP and suppress the call envelope's restores");
      return std::nullopt;
    }
    if (is_call(*inst)) {
      report(error_out, "probe body contains a call and is not self-contained");
      return std::nullopt;
    }
    if (is_scratch_access(*inst)) {
      report(error_out, "probe body accesses scratch / private segment");
      return std::nullopt;
    }
    if (is_unmodeled_image_access(arch, *inst)) {
      report(error_out, "probe body has an RDNA4 image instruction, whose registers the decoder "
                        "does not fully model");
      return std::nullopt;
    }
    last_operation = operation;
    const Operand *src0 = inst->src_operand(0);
    last_source = src0 != nullptr ? src0->to_register_ref() : std::nullopt;
    w += inst_words;
  }

  // Must return through the s[30:31] link pair
  if ((last_operation != amdgpu::Operation::S_SETPC_B64 &&
       last_operation != amdgpu::Operation::S_SET_PC_I64) ||
      !last_source || last_source->cls != RegClass::SGPR || last_source->index != 30 ||
      last_source->width != 2) {
    report(error_out, "probe body does not return via s_setpc_b64 s[30:31]");
    return std::nullopt;
  }

  ProbeCallable callable;
  callable.symbol = sym.name;
  callable.arch = arch;
  callable.target = target;
  callable.body_words = std::move(words);
  // The body was just verified to return through s[30:31]; the argument count
  // was screened on entry. Whether the body agrees with that count is
  // analyze_probe_live_ins()'s to decide.
  callable.abi = *abi;
  // output_text_offset stays 0 — assigned by the later layout step.
  return callable;
}

} // namespace rocjitsu
