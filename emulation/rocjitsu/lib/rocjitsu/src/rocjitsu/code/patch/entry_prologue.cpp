// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#include "rocjitsu/code/patch/entry_prologue.h"
#include "rocjitsu/code/patch/error_report.h"
#include "rocjitsu/isa/isa_family.h"

#include "rocjitsu/code/analysis/free_registers.h"
#include "rocjitsu/code/builders/instruction_builder.h"
#include "rocjitsu/code/builders/smem_builders.h"
#include "rocjitsu/code/kernel_descriptor_scan.h"
#include "util/diagnostic.h"

#include <algorithm>
#include <array>
#include <limits>
#include <string>
#include <string_view>
#include <tuple>
#include <utility>

namespace rocjitsu {

namespace {
using KD = amdhsa::kernel_descriptor_t;
} // namespace

std::optional<int16_t> plan_dbi_entry_branch(uint64_t stub_offset, std::size_t word_index,
                                             uint64_t target, EntryPrologueErrorCode *error_code) {
  if (error_code != nullptr)
    *error_code = EntryPrologueErrorCode::InvalidPlan;

  constexpr uint64_t kWordBytes = sizeof(uint32_t);
  constexpr uint64_t kMaxSignedTarget = static_cast<uint64_t>(std::numeric_limits<int64_t>::max());
  constexpr uint64_t kMaxSignedBranchPc = kMaxSignedTarget - kWordBytes;
  if (stub_offset % kWordBytes != 0 || target % kWordBytes != 0 ||
      stub_offset > kMaxSignedBranchPc || target > kMaxSignedTarget ||
      word_index > (kMaxSignedBranchPc - stub_offset) / kWordBytes)
    return std::nullopt;

  const uint64_t branch_pc = stub_offset + static_cast<uint64_t>(word_index) * kWordBytes;
  const std::optional<int16_t> immediate = compute_sopp_branch_simm16(branch_pc, target);
  if (error_code != nullptr) {
    *error_code = immediate ? EntryPrologueErrorCode::None
                            : EntryPrologueErrorCode::UnsupportedControlTransferRange;
  }
  return immediate;
}

uint32_t dbi_entry_storage_floor(KernelBlockScope blocks, const KD &desc,
                                 rocjitsu::IsaFamily arch) {
  return std::max(explicit_ordinary_sgpr_bound(blocks, kernel_wavefront_size(arch, desc)),
                  kernel_descriptor_initial_sgpr_count(arch, desc));
}

std::optional<DbiEntryStorage> plan_dbi_entry_storage(KernelBlockScope blocks, const KD &desc,
                                                      rocjitsu::IsaFamily arch,
                                                      uint32_t kernel_sgpr_count,
                                                      const RegisterSet &reserved,
                                                      std::string *error_out) {
  // The floor is an operand scan, so an M0-displaced write can land above it,
  // including on the run chosen here, and clobber it before a probe reads it.
  if (accesses_sgprs_indirectly_via_movrel(blocks)) {
    if (error_out != nullptr) {
      *error_out = "kernel has relative SGPR access (s_movrel*), so no SGPR can be shown free "
                   "for the entry prologue's reserved storage";
    }
    return std::nullopt;
  }

  const uint32_t floor = dbi_entry_storage_floor(blocks, desc, arch);
  const uint32_t bound = ordinary_sgpr_bound(arch, kernel_sgpr_count);
  std::string limit = "below s" + std::to_string(bound);
  if (bound < std::min<uint32_t>(kernel_sgpr_count, REGISTER_SET_ALLOCATABLE_SGPRS)) {
    limit += " (the top " + std::to_string(kCdnaSpecialSgprTailReserve) + " of the kernel's " +
             std::to_string(kernel_sgpr_count) + " SGPRs hold special registers)";
  }

  // find_free_run takes a uint16_t search start. Rejecting a floor at or past
  // the bound here keeps a floor that outgrew the type from narrowing into a low
  // index that looks available.
  if (floor >= bound) {
    if (error_out != nullptr) {
      *error_out = "kernel and its ABI use SGPRs below s" + std::to_string(floor) +
                   ", leaving no room " + limit + " for the " +
                   std::to_string(kDbiEntryStorageRegisters) + " SGPRs the entry prologue reserves";
    }
    return std::nullopt;
  }

  // TODO: split the pairs. One contiguous run is more conservative than needed:
  // the pairs only have to be even and disjoint, and the temp pair only has to
  // be dead at entry.
  const auto base = find_free_run(reserved, RegClass::SGPR, kDbiEntryStorageRegisters,
                                  static_cast<uint16_t>(floor), /*base_alignment=*/2, bound);
  if (!base) {
    if (error_out != nullptr) {
      *error_out = "no free run of " + std::to_string(kDbiEntryStorageRegisters) + " SGPRs from s" +
                   std::to_string(floor) + " " + limit +
                   " for the entry prologue's reserved storage";
    }
    return std::nullopt;
  }

  return DbiEntryStorage{.persistent_base = *base,
                         .entry_temp_base = static_cast<uint16_t>(*base + 2)};
}

std::optional<DbiKernargPreload> plan_dbi_kernarg_preload(const KD &desc, rocjitsu::IsaFamily arch,
                                                          uint32_t original_kernarg_size,
                                                          std::string *error_out) {
  const uint32_t length = kernarg_preload_length(desc);
  if (length == 0)
    return DbiKernargPreload{};
  const auto fail = [error_out](const char *message) -> std::optional<DbiKernargPreload> {
    if (error_out != nullptr)
      *error_out = message;
    return std::nullopt;
  };
  if (arch != rocjitsu::IsaFamily::Cdna5)
    return fail("kernel preloads kernargs but DBI software restoration requires gfx1250's single "
                "hardware entry");
  constexpr uint32_t kProperties = amdhsa::KERNEL_CODE_PROPERTY_ENABLE_SGPR_KERNARG_SEGMENT_PTR |
                                   amdhsa::KERNEL_CODE_PROPERTY_ENABLE_WAVEFRONT_SIZE32;
  if ((desc.kernel_code_properties & ~kProperties) != 0 || !has_kernarg_segment_ptr(desc) ||
      desc.private_segment_fixed_size != 0 ||
      RJ_AMDHSA_BITS_GET(desc.compute_pgm_rsrc2,
                         amdhsa::COMPUTE_PGM_RSRC2_ENABLE_PRIVATE_SEGMENT) ||
      RJ_AMDHSA_BITS_GET(desc.compute_pgm_rsrc2,
                         amdhsa::COMPUTE_PGM_RSRC2_ENABLE_SGPR_WORKGROUP_INFO) ||
      RJ_AMDHSA_BITS_GET(desc.compute_pgm_rsrc2, amdhsa::COMPUTE_PGM_RSRC2_ENABLE_VGPR_WORKITEM_ID))
    return fail(
        "DBI software kernarg preload requires only the conventional kernarg pointer inputs");
  if ((length % 2) != 0 || length > 30)
    return fail("DBI software kernarg preload requires an even window of at most 30 dwords");
  if (kernel_descriptor_user_sgpr_count(arch, desc) != 2 + length)
    return fail("DBI software kernarg preload disagrees with the original user SGPR count");
  const uint32_t offset = kernarg_preload_offset(desc);
  if ((uint64_t{offset} + length) * sizeof(uint32_t) > original_kernarg_size)
    return fail("DBI software kernarg preload exceeds the original argument extent");
  return DbiKernargPreload{.dwords = length,
                           .byte_offset = offset * static_cast<uint32_t>(sizeof(uint32_t))};
}

std::optional<DbiEntryPrologue>
build_dbi_entry_prologue(const KD &desc, rocjitsu::IsaFamily arch, DbiEntryStorage storage,
                         std::string *error_out, std::optional<uint32_t> original_kernarg_size) {
  // The sequence, for storage s[res:res+3] and kernarg pair s[karg:karg+1]:
  //
  //   s_load_dwordx2 s[res  :res+1], s[karg:karg+1], payload_offset
  //   s_load_dwordx2 s[res+2:res+3], s[karg:karg+1], original_ptr_offset
  //   s_waitcnt lgkmcnt(0)
  //   s_mov_b32 s[karg  ], s[res+2]
  //   s_mov_b32 s[karg+1], s[res+3]
  //
  // Both loads go first: the CP delivers a pointer to the rocjitsu wrapper, and
  // the restore overwrites it, after which nothing in the wrapper is reachable.
  // The temp pair exists because the second load cannot name the kernarg pair as
  // both destination and address. The wait has to sit ahead of the restore, not
  // merely ahead of the reads below it, since the restore writes the SBASE both
  // loads are still in flight against.
  //
  // Everything before the emission is a guard on a case that would otherwise
  // miscompile silently. The register-field ones are also enforced by the
  // builders; repeating them here gives the caller register-specific diagnostics.
  const auto fail = [error_out](std::string message) {
    if (error_out != nullptr) {
      *error_out = std::move(message);
    }
    return std::nullopt;
  };

  const std::optional<uint16_t> kernarg_base = kernarg_segment_ptr_sgpr(desc);
  if (!kernarg_base) {
    return fail("kernel does not enable ENABLE_SGPR_KERNARG_SEGMENT_PTR, so the entry "
                "prologue has no pointer to load the DBI payload through");
  }

  // The kernarg pair is the loads' address operand and the storage pairs are
  // their destinations, so the two ride different SMEM fields with different
  // widths. Checked against the field each one actually occupies.
  const std::array<std::tuple<const char *, uint16_t, uint16_t, const char *>, 3> pairs{{
      {"kernarg segment", *kernarg_base, kMaxSmemSbase, "address"},
      {"persistent storage", storage.persistent_base, kMaxSmemSdata, "data"},
      {"entry temp storage", storage.entry_temp_base, kMaxSmemSdata, "data"},
  }};
  for (const auto &[name, base, limit, field] : pairs) {
    if ((base % 2) != 0) {
      return fail(std::string(name) + " pair base s" + std::to_string(base) + " is not even");
    }
    if (base > limit) {
      return fail(std::string(name) + " pair base s" + std::to_string(base) + " exceeds the SMEM " +
                  field + " field");
    }
  }

  // One aligned run is the only shape plan_dbi_entry_storage produces and the
  // only shape the rest of this function is correct for. A hand-built or
  // value-initialized DbiEntryStorage can name the same pair twice, and then the
  // second load silently overwrites the payload pointer with the guest's.
  if (storage.entry_temp_base != storage.persistent_base + 2) {
    return fail("entry storage pairs s[" + std::to_string(storage.persistent_base) + ":" +
                std::to_string(storage.persistent_base + 1) + "] and s[" +
                std::to_string(storage.entry_temp_base) + ":" +
                std::to_string(storage.entry_temp_base + 1) + "] are not one contiguous run");
  }

  // Both loads address through the kernarg pair and the restore writes it, so a
  // run covering it would corrupt the address mid-prologue or lose the payload
  // pointer to the restore.
  const uint32_t run_last = storage.persistent_base + kDbiEntryStorageRegisters - 1u;
  if (run_last >= *kernarg_base && *kernarg_base + 1u >= storage.persistent_base) {
    return fail("entry storage s[" + std::to_string(storage.persistent_base) + ":" +
                std::to_string(run_last) + "] overlaps the kernarg segment pair s[" +
                std::to_string(*kernarg_base) + ":" + std::to_string(*kernarg_base + 1) + "]");
  }

  const uint32_t kernarg_bytes = original_kernarg_size.value_or(desc.kernarg_size);
  if (desc.kernarg_size != 0 && desc.kernarg_size != kernarg_bytes)
    return fail("effective kernarg size disagrees with the kernel descriptor");
  const std::optional<DbiKernargPreload> preload =
      plan_dbi_kernarg_preload(desc, arch, kernarg_bytes, error_out);
  if (!preload)
    return std::nullopt;
  if (preload->dwords != 0 && storage.persistent_base < 2 + preload->dwords)
    return fail("entry storage overlaps the original kernarg preload destination window");
  const std::array<KernargExtensionPayloadLayout, 1> payloads{kDbiEntryPayloadLayout};
  const std::optional<KernargExtensionLayout> layout =
      make_kernarg_extension_layout(kernarg_bytes, payloads);
  if (!layout) {
    return fail("kernarg wrapper layout overflows 32 bits for this kernel's kernarg_size");
  }

  DbiEntryPrologue prologue;
  prologue.original_kernarg_size = kernarg_bytes;
  prologue.payload_byte_offset = layout->payload_offsets.front();
  prologue.original_kernarg_pointer_offset = layout->original_kernarg_pointer_offset;

  // TODO: Accept a DiagnosticEmitter in the prologue APIs and remove this error_out adapter.
  OptionalStringDiagnosticSink record_error(error_out);
  const util::DiagnosticEmitter error(record_error);
  // Delegated failures use the adapter to populate error_out before returning failure.
  const auto offset_max = max_smem_byte_offset(arch, &error);
  if (offset_max.failed()) {
    return std::nullopt;
  }
  for (const uint32_t offset :
       {prologue.payload_byte_offset, prologue.original_kernarg_pointer_offset}) {
    if (offset > offset_max.value()) {
      return fail("kernarg wrapper offset " + std::to_string(offset) +
                  " exceeds the target's SMEM immediate range of " +
                  std::to_string(offset_max.value()));
    }
  }

  const auto emit_load = [&](uint16_t sdst, uint32_t byte_offset) -> util::Result {
    const auto load = build_s_load_dwordx2(sdst, *kernarg_base, byte_offset, arch, &error);
    if (load.failed()) {
      return util::Result::failure();
    }
    prologue.words.push_back(load.value()[0]);
    prologue.words.push_back(load.value()[1]);
    return util::Result::success();
  };

  if (emit_load(storage.persistent_base, prologue.payload_byte_offset).failed()) {
    return std::nullopt;
  }
  if (emit_load(storage.entry_temp_base, prologue.original_kernarg_pointer_offset).failed()) {
    return std::nullopt;
  }

  const auto wait = build_wait_scalar_loads_complete(arch, &error);
  if (wait.failed()) {
    return std::nullopt;
  }
  prologue.words.push_back(wait.value());

  util::FailureOr<uint32_t> restore_lo =
      build_s_mov_b32(*kernarg_base, storage.entry_temp_base, arch, &error);
  if (restore_lo.failed()) {
    return std::nullopt;
  }
  util::FailureOr<uint32_t> restore_hi =
      build_s_mov_b32(static_cast<uint16_t>(*kernarg_base + 1),
                      static_cast<uint16_t>(storage.entry_temp_base + 1), arch, &error);
  if (restore_hi.failed()) {
    return std::nullopt;
  }
  prologue.words.push_back(restore_lo.value());
  prologue.words.push_back(restore_hi.value());
  if (preload->dwords != 0) {
    // The prepared CP supplies only the pointer pair. Read every original
    // preload word through that restored pointer before snapshots or callbacks.
    for (uint32_t index = 0; index < preload->dwords; index += 2)
      if (emit_load(static_cast<uint16_t>(2 + index),
                    preload->byte_offset + index * sizeof(uint32_t))
              .failed())
        return std::nullopt;
    prologue.words.push_back(wait.value());
    prologue.prepared_user_sgpr_count = 2;
  }
  return prologue;
}

std::optional<DbiEntryProloguePlan>
plan_dbi_entry_prologue(KernelBlockScope blocks, const KD &desc, rocjitsu::IsaFamily arch,
                        uint32_t kernel_sgpr_count, const RegisterSet &reserved,
                        std::string *error_out, std::optional<uint32_t> original_kernarg_size) {
  if (!plan_dbi_kernarg_preload(desc, arch, original_kernarg_size.value_or(desc.kernarg_size),
                                error_out))
    return std::nullopt;

  const std::optional<DbiEntryStorage> storage =
      plan_dbi_entry_storage(blocks, desc, arch, kernel_sgpr_count, reserved, error_out);
  if (!storage) {
    return std::nullopt;
  }

  std::optional<DbiEntryPrologue> prologue =
      build_dbi_entry_prologue(desc, arch, *storage, error_out, original_kernarg_size);
  if (!prologue) {
    return std::nullopt;
  }

  return DbiEntryProloguePlan{.storage = *storage, .prologue = std::move(*prologue)};
}

} // namespace rocjitsu
