// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#pragma once

#include "rocjitsu/code/amdgpu_code_object.h"
#include "rocjitsu/code/amdgpu_elf.h"
#include "rocjitsu/code/patch/code_object_patcher.h"
#include "rocjitsu/isa/isa_family.h"

#include <array>
#include <cassert>
#include <cstring>
#include <initializer_list>
#include <string>
#include <string_view>
#include <vector>

namespace rocjitsu::test {

struct MetadataKernel {
  std::string_view name;
  uint32_t kernarg_bytes;
  uint32_t sgprs;
  uint32_t vgprs;
  uint32_t private_bytes = 4096;
  std::string_view descriptor_symbol{};
};

inline void append_metadata_text(std::vector<uint8_t> &bytes, std::string_view text) {
  assert(text.size() < 32);
  bytes.push_back(static_cast<uint8_t>(0xa0 | text.size()));
  bytes.insert(bytes.end(), text.begin(), text.end());
}

inline void append_metadata_integer(std::vector<uint8_t> &bytes, uint32_t value, bool narrow) {
  if (narrow && value < 128) {
    bytes.push_back(static_cast<uint8_t>(value));
    return;
  }
  bytes.push_back(0xce);
  for (unsigned shift : {24u, 16u, 8u, 0u}) {
    bytes.push_back(static_cast<uint8_t>(value >> shift));
  }
}

inline std::vector<uint8_t> resource_metadata_payload(std::initializer_list<MetadataKernel> kernels,
                                                      bool narrow = false) {
  assert(kernels.size() < 16);
  std::vector<uint8_t> bytes{0x83};
  append_metadata_text(bytes, "amdhsa.version");
  bytes.insert(bytes.end(), {0x92, 1, 2});
  append_metadata_text(bytes, "amdhsa.kernels");
  bytes.push_back(static_cast<uint8_t>(0x90 | kernels.size()));
  for (const MetadataKernel &kernel : kernels) {
    bytes.push_back(0x86);
    append_metadata_text(bytes, ".name");
    append_metadata_text(bytes, kernel.name);
    append_metadata_text(bytes, ".symbol");
    if (kernel.descriptor_symbol.empty()) {
      append_metadata_text(bytes, std::string(kernel.name) + ".kd");
    } else {
      append_metadata_text(bytes, kernel.descriptor_symbol);
    }
    append_metadata_text(bytes, ".kernarg_segment_size");
    append_metadata_integer(bytes, kernel.kernarg_bytes, narrow);
    append_metadata_text(bytes, ".sgpr_count");
    append_metadata_integer(bytes, kernel.sgprs, narrow);
    append_metadata_text(bytes, ".vgpr_count");
    append_metadata_integer(bytes, kernel.vgprs, narrow);
    // Keep a nonzero scratch baseline to check that unrelated kernarg/GPR edits
    // preserve the existing private-segment metadata.
    append_metadata_text(bytes, ".private_segment_fixed_size");
    append_metadata_integer(bytes, kernel.private_bytes, narrow);
  }
  append_metadata_text(bytes, "vendor.extra");
  append_metadata_text(bytes, "unchanged");
  return bytes;
}

inline std::vector<uint8_t> with_metadata_note(const std::vector<uint8_t> &original,
                                               std::span<const uint8_t> payload) {
  std::vector<uint8_t> note;
  const std::array<uint32_t, 3> framing{7, static_cast<uint32_t>(payload.size()),
                                        NT_AMDGPU_METADATA};
  note.resize(sizeof(framing));
  std::memcpy(note.data(), framing.data(), sizeof(framing));
  note.insert(note.end(), {'A', 'M', 'D', 'G', 'P', 'U', 0, 0});
  note.insert(note.end(), payload.begin(), payload.end());
  while (note.size() % 4 != 0) {
    note.push_back(0);
  }
  const AmdGpuCodeObject object(original.data(), original.size());
  CodeObjectPatcher patcher(object);
  if (!patcher.append_nonalloc_section(".note.amdgpu", note, 4)) {
    return {};
  }
  std::vector<uint8_t> image = patcher.emit();
  Elf64_Ehdr header{};
  std::memcpy(&header, image.data(), sizeof(header));
  const std::optional<std::vector<Elf64_Shdr>> sections =
      read_elf_table<Elf64_Shdr>(image, header.e_shoff, header.e_shnum, header.e_shentsize);
  if (!sections || sections->empty()) {
    return {};
  }
  Elf64_Shdr section = sections->back();
  section.sh_type = SHT_NOTE;
  std::memcpy(image.data() + header.e_shoff + (header.e_shnum - 1) * sizeof(section), &section,
              sizeof(section));
  return image;
}

inline std::vector<uint8_t> with_resource_metadata(const std::vector<uint8_t> &image,
                                                   std::initializer_list<MetadataKernel> kernels,
                                                   bool narrow = false) {
  return with_metadata_note(image, resource_metadata_payload(kernels, narrow));
}

// Select note alignment slack independently of resource values. An extra vendor
// field changes only payload length, leaving the known resources untouched.
inline std::vector<uint8_t>
with_resource_metadata_padding(const std::vector<uint8_t> &image,
                               std::initializer_list<MetadataKernel> kernels, uint32_t padding) {
  assert(padding < 4);
  const std::vector<uint8_t> base = resource_metadata_payload(kernels, true);
  for (uint32_t length = 0; length < 4; ++length) {
    std::vector<uint8_t> payload = base;
    payload.front() = 0x84;
    append_metadata_text(payload, "test.padding");
    append_metadata_text(payload, std::string(length, 'x'));
    if ((4 - payload.size() % 4) % 4 == padding) {
      return with_metadata_note(image, payload);
    }
  }
  return {};
}

// Synthetic simulation kernels need a real resource note when DBI grows their
// scratch. Derive it from the same descriptor rather than duplicating sizes.
inline std::vector<uint8_t> with_descriptor_metadata(const std::vector<uint8_t> &image,
                                                     rocjitsu::IsaFamily arch) {
  const AmdGpuCodeObject object(image.data(), image.size());
  if (!object.is_valid() || object.text_sections().size() != 1) {
    return {};
  }
  const Section &text = *object.text_sections().front();
  const std::vector<KernelDescriptorInfo> kernels =
      scan_kernel_descriptors(image, text.sectionOffset(), text.size());
  const std::optional<uint32_t> sgprs = object.min_kernel_sgpr_count(arch);
  if (kernels.size() != 1 || !sgprs) {
    return {};
  }
  const KernelDescriptorInfo &kernel = kernels.front();
  const amdhsa::kernel_descriptor_t &descriptor = kernel.descriptor;
  const uint32_t granule =
      descriptor_vgpr_granularity_for_wavefront(arch, kernel_wavefront_size(arch, descriptor));
  const uint32_t vgprs = (1 + (descriptor.compute_pgm_rsrc1 & 63)) * granule;
  return with_resource_metadata(
      image, {{kernel.kernel_name, descriptor.kernarg_size, ordinary_sgpr_bound(arch, *sgprs),
               vgprs, descriptor.private_segment_fixed_size}});
}

} // namespace rocjitsu::test
