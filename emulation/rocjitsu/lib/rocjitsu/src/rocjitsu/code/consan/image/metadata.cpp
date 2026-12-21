// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#include "rocjitsu/code/consan/image/metadata.h"
#include "rocjitsu/isa/isa_family.h"

#include "rocjitsu/code/amdgpu_elf.h"
#include "rocjitsu/code/amdhsa_metadata.h"
#include "rocjitsu/code/consan/contract.h"
#include "rocjitsu/code/consan/image/facts.h"
#include "rocjitsu/code/consan/target.h"

#include <bit>
#include <cstring>
#include <limits>
#include <optional>
#include <string>
#include <utility>

namespace rocjitsu::consan {
namespace {

bool matches_target(const amdhsa::MetadataValue &root, std::string_view processor) {
  const amdhsa::MetadataValue *target = root.field("amdhsa.target");
  if (target == nullptr || target->kind != amdhsa::MetadataValue::Kind::String) {
    return false;
  }
  // Newer producers name the architecture by version, which for gfx942 is
  // amdgpu9.42 and for gfx90a is amdgpu9.0a. Both spellings name the same ISA.
  if (processor.size() <= 5 || !processor.starts_with("gfx")) {
    return false;
  }
  const std::string name(processor);
  const std::string version = name.substr(3, name.size() - 5) + "." + name.substr(name.size() - 2);
  // An omitted triple environment and "unknown" are equivalent. Keep the
  // complete processor match: feature suffixes need their own ELF ABI checks.
  for (const std::string &architecture : {std::string("amdgcn"), "amdgpu" + version}) {
    for (const char *environment : {"-amd-amdhsa--", "-amd-amdhsa-unknown-"}) {
      if (target->string == architecture + environment + name) {
        return true;
      }
    }
  }
  return false;
}

uint32_t hidden_argument_width(std::string_view kind, uint32_t code_object_abi) {
  // V4 producers reserve unused implicit kernarg slots after the global offsets.
  if (code_object_abi == 4 && kind == "hidden_none") {
    return 8;
  }
  constexpr std::array<std::pair<std::string_view, uint32_t>, 4> prefixes = {
      {{"hidden_block_count_", 4},
       {"hidden_group_size_", 2},
       {"hidden_remainder_", 2},
       {"hidden_global_offset_", 8}}};
  for (const std::pair<std::string_view, uint32_t> &prefix : prefixes) {
    if (kind.starts_with(prefix.first) && kind.size() == prefix.first.size() + 1 &&
        (kind.back() == 'x' || kind.back() == 'y' || kind.back() == 'z')) {
      return prefix.second;
    }
  }
  return kind == "hidden_grid_dims" ? 2 : 0;
}

bool parse(std::span<const uint8_t> image, const KernelDescriptorInfo &kernel,
           const amdhsa::MetadataValue &root, const amdhsa::MetadataValue &entry,
           MetadataResources &resources, MetadataPolicy policy) {
  Elf64_Ehdr header{};
  if (image.size() < sizeof(header)) {
    return false;
  }
  std::memcpy(&header, image.data(), sizeof(header));
  if (std::memcmp(header.e_ident, EI_MAGIC, EI_MAGIC_SIZE) != 0 ||
      header.e_ident[EI_CLASS] != ELFCLASS64 || header.e_ident[EI_DATA] != ELFDATA2LSB ||
      header.e_ident[EI_OSABI] != ELFOSABI_AMDGPU_HSA || header.e_type != ET_DYN ||
      header.e_machine != EM_AMDGPU || (header.e_flags & ~uint32_t{0xfff}) != 0) {
    return false;
  }
  const TargetProfile *target = target_profile(elf_mach_name(header.e_flags));
  if (target == nullptr) {
    return false;
  }
  const uint32_t wave_size = kernel_wavefront_size(target->arch, kernel.descriptor);
  const uint32_t granule = descriptor_vgpr_granularity_for_wavefront(target->arch, wave_size);
  const FailureOr<amdhsa::CodeObjectVersion> version =
      amdhsa::inspect_code_object_version(image, root);
  if (version.failed() || !supports_code_object_version(version.value().number)) {
    return false;
  }
  const uint32_t code_object_abi = version.value().number;
  // V3 has no target key; some V4 producers also omit it. The concrete processor
  // still comes from the ELF machine; an explicit target must always agree.
  if (root.field("amdhsa.target") == nullptr ? code_object_abi > 4
                                             : !matches_target(root, target->name)) {
    return false;
  }
  if (const amdhsa::MetadataValue *cluster = entry.field(".cluster_dims")) {
    if (cluster->kind != amdhsa::MetadataValue::Kind::Array || cluster->array.size() != 3) {
      return false;
    }
    bool empty = true;
    bool unit = true;
    bool positive = true;
    for (const amdhsa::MetadataValue &dimension : cluster->array) {
      if (dimension.kind != amdhsa::MetadataValue::Kind::Integer ||
          dimension.integer > std::numeric_limits<uint32_t>::max()) {
        return false;
      }
      empty &= dimension.integer == 0;
      unit &= dimension.integer == 1;
      positive &= dimension.integer != 0;
    }
    // All-zero dimensions mean no compile-time cluster requirement. Selected
    // execution retains workgroup identities; native entries keep their ABI.
    if ((!empty && !positive) || (policy == MetadataPolicy::Selected && !empty && !unit)) {
      return false;
    }
  }
  const std::optional<uint32_t> kernarg = entry.integer_field(".kernarg_segment_size");
  const std::optional<uint32_t> alignment = entry.integer_field(".kernarg_segment_align");
  const std::optional<uint32_t> sgprs = entry.integer_field(".sgpr_count");
  const std::optional<uint32_t> vgprs = entry.integer_field(".vgpr_count");
  const uint32_t allocated_vgpr_units = 1 + (kernel.descriptor.compute_pgm_rsrc1 & 63);
  const bool valid_vgprs =
      vgprs && (policy != MetadataPolicy::Selected
                    ? *vgprs <= allocated_vgpr_units * granule
                    : *vgprs != 0 && (*vgprs + granule - 1) / granule == allocated_vgpr_units);
  const bool is_cdna =
      target->arch == rocjitsu::IsaFamily::Cdna3 || target->arch == rocjitsu::IsaFamily::Cdna4;
  if (is_cdna && policy != MetadataPolicy::Selected) {
    // Compiler metadata includes special SGPRs in the total allocation.
    const uint32_t allocated_sgprs =
        (RJ_AMDHSA_BITS_GET(kernel.descriptor.compute_pgm_rsrc1,
                            rocjitsu::amdhsa::COMPUTE_PGM_RSRC1_GRANULATED_WAVEFRONT_SGPR_COUNT) +
         1) *
        8;
    if (!sgprs || *sgprs > allocated_sgprs) {
      return false;
    }
  }
  if (is_cdna && policy == MetadataPolicy::Selected) {
    const uint32_t accumulator_base =
        (RJ_AMDHSA_BITS_GET(kernel.descriptor.compute_pgm_rsrc3,
                            rocjitsu::amdhsa::COMPUTE_PGM_RSRC3_GFX90A_ACCUM_OFFSET) +
         1) *
        4;
    if (!vgprs || *vgprs > accumulator_base) {
      return false;
    }
  }
  if (!entry.text_field_is(".name", kernel.kernel_name) ||
      !entry.text_field_is(".symbol", kernel.kernel_name + ".kd") || !kernarg ||
      (kernel.descriptor.kernarg_size != 0 && *kernarg != kernel.descriptor.kernarg_size) ||
      !alignment || !std::has_single_bit(*alignment) ||
      (policy == MetadataPolicy::Selected && *alignment < 8) || !sgprs ||
      (policy == MetadataPolicy::Selected && *sgprs == 0) || *sgprs > 106 || !valid_vgprs ||
      entry.integer_field(".wavefront_size") != wave_size || !supports_wave(*target, wave_size) ||
      entry.integer_field(".group_segment_fixed_size") !=
          kernel.descriptor.group_segment_fixed_size ||
      entry.integer_field(".private_segment_fixed_size") !=
          kernel.descriptor.private_segment_fixed_size) {
    return false;
  }
  const std::optional<uint32_t> maximum = entry.integer_field(".max_flat_workgroup_size");
  if (!maximum || *maximum == 0 || *maximum > 1024) {
    return false;
  }
  const amdhsa::MetadataValue *dynamic_stack = entry.field(".uses_dynamic_stack");
  if (dynamic_stack != nullptr && dynamic_stack->kind != amdhsa::MetadataValue::Kind::Boolean) {
    return false;
  }
  std::array<uint32_t, 3> required{};
  const amdhsa::MetadataValue *shape = entry.field(".reqd_workgroup_size");
  if (shape != nullptr) {
    if (shape->kind != amdhsa::MetadataValue::Kind::Array ||
        shape->array.size() != required.size()) {
      return false;
    }
    for (size_t index = 0; index < required.size(); ++index) {
      const amdhsa::MetadataValue &dimension = shape->array[index];
      if (dimension.kind != amdhsa::MetadataValue::Kind::Integer || dimension.integer > *maximum) {
        return false;
      }
      required[index] = static_cast<uint32_t>(dimension.integer);
    }
  }
  if (!valid_workgroup_requirement(required, *maximum)) {
    return false;
  }
  const amdhsa::MetadataValue *arguments = entry.field(".args");
  if (arguments == nullptr || arguments->kind != amdhsa::MetadataValue::Kind::Array) {
    return false;
  }
  uint64_t previous_end = 0;
  for (const amdhsa::MetadataValue &argument : arguments->array) {
    const std::optional<uint32_t> size = argument.integer_field(".size");
    const std::optional<uint32_t> offset = argument.integer_field(".offset");
    if (!size || *size == 0 || !offset || *offset < previous_end ||
        uint64_t{*offset} + *size > *kernarg) {
      return false;
    }
    const amdhsa::MetadataValue *kind = argument.field(".value_kind");
    if (kind == nullptr || kind->kind != amdhsa::MetadataValue::Kind::String) {
      return false;
    }
    if (kind->string != "by_value" && kind->string != "global_buffer") {
      const uint32_t width = hidden_argument_width(kind->string, code_object_abi);
      if (width == 0 || *size != width || *offset % width != 0) {
        return false;
      }
    }
    if (argument.text_field_is(".value_kind", "global_buffer") &&
        (*size != 8 || (*offset % 8) != 0 ||
         (!argument.text_field_is(".address_space", "global") &&
          !argument.text_field_is(".address_space", "constant") &&
          !(code_object_abi <= 4 && argument.text_field_is(".address_space", "generic"))))) {
      return false;
    }
    previous_end = uint64_t{*offset} + *size;
  }
  resources = {.code_object_abi = code_object_abi,
               .kernarg_bytes = *kernarg,
               .sgprs = *sgprs,
               .vgprs = *vgprs,
               .maximum_workgroup_size = *maximum,
               .kernarg_alignment = *alignment,
               .required_workgroup_size = required,
               .uses_dynamic_stack = dynamic_stack != nullptr && dynamic_stack->integer != 0};
  return true;
}

} // namespace

FailureOr<std::vector<MetadataResources>>
inspect_native_metadata(std::span<const uint8_t> image,
                        std::span<const KernelDescriptorInfo> kernels, std::string &error) {
  std::map<std::string_view, size_t> pending;
  for (size_t index = 0; index < kernels.size(); ++index) {
    if (!pending.emplace(kernels[index].kernel_name, index).second) {
      error = "duplicate native descriptor name";
      return Result::failure();
    }
  }
  std::vector<MetadataResources> resources(kernels.size());
  const auto visit = [&](const amdhsa::MetadataValue &root, const amdhsa::MetadataValue &entry) {
    const std::map<std::string_view, size_t>::iterator found =
        pending.find(entry.field(".name")->string);
    if (found == pending.end()) {
      error = "native metadata kernel inventory is invalid";
      return Result::failure();
    }
    const size_t index = found->second;
    if (!parse(image, kernels[index], root, entry, resources[index], MetadataPolicy::Native)) {
      error = "unsupported or inconsistent AMDHSA metadata/argument ABI for " +
              kernels[index].kernel_name;
      return Result::failure();
    }
    pending.erase(found);
    return Result::success();
  };
  if (amdhsa::visit_kernel_metadata(image, kernels.size(), visit, &error).failed())
    return Result::failure();
  return resources;
}

FailureOr<ImageMetadata> ImageMetadata::index(amdhsa::MetadataDocument document,
                                              size_t entry_limit) {
  const amdhsa::MetadataValue *kernels = document.root().field("amdhsa.kernels");
  if (kernels == nullptr || kernels->kind != amdhsa::MetadataValue::Kind::Array ||
      kernels->array.empty() || kernels->array.size() > entry_limit) {
    return Result::failure();
  }
  ImageMetadata metadata;
  for (size_t index = 0; index < kernels->array.size(); ++index) {
    const amdhsa::MetadataValue *name = kernels->array[index].field(".name");
    if (name == nullptr || name->kind != amdhsa::MetadataValue::Kind::String ||
        !metadata.kernels_.emplace(name->string, index).second) {
      return Result::failure();
    }
  }
  metadata.document_ = std::move(document);
  return metadata;
}

const amdhsa::MetadataValue *ImageMetadata::find_kernel(std::string_view name) const {
  const std::map<std::string_view, size_t>::const_iterator found = kernels_.find(name);
  if (found == kernels_.end()) {
    return nullptr;
  }
  return &document_.root().field("amdhsa.kernels")->array[found->second];
}

FailureOr<MetadataResources> inspect_metadata(std::span<const uint8_t> image,
                                              const KernelDescriptorInfo &kernel,
                                              std::string *error, MetadataPolicy policy) {
  FailureOr<amdhsa::MetadataDocument> document = amdhsa::MetadataDocument::parse(image);
  if (document.succeeded()) {
    const FailureOr<ImageMetadata> metadata =
        ImageMetadata::index(std::move(document.value()), kImageEntryLimit);
    if (metadata.succeeded()) {
      return inspect_metadata(image, kernel, metadata.value(), error, policy);
    }
  }
  if (error != nullptr) {
    *error = "unsupported or inconsistent AMDHSA metadata/argument ABI for " + kernel.kernel_name;
  }
  return Result::failure();
}

FailureOr<MetadataResources> inspect_metadata(std::span<const uint8_t> image,
                                              const KernelDescriptorInfo &kernel,
                                              const ImageMetadata &metadata, std::string *error,
                                              MetadataPolicy policy) {
  MetadataResources resources;
  const amdhsa::MetadataDocument &document = metadata.document();
  if (!document.matches_image(image) || document.node_count() > amdhsa::kDefaultMetadataNodeLimit ||
      metadata.kernel_count() > kImageEntryLimit) {
    if (error != nullptr)
      *error = "metadata belongs to another image or exceeds the artifact budget";
    return Result::failure();
  }
  const amdhsa::MetadataValue *entry = metadata.find_kernel(kernel.kernel_name);
  if (entry == nullptr || !parse(image, kernel, document.root(), *entry, resources, policy)) {
    if (error != nullptr) {
      *error = "unsupported or inconsistent AMDHSA metadata/argument ABI for " + kernel.kernel_name;
    }
    return Result::failure();
  }
  return resources;
}

} // namespace rocjitsu::consan
