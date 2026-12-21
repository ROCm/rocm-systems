// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#include "../../amdhsa_metadata_test_util.h"

#include "rocjitsu/code/amdgpu_elf.h"
#include "rocjitsu/code/amdhsa_metadata.h"
#include "rocjitsu/code/consan/image/artifact.h"
#include "rocjitsu/code/consan/image/metadata.h"
#include "rocjitsu/code/consan/target.h"
#include "rocjitsu/isa/isa_family.h"
#include "rocjitsu/isa/register_set.h"
#include "util/bit.h"
#include "util/diagnostic.h"

#include <gtest/gtest.h>

#include <algorithm>
#include <cstring>
#include <fstream>
#include <iterator>
#include <utility>

namespace rocjitsu::consan {
namespace {

TEST(ConSanNativeInventory, RejectsPreparedWrapperSectionsWithoutAConfiguredIdentity) {
  std::ifstream original_file(CONSAN_ORIGINAL_FIXTURE, std::ios::binary);
  const std::vector<uint8_t> original = {std::istreambuf_iterator<char>(original_file),
                                         std::istreambuf_iterator<char>()};
  ASSERT_TRUE(inspect_native_image(original, "gfx1100").succeeded());
  const std::filesystem::path prepared =
      std::filesystem::path(CONSAN_ARTIFACT_FIXTURE) / "prepared.hsaco";
  std::ifstream file(prepared, std::ios::binary);
  const std::vector<uint8_t> bytes = {std::istreambuf_iterator<char>(file),
                                      std::istreambuf_iterator<char>()};
  util::StringDiagnostic error;
  EXPECT_TRUE(inspect_native_image(bytes, "gfx1100", error.emitter()).failed());
  EXPECT_NE(error.message().find("reserved prepared kernarg wrapper section"), std::string::npos);
  EXPECT_TRUE(load_native_image(prepared).failed());
}

// This constructs only structural bindings over a real three-entry ELF. It is
// deliberately not an AOT result or evidence of probe execution: the verifier
// has no decoder and cannot certify the producer's instrumentation algorithm.
class ConSanWholeImageStructure : public ::testing::Test {
protected:
  void SetUp() override {
    std::ifstream file(CONSAN_MULTI_ENTRY_FIXTURE, std::ios::binary);
    original_ = {std::istreambuf_iterator<char>(file), std::istreambuf_iterator<char>()};
    ASSERT_FALSE(original_.empty());
    prepared_ = original_;
    Elf64_Ehdr header = {};
    std::memcpy(&header, original_.data(), sizeof(header));
    const std::optional<std::vector<Elf64_Shdr>> sections =
        read_elf_table<Elf64_Shdr>(original_, header.e_shoff, header.e_shnum, header.e_shentsize);
    ASSERT_TRUE(sections);
    for (const Elf64_Shdr &section : *sections) {
      if ((section.sh_flags & (SHF_EXECINSTR | SHF_ALLOC)) == (SHF_EXECINSTR | SHF_ALLOC)) {
        text_ = section;
      }
    }
    ASSERT_GT(text_.sh_size, 0u);
    const std::vector<KernelDescriptorInfo> kernels =
        scan_kernel_descriptors(original_, text_.sh_offset, text_.sh_size);
    ASSERT_EQ(kernels.size(), 3u);
    facts_.original = {.sha256 = digest(original_), .bytes = original_.size()};
    facts_.prepared = facts_.original;
    facts_.target = 1250;
    facts_.wave_size = 32;
    facts_.code_object_abi = 5;
    facts_.original_text_bytes = text_.sh_size;
    facts_.prepared_text_bytes = text_.sh_size;
    for (const KernelDescriptorInfo &kernel : kernels) {
      const FailureOr<MetadataResources> metadata = inspect_metadata(original_, kernel);
      ASSERT_TRUE(metadata.succeeded());
      ImageEntryFacts entry;
      entry.key = kernel.descriptor_file_offset;
      entry.original_sgprs = metadata.value().sgprs;
      entry.original_vgprs = metadata.value().vgprs;
      entry.binding = {.name = kernel.kernel_name,
                       .original_descriptor_offset = entry.key,
                       .prepared_descriptor_offset = entry.key,
                       .original_entry_offset = kernel.entry_text_offset,
                       .prepared_entry_offset = kernel.entry_text_offset,
                       .original_kernarg_bytes = kernel.descriptor.kernarg_size,
                       .kernarg_alignment = 8,
                       .original_group_bytes = kernel.descriptor.group_segment_fixed_size,
                       .prepared_group_bytes = kernel.descriptor.group_segment_fixed_size,
                       .prepared_sgprs = metadata.value().sgprs,
                       .prepared_vgprs = metadata.value().vgprs,
                       .maximum_workgroup_size = metadata.value().maximum_workgroup_size,
                       .workgroup_id_scalar =
                           RJ_AMDHSA_BITS_GET(kernel.descriptor.compute_pgm_rsrc2,
                                              amdhsa::COMPUTE_PGM_RSRC2_ENABLE_SGPR_WORKGROUP_ID_X)
                               ? kWorkgroupIdTtmp9Selector
                               : UINT32_MAX};
      if (kernel.kernel_name == "mk_a") {
        entry.disposition = EntryDisposition::Selected;
        Manifest manifest;
        manifest.original = facts_.original;
        manifest.prepared = facts_.prepared;
        manifest.options = mvp_options_digest();
        manifest.target = 1250;
        manifest.wave_size = 32;
        manifest.code_object_abi = 5;
        manifest.original_text_bytes = text_.sh_size;
        manifest.prepared_text_bytes = text_.sh_size;
        manifest.entry = entry.binding;
        manifest.sites.push_back({.analysis = AnalysisKind::LdsRaceDetection,
                                  .access = AccessKind::Write,
                                  .width = 4,
                                  .original_offset = kernel.entry_text_offset + 52,
                                  .original_size = 8,
                                  .prepared_guest_offset = kernel.entry_text_offset + 52,
                                  .prepared_guest_size = 8,
                                  .probe_offset = kernel.entry_text_offset + 28,
                                  .probe_size = 4});
        entry.selected = std::move(manifest);
      } else {
        uint64_t end = text_.sh_size;
        for (const KernelDescriptorInfo &other : kernels) {
          if (other.entry_text_offset > kernel.entry_text_offset) {
            end = std::min(end, other.entry_text_offset);
          }
        }
        entry.native_code.push_back({.original_offset = kernel.entry_text_offset,
                                     .prepared_offset = kernel.entry_text_offset,
                                     .bytes = end - kernel.entry_text_offset});
      }
      facts_.entries.push_back(std::move(entry));
    }
    std::ranges::sort(facts_.entries, {}, &ImageEntryFacts::key);
    const std::vector<KernelDescriptorInfo>::const_iterator selected_kernel =
        std::ranges::find(kernels, std::string("mk_a"), &KernelDescriptorInfo::kernel_name);
    ASSERT_NE(selected_kernel, kernels.end());
    amdhsa::kernel_descriptor_t descriptor = selected_kernel->descriptor;
    const std::optional<KernargExtensionLayout> wrapper =
        make_kernarg_extension_layout(descriptor.kernarg_size, kContextPointerPayloads);
    ASSERT_TRUE(wrapper);
    descriptor.kernarg_size = wrapper->wrapper_size;
    ASSERT_TRUE(amdhsa::update_resource_metadata(prepared_, *selected_kernel, descriptor,
                                                 std::nullopt, std::nullopt)
                    .succeeded());
    std::memcpy(prepared_.data() + selected_kernel->descriptor_file_offset, &descriptor,
                sizeof(descriptor));
    rehash();
    const std::array<EntryKey, 1> selected = {facts_.entries.front().key};
    facts_.selection_profile = selection_profile_digest(selected);
  }
  void rehash() {
    facts_.prepared.sha256 = digest(prepared_);
    facts_.entries.front().selected->prepared = facts_.prepared;
  }
  void set_code_object_version(std::vector<uint8_t> &image, uint32_t abi) {
    ASSERT_TRUE(abi == 3 || abi == 4 || abi == 5 || abi == 6);
    const FailureOr<amdhsa::MetadataDocument> metadata = amdhsa::MetadataDocument::parse(image);
    ASSERT_TRUE(metadata.succeeded());
    const amdhsa::MetadataValue *version = metadata.value().root().field("amdhsa.version");
    ASSERT_NE(version, nullptr);
    ASSERT_EQ(version->array.size(), 2u);
    const amdhsa::MetadataValue &minor = version->array[1];
    ASSERT_EQ(minor.kind, amdhsa::MetadataValue::Kind::Integer);
    ASSERT_EQ(minor.integer_bytes, 0u);
    const size_t payload_offset = metadata.value().payload().data() - image.data();
    image[payload_offset + minor.offset] = abi == 3 ? 0 : abi == 4 ? 1 : 2;
    image[EI_ABIVERSION] = abi == 3   ? ELFABIVERSION_AMDGPU_HSA_V3
                           : abi == 4 ? ELFABIVERSION_AMDGPU_HSA_V4
                           : abi == 5 ? ELFABIVERSION_AMDGPU_HSA_V5
                                      : ELFABIVERSION_AMDGPU_HSA_V6;
  }
  void bind_code_object_version(uint32_t abi) {
    facts_.code_object_abi = abi;
    facts_.original = {.sha256 = digest(original_), .bytes = original_.size()};
    facts_.prepared = {.sha256 = digest(prepared_), .bytes = prepared_.size()};
    for (ImageEntryFacts &entry : facts_.entries) {
      if (!entry.selected)
        continue;
      entry.selected->code_object_abi = abi;
      entry.selected->original = facts_.original;
      entry.selected->prepared = facts_.prepared;
    }
  }
  void set_descriptor_kernarg_size(std::vector<uint8_t> &image, uint64_t offset, uint32_t bytes) {
    ASSERT_LE(offset, image.size());
    ASSERT_LE(sizeof(amdhsa::kernel_descriptor_t), image.size() - offset);
    amdhsa::kernel_descriptor_t descriptor = {};
    std::memcpy(&descriptor, image.data() + offset, sizeof(descriptor));
    descriptor.kernarg_size = bytes;
    std::memcpy(image.data() + offset, &descriptor, sizeof(descriptor));
  }
  void leave_original_kernarg_sizes_unspecified() {
    for (const ImageEntryFacts &entry : facts_.entries) {
      ASSERT_NO_FATAL_FAILURE(set_descriptor_kernarg_size(original_, entry.key, 0));
      if (entry.disposition == EntryDisposition::Native) {
        ASSERT_NO_FATAL_FAILURE(
            set_descriptor_kernarg_size(prepared_, entry.binding.prepared_descriptor_offset, 0));
      }
    }
  }
  void bind_selected_preload(bool trace = true, uint32_t length = 2) {
    ImageEntryFacts &entry = facts_.entries.front();
    amdhsa::kernel_descriptor_t source = {};
    std::memcpy(&source, original_.data() + entry.key, sizeof(source));
    set_kernel_descriptor_user_sgpr_count(IsaFamily::Cdna5, source, 2 + length);
    RJ_AMDHSA_BITS_SET(source.kernarg_preload, amdhsa::KERNARG_PRELOAD_SPEC_LENGTH, length);
    source.compute_pgm_rsrc2 |= amdhsa::COMPUTE_PGM_RSRC2_ENABLE_SGPR_WORKGROUP_ID_Y |
                                amdhsa::COMPUTE_PGM_RSRC2_ENABLE_SGPR_WORKGROUP_ID_Z;
    std::memcpy(original_.data() + entry.key, &source, sizeof(source));
    amdhsa::kernel_descriptor_t prepared = {};
    std::memcpy(&prepared, prepared_.data() + entry.binding.prepared_descriptor_offset,
                sizeof(prepared));
    prepared.compute_pgm_rsrc2 = source.compute_pgm_rsrc2;
    prepared.kernarg_preload = 0;
    set_kernel_descriptor_user_sgpr_count(IsaFamily::Cdna5, prepared, 2);
    std::memcpy(prepared_.data() + entry.binding.prepared_descriptor_offset, &prepared,
                sizeof(prepared));
    if (trace) {
      Manifest &manifest = *entry.selected;
      manifest.scope = ScopeKind::ExecutionTrace;
      manifest.options = profile_options_digest(manifest.scope);
      manifest.sites.clear();
      const uint64_t offset = entry.binding.original_entry_offset;
      manifest.boundaries = {{.kind = BoundaryKind::Entry,
                              .original_offset = offset,
                              .prepared_guest_offset = offset,
                              .prepared_guest_size = 0,
                              .probe_offset = offset + 28,
                              .probe_size = 4},
                             {.kind = BoundaryKind::Exit,
                              .original_offset = offset + 64,
                              .prepared_guest_offset = offset + 64,
                              .prepared_guest_size = 4,
                              .probe_offset = offset + 32,
                              .probe_size = 4}};
    }
    const std::array<EntryKey, 1> selected = {entry.key};
    facts_.selection_profile = selection_profile_digest(selected, entry.selected->scope);
    bind_code_object_version(facts_.code_object_abi);
  }
  std::vector<uint8_t> native_catalog(uint32_t count, uint8_t abi = ELFABIVERSION_AMDGPU_HSA_V6,
                                      uint32_t padding_nodes = 0, uint32_t target = 1250,
                                      bool invalid_last_argument = false) {
    // Structural native inventory only: these images are never executed.
    const TargetProfile *profile = target_profile(target);
    if (profile == nullptr) {
      return {};
    }
    std::vector<uint8_t> image(256);
    const auto append = [&](const void *data, size_t bytes, size_t alignment) -> uint64_t {
      image.resize((image.size() + alignment - 1) / alignment * alignment);
      const uint64_t offset = image.size();
      image.resize(image.size() + bytes);
      if (bytes != 0)
        std::memcpy(image.data() + offset, data, bytes);
      return offset;
    };
    std::vector<uint8_t> text(uint64_t{count} * 256);
    for (uint32_t index = 0; index < count; ++index)
      std::memcpy(text.data() + uint64_t{index} * 256, original_.data() + text_.sh_offset, 256);
    const uint64_t text_offset = append(text.data(), text.size(), 256);
    const uint64_t descriptor_offset = image.size();
    std::vector<amdhsa::kernel_descriptor_t> descriptors(count);
    std::vector<Elf64_Sym> symbols(count + 1);
    std::vector<uint8_t> strings{0};
    std::vector<uint8_t> payload{0x84};
    test::append_metadata_text(payload, "amdhsa.version");
    payload.insert(payload.end(), {0x92, 1, 2});
    test::append_metadata_text(payload, "amdhsa.target");
    test::append_metadata_text(payload,
                               std::string("amdgcn-amd-amdhsa--") + std::string(profile->name));
    test::append_metadata_text(payload, "amdhsa.kernels");
    payload.insert(payload.end(),
                   {0xdc, static_cast<uint8_t>(count >> 8), static_cast<uint8_t>(count)});
    const auto integer = [&](std::string_view name, uint32_t value) {
      test::append_metadata_text(payload, name);
      test::append_metadata_integer(payload, value, true);
    };
    for (uint32_t index = 0; index < count; ++index) {
      const std::string name = "catalog_" + std::to_string(index);
      const std::string symbol = name + ".kd";
      amdhsa::kernel_descriptor_t &descriptor = descriptors[index];
      std::memcpy(&descriptor, original_.data() + facts_.entries.front().key, sizeof(descriptor));
      if (profile->default_wave_size == 64) {
        descriptor.kernel_code_properties &= ~amdhsa::KERNEL_CODE_PROPERTY_ENABLE_WAVEFRONT_SIZE32;
      }
      descriptor.kernel_code_entry_byte_offset =
          static_cast<int64_t>(text_offset + uint64_t{index} * 256) -
          static_cast<int64_t>(descriptor_offset + uint64_t{index} * 64);
      symbols[index + 1] = {.st_name = static_cast<uint32_t>(strings.size()),
                            .st_info = 0x11,
                            .st_other = 0,
                            .st_shndx = 2,
                            .st_value = 0x10000 + descriptor_offset + uint64_t{index} * 64,
                            .st_size = 64};
      strings.insert(strings.end(), symbol.begin(), symbol.end());
      strings.push_back(0);
      payload.push_back(0x8c);
      test::append_metadata_text(payload, ".name");
      test::append_metadata_text(payload, name);
      test::append_metadata_text(payload, ".symbol");
      test::append_metadata_text(payload, symbol);
      integer(".kernarg_segment_size", descriptor.kernarg_size);
      integer(".kernarg_segment_align", 8);
      integer(".sgpr_count", 16);
      integer(".vgpr_count", 8);
      integer(".wavefront_size", profile->default_wave_size);
      integer(".group_segment_fixed_size", descriptor.group_segment_fixed_size);
      integer(".private_segment_fixed_size", descriptor.private_segment_fixed_size);
      integer(".max_flat_workgroup_size", 64);
      test::append_metadata_text(payload, ".args");
      if (invalid_last_argument && index + 1 == count) {
        payload.insert(payload.end(), {0x91, 0x83});
        integer(".size", 4);
        integer(".offset", descriptor.kernarg_size);
        test::append_metadata_text(payload, ".value_kind");
        test::append_metadata_text(payload, "by_value");
      } else {
        payload.push_back(0x90);
      }
      test::append_metadata_text(payload, ".uses_dynamic_stack");
      payload.push_back(0xc2);
    }
    test::append_metadata_text(payload, "vendor.padding");
    const uint32_t chunks = (padding_nodes + 59999) / 60000;
    payload.push_back(static_cast<uint8_t>(0x90 | chunks));
    while (padding_nodes != 0) {
      const uint32_t size = std::min(padding_nodes, 60000u);
      payload.insert(payload.end(),
                     {0xdc, static_cast<uint8_t>(size >> 8), static_cast<uint8_t>(size)});
      payload.insert(payload.end(), size, 0xc0);
      padding_nodes -= size;
    }
    append(descriptors.data(), descriptors.size() * sizeof(descriptors.front()), 64);
    const uint64_t symbol_offset =
        append(symbols.data(), symbols.size() * sizeof(symbols.front()), 8);
    const uint64_t string_offset = append(strings.data(), strings.size(), 1);
    constexpr char section_names[] = "\0.text\0.rodata\0.symtab\0.strtab\0.shstrtab\0.note\0";
    const uint64_t names_offset = append(section_names, sizeof(section_names), 1);
    const std::array<uint32_t, 3> framing = {7, static_cast<uint32_t>(payload.size()),
                                             NT_AMDGPU_METADATA};
    std::vector<uint8_t> note(sizeof(framing));
    std::memcpy(note.data(), framing.data(), sizeof(framing));
    note.insert(note.end(), {'A', 'M', 'D', 'G', 'P', 'U', 0, 0});
    note.insert(note.end(), payload.begin(), payload.end());
    while (note.size() % 4 != 0)
      note.push_back(0);
    const uint64_t note_offset = append(note.data(), note.size(), 4);
    const std::array<Elf64_Shdr, 7> sections = {
        Elf64_Shdr{},
        Elf64_Shdr{.sh_name = 1,
                   .sh_type = SHT_PROGBITS,
                   .sh_flags = SHF_ALLOC | SHF_EXECINSTR,
                   .sh_addr = 0x10000 + text_offset,
                   .sh_offset = text_offset,
                   .sh_size = text.size(),
                   .sh_link = 0,
                   .sh_info = 0,
                   .sh_addralign = 256,
                   .sh_entsize = 0},
        Elf64_Shdr{.sh_name = 7,
                   .sh_type = SHT_PROGBITS,
                   .sh_flags = SHF_ALLOC,
                   .sh_addr = 0x10000 + descriptor_offset,
                   .sh_offset = descriptor_offset,
                   .sh_size = descriptors.size() * 64,
                   .sh_link = 0,
                   .sh_info = 0,
                   .sh_addralign = 64,
                   .sh_entsize = 0},
        Elf64_Shdr{.sh_name = 15,
                   .sh_type = SHT_SYMTAB,
                   .sh_flags = 0,
                   .sh_addr = 0,
                   .sh_offset = symbol_offset,
                   .sh_size = symbols.size() * sizeof(symbols.front()),
                   .sh_link = 4,
                   .sh_info = 1,
                   .sh_addralign = 8,
                   .sh_entsize = sizeof(Elf64_Sym)},
        Elf64_Shdr{.sh_name = 23,
                   .sh_type = SHT_STRTAB,
                   .sh_flags = 0,
                   .sh_addr = 0,
                   .sh_offset = string_offset,
                   .sh_size = strings.size(),
                   .sh_link = 0,
                   .sh_info = 0,
                   .sh_addralign = 1,
                   .sh_entsize = 0},
        Elf64_Shdr{.sh_name = 31,
                   .sh_type = SHT_STRTAB,
                   .sh_flags = 0,
                   .sh_addr = 0,
                   .sh_offset = names_offset,
                   .sh_size = sizeof(section_names),
                   .sh_link = 0,
                   .sh_info = 0,
                   .sh_addralign = 1,
                   .sh_entsize = 0},
        Elf64_Shdr{.sh_name = 41,
                   .sh_type = SHT_NOTE,
                   .sh_flags = 0,
                   .sh_addr = 0,
                   .sh_offset = note_offset,
                   .sh_size = note.size(),
                   .sh_link = 0,
                   .sh_info = 0,
                   .sh_addralign = 4,
                   .sh_entsize = 0}};
    const uint64_t section_offset = append(sections.data(), sizeof(sections), 8);
    Elf64_Ehdr header = {};
    std::memcpy(&header, original_.data(), sizeof(header));
    header.e_ident[EI_ABIVERSION] = abi;
    header.e_flags = profile->elf_machine | 0x500;
    header.e_phoff = sizeof(header);
    header.e_phentsize = sizeof(Elf64_Phdr);
    header.e_phnum = 1;
    header.e_shoff = section_offset;
    header.e_shentsize = sizeof(Elf64_Shdr);
    header.e_shnum = sections.size();
    header.e_shstrndx = 5;
    std::memcpy(image.data(), &header, sizeof(header));
    const Elf64_Phdr segment = {.p_type = PT_LOAD,
                                .p_flags = PF_X,
                                .p_offset = 0,
                                .p_vaddr = 0x10000,
                                .p_paddr = 0x10000,
                                .p_filesz = image.size(),
                                .p_memsz = image.size(),
                                .p_align = 256};
    std::memcpy(image.data() + header.e_phoff, &segment, sizeof(segment));
    return image;
  }
  std::vector<uint8_t> original_;
  std::vector<uint8_t> prepared_;
  ImageFacts facts_;
  Elf64_Shdr text_ = {};
  util::StringDiagnostic error_;
};

TEST_F(ConSanWholeImageStructure, ChecksAllThreeDescriptorsAndDistinctMetadataRows) {
  ASSERT_TRUE(verify_artifact_images(facts_, original_, prepared_, error_.emitter()).succeeded())
      << error_.message();
  EXPECT_EQ(facts_.entries[0].binding.original_kernarg_bytes, 16u);
  EXPECT_EQ(facts_.entries[1].binding.original_kernarg_bytes, 32u);
  EXPECT_EQ(facts_.entries[2].binding.original_kernarg_bytes, 24u);
  EXPECT_EQ(facts_.entries[1].disposition, EntryDisposition::Native);
  EXPECT_EQ(facts_.entries[2].binding.original_group_bytes, 64u);
}

TEST_F(ConSanWholeImageStructure, SelectedPreloadTransitionPreservesSourceAbi) {
  ASSERT_NO_FATAL_FAILURE(bind_selected_preload());
  for (const uint32_t abi : {4u, 5u, 6u}) {
    SCOPED_TRACE(abi);
    ASSERT_NO_FATAL_FAILURE(set_code_object_version(original_, abi));
    ASSERT_NO_FATAL_FAILURE(set_code_object_version(prepared_, abi));
    ASSERT_NO_FATAL_FAILURE(leave_original_kernarg_sizes_unspecified());
    bind_code_object_version(abi);
    const std::vector<uint8_t> original = original_;
    const std::vector<uint8_t> prepared = prepared_;
    ASSERT_TRUE(
        match_image_facts(facts_, original_, prepared_, facts_.selection_profile, error_.emitter())
            .succeeded())
        << error_.message();
    EXPECT_TRUE(verify_artifact_images(facts_, original_, prepared_, error_.emitter()).succeeded())
        << error_.message();
    EXPECT_EQ(original_, original);
    EXPECT_EQ(prepared_, prepared);
  }
}

TEST_F(ConSanWholeImageStructure, RecomputedHashesCannotHideSelectedPreloadProtocolChanges) {
  ASSERT_NO_FATAL_FAILURE(bind_selected_preload());
  const std::vector<uint8_t> saved = prepared_;
  const uint64_t offset = facts_.entries.front().binding.prepared_descriptor_offset;
  for (const uint32_t variant : {0u, 1u, 2u, 3u, 4u, 5u, 6u, 7u}) {
    SCOPED_TRACE(variant);
    prepared_ = saved;
    amdhsa::kernel_descriptor_t descriptor = {};
    std::memcpy(&descriptor, prepared_.data() + offset, sizeof(descriptor));
    if (variant == 0)
      RJ_AMDHSA_BITS_SET(descriptor.kernarg_preload, amdhsa::KERNARG_PRELOAD_SPEC_LENGTH, 2);
    if (variant == 1)
      set_kernel_descriptor_user_sgpr_count(IsaFamily::Cdna5, descriptor, 4);
    if (variant == 2)
      descriptor.kernel_code_properties &=
          ~amdhsa::KERNEL_CODE_PROPERTY_ENABLE_SGPR_KERNARG_SEGMENT_PTR;
    if (variant == 3)
      descriptor.compute_pgm_rsrc2 &= ~amdhsa::COMPUTE_PGM_RSRC2_ENABLE_SGPR_WORKGROUP_ID_Y;
    if (variant == 4)
      descriptor.compute_pgm_rsrc2 &= ~amdhsa::COMPUTE_PGM_RSRC2_ENABLE_SGPR_WORKGROUP_ID_Z;
    if (variant == 5)
      descriptor.compute_pgm_rsrc2 |= amdhsa::COMPUTE_PGM_RSRC2_ENABLE_SGPR_WORKGROUP_INFO;
    if (variant == 6)
      RJ_AMDHSA_BITS_SET(descriptor.compute_pgm_rsrc2,
                         amdhsa::COMPUTE_PGM_RSRC2_ENABLE_VGPR_WORKITEM_ID, 1);
    if (variant == 7)
      RJ_AMDHSA_BITS_SET(descriptor.kernarg_preload, amdhsa::KERNARG_PRELOAD_SPEC_OFFSET, 1);
    std::memcpy(prepared_.data() + offset, &descriptor, sizeof(descriptor));
    rehash();
    ASSERT_TRUE(
        match_image_facts(facts_, original_, prepared_, facts_.selection_profile, error_.emitter())
            .succeeded())
        << error_.message();
    EXPECT_TRUE(verify_artifact_images(facts_, original_, prepared_, error_.emitter()).failed());
    EXPECT_NE(error_.message().find("selected kernarg preload"), std::string::npos);
  }
}

TEST_F(ConSanWholeImageStructure, ZeroPreloadTracePreservesWorkgroupInputs) {
  ASSERT_NO_FATAL_FAILURE(bind_selected_preload(true, 0));
  ASSERT_TRUE(verify_artifact_images(facts_, original_, prepared_, error_.emitter()).succeeded())
      << error_.message();
  const std::vector<uint8_t> saved = prepared_;
  const uint64_t offset = facts_.entries.front().binding.prepared_descriptor_offset;
  for (const uint32_t flag : {amdhsa::COMPUTE_PGM_RSRC2_ENABLE_SGPR_WORKGROUP_ID_Y,
                              amdhsa::COMPUTE_PGM_RSRC2_ENABLE_SGPR_WORKGROUP_ID_Z}) {
    SCOPED_TRACE(flag);
    prepared_ = saved;
    amdhsa::kernel_descriptor_t descriptor = {};
    std::memcpy(&descriptor, prepared_.data() + offset, sizeof(descriptor));
    descriptor.compute_pgm_rsrc2 &= ~flag;
    std::memcpy(prepared_.data() + offset, &descriptor, sizeof(descriptor));
    rehash();
    ASSERT_TRUE(
        match_image_facts(facts_, original_, prepared_, facts_.selection_profile, error_.emitter())
            .succeeded())
        << error_.message();
    EXPECT_TRUE(verify_artifact_images(facts_, original_, prepared_, error_.emitter()).failed());
    EXPECT_EQ(error_.message(), "selected trace changes the prepared workgroup ID inputs");
  }
}

TEST_F(ConSanWholeImageStructure, RecomputedHashesCannotHideUnsupportedSelectedPreloadSources) {
  ASSERT_NO_FATAL_FAILURE(bind_selected_preload());
  const std::vector<uint8_t> saved = original_;
  const uint64_t offset = facts_.entries.front().key;
  for (const uint32_t variant : {0u, 1u, 2u, 3u, 4u, 5u, 6u, 7u}) {
    SCOPED_TRACE(variant);
    original_ = saved;
    amdhsa::kernel_descriptor_t descriptor = {};
    std::memcpy(&descriptor, original_.data() + offset, sizeof(descriptor));
    if (variant == 0)
      RJ_AMDHSA_BITS_SET(descriptor.kernarg_preload, amdhsa::KERNARG_PRELOAD_SPEC_LENGTH, 1);
    if (variant == 1)
      RJ_AMDHSA_BITS_SET(descriptor.kernarg_preload, amdhsa::KERNARG_PRELOAD_SPEC_LENGTH, 32);
    if (variant == 2)
      RJ_AMDHSA_BITS_SET(descriptor.kernarg_preload, amdhsa::KERNARG_PRELOAD_SPEC_OFFSET, 3);
    if (variant == 3)
      set_kernel_descriptor_user_sgpr_count(IsaFamily::Cdna5, descriptor, 5);
    if (variant == 4)
      descriptor.kernel_code_properties |= amdhsa::KERNEL_CODE_PROPERTY_ENABLE_SGPR_DISPATCH_PTR;
    if (variant == 5)
      descriptor.compute_pgm_rsrc2 |= amdhsa::COMPUTE_PGM_RSRC2_ENABLE_SGPR_WORKGROUP_INFO;
    if (variant == 6)
      RJ_AMDHSA_BITS_SET(descriptor.compute_pgm_rsrc2,
                         amdhsa::COMPUTE_PGM_RSRC2_ENABLE_VGPR_WORKITEM_ID, 1);
    if (variant == 7)
      descriptor.compute_pgm_rsrc2 |= amdhsa::COMPUTE_PGM_RSRC2_ENABLE_PRIVATE_SEGMENT;
    std::memcpy(original_.data() + offset, &descriptor, sizeof(descriptor));
    bind_code_object_version(facts_.code_object_abi);
    ASSERT_TRUE(
        match_image_facts(facts_, original_, prepared_, facts_.selection_profile, error_.emitter())
            .succeeded())
        << error_.message();
    EXPECT_TRUE(verify_artifact_images(facts_, original_, prepared_, error_.emitter()).failed());
    EXPECT_NE(error_.message().find("selected kernarg preload"), std::string::npos);
  }
}

TEST_F(ConSanWholeImageStructure, SelectedPreloadRequiresExecutionTraceScope) {
  ASSERT_NO_FATAL_FAILURE(bind_selected_preload(false));
  ASSERT_TRUE(
      match_image_facts(facts_, original_, prepared_, facts_.selection_profile, error_.emitter())
          .succeeded())
      << error_.message();
  EXPECT_TRUE(verify_artifact_images(facts_, original_, prepared_, error_.emitter()).failed());
  EXPECT_NE(error_.message().find("selected kernarg preload"), std::string::npos);
}

TEST_F(ConSanWholeImageStructure, CodeObjectVersionsBindBothImagesAndNativeInventory) {
  for (const uint32_t abi : {3u, 4u, 5u, 6u}) {
    SCOPED_TRACE(abi);
    ASSERT_NO_FATAL_FAILURE(set_code_object_version(original_, abi));
    ASSERT_NO_FATAL_FAILURE(set_code_object_version(prepared_, abi));
    bind_code_object_version(abi);
    ASSERT_TRUE(validate_image_facts(facts_, error_.emitter()).succeeded()) << error_.message();
    EXPECT_TRUE(verify_artifact_images(facts_, original_, prepared_, error_.emitter()).succeeded())
        << error_.message();
    const FailureOr<NativeImageInventory> inventory =
        inspect_native_image(original_, "gfx1250", error_.emitter());
    ASSERT_TRUE(inventory.succeeded()) << error_.message();
    EXPECT_EQ(inventory.value().identity, facts_.original);
    ASSERT_EQ(inventory.value().entries.size(), facts_.entries.size());
    for (const ImageEntryFacts &entry : inventory.value().entries) {
      EXPECT_EQ(entry.disposition, EntryDisposition::Native);
      EXPECT_FALSE(entry.selected);
    }
  }
}

TEST_F(ConSanWholeImageStructure, NativeCatalogOwnsV6BindingsBeyondArtifactEntryAndNodeLimits) {
  std::vector<uint8_t> image = native_catalog(1093, ELFABIVERSION_AMDGPU_HSA_V6, 160000);
  EXPECT_TRUE(amdhsa::MetadataDocument::parse(image).failed());
  const FailureOr<amdhsa::MetadataDocument> document =
      amdhsa::MetadataDocument::parse(image, nullptr, 262144u);
  ASSERT_TRUE(document.succeeded());
  EXPECT_GT(document.value().node_count(), amdhsa::kDefaultMetadataNodeLimit);
  EXPECT_LE(document.value().node_count(), 262144u);
  const ImageIdentity identity = {.sha256 = digest(image), .bytes = image.size()};
  const FailureOr<NativeImageInventory> inventory =
      inspect_native_image(image, "gfx1250", error_.emitter());
  ASSERT_TRUE(inventory.succeeded()) << error_.message();
  image.clear();
  image.shrink_to_fit();
  EXPECT_EQ(inventory.value().identity, identity);
  ASSERT_EQ(inventory.value().entries.size(), 1093u);
  for (size_t index = 0; index < inventory.value().entries.size(); ++index) {
    const ImageEntryFacts &entry = inventory.value().entries[index];
    EXPECT_EQ(entry.binding.name, "catalog_" + std::to_string(index));
    EXPECT_EQ(entry.disposition, EntryDisposition::Native);
    EXPECT_FALSE(entry.selected);
  }
}

TEST_F(ConSanWholeImageStructure, NativeRecordsAreIndependentOfAggregateCatalogBudgets) {
  for (const uint32_t count : {4096u, 4097u}) {
    SCOPED_TRACE(count);
    const std::vector<uint8_t> image = native_catalog(count, ELFABIVERSION_AMDGPU_HSA_V6, 262144);
    EXPECT_TRUE(amdhsa::MetadataDocument::parse(image, nullptr, 262144).failed());
    const FailureOr<NativeImageInventory> inventory =
        inspect_native_image(image, "gfx1250", error_.emitter());
    ASSERT_TRUE(inventory.succeeded()) << error_.message();
    ASSERT_EQ(inventory.value().entries.size(), count);
    EXPECT_EQ(inventory.value().entries.back().binding.name,
              "catalog_" + std::to_string(count - 1));
    EXPECT_TRUE(inspect_preparation_input(image, "gfx1250", error_.emitter()).failed());
  }
  // Unrelated root fields are skipped, but every discarded value must still
  // be structurally valid, including the last byte of a large nested array.
  std::vector<uint8_t> image = native_catalog(1, ELFABIVERSION_AMDGPU_HSA_V6, 262144);
  ASSERT_TRUE(inspect_native_image(image, "gfx1250", error_.emitter()).succeeded());
  const FailureOr<amdhsa::MetadataDocument> document =
      amdhsa::MetadataDocument::parse(image, nullptr, image.size());
  ASSERT_TRUE(document.succeeded());
  const std::span<const uint8_t> payload = document.value().payload();
  ASSERT_EQ(payload.back(), 0xc0);
  image[(payload.data() - image.data()) + payload.size() - 1] = 0xc1;
  EXPECT_TRUE(inspect_native_image(image, "gfx1250", error_.emitter()).failed());
}

TEST_F(ConSanWholeImageStructure, UnusedLastNativeArgumentStillHasToFitTheKernargBlock) {
  const std::vector<uint8_t> image =
      native_catalog(4097, ELFABIVERSION_AMDGPU_HSA_V6, 0, 1250, /*invalid_last_argument=*/true);
  EXPECT_TRUE(inspect_native_image(image, "gfx1250", error_.emitter()).failed());
  EXPECT_EQ(error_.message(),
            "unsupported or inconsistent AMDHSA metadata/argument ABI for catalog_4096");
}

TEST_F(ConSanWholeImageStructure, NativeCatalogRejectsDuplicateMetadataNames) {
  std::vector<uint8_t> image = native_catalog(2);
  const FailureOr<amdhsa::MetadataDocument> document = amdhsa::MetadataDocument::parse(image);
  ASSERT_TRUE(document.succeeded());
  const amdhsa::MetadataValue *entries = document.value().root().field("amdhsa.kernels");
  ASSERT_NE(entries, nullptr);
  ASSERT_EQ(entries->array.size(), 2u);
  const amdhsa::MetadataValue *name = entries->array[1].field(".name");
  ASSERT_NE(name, nullptr);
  ASSERT_EQ(name->string, "catalog_1");
  const size_t offset = name->string.data() - reinterpret_cast<const char *>(image.data());
  image[offset + name->string.size() - 1] = '0';
  EXPECT_TRUE(inspect_native_image(image, "gfx1250", error_.emitter()).failed());
  EXPECT_EQ(error_.message(), "native metadata kernel inventory is invalid");
}

TEST_F(ConSanWholeImageStructure, IndexedMetadataReuseRequiresTheSameImage) {
  const std::vector<uint8_t> image = native_catalog(1);
  const std::vector<KernelDescriptorInfo> kernels = scan_kernel_descriptors(image, 256, 256, 1);
  ASSERT_EQ(kernels.size(), 1u);
  FailureOr<amdhsa::MetadataDocument> document = amdhsa::MetadataDocument::parse(image);
  ASSERT_TRUE(document.succeeded());
  FailureOr<ImageMetadata> indexed =
      ImageMetadata::index(std::move(document.value()), kImageEntryLimit);
  ASSERT_TRUE(indexed.succeeded());
  const ImageMetadata moved = std::move(indexed.value());
  EXPECT_TRUE(
      inspect_metadata(image, kernels.front(), moved, nullptr, MetadataPolicy::Native).succeeded());
  const std::vector<uint8_t> copy = image;
  EXPECT_TRUE(
      inspect_metadata(copy, kernels.front(), moved, nullptr, MetadataPolicy::Native).failed());
  EXPECT_TRUE(inspect_metadata(std::span<const uint8_t>(image).first(image.size() - 1),
                               kernels.front(), moved, nullptr, MetadataPolicy::Native)
                  .failed());
}

TEST_F(ConSanWholeImageStructure, NativeSiblingsCannotReuseTheLargerCatalogNodeBudget) {
  const std::vector<uint8_t> image = native_catalog(1, ELFABIVERSION_AMDGPU_HSA_V5, 70000);
  FailureOr<amdhsa::MetadataDocument> document =
      amdhsa::MetadataDocument::parse(image, nullptr, 262144u);
  ASSERT_TRUE(document.succeeded());
  ASSERT_GT(document.value().node_count(), amdhsa::kDefaultMetadataNodeLimit);
  const std::vector<KernelDescriptorInfo> kernels = scan_kernel_descriptors(image, 256, 256, 1);
  ASSERT_EQ(kernels.size(), 1u);
  const FailureOr<ImageMetadata> indexed =
      ImageMetadata::index(std::move(document.value()), kernels.size());
  ASSERT_TRUE(indexed.succeeded());
  EXPECT_TRUE(inspect_native_image(image, "gfx1250", error_.emitter()).succeeded())
      << error_.message();
  EXPECT_TRUE(
      inspect_metadata(image, kernels.front(), indexed.value(), nullptr, MetadataPolicy::Native)
          .failed());
  EXPECT_TRUE(inspect_metadata(image, kernels.front(), indexed.value()).failed());
}

TEST_F(ConSanWholeImageStructure, NativeCatalogMetadataPreservesCdnaNativeResourceBounds) {
  struct Resources {
    uint8_t sgprs;
    uint8_t vgprs;
    bool valid;
  };
  for (const uint32_t target : {942u, 950u}) {
    SCOPED_TRACE(target);
    for (const Resources resources :
         {Resources{0, 0, true}, Resources{16, 8, true}, Resources{17, 8, false}}) {
      SCOPED_TRACE(resources.sgprs);
      std::vector<uint8_t> image = native_catalog(1, ELFABIVERSION_AMDGPU_HSA_V6, 0, target);
      const std::vector<KernelDescriptorInfo> kernels = scan_kernel_descriptors(image, 256, 256, 1);
      ASSERT_EQ(kernels.size(), 1u);
      KernelDescriptorInfo kernel = kernels.front();
      // Sixteen total SGPRs and eight allocated VGPRs. The ordinary
      // accumulator boundary is four, which constrains selected entries only.
      RJ_AMDHSA_BITS_SET(kernel.descriptor.compute_pgm_rsrc1,
                         amdhsa::COMPUTE_PGM_RSRC1_GRANULATED_WAVEFRONT_SGPR_COUNT, 1);
      RJ_AMDHSA_BITS_SET(kernel.descriptor.compute_pgm_rsrc1,
                         amdhsa::COMPUTE_PGM_RSRC1_GRANULATED_WORKITEM_VGPR_COUNT, 0);
      RJ_AMDHSA_BITS_SET(kernel.descriptor.compute_pgm_rsrc3,
                         amdhsa::COMPUTE_PGM_RSRC3_GFX90A_ACCUM_OFFSET, 0);
      std::memcpy(image.data() + kernel.descriptor_file_offset, &kernel.descriptor,
                  sizeof(kernel.descriptor));
      const FailureOr<amdhsa::MetadataDocument> initial = amdhsa::MetadataDocument::parse(image);
      ASSERT_TRUE(initial.succeeded());
      const amdhsa::MetadataValue *entries = initial.value().root().field("amdhsa.kernels");
      ASSERT_NE(entries, nullptr);
      const size_t payload_offset = initial.value().payload().data() - image.data();
      for (const auto &[name, value] :
           {std::pair{".sgpr_count", resources.sgprs}, std::pair{".vgpr_count", resources.vgprs}}) {
        const amdhsa::MetadataValue *field = entries->array.front().field(name);
        ASSERT_NE(field, nullptr);
        ASSERT_EQ(field->integer_bytes, 0u);
        image[payload_offset + field->offset] = value;
      }
      EXPECT_EQ(inspect_metadata(image, kernel, nullptr, MetadataPolicy::Native).succeeded(),
                resources.valid);
      EXPECT_EQ(
          inspect_native_image(image, target_profile(target)->name, error_.emitter()).succeeded(),
          resources.valid)
          << error_.message();
      EXPECT_TRUE(inspect_metadata(image, kernel).failed());
    }
  }
}

TEST_F(ConSanWholeImageStructure, NativeV6StillRequiresMatchingVersionTargetAndFlags) {
  for (const uint32_t variant : {0u, 1u, 2u, 3u}) {
    SCOPED_TRACE(variant);
    std::vector<uint8_t> image = native_catalog(1);
    const FailureOr<amdhsa::MetadataDocument> document = amdhsa::MetadataDocument::parse(image);
    ASSERT_TRUE(document.succeeded());
    if (variant == 0) {
      const amdhsa::MetadataValue *version = document.value().root().field("amdhsa.version");
      ASSERT_NE(version, nullptr);
      const size_t offset = document.value().payload().data() - image.data();
      image[offset + version->array[1].offset] = 1;
    }
    if (variant == 1) {
      Elf64_Ehdr header = {};
      std::memcpy(&header, image.data(), sizeof(header));
      header.e_flags |= 0x1000;
      std::memcpy(image.data(), &header, sizeof(header));
    }
    if (variant == 2) {
      const amdhsa::MetadataValue *target = document.value().root().field("amdhsa.target");
      ASSERT_NE(target, nullptr);
      image[target->string.data() - reinterpret_cast<const char *>(image.data()) +
            target->string.size() - 1] = '1';
    }
    if (variant == 3) {
      const std::span<const uint8_t> payload = document.value().payload();
      const std::string_view key = "amdhsa.target";
      const std::span<const uint8_t>::iterator found =
          std::search(payload.begin(), payload.end(), key.begin(), key.end());
      ASSERT_NE(found, payload.end());
      const size_t offset = (payload.data() - image.data()) + (found - payload.begin());
      std::memcpy(image.data() + offset, "vendor.target", key.size());
    }
    EXPECT_TRUE(inspect_native_image(image, "gfx1250", error_.emitter()).failed());
  }
}

TEST_F(ConSanWholeImageStructure, NativeSiblingsCannotWidenArtifactMetadataKernelLimits) {
  const std::vector<uint8_t> catalog = native_catalog(1025, ELFABIVERSION_AMDGPU_HSA_V5);
  FailureOr<amdhsa::MetadataDocument> metadata = amdhsa::MetadataDocument::parse(catalog);
  ASSERT_TRUE(metadata.succeeded());
  const std::vector<KernelDescriptorInfo> kernels =
      scan_kernel_descriptors(catalog, 256, 1025 * 256, 1);
  ASSERT_EQ(kernels.size(), 1025u);
  const FailureOr<ImageMetadata> indexed =
      ImageMetadata::index(std::move(metadata.value()), kernels.size());
  ASSERT_TRUE(indexed.succeeded());
  EXPECT_TRUE(inspect_native_image(catalog, "gfx1250", error_.emitter()).succeeded())
      << error_.message();
  EXPECT_TRUE(
      inspect_metadata(catalog, kernels.front(), indexed.value(), nullptr, MetadataPolicy::Native)
          .failed());
  Elf64_Ehdr catalog_header = {};
  std::memcpy(&catalog_header, catalog.data(), sizeof(catalog_header));
  const std::optional<std::vector<Elf64_Shdr>> catalog_sections = read_elf_table<Elf64_Shdr>(
      catalog, catalog_header.e_shoff, catalog_header.e_shnum, catalog_header.e_shentsize);
  ASSERT_TRUE(catalog_sections);
  const Elf64_Shdr &note = catalog_sections->back();
  for (std::vector<uint8_t> *image : {&original_, &prepared_}) {
    Elf64_Ehdr header = {};
    std::memcpy(&header, image->data(), sizeof(header));
    const std::optional<std::vector<Elf64_Shdr>> sections =
        read_elf_table<Elf64_Shdr>(*image, header.e_shoff, header.e_shnum, header.e_shentsize);
    ASSERT_TRUE(sections);
    bool replaced = false;
    for (size_t index = 0; index < sections->size(); ++index) {
      Elf64_Shdr section = (*sections)[index];
      if (section.sh_type != SHT_NOTE)
        continue;
      section.sh_offset = image->size();
      section.sh_size = note.sh_size;
      section.sh_flags = 0;
      section.sh_addr = 0;
      image->insert(image->end(), catalog.begin() + note.sh_offset,
                    catalog.begin() + note.sh_offset + note.sh_size);
      std::memcpy(image->data() + header.e_shoff + index * sizeof(section), &section,
                  sizeof(section));
      replaced = true;
    }
    ASSERT_TRUE(replaced);
  }
  bind_code_object_version(5);
  ASSERT_EQ(facts_.entries.back().disposition, EntryDisposition::Native);
  ASSERT_TRUE(
      match_image_facts(facts_, original_, prepared_, facts_.selection_profile, error_.emitter())
          .succeeded())
      << error_.message();
  EXPECT_TRUE(verify_artifact_images(facts_, original_, prepared_, error_.emitter()).failed());
  EXPECT_EQ(error_.message(), "artifact metadata inventory differs from facts");
}

TEST_F(ConSanWholeImageStructure, UnspecifiedDescriptorKernargsUseMetadataAndPreserveRawBytes) {
  for (const uint32_t abi : {4u, 5u, 6u}) {
    SCOPED_TRACE(abi);
    ASSERT_NO_FATAL_FAILURE(set_code_object_version(original_, abi));
    ASSERT_NO_FATAL_FAILURE(set_code_object_version(prepared_, abi));
    ASSERT_NO_FATAL_FAILURE(leave_original_kernarg_sizes_unspecified());
    bind_code_object_version(abi);
    const std::vector<uint8_t> original = original_;
    const std::vector<uint8_t> prepared = prepared_;
    ASSERT_TRUE(verify_artifact_images(facts_, original_, prepared_, error_.emitter()).succeeded())
        << error_.message();
    const FailureOr<NativeImageInventory> inventory =
        inspect_native_image(original_, "gfx1250", error_.emitter());
    ASSERT_TRUE(inventory.succeeded()) << error_.message();
    ASSERT_EQ(inventory.value().entries.size(), facts_.entries.size());
    for (size_t index = 0; index < facts_.entries.size(); ++index) {
      const ImageEntryFacts &entry = facts_.entries[index];
      EXPECT_EQ(inventory.value().entries[index].binding.original_kernarg_bytes,
                entry.binding.original_kernarg_bytes);
      EXPECT_NE(inventory.value().entries[index].binding.original_kernarg_bytes, 0u);
    }
    EXPECT_EQ(original_, original);
    EXPECT_EQ(prepared_, prepared);
  }
}

TEST_F(ConSanWholeImageStructure, UnspecifiedDescriptorCannotHideWrongKernargBindingFacts) {
  ASSERT_NO_FATAL_FAILURE(leave_original_kernarg_sizes_unspecified());
  bind_code_object_version(5);
  ASSERT_TRUE(verify_artifact_images(facts_, original_, prepared_, error_.emitter()).succeeded())
      << error_.message();
  facts_.entries.back().binding.original_kernarg_bytes += 8;
  ASSERT_TRUE(
      match_image_facts(facts_, original_, prepared_, facts_.selection_profile).succeeded());
  EXPECT_TRUE(verify_artifact_images(facts_, original_, prepared_, error_.emitter()).failed());
  EXPECT_EQ(error_.message(), "artifact kernarg metadata differs from its binding facts");
}

TEST_F(ConSanWholeImageStructure, PreparedSelectedDescriptorRequiresExplicitWrapperSize) {
  ASSERT_NO_FATAL_FAILURE(leave_original_kernarg_sizes_unspecified());
  bind_code_object_version(5);
  ASSERT_TRUE(verify_artifact_images(facts_, original_, prepared_, error_.emitter()).succeeded())
      << error_.message();
  const ImageEntryFacts &selected = facts_.entries.front();
  ASSERT_EQ(selected.disposition, EntryDisposition::Selected);
  ASSERT_NO_FATAL_FAILURE(
      set_descriptor_kernarg_size(prepared_, selected.binding.prepared_descriptor_offset, 0));
  rehash();
  ASSERT_TRUE(
      match_image_facts(facts_, original_, prepared_, facts_.selection_profile).succeeded());
  EXPECT_TRUE(verify_artifact_images(facts_, original_, prepared_, error_.emitter()).failed());
  EXPECT_EQ(error_.message(),
            "artifact prepared descriptor does not declare its kernarg wrapper size");
}

TEST_F(ConSanWholeImageStructure, NonzeroDescriptorKernargsStillMustMatchRequiredMetadata) {
  for (const uint32_t abi : {4u, 5u, 6u}) {
    SCOPED_TRACE(abi);
    ASSERT_NO_FATAL_FAILURE(set_code_object_version(original_, abi));
    ASSERT_NO_FATAL_FAILURE(set_code_object_version(prepared_, abi));
    ASSERT_NO_FATAL_FAILURE(leave_original_kernarg_sizes_unspecified());
    bind_code_object_version(abi);
    ASSERT_TRUE(verify_artifact_images(facts_, original_, prepared_, error_.emitter()).succeeded())
        << error_.message();
    const ImageEntryFacts &entry = facts_.entries.back();
    ASSERT_NO_FATAL_FAILURE(set_descriptor_kernarg_size(original_, entry.key,
                                                        entry.binding.original_kernarg_bytes + 8));
    bind_code_object_version(abi);
    EXPECT_TRUE(inspect_native_image(original_, "gfx1250", error_.emitter()).failed());
    EXPECT_NE(error_.message().find("metadata"), std::string::npos);
    ASSERT_TRUE(
        match_image_facts(facts_, original_, prepared_, facts_.selection_profile).succeeded());
    EXPECT_TRUE(verify_artifact_images(facts_, original_, prepared_, error_.emitter()).failed());
  }
}

TEST_F(ConSanWholeImageStructure, RecomputedHashesCannotHideOriginalOrPreparedAbiMismatch) {
  for (const uint32_t abi : {3u, 4u, 5u, 6u}) {
    SCOPED_TRACE(abi);
    ASSERT_NO_FATAL_FAILURE(set_code_object_version(original_, abi));
    ASSERT_NO_FATAL_FAILURE(set_code_object_version(prepared_, abi));
    bind_code_object_version(abi);
    ASSERT_TRUE(verify_artifact_images(facts_, original_, prepared_, error_.emitter()).succeeded())
        << error_.message();
    for (const bool original : {true, false}) {
      SCOPED_TRACE(original);
      std::vector<uint8_t> &image = original ? original_ : prepared_;
      ASSERT_NO_FATAL_FAILURE(set_code_object_version(image, abi == 4 ? 5 : 4));
      bind_code_object_version(abi);
      ASSERT_TRUE(
          match_image_facts(facts_, original_, prepared_, facts_.selection_profile).succeeded());
      EXPECT_TRUE(verify_artifact_images(facts_, original_, prepared_, error_.emitter()).failed());
      EXPECT_EQ(error_.message(), "artifact ELF target, ABI or tables are inconsistent");
      ASSERT_NO_FATAL_FAILURE(set_code_object_version(image, abi));
      bind_code_object_version(abi);
    }
  }
}

TEST_F(ConSanWholeImageStructure, UnsupportedElfAbiCannotEnterArtifactOrNativeInventory) {
  for (const uint8_t abi : {uint8_t{0}, uint8_t{5}, uint8_t{255}}) {
    SCOPED_TRACE(abi);
    original_[EI_ABIVERSION] = abi;
    bind_code_object_version(5);
    ASSERT_TRUE(
        match_image_facts(facts_, original_, prepared_, facts_.selection_profile).succeeded());
    EXPECT_TRUE(verify_artifact_images(facts_, original_, prepared_, error_.emitter()).failed());
    EXPECT_EQ(error_.message(), "artifact ELF target, ABI or tables are inconsistent");
    EXPECT_TRUE(inspect_native_image(original_, "gfx1250", error_.emitter()).failed());
    EXPECT_EQ(error_.message(), "unsupported native code-object ABI");
  }
}

TEST_F(ConSanWholeImageStructure, V6GenericVersionCannotEnterConcreteArtifactsOrNativeInventory) {
  ASSERT_NO_FATAL_FAILURE(set_code_object_version(original_, 6));
  ASSERT_NO_FATAL_FAILURE(set_code_object_version(prepared_, 6));
  bind_code_object_version(6);
  for (const bool original : {true, false}) {
    SCOPED_TRACE(original);
    std::vector<uint8_t> &image = original ? original_ : prepared_;
    Elf64_Ehdr header = {};
    std::memcpy(&header, image.data(), sizeof(header));
    const uint32_t flags = header.e_flags;
    header.e_flags |= uint32_t{1} << 24;
    std::memcpy(image.data(), &header, sizeof(header));
    bind_code_object_version(6);
    ASSERT_TRUE(
        match_image_facts(facts_, original_, prepared_, facts_.selection_profile).succeeded());
    EXPECT_TRUE(verify_artifact_images(facts_, original_, prepared_, error_.emitter()).failed());
    if (original) {
      EXPECT_TRUE(inspect_native_image(original_, "gfx1250", error_.emitter()).failed());
    }
    header.e_flags = flags;
    std::memcpy(image.data(), &header, sizeof(header));
    bind_code_object_version(6);
  }
}

TEST_F(ConSanWholeImageStructure, NativeInventoryPreservesCompilerAbiWithoutSelectedCoverage) {
  const std::filesystem::path path =
      std::filesystem::path(CONSAN_MULTI_ENTRY_FIXTURE).parent_path() / "multi-entry-abi.hsaco";
  std::ifstream input(path, std::ios::binary);
  const std::vector<uint8_t> original = {std::istreambuf_iterator<char>(input),
                                         std::istreambuf_iterator<char>()};
  ASSERT_FALSE(original.empty());
  const FailureOr<NativeImageInventory> inventory =
      inspect_native_image(original, "gfx1250", error_.emitter());
  ASSERT_TRUE(inventory.succeeded()) << error_.message();
  EXPECT_EQ(inventory.value().identity.sha256, digest(original));
  EXPECT_EQ(inventory.value().identity.bytes, original.size());
  ASSERT_EQ(inventory.value().entries.size(), 3u);
  for (const ImageEntryFacts &entry : inventory.value().entries) {
    EXPECT_EQ(entry.disposition, EntryDisposition::Native);
    EXPECT_FALSE(entry.selected);
  }
  const EntryFacts &native = inventory.value().entries.back().binding;
  EXPECT_EQ(native.kernarg_alignment, 32u);
  EXPECT_EQ(native.original_private_bytes, 68u);
  EXPECT_EQ(native.prepared_private_bytes, 68u);
  EXPECT_EQ(native.required_workgroup_size, (std::array<uint32_t, 3>{32, 2, 1}));
  EXPECT_TRUE(inspect_native_image(original, "gfx1100", error_.emitter()).failed());
  KernelDescriptorInfo kernel = {.descriptor_file_offset = native.original_descriptor_offset,
                                 .kernel_name = native.name,
                                 .entry_text_offset = native.original_entry_offset,
                                 .descriptor = {}};
  std::memcpy(&kernel.descriptor, original.data() + kernel.descriptor_file_offset,
              sizeof(kernel.descriptor));
  EXPECT_TRUE(inspect_metadata(original, kernel).failed());
  EXPECT_TRUE(inspect_metadata(original, kernel, nullptr, MetadataPolicy::Native).succeeded());
  std::vector<uint8_t> invalid = original;
  const FailureOr<amdhsa::MetadataDocument> metadata = amdhsa::MetadataDocument::parse(invalid);
  ASSERT_TRUE(metadata.succeeded());
  const amdhsa::MetadataValue *entries = metadata.value().root().field("amdhsa.kernels");
  ASSERT_NE(entries, nullptr);
  const amdhsa::MetadataValue *vgprs = entries->array.back().field(".vgpr_count");
  ASSERT_NE(vgprs, nullptr);
  ASSERT_EQ(vgprs->integer_bytes, 0u);
  const size_t payload_offset = metadata.value().payload().data() - invalid.data();
  invalid[payload_offset + vgprs->offset] = 127;
  EXPECT_TRUE(inspect_native_image(invalid, "gfx1250", error_.emitter()).failed());
}

TEST_F(ConSanWholeImageStructure, RecomputedHashCannotHideNativeBodyOrDescriptorMutation) {
  const std::vector<uint8_t> saved = prepared_;
  const ImageEntryFacts &native = facts_.entries.back();
  prepared_[text_.sh_offset + native.binding.prepared_entry_offset] ^= 1;
  rehash();
  EXPECT_TRUE(verify_artifact_images(facts_, original_, prepared_, error_.emitter()).failed());
  EXPECT_NE(error_.message().find("native entry body"), std::string::npos);
  prepared_ = saved;
  prepared_[native.binding.prepared_descriptor_offset + 49] ^= 0x80;
  rehash();
  EXPECT_TRUE(verify_artifact_images(facts_, original_, prepared_, error_.emitter()).failed());
  EXPECT_NE(error_.message().find("native descriptor"), std::string::npos);
}

class ConSanArtifact : public ::testing::Test {
protected:
  void SetUp() override {
    std::ifstream file(CONSAN_ORIGINAL_FIXTURE, std::ios::binary);
    original_ = {std::istreambuf_iterator<char>(file), std::istreambuf_iterator<char>()};
    ASSERT_FALSE(original_.empty());
    std::ifstream facts_file(std::filesystem::path(CONSAN_ARTIFACT_FIXTURE) / "facts.bin",
                             std::ios::binary);
    const std::vector<uint8_t> facts_bytes = {std::istreambuf_iterator<char>(facts_file),
                                              std::istreambuf_iterator<char>()};
    const FailureOr<ImageFacts> facts = decode_image_facts(facts_bytes, error_.emitter());
    ASSERT_TRUE(facts.succeeded()) << error_.message();
    profile_ = facts.value().selection_profile;
    FailureOr<LoadedArtifact> loaded =
        load_artifact(CONSAN_ARTIFACT_FIXTURE, original_, "gfx1100", profile_, error_.emitter());
    ASSERT_TRUE(loaded.succeeded()) << error_.message();
    artifact_ = std::move(loaded.value());
  }
  Manifest &manifest() { return *artifact_.facts.entries.front().selected; }
  void rehash() {
    manifest().prepared.sha256 = digest(artifact_.prepared);
    artifact_.facts.prepared = manifest().prepared;
  }
  std::vector<uint8_t> original_;
  LoadedArtifact artifact_;
  util::StringDiagnostic error_;
  Digest profile_{};
};

TEST_F(ConSanArtifact, SeparatePreparationProcessProducesLoadableOwningFactsAndImages) {
  EXPECT_TRUE(verify_artifact_images(manifest(), original_, artifact_.prepared, error_.emitter())
                  .succeeded())
      << error_.message();
  EXPECT_EQ(manifest().original.sha256, digest(original_));
  EXPECT_EQ(manifest().prepared.sha256, digest(artifact_.prepared));
  EXPECT_EQ(manifest().sites.size(), 2u);
  EXPECT_GT(manifest().entry.prepared_sgprs, 0u);
  EXPECT_LE(manifest().entry.prepared_sgprs, REGISTER_SET_ALLOCATABLE_SGPRS);
  EXPECT_GT(manifest().entry.prepared_vgprs, 0u);
  EXPECT_LE(manifest().entry.prepared_vgprs, 256u);
}

TEST_F(ConSanArtifact, ReboundWorkgroupInputCannotBypassWholeImageDescriptorVerification) {
  ImageEntryFacts &entry = artifact_.facts.entries.front();
  entry.binding.workgroup_id_scalar =
      entry.binding.workgroup_id_scalar == UINT32_MAX ? 15 : UINT32_MAX;
  entry.selected->entry = entry.binding;
  ASSERT_TRUE(validate_image_facts(artifact_.facts, error_.emitter()).succeeded())
      << error_.message();
  EXPECT_TRUE(
      verify_artifact_images(artifact_.facts, original_, artifact_.prepared, error_.emitter())
          .failed());
  EXPECT_NE(error_.message().find("workgroup-X input"), std::string::npos);
}

TEST_F(ConSanArtifact, MismatchedOriginalAndAgentFailWithoutACompilerFallback) {
  EXPECT_TRUE(
      load_artifact(CONSAN_ARTIFACT_FIXTURE, original_, "gfx1201", profile_, error_.emitter())
          .failed());
  EXPECT_NE(error_.message().find("concrete agent differs"), std::string::npos);
  original_.back() ^= 1;
  EXPECT_TRUE(
      load_artifact(CONSAN_ARTIFACT_FIXTURE, original_, "gfx1100", profile_, error_.emitter())
          .failed());
  EXPECT_EQ(error_.message(), "image or configured selection identity mismatch");
  EXPECT_TRUE(load_artifact(std::filesystem::path(CONSAN_ARTIFACT_FIXTURE) / "missing", original_,
                            "gfx1100", profile_, error_.emitter())
                  .failed());
}

TEST_F(ConSanArtifact, IndependentlyConfiguredWrongSelectionIsRejected) {
  Digest wrong = profile_;
  wrong[0] ^= 1;
  EXPECT_TRUE(load_artifact(CONSAN_ARTIFACT_FIXTURE, original_, "gfx1100", wrong, error_.emitter())
                  .failed());
  EXPECT_EQ(error_.message(), "configured selection profile differs from artifact");
  EXPECT_NE(error_.message().find("selection profile"), std::string::npos);
}

TEST_F(ConSanArtifact, WholeImageFactsCannotRebindAnEntryOrHideTheInventory) {
  const ImageFacts saved = artifact_.facts;
  artifact_.facts.entries.front().binding.name = "rebound";
  EXPECT_TRUE(
      verify_artifact_images(artifact_.facts, original_, artifact_.prepared, error_.emitter())
          .failed());
  artifact_.facts = saved;
  artifact_.facts.entries.clear();
  EXPECT_TRUE(
      verify_artifact_images(artifact_.facts, original_, artifact_.prepared, error_.emitter())
          .failed());
}

TEST_F(ConSanArtifact, DescriptorDiscoveryDeduplicationCannotHideAnExtraAlias) {
  std::vector<uint8_t> &image = artifact_.prepared;
  Elf64_Ehdr header = {};
  std::memcpy(&header, image.data(), sizeof(header));
  std::optional<std::vector<Elf64_Shdr>> sections =
      read_elf_table<Elf64_Shdr>(image, header.e_shoff, header.e_shnum, header.e_shentsize);
  ASSERT_TRUE(sections);
  bool added = false;
  for (Elf64_Shdr &section : *sections) {
    if (section.sh_type != SHT_SYMTAB) {
      continue;
    }
    std::optional<std::vector<Elf64_Sym>> symbols = read_elf_table<Elf64_Sym>(
        image, section.sh_offset, section.sh_size / sizeof(Elf64_Sym), section.sh_entsize);
    ASSERT_TRUE(symbols);
    Elf64_Shdr &strings = (*sections)[section.sh_link];
    const std::vector<uint8_t> saved_strings(image.begin() + strings.sh_offset,
                                             image.begin() + strings.sh_offset + strings.sh_size);
    Elf64_Sym alias = {};
    for (const Elf64_Sym &symbol : *symbols) {
      if (symbol.st_size == 64 && elf_symbol_type(symbol.st_info) == kElfSymbolTypeObject &&
          elf_symbol_bind(symbol.st_info) == kElfSymbolBindGlobal) {
        alias = symbol;
      }
    }
    ASSERT_EQ(alias.st_size, 64u);
    alias.st_name = saved_strings.size();
    constexpr std::string_view kAlias = "unexpected_alias.kd";
    strings.sh_offset = image.size();
    image.insert(image.end(), saved_strings.begin(), saved_strings.end());
    image.insert(image.end(), kAlias.begin(), kAlias.end());
    image.push_back(0);
    strings.sh_size = saved_strings.size() + kAlias.size() + 1;
    symbols->push_back(alias);
    section.sh_offset = image.size();
    section.sh_size = symbols->size() * sizeof(Elf64_Sym);
    image.resize(image.size() + section.sh_size);
    std::memcpy(image.data() + section.sh_offset, symbols->data(), section.sh_size);
    added = true;
    break;
  }
  ASSERT_TRUE(added);
  header.e_shoff = image.size();
  image.resize(image.size() + sections->size() * sizeof(Elf64_Shdr));
  std::memcpy(image.data() + header.e_shoff, sections->data(),
              sections->size() * sizeof(Elf64_Shdr));
  std::memcpy(image.data(), &header, sizeof(header));
  manifest().prepared.bytes = image.size();
  rehash();
  EXPECT_TRUE(verify_artifact_images(manifest(), original_, image, error_.emitter()).failed());
  EXPECT_NE(error_.message().find("alias"), std::string::npos);
}

TEST_F(ConSanArtifact, ChecksummedArtifactCannotLieAboutItsMetadataResources) {
  ++manifest().entry.prepared_sgprs;
  ASSERT_TRUE(match_images(manifest(), original_, artifact_.prepared).succeeded());
  EXPECT_TRUE(
      verify_artifact_images(manifest(), original_, artifact_.prepared, error_.emitter()).failed());
  EXPECT_NE(error_.message().find("metadata resources"), std::string::npos);
}

TEST_F(ConSanArtifact, RecomputedImageDigestCannotHideAnInvalidDescriptorOrElfExtent) {
  std::vector<uint8_t> &image = artifact_.prepared;
  const size_t descriptor = manifest().entry.prepared_descriptor_offset;
  // The first descriptor dword is the LDS extent. A valid hash cannot make
  // this disagree with its owning facts, even before HSA sees the image.
  image[descriptor] ^= 16;
  rehash();
  ASSERT_TRUE(match_images(manifest(), original_, image).succeeded());
  EXPECT_TRUE(verify_artifact_images(manifest(), original_, image, error_.emitter()).failed());
  EXPECT_NE(error_.message().find("descriptor"), std::string::npos);
  image[descriptor] ^= 16;
  Elf64_Ehdr header{};
  std::memcpy(&header, image.data(), sizeof(header));
  header.e_phoff = UINT64_MAX;
  std::memcpy(image.data(), &header, sizeof(header));
  rehash();
  EXPECT_TRUE(verify_artifact_images(manifest(), original_, image, error_.emitter()).failed());
  EXPECT_NE(error_.message().find("tables"), std::string::npos);
}

TEST_F(ConSanArtifact, UnalignedElfTablesRemainReadableWithoutRelaxingEntrySizes) {
  std::vector<uint8_t> &image = artifact_.prepared;
  Elf64_Ehdr header{};
  std::memcpy(&header, image.data(), sizeof(header));
  const std::optional<std::vector<Elf64_Shdr>> sections =
      read_elf_table<Elf64_Shdr>(image, header.e_shoff, header.e_shnum, header.e_shentsize);
  const std::optional<std::vector<Elf64_Phdr>> segments =
      read_elf_table<Elf64_Phdr>(image, header.e_phoff, header.e_phnum, header.e_phentsize);
  ASSERT_TRUE(sections && segments);
  while (image.size() % 8 != 1) {
    image.push_back(0);
  }
  header.e_shoff = image.size();
  image.resize(image.size() + sections->size() * sizeof(Elf64_Shdr));
  std::memcpy(image.data() + header.e_shoff, sections->data(),
              sections->size() * sizeof(Elf64_Shdr));
  ASSERT_EQ(image.size() % 8, 1u);
  header.e_phoff = image.size();
  image.resize(image.size() + segments->size() * sizeof(Elf64_Phdr));
  std::memcpy(image.data() + header.e_phoff, segments->data(),
              segments->size() * sizeof(Elf64_Phdr));
  std::memcpy(image.data(), &header, sizeof(header));
  manifest().prepared.bytes = image.size();
  rehash();
  ASSERT_TRUE(verify_artifact_images(manifest(), original_, image, error_.emitter()).succeeded())
      << error_.message();
  for (const bool section_table : {true, false}) {
    Elf64_Ehdr invalid = header;
    if (section_table) {
      invalid.e_shentsize += 8;
    } else {
      invalid.e_phentsize += 8;
    }
    std::memcpy(image.data(), &invalid, sizeof(invalid));
    rehash();
    EXPECT_TRUE(verify_artifact_images(manifest(), original_, image, error_.emitter()).failed());
    EXPECT_EQ(error_.message(), "artifact ELF target, ABI or tables are inconsistent");
  }
}

TEST_F(ConSanArtifact, ChecksummedEntryCoverageCannotSubstituteForTheWholeExecutableText) {
  const std::vector<uint8_t> saved = artifact_.prepared;
  for (const uint64_t retained_after_entry : {4u, 8u, 128u}) {
    artifact_.prepared = saved;
    std::vector<uint8_t> &image = artifact_.prepared;
    Elf64_Ehdr header{};
    std::memcpy(&header, image.data(), sizeof(header));
    bool shortened = false;
    for (size_t index = 0; index < header.e_phnum; ++index) {
      const size_t offset = header.e_phoff + index * sizeof(Elf64_Phdr);
      Elf64_Phdr segment{};
      std::memcpy(&segment, image.data() + offset, sizeof(segment));
      if (segment.p_type != PT_LOAD || (segment.p_flags & PF_X) == 0) {
        continue;
      }
      segment.p_filesz = manifest().entry.prepared_entry_offset + retained_after_entry;
      ASSERT_LT(segment.p_filesz, segment.p_memsz);
      // Keep the remaining memory extent: zero-filled executable memory is
      // not a substitute for the required instruction bytes in the file.
      std::memcpy(image.data() + offset, &segment, sizeof(segment));
      shortened = true;
    }
    ASSERT_TRUE(shortened);
    rehash();
    ASSERT_TRUE(match_images(manifest(), original_, image).succeeded());
    EXPECT_TRUE(verify_artifact_images(manifest(), original_, image, error_.emitter()).failed())
        << "accepted only " << retained_after_entry << " bytes after entry";
    EXPECT_NE(error_.message().find("executable .text"), std::string::npos);
  }
}

} // namespace
} // namespace rocjitsu::consan
