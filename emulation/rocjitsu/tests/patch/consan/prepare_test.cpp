// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#include "../../amdhsa_metadata_test_util.h"
#include "rocjitsu/isa/isa_family.h"
#include "target_fixture.h"

#include "rocjitsu/code/amdgpu_elf.h"
#include "rocjitsu/code/amdhsa_metadata.h"
#include "rocjitsu/code/basic_block.h"
#include "rocjitsu/code/builders/instruction_builder.h"
#include "rocjitsu/code/consan/encoding.h"
#include "rocjitsu/code/consan/image/artifact.h"
#include "rocjitsu/code/consan/image/metadata.h"
#include "rocjitsu/code/patch/code_object_patcher.h"
#include "rocjitsu/code/patch/consan/prepare.h"
#include "rocjitsu/code/patch/consan/probes.h"
#include "rocjitsu/code/patch/fault_injection/drop_barrier.h"
#include "rocjitsu/code/patch/probe_symbol.h"
#include "rocjitsu/isa/decoder.h"
#include "rocjitsu/isa/instruction.h"
#include "rocjitsu/isa/register_set.h"
#include "rocjitsu/isa/target_registry.h"
#include "util/diagnostic.h"
#include "util/log.h"

#include <gtest/gtest.h>

#include <algorithm>
#include <cstddef>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iterator>
#include <string>

namespace rocjitsu::consan {
namespace {

struct KernelMetadataField {
  std::string_view kernel;
  std::string_view name;
  std::span<const uint8_t> encoding;
};

// Build synthetic metadata variants without changing fixture files.
std::vector<uint8_t> metadata_variant(const std::vector<uint8_t> &original, uint8_t abi,
                                      uint8_t metadata_minor, bool omit_target = false,
                                      std::string_view address_space = {},
                                      KernelMetadataField added_field = {}) {
  const FailureOr<amdhsa::MetadataDocument> document = amdhsa::MetadataDocument::parse(original);
  if (document.failed())
    return {};
  const amdhsa::MetadataValue *version = document.value().root().field("amdhsa.version");
  const amdhsa::MetadataValue *kernels = document.value().root().field("amdhsa.kernels");
  if (version == nullptr || version->array.size() != 2 || version->array[1].integer_bytes != 0 ||
      kernels == nullptr)
    return {};
  const std::span<const uint8_t> source_payload = document.value().payload();
  std::vector<uint8_t> payload(source_payload.begin(), source_payload.end());
  payload[version->array[1].offset] = metadata_minor;
  if (omit_target) {
    constexpr std::string_view key = "amdhsa.target";
    constexpr std::string_view vendor_key = "vendor.target";
    const std::vector<uint8_t>::iterator found =
        std::search(payload.begin(), payload.end(), key.begin(), key.end());
    if (found == payload.end())
      return {};
    std::copy(vendor_key.begin(), vendor_key.end(), found);
  }
  if (!address_space.empty()) {
    std::vector<const amdhsa::MetadataValue *> spaces;
    for (const amdhsa::MetadataValue &kernel : kernels->array) {
      const amdhsa::MetadataValue *arguments = kernel.field(".args");
      if (arguments == nullptr)
        return {};
      for (const amdhsa::MetadataValue &argument : arguments->array)
        if (argument.text_field_is(".value_kind", "global_buffer")) {
          const amdhsa::MetadataValue *space = argument.field(".address_space");
          if (space == nullptr || space->kind != amdhsa::MetadataValue::Kind::String ||
              space->string.size() >= 32 || address_space.size() >= 32)
            return {};
          spaces.push_back(space);
        }
    }
    std::ranges::sort(spaces, std::greater{}, &amdhsa::MetadataValue::offset);
    for (const amdhsa::MetadataValue *space : spaces) {
      const size_t offset = space->offset;
      if (payload[offset] != (0xa0u | space->string.size()))
        return {};
      payload.erase(payload.begin() + offset, payload.begin() + offset + 1 + space->string.size());
      payload.insert(payload.begin() + offset, address_space.begin(), address_space.end());
      payload.insert(payload.begin() + offset, static_cast<uint8_t>(0xa0u | address_space.size()));
    }
  }
  if (!added_field.kernel.empty()) {
    // Inserting a field relies on offsets from the original kernel map.
    if (!address_space.empty())
      return {};
    const amdhsa::MetadataValue *entry = nullptr;
    for (const amdhsa::MetadataValue &kernel : kernels->array)
      if (kernel.text_field_is(".name", added_field.kernel))
        entry = &kernel;
    if (entry == nullptr || entry->map.size() >= 65535)
      return {};
    const size_t offset = entry->offset;
    const size_t header_bytes = (payload[offset] & 0xf0) == 0x80 ? 1 : 3;
    if (header_bytes == 3 && payload[offset] != 0xde)
      return {};
    const size_t fields = entry->map.size() + 1;
    std::vector<uint8_t> prefix;
    if (fields < 16)
      prefix.push_back(static_cast<uint8_t>(0x80 | fields));
    else
      prefix = {0xde, static_cast<uint8_t>(fields >> 8), static_cast<uint8_t>(fields)};
    ::rocjitsu::test::append_metadata_text(prefix, added_field.name);
    prefix.insert(prefix.end(), added_field.encoding.begin(), added_field.encoding.end());
    payload.erase(payload.begin() + offset, payload.begin() + offset + header_bytes);
    payload.insert(payload.begin() + offset, prefix.begin(), prefix.end());
  }
  std::vector<uint8_t> image = original;
  Elf64_Ehdr header = {};
  std::memcpy(&header, image.data(), sizeof(header));
  const size_t payload_offset = source_payload.data() - original.data();
  bool replaced = false;
  for (size_t index = 0; index < header.e_shnum; ++index) {
    const size_t offset = header.e_shoff + index * header.e_shentsize;
    Elf64_Shdr section = {};
    std::memcpy(&section, image.data() + offset, sizeof(section));
    if (section.sh_type == SHT_NOTE && section.sh_offset <= payload_offset &&
        payload_offset - section.sh_offset < section.sh_size) {
      section.sh_type = SHT_PROGBITS;
      std::memcpy(image.data() + offset, &section, sizeof(section));
      replaced = true;
    }
  }
  if (!replaced)
    return {};
  image[EI_ABIVERSION] = abi;
  image = ::rocjitsu::test::with_metadata_note(image, payload);
  if (image.empty())
    return {};
  std::memcpy(&header, image.data(), sizeof(header));
  Elf64_Shdr note = {};
  std::memcpy(&note, image.data() + header.e_shoff + (header.e_shnum - 1) * header.e_shentsize,
              sizeof(note));
  // Keep a loader's PT_NOTE view consistent with the replaced section note.
  for (size_t index = 0; index < header.e_phnum; ++index) {
    const size_t offset = header.e_phoff + index * header.e_phentsize;
    Elf64_Phdr segment = {};
    std::memcpy(&segment, image.data() + offset, sizeof(segment));
    if (segment.p_type == PT_NOTE && segment.p_offset <= payload_offset &&
        payload_offset - segment.p_offset < segment.p_filesz) {
      segment.p_offset = note.sh_offset;
      segment.p_filesz = note.sh_size;
      segment.p_memsz = note.sh_size;
      segment.p_vaddr = 0;
      segment.p_paddr = 0;
      std::memcpy(image.data() + offset, &segment, sizeof(segment));
    }
  }
  return image;
}

std::vector<uint8_t> unspecified_kernarg_sizes(std::vector<uint8_t> image) {
  const AmdGpuCodeObject object(image.data(), image.size());
  if (!object.is_valid() || object.text_sections().size() != 1)
    return {};
  const Section *text = object.text_sections().front();
  const std::vector<KernelDescriptorInfo> kernels =
      scan_kernel_descriptors(image, text->sectionOffset(), text->size());
  if (kernels.empty())
    return {};
  for (const KernelDescriptorInfo &kernel : kernels) {
    amdhsa::kernel_descriptor_t descriptor = kernel.descriptor;
    descriptor.kernarg_size = 0;
    std::memcpy(image.data() + kernel.descriptor_file_offset, &descriptor, sizeof(descriptor));
  }
  return image;
}

#ifdef CONSAN_FIXTURE_DIR
TEST(ConSanPublication, UsesMetadataExtentForUnspecifiedKernargSize) {
  const std::vector<uint8_t> original = unspecified_kernarg_sizes(
      test::read_fixture(test::target_fixture_path({"gfx1250", 32}, "publication")));
  ASSERT_FALSE(original.empty());
  InputError error;
  const FailureOr<InputProgram> input =
      build_input_program(original, *target_profile("gfx1250"), "lds_producer_consumer", error);
  ASSERT_TRUE(input.succeeded()) << error.message;
  EXPECT_EQ(input.value().kernel.descriptor.kernarg_size, 0u);
  ASSERT_TRUE(input.value().publication);
  EXPECT_EQ(input.value().publication->store_base_argument, 8u);
  EXPECT_EQ(input.value().publication->store_extent, 31u);
}

TEST(ConSanPublication, RequiresPristineReadyWaitReleaseScopeAndLiveAddressPair) {
  const auto bytes = test::read_fixture(test::target_fixture_path({"gfx1250", 32}, "publication"));
  const auto &target = *target_profile("gfx1250");
  InputError error;
  auto original = build_input_program(bytes, target, "lds_producer_consumer", error);
  ASSERT_TRUE(original.succeeded()) << error.message;
  const auto &program = original.value();
  ASSERT_TRUE(program.publication);
  ASSERT_EQ(program.publication->possible_stores.size(), 4u);
  EXPECT_EQ(program.publication->store_base_argument, 8u);
  EXPECT_EQ(program.publication->store_extent, 31u);
  // Replace just the first output store's scalar base with s[4:5], the
  // counter's own pointer. The store PCs still match but the bound is lost.
  std::vector<uint8_t> alias = bytes;
  const size_t store = program.text_file_offset + program.publication->possible_stores.front();
  const uint32_t first_word = *wire::read_u32(alias, store);
  wire::write_u32(alias, store, (first_word & ~uint32_t{0x7f}) | 4);
  const FailureOr<InputProgram> ambiguous =
      build_input_program(alias, target, "lds_producer_consumer", error);
  ASSERT_TRUE(ambiguous.succeeded()) << error.message;
  EXPECT_EQ(ambiguous.value().publication->possible_stores, program.publication->possible_stores);
  EXPECT_EQ(ambiguous.value().publication->store_extent, 0u);
  // Static qualification only. The second B64 load supplies the output
  // pointer. Neither a dword-only offset nor low bits discarded by SMEM
  // identify a naturally aligned pointer slot in the saved argument block.
  const size_t pointer_offset_word =
      program.text_file_offset + program.kernel.entry_text_offset + 12;
  const uint32_t offset_word = *wire::read_u32(bytes, pointer_offset_word);
  ASSERT_EQ(offset_word & 0xffffffu, 8u);
  for (uint32_t offset : {4u, 7u}) {
    std::vector<uint8_t> unaligned = bytes;
    wire::write_u32(unaligned, pointer_offset_word, (offset_word & 0xff000000u) | offset);
    const FailureOr<InputProgram> unbounded =
        build_input_program(unaligned, target, "lds_producer_consumer", error);
    ASSERT_TRUE(unbounded.succeeded()) << error.message;
    EXPECT_EQ(unbounded.value().publication->possible_stores, program.publication->possible_stores);
    EXPECT_EQ(unbounded.value().publication->store_extent, 0u);
  }
  const size_t rmw = program.text_file_offset + program.publication->atomic_offset;
  // The native source uses device scope, separate v5 result / v[2:3] address,
  // an original ready wait and a release-side device writeback.
  for (const auto &[displacement, toggled] : std::array<std::pair<int, uint32_t>, 5>{
           {{12, 1}, {4, 1u << 18}, {4, 5 ^ 2}, {-24, 1u << 18}, {-8, 1}}}) {
    auto altered = bytes;
    auto word = wire::read_u32(altered, rmw + displacement);
    ASSERT_TRUE(word);
    wire::write_u32(altered, rmw + displacement, *word ^ toggled);
    EXPECT_TRUE(build_input_program(altered, target, "lds_producer_consumer", error).failed());
    EXPECT_EQ(error.code, InputErrorCode::UnsupportedSynchronization);
  }
}

TEST(ConSanPublication, RequiresMetadataToAdmitACompleteTwoWaveWorkgroup) {
  const std::array<std::string_view, 1> selected = {"lds_producer_consumer"};
  struct Requirement {
    uint32_t maximum;
    uint8_t required_x;
    bool supported;
  };
  for (const test::TargetMode mode :
       std::array{test::TargetMode{.target = "gfx1250", .wave_size = 32},
                  test::TargetMode{.target = "gfx1100", .wave_size = 32},
                  test::TargetMode{.target = "gfx1100", .wave_size = 64},
                  test::TargetMode{.target = "gfx1201", .wave_size = 64},
                  test::TargetMode{.target = "gfx942", .wave_size = 64},
                  test::TargetMode{.target = "gfx950", .wave_size = 64}}) {
    SCOPED_TRACE(mode.target);
    const std::vector<uint8_t> original =
        test::read_fixture(test::target_fixture_path(mode, "publication"));
    ASSERT_FALSE(original.empty());
    const TargetProfile &target = *target_profile(mode.target);
    const uint8_t wave_size = mode.wave_size;
    const uint8_t threads = 2 * wave_size;
    const std::string wrong_geometry = "device publication requires metadata permitting a " +
                                       std::to_string(threads) + "x1x1 workgroup";
    for (const Requirement requirement : std::array<Requirement, 7>{{
             {.maximum = threads - 1u, .required_x = 0, .supported = false},
             {.maximum = wave_size, .required_x = 0, .supported = false},
             {.maximum = threads, .required_x = wave_size, .supported = false},
             {.maximum = 1024, .required_x = wave_size, .supported = false},
             {.maximum = threads + 32u, .required_x = uint8_t(threads + 32), .supported = false},
             {.maximum = threads, .required_x = 0, .supported = true},
             {.maximum = threads, .required_x = threads, .supported = true},
         }}) {
      SCOPED_TRACE(requirement.maximum);
      SCOPED_TRACE(static_cast<uint32_t>(requirement.required_x));
      // The uint8 tag also encodes 128, which does not fit in a positive fixint.
      const std::array<uint8_t, 5> shape = {0x93, 0xcc, requirement.required_x, 1, 1};
      std::vector<uint8_t> image =
          requirement.required_x == 0
              ? original
              : metadata_variant(original, ELFABIVERSION_AMDGPU_HSA_V5, 2, false, {},
                                 {.kernel = selected.front(),
                                  .name = ".reqd_workgroup_size",
                                  .encoding = shape});
      const FailureOr<amdhsa::MetadataDocument> metadata = amdhsa::MetadataDocument::parse(image);
      ASSERT_TRUE(metadata.succeeded());
      const amdhsa::MetadataValue *entries = metadata.value().root().field("amdhsa.kernels");
      ASSERT_NE(entries, nullptr);
      ASSERT_EQ(entries->array.size(), 1u);
      const amdhsa::MetadataValue *maximum =
          entries->array.front().field(".max_flat_workgroup_size");
      ASSERT_NE(maximum, nullptr);
      ASSERT_GT(maximum->integer_bytes, 0u);
      const size_t payload_offset = metadata.value().payload().data() - image.data();
      const size_t value_end = payload_offset + maximum->offset + 1 + maximum->integer_bytes;
      uint32_t value = requirement.maximum;
      for (size_t byte = 0; byte < maximum->integer_bytes; ++byte) {
        image[value_end - byte - 1] = static_cast<uint8_t>(value);
        value >>= 8;
      }
      ASSERT_EQ(value, 0u);

      InputError error;
      const FailureOr<PreparedImageArtifact> artifact =
          prepare_image(image, target, selected, error);
      if (requirement.supported) {
        ASSERT_TRUE(artifact.succeeded()) << error.message;
        ASSERT_TRUE(artifact.value().facts.entries.front().selected);
        const Manifest &manifest = *artifact.value().facts.entries.front().selected;
        EXPECT_EQ(manifest.scope, ScopeKind::DevicePublication);
        EXPECT_TRUE(plan_launch(manifest, {{threads, 1, 1}, {threads, 1, 1}},
                                manifest.entry.original_group_bytes, 0)
                        .succeeded());
      } else {
        EXPECT_TRUE(artifact.failed());
        EXPECT_EQ(error.code, InputErrorCode::UnsupportedEntry);
        EXPECT_EQ(error.message, wrong_geometry);
        const FailureOr<PreparationResult> result =
            prepare_image_best_effort(image, target, selected, error);
        ASSERT_TRUE(result.succeeded()) << error.message;
        EXPECT_FALSE(result.value().artifact);
        ASSERT_EQ(result.value().entries.size(), 1u);
        const EntryPreparation &entry = result.value().entries.front();
        EXPECT_FALSE(entry.instrumented);
        EXPECT_EQ(entry.stage, PreparationStage::Qualification);
        EXPECT_EQ(entry.reason.code, InputErrorCode::UnsupportedEntry);
      }
    }
  }
}

TEST(ConSanPublication, EarlierCombinedWaitsCanDrainTheLdsWrite) {
  const TargetProfile &target = *target_profile("gfx1250");
  const std::vector<uint8_t> bytes =
      test::read_fixture(test::target_fixture_path({"gfx1250", 32}, "publication_earlier_ds_wait"));
  InputError error;
  const FailureOr<InputProgram> original =
      build_input_program(bytes, target, "lds_producer_consumer", error);
  ASSERT_TRUE(original.succeeded()) << error.message;
  ASSERT_TRUE(original.value().publication);
  // Change only the earlier LDS drain, leaving the four release-slot NOPs intact.
  const size_t wait =
      original.value().text_file_offset + original.value().publication->atomic_offset - 44;
  ASSERT_EQ(wire::read_u32(bytes, wait), 0xbfc60000u); // s_wait_dscnt 0
  constexpr std::array<std::pair<uint32_t, PublicationRelease>, 3> waits = {{
      {0xbfc80100u, PublicationRelease::Unknown}, // LOADcnt=1, DScnt=0
      {0xbfc90100u, PublicationRelease::Unknown}, // STOREcnt=1, DScnt=0
      {0xbfc8003fu, PublicationRelease::Absent},  // LOADcnt=0, DScnt=no wait
  }};
  for (const auto &[encoding, release] : waits) {
    SCOPED_TRACE(encoding);
    std::vector<uint8_t> changed = bytes;
    wire::write_u32(changed, wait, encoding);
    const FailureOr<InputProgram> result =
        build_input_program(changed, target, "lds_producer_consumer", error);
    ASSERT_TRUE(result.succeeded()) << error.message;
    ASSERT_TRUE(result.value().publication);
    EXPECT_EQ(result.value().publication->release, release);
    EXPECT_EQ(result.value().publication->store_extent, 31u);
  }
}

TEST(ConSanPublication, EarlierRdna4CompatibilityWaitLeavesReleaseUnknown) {
  const TargetProfile &target = *target_profile("gfx1201");
  const std::vector<uint8_t> bytes =
      test::read_fixture(test::target_fixture_path({"gfx1201", 64}, "publication_earlier_ds_wait"));
  InputError error;
  const FailureOr<InputProgram> original =
      build_input_program(bytes, target, "lds_producer_consumer", error);
  ASSERT_TRUE(original.succeeded()) << error.message;
  ASSERT_TRUE(original.value().publication);
  const size_t atomic =
      original.value().text_file_offset + original.value().publication->atomic_offset;
  const size_t wait = atomic - 16;
  ASSERT_EQ(wire::read_u32(bytes, wait - 8), 0xd8340000u);   // ds_store_b32
  ASSERT_EQ(wire::read_u32(bytes, wait), 0xbfc60000u);       // s_wait_dscnt 0
  ASSERT_EQ(wire::read_u32(bytes, atomic - 4), 0xbf800000u); // s_nop 0 in the release slot
  constexpr std::array<std::pair<uint32_t, PublicationRelease>, 2> waits = {{
      {0xbf890000u, PublicationRelease::Unknown}, // s_waitcnt 0 drains all counters on RDNA4
      {0xbf800000u, PublicationRelease::Absent},  // s_nop 0
  }};
  for (const auto &[encoding, release] : waits) {
    SCOPED_TRACE(encoding);
    std::vector<uint8_t> changed = bytes;
    wire::write_u32(changed, wait, encoding);
    const FailureOr<InputProgram> result =
        build_input_program(changed, target, "lds_producer_consumer", error);
    ASSERT_TRUE(result.succeeded()) << error.message;
    ASSERT_TRUE(result.value().publication);
    EXPECT_EQ(result.value().publication->release, release);
  }
}

TEST(ConSanPublication, Rdna4KernargStoreBoundsRequireZeroKmThreshold) {
  const TargetProfile &target = *target_profile("gfx1201");
  for (const uint32_t wave_size : {32u, 64u}) {
    SCOPED_TRACE(wave_size);
    for (const std::string_view fixture : {"publication", "publication_no_release"}) {
      SCOPED_TRACE(fixture);
      const std::vector<uint8_t> bytes =
          test::read_fixture(test::target_fixture_path({"gfx1201", wave_size}, fixture));
      InputError error;
      const FailureOr<InputProgram> original =
          build_input_program(bytes, target, "lds_producer_consumer", error);
      ASSERT_TRUE(original.succeeded()) << error.message;
      ASSERT_TRUE(original.value().publication);
      const InputProgram &program = original.value();
      const PublicationFacts &publication = *program.publication;
      ASSERT_EQ(publication.store_base_argument, 8u);
      ASSERT_EQ(publication.store_extent, 31u);
      // The entry loads two B64 kernarg pointers before this wait.
      const size_t wait = program.text_file_offset + program.kernel.entry_text_offset + 16;
      ASSERT_EQ(wire::read_u32(bytes, wait), 0xbfc70000u); // s_wait_kmcnt 0
      for (const auto &[encoding, extent] : std::array<std::pair<uint32_t, uint32_t>, 3>{{
               {0xbf890000u, 31u}, // RDNA4 compatibility s_waitcnt 0 drains KM.
               {0xbfc70001u, 0u},  // s_wait_kmcnt 1 may leave a load pending.
               {0xbfc60000u, 0u},  // s_wait_dscnt 0 has no KM field.
           }}) {
        SCOPED_TRACE(encoding);
        std::vector<uint8_t> changed = bytes;
        wire::write_u32(changed, wait, encoding);
        const FailureOr<InputProgram> result =
            build_input_program(changed, target, "lds_producer_consumer", error);
        ASSERT_TRUE(result.succeeded()) << error.message;
        ASSERT_TRUE(result.value().publication);
        EXPECT_EQ(result.value().publication->store_extent, extent);
        EXPECT_EQ(result.value().publication->store_base_argument, extent ? 8u : 0u);
        EXPECT_EQ(result.value().publication->possible_stores, publication.possible_stores);
        EXPECT_EQ(result.value().publication->release, publication.release);
      }
    }
  }
}

TEST(ConSanPublication, OverwrittenVccCannotProveGlobalStoreBounds) {
  for (const test::TargetMode mode : test::kTargetModes) {
    SCOPED_TRACE(mode.target);
    SCOPED_TRACE(mode.wave_size);
    const TargetProfile &target = *target_profile(mode.target);
    const std::vector<uint8_t> bytes =
        test::read_fixture(test::target_fixture_path(mode, "publication_vcc_store"));
    InputError error;
    const FailureOr<InputProgram> result =
        build_input_program(bytes, target, "lds_producer_consumer", error);
    ASSERT_TRUE(result.succeeded()) << error.message;
    ASSERT_TRUE(result.value().publication);
    const PublicationFacts &site = *result.value().publication;
    ASSERT_EQ(site.possible_stores.size(), 5u);
    EXPECT_LT(site.possible_stores[0], site.atomic_offset);
    EXPECT_GT(site.possible_stores[1], site.atomic_offset);
    EXPECT_EQ(site.store_extent, 0u);
  }
}

TEST(ConSanPublication, EarlierLdsLoadMustCompleteBeforeTheAddendMove) {
  // Leave the canonical release sequence intact. Its DS wait follows the move
  // and can complete a load too late to preserve the addend.
  constexpr std::array<std::pair<uint32_t, bool>, 5> waits = {{
      {0xbf800000u, false}, // s_nop 0
      {0xbfc60001u, false}, // DScnt=1
      {0xbfc8003fu, false}, // LOADcnt=0, DScnt=no wait
      {0xbfc80100u, true},  // LOADcnt=1, DScnt=0
      {0xbfc90100u, true},  // STOREcnt=1, DScnt=0
  }};
  for (const test::TargetMode mode :
       std::array{test::TargetMode{.target = "gfx1250", .wave_size = 32},
                  test::TargetMode{.target = "gfx1201", .wave_size = 32},
                  test::TargetMode{.target = "gfx1201", .wave_size = 64}}) {
    SCOPED_TRACE(mode.target);
    SCOPED_TRACE(mode.wave_size);
    const TargetProfile &target = *target_profile(mode.target);
    const bool rdna4 = target.arch == IsaFamily::Rdna4;
    const std::vector<uint8_t> bytes =
        test::read_fixture(test::target_fixture_path(mode, "publication_addend_load"));
    InputError error;
    const FailureOr<InputProgram> original =
        build_input_program(bytes, target, "lds_producer_consumer", error);
    ASSERT_TRUE(original.succeeded()) << error.message;
    ASSERT_TRUE(original.value().publication);
    EXPECT_TRUE(original.value().publication->addend_proven);
    const size_t wait = original.value().text_file_offset +
                        original.value().publication->atomic_offset - (rdna4 ? 16 : 44);
    ASSERT_EQ(wire::read_u32(bytes, wait - 8), 0xd8d80000u); // ds_load_b32
    ASSERT_EQ(wire::read_u32(bytes, wait - 4), 0x04000007u); // v4, v7
    ASSERT_EQ(wire::read_u32(bytes, wait), rdna4 ? 0xbfc80000u : 0xbfc60000u);

    const auto check_addend = [&](std::span<const uint8_t> changed, bool addend_proven) {
      const FailureOr<InputProgram> result =
          build_input_program(changed, target, "lds_producer_consumer", error);
      if (rdna4 && !addend_proven) {
        EXPECT_TRUE(result.failed());
        EXPECT_EQ(error.code, InputErrorCode::UnsupportedSynchronization);
        EXPECT_EQ(error.text_offset, original.value().publication->atomic_offset);
        EXPECT_NE(error.message.find("addend"), std::string::npos);
        return;
      }
      ASSERT_TRUE(result.succeeded()) << error.message;
      ASSERT_TRUE(result.value().publication);
      EXPECT_EQ(result.value().publication->version, kPublicationOutcomeProofVersion);
      EXPECT_EQ(result.value().publication->addend_proven, addend_proven);
      EXPECT_EQ(result.value().publication->release, PublicationRelease::Device);
    };
    for (const auto &[encoding, addend_proven] : waits) {
      SCOPED_TRACE(encoding);
      std::vector<uint8_t> changed = bytes;
      wire::write_u32(changed, wait, encoding);
      check_addend(changed, addend_proven);
    }
    if (rdna4) {
      std::vector<uint8_t> changed = bytes;
      // RDNA4 interprets this compatibility wait as an all-counter drain.
      wire::write_u32(changed, wait, 0xbf890000u);
      check_addend(changed, true);
    }

    std::vector<uint8_t> independent = bytes;
    wire::write_u32(independent, wait - 4, 0x06000007u); // ds_load_b32 v6, v7
    wire::write_u32(independent, wait, 0xbf800000u);
    check_addend(independent, true);
  }
}

TEST(ConSanPublication, OverlappingWmmaNeedsValuSpacingBeforeTheAddendMove) {
  const TargetProfile &target = *target_profile("gfx1250");
  for (const bool spaced : {false, true}) {
    SCOPED_TRACE(spaced);
    const std::vector<uint8_t> bytes = test::read_fixture(test::target_fixture_path(
        {"gfx1250", 32}, spaced ? "publication_wmma_addend_spaced" : "publication_wmma_addend"));
    InputError error;
    const FailureOr<InputProgram> result =
        build_input_program(bytes, target, "lds_producer_consumer", error);
    ASSERT_TRUE(result.succeeded()) << error.message;
    ASSERT_TRUE(result.value().publication);
    const PublicationFacts &publication = *result.value().publication;
    EXPECT_EQ(publication.version, kPublicationOutcomeProofVersion);
    EXPECT_EQ(publication.addend_proven, spaced);
    EXPECT_TRUE(publication.outcomes_usable);
    EXPECT_EQ(publication.store_extent, 31u);
  }
}

TEST(ConSanPublication, PendingLdsLoadsCanInvalidateAtomicAddressOrReturn) {
  enum class Drain { None, BeforeMove, BeforeAtomic };
  for (const test::TargetMode mode :
       std::array{test::TargetMode{.target = "gfx1250", .wave_size = 32},
                  test::TargetMode{.target = "gfx1201", .wave_size = 32},
                  test::TargetMode{.target = "gfx1201", .wave_size = 64}}) {
    SCOPED_TRACE(mode.target);
    SCOPED_TRACE(mode.wave_size);
    const TargetProfile &target = *target_profile(mode.target);
    const bool rdna4 = target.arch == IsaFamily::Rdna4;
    const std::vector<uint8_t> bytes =
        test::read_fixture(test::target_fixture_path(mode, "publication_outcome_load"));
    const AmdGpuCodeObject object(bytes.data(), bytes.size());
    ASSERT_TRUE(object.is_valid());
    ASSERT_EQ(object.text_sections().size(), 1u);
    const Section &text = *object.text_sections().front();
    const std::span<const uint8_t> code =
        std::span(bytes).subspan(text.sectionOffset(), text.size());
    // Find the fixture's v2 load and NOP without relying on its qualification.
    constexpr std::array<uint8_t, 12> load_and_nop = {0, 0, 0xd8, 0xd8, 7,    0,
                                                      0, 2, 0,    0,    0x80, 0xbf};
    const std::ranges::subrange load = std::ranges::search(code, load_and_nop);
    ASSERT_FALSE(load.empty());
    ASSERT_TRUE(
        std::ranges::search(std::ranges::subrange(load.end(), code.end()), load_and_nop).empty());
    const size_t wait = text.sectionOffset() + (load.begin() - code.begin()) + 8;
    const size_t atomic = wait + (rdna4 ? 16 : 44);
    ASSERT_EQ(wire::read_u32(bytes, atomic), 0xee0d407cu); // global_atomic_add_u32
    if (rdna4) {
      ASSERT_EQ(wire::read_u32(bytes, atomic - 4), 0xbf800000u); // NOP in the release slot
    }

    for (uint32_t destination : {2u, 3u, 5u, 6u}) {
      SCOPED_TRACE(destination);
      for (const Drain drain : {Drain::None, Drain::BeforeMove, Drain::BeforeAtomic}) {
        if (!rdna4 && drain == Drain::BeforeAtomic)
          continue;
        SCOPED_TRACE(static_cast<int>(drain));
        std::vector<uint8_t> changed = bytes;
        wire::write_u32(changed, wait - 4, (destination << 24) | 7);
        if (drain == Drain::BeforeMove)
          wire::write_u32(changed, wait, rdna4 ? 0xbfc80000u : 0xbfc60000u);
        if (drain == Drain::BeforeAtomic)
          wire::write_u32(changed, atomic - 4, 0xbfc80000u); // s_wait_loadcnt_dscnt 0
        InputError error;
        const FailureOr<InputProgram> result =
            build_input_program(changed, target, "lds_producer_consumer", error);
        const bool outcomes_usable = drain != Drain::None || destination == 6;
        if (rdna4 && !outcomes_usable) {
          EXPECT_TRUE(result.failed());
          EXPECT_EQ(error.code, InputErrorCode::UnsupportedSynchronization);
          EXPECT_EQ(error.text_offset, atomic - text.sectionOffset());
          EXPECT_EQ(
              error.message,
              "cannot prove publication address and return registers are ready before the atomic");
          continue;
        }
        ASSERT_TRUE(result.succeeded()) << error.message;
        ASSERT_TRUE(result.value().publication);
        const PublicationFacts &publication = *result.value().publication;
        // The earlier wait can release the LDS write. A separate wait after the
        // load is required for any destination that overlaps the atomic.
        EXPECT_EQ(publication.release, drain == Drain::BeforeAtomic ? PublicationRelease::Device
                                                                    : PublicationRelease::Unknown);
        EXPECT_EQ(publication.atomic_offset, atomic - text.sectionOffset());
        EXPECT_EQ(publication.version, kPublicationOutcomeProofVersion);
        EXPECT_TRUE(publication.addend_proven);
        EXPECT_EQ(publication.outcomes_usable, outcomes_usable);
        EXPECT_EQ(publication.store_extent, 31u);
      }
    }
  }
}

TEST(ConSanPublication, Rdna4RequiresOriginalReadyWaitAndFullWave64ExecForBoundedStores) {
  const TargetProfile &target = *target_profile("gfx1201");
  for (const uint32_t wave_size : {32u, 64u}) {
    const std::vector<uint8_t> bytes =
        test::read_fixture(test::target_fixture_path({"gfx1201", wave_size}, "publication"));
    InputError error;
    const FailureOr<InputProgram> original =
        build_input_program(bytes, target, "lds_producer_consumer", error);
    ASSERT_TRUE(original.succeeded()) << error.message;
    const InputProgram &program = original.value();
    ASSERT_TRUE(program.publication);
    EXPECT_EQ(program.publication->version, kPublicationOutcomeProofVersion);
    EXPECT_TRUE(program.publication->outcomes_usable);
    EXPECT_EQ(program.publication->store_extent, 31u);
    const size_t ready = program.text_file_offset + program.publication_ready_offset;
    std::vector<uint8_t> changed = bytes;
    ASSERT_EQ(wire::read_u32(bytes, ready), 0xbfc00000u);
    wire::write_u32(changed, ready, 0xbfc00001u);
    EXPECT_TRUE(build_input_program(changed, target, "lds_producer_consumer", error).failed());
    if (wave_size == 64) {
      // A low-half write leaves the upper 32 lanes active on entry.
      const size_t mask = program.text_file_offset + program.kernel.entry_text_offset + 28;
      ASSERT_EQ(wire::read_u32(bytes, mask), 0xbefe0181u);
      changed = bytes;
      wire::write_u32(changed, mask, 0xbefe0081u);
      const FailureOr<InputProgram> partial =
          build_input_program(changed, target, "lds_producer_consumer", error);
      ASSERT_TRUE(partial.succeeded()) << error.message;
      ASSERT_TRUE(partial.value().publication);
      EXPECT_EQ(partial.value().publication->store_extent, 0u);
    }
  }
}

TEST(ConSanPublication, Rdna3RequiresOriginalReleaseAndBothAcquireInvalidations) {
  for (unsigned wave_size : {32u, 64u}) {
    SCOPED_TRACE(wave_size);
    const auto bytes =
        test::read_fixture(test::target_fixture_path({"gfx1100", wave_size}, "publication"));
    const TargetProfile &target = *target_profile("gfx1100");
    InputError error;
    const auto original = build_input_program(bytes, target, "lds_producer_consumer", error);
    ASSERT_TRUE(original.succeeded()) << error.message;
    const auto &program = original.value();
    ASSERT_TRUE(program.publication);
    ASSERT_TRUE(program.publication_scalar_base);
    EXPECT_EQ(program.publication->version, kPublicationOutcomeProofVersion);
    EXPECT_TRUE(program.publication->addend_proven);
    EXPECT_TRUE(program.publication->outcomes_usable);
    EXPECT_EQ(program.publication->store_extent, 31u);
    EXPECT_EQ(program.publication->store_base_argument, 8u);
    const size_t rmw = program.text_file_offset + program.publication->atomic_offset;
    constexpr std::pair<int, uint32_t> mutations[] = {
        {-16, 1},      {-12, 1},                       // Offset zero and addend one.
        {-8, 1},       {-4, 1},                        // Original VS and LGKM drains.
        {0, 1u << 14}, {0, 1u << 15},  {4, 1u << 24},  // GLC, SLC and result/offset alias.
        {8, 1u << 10}, {12, 1u << 18}, {20, 1u << 18}, // VM readiness, GL1 and GL0.
    };
    for (const auto &[distance, bits] : mutations) {
      auto changed = bytes;
      wire::write_u32(changed, rmw + distance, *wire::read_u32(bytes, rmw + distance) ^ bits);
      EXPECT_TRUE(build_input_program(changed, target, "lds_producer_consumer", error).failed())
          << distance;
    }
    // Replace the original LDS store with an asynchronous producer of v0, v1 or v2.
    for (uint32_t opcode : {0xd8d80000u, 0xd8c00000u}) {
      for (uint32_t destination : {0u, 1u, 2u}) {
        auto changed = bytes;
        wire::write_u32(changed, rmw - 24, opcode);
        const uint32_t operands = opcode == 0xd8d80000u ? 7 : 0x00080807;
        wire::write_u32(changed, rmw - 20, (destination << 24) | operands);
        EXPECT_EQ(build_input_program(changed, target, "lds_producer_consumer", error).succeeded(),
                  destination == 2)
            << destination;
      }
    }
    ASSERT_EQ(program.publication->possible_stores.size(), 4u);
    const size_t store = program.text_file_offset + program.publication->possible_stores.front();
    auto negative = bytes;
    wire::write_u32(negative, store, (*wire::read_u32(bytes, store) & ~0x1fffu) | 0x1ffcu);
    const auto unbounded = build_input_program(negative, target, "lds_producer_consumer", error);
    ASSERT_TRUE(unbounded.succeeded()) << error.message;
    EXPECT_EQ(unbounded.value().publication->store_extent, 0u);
  }
}

TEST(ConSanPublication, Rdna3StoreBoundsRequireACompleteKernargWait) {
  const TargetProfile &target = *target_profile("gfx1100");
  constexpr std::pair<uint32_t, uint32_t> waits[] = {
      {0xbf890000u, 31}, // s_waitcnt 0
      {0xbf890007u, 31}, // s_waitcnt vmcnt(0) lgkmcnt(0)
      {0xbf89fc17u, 0},  // s_waitcnt lgkmcnt(1)
      {0xbf8903f7u, 0},  // s_waitcnt vmcnt(0)
  };
  for (uint32_t wave_size : {32u, 64u}) {
    SCOPED_TRACE(wave_size);
    const std::vector<uint8_t> bytes = test::read_fixture(
        test::target_fixture_path({"gfx1100", wave_size}, "publication_no_release"));
    InputError error;
    const FailureOr<InputProgram> original =
        build_input_program(bytes, target, "lds_producer_consumer", error);
    ASSERT_TRUE(original.succeeded()) << error.message;
    ASSERT_TRUE(original.value().publication);
    ASSERT_EQ(original.value().publication->store_extent, 31u);
    const size_t kernarg_wait =
        original.value().text_file_offset + original.value().kernel.entry_text_offset + 16;
    ASSERT_EQ(wire::read_u32(bytes, kernarg_wait), 0xbf89fc07u);
    for (const auto &[wait, extent] : waits) {
      SCOPED_TRACE(wait);
      std::vector<uint8_t> changed = bytes;
      wire::write_u32(changed, kernarg_wait, wait);
      const FailureOr<InputProgram> result =
          build_input_program(changed, target, "lds_producer_consumer", error);
      ASSERT_TRUE(result.succeeded()) << error.message;
      ASSERT_TRUE(result.value().publication);
      EXPECT_EQ(result.value().publication->release, PublicationRelease::Absent);
      EXPECT_EQ(result.value().publication->store_extent, extent);
      EXPECT_EQ(result.value().publication->store_base_argument, extent ? 8u : 0u);
    }
  }
}

TEST(ConSanPublication, Rdna3RejectsEarlierLoadsIntoEitherScalarBaseRegister) {
  const TargetProfile &target = *target_profile("gfx1100");
  for (uint32_t wave_size : {32u, 64u}) {
    SCOPED_TRACE(wave_size);
    const std::vector<uint8_t> bytes = test::read_fixture(
        test::target_fixture_path({"gfx1100", wave_size}, "publication_no_release"));
    InputError error;
    const FailureOr<InputProgram> original =
        build_input_program(bytes, target, "lds_producer_consumer", error);
    ASSERT_TRUE(original.succeeded()) << error.message;
    ASSERT_TRUE(original.value().publication);
    const size_t load =
        original.value().text_file_offset + original.value().kernel.entry_text_offset + 20;
    ASSERT_EQ(wire::read_u32(bytes, load), 0xbeea00ffu); // s_mov_b32 vcc_lo, literal
    for (uint32_t destination : {28u, 30u, 31u}) {
      SCOPED_TRACE(destination);
      std::vector<uint8_t> changed = bytes;
      wire::write_u32(changed, load, 0xf4000000u | (destination << 6)); // s_load_b32
      wire::write_u32(changed, load + 4, 0xf8000000u);                  // s[0:1], offset 0
      const FailureOr<InputProgram> result =
          build_input_program(changed, target, "lds_producer_consumer", error);
      if (destination == 28) {
        ASSERT_TRUE(result.succeeded()) << error.message;
        ASSERT_TRUE(result.value().publication);
        EXPECT_EQ(result.value().publication->release, PublicationRelease::Absent);
      } else {
        EXPECT_TRUE(result.failed());
        EXPECT_EQ(error.code, InputErrorCode::UnsupportedSynchronization);
        EXPECT_EQ(error.text_offset, original.value().publication->atomic_offset);
      }
    }
  }
}

TEST(ConSanPublication, Rdna3WeakRecipeRejectsEarlierLdsCompletion) {
  const auto &target = *target_profile("gfx1100");
  for (unsigned wave_size : {32u, 64u}) {
    SCOPED_TRACE(wave_size);
    const auto bytes = test::read_fixture(
        test::target_fixture_path({"gfx1100", wave_size}, "publication_no_release"));
    InputError error;
    const auto weak = build_input_program(bytes, target, "lds_producer_consumer", error);
    ASSERT_TRUE(weak.succeeded()) << error.message;
    ASSERT_TRUE(weak.value().publication);
    EXPECT_EQ(weak.value().publication->release, PublicationRelease::Absent);
    const size_t rmw = weak.value().text_file_offset + weak.value().publication->atomic_offset;
    // Replace the value computation and LDS store with an LDS store or add of
    // the incoming workitem X, then a wait. Keep the final VS wait and NOP.
    for (uint32_t writer : {0xd8340000u, 0xd8000000u}) {
      for (const auto &[wait, may_complete] : std::initializer_list<std::pair<uint32_t, bool>>{
               {0xbf89fc07u, true}, // LGKM=0.
               {0xbf89fc17u, true}, // LGKM=1.
               {0xbdfc0000u, true}, // s_waitcnt_lgkmcnt null, 0.
               {0xbf8903f7u, false} // VM=0, LGKM disabled.
           }) {
        auto changed = bytes;
        wire::write_u32(changed, rmw - 28, writer);
        wire::write_u32(changed, rmw - 24, 7); // address v7, data v0
        wire::write_u32(changed, rmw - 20, wait);
        const auto result = build_input_program(changed, target, "lds_producer_consumer", error);
        EXPECT_EQ(result.succeeded(), !may_complete) << std::hex << writer << ' ' << wait;
        if (may_complete) {
          EXPECT_EQ(error.code, InputErrorCode::UnsupportedSynchronization);
          EXPECT_EQ(error.text_offset, weak.value().publication->atomic_offset);
        }
      }
    }
  }
}

TEST(ConSanPublication, CdnaRequiresZeroOffsetReturnAndBothReleaseMembers) {
  for (const char *name : {"gfx942", "gfx950"}) {
    SCOPED_TRACE(name);
    const TargetProfile &target = *target_profile(name);
    const std::vector<uint8_t> bytes =
        test::read_fixture(test::target_fixture_path({name, 64}, "publication"));
    InputError error;
    const FailureOr<InputProgram> original =
        build_input_program(bytes, target, "lds_producer_consumer", error);
    ASSERT_TRUE(original.succeeded()) << error.message;
    const InputProgram &program = original.value();
    ASSERT_TRUE(program.publication);
    EXPECT_EQ(program.publication->version, kPublicationOutcomeProofVersion);
    EXPECT_TRUE(program.publication->addend_proven);
    EXPECT_TRUE(program.publication->outcomes_usable);
    EXPECT_EQ(program.publication->store_extent, 31u);
    EXPECT_EQ(program.publication->store_base_argument, 8u);
    const size_t rmw = program.text_file_offset + program.publication->atomic_offset;
    // Mutate each operand or sequence member independently.
    constexpr std::pair<int, uint32_t> mutations[] = {
        {-24, 1},        // Nonzero vector offset.
        {-16, 1},        // Addend other than one.
        {-12, 1u << 15}, // Writeback scope.
        {-4, 1},         // Partial VM/LDS wait.
        {0, 1u << 16},   // Non-returning ADD.
        {4, 1u << 24},   // Destination differs from the original offset.
        {8, 1},          // Return value still pending.
        {12, 1u << 15},  // Acquire scope.
    };
    for (const auto &[distance, bits] : mutations) {
      std::vector<uint8_t> changed = bytes;
      wire::write_u32(changed, rmw + distance, *wire::read_u32(bytes, rmw + distance) ^ bits);
      EXPECT_TRUE(build_input_program(changed, target, "lds_producer_consumer", error).failed())
          << distance;
    }
    // An earlier DS read can overwrite v0 after its zero has been established.
    std::vector<uint8_t> pending = bytes;
    wire::write_u32(pending, rmw - 32, 0xd86c0000);
    wire::write_u32(pending, rmw - 28, 7);
    EXPECT_TRUE(build_input_program(pending, target, "lds_producer_consumer", error).failed());
    // A returning DS compare-store also uses LGKMCNT. Its result may arrive
    // after the literal assignments to v0 (offset) and v1 (addend).
    wire::write_u32(pending, rmw - 32, 0xd8600000);
    for (uint32_t destination : {0u, 1u, 2u}) {
      wire::write_u32(pending, rmw - 28, (destination << 24) | 0x00080807);
      const FailureOr<InputProgram> qualified =
          build_input_program(pending, target, "lds_producer_consumer", error);
      EXPECT_EQ(qualified.succeeded(), destination == 2) << destination;
    }
    ASSERT_EQ(program.publication->possible_stores.size(), 4u);
    const size_t store = program.text_file_offset + program.publication->possible_stores.front();
    std::vector<uint8_t> negative = bytes;
    wire::write_u32(negative, store, (*wire::read_u32(bytes, store) & ~0x1fffu) | 0x1ffcu);
    const FailureOr<InputProgram> unbounded =
        build_input_program(negative, target, "lds_producer_consumer", error);
    ASSERT_TRUE(unbounded.succeeded()) << error.message;
    EXPECT_EQ(unbounded.value().publication->store_extent, 0u);
  }
}

TEST(ConSanPublication, CdnaStoreBoundsRequireAZeroLgkmKernargWait) {
  constexpr std::array<std::pair<uint32_t, uint32_t>, 4> waits = {{
      {0xbf8cc07fu, 31}, // s_waitcnt lgkmcnt(0)
      {0xbf8c0000u, 31}, // s_waitcnt 0
      {0xbf8c0070u, 31}, // s_waitcnt vmcnt(0) lgkmcnt(0)
      {0xbf8cc17fu, 0},  // s_waitcnt lgkmcnt(1)
  }};
  for (const char *name : {"gfx942", "gfx950"}) {
    SCOPED_TRACE(name);
    const TargetProfile &target = *target_profile(name);
    // The full release drains LGKM again before the output stores.
    const std::vector<uint8_t> bytes =
        test::read_fixture(test::target_fixture_path({name, 64}, "publication_no_release"));
    InputError error;
    const FailureOr<InputProgram> original =
        build_input_program(bytes, target, "lds_producer_consumer", error);
    ASSERT_TRUE(original.succeeded()) << error.message;
    const InputProgram &program = original.value();
    const size_t wait = program.text_file_offset + program.kernel.entry_text_offset + 16;
    ASSERT_EQ(wire::read_u32(bytes, wait), waits.front().first);
    for (const auto &[encoding, extent] : waits) {
      SCOPED_TRACE(encoding);
      std::vector<uint8_t> changed = bytes;
      wire::write_u32(changed, wait, encoding);
      const FailureOr<InputProgram> result =
          build_input_program(changed, target, "lds_producer_consumer", error);
      ASSERT_TRUE(result.succeeded()) << error.message;
      ASSERT_TRUE(result.value().publication);
      EXPECT_EQ(result.value().publication->store_extent, extent);
      EXPECT_EQ(result.value().publication->store_base_argument, extent ? 8u : 0u);
    }
  }
}

TEST(ConSanPublication, CdnaRejectsPendingLoadsIntoEitherAtomicBaseWord) {
  for (const char *name : {"gfx942", "gfx950"}) {
    SCOPED_TRACE(name);
    const TargetProfile &target = *target_profile(name);
    const std::vector<uint8_t> bytes =
        test::read_fixture(test::target_fixture_path({name, 64}, "publication_no_release"));
    InputError error;
    const FailureOr<InputProgram> original =
        build_input_program(bytes, target, "lds_producer_consumer", error);
    ASSERT_TRUE(original.succeeded()) << error.message;
    const InputProgram &program = original.value();
    ASSERT_TRUE(program.publication);
    EXPECT_EQ(program.publication->release, PublicationRelease::Absent);
    const size_t store = program.text_file_offset + program.publication->atomic_offset - 32;
    ASSERT_EQ(wire::read_u32(bytes, store), 0xd81a0000u); // ds_write_b32 v7, v8
    ASSERT_EQ(wire::read_u32(bytes, store + 4), 0x00000807u);
    for (const uint32_t destination : {28u, 30u, 31u}) {
      SCOPED_TRACE(destination);
      std::vector<uint8_t> changed = bytes;
      // s_load_dword sN, s[0:1], 0. The VM-only waits leave LGKM outstanding.
      wire::write_u32(changed, store, 0xc0020000u | (destination << 6));
      wire::write_u32(changed, store + 4, 0u);
      const FailureOr<InputProgram> result =
          build_input_program(changed, target, "lds_producer_consumer", error);
      if (destination == 28) {
        ASSERT_TRUE(result.succeeded()) << error.message;
        ASSERT_TRUE(result.value().publication);
        EXPECT_TRUE(result.value().publication->outcomes_usable);
      } else {
        EXPECT_TRUE(result.failed());
        EXPECT_EQ(error.code, InputErrorCode::UnsupportedSynchronization);
        EXPECT_EQ(error.text_offset, program.publication->atomic_offset);
      }
    }
  }
}

#endif

#ifdef CONSAN_MULTI_ENTRY_FIXTURE
class ConSanPrepareImage : public ::testing::Test {
protected:
  void SetUp() override {
    std::ifstream file(CONSAN_MULTI_ENTRY_FIXTURE, std::ios::binary);
    original_ = {std::istreambuf_iterator<char>(file), std::istreambuf_iterator<char>()};
    ASSERT_FALSE(original_.empty());
  }
  std::vector<uint8_t> original_;
  InputError error_;
};

// The current assembler no longer emits V3. Exercise its ABI/schema on the
// existing descriptor body without presenting this as an original V3 producer.
TEST_F(ConSanPrepareImage, V3MetadataWithoutTargetRetainsSchemaAndPreparedBindings) {
  const std::array<std::string_view, 2> selected = {"mk_a", "mk_b"};
  for (const bool omit_target : {false, true}) {
    SCOPED_TRACE(omit_target);
    const std::vector<uint8_t> original =
        metadata_variant(original_, ELFABIVERSION_AMDGPU_HSA_V3, 0, omit_target, "generic");
    ASSERT_FALSE(original.empty());
    for (const ScopeKind scope :
         {ScopeKind::NativeLdsNoSynchronization, ScopeKind::ExecutionTrace}) {
      SCOPED_TRACE(static_cast<uint32_t>(scope));
      const FailureOr<PreparedImageArtifact> artifact = prepare_image(
          original, *target_profile("gfx1250"), selected, error_, FlatPolicy::Likely, scope);
      ASSERT_TRUE(artifact.succeeded()) << error_.message;
      EXPECT_EQ(artifact.value().facts.code_object_abi, 3u);
      EXPECT_EQ(artifact.value().image[EI_ABIVERSION], ELFABIVERSION_AMDGPU_HSA_V3);
      for (const ImageEntryFacts &entry : artifact.value().facts.entries) {
        if (!entry.selected)
          continue;
        EXPECT_EQ(entry.selected->code_object_abi, 3u);
      }
      const FailureOr<amdhsa::MetadataDocument> metadata =
          amdhsa::MetadataDocument::parse(artifact.value().image);
      ASSERT_TRUE(metadata.succeeded());
      const amdhsa::MetadataValue *version = metadata.value().root().field("amdhsa.version");
      ASSERT_NE(version, nullptr);
      EXPECT_EQ(version->array[1].integer, 0u);
      EXPECT_EQ(metadata.value().root().field("amdhsa.target") == nullptr, omit_target);
      util::StringDiagnostic diagnostic;
      EXPECT_TRUE(verify_artifact_images(artifact.value().facts, original, artifact.value().image,
                                         diagnostic.emitter())
                      .succeeded())
          << diagnostic.message();
      const FailureOr<std::vector<uint8_t>> encoded = encode_image_facts(artifact.value().facts);
      ASSERT_TRUE(encoded.succeeded());
      const FailureOr<ImageFacts> decoded = decode_image_facts(encoded.value());
      ASSERT_TRUE(decoded.succeeded());
      EXPECT_EQ(decoded.value(), artifact.value().facts);
    }
  }
}

TEST_F(ConSanPrepareImage, V4MetadataPreservesActualVersionWithOptionalTargetAndGenericPointers) {
  const std::array<std::string_view, 2> selected = {"mk_a", "mk_b"};
  for (const bool omit_target : {false, true}) {
    SCOPED_TRACE(omit_target);
    const std::vector<uint8_t> original =
        metadata_variant(original_, ELFABIVERSION_AMDGPU_HSA_V4, 1, omit_target, "generic");
    ASSERT_FALSE(original.empty());
    for (const ScopeKind scope :
         {ScopeKind::NativeLdsNoSynchronization, ScopeKind::ExecutionTrace}) {
      SCOPED_TRACE(static_cast<uint32_t>(scope));
      const FailureOr<PreparedImageArtifact> artifact = prepare_image(
          original, *target_profile("gfx1250"), selected, error_, FlatPolicy::Likely, scope);
      ASSERT_TRUE(artifact.succeeded()) << error_.message;
      EXPECT_EQ(artifact.value().facts.code_object_abi, 4u);
      EXPECT_EQ(artifact.value().image[EI_ABIVERSION], ELFABIVERSION_AMDGPU_HSA_V4);
      for (const ImageEntryFacts &entry : artifact.value().facts.entries) {
        if (!entry.selected)
          continue;
        EXPECT_EQ(entry.selected->code_object_abi, 4u);
      }
      const FailureOr<amdhsa::MetadataDocument> metadata =
          amdhsa::MetadataDocument::parse(artifact.value().image);
      ASSERT_TRUE(metadata.succeeded());
      const amdhsa::MetadataValue *version = metadata.value().root().field("amdhsa.version");
      ASSERT_NE(version, nullptr);
      EXPECT_EQ(version->array[1].integer, 1u);
      EXPECT_EQ(metadata.value().root().field("amdhsa.target") == nullptr, omit_target);
      util::StringDiagnostic diagnostic;
      EXPECT_TRUE(verify_artifact_images(artifact.value().facts, original, artifact.value().image,
                                         diagnostic.emitter())
                      .succeeded())
          << diagnostic.message();
      const FailureOr<std::vector<uint8_t>> encoded = encode_image_facts(artifact.value().facts);
      ASSERT_TRUE(encoded.succeeded());
      const FailureOr<ImageFacts> decoded = decode_image_facts(encoded.value());
      ASSERT_TRUE(decoded.succeeded());
      EXPECT_EQ(decoded.value(), artifact.value().facts);
    }
  }
}

TEST_F(ConSanPrepareImage, V6PreservesVersionThroughPreparationAndOwningFacts) {
  const std::vector<uint8_t> original = metadata_variant(original_, ELFABIVERSION_AMDGPU_HSA_V6, 2);
  ASSERT_FALSE(original.empty());
  const std::array<std::string_view, 2> selected = {"mk_a", "mk_b"};
  for (const ScopeKind scope : {ScopeKind::NativeLdsNoSynchronization, ScopeKind::ExecutionTrace}) {
    const FailureOr<PreparedImageArtifact> artifact = prepare_image(
        original, *target_profile("gfx1250"), selected, error_, FlatPolicy::Likely, scope);
    ASSERT_TRUE(artifact.succeeded()) << error_.message;
    EXPECT_EQ(artifact.value().facts.code_object_abi, 6u);
    EXPECT_EQ(artifact.value().image[EI_ABIVERSION], ELFABIVERSION_AMDGPU_HSA_V6);
    for (const ImageEntryFacts &entry : artifact.value().facts.entries) {
      if (entry.selected) {
        EXPECT_EQ(entry.selected->code_object_abi, 6u);
      }
    }
    const FailureOr<std::vector<uint8_t>> encoded = encode_image_facts(artifact.value().facts);
    ASSERT_TRUE(encoded.succeeded());
    const FailureOr<ImageFacts> decoded = decode_image_facts(encoded.value());
    ASSERT_TRUE(decoded.succeeded());
    EXPECT_EQ(decoded.value(), artifact.value().facts);
    util::StringDiagnostic diagnostic;
    EXPECT_TRUE(verify_artifact_images(decoded.value(), original, artifact.value().image,
                                       diagnostic.emitter())
                    .succeeded())
        << diagnostic.message();
  }
}

TEST_F(ConSanPrepareImage, V6ClusterRequirementsFollowSelectedAndNativeCapabilities) {
  struct ClusterCase {
    std::vector<uint8_t> encoding;
    bool selected;
    bool native;
  };
  const std::array<std::string_view, 1> selected = {"mk_a"};
  for (const ClusterCase &cluster : {
           ClusterCase{{0x93, 0, 0, 0}, true, true},
           ClusterCase{{0x93, 1, 1, 1}, true, true},
           ClusterCase{{0x93, 2, 1, 1}, false, true},
           ClusterCase{{0x93, 0, 1, 1}, false, false},
           ClusterCase{{0x92, 1, 1}, false, false},
           ClusterCase{{0xc0}, false, false},
       }) {
    for (const std::string_view name : {"mk_a", "mk_c"}) {
      SCOPED_TRACE(name);
      SCOPED_TRACE(::testing::PrintToString(cluster.encoding));
      const std::vector<uint8_t> original =
          metadata_variant(original_, ELFABIVERSION_AMDGPU_HSA_V6, 2, false, {},
                           {.kernel = name, .name = ".cluster_dims", .encoding = cluster.encoding});
      ASSERT_FALSE(original.empty());
      const FailureOr<PreparedImageArtifact> artifact =
          prepare_image(original, *target_profile("gfx1250"), selected, error_, FlatPolicy::Likely,
                        ScopeKind::ExecutionTrace);
      EXPECT_EQ(artifact.succeeded(), name == "mk_a" ? cluster.selected : cluster.native)
          << error_.message;
    }
  }
}

TEST_F(ConSanPrepareImage, UnspecifiedKernargExtentsUseMetadataInSupportedVersions) {
  const std::array<std::string_view, 2> selected = {"mk_a", "mk_b"};
  for (const uint32_t abi : {4u, 5u, 6u}) {
    SCOPED_TRACE(abi);
    const std::vector<uint8_t> original = unspecified_kernarg_sizes(
        metadata_variant(original_, static_cast<uint8_t>(abi - 2), abi == 4 ? 1 : 2, abi == 4,
                         abi == 4 ? "generic" : "global"));
    ASSERT_FALSE(original.empty());
    const std::vector<uint8_t> untouched = original;
    const FailureOr<InputProgram> input =
        build_image_entry_program(original, *target_profile("gfx1250"), "mk_a", error_);
    ASSERT_TRUE(input.succeeded()) << error_.message;
    EXPECT_EQ(input.value().kernel.descriptor.kernarg_size, 0u);
    EXPECT_EQ(input.value().original_kernarg_bytes, 16u);
    for (const ScopeKind scope :
         {ScopeKind::NativeLdsNoSynchronization, ScopeKind::ExecutionTrace}) {
      SCOPED_TRACE(static_cast<uint32_t>(scope));
      const FailureOr<PreparedImageArtifact> artifact = prepare_image(
          original, *target_profile("gfx1250"), selected, error_, FlatPolicy::Likely, scope);
      ASSERT_TRUE(artifact.succeeded()) << error_.message;
      EXPECT_EQ(artifact.value().facts.code_object_abi, abi);
      ASSERT_EQ(artifact.value().facts.entries.size(), 3u);
      const AmdGpuCodeObject prepared(artifact.value().image.data(), artifact.value().image.size());
      const Section *text = prepared.text_sections().front();
      const std::vector<KernelDescriptorInfo> kernels =
          scan_kernel_descriptors(artifact.value().image, text->sectionOffset(), text->size());
      ASSERT_EQ(kernels.size(), 3u);
      for (size_t index = 0; index < kernels.size(); ++index) {
        const ImageEntryFacts &entry = artifact.value().facts.entries[index];
        const uint32_t effective = index == 0 ? 16 : index == 1 ? 32 : 24;
        EXPECT_EQ(entry.binding.original_kernarg_bytes, effective);
        if (!entry.selected) {
          EXPECT_EQ(kernels[index].descriptor.kernarg_size, 0u);
          continue;
        }
        EXPECT_EQ(entry.selected->entry.original_kernarg_bytes, effective);
        const std::optional<KernargExtensionLayout> wrapper =
            make_kernarg_extension_layout(effective, kContextPointerPayloads);
        ASSERT_TRUE(wrapper);
        EXPECT_EQ(kernels[index].descriptor.kernarg_size, wrapper->wrapper_size);
      }
      util::StringDiagnostic diagnostic;
      EXPECT_TRUE(verify_artifact_images(artifact.value().facts, original, artifact.value().image,
                                         diagnostic.emitter())
                      .succeeded())
          << diagnostic.message();
    }
    EXPECT_EQ(original, untouched);
  }
}

#ifdef CONSAN_MULTI_ENTRY_PC_FLOW_FIXTURE
TEST_F(ConSanPrepareImage, TraceKeepsOriginalPcBuildersAndCountsOnlyHardwareBoundaries) {
  const std::vector<uint8_t> original = test::read_fixture(CONSAN_MULTI_ENTRY_PC_FLOW_FIXTURE);
  ASSERT_FALSE(original.empty());
  const std::vector<uint8_t> unchanged = original;
  const TargetProfile &target = *target_profile("gfx1250");
  const std::array<std::string_view, 1> selected = {"mk_a"};
  EXPECT_TRUE(build_image_entry_program(original, target, "mk_a", error_).failed());
  const FailureOr<InputProgram> input = build_image_entry_program(
      original, target, "mk_a", error_, {}, FlatPolicy::Likely, ScopeKind::ExecutionTrace);
  ASSERT_TRUE(input.succeeded()) << error_.message;
  EXPECT_EQ(input.value().original_sgprs, 32u);
  ASSERT_EQ(input.value().exit_offsets.size(), 1u);
  const FailureOr<PreparedImageArtifact> artifact = prepare_image(
      original, target, selected, error_, FlatPolicy::Likely, ScopeKind::ExecutionTrace);
  ASSERT_TRUE(artifact.succeeded()) << error_.message;
  ASSERT_EQ(artifact.value().facts.entries.size(), 3u);
  ASSERT_TRUE(artifact.value().facts.entries.front().selected);
  EXPECT_FALSE(artifact.value().facts.entries[1].selected);
  EXPECT_FALSE(artifact.value().facts.entries[2].selected);
  const Manifest &manifest = *artifact.value().facts.entries.front().selected;
  EXPECT_EQ(manifest.scope, ScopeKind::ExecutionTrace);
  EXPECT_TRUE(manifest.sites.empty());
  ASSERT_EQ(manifest.boundaries.size(), 2u);
  EXPECT_EQ(manifest.boundaries[0].kind, BoundaryKind::Entry);
  EXPECT_EQ(manifest.boundaries[0].original_offset, input.value().kernel.entry_text_offset);
  EXPECT_EQ(manifest.boundaries[1].kind, BoundaryKind::Exit);
  EXPECT_EQ(manifest.boundaries[1].original_offset, input.value().exit_offsets.front());

  const AmdGpuCodeObject source(original.data(), original.size());
  const AmdGpuCodeObject prepared(artifact.value().image.data(), artifact.value().image.size());
  ASSERT_EQ(source.text_sections().size(), 1u);
  ASSERT_EQ(prepared.text_sections().size(), 1u);
  const std::unique_ptr<Decoder> decoder =
      Decoder::create(default_isa_target_registry(), target.public_id);
  ASSERT_NE(decoder, nullptr);
  const std::array<uint64_t, 1> roots = {input.value().kernel.entry_text_offset};
  const FailureOr<std::vector<std::unique_ptr<BasicBlock>>> blocks =
      BasicBlock::build_reachable(source, *decoder, target.arch, roots);
  ASSERT_TRUE(blocks.succeeded());
  size_t getpc_count = 0;
  size_t call_count = 0;
  size_t return_count = 0;
  for (const std::unique_ptr<BasicBlock> &block : blocks.value())
    for (const Instruction &instruction : block->instructions()) {
      getpc_count += instruction.mnemonic() == "s_get_pc_i64";
      call_count += instruction.mnemonic() == "s_swap_pc_i64";
      return_count += instruction.mnemonic() == "s_set_pc_i64";
    }
  EXPECT_EQ(getpc_count, 1u);
  EXPECT_EQ(call_count, 2u);
  EXPECT_EQ(return_count, 1u);
  const Section &source_text = *source.text_sections().front();
  const Section &prepared_text = *prepared.text_sections().front();
  EXPECT_EQ(prepared_text.vaddr(), source_text.vaddr());
  ASSERT_GE(prepared_text.size(), source_text.size());
  const std::span<const uint8_t> source_bytes(reinterpret_cast<const uint8_t *>(source_text.data()),
                                              source_text.size());
  const std::span<const uint8_t> prepared_bytes(
      reinterpret_cast<const uint8_t *>(prepared_text.data()), prepared_text.size());
  const uint64_t exit = input.value().exit_offsets.front();
  ASSERT_LE(exit + sizeof(uint32_t), source_bytes.size());
  // Entry instrumentation is appended. Only the original endpgm is replaced;
  // get-PC chains, both calls, leaf return and native siblings keep their PCs.
  EXPECT_TRUE(
      std::equal(source_bytes.begin(), source_bytes.begin() + exit, prepared_bytes.begin()));
  EXPECT_TRUE(std::equal(source_bytes.begin() + exit + sizeof(uint32_t), source_bytes.end(),
                         prepared_bytes.begin() + exit + sizeof(uint32_t)));
  EXPECT_FALSE(std::equal(source_bytes.begin() + exit,
                          source_bytes.begin() + exit + sizeof(uint32_t),
                          prepared_bytes.begin() + exit));
  util::StringDiagnostic diagnostic;
  EXPECT_TRUE(verify_artifact_images(artifact.value().facts, original, artifact.value().image,
                                     diagnostic.emitter())
                  .succeeded())
      << diagnostic.message();
  EXPECT_EQ(original, unchanged);
}
#endif

#ifdef CONSAN_MULTI_ENTRY_PC_FLOW_MULTI_FIXTURE
TEST_F(ConSanPrepareImage,
       TraceKeepsCompleteMultiTargetCallsThroughFinalCfgAndCanonicalPreparation) {
  const std::vector<uint8_t> original =
      test::read_fixture(CONSAN_MULTI_ENTRY_PC_FLOW_MULTI_FIXTURE);
  ASSERT_FALSE(original.empty());
  const std::vector<uint8_t> unchanged = original;
  const TargetProfile &target = *target_profile("gfx1250");
  const std::array<std::string_view, 1> selected = {"mk_a"};
  EXPECT_TRUE(build_image_entry_program(original, target, "mk_a", error_).failed());
  const FailureOr<InputProgram> input = build_image_entry_program(
      original, target, "mk_a", error_, {}, FlatPolicy::Likely, ScopeKind::ExecutionTrace);
  ASSERT_TRUE(input.succeeded()) << error_.message;
  EXPECT_EQ(input.value().original_sgprs, 32u);
  ASSERT_EQ(input.value().exit_offsets.size(), 1u);
  // prepare_image includes final-CFG validation and canonical whole-image
  // re-lowering; each original swap-PC has a complete two-callee target set.
  const FailureOr<PreparedImageArtifact> artifact = prepare_image(
      original, target, selected, error_, FlatPolicy::Likely, ScopeKind::ExecutionTrace);
  ASSERT_TRUE(artifact.succeeded()) << error_.message;
  ASSERT_EQ(artifact.value().facts.entries.size(), 3u);
  ASSERT_TRUE(artifact.value().facts.entries.front().selected);
  EXPECT_FALSE(artifact.value().facts.entries[1].selected);
  EXPECT_FALSE(artifact.value().facts.entries[2].selected);
  const Manifest &manifest = *artifact.value().facts.entries.front().selected;
  EXPECT_EQ(manifest.scope, ScopeKind::ExecutionTrace);
  EXPECT_TRUE(manifest.sites.empty());
  ASSERT_EQ(manifest.boundaries.size(), 2u);
  EXPECT_EQ(manifest.boundaries[0].kind, BoundaryKind::Entry);
  EXPECT_EQ(manifest.boundaries[0].original_offset, input.value().kernel.entry_text_offset);
  EXPECT_EQ(manifest.boundaries[1].kind, BoundaryKind::Exit);
  EXPECT_EQ(manifest.boundaries[1].original_offset, input.value().exit_offsets.front());

  const AmdGpuCodeObject source(original.data(), original.size());
  const AmdGpuCodeObject prepared(artifact.value().image.data(), artifact.value().image.size());
  ASSERT_EQ(source.text_sections().size(), 1u);
  ASSERT_EQ(prepared.text_sections().size(), 1u);
  const std::unique_ptr<Decoder> decoder =
      Decoder::create(default_isa_target_registry(), target.public_id);
  ASSERT_NE(decoder, nullptr);
  const std::array<uint64_t, 1> roots = {input.value().kernel.entry_text_offset};
  const FailureOr<std::vector<std::unique_ptr<BasicBlock>>> blocks =
      BasicBlock::build_reachable(source, *decoder, target.arch, roots);
  ASSERT_TRUE(blocks.succeeded());
  size_t getpc_count = 0;
  size_t call_count = 0;
  size_t return_count = 0;
  size_t call_blocks = 0;
  for (const std::unique_ptr<BasicBlock> &block : blocks.value()) {
    if (!block->call_edges().empty()) {
      ++call_blocks;
      ASSERT_EQ(block->call_edges().size(), 2u);
      ASSERT_EQ(block->static_indirect_call_fixups().size(), 2u);
      std::vector<uint64_t> targets;
      for (const IndirectCallFixup &fixup : block->static_indirect_call_fixups()) {
        EXPECT_FALSE(fixup.source_incomplete);
        EXPECT_TRUE(fixup.source_is_call);
        targets.push_back(fixup.source_target_offset);
      }
      EXPECT_NE(targets[0], targets[1]);
      for (const BasicBlock::CallEdge &edge : block->call_edges()) {
        ASSERT_NE(edge.callee, nullptr);
        ASSERT_NE(edge.continuation, nullptr);
        EXPECT_EQ(edge.return_sreg, 24u);
        EXPECT_TRUE(std::ranges::find(targets, edge.callee->start_offset()) != targets.end());
      }
    }
    for (const Instruction &instruction : block->instructions()) {
      getpc_count += instruction.mnemonic() == "s_get_pc_i64";
      call_count += instruction.mnemonic() == "s_swap_pc_i64";
      return_count += instruction.mnemonic() == "s_set_pc_i64";
    }
  }
  EXPECT_EQ(getpc_count, 3u);
  EXPECT_EQ(call_count, 2u);
  EXPECT_EQ(return_count, 3u);
  EXPECT_EQ(call_blocks, 2u);
  // Two activation builders/callee returns plus one original static set-PC
  // long branch all retain their original offsets through final validation.
  const Section &source_text = *source.text_sections().front();
  const Section &prepared_text = *prepared.text_sections().front();
  EXPECT_EQ(prepared_text.vaddr(), source_text.vaddr());
  ASSERT_GE(prepared_text.size(), source_text.size());
  const std::span<const uint8_t> source_bytes(reinterpret_cast<const uint8_t *>(source_text.data()),
                                              source_text.size());
  const std::span<const uint8_t> prepared_bytes(
      reinterpret_cast<const uint8_t *>(prepared_text.data()), prepared_text.size());
  const uint64_t exit = input.value().exit_offsets.front();
  ASSERT_LE(exit + sizeof(uint32_t), source_bytes.size());
  // Entry instrumentation is appended. Only the original endpgm is replaced;
  // get-PC chains, both calls, leaf return and native siblings keep their PCs.
  EXPECT_TRUE(
      std::equal(source_bytes.begin(), source_bytes.begin() + exit, prepared_bytes.begin()));
  EXPECT_TRUE(std::equal(source_bytes.begin() + exit + sizeof(uint32_t), source_bytes.end(),
                         prepared_bytes.begin() + exit + sizeof(uint32_t)));
  EXPECT_FALSE(std::equal(source_bytes.begin() + exit,
                          source_bytes.begin() + exit + sizeof(uint32_t),
                          prepared_bytes.begin() + exit));
  util::StringDiagnostic diagnostic;
  EXPECT_TRUE(verify_artifact_images(artifact.value().facts, original, artifact.value().image,
                                     diagnostic.emitter())
                  .succeeded())
      << diagnostic.message();
  EXPECT_EQ(original, unchanged);
  const Instruction *choice = nullptr;
  const Instruction *first_call = nullptr;
  const Instruction *leaf_return = nullptr;
  for (const std::unique_ptr<BasicBlock> &block : blocks.value())
    for (const Instruction &instruction : block->instructions()) {
      if (choice == nullptr && instruction.mnemonic() == "s_cbranch_scc0")
        choice = &instruction;
      if (first_call == nullptr && instruction.mnemonic() == "s_swap_pc_i64")
        first_call = &instruction;
      if (instruction.mnemonic() == "s_set_pc_i64") {
        const Operand *operand = instruction.src_operand(0);
        const std::optional<RegisterRef> pair =
            operand == nullptr ? std::nullopt : operand->to_register_ref();
        if (pair && pair->cls == RegClass::SGPR && pair->index == 24 && pair->width == 2)
          leaf_return = &instruction;
      }
    }
  ASSERT_NE(choice, nullptr);
  ASSERT_NE(first_call, nullptr);
  ASSERT_NE(leaf_return, nullptr);
  for (const bool bypass_builder : {true, false}) {
    SCOPED_TRACE(bypass_builder);
    std::vector<uint8_t> malformed = original;
    uint64_t offset = 0;
    uint32_t word = 0;
    if (bypass_builder) {
      const int64_t delta = static_cast<int64_t>(first_call->src_loc()) -
                            static_cast<int64_t>(choice->src_loc() + choice->size());
      ASSERT_EQ(delta % 4, 0);
      ASSERT_GE(delta / 4, -32768);
      ASSERT_LE(delta / 4, 32767);
      // Retarget only the synthetic selector's SOPP immediate. One call path
      // now has an unconstrained PC pair despite the other concrete target.
      word = (choice->raw_encoding()[0] & 0xffff0000u) | static_cast<uint16_t>(delta / 4);
      offset = choice->src_loc();
    } else {
      const FailureOr<uint32_t> wrong_return = build_s_setpc_b64(26, target.arch);
      ASSERT_TRUE(wrong_return.succeeded());
      word = wrong_return.value();
      offset = leaf_return->src_loc();
    }
    std::memcpy(malformed.data() + source_text.sectionOffset() + offset, &word, sizeof(word));
    EXPECT_TRUE(prepare_image(malformed, target, selected, error_, FlatPolicy::Likely,
                              ScopeKind::ExecutionTrace)
                    .failed());
    EXPECT_EQ(error_.code, InputErrorCode::UnsupportedFlow);
    EXPECT_FALSE(error_.message.empty());
  }
}
#endif

#ifdef CONSAN_MULTI_ENTRY_PRELOAD_FIXTURE
TEST_F(ConSanPrepareImage, TraceRestores26PreloadedInputsAndRetainsNativeSiblings) {
  const std::vector<uint8_t> fixture = test::read_fixture(CONSAN_MULTI_ENTRY_PRELOAD_FIXTURE);
  ASSERT_FALSE(fixture.empty());
  const std::array<std::string_view, 1> selected = {"mk_a"};
  const TargetProfile &target = *target_profile("gfx1250");
  for (const bool v4_unspecified : {false, true}) {
    SCOPED_TRACE(v4_unspecified);
    const std::vector<uint8_t> original =
        v4_unspecified ? unspecified_kernarg_sizes(metadata_variant(
                             fixture, ELFABIVERSION_AMDGPU_HSA_V4, 1, true, "generic"))
                       : fixture;
    ASSERT_FALSE(original.empty());
    const std::vector<uint8_t> unchanged = original;
    EXPECT_TRUE(build_image_entry_program(original, target, "mk_a", error_).failed());
    const FailureOr<InputProgram> input = build_image_entry_program(
        original, target, "mk_a", error_, {}, FlatPolicy::Likely, ScopeKind::ExecutionTrace);
    ASSERT_TRUE(input.succeeded()) << error_.message;
    EXPECT_EQ(input.value().original_kernarg_bytes, 176u);
    EXPECT_EQ(kernarg_preload_length(input.value().kernel.descriptor), 26u);
    EXPECT_EQ(kernel_descriptor_user_sgpr_count(target.arch, input.value().kernel.descriptor), 28u);
    const FailureOr<PreparedImageArtifact> artifact = prepare_image(
        original, target, selected, error_, FlatPolicy::Likely, ScopeKind::ExecutionTrace);
    ASSERT_TRUE(artifact.succeeded()) << error_.message;
    ASSERT_EQ(artifact.value().facts.entries.size(), 3u);
    const Manifest &manifest = *artifact.value().facts.entries.front().selected;
    EXPECT_EQ(manifest.entry.original_kernarg_bytes, 176u);
    EXPECT_EQ(manifest.entry.workgroup_id_scalar, kWorkgroupIdTtmp9Selector);
    const AmdGpuCodeObject prepared(artifact.value().image.data(), artifact.value().image.size());
    const Section *text = prepared.text_sections().front();
    const std::vector<KernelDescriptorInfo> kernels =
        scan_kernel_descriptors(artifact.value().image, text->sectionOffset(), text->size());
    ASSERT_EQ(kernels.size(), 3u);
    EXPECT_EQ(kernels[0].descriptor.kernarg_preload, 0u);
    EXPECT_EQ(kernel_descriptor_user_sgpr_count(target.arch, kernels[0].descriptor), 2u);
    constexpr uint32_t yz = amdhsa::COMPUTE_PGM_RSRC2_ENABLE_SGPR_WORKGROUP_ID_Y |
                            amdhsa::COMPUTE_PGM_RSRC2_ENABLE_SGPR_WORKGROUP_ID_Z;
    EXPECT_EQ(kernels[0].descriptor.compute_pgm_rsrc2 & yz, yz);
    const std::unique_ptr<Decoder> decoder =
        Decoder::create(default_isa_target_registry(), target.public_id);
    ASSERT_NE(decoder, nullptr);
    const std::array<uint64_t, 1> roots = {manifest.entry.prepared_entry_offset};
    const FailureOr<std::vector<std::unique_ptr<BasicBlock>>> blocks =
        BasicBlock::build_reachable(prepared, *decoder, target.arch, roots);
    ASSERT_TRUE(blocks.succeeded());
    for (const std::unique_ptr<BasicBlock> &block : blocks.value())
      for (const Instruction &instruction : block->instructions())
        for (int operand = 0; operand < instruction.num_dst_operands(); ++operand) {
          const std::optional<RegisterRef> reg =
              instruction.dst_operand(operand)->to_register_ref();
          if (reg && reg->cls == RegClass::TTMP) {
            EXPECT_FALSE(reg->index <= 7 && 7 < reg->index + reg->width);
            EXPECT_FALSE(reg->index <= 9 && 9 < reg->index + reg->width);
          }
        }
    util::StringDiagnostic diagnostic;
    EXPECT_TRUE(verify_artifact_images(artifact.value().facts, original, artifact.value().image,
                                       diagnostic.emitter())
                    .succeeded())
        << diagnostic.message();
    EXPECT_TRUE(
        plan_launch(manifest, {{64, 2, 1}, {32, 1, 1}}, manifest.entry.original_group_bytes, 0)
            .failed());
    EXPECT_TRUE(
        plan_launch(manifest, {{64, 1, 1}, {32, 2, 1}}, manifest.entry.original_group_bytes, 0)
            .failed());
    EXPECT_EQ(original, unchanged);
  }
}

TEST_F(ConSanPrepareImage, TracePreloadAdmissionKeepsMalformedAndOtherEntryModesRejected) {
  const std::vector<uint8_t> fixture = test::read_fixture(CONSAN_MULTI_ENTRY_PRELOAD_FIXTURE);
  ASSERT_FALSE(fixture.empty());
  const TargetProfile &target = *target_profile("gfx1250");
  const std::array<std::string_view, 1> selected = {"mk_a"};
  for (const uint32_t variant : {0u, 1u, 2u, 3u, 4u, 5u, 6u, 7u, 8u}) {
    SCOPED_TRACE(variant);
    std::vector<uint8_t> image = fixture;
    const AmdGpuCodeObject object(image.data(), image.size());
    const Section *text = object.text_sections().front();
    const std::vector<KernelDescriptorInfo> kernels =
        scan_kernel_descriptors(image, text->sectionOffset(), text->size());
    ASSERT_EQ(kernels.size(), 3u);
    amdhsa::kernel_descriptor_t descriptor = kernels.front().descriptor;
    if (variant == 0)
      RJ_AMDHSA_BITS_SET(descriptor.kernarg_preload, amdhsa::KERNARG_PRELOAD_SPEC_LENGTH, 25);
    if (variant == 1)
      RJ_AMDHSA_BITS_SET(descriptor.kernarg_preload, amdhsa::KERNARG_PRELOAD_SPEC_LENGTH, 32);
    if (variant == 2)
      RJ_AMDHSA_BITS_SET(descriptor.kernarg_preload, amdhsa::KERNARG_PRELOAD_SPEC_OFFSET, 19);
    if (variant == 3)
      set_kernel_descriptor_user_sgpr_count(target.arch, descriptor, 27);
    if (variant == 4)
      descriptor.compute_pgm_rsrc2 |= amdhsa::COMPUTE_PGM_RSRC2_ENABLE_SGPR_WORKGROUP_INFO;
    if (variant == 5)
      RJ_AMDHSA_BITS_SET(descriptor.compute_pgm_rsrc2,
                         amdhsa::COMPUTE_PGM_RSRC2_ENABLE_VGPR_WORKITEM_ID, 1);
    if (variant == 6)
      descriptor.kernel_code_properties |= amdhsa::KERNEL_CODE_PROPERTY_ENABLE_SGPR_DISPATCH_PTR;
    if (variant == 7) {
      descriptor.private_segment_fixed_size = 4;
      const FailureOr<amdhsa::MetadataDocument> metadata = amdhsa::MetadataDocument::parse(image);
      ASSERT_TRUE(metadata.succeeded());
      const amdhsa::MetadataValue *entries = metadata.value().root().field("amdhsa.kernels");
      ASSERT_NE(entries, nullptr);
      ASSERT_EQ(entries->array.size(), 3u);
      const amdhsa::MetadataValue *private_bytes =
          entries->array.front().field(".private_segment_fixed_size");
      ASSERT_NE(private_bytes, nullptr);
      ASSERT_EQ(private_bytes->integer, 0u);
      ASSERT_EQ(private_bytes->integer_bytes, 0u);
      const size_t payload_offset = metadata.value().payload().data() - image.data();
      image[payload_offset + private_bytes->offset] = 4;
    }
    if (variant == 8)
      descriptor.kernarg_preload =
          0; // USER28 without a qualified restore window stays outside the profile.
    std::memcpy(image.data() + kernels.front().descriptor_file_offset, &descriptor,
                sizeof(descriptor));
    EXPECT_TRUE(prepare_image(image, target, selected, error_, FlatPolicy::Likely,
                              ScopeKind::ExecutionTrace)
                    .failed());
    EXPECT_EQ(error_.code, InputErrorCode::UnsupportedEntry);
    if (variant == 7)
      EXPECT_EQ(error_.message, "entry requires no private frame");
  }
}
#endif

TEST_F(ConSanPrepareImage, VersionTargetAndPointerMismatchesRemainRejected) {
  const std::array<std::string_view, 1> selected = {"mk_a"};
  struct VersionCase {
    uint8_t abi;
    uint8_t minor;
    bool omit_target;
    std::string_view pointer_space;
  };
  for (const VersionCase version : {
           VersionCase{.abi = ELFABIVERSION_AMDGPU_HSA_V4,
                       .minor = 2,
                       .omit_target = false,
                       .pointer_space = "global"},
           VersionCase{.abi = ELFABIVERSION_AMDGPU_HSA_V5,
                       .minor = 1,
                       .omit_target = false,
                       .pointer_space = "global"},
           VersionCase{.abi = ELFABIVERSION_AMDGPU_HSA_V3,
                       .minor = 1,
                       .omit_target = false,
                       .pointer_space = "global"},
           VersionCase{.abi = ELFABIVERSION_AMDGPU_HSA_V6,
                       .minor = 1,
                       .omit_target = false,
                       .pointer_space = "global"},
           VersionCase{.abi = ELFABIVERSION_AMDGPU_HSA_V4,
                       .minor = 0,
                       .omit_target = false,
                       .pointer_space = "global"},
           VersionCase{.abi = ELFABIVERSION_AMDGPU_HSA_V5,
                       .minor = 2,
                       .omit_target = true,
                       .pointer_space = "global"},
           VersionCase{.abi = ELFABIVERSION_AMDGPU_HSA_V5,
                       .minor = 2,
                       .omit_target = false,
                       .pointer_space = "generic"},
           VersionCase{.abi = ELFABIVERSION_AMDGPU_HSA_V4,
                       .minor = 1,
                       .omit_target = true,
                       .pointer_space = "private"},
       }) {
    SCOPED_TRACE(version.abi);
    SCOPED_TRACE(version.minor);
    SCOPED_TRACE(version.pointer_space);
    const std::vector<uint8_t> image = metadata_variant(original_, version.abi, version.minor,
                                                        version.omit_target, version.pointer_space);
    ASSERT_FALSE(image.empty());
    EXPECT_TRUE(prepare_image(image, *target_profile("gfx1250"), selected, error_,
                              FlatPolicy::Likely, ScopeKind::ExecutionTrace)
                    .failed());
  }
  std::vector<uint8_t> conflicting = metadata_variant(original_, ELFABIVERSION_AMDGPU_HSA_V4, 1);
  ASSERT_FALSE(conflicting.empty());
  const FailureOr<amdhsa::MetadataDocument> metadata = amdhsa::MetadataDocument::parse(conflicting);
  ASSERT_TRUE(metadata.succeeded());
  const amdhsa::MetadataValue *target = metadata.value().root().field("amdhsa.target");
  ASSERT_NE(target, nullptr);
  const size_t processor_offset = target->string.find("gfx1250");
  ASSERT_NE(processor_offset, std::string_view::npos);
  const size_t offset =
      target->string.data() - reinterpret_cast<const char *>(conflicting.data()) + processor_offset;
  constexpr std::string_view wrong_processor = "gfx1201";
  std::copy(wrong_processor.begin(), wrong_processor.end(), conflicting.begin() + offset);
  EXPECT_TRUE(prepare_image(conflicting, *target_profile("gfx1250"), selected, error_,
                            FlatPolicy::Likely, ScopeKind::ExecutionTrace)
                  .failed());
}

TEST_F(ConSanPrepareImage, V4GenericPointersRetainWidthAndAlignmentRequirements) {
  const std::array<std::string_view, 1> selected = {"mk_b"};
  for (const bool misaligned : {false, true}) {
    SCOPED_TRACE(misaligned);
    std::vector<uint8_t> image =
        metadata_variant(original_, ELFABIVERSION_AMDGPU_HSA_V4, 1, true, "generic");
    ASSERT_FALSE(image.empty());
    const FailureOr<amdhsa::MetadataDocument> metadata = amdhsa::MetadataDocument::parse(image);
    ASSERT_TRUE(metadata.succeeded());
    const amdhsa::MetadataValue *entries = metadata.value().root().field("amdhsa.kernels");
    ASSERT_NE(entries, nullptr);
    ASSERT_EQ(entries->array.size(), 3u);
    const amdhsa::MetadataValue *arguments = entries->array[1].field(".args");
    ASSERT_NE(arguments, nullptr);
    ASSERT_FALSE(arguments->array.empty());
    const amdhsa::MetadataValue *number =
        arguments->array.front().field(misaligned ? ".offset" : ".size");
    ASSERT_NE(number, nullptr);
    ASSERT_EQ(number->integer_bytes, 0u);
    const size_t payload_offset = metadata.value().payload().data() - image.data();
    image[payload_offset + number->offset] = misaligned ? 1 : 4;
    EXPECT_TRUE(prepare_image(image, *target_profile("gfx1250"), selected, error_,
                              FlatPolicy::Likely, ScopeKind::ExecutionTrace)
                    .failed());
    EXPECT_NE(error_.message.find("metadata"), std::string::npos);
  }
}

TEST_F(ConSanPrepareImage, V4HiddenNoneSlotsAllowSelectedAndNativeEntries) {
  const std::filesystem::path fixture =
      std::filesystem::path(CONSAN_MULTI_ENTRY_FIXTURE).parent_path() /
      "multi-entry-v4-hidden-args.hsaco";
  const std::vector<uint8_t> original = test::read_fixture(fixture);
  ASSERT_FALSE(original.empty());
  ASSERT_EQ(original[EI_ABIVERSION], ELFABIVERSION_AMDGPU_HSA_V4);

  const TargetProfile &target = *target_profile("gfx1250");
  for (const std::string_view name : {"mk_a", "mk_b"}) {
    SCOPED_TRACE(name);
    const std::array<std::string_view, 1> requested = {name};
    const FailureOr<PreparationResult> result =
        prepare_image_best_effort(original, target, requested, error_);
    ASSERT_TRUE(result.succeeded()) << error_.message;
    ASSERT_TRUE(result.value().artifact);
    const ImageFacts &facts = result.value().artifact->facts;
    EXPECT_EQ(facts.code_object_abi, 4u);

    const std::vector<ImageEntryFacts>::const_iterator hidden_args_entry = std::ranges::find_if(
        facts.entries, [](const ImageEntryFacts &entry) { return entry.binding.name == "mk_b"; });
    ASSERT_NE(hidden_args_entry, facts.entries.end());
    EXPECT_EQ(hidden_args_entry->binding.original_kernarg_bytes, 96u);
    EXPECT_EQ(hidden_args_entry->disposition,
              name == "mk_b" ? EntryDisposition::Selected : EntryDisposition::Native);
  }
}

TEST_F(ConSanPrepareImage, V4HiddenNoneSlotsRetainArgumentValidation) {
  const std::filesystem::path fixture =
      std::filesystem::path(CONSAN_MULTI_ENTRY_FIXTURE).parent_path() /
      "multi-entry-v4-hidden-args.hsaco";
  const std::vector<uint8_t> original = test::read_fixture(fixture);
  const FailureOr<amdhsa::MetadataDocument> metadata = amdhsa::MetadataDocument::parse(original);
  ASSERT_TRUE(metadata.succeeded());
  const amdhsa::MetadataValue *kernels = metadata.value().root().field("amdhsa.kernels");
  ASSERT_NE(kernels, nullptr);
  ASSERT_GT(kernels->array.size(), 1u);
  ASSERT_TRUE(kernels->array[1].text_field_is(".name", "mk_b"));
  const amdhsa::MetadataValue *arguments = kernels->array[1].field(".args");
  ASSERT_NE(arguments, nullptr);
  ASSERT_FALSE(arguments->array.empty());
  const amdhsa::MetadataValue &slot = arguments->array.back();
  ASSERT_TRUE(slot.text_field_is(".value_kind", "hidden_none"));
  ASSERT_EQ(slot.integer_field(".size"), 8u);
  ASSERT_EQ(slot.integer_field(".offset"), 80u);
  const size_t payload_offset = metadata.value().payload().data() - original.data();

  // Leave mk_b native to check that inventory rejects invalid argument rows.
  const std::array<std::string_view, 1> requested = {"mk_a"};
  const TargetProfile &target = *target_profile("gfx1250");
  for (const auto &[field, value] : {std::pair<std::string_view, uint8_t>{".size", 4},
                                     {".offset", 81},    // misaligned but in bounds
                                     {".offset", 96},    // past the segment end
                                     {".offset", 72}}) { // overlaps the previous slot
    SCOPED_TRACE(field);
    SCOPED_TRACE(value);
    const amdhsa::MetadataValue *number = slot.field(field);
    ASSERT_NE(number, nullptr);
    ASSERT_EQ(number->integer_bytes, 0u);
    std::vector<uint8_t> invalid = original;
    invalid[payload_offset + number->offset] = value;
    EXPECT_TRUE(prepare_image_best_effort(invalid, target, requested, error_).failed());
    EXPECT_EQ(error_.code, InputErrorCode::InvalidImage);
    EXPECT_EQ(error_.message, "unsupported or inconsistent AMDHSA metadata/argument ABI for mk_b");
  }
}

TEST_F(ConSanPrepareImage, ExecutionTraceOwnsBoundariesAndADistinctSelectionIdentity) {
  const std::array<std::string_view, 2> selected = {"mk_a", "mk_b"};
  const FailureOr<PreparedImageArtifact> trace =
      prepare_image(original_, *target_profile("gfx1250"), selected, error_, FlatPolicy::Likely,
                    ScopeKind::ExecutionTrace);
  ASSERT_TRUE(trace.succeeded()) << error_.message;
  const FailureOr<PreparedImageArtifact> lds =
      prepare_image(original_, *target_profile("gfx1250"), selected, error_);
  ASSERT_TRUE(lds.succeeded()) << error_.message;
  EXPECT_NE(trace.value().facts.selection_profile, lds.value().facts.selection_profile);
  EXPECT_EQ(trace.value().facts.entries.size(), lds.value().facts.entries.size());
  for (const ImageEntryFacts &entry : trace.value().facts.entries) {
    if (!entry.selected)
      continue;
    const Manifest &manifest = *entry.selected;
    EXPECT_EQ(manifest.scope, ScopeKind::ExecutionTrace);
    EXPECT_EQ(manifest.options, profile_options_digest(ScopeKind::ExecutionTrace));
    EXPECT_EQ(manifest.entry.workgroup_id_scalar, kWorkgroupIdTtmp9Selector);
    EXPECT_TRUE(manifest.sites.empty());
    EXPECT_TRUE(manifest.barriers.empty());
    ASSERT_EQ(manifest.boundaries.size(), 2u);
    EXPECT_EQ(manifest.boundaries.front().kind, BoundaryKind::Entry);
    EXPECT_EQ(manifest.boundaries.back().kind, BoundaryKind::Exit);
    const FailureOr<LaunchLayout> layout =
        plan_launch(manifest, {{512, 1, 1}, {32, 1, 1}}, manifest.entry.original_group_bytes, 0);
    ASSERT_TRUE(layout.succeeded());
    EXPECT_EQ(layout.value().wave_count, 16u);
    EXPECT_EQ(layout.value().row_stride, kRowHeaderBytes);
    const FailureOr<LaunchLayout> maximum = plan_launch(manifest, {{512 * 32, 1, 1}, {32, 1, 1}},
                                                        manifest.entry.original_group_bytes, 0);
    ASSERT_TRUE(maximum.succeeded());
    EXPECT_EQ(maximum.value().workgroup_count, 512u);
    EXPECT_EQ(maximum.value().wave_count, 512u);
    EXPECT_TRUE(plan_launch(manifest, {{513 * 32, 1, 1}, {32, 1, 1}},
                            manifest.entry.original_group_bytes, 0)
                    .failed());
    const Manifest *lds_manifest = selected_manifest(lds.value().facts, entry.key);
    ASSERT_NE(lds_manifest, nullptr);
    EXPECT_TRUE(plan_launch(*lds_manifest, {{17 * 32, 1, 1}, {32, 1, 1}},
                            lds_manifest->entry.original_group_bytes, 0)
                    .failed());
  }
  const FailureOr<std::vector<uint8_t>> encoded = encode_image_facts(trace.value().facts);
  ASSERT_TRUE(encoded.succeeded());
  const FailureOr<ImageFacts> decoded = decode_image_facts(encoded.value());
  ASSERT_TRUE(decoded.succeeded());
  EXPECT_EQ(decoded.value(), trace.value().facts);
}

TEST_F(ConSanPrepareImage, ExecutionTraceBuilderRejectsStrictFlatPolicy) {
  const TargetProfile &target = *target_profile("gfx1250");
  const FailureOr<InputProgram> program = build_image_entry_program(
      original_, target, "mk_a", error_, {}, FlatPolicy::Strict, ScopeKind::ExecutionTrace);
  EXPECT_TRUE(program.failed());
  EXPECT_EQ(error_.code, InputErrorCode::UnsupportedEntry);
  EXPECT_EQ(error_.message, "FLAT policy applies only to LDS preparation");
}

TEST_F(ConSanPrepareImage, ExecutionTraceRejectsAccessSiteSelection) {
  const std::array<std::string_view, 1> selected = {"mk_a"};
  const TargetProfile &target = *target_profile("gfx1250");
  const SiteSelection sampling = {.stride = 2, .offset = 0};
  EXPECT_TRUE(prepare_image(original_, target, selected, error_, FlatPolicy::Likely,
                            ScopeKind::ExecutionTrace, sampling)
                  .failed());
  EXPECT_EQ(error_.message, "site selection applies only to the LDS profile");

  const FailureOr<PreparedImageArtifact> trace = prepare_image(
      original_, target, selected, error_, FlatPolicy::Likely, ScopeKind::ExecutionTrace);
  ASSERT_TRUE(trace.succeeded()) << error_.message;
  ASSERT_TRUE(trace.value().facts.entries.front().selected);
  Manifest manifest = *trace.value().facts.entries.front().selected;
  manifest.site_selection = sampling;
  EXPECT_TRUE(validate_manifest(manifest).failed());
}

TEST_F(ConSanPrepareImage, ExecutionTracePreparationRejectsStrictFlatPolicy) {
  const TargetProfile &target = *target_profile("gfx1250");
  const std::array<std::string_view, 1> selected = {"mk_a"};
  const FailureOr<PreparedImageArtifact> artifact = prepare_image(
      original_, target, selected, error_, FlatPolicy::Strict, ScopeKind::ExecutionTrace);
  EXPECT_TRUE(artifact.failed());
  EXPECT_EQ(error_.code, InputErrorCode::UnsupportedEntry);
  EXPECT_EQ(error_.message, "FLAT policy applies only to LDS preparation");
}

TEST_F(ConSanPrepareImage, NativeNoProbesCertificateBindsOriginalCodeBeforeArtifactAdmission) {
  const std::filesystem::path path =
      std::filesystem::path(CONSAN_MULTI_ENTRY_FIXTURE).parent_path() /
      "multi-entry-native-scalar.hsaco";
  const std::vector<uint8_t> original = test::read_fixture(path);
  ASSERT_FALSE(original.empty());
  const std::array<std::string_view, 3> requested = {"mk_a", "mk_b", "mk_c"};
  const FailureOr<PreparationResult> result =
      prepare_image_best_effort(original, *target_profile("gfx1250"), requested, error_);
  ASSERT_TRUE(result.succeeded()) << error_.message;
  ASSERT_TRUE(result.value().artifact);
  ASSERT_EQ(result.value().entries.size(), 3u);
  ASSERT_TRUE(result.value().entries.back().no_probes_needed);
  const PreparedImageArtifact &artifact = *result.value().artifact;
  const ImageEntryFacts *native =
      find_image_entry(artifact.facts, result.value().entries.back().key);
  ASSERT_NE(native, nullptr);
  EXPECT_EQ(native->disposition, EntryDisposition::Native);
  EXPECT_FALSE(native->selected);
  EXPECT_EQ(native->no_probes_needed, result.value().entries.back().no_probes_needed);
  util::StringDiagnostic diagnostic;
  ASSERT_TRUE(verify_artifact_images(artifact.facts, original, artifact.image, diagnostic.emitter())
                  .succeeded())
      << diagnostic.message();
  const FailureOr<std::vector<uint8_t>> encoded = encode_image_facts(artifact.facts);
  ASSERT_TRUE(encoded.succeeded());
  FailureOr<ImageFacts> decoded = decode_image_facts(encoded.value());
  ASSERT_TRUE(decoded.succeeded());
  EXPECT_EQ(decoded.value(), artifact.facts);
  // Valid wire shape and checksums alone cannot bind an invented certificate to
  // this original body. Runtime artifact admission rechecks its canonical hash.
  ImageFacts forged = decoded.value();
  forged.entries.back().no_probes_needed->code_sha256[0] ^= 1;
  ASSERT_TRUE(validate_image_facts(forged).succeeded());
  EXPECT_TRUE(
      verify_artifact_images(forged, original, artifact.image, diagnostic.emitter()).failed());
  EXPECT_EQ(diagnostic.message(), "no-probes-needed certificate differs from original code");
  // Moving the same proof onto a sibling entry cannot change its ownership.
  forged = decoded.value();
  forged.entries.front().no_probes_needed = native->no_probes_needed;
  EXPECT_TRUE(validate_image_facts(forged).failed());
}

TEST_F(ConSanPrepareImage, ExecutionTraceAdmitsAnEntryWithoutLdsSites) {
  const TargetProfile &target = *target_profile("gfx1250");
  const FailureOr<InputProgram> source =
      build_image_entry_program(original_, target, "mk_a", error_);
  ASSERT_TRUE(source.succeeded()) << error_.message;
  ASSERT_FALSE(source.value().accesses.empty());
  constexpr util::FailureOr<uint32_t> nop = build_s_nop(0, IsaFamily::Cdna5);
  static_assert(nop.succeeded());
  for (const NativeLdsAccess &access : source.value().accesses) {
    const size_t offset = source.value().text_file_offset + access.original_offset;
    ASSERT_LE(offset + 2 * sizeof(uint32_t), original_.size());
    std::memcpy(original_.data() + offset, &nop.value(), sizeof(uint32_t));
    std::memcpy(original_.data() + offset + sizeof(uint32_t), &nop.value(), sizeof(uint32_t));
  }
  EXPECT_TRUE(build_image_entry_program(original_, target, "mk_a", error_).failed());
  EXPECT_EQ(error_.code, InputErrorCode::UnsupportedAccess);
  const std::array<std::string_view, 1> selected = {"mk_a"};
  const FailureOr<PreparedImageArtifact> trace = prepare_image(
      original_, target, selected, error_, FlatPolicy::Likely, ScopeKind::ExecutionTrace);
  ASSERT_TRUE(trace.succeeded()) << error_.message;
  const Manifest *manifest =
      selected_manifest(trace.value().facts, source.value().kernel.descriptor_file_offset);
  ASSERT_NE(manifest, nullptr);
  EXPECT_TRUE(manifest->sites.empty());
  EXPECT_TRUE(manifest->barriers.empty());
  EXPECT_EQ(manifest->boundaries.size(), 2u);
}

struct TraceBodyHazard {
  uint32_t word;
  bool at_epilogue;
  bool native_allowed;
  const char *mnemonic;
  const char *diagnostic;
};

class ConSanTraceBodyQualification : public ConSanPrepareImage,
                                     public ::testing::WithParamInterface<TraceBodyHazard> {};

TEST_P(ConSanTraceBodyQualification, RejectsSelectedHazardAndAppliesNativeSiblingQualification) {
  const TargetProfile &target = *target_profile("gfx1250");
  const FailureOr<InputProgram> baseline = build_image_entry_program(
      original_, target, "mk_a", error_, {}, FlatPolicy::Likely, ScopeKind::ExecutionTrace);
  ASSERT_TRUE(baseline.succeeded()) << error_.message;
  ASSERT_EQ(baseline.value().exit_offsets.size(), 1u);
  const uint64_t begin = baseline.value().kernel.entry_text_offset;
  const uint64_t end = baseline.value().exit_offsets.front();
  const TraceBodyHazard hazard = GetParam();
  const uint64_t offset = hazard.at_epilogue ? end - 4 : begin + 0x10;
  ASSERT_GT(offset, begin);
  ASSERT_LT(offset, end);
  const size_t file_offset = baseline.value().text_file_offset + offset;
  std::memcpy(original_.data() + file_offset, &hazard.word, sizeof(hazard.word));
  std::unique_ptr<Decoder> decoder =
      Decoder::create(default_isa_target_registry(), target.public_id);
  ASSERT_NE(decoder, nullptr);
  const std::array<uint32_t, 1> words = {hazard.word};
  const DecodeResult decoded = decoder->decode_window(words);
  ASSERT_TRUE(decoded.succeeded());
  EXPECT_EQ(decoded.value()->mnemonic(), hazard.mnemonic);
  if (hazard.at_epilogue) {
    EXPECT_EQ(decoded.value()->raw_encoding()[0] & 0x7f, 3u);
    // This is the valid release/endpgm epilogue, not an arbitrary body release.
    uint32_t actual_exit = 0;
    std::memcpy(&actual_exit, original_.data() + baseline.value().text_file_offset + end, 4);
    const std::array<uint32_t, 1> actual_words = {actual_exit};
    const DecodeResult exit = decoder->decode_window(actual_words);
    ASSERT_TRUE(exit.succeeded());
    EXPECT_EQ(exit.value()->mnemonic(), "s_endpgm");
  }
  EXPECT_TRUE(build_image_entry_program(original_, target, "mk_a", error_, {}, FlatPolicy::Likely,
                                        ScopeKind::ExecutionTrace)
                  .failed());
  EXPECT_EQ(error_.code, InputErrorCode::UnsupportedFlow);
  EXPECT_EQ(error_.text_offset, offset);
  EXPECT_EQ(error_.message, hazard.diagnostic);
  const std::array<std::string_view, 1> selected = {"mk_a"};
  EXPECT_TRUE(prepare_image(original_, target, selected, error_, FlatPolicy::Likely,
                            ScopeKind::ExecutionTrace)
                  .failed());
  EXPECT_EQ(error_.code, InputErrorCode::UnsupportedFlow);
  EXPECT_EQ(error_.text_offset, offset);

  const std::array<std::string_view, 1> sibling = {"mk_b"};
  const FailureOr<PreparedImageArtifact> artifact = prepare_image(
      original_, target, sibling, error_, FlatPolicy::Likely, ScopeKind::ExecutionTrace);
  if (!hazard.native_allowed) {
    ASSERT_TRUE(artifact.failed());
    EXPECT_EQ(error_.code, InputErrorCode::UnsupportedInstruction);
    EXPECT_EQ(error_.text_offset, offset);
    EXPECT_EQ(error_.message,
              "native entry 'mk_a' reads PC; PC-relative data references are not preserved");
    return;
  }
  ASSERT_TRUE(artifact.succeeded()) << error_.message;
  AmdGpuCodeObject object(artifact.value().image.data(), artifact.value().image.size());
  bool checked_text = false;
  for (const std::unique_ptr<Section> &section : object.all_sections()) {
    if (section->name() != ".text")
      continue;
    ASSERT_GE(section->size(), end + 4);
    EXPECT_EQ(std::memcmp(section->data() + begin,
                          original_.data() + baseline.value().text_file_offset + begin,
                          end + 4 - begin),
              0);
    checked_text = true;
  }
  EXPECT_TRUE(checked_text);
}

INSTANTIATE_TEST_SUITE_P(
    OriginalBody, ConSanTraceBodyQualification,
    ::testing::Values(
        TraceBodyHazard{0xbe8a4700u, false, false, "s_get_pc_i64",
                        "execution tracing does not admit guest code-address introspection"},
        TraceBodyHazard{0xbfb60003u, true, true, "s_sendmsg",
                        "execution tracing does not admit guest VGPR deallocation"}));

TEST_F(ConSanPrepareImage, WholeImageHasIndependentEntryPlansAndNativeSibling) {
  const std::array<std::string_view, 2> entries = {"mk_a", "mk_b"};
  const FailureOr<PreparedImageArtifact> artifact =
      prepare_image(original_, *target_profile("gfx1250"), entries, error_);
  ASSERT_TRUE(artifact.succeeded()) << error_.message;
  const ImageFacts &facts = artifact.value().facts;
  ASSERT_EQ(facts.entries.size(), 3u);
  const ImageEntryFacts &first = facts.entries[0];
  const ImageEntryFacts &second = facts.entries[1];
  const ImageEntryFacts &native = facts.entries[2];
  ASSERT_TRUE(first.selected);
  ASSERT_TRUE(second.selected);
  EXPECT_FALSE(native.selected);
  EXPECT_EQ(first.binding.name, "mk_a");
  EXPECT_EQ(second.binding.name, "mk_b");
  EXPECT_EQ(native.binding.name, "mk_c");
  EXPECT_EQ(first.binding.original_kernarg_bytes, 16u);
  EXPECT_EQ(second.binding.original_kernarg_bytes, 32u);
  EXPECT_NE(first.binding.prepared_sgprs, second.binding.prepared_sgprs);
  EXPECT_NE(first.binding.prepared_vgprs, second.binding.prepared_vgprs);
  EXPECT_NE(first.binding.prepared_entry_offset, second.binding.prepared_entry_offset);
  EXPECT_EQ(first.selected->sites.size(), 2u);
  EXPECT_EQ(second.selected->sites.size(), 2u);
  EXPECT_EQ(first.selected->entry.id, 0u);
  EXPECT_EQ(second.selected->entry.id, 0u);
  EXPECT_NE(first.selected->sites[0].original_offset, second.selected->sites[0].original_offset);
  EXPECT_EQ(native.binding.original_kernarg_bytes, 24u);
  EXPECT_EQ(native.binding.original_group_bytes, native.binding.prepared_group_bytes);
  EXPECT_EQ(native.original_sgprs, native.binding.prepared_sgprs);
  EXPECT_EQ(native.original_vgprs, native.binding.prepared_vgprs);

  const FailureOr<PreparedImageArtifact> strict =
      prepare_image(original_, *target_profile("gfx1250"), entries, error_, FlatPolicy::Strict);
  ASSERT_TRUE(strict.succeeded()) << error_.message;
  const ImageFacts &strict_facts = strict.value().facts;
  ASSERT_EQ(strict_facts.entries.size(), facts.entries.size());
  EXPECT_NE(strict_facts.selection_profile, facts.selection_profile);
  for (size_t i = 0; i < entries.size(); ++i) {
    ASSERT_TRUE(strict_facts.entries[i].selected);
    EXPECT_EQ(strict_facts.entries[i].selected->options, mvp_options_digest(FlatPolicy::Strict));
    EXPECT_EQ(facts.entries[i].selected->options, mvp_options_digest(FlatPolicy::Likely));
  }
  EXPECT_EQ(strict_facts.entries[2], native);
  util::StringDiagnostic contract_error;
  EXPECT_TRUE(
      verify_artifact_images(facts, original_, artifact.value().image, contract_error.emitter())
          .succeeded())
      << contract_error.message();
  const FailureOr<std::vector<uint8_t>> encoded = encode_image_facts(facts);
  ASSERT_TRUE(encoded.succeeded());
  const FailureOr<ImageFacts> decoded = decode_image_facts(encoded.value());
  ASSERT_TRUE(decoded.succeeded());
  EXPECT_EQ(decoded.value(), facts);
  AmdGpuCodeObject object(artifact.value().image.data(), artifact.value().image.size());
  bool extensions_found = false;
  for (const std::unique_ptr<Section> &section : object.all_sections()) {
    if (section->name() != kKernargExtensionMetadataSectionName) {
      continue;
    }
    const std::optional<std::vector<KernargExtensionMetadata>> records =
        parse_kernarg_extension_metadata(
            {reinterpret_cast<const uint8_t *>(section->data()), section->size()});
    ASSERT_TRUE(records);
    ASSERT_EQ(records->size(), 2u);
    EXPECT_EQ((*records)[0].kernel_name, "mk_a");
    EXPECT_EQ((*records)[1].kernel_name, "mk_b");
    EXPECT_EQ((*records)[0].original_kernarg_size, 16u);
    EXPECT_EQ((*records)[1].original_kernarg_size, 32u);
    extensions_found = true;
  }
  EXPECT_TRUE(extensions_found);
}

TEST_F(ConSanPrepareImage, PreservesNativeVgprsAboveSelectedLimit) {
  const std::filesystem::path path =
      std::filesystem::path(CONSAN_MULTI_ENTRY_FIXTURE).parent_path() /
      "multi-entry-native-wide-vgprs.hsaco";
  const std::vector<uint8_t> baseline = test::read_fixture(path);
  ASSERT_FALSE(baseline.empty());
  for (const uint32_t count : {384u, 1024u}) {
    SCOPED_TRACE(count);
    std::vector<uint8_t> original = baseline;
    const AmdGpuCodeObject object(original.data(), original.size());
    ASSERT_TRUE(object.is_valid());
    ASSERT_EQ(object.text_sections().size(), 1u);
    const Section &text = *object.text_sections().front();
    const std::vector<KernelDescriptorInfo> kernels =
        scan_kernel_descriptors(original, text.sectionOffset(), text.size());
    const std::vector<KernelDescriptorInfo>::const_iterator sibling =
        std::ranges::find(kernels, std::string("mk_c"), &KernelDescriptorInfo::kernel_name);
    ASSERT_NE(sibling, kernels.end());
    KernelDescriptorInfo kernel = *sibling;
    RJ_AMDHSA_BITS_SET(kernel.descriptor.compute_pgm_rsrc1,
                       amdhsa::COMPUTE_PGM_RSRC1_GRANULATED_WORKITEM_VGPR_COUNT, count / 16 - 1);
    std::memcpy(original.data() + kernel.descriptor_file_offset, &kernel.descriptor,
                sizeof(kernel.descriptor));
    ASSERT_TRUE(
        amdhsa::update_resource_metadata(original, kernel, kernel.descriptor, std::nullopt, count)
            .succeeded());
    const FailureOr<MetadataResources> metadata =
        inspect_metadata(original, kernel, nullptr, MetadataPolicy::Native);
    ASSERT_TRUE(metadata.succeeded());
    EXPECT_EQ(metadata.value().vgprs, count);
    ASSERT_TRUE(inspect_native_image(original, "gfx1250").succeeded());
    const std::array<std::string_view, 2> selected = {"mk_a", "mk_b"};
    const FailureOr<PreparedImageArtifact> artifact =
        prepare_image(original, *target_profile("gfx1250"), selected, error_);
    EXPECT_TRUE(artifact.succeeded()) << error_.message;
    if (artifact.failed())
      continue;
    const ImageEntryFacts &native = artifact.value().facts.entries.back();
    ASSERT_EQ(native.binding.name, "mk_c");
    EXPECT_EQ(native.disposition, EntryDisposition::Native);
    EXPECT_EQ(native.original_vgprs, count);
    EXPECT_EQ(native.binding.prepared_vgprs, count);
    util::StringDiagnostic diagnostic;
    EXPECT_TRUE(verify_artifact_images(artifact.value().facts, original, artifact.value().image,
                                       diagnostic.emitter())
                    .succeeded())
        << diagnostic.message();
    const FailureOr<std::vector<uint8_t>> encoded = encode_image_facts(artifact.value().facts);
    ASSERT_TRUE(encoded.succeeded());
    const FailureOr<ImageFacts> decoded = decode_image_facts(encoded.value());
    ASSERT_TRUE(decoded.succeeded());
    EXPECT_EQ(decoded.value(), artifact.value().facts);

    // Counts can fit the target while exceeding an individual descriptor.
    KernelDescriptorInfo undersized = kernel;
    RJ_AMDHSA_BITS_SET(undersized.descriptor.compute_pgm_rsrc1,
                       amdhsa::COMPUTE_PGM_RSRC1_GRANULATED_WORKITEM_VGPR_COUNT, count / 16 - 2);
    std::vector<uint8_t> invalid_original = original;
    std::memcpy(invalid_original.data() + kernel.descriptor_file_offset, &undersized.descriptor,
                sizeof(undersized.descriptor));
    EXPECT_TRUE(
        inspect_metadata(invalid_original, undersized, nullptr, MetadataPolicy::Native).failed());
    EXPECT_TRUE(inspect_native_image(invalid_original, "gfx1250").failed());
    EXPECT_TRUE(
        prepare_image(invalid_original, *target_profile("gfx1250"), selected, error_).failed());

    std::vector<uint8_t> changed = artifact.value().image;
    // Preserve the prepared entry address; only shrink its register allocation.
    const size_t rsrc1_offset = native.binding.prepared_descriptor_offset +
                                offsetof(amdhsa::kernel_descriptor_t, compute_pgm_rsrc1);
    std::memcpy(changed.data() + rsrc1_offset, &undersized.descriptor.compute_pgm_rsrc1,
                sizeof(undersized.descriptor.compute_pgm_rsrc1));
    ImageFacts facts = artifact.value().facts;
    facts.prepared.sha256 = digest(changed);
    for (ImageEntryFacts &entry : facts.entries)
      if (entry.selected)
        entry.selected->prepared = facts.prepared;
    ASSERT_TRUE(validate_image_facts(facts).succeeded());
    EXPECT_TRUE(verify_artifact_images(facts, original, changed, diagnostic.emitter()).failed());
    EXPECT_NE(diagnostic.message().find("metadata"), std::string::npos);
  }
}

TEST_F(ConSanPrepareImage, SelectsOriginalOffsetsIndependentlyForEachEntry) {
  const std::array<std::string_view, 2> entries = {"mk_b", "mk_a"};
  const TargetProfile &target = *target_profile("gfx1250");
  const FailureOr<PreparedImageArtifact> dense = prepare_image(original_, target, entries, error_);
  ASSERT_TRUE(dense.succeeded()) << error_.message;
  const FailureOr<PreparedImageArtifact> explicit_dense =
      prepare_image(original_, target, entries, error_, FlatPolicy::Likely,
                    ScopeKind::NativeLdsNoSynchronization, {.stride = 1, .offset = 0});
  ASSERT_TRUE(explicit_dense.succeeded()) << error_.message;
  EXPECT_EQ(explicit_dense.value().facts, dense.value().facts);
  EXPECT_EQ(explicit_dense.value().image, dense.value().image);
  for (uint32_t residue : {0u, 1u}) {
    const SiteSelection policy = {.stride = 3, .offset = residue};
    const FailureOr<PreparedImageArtifact> sampled =
        prepare_image(original_, target, entries, error_, FlatPolicy::Likely,
                      ScopeKind::NativeLdsNoSynchronization, policy);
    ASSERT_TRUE(sampled.succeeded()) << error_.message;
    const ImageFacts &facts = sampled.value().facts;
    EXPECT_NE(facts.selection_profile, dense.value().facts.selection_profile);
    for (size_t index = 0; index < entries.size(); ++index) {
      const Manifest &baseline = *dense.value().facts.entries[index].selected;
      const Manifest &manifest = *facts.entries[index].selected;
      ASSERT_EQ(manifest.sites.size(), 1u);
      ASSERT_EQ(manifest.excluded_sites.size(), 1u);
      EXPECT_EQ(manifest.site_selection, policy);
      EXPECT_EQ(manifest.sites.front().original_offset, baseline.sites[residue].original_offset);
      EXPECT_EQ(manifest.excluded_sites.front().original_offset,
                baseline.sites[1 - residue].original_offset);
      Manifest wrong = manifest;
      wrong.site_selection.offset = 1 - residue;
      EXPECT_TRUE(validate_manifest(wrong).failed());
    }
    ASSERT_FALSE(facts.entries.back().selected);
    const FailureOr<std::vector<uint8_t>> encoded = encode_image_facts(facts);
    ASSERT_TRUE(encoded.succeeded());
    const FailureOr<ImageFacts> decoded = decode_image_facts(encoded.value());
    ASSERT_TRUE(decoded.succeeded());
    EXPECT_EQ(decoded.value(), facts);
    ImageFacts wrong = facts;
    wrong.selection_profile = dense.value().facts.selection_profile;
    EXPECT_TRUE(validate_image_facts(wrong).failed());
  }
}

TEST_F(ConSanPrepareImage, WorkgroupSelectionSharesOneProfileAcrossSelectedEntries) {
  const std::array<std::string_view, 2> entries = {"mk_b", "mk_a"};
  const SiteSelection sites = {.stride = 2, .offset = 1};
  const WorkgroupSelection groups = {.stride = 1u << 24, .offset = (1u << 24) - 1};
  const FailureOr<PreparedImageArtifact> sampled =
      prepare_image(original_, *target_profile("gfx1250"), entries, error_, FlatPolicy::Likely,
                    ScopeKind::NativeLdsNoSynchronization, sites, groups, {}, 8);
  ASSERT_TRUE(sampled.succeeded()) << error_.message;
  const FailureOr<std::vector<uint8_t>> bytes = encode_image_facts(sampled.value().facts);
  ASSERT_TRUE(bytes.succeeded());
  FailureOr<ImageFacts> decoded = decode_image_facts(bytes.value());
  ASSERT_TRUE(decoded.succeeded());
  for (const ImageEntryFacts &entry : decoded.value().entries) {
    if (entry.selected) {
      EXPECT_EQ(entry.selected->address_groups_per_site, 8u);
      EXPECT_EQ(entry.selected->site_selection, sites);
      EXPECT_EQ(entry.selected->workgroup_selection, groups);
    }
  }
  decoded.value().entries[0].selected->workgroup_selection = {};
  EXPECT_TRUE(validate_image_facts(decoded.value()).failed());
}

TEST_F(ConSanPrepareImage, CellAndWorkgroupSelectionComposeAcrossSelectedEntries) {
  const std::array<std::string_view, 2> entries = {"mk_a", "mk_b"};
  const TargetProfile &target = *target_profile("gfx1250");
  constexpr ScopeKind scope = ScopeKind::NativeLdsNoSynchronization;
  const SiteSelection sites = {.stride = 2, .offset = 1};
  const WorkgroupSelection groups = {.stride = 4, .offset = 2};
  const CellSelection cells = {.stride = 1u << 24, .offset = 3};
  constexpr uint32_t quota = 8;
  const FailureOr<PreparedImageArtifact> sampled = prepare_image(
      original_, target, entries, error_, FlatPolicy::Likely, scope, sites, groups, cells, quota);
  ASSERT_TRUE(sampled.succeeded()) << error_.message;
  const FailureOr<PreparationResult> best_effort = prepare_image_best_effort(
      original_, target, entries, error_, FlatPolicy::Likely, scope, sites, groups, cells, quota);
  ASSERT_TRUE(best_effort.succeeded()) << error_.message;
  ASSERT_TRUE(best_effort.value().artifact);
  EXPECT_EQ(best_effort.value().artifact->facts, sampled.value().facts);
  EXPECT_EQ(best_effort.value().artifact->image, sampled.value().image);
  const FailureOr<std::vector<uint8_t>> bytes = encode_image_facts(sampled.value().facts);
  ASSERT_TRUE(bytes.succeeded());
  FailureOr<ImageFacts> decoded = decode_image_facts(bytes.value());
  ASSERT_TRUE(decoded.succeeded());
  EXPECT_EQ(decoded.value(), sampled.value().facts);
  for (const ImageEntryFacts &entry : decoded.value().entries) {
    if (entry.selected) {
      EXPECT_EQ(entry.selected->cell_selection, cells);
      EXPECT_EQ(entry.selected->address_groups_per_site, quota);
    }
  }
  decoded.value().entries.front().selected->cell_selection = {};
  EXPECT_TRUE(validate_image_facts(decoded.value()).failed());
}

TEST_F(ConSanPrepareImage, ExecutionTraceRejectsCellSelection) {
  const std::array<std::string_view, 1> selected = {"mk_a"};
  const TargetProfile &target = *target_profile("gfx1250");
  const CellSelection cells = {.stride = 2, .offset = 0};
  EXPECT_TRUE(prepare_image(original_, target, selected, error_, FlatPolicy::Likely,
                            ScopeKind::ExecutionTrace, {}, {}, cells)
                  .failed());
  EXPECT_EQ(error_.message, "cell selection applies only to the LDS profile");

  const FailureOr<PreparedImageArtifact> trace = prepare_image(
      original_, target, selected, error_, FlatPolicy::Likely, ScopeKind::ExecutionTrace);
  ASSERT_TRUE(trace.succeeded()) << error_.message;
  ASSERT_TRUE(trace.value().facts.entries.front().selected);
  Manifest manifest = *trace.value().facts.entries.front().selected;
  manifest.cell_selection = cells;
  EXPECT_TRUE(validate_manifest(manifest).failed());
}

TEST_F(ConSanPrepareImage, ExecutionTraceRejectsAddressQuota) {
  const std::array<std::string_view, 1> selected = {"mk_a"};
  const TargetProfile &target = *target_profile("gfx1250");
  EXPECT_TRUE(prepare_image(original_, target, selected, error_, FlatPolicy::Likely,
                            ScopeKind::ExecutionTrace, {}, {}, {}, 8)
                  .failed());
  EXPECT_EQ(error_.message, "address groups per site apply only to the LDS profile");
}

TEST_F(ConSanPrepareImage, AddressQuotaBindsEverySelectedEntryAndPreparedImage) {
  const std::array<std::string_view, 2> entries = {"mk_b", "mk_a"};
  const TargetProfile &target = *target_profile("gfx1250");
  const FailureOr<PreparedImageArtifact> baseline =
      prepare_image(original_, target, entries, error_);
  ASSERT_TRUE(baseline.succeeded()) << error_.message;
  for (uint32_t quota : {0u, 5u, 64u, UINT32_MAX}) {
    EXPECT_TRUE(prepare_image(original_, target, entries, error_, FlatPolicy::Likely,
                              ScopeKind::NativeLdsNoSynchronization, {}, {}, {}, quota)
                    .failed());
    EXPECT_EQ(error_.message, "address groups per site must be a power of two up to the wave size");
  }
  const std::span<const uint8_t> probes = lds_probe_image(target.id, 32);
  const AmdGpuCodeObject catalog(probes.data(), probes.size());
  const std::optional<ResolvedProbeSymbol> access =
      resolve_probe_symbol(catalog, "rj_consan_access");
  ASSERT_TRUE(access);
  const std::span<const uint8_t> access_body =
      probes.subspan(access->body_file_offset, access->body_size);
  for (uint32_t quota : {1u, 2u, 4u, 8u, 16u, 32u}) {
    const FailureOr<PreparedImageArtifact> artifact =
        prepare_image(original_, target, entries, error_, FlatPolicy::Likely,
                      ScopeKind::NativeLdsNoSynchronization, {}, {}, {}, quota);
    ASSERT_TRUE(artifact.succeeded()) << error_.message;
    // Every quota must embed the same compiled access function.
    const AmdGpuCodeObject prepared(artifact.value().image.data(), artifact.value().image.size());
    ASSERT_EQ(prepared.text_sections().size(), 1u);
    const Section &text = *prepared.text_sections().front();
    const std::span<const uint8_t> code =
        std::span(artifact.value().image).subspan(text.sectionOffset(), text.size());
    EXPECT_FALSE(std::ranges::search(code, access_body).empty());
    const ImageFacts &facts = artifact.value().facts;
    EXPECT_EQ(facts == baseline.value().facts, quota == 4);
    EXPECT_EQ(facts.selection_profile == baseline.value().facts.selection_profile, quota == 4);
    EXPECT_EQ(artifact.value().image == baseline.value().image, quota == 4);
    const FailureOr<std::vector<uint8_t>> encoded = encode_image_facts(facts);
    ASSERT_TRUE(encoded.succeeded());
    const FailureOr<ImageFacts> decoded = decode_image_facts(encoded.value());
    ASSERT_TRUE(decoded.succeeded());
    EXPECT_EQ(decoded.value(), facts);
    for (size_t index = 0; index < entries.size(); ++index) {
      const Manifest &manifest = *facts.entries[index].selected;
      EXPECT_EQ(manifest.address_groups_per_site, quota);
      ASSERT_EQ(manifest.sites.size(), 2u);
      EXPECT_EQ(manifest.sites[1].first_slot, quota);
    }
    EXPECT_FALSE(facts.entries.back().selected);
    ImageFacts stale = facts;
    stale.selection_profile = baseline.value().facts.selection_profile;
    EXPECT_EQ(validate_image_facts(stale).succeeded(), quota == 4);
    EXPECT_EQ(match_image_facts(facts, original_, baseline.value().image,
                                baseline.value().facts.selection_profile)
                  .succeeded(),
              quota == 4);
  }
}

TEST_F(ConSanPrepareImage, SelectedCodeCanBranchPastNativeEntries) {
  const std::vector<uint8_t> baseline = original_;
  for (const size_t relocated : {0u, 1u}) {
    SCOPED_TRACE(relocated);
    original_ = baseline;
    const AmdGpuCodeObject object(original_.data(), original_.size());
    ASSERT_TRUE(object.is_valid());
    const Section &text = *object.text_sections().front();
    const std::vector<KernelDescriptorInfo> kernels =
        scan_kernel_descriptors(original_, text.sectionOffset(), text.size());
    ASSERT_EQ(kernels.size(), 3u);
    const std::span<const uint8_t> source =
        std::span(original_).subspan(text.sectionOffset(), text.size());
    std::vector<uint8_t> code(source.begin(), source.end());
    const uint64_t entry = kernels[relocated].entry_text_offset;
    const uint64_t body_bytes = kernels[relocated + 1].entry_text_offset - entry;
    code.insert(code.end(), source.begin() + entry, source.begin() + entry + body_bytes);
    const std::optional<int16_t> displacement = compute_sopp_branch_simm16(entry, source.size());
    ASSERT_TRUE(displacement);
    const FailureOr<uint32_t> branch = build_s_branch(*displacement, IsaFamily::Cdna5);
    const FailureOr<uint32_t> nop = build_s_nop(0, IsaFamily::Cdna5);
    ASSERT_TRUE(branch.succeeded() && nop.succeeded());
    std::memcpy(code.data() + entry, &branch.value(), sizeof(uint32_t));
    // The original first SMEM instruction occupies eight bytes; leave a valid
    // full-section decode after replacing its first word with the branch.
    std::memcpy(code.data() + entry + 4, &nop.value(), sizeof(uint32_t));
    CodeObjectPatcher patcher(object);
    ASSERT_TRUE(patcher.replace_text(code));
    original_ = patcher.emit();
    const std::array<std::string_view, 1> selected = {"mk_a"};
    const FailureOr<PreparedImageArtifact> artifact =
        prepare_image(original_, *target_profile("gfx1250"), selected, error_);
    ASSERT_TRUE(artifact.succeeded()) << error_.message;
    util::StringDiagnostic contract_error;
    EXPECT_TRUE(verify_artifact_images(artifact.value().facts, original_, artifact.value().image,
                                       contract_error.emitter())
                    .succeeded())
        << contract_error.message();
    if (relocated == 1) {
      ImageFacts facts = artifact.value().facts;
      ASSERT_GE(facts.entries[1].native_code.size(), 2u);
      const NativeCodeRange &island = facts.entries[1].native_code.back();
      EXPECT_GT(island.original_offset, facts.entries[2].binding.original_entry_offset);
      std::vector<uint8_t> changed = artifact.value().image;
      const AmdGpuCodeObject prepared(changed.data(), changed.size());
      changed[prepared.text_sections().front()->sectionOffset() + island.prepared_offset] ^= 1;
      facts.prepared.sha256 = digest(changed);
      for (ImageEntryFacts &row : facts.entries) {
        if (row.selected) {
          row.selected->prepared = facts.prepared;
        }
      }
      EXPECT_TRUE(
          verify_artifact_images(facts, original_, changed, contract_error.emitter()).failed());
      EXPECT_EQ(contract_error.message(), "native entry body changed");
    }
  }
}

TEST_F(ConSanPrepareImage, SelectionOrderIsCanonicalAndSingleSubsetPreservesOtherEntries) {
  const std::array<std::string_view, 2> forward = {"mk_a", "mk_b"};
  const std::array<std::string_view, 2> reverse = {"mk_b", "mk_a"};
  const FailureOr<PreparedImageArtifact> first =
      prepare_image(original_, *target_profile("gfx1250"), forward, error_);
  ASSERT_TRUE(first.succeeded()) << error_.message;
  const FailureOr<PreparedImageArtifact> second =
      prepare_image(original_, *target_profile("gfx1250"), reverse, error_);
  ASSERT_TRUE(second.succeeded()) << error_.message;
  EXPECT_EQ(first.value().facts, second.value().facts);
  EXPECT_EQ(first.value().image, second.value().image);
  for (const std::string_view name : {"mk_a", "mk_b"}) {
    const std::array<std::string_view, 1> selected = {name};
    const FailureOr<PreparedImageArtifact> subset =
        prepare_image(original_, *target_profile("gfx1250"), selected, error_);
    ASSERT_TRUE(subset.succeeded()) << name << ": " << error_.message;
    EXPECT_NE(subset.value().facts.selection_profile, first.value().facts.selection_profile);
    for (const ImageEntryFacts &entry : subset.value().facts.entries) {
      EXPECT_EQ(entry.disposition == EntryDisposition::Selected, entry.binding.name == name);
    }
  }
}

TEST_F(ConSanPrepareImage, InvalidNativeNameCannotPublishFactsThatJsonAnalysisRejects) {
  constexpr std::array<uint8_t, 4> name = {'m', 'k', '_', 'c'};
  size_t replacements = 0;
  for (size_t offset = 0; offset + name.size() <= original_.size(); ++offset) {
    if (std::equal(name.begin(), name.end(), original_.begin() + offset)) {
      original_[offset] = 0xff;
      ++replacements;
    }
  }
  ASSERT_GT(replacements, 0u);
  const std::array<std::string_view, 2> selected = {"mk_a", "mk_b"};
  const FailureOr<PreparedImageArtifact> artifact =
      prepare_image(original_, *target_profile("gfx1250"), selected, error_);
  EXPECT_TRUE(artifact.failed());
  EXPECT_EQ(error_.code, InputErrorCode::UnsupportedEntry);
  EXPECT_EQ(error_.message, "entry name is not valid UTF-8 for JSON output");
}

TEST_F(ConSanPrepareImage, PreservesCompilerHiddenArgumentsAndNativePrivateAbi) {
  const std::filesystem::path path =
      std::filesystem::path(CONSAN_MULTI_ENTRY_FIXTURE).parent_path() / "multi-entry-abi.hsaco";
  const std::vector<uint8_t> original = test::read_fixture(path);
  ASSERT_FALSE(original.empty());
  const std::array<std::string_view, 2> selected = {"mk_a", "mk_b"};
  const FailureOr<PreparedImageArtifact> artifact =
      prepare_image(original, *target_profile("gfx1250"), selected, error_);
  ASSERT_TRUE(artifact.succeeded()) << error_.message;
  const ImageEntryFacts &native = artifact.value().facts.entries.back();
  EXPECT_EQ(native.disposition, EntryDisposition::Native);
  EXPECT_EQ(native.binding.kernarg_alignment, 32u);
  EXPECT_EQ(native.binding.original_private_bytes, 68u);
  EXPECT_EQ(native.binding.prepared_private_bytes, 68u);
  EXPECT_EQ(native.binding.required_workgroup_size, (std::array<uint32_t, 3>{32, 2, 1}));
  const Manifest &manifest = *artifact.value().facts.entries.front().selected;
  for (const ImageEntryFacts &entry : artifact.value().facts.entries)
    EXPECT_EQ(entry.binding.workgroup_id_scalar, kWorkgroupIdTtmp9Selector);
  EXPECT_EQ(manifest.entry.required_workgroup_size, (std::array<uint32_t, 3>{64, 1, 1}));
  EXPECT_TRUE(plan_launch(manifest, {{64, 1, 1}, {64, 1, 1}}, 8, 0).succeeded());
  EXPECT_TRUE(plan_launch(manifest, {{32, 1, 1}, {32, 1, 1}}, 8, 0).failed());
  util::StringDiagnostic contract_error;
  EXPECT_TRUE(verify_artifact_images(artifact.value().facts, original, artifact.value().image,
                                     contract_error.emitter())
                  .succeeded())
      << contract_error.message();
  const FailureOr<std::vector<uint8_t>> encoded = encode_image_facts(artifact.value().facts);
  ASSERT_TRUE(encoded.succeeded());
  const FailureOr<ImageFacts> decoded = decode_image_facts(encoded.value());
  ASSERT_TRUE(decoded.succeeded());
  EXPECT_EQ(decoded.value(), artifact.value().facts);
}

TEST_F(ConSanPrepareImage, OmittedAndZeroRequiredShapesPreserveUnconstrainedEntries) {
  const std::filesystem::path path =
      std::filesystem::path(CONSAN_MULTI_ENTRY_FIXTURE).parent_path() / "multi-entry-abi.hsaco";
  const std::array<std::string_view, 2> selected = {"mk_a", "mk_b"};
  const std::array<uint32_t, 3> unspecified = {};
  for (const std::array<bool, 2> zero_shape :
       {std::array<bool, 2>{false, false}, {true, false}, {false, true}, {true, true}}) {
    SCOPED_TRACE(zero_shape[0]);
    SCOPED_TRACE(zero_shape[1]);
    const bool explicit_shapes = zero_shape[0] || zero_shape[1];
    std::vector<uint8_t> image = explicit_shapes ? test::read_fixture(path) : original_;
    ASSERT_FALSE(image.empty());
    const FailureOr<amdhsa::MetadataDocument> metadata = amdhsa::MetadataDocument::parse(image);
    ASSERT_TRUE(metadata.succeeded());
    const amdhsa::MetadataValue *entries = metadata.value().root().field("amdhsa.kernels");
    ASSERT_NE(entries, nullptr);
    ASSERT_EQ(entries->array.size(), 3u);
    const size_t payload_offset = metadata.value().payload().data() - image.data();
    for (const amdhsa::MetadataValue &entry : entries->array) {
      const amdhsa::MetadataValue *shape = entry.field(".reqd_workgroup_size");
      if (!explicit_shapes) {
        EXPECT_EQ(shape, nullptr);
        continue;
      }
      ASSERT_NE(shape, nullptr);
      ASSERT_EQ(shape->kind, amdhsa::MetadataValue::Kind::Array);
      ASSERT_EQ(shape->array.size(), unspecified.size());
      const bool zero = (zero_shape[0] && entry.text_field_is(".name", "mk_a")) ||
                        (zero_shape[1] && entry.text_field_is(".name", "mk_c"));
      if (!zero) {
        continue;
      }
      for (const amdhsa::MetadataValue &dimension : shape->array) {
        ASSERT_EQ(dimension.kind, amdhsa::MetadataValue::Kind::Integer);
        ASSERT_EQ(dimension.integer_bytes, 0u);
        ASSERT_LT(payload_offset + dimension.offset, image.size());
        image[payload_offset + dimension.offset] = 0;
      }
    }
    const FailureOr<PreparedImageArtifact> artifact =
        prepare_image(image, *target_profile("gfx1250"), selected, error_);
    ASSERT_TRUE(artifact.succeeded()) << error_.message;
    const ImageFacts &facts = artifact.value().facts;
    ASSERT_EQ(facts.entries.size(), 3u);
    const ImageEntryFacts &first = facts.entries.front();
    const ImageEntryFacts &native = facts.entries.back();
    ASSERT_EQ(first.binding.name, "mk_a");
    ASSERT_TRUE(first.selected);
    ASSERT_EQ(native.binding.name, "mk_c");
    ASSERT_EQ(native.disposition, EntryDisposition::Native);
    EXPECT_FALSE(native.selected);
    if (!explicit_shapes || zero_shape[0]) {
      EXPECT_EQ(first.binding.required_workgroup_size, unspecified);
      EXPECT_EQ(first.selected->entry.required_workgroup_size, unspecified);
      EXPECT_TRUE(plan_launch(*first.selected, {{32, 1, 1}, {32, 1, 1}}, 8, 0).succeeded());
    } else {
      EXPECT_EQ(first.binding.required_workgroup_size, (std::array<uint32_t, 3>{64, 1, 1}));
    }
    EXPECT_EQ(
        native.binding.required_workgroup_size,
        (!explicit_shapes || zero_shape[1] ? unspecified : std::array<uint32_t, 3>{32, 2, 1}));
    util::StringDiagnostic diagnostic;
    ASSERT_TRUE(verify_artifact_images(facts, image, artifact.value().image, diagnostic.emitter())
                    .succeeded())
        << diagnostic.message();
    const FailureOr<std::vector<uint8_t>> encoded = encode_image_facts(facts, diagnostic.emitter());
    ASSERT_TRUE(encoded.succeeded()) << diagnostic.message();
    const FailureOr<ImageFacts> decoded = decode_image_facts(encoded.value(), diagnostic.emitter());
    ASSERT_TRUE(decoded.succeeded()) << diagnostic.message();
    EXPECT_EQ(decoded.value(), facts);
    const FailureOr<std::vector<uint8_t>> reencoded = encode_image_facts(decoded.value());
    ASSERT_TRUE(reencoded.succeeded());
    EXPECT_EQ(reencoded.value(), encoded.value());
  }
}

TEST_F(ConSanPrepareImage, PreservesFourByteAlignedNativeScalarSibling) {
  const std::filesystem::path path =
      std::filesystem::path(CONSAN_MULTI_ENTRY_FIXTURE).parent_path() /
      "multi-entry-native-scalar.hsaco";
  const std::vector<uint8_t> original = test::read_fixture(path);
  ASSERT_FALSE(original.empty());
  const std::array<std::string_view, 2> selected = {"mk_a", "mk_b"};
  const FailureOr<PreparedImageArtifact> artifact =
      prepare_image(original, *target_profile("gfx1250"), selected, error_);
  ASSERT_TRUE(artifact.succeeded()) << error_.message;
  const ImageEntryFacts &native = artifact.value().facts.entries.back();
  EXPECT_EQ(native.binding.name, "mk_c");
  EXPECT_EQ(native.disposition, EntryDisposition::Native);
  EXPECT_FALSE(native.selected);
  EXPECT_EQ(native.binding.original_kernarg_bytes, 4u);
  EXPECT_EQ(native.binding.kernarg_alignment, 4u);
  EXPECT_EQ(native.binding.required_workgroup_size, (std::array<uint32_t, 3>{32, 2, 1}));
  util::StringDiagnostic diagnostic;
  EXPECT_TRUE(verify_artifact_images(artifact.value().facts, original, artifact.value().image,
                                     diagnostic.emitter())
                  .succeeded())
      << diagnostic.message();
  const FailureOr<std::vector<uint8_t>> encoded =
      encode_image_facts(artifact.value().facts, diagnostic.emitter());
  ASSERT_TRUE(encoded.succeeded()) << diagnostic.message();
  const FailureOr<ImageFacts> decoded = decode_image_facts(encoded.value(), diagnostic.emitter());
  ASSERT_TRUE(decoded.succeeded()) << diagnostic.message();
  EXPECT_EQ(decoded.value(), artifact.value().facts);
}

TEST_F(ConSanPrepareImage, PreservesNativeSiblingWithZeroRegistersAndKernargs) {
  const std::filesystem::path path =
      std::filesystem::path(CONSAN_MULTI_ENTRY_FIXTURE).parent_path() /
      "multi-entry-native-empty.hsaco";
  const std::vector<uint8_t> original = test::read_fixture(path);
  ASSERT_FALSE(original.empty());
  const TargetProfile &target = *target_profile("gfx1250");
  const std::array<std::string_view, 2> requested = {"mk_a", "mk_c"};
  for (const size_t count : {1u, 2u}) {
    SCOPED_TRACE(count);
    const FailureOr<PreparationResult> prepared =
        prepare_image_best_effort(original, target, std::span(requested).first(count), error_);
    ASSERT_TRUE(prepared.succeeded()) << error_.message;
    ASSERT_EQ(prepared.value().entries.size(), count);
    EXPECT_EQ(prepared.value().inventory_entries, 3u);
    EXPECT_TRUE(prepared.value().entries.front().instrumented);
    if (count == 2u) {
      const EntryPreparation &empty = prepared.value().entries.back();
      EXPECT_FALSE(empty.instrumented);
      ASSERT_TRUE(empty.no_probes_needed);
      EXPECT_EQ(empty.no_probes_needed->instruction_count, 1u);
    }
    ASSERT_TRUE(prepared.value().artifact);
    const PreparedImageArtifact &artifact = *prepared.value().artifact;
    const ImageEntryFacts &native = artifact.facts.entries.back();
    EXPECT_EQ(native.binding.name, "mk_c");
    EXPECT_EQ(native.disposition, EntryDisposition::Native);
    EXPECT_EQ(native.binding.original_kernarg_bytes, 0u);
    EXPECT_EQ(native.original_sgprs, 0u);
    EXPECT_EQ(native.original_vgprs, 0u);
    EXPECT_EQ(native.binding.prepared_sgprs, 0u);
    EXPECT_EQ(native.binding.prepared_vgprs, 0u);
    util::StringDiagnostic diagnostic;
    ASSERT_TRUE(
        verify_artifact_images(artifact.facts, original, artifact.image, diagnostic.emitter())
            .succeeded())
        << diagnostic.message();
    const FailureOr<std::vector<uint8_t>> encoded = encode_image_facts(artifact.facts);
    ASSERT_TRUE(encoded.succeeded());
    const FailureOr<ImageFacts> decoded = decode_image_facts(encoded.value());
    ASSERT_TRUE(decoded.succeeded());
    EXPECT_EQ(decoded.value(), artifact.facts);
  }
}

TEST_F(ConSanPrepareImage, ApplicabilityProofPrecedesPrivatePreloadAndShapeQualification) {
  const std::filesystem::path path =
      std::filesystem::path(CONSAN_MULTI_ENTRY_FIXTURE).parent_path() /
      "multi-entry-native-scalar.hsaco";
  const std::vector<uint8_t> original = test::read_fixture(path);
  ASSERT_FALSE(original.empty());
  const AmdGpuCodeObject object(original.data(), original.size());
  ASSERT_TRUE(object.is_valid());
  const Section &text = *object.text_sections().front();
  const std::vector<KernelDescriptorInfo> kernels =
      scan_kernel_descriptors(original, text.sectionOffset(), text.size());
  const std::vector<KernelDescriptorInfo>::const_iterator scalar =
      std::ranges::find(kernels, std::string("mk_c"), &KernelDescriptorInfo::kernel_name);
  ASSERT_NE(scalar, kernels.end());
  const std::array<std::string_view, 1> requested = {"mk_c"};
  const TargetProfile &target = *target_profile("gfx1250");
  for (const bool preload : {false, true}) {
    std::vector<uint8_t> changed = original;
    amdhsa::kernel_descriptor_t descriptor = scalar->descriptor;
    descriptor.private_segment_fixed_size = preload ? 0 : 68;
    descriptor.kernarg_preload = preload ? 1 : 0;
    std::string message;
    ASSERT_TRUE(amdhsa::update_resource_metadata(changed, *scalar, descriptor, std::nullopt,
                                                 std::nullopt, &message)
                    .succeeded())
        << message;
    std::memcpy(changed.data() + scalar->descriptor_file_offset, &descriptor, sizeof(descriptor));
    EXPECT_TRUE(build_image_entry_program(changed, target, "mk_c", error_).failed());
    EXPECT_EQ(error_.code, InputErrorCode::UnsupportedEntry);
    const FailureOr<PreparationResult> prepared =
        prepare_image_best_effort(changed, target, requested, error_);
    ASSERT_TRUE(prepared.succeeded()) << error_.message;
    ASSERT_EQ(prepared.value().entries.size(), 1u);
    const EntryPreparation &entry = prepared.value().entries.front();
    EXPECT_FALSE(entry.instrumented);
    ASSERT_TRUE(entry.no_probes_needed);
    EXPECT_EQ(entry.stage, PreparationStage::Applicability);
    EXPECT_GT(entry.no_probes_needed->instruction_count, 0u);
    EXPECT_FALSE(prepared.value().artifact);
    EXPECT_EQ(prepared.value().inventory_entries, 3u);
    const std::string report = render_preparation_report(prepared.value());
    EXPECT_NE(report.find("\"inventory_entries\":3"), std::string::npos);
    EXPECT_NE(report.find("\"not_requested\":2"), std::string::npos);
    EXPECT_NE(report.find("\"no_probes_needed\":1"), std::string::npos);
    EXPECT_NE(report.find("\"requested_coverage\":\"complete\""), std::string::npos);
  }
}

TEST_F(ConSanPrepareImage, ZeroAllocationCannotHideFlatMemory) {
  const std::filesystem::path path =
      std::filesystem::path(CONSAN_MULTI_ENTRY_FIXTURE).parent_path() /
      "multi-entry-native-scalar.hsaco";
  std::vector<uint8_t> original = test::read_fixture(path);
  ASSERT_FALSE(original.empty());
  const AmdGpuCodeObject object(original.data(), original.size());
  const Section &text = *object.text_sections().front();
  const std::vector<KernelDescriptorInfo> kernels =
      scan_kernel_descriptors(original, text.sectionOffset(), text.size());
  const std::vector<KernelDescriptorInfo>::const_iterator scalar =
      std::ranges::find(kernels, std::string("mk_c"), &KernelDescriptorInfo::kernel_name);
  ASSERT_NE(scalar, kernels.end());
  // Native gfx1250 flat_atomic_sub_u32 v0, v1, s[2:3]. Its generic
  // address space may select LDS even when no fixed LDS was allocated.
  const std::array<uint32_t, 3> flat = {0xec0d8002, 0x008c0000, 0x00000000};
  std::memcpy(original.data() + text.sectionOffset() + scalar->entry_text_offset, flat.data(),
              sizeof(flat));
  const FailureOr<std::optional<NoProbesNeededProof>> proof = inspect_no_lds_memory(
      original, *target_profile("gfx1250"), scalar->descriptor_file_offset, error_);
  ASSERT_TRUE(proof.succeeded()) << error_.message;
  EXPECT_FALSE(proof.value());
  const std::array<std::string_view, 1> requested = {"mk_c"};
  const FailureOr<PreparationResult> prepared =
      prepare_image_best_effort(original, *target_profile("gfx1250"), requested, error_);
  ASSERT_TRUE(prepared.succeeded()) << error_.message;
  EXPECT_FALSE(prepared.value().entries.front().no_probes_needed);
  EXPECT_EQ(prepared.value().entries.front().reason.code, InputErrorCode::UnsupportedEntry);
  EXPECT_NE(render_preparation_report(prepared.value()).find("\"blocked\":1"), std::string::npos);
}

TEST_F(ConSanPrepareImage, GlobalLdsTransfersPreventAbsenceProof) {
  const std::filesystem::path path =
      std::filesystem::path(CONSAN_MULTI_ENTRY_FIXTURE).parent_path() /
      "multi-entry-native-scalar.hsaco";
  const std::vector<uint8_t> original = test::read_fixture(path);
  const AmdGpuCodeObject object(original.data(), original.size());
  ASSERT_TRUE(object.is_valid());
  ASSERT_EQ(object.text_sections().size(), 1u);
  const Section &text = *object.text_sections().front();
  const std::vector<KernelDescriptorInfo> kernels =
      scan_kernel_descriptors(original, text.sectionOffset(), text.size());
  const std::vector<KernelDescriptorInfo>::const_iterator scalar =
      std::ranges::find(kernels, std::string("mk_c"), &KernelDescriptorInfo::kernel_name);
  ASSERT_NE(scalar, kernels.end());
  const TargetProfile &target = *target_profile("gfx1250");
  const FailureOr<std::optional<NoProbesNeededProof>> baseline =
      inspect_no_lds_memory(original, target, scalar->descriptor_file_offset, error_);
  ASSERT_TRUE(baseline.succeeded()) << error_.message;
  ASSERT_TRUE(baseline.value());

  struct Transfer {
    std::string_view mnemonic;
    std::array<uint32_t, 3> words;
    bool to_lds;
  };
  constexpr Transfer transfers[] = {
      {.mnemonic = "global_load_async_to_lds_b32", .words = {0xee180000, 0, 0x800}, .to_lds = true},
      {.mnemonic = "global_store_async_from_lds_b32",
       .words = {0xee190000, 0, 0},
       .to_lds = false}};
  const std::unique_ptr<Decoder> decoder =
      Decoder::create(default_isa_target_registry(), target.public_id);
  ASSERT_NE(decoder, nullptr);
  for (const Transfer &transfer : transfers) {
    SCOPED_TRACE(transfer.mnemonic);
    const DecodeResult decoded = decoder->decode_window(transfer.words);
    ASSERT_TRUE(decoded.succeeded());
    EXPECT_EQ(decoded.value()->mnemonic(), transfer.mnemonic);
    EXPECT_EQ(decoded.value()->amdgpu_memory_addressing(), amdgpu::MemoryAddressing::Global);
    EXPECT_EQ(decoded.value()->transfers_to_lds(), transfer.to_lds);
    EXPECT_EQ(decoded.value()->transfers_from_lds(), !transfer.to_lds);

    // Replace the scalar load and first wait while keeping the original exit.
    ASSERT_LE(scalar->entry_text_offset + sizeof(transfer.words), text.size());
    std::vector<uint8_t> changed = original;
    std::memcpy(changed.data() + text.sectionOffset() + scalar->entry_text_offset,
                transfer.words.data(), sizeof(transfer.words));
    const FailureOr<std::optional<NoProbesNeededProof>> proof =
        inspect_no_lds_memory(changed, target, scalar->descriptor_file_offset, error_);
    ASSERT_TRUE(proof.succeeded()) << error_.message;
    EXPECT_FALSE(proof.value());
  }
}

TEST_F(ConSanPrepareImage, TrueLdsAccessWithUnsupportedPrivateOrPreloadAbiRemainsBlocked) {
  const AmdGpuCodeObject object(original_.data(), original_.size());
  const Section &text = *object.text_sections().front();
  const std::vector<KernelDescriptorInfo> kernels =
      scan_kernel_descriptors(original_, text.sectionOffset(), text.size());
  const std::vector<KernelDescriptorInfo>::const_iterator selected =
      std::ranges::find(kernels, std::string("mk_a"), &KernelDescriptorInfo::kernel_name);
  ASSERT_NE(selected, kernels.end());
  const std::array<std::string_view, 1> requested = {"mk_a"};
  for (const bool preload : {false, true}) {
    SCOPED_TRACE(preload);
    std::vector<uint8_t> changed = original_;
    amdhsa::kernel_descriptor_t descriptor = selected->descriptor;
    descriptor.private_segment_fixed_size = preload ? 0 : 68;
    descriptor.kernarg_preload = preload ? 1 : 0;
    std::string message;
    ASSERT_TRUE(amdhsa::update_resource_metadata(changed, *selected, descriptor, std::nullopt,
                                                 std::nullopt, &message)
                    .succeeded())
        << message;
    std::memcpy(changed.data() + selected->descriptor_file_offset, &descriptor, sizeof(descriptor));
    const FailureOr<PreparationResult> prepared =
        prepare_image_best_effort(changed, *target_profile("gfx1250"), requested, error_);
    ASSERT_TRUE(prepared.succeeded()) << error_.message;
    ASSERT_EQ(prepared.value().entries.size(), 1u);
    const EntryPreparation &entry = prepared.value().entries.front();
    EXPECT_FALSE(entry.instrumented);
    EXPECT_FALSE(entry.no_probes_needed);
    EXPECT_EQ(entry.stage, PreparationStage::Qualification);
    EXPECT_EQ(entry.reason.code, InputErrorCode::UnsupportedEntry);
    EXPECT_FALSE(prepared.value().artifact);
    EXPECT_NE(render_preparation_report(prepared.value()).find("\"blocked\":1"), std::string::npos);
  }
}

TEST_F(ConSanPrepareImage, NoProbesProofOwnsReachableCodeAndNeverReplacesTraceProbes) {
  const std::filesystem::path path =
      std::filesystem::path(CONSAN_MULTI_ENTRY_FIXTURE).parent_path() /
      "multi-entry-native-scalar.hsaco";
  const std::vector<uint8_t> original = test::read_fixture(path);
  const AmdGpuCodeObject object(original.data(), original.size());
  const Section &text = *object.text_sections().front();
  const std::vector<KernelDescriptorInfo> kernels =
      scan_kernel_descriptors(original, text.sectionOffset(), text.size());
  const std::vector<KernelDescriptorInfo>::const_iterator scalar =
      std::ranges::find(kernels, std::string("mk_c"), &KernelDescriptorInfo::kernel_name);
  ASSERT_NE(scalar, kernels.end());
  const TargetProfile &target = *target_profile("gfx1250");
  const FailureOr<std::optional<NoProbesNeededProof>> first =
      inspect_no_lds_memory(original, target, scalar->descriptor_file_offset, error_);
  ASSERT_TRUE(first.succeeded());
  ASSERT_TRUE(first.value());
  std::vector<uint8_t> changed = original;
  // Change the scalar-load immediate while preserving its non-LDS semantics.
  changed[text.sectionOffset() + scalar->entry_text_offset + 4] ^= 4;
  const FailureOr<std::optional<NoProbesNeededProof>> second =
      inspect_no_lds_memory(changed, target, scalar->descriptor_file_offset, error_);
  ASSERT_TRUE(second.succeeded());
  ASSERT_TRUE(second.value());
  EXPECT_EQ(first.value()->instruction_count, second.value()->instruction_count);
  EXPECT_NE(first.value()->code_sha256, second.value()->code_sha256);
  const std::array<std::string_view, 1> requested = {"mk_c"};
  const FailureOr<PreparationResult> trace = prepare_image_best_effort(
      original, target, requested, error_, FlatPolicy::Likely, ScopeKind::ExecutionTrace);
  ASSERT_TRUE(trace.succeeded()) << error_.message;
  EXPECT_FALSE(trace.value().entries.front().no_probes_needed);
  EXPECT_NE(trace.value().entries.front().stage, PreparationStage::Applicability);
}

TEST_F(ConSanPrepareImage, AbsenceProofRequiresClosedControlFlowButAllowsLoopsAndBarriers) {
  const std::filesystem::path path =
      std::filesystem::path(CONSAN_MULTI_ENTRY_FIXTURE).parent_path() /
      "multi-entry-native-scalar.hsaco";
  const std::vector<uint8_t> original = test::read_fixture(path);
  const AmdGpuCodeObject object(original.data(), original.size());
  const Section &text = *object.text_sections().front();
  const std::vector<KernelDescriptorInfo> kernels =
      scan_kernel_descriptors(original, text.sectionOffset(), text.size());
  const std::vector<KernelDescriptorInfo>::const_iterator scalar =
      std::ranges::find(kernels, std::string("mk_c"), &KernelDescriptorInfo::kernel_name);
  ASSERT_NE(scalar, kernels.end());
  const TargetProfile &target = *target_profile("gfx1250");
  const FailureOr<uint32_t> terminator = build_s_endpgm(target.arch);
  ASSERT_TRUE(terminator.succeeded());
  const std::array<FailureOr<uint32_t>, 5> transfers = {
      build_s_setpc_b64(0, target.arch), build_s_swappc_b64(2, 0, target.arch),
      build_s_call_b64(2, 1, target.arch),
      build_sop1_encoding(target.arch, cdna5::kSRfeI64Sop1, 0, 0),
      build_sopp_encoding(target.arch, cdna5::kSTrapSopp, 1)};
  for (const FailureOr<uint32_t> &transfer : transfers) {
    ASSERT_TRUE(transfer.succeeded());
    std::vector<uint8_t> changed = original;
    std::memcpy(changed.data() + text.sectionOffset() + scalar->entry_text_offset,
                &transfer.value(), sizeof(uint32_t));
    for (const size_t relative : {4u, 8u})
      std::memcpy(changed.data() + text.sectionOffset() + scalar->entry_text_offset + relative,
                  &terminator.value(), sizeof(uint32_t));
    const FailureOr<std::optional<NoProbesNeededProof>> proof =
        inspect_no_lds_memory(changed, target, scalar->descriptor_file_offset, error_);
    ASSERT_TRUE(proof.succeeded()) << error_.message;
    EXPECT_FALSE(proof.value());
  }
  const FailureOr<uint32_t> signal =
      build_sop1_encoding(target.arch, cdna5::kSBarrierSignalSop1, 0, 193);
  const FailureOr<uint32_t> wait =
      build_sopp_encoding(target.arch, cdna5::kSBarrierWaitSopp, 0xffff);
  ASSERT_TRUE(signal.succeeded());
  ASSERT_TRUE(wait.succeeded());
  const std::array<uint32_t, 3> barriers = {signal.value(), wait.value(), terminator.value()};
  std::vector<uint8_t> changed = original;
  std::memcpy(changed.data() + text.sectionOffset() + scalar->entry_text_offset, barriers.data(),
              sizeof(barriers));
  const FailureOr<std::optional<NoProbesNeededProof>> barrier_proof =
      inspect_no_lds_memory(changed, target, scalar->descriptor_file_offset, error_);
  ASSERT_TRUE(barrier_proof.succeeded()) << error_.message;
  ASSERT_TRUE(barrier_proof.value());
  EXPECT_EQ(barrier_proof.value()->instruction_count, 3u);
  const FailureOr<uint32_t> loop = build_s_branch(-1, target.arch);
  ASSERT_TRUE(loop.succeeded());
  changed = original;
  std::memcpy(changed.data() + text.sectionOffset() + scalar->entry_text_offset, &loop.value(),
              sizeof(uint32_t));
  const FailureOr<std::optional<NoProbesNeededProof>> proof =
      inspect_no_lds_memory(changed, target, scalar->descriptor_file_offset, error_);
  ASSERT_TRUE(proof.succeeded()) << error_.message;
  ASSERT_TRUE(proof.value());
  EXPECT_EQ(proof.value()->instruction_count, 1u);
  EXPECT_EQ(proof.value()->code_bytes, 4u);
}

TEST(ConSanPreparationReport, RejectsContradictoryInstrumentationAndAbsenceProof) {
  PreparationResult result;
  result.inventory_entries = 1;
  result.entries.push_back(
      {.entry = "invalid",
       .instrumented = true,
       .no_probes_needed = NoProbesNeededProof{.instruction_count = 1, .code_bytes = 4},
       .reason = {}});
  EXPECT_TRUE(render_preparation_report(result).empty());
}

TEST(ConSanPreparationReport, RejectsMalformedOrMisclassifiedAbsenceProofs) {
  PreparationResult result;
  result.inventory_entries = 1;
  NoProbesNeededProof proof = {.instruction_count = 1, .code_bytes = 4};
  proof.code_sha256[0] = 1;
  result.entries.push_back({.entry = "no_lds",
                            .no_probes_needed = proof,
                            .stage = PreparationStage::Applicability,
                            .reason = {}});
  ASSERT_FALSE(render_preparation_report(result).empty());
  for (const unsigned invalid : {0u, 1u, 2u, 3u, 4u, 5u, 6u, 7u, 8u, 9u}) {
    SCOPED_TRACE(invalid);
    PreparationResult changed = result;
    EntryPreparation &entry = changed.entries.front();
    switch (invalid) {
    case 0:
      entry.no_probes_needed->version = 2;
      break;
    case 1:
      entry.no_probes_needed->scope = ScopeKind::ExecutionTrace;
      break;
    case 2:
      entry.no_probes_needed->instruction_count = 0;
      break;
    case 3:
      entry.no_probes_needed->code_bytes = 5;
      break;
    case 4:
      entry.no_probes_needed->code_sha256 = {};
      break;
    case 5:
      entry.stage = PreparationStage::Qualification;
      break;
    case 6:
      entry.reason.code = InputErrorCode::UnsupportedEntry;
      break;
    case 7:
      entry.reason.text_offset = 0;
      break;
    case 8:
      changed.requested_scope = ScopeKind::ExecutionTrace;
      break;
    case 9:
      changed.inventory_entries = 0;
      break;
    }
    EXPECT_TRUE(render_preparation_report(changed).empty());
  }
}

TEST_F(ConSanPrepareImage, SelectedMultidimensionalRequirementsCannotPublishPreparedFacts) {
  const std::filesystem::path path =
      std::filesystem::path(CONSAN_MULTI_ENTRY_FIXTURE).parent_path() / "multi-entry-abi.hsaco";
  const std::vector<uint8_t> original = test::read_fixture(path);
  ASSERT_FALSE(original.empty());
  for (const size_t dimension : {1u, 2u}) {
    SCOPED_TRACE(dimension);
    std::vector<uint8_t> image = original;
    const FailureOr<amdhsa::MetadataDocument> metadata = amdhsa::MetadataDocument::parse(image);
    ASSERT_TRUE(metadata.succeeded());
    const amdhsa::MetadataValue *entries = metadata.value().root().field("amdhsa.kernels");
    ASSERT_NE(entries, nullptr);
    const amdhsa::MetadataValue *shape = entries->array.front().field(".reqd_workgroup_size");
    ASSERT_NE(shape, nullptr);
    ASSERT_EQ(shape->array.size(), 3u);
    const size_t payload_offset = metadata.value().payload().data() - image.data();
    ASSERT_EQ(shape->array[0].integer_bytes, 0u);
    ASSERT_EQ(shape->array[dimension].integer_bytes, 0u);
    image[payload_offset + shape->array[0].offset] = 32;
    image[payload_offset + shape->array[dimension].offset] = 2;
    const std::array<std::string_view, 2> selected = {"mk_a", "mk_b"};
    const FailureOr<PreparedImageArtifact> artifact =
        prepare_image(image, *target_profile("gfx1250"), selected, error_);
    EXPECT_TRUE(artifact.failed());
    EXPECT_EQ(error_.code, InputErrorCode::UnsupportedEntry);
    EXPECT_EQ(error_.message, "selected entry requires a 1D workgroup shape");
  }
}

TEST_F(ConSanPrepareImage, NativePartiallyZeroRequiredShapesCannotPublishPreparedFacts) {
  const std::filesystem::path path =
      std::filesystem::path(CONSAN_MULTI_ENTRY_FIXTURE).parent_path() / "multi-entry-abi.hsaco";
  const std::vector<uint8_t> original = test::read_fixture(path);
  ASSERT_FALSE(original.empty());
  const std::array<std::string_view, 2> selected = {"mk_a", "mk_b"};
  for (const size_t index : {0u, 1u, 2u}) {
    SCOPED_TRACE(index);
    std::vector<uint8_t> image = original;
    const FailureOr<amdhsa::MetadataDocument> metadata = amdhsa::MetadataDocument::parse(image);
    ASSERT_TRUE(metadata.succeeded());
    const amdhsa::MetadataValue *entries = metadata.value().root().field("amdhsa.kernels");
    ASSERT_NE(entries, nullptr);
    ASSERT_EQ(entries->array.size(), 3u);
    const amdhsa::MetadataValue &native = entries->array.back();
    ASSERT_TRUE(native.text_field_is(".name", "mk_c"));
    const amdhsa::MetadataValue *shape = native.field(".reqd_workgroup_size");
    ASSERT_NE(shape, nullptr);
    ASSERT_EQ(shape->array.size(), 3u);
    const amdhsa::MetadataValue &dimension = shape->array[index];
    ASSERT_EQ(dimension.kind, amdhsa::MetadataValue::Kind::Integer);
    ASSERT_EQ(dimension.integer_bytes, 0u);
    ASSERT_GT(dimension.integer, 0u);
    const size_t payload_offset = metadata.value().payload().data() - image.data();
    ASSERT_LT(payload_offset + dimension.offset, image.size());
    image[payload_offset + dimension.offset] = 0;
    const FailureOr<PreparedImageArtifact> artifact =
        prepare_image(image, *target_profile("gfx1250"), selected, error_);
    EXPECT_TRUE(artifact.failed());
    EXPECT_EQ(error_.code, InputErrorCode::ResourceLimit);
    EXPECT_NE(error_.message.find("metadata"), std::string::npos);
  }
}

TEST_F(ConSanPrepareImage, SelectedDynamicStackCannotPublishPreparedFacts) {
  const std::filesystem::path path =
      std::filesystem::path(CONSAN_MULTI_ENTRY_FIXTURE).parent_path() / "multi-entry-abi.hsaco";
  std::vector<uint8_t> image = test::read_fixture(path);
  ASSERT_FALSE(image.empty());
  const FailureOr<amdhsa::MetadataDocument> metadata = amdhsa::MetadataDocument::parse(image);
  ASSERT_TRUE(metadata.succeeded());
  const amdhsa::MetadataValue *entries = metadata.value().root().field("amdhsa.kernels");
  ASSERT_NE(entries, nullptr);
  ASSERT_EQ(entries->array.size(), 3u);
  const amdhsa::MetadataValue *dynamic_stack = entries->array.front().field(".uses_dynamic_stack");
  ASSERT_NE(dynamic_stack, nullptr);
  ASSERT_EQ(dynamic_stack->kind, amdhsa::MetadataValue::Kind::Boolean);
  const size_t payload_offset = metadata.value().payload().data() - image.data();
  const size_t flag_offset = payload_offset + dynamic_stack->offset;
  ASSERT_LT(flag_offset, image.size());
  ASSERT_EQ(image[flag_offset], 0xc2u);
  image[flag_offset] = 0xc3u;
  const std::array<std::string_view, 2> selected = {"mk_a", "mk_b"};
  const FailureOr<PreparedImageArtifact> artifact =
      prepare_image(image, *target_profile("gfx1250"), selected, error_);
  EXPECT_TRUE(artifact.failed());
  EXPECT_EQ(error_.code, InputErrorCode::UnsupportedEntry);
  EXPECT_EQ(error_.message, "selected entry requires a statically bounded private frame");
}

TEST_F(ConSanPrepareImage, CompilerAbiCompatibilityRetainsStructuralRejections) {
  const std::filesystem::path path =
      std::filesystem::path(CONSAN_MULTI_ENTRY_FIXTURE).parent_path() / "multi-entry-abi.hsaco";
  const std::vector<uint8_t> original = test::read_fixture(path);
  ASSERT_FALSE(original.empty());
  const std::array<std::string_view, 2> selected = {"mk_a", "mk_b"};
  for (const std::pair<std::string_view, std::string_view> mutation :
       {std::pair{"amdgpu12.50", "amdgpu12.51"},
        {"hidden_block_count_x", "hidden_block_count_q"},
        {"constant", "private_"}}) {
    std::vector<uint8_t> image = original;
    const std::vector<uint8_t>::iterator found =
        std::search(image.begin(), image.end(), mutation.first.begin(), mutation.first.end());
    ASSERT_NE(found, image.end());
    ASSERT_EQ(mutation.first.size(), mutation.second.size());
    std::copy(mutation.second.begin(), mutation.second.end(), found);
    EXPECT_TRUE(prepare_image(image, *target_profile("gfx1250"), selected, error_).failed());
    EXPECT_NE(error_.message.find("metadata"), std::string::npos);
  }
  for (const uint32_t variant : {0u, 1u, 2u, 3u}) {
    SCOPED_TRACE(variant);
    std::vector<uint8_t> image = original;
    const FailureOr<amdhsa::MetadataDocument> metadata = amdhsa::MetadataDocument::parse(image);
    ASSERT_TRUE(metadata.succeeded());
    const amdhsa::MetadataValue *entries = metadata.value().root().field("amdhsa.kernels");
    ASSERT_NE(entries, nullptr);
    ASSERT_EQ(entries->array.size(), 3u);
    const amdhsa::MetadataValue &first = entries->array.front();
    const amdhsa::MetadataValue &native = entries->array.back();
    const amdhsa::MetadataValue *number = nullptr;
    uint8_t replacement = 0;
    if (variant == 0) {
      number = native.field(".kernarg_segment_align");
      replacement = 3;
    } else if (variant == 1) {
      number = &first.field(".reqd_workgroup_size")->array.front();
    } else if (variant == 2) {
      number = &native.field(".reqd_workgroup_size")->array.front();
      replacement = 64; // 64 * 2 exceeds the declared flat bound of 64.
    } else {
      number = first.field(".args")->array[1].field(".size");
      replacement = 2; // hidden_block_count_x is a four-byte ABI scalar.
    }
    ASSERT_NE(number, nullptr);
    ASSERT_EQ(number->kind, amdhsa::MetadataValue::Kind::Integer);
    ASSERT_EQ(number->integer_bytes, 0u);
    const size_t payload_offset = metadata.value().payload().data() - image.data();
    image[payload_offset + number->offset] = replacement;
    EXPECT_TRUE(prepare_image(image, *target_profile("gfx1250"), selected, error_).failed());
    EXPECT_NE(error_.message.find("metadata"), std::string::npos);
  }
}

TEST_F(ConSanPrepareImage, InvalidOrIncompleteSelectionPublishesNoResult) {
  const TargetProfile &target = *target_profile("gfx1250");
  EXPECT_TRUE(prepare_image(original_, target, {}, error_).failed());
  const std::array<std::string_view, 2> duplicate = {"mk_a", "mk_a"};
  EXPECT_TRUE(prepare_image(original_, target, duplicate, error_).failed());
  const std::array<std::string_view, 2> missing = {"mk_a", "missing"};
  EXPECT_TRUE(prepare_image(original_, target, missing, error_).failed());
  const std::array<std::string_view, 2> selected = {"mk_a", "mk_b"};
  Elf64_Ehdr header = {};
  std::memcpy(&header, original_.data(), sizeof(header));
  for (size_t index = 0; index < header.e_phnum; ++index) {
    const size_t offset = header.e_phoff + index * sizeof(Elf64_Phdr);
    Elf64_Phdr segment = {};
    std::memcpy(&segment, original_.data() + offset, sizeof(segment));
    if ((segment.p_flags & PF_X) != 0) {
      segment.p_flags &= ~PF_X;
      std::memcpy(original_.data() + offset, &segment, sizeof(segment));
    }
  }
  EXPECT_TRUE(prepare_image(original_, target, selected, error_).failed());
}
#endif

#ifdef CONSAN_FIXTURE_DIR
TEST(ConSanPrepareImageCdna, NativeSgprMetadataIncludesReservedRegisters) {
  for (const char *name : {"gfx942", "gfx950"}) {
    SCOPED_TRACE(name);
    const TargetProfile &target = *target_profile(name);
    const std::vector<uint8_t> original = test::read_fixture(
        test::target_fixture_path({.target = name, .wave_size = 64}, "cdna-multi-0"));
    ASSERT_FALSE(original.empty());
    InputError error;
    const std::array<std::string_view, 2> both = {"sel", "sib"};
    ASSERT_TRUE(prepare_image(original, target, both, error).succeeded()) << error.message;
    const AmdGpuCodeObject object(original.data(), original.size());
    ASSERT_TRUE(object.is_valid());
    ASSERT_EQ(object.text_sections().size(), 1u);
    const Section &text = *object.text_sections().front();
    const std::vector<KernelDescriptorInfo> kernels =
        scan_kernel_descriptors(original, text.sectionOffset(), text.size());
    const std::vector<KernelDescriptorInfo>::const_iterator sibling =
        std::ranges::find(kernels, std::string("sib"), &KernelDescriptorInfo::kernel_name);
    ASSERT_NE(sibling, kernels.end());
    const FailureOr<MetadataResources> metadata =
        inspect_metadata(original, *sibling, nullptr, MetadataPolicy::Native);
    ASSERT_TRUE(metadata.succeeded());
    const uint32_t allocated =
        (RJ_AMDHSA_BITS_GET(sibling->descriptor.compute_pgm_rsrc1,
                            amdhsa::COMPUTE_PGM_RSRC1_GRANULATED_WAVEFRONT_SGPR_COUNT) +
         1) *
        8;
    EXPECT_EQ(metadata.value().sgprs, 11u);
    EXPECT_LE(metadata.value().sgprs, allocated);
    EXPECT_GT(metadata.value().sgprs, ordinary_sgpr_bound(target.arch, allocated));
    const std::array<std::string_view, 1> selected = {"sel"};
    const FailureOr<PreparedImageArtifact> artifact =
        prepare_image(original, target, selected, error);
    EXPECT_TRUE(artifact.succeeded()) << error.message;
    if (artifact.failed())
      continue;
    const ImageEntryFacts *native =
        find_image_entry(artifact.value().facts, sibling->descriptor_file_offset);
    ASSERT_NE(native, nullptr);
    EXPECT_EQ(native->disposition, EntryDisposition::Native);
    EXPECT_EQ(native->binding.prepared_sgprs, metadata.value().sgprs);
    util::StringDiagnostic diagnostic;
    EXPECT_TRUE(verify_artifact_images(artifact.value().facts, original, artifact.value().image,
                                       diagnostic.emitter())
                    .succeeded())
        << diagnostic.message();
    const FailureOr<std::vector<uint8_t>> encoded = encode_image_facts(artifact.value().facts);
    ASSERT_TRUE(encoded.succeeded());
    const FailureOr<ImageFacts> decoded = decode_image_facts(encoded.value());
    ASSERT_TRUE(decoded.succeeded());
    EXPECT_EQ(decoded.value(), artifact.value().facts);
  }
}

TEST(ConSanPrepareImageCdna, NativeVgprMetadataIncludesAccumulatorRegisters) {
  for (const char *name : {"gfx942", "gfx950"}) {
    SCOPED_TRACE(name);
    const TargetProfile &target = *target_profile(name);
    const std::vector<uint8_t> original = test::read_fixture(
        test::target_fixture_path({.target = name, .wave_size = 64}, "cdna-multi-1"));
    ASSERT_FALSE(original.empty());
    const AmdGpuCodeObject object(original.data(), original.size());
    ASSERT_TRUE(object.is_valid());
    ASSERT_EQ(object.text_sections().size(), 1u);
    const Section &text = *object.text_sections().front();
    const std::vector<KernelDescriptorInfo> kernels =
        scan_kernel_descriptors(original, text.sectionOffset(), text.size());
    const std::vector<KernelDescriptorInfo>::const_iterator sibling =
        std::ranges::find(kernels, std::string("sib"), &KernelDescriptorInfo::kernel_name);
    ASSERT_NE(sibling, kernels.end());
    const uint32_t accumulator_base =
        (RJ_AMDHSA_BITS_GET(sibling->descriptor.compute_pgm_rsrc3,
                            amdhsa::COMPUTE_PGM_RSRC3_GFX90A_ACCUM_OFFSET) +
         1) *
        4;
    EXPECT_EQ(accumulator_base, 4u);
    const FailureOr<MetadataResources> metadata =
        inspect_metadata(original, *sibling, nullptr, MetadataPolicy::Native);
    EXPECT_TRUE(metadata.succeeded());
    EXPECT_TRUE(inspect_metadata(original, *sibling).failed());
    InputError error;
    const std::array<std::string_view, 1> selected = {"sel"};
    const FailureOr<PreparedImageArtifact> artifact =
        prepare_image(original, target, selected, error);
    EXPECT_TRUE(artifact.succeeded()) << error.message;
    if (artifact.failed() || metadata.failed())
      continue;
    EXPECT_EQ(metadata.value().vgprs, 5u);
    EXPECT_GT(metadata.value().vgprs, accumulator_base);
    const ImageEntryFacts *native =
        find_image_entry(artifact.value().facts, sibling->descriptor_file_offset);
    ASSERT_NE(native, nullptr);
    EXPECT_EQ(native->binding.prepared_vgprs, metadata.value().vgprs);
    util::StringDiagnostic diagnostic;
    EXPECT_TRUE(verify_artifact_images(artifact.value().facts, original, artifact.value().image,
                                       diagnostic.emitter())
                    .succeeded())
        << diagnostic.message();
  }
}

TEST(ConSanPrepareImageCdna, NativeUnifiedVgprMetadataUsesFullDescriptorCapacity) {
  for (const char *name : {"gfx942", "gfx950"}) {
    SCOPED_TRACE(name);
    const TargetProfile &target = *target_profile(name);
    const std::vector<uint8_t> original = test::read_fixture(
        test::target_fixture_path({.target = name, .wave_size = 64}, "cdna-multi-2"));
    ASSERT_FALSE(original.empty());
    const AmdGpuCodeObject object(original.data(), original.size());
    ASSERT_TRUE(object.is_valid());
    ASSERT_EQ(object.text_sections().size(), 1u);
    const Section &text = *object.text_sections().front();
    const std::vector<KernelDescriptorInfo> kernels =
        scan_kernel_descriptors(original, text.sectionOffset(), text.size());
    const std::vector<KernelDescriptorInfo>::const_iterator sibling =
        std::ranges::find(kernels, std::string("sib"), &KernelDescriptorInfo::kernel_name);
    ASSERT_NE(sibling, kernels.end());
    const uint32_t accumulator_base =
        (RJ_AMDHSA_BITS_GET(sibling->descriptor.compute_pgm_rsrc3,
                            amdhsa::COMPUTE_PGM_RSRC3_GFX90A_ACCUM_OFFSET) +
         1) *
        4;
    const uint32_t allocated =
        (RJ_AMDHSA_BITS_GET(sibling->descriptor.compute_pgm_rsrc1,
                            amdhsa::COMPUTE_PGM_RSRC1_GRANULATED_WORKITEM_VGPR_COUNT) +
         1) *
        descriptor_vgpr_granularity_for_wavefront(target.arch, 64);
    EXPECT_EQ(accumulator_base, 192u);
    EXPECT_EQ(allocated, 384u);
    const FailureOr<MetadataResources> metadata =
        inspect_metadata(original, *sibling, nullptr, MetadataPolicy::Native);
    ASSERT_TRUE(metadata.succeeded());
    EXPECT_EQ(metadata.value().vgprs, 384u);
    const std::array<std::string_view, 1> selected = {"sel"};
    InputError error;
    const FailureOr<PreparedImageArtifact> artifact =
        prepare_image(original, target, selected, error);
    EXPECT_TRUE(artifact.succeeded()) << error.message;
    if (artifact.failed())
      continue;
    const ImageEntryFacts *native =
        find_image_entry(artifact.value().facts, sibling->descriptor_file_offset);
    ASSERT_NE(native, nullptr);
    EXPECT_EQ(native->disposition, EntryDisposition::Native);
    EXPECT_EQ(native->original_vgprs, 384u);
    EXPECT_EQ(native->binding.prepared_vgprs, 384u);
    util::StringDiagnostic diagnostic;
    EXPECT_TRUE(verify_artifact_images(artifact.value().facts, original, artifact.value().image,
                                       diagnostic.emitter())
                    .succeeded())
        << diagnostic.message();
    const FailureOr<std::vector<uint8_t>> encoded =
        encode_image_facts(artifact.value().facts, diagnostic.emitter());
    ASSERT_TRUE(encoded.succeeded()) << diagnostic.message();
    const FailureOr<ImageFacts> decoded = decode_image_facts(encoded.value(), diagnostic.emitter());
    ASSERT_TRUE(decoded.succeeded()) << diagnostic.message();
    EXPECT_EQ(decoded.value(), artifact.value().facts);
  }
}

void expect_empty_native_sibling(const char *name, uint32_t expected_sgprs) {
  SCOPED_TRACE(name);
  const TargetProfile &target = *target_profile(name);
  const std::vector<uint8_t> original = test::read_fixture(
      test::target_fixture_path({.target = name, .wave_size = 64}, "cdna-multi-3"));
  ASSERT_FALSE(original.empty());
  const AmdGpuCodeObject object(original.data(), original.size());
  ASSERT_TRUE(object.is_valid());
  ASSERT_EQ(object.text_sections().size(), 1u);
  const Section &text = *object.text_sections().front();
  const std::vector<KernelDescriptorInfo> kernels =
      scan_kernel_descriptors(original, text.sectionOffset(), text.size());
  ASSERT_EQ(kernels.size(), 2u);
  const std::vector<KernelDescriptorInfo>::const_iterator sibling =
      std::ranges::find(kernels, std::string("sib"), &KernelDescriptorInfo::kernel_name);
  ASSERT_NE(sibling, kernels.end());
  EXPECT_EQ(sibling->descriptor.kernarg_size, 0u);
  const FailureOr<amdhsa::MetadataDocument> document = amdhsa::MetadataDocument::parse(original);
  ASSERT_TRUE(document.succeeded());
  const amdhsa::MetadataValue *entries = document.value().root().field("amdhsa.kernels");
  ASSERT_NE(entries, nullptr);
  const amdhsa::MetadataValue *sibling_metadata = nullptr;
  for (const amdhsa::MetadataValue &entry : entries->array) {
    if (entry.text_field_is(".name", "sib")) {
      sibling_metadata = &entry;
    }
  }
  ASSERT_NE(sibling_metadata, nullptr);
  EXPECT_EQ(sibling_metadata->integer_field(".kernarg_segment_size"), 0u);
  EXPECT_EQ(sibling_metadata->integer_field(".vgpr_count"), 0u);
  EXPECT_EQ(sibling_metadata->integer_field(".sgpr_count"), expected_sgprs);
  const amdhsa::MetadataValue *arguments = sibling_metadata->field(".args");
  if (arguments != nullptr) {
    ASSERT_EQ(arguments->kind, amdhsa::MetadataValue::Kind::Array);
    EXPECT_TRUE(arguments->array.empty());
  }
  const FailureOr<MetadataResources> metadata =
      inspect_metadata(original, *sibling, nullptr, MetadataPolicy::Native);
  ASSERT_TRUE(metadata.succeeded());
  EXPECT_EQ(metadata.value().vgprs, 0u);
  EXPECT_EQ(metadata.value().sgprs, expected_sgprs);
  EXPECT_TRUE(inspect_metadata(original, *sibling).failed());
  const FailureOr<NativeImageInventory> inventory = inspect_native_image(original, name);
  ASSERT_TRUE(inventory.succeeded());
  ASSERT_EQ(inventory.value().entries.size(), 2u);
  const std::vector<ImageEntryFacts>::const_iterator native_inventory = std::ranges::find(
      inventory.value().entries, sibling->descriptor_file_offset, &ImageEntryFacts::key);
  ASSERT_NE(native_inventory, inventory.value().entries.end());
  EXPECT_EQ(native_inventory->binding.original_kernarg_bytes, 0u);
  EXPECT_EQ(native_inventory->original_vgprs, 0u);
  EXPECT_EQ(native_inventory->original_sgprs, expected_sgprs);
  EXPECT_FALSE(native_inventory->selected);

  const std::array<std::string_view, 1> selected = {"sel"};
  InputError error;
  const FailureOr<PreparedImageArtifact> artifact =
      prepare_image(original, target, selected, error);
  ASSERT_TRUE(artifact.succeeded()) << error.message;
  const ImageEntryFacts *native =
      find_image_entry(artifact.value().facts, sibling->descriptor_file_offset);
  ASSERT_NE(native, nullptr);
  EXPECT_EQ(native->disposition, EntryDisposition::Native);
  EXPECT_EQ(native->binding.original_kernarg_bytes, 0u);
  EXPECT_EQ(native->original_vgprs, 0u);
  EXPECT_EQ(native->binding.prepared_vgprs, 0u);
  EXPECT_EQ(native->original_sgprs, expected_sgprs);
  EXPECT_EQ(native->binding.prepared_sgprs, expected_sgprs);
  EXPECT_FALSE(native->selected);
  util::StringDiagnostic diagnostic;
  EXPECT_TRUE(verify_artifact_images(artifact.value().facts, original, artifact.value().image,
                                     diagnostic.emitter())
                  .succeeded())
      << diagnostic.message();
  const FailureOr<std::vector<uint8_t>> encoded =
      encode_image_facts(artifact.value().facts, diagnostic.emitter());
  ASSERT_TRUE(encoded.succeeded()) << diagnostic.message();
  const FailureOr<ImageFacts> decoded = decode_image_facts(encoded.value(), diagnostic.emitter());
  ASSERT_TRUE(decoded.succeeded()) << diagnostic.message();
  EXPECT_EQ(decoded.value(), artifact.value().facts);
  const FailureOr<std::vector<uint8_t>> reencoded = encode_image_facts(decoded.value());
  ASSERT_TRUE(reencoded.succeeded());
  EXPECT_EQ(reencoded.value(), encoded.value());

  // The argument-pointer bootstrap remains restricted to selected kernels
  // with a nonempty argument block.
  const std::array<std::string_view, 1> select_empty = {"sib"};
  EXPECT_TRUE(prepare_image(original, target, select_empty, error).failed());
}

TEST(ConSanPrepareImageCdna, EmptyNativeSiblingPreservesZeroResourceAbi) {
  for (const char *name : {"gfx942", "gfx950"}) {
    expect_empty_native_sibling(name, 6);
  }
}

TEST(ConSanPrepareImageRdna, EmptyNativeSiblingPreservesZeroSgprAbi) {
  for (const char *name : {"gfx1100", "gfx1201"}) {
    expect_empty_native_sibling(name, 0);
  }
}

TEST(ConSanPrepareImageRdna, ZeroSgprMetadataRemainsUnsupportedForSelectedEntries) {
  for (const char *name : {"gfx1100", "gfx1201"}) {
    SCOPED_TRACE(name);
    std::vector<uint8_t> image = test::read_fixture(
        test::target_fixture_path({.target = name, .wave_size = 64}, "cdna-multi-3"));
    ASSERT_FALSE(image.empty());
    const AmdGpuCodeObject object(image.data(), image.size());
    ASSERT_TRUE(object.is_valid());
    ASSERT_EQ(object.text_sections().size(), 1u);
    const Section &text = *object.text_sections().front();
    const std::vector<KernelDescriptorInfo> kernels =
        scan_kernel_descriptors(image, text.sectionOffset(), text.size());
    const std::vector<KernelDescriptorInfo>::const_iterator selected =
        std::ranges::find(kernels, std::string("sel"), &KernelDescriptorInfo::kernel_name);
    ASSERT_NE(selected, kernels.end());
    ASSERT_TRUE(inspect_metadata(image, *selected).succeeded());
    ASSERT_TRUE(amdhsa::update_resource_metadata(image, *selected, selected->descriptor,
                                                 uint32_t{0}, std::nullopt)
                    .succeeded());
    EXPECT_TRUE(inspect_metadata(image, *selected, nullptr, MetadataPolicy::Native).succeeded());
    EXPECT_TRUE(inspect_metadata(image, *selected).failed());
  }
}

TEST(ConSanPrepareImageCdna, NativeMetadataRejectsCountsAboveDescriptorCapacity) {
  for (const char *name : {"gfx942", "gfx950"}) {
    SCOPED_TRACE(name);
    for (const bool vector : {false, true}) {
      SCOPED_TRACE(vector);
      std::vector<uint8_t> image = test::read_fixture(test::target_fixture_path(
          {.target = name, .wave_size = 64}, vector ? "cdna-multi-1" : "cdna-multi-0"));
      ASSERT_FALSE(image.empty());
      const FailureOr<amdhsa::MetadataDocument> document = amdhsa::MetadataDocument::parse(image);
      ASSERT_TRUE(document.succeeded());
      const amdhsa::MetadataValue *entries = document.value().root().field("amdhsa.kernels");
      ASSERT_NE(entries, nullptr);
      const amdhsa::MetadataValue *sibling = nullptr;
      for (const amdhsa::MetadataValue &entry : entries->array)
        if (entry.text_field_is(".name", "sib"))
          sibling = &entry;
      ASSERT_NE(sibling, nullptr);
      const amdhsa::MetadataValue *count = sibling->field(vector ? ".vgpr_count" : ".sgpr_count");
      ASSERT_NE(count, nullptr);
      ASSERT_EQ(count->integer_bytes, 0u);
      const size_t payload_offset = document.value().payload().data() - image.data();
      image[payload_offset + count->offset] = vector ? 9 : 17;
      EXPECT_TRUE(inspect_native_image(image, name).failed());
      InputError error;
      const std::array<std::string_view, 1> selected = {"sel"};
      EXPECT_TRUE(prepare_image(image, *target_profile(name), selected, error).failed());
    }
  }
}
#endif

#ifdef CONSAN_MULTI_ENTRY_UNSUPPORTED_FIXTURE
class ConSanPrepareCoverage : public ::testing::Test {
protected:
  void SetUp() override {
    original_ = test::read_fixture(CONSAN_MULTI_ENTRY_UNSUPPORTED_FIXTURE);
    ASSERT_FALSE(original_.empty());
  }

  std::vector<uint8_t> original_;
  InputError error_;
};

TEST_F(ConSanPrepareCoverage, PartialCoverageMatchesStrictSupportedSubsetAndRetainsNativeBytes) {
  const TargetProfile &target = *target_profile("gfx1250");
  const std::array<std::string_view, 2> requested = {"mk_a", "mk_c"};
  const FailureOr<PreparationResult> result =
      prepare_image_best_effort(original_, target, requested, error_);
  ASSERT_TRUE(result.succeeded()) << error_.message;
  ASSERT_TRUE(result.value().artifact);
  ASSERT_EQ(result.value().entries.size(), 2u);
  EXPECT_EQ(result.value().original.sha256, digest(original_));
  EXPECT_TRUE(result.value().entries[0].instrumented);
  EXPECT_EQ(result.value().entries[0].reason.code, InputErrorCode::None);
  EXPECT_FALSE(result.value().entries[1].instrumented);
  EXPECT_EQ(result.value().entries[1].reason.code, InputErrorCode::UnsupportedInstruction);
  EXPECT_TRUE(result.value().entries[1].reason.text_offset);
  EXPECT_NE(result.value().entries[1].reason.message.find("v_xor_b32"), std::string::npos);
  const std::array<std::string_view, 1> supported = {"mk_a"};
  const FailureOr<PreparedImageArtifact> strict =
      prepare_image(original_, target, supported, error_);
  ASSERT_TRUE(strict.succeeded()) << error_.message;
  EXPECT_EQ(result.value().artifact->image, strict.value().image);
  EXPECT_EQ(result.value().artifact->facts, strict.value().facts);
  util::StringDiagnostic diagnostic;
  EXPECT_TRUE(verify_artifact_images(result.value().artifact->facts, original_,
                                     result.value().artifact->image, diagnostic.emitter())
                  .succeeded())
      << diagnostic.message();
  EXPECT_EQ(util::Logger::group_name(util::Logger::GROUP_CONSAN), "CONSAN");
}

TEST_F(ConSanPrepareCoverage, EmptySelectionAttemptsEveryOriginalEntry) {
  const FailureOr<PreparationResult> result =
      prepare_image_best_effort(original_, *target_profile("gfx1250"), {}, error_);
  ASSERT_TRUE(result.succeeded()) << error_.message;
  ASSERT_TRUE(result.value().artifact);
  ASSERT_EQ(result.value().entries.size(), 3u);
  EXPECT_EQ(result.value().entries[0].entry, "mk_a");
  EXPECT_EQ(result.value().entries[1].entry, "mk_b");
  EXPECT_EQ(result.value().entries[2].entry, "mk_c");
  EXPECT_TRUE(result.value().entries[0].instrumented);
  EXPECT_TRUE(result.value().entries[1].instrumented);
  EXPECT_FALSE(result.value().entries[2].instrumented);
}

TEST_F(ConSanPrepareCoverage, AllUnsupportedRetainsOriginalIdentityWithoutInventingFacts) {
  const std::array<std::string_view, 1> requested = {"mk_c"};
  const FailureOr<PreparationResult> result =
      prepare_image_best_effort(original_, *target_profile("gfx1250"), requested, error_);
  ASSERT_TRUE(result.succeeded()) << error_.message;
  EXPECT_FALSE(result.value().artifact);
  EXPECT_EQ(result.value().original.sha256, digest(original_));
  EXPECT_EQ(result.value().original.bytes, original_.size());
  ASSERT_EQ(result.value().entries.size(), 1u);
  EXPECT_EQ(result.value().entries[0].entry, "mk_c");
  EXPECT_FALSE(result.value().entries[0].instrumented);
  const std::string report = render_preparation_report(result.value());
  EXPECT_NE(report.find("\"outcome\":\"native_only\""), std::string::npos);
  EXPECT_NE(report.find("\"requested_coverage\":\"not_performed\""), std::string::npos);
}

TEST_F(ConSanPrepareCoverage, InvalidSelectionAndImageNeverBecomeOrdinarySkips) {
  const TargetProfile &target = *target_profile("gfx1250");
  const std::array<std::string_view, 2> duplicate = {"mk_a", "mk_a"};
  const std::array<std::string_view, 2> missing = {"mk_c", "missing"};
  EXPECT_TRUE(prepare_image_best_effort(original_, target, duplicate, error_).failed());
  EXPECT_TRUE(prepare_image_best_effort(original_, target, missing, error_).failed());
  const std::array<std::string_view, 1> requested = {"mk_c"};
  EXPECT_TRUE(prepare_image_best_effort({}, target, requested, error_).failed());
  EXPECT_EQ(error_.code, InputErrorCode::InvalidImage);
}
#endif

#ifdef CONSAN_MULTI_ENTRY_NATIVE_GLOBAL_FIXTURE
TEST(ConSanPrepareCoverageFailures, FailedNativePreservationCannotBecomeAnUnsupportedSkip) {
  const std::vector<uint8_t> original =
      test::read_fixture(CONSAN_MULTI_ENTRY_NATIVE_GLOBAL_FIXTURE);
  ASSERT_FALSE(original.empty());
  const std::array<std::string_view, 2> requested = {"mk_a", "mk_b"};
  InputError error;
  const FailureOr<PreparationResult> result =
      prepare_image_best_effort(original, *target_profile("gfx1250"), requested, error);
  EXPECT_TRUE(result.failed());
  EXPECT_EQ(error.code, InputErrorCode::UnsupportedInstruction);
  EXPECT_NE(error.message.find("native entry 'mk_c' reads PC"), std::string::npos);
}
#endif

#ifdef CONSAN_MULTI_ENTRY_NATIVE_GLOBAL_FIXTURE
TEST(ConSanPrepareImagePcReads, RejectsNativePcRelativeGlobalStore) {
  std::ifstream file(CONSAN_MULTI_ENTRY_NATIVE_GLOBAL_FIXTURE, std::ios::binary);
  const std::vector<uint8_t> original = {std::istreambuf_iterator<char>(file),
                                         std::istreambuf_iterator<char>()};
  ASSERT_FALSE(original.empty());
  const TargetProfile &target = *target_profile("gfx1250");
  const AmdGpuCodeObject object(original.data(), original.size());
  ASSERT_TRUE(object.is_valid());
  ASSERT_EQ(object.text_sections().size(), 1u);
  const Section &text = *object.text_sections().front();
  const std::vector<KernelDescriptorInfo> kernels =
      scan_kernel_descriptors(original, text.sectionOffset(), text.size());
  const std::vector<KernelDescriptorInfo>::const_iterator native =
      std::ranges::find(kernels, std::string("mk_c"), &KernelDescriptorInfo::kernel_name);
  ASSERT_NE(native, kernels.end());
  std::unique_ptr<Decoder> decoder =
      Decoder::create(default_isa_target_registry(), target.public_id);
  ASSERT_NE(decoder, nullptr);
  const std::array<uint64_t, 1> native_entries = {native->entry_text_offset};
  const FailureOr<std::vector<std::unique_ptr<BasicBlock>>> blocks =
      BasicBlock::build_reachable(object, *decoder, target.arch, native_entries);
  ASSERT_TRUE(blocks.succeeded());
  ASSERT_GT(blocks.value().size(), 1u);
  std::optional<uint64_t> pc_read_offset;
  for (const std::unique_ptr<BasicBlock> &block : blocks.value()) {
    for (const Instruction &instruction : block->instructions()) {
      if (instruction.reads_pc()) {
        pc_read_offset = instruction.src_loc();
      }
    }
  }
  ASSERT_TRUE(pc_read_offset);
  const std::array<std::string_view, 2> selected = {"mk_a", "mk_b"};
  InputError error;
  const FailureOr<PreparedImageArtifact> artifact =
      prepare_image(original, target, selected, error);
  ASSERT_TRUE(artifact.failed());
  EXPECT_EQ(error.code, InputErrorCode::UnsupportedInstruction);
  EXPECT_EQ(error.text_offset, pc_read_offset);
  EXPECT_EQ(error.message,
            "native entry 'mk_c' reads PC; PC-relative data references are not preserved");
}
#endif

#ifdef CONSAN_MULTI_ENTRY_UNREACHABLE_PC_FIXTURE
TEST(ConSanPrepareImagePcReads, AllowsUnreachableNativePcRead) {
  std::ifstream file(CONSAN_MULTI_ENTRY_UNREACHABLE_PC_FIXTURE, std::ios::binary);
  const std::vector<uint8_t> original = {std::istreambuf_iterator<char>(file),
                                         std::istreambuf_iterator<char>()};
  ASSERT_FALSE(original.empty());
  const std::array<std::string_view, 2> selected = {"mk_a", "mk_b"};
  InputError error;
  const FailureOr<PreparedImageArtifact> artifact =
      prepare_image(original, *target_profile("gfx1250"), selected, error);
  ASSERT_TRUE(artifact.succeeded()) << error.message;
  util::StringDiagnostic diagnostic;
  EXPECT_TRUE(verify_artifact_images(artifact.value().facts, original, artifact.value().image,
                                     diagnostic.emitter())
                  .succeeded())
      << diagnostic.message();
}
#endif

#if defined(CONSAN_MULTI_ENTRY_BARRIER_FIXTURE) || defined(CONSAN_MULTI_ENTRY_LOOP_FIXTURE) ||     \
    defined(CONSAN_MULTI_ENTRY_MIXED_FIXTURE)
TEST(ConSanPrepareTrace, BarrierLoopAndMixedBodiesUseOnlyBoundaryFacts) {
  const TargetProfile &target = *target_profile("gfx1250");
  const std::array<std::string_view, 2> selected = {"mk_a", "mk_b"};
  for (const char *fixture : {
#ifdef CONSAN_MULTI_ENTRY_BARRIER_FIXTURE
           CONSAN_MULTI_ENTRY_BARRIER_FIXTURE,
#endif
#ifdef CONSAN_MULTI_ENTRY_LOOP_FIXTURE
           CONSAN_MULTI_ENTRY_LOOP_FIXTURE,
#endif
#ifdef CONSAN_MULTI_ENTRY_MIXED_FIXTURE
           CONSAN_MULTI_ENTRY_MIXED_FIXTURE,
#endif
       }) {
    SCOPED_TRACE(fixture);
    const std::vector<uint8_t> original = test::read_fixture(fixture);
    ASSERT_FALSE(original.empty());
    InputError error;
    const FailureOr<PreparedImageArtifact> artifact = prepare_image(
        original, target, selected, error, FlatPolicy::Likely, ScopeKind::ExecutionTrace);
    ASSERT_TRUE(artifact.succeeded()) << error.message;
    EXPECT_EQ(selected_scope(artifact.value().facts), ScopeKind::ExecutionTrace);
    size_t selected_count = 0;
    for (const ImageEntryFacts &entry : artifact.value().facts.entries) {
      if (!entry.selected)
        continue;
      ++selected_count;
      EXPECT_EQ(entry.selected->scope, ScopeKind::ExecutionTrace);
      EXPECT_EQ(entry.selected->entry.workgroup_id_scalar, kWorkgroupIdTtmp9Selector);
      EXPECT_TRUE(entry.selected->sites.empty());
      EXPECT_TRUE(entry.selected->barriers.empty());
      ASSERT_EQ(entry.selected->boundaries.size(), 2u);
      EXPECT_EQ(entry.selected->boundaries.front().kind, BoundaryKind::Entry);
      EXPECT_EQ(entry.selected->boundaries.back().kind, BoundaryKind::Exit);
    }
    EXPECT_EQ(selected_count, 2u);
    util::StringDiagnostic contract_error;
    EXPECT_TRUE(verify_artifact_images(artifact.value().facts, original, artifact.value().image,
                                       contract_error.emitter())
                    .succeeded())
        << contract_error.message();
  }
}
#endif

#if defined(CONSAN_MULTI_ENTRY_BARRIER_FIXTURE) || defined(CONSAN_MULTI_ENTRY_LOOP_FIXTURE)
void expect_scoped_multi_entry_image(const char *fixture, ScopeKind expected_scope, bool repeated) {
  std::ifstream file(fixture, std::ios::binary);
  const std::vector<uint8_t> original = {std::istreambuf_iterator<char>(file),
                                         std::istreambuf_iterator<char>()};
  ASSERT_FALSE(original.empty());
  const TargetProfile &target = *target_profile("gfx1250");
  const std::array<std::string_view, 2> selected = {"mk_a", "mk_b"};
  InputError error;
  const FailureOr<PreparedImageArtifact> artifact =
      prepare_image(original, target, selected, error);
  ASSERT_TRUE(artifact.succeeded()) << error.message;
  const ImageFacts &facts = artifact.value().facts;
  ASSERT_EQ(facts.entries.size(), 3u);
  EXPECT_EQ(selected_scope(facts), expected_scope);
  const AmdGpuCodeObject prepared(artifact.value().image.data(), artifact.value().image.size());
  ASSERT_TRUE(prepared.is_valid());
  ASSERT_EQ(prepared.text_sections().size(), 1u);
  const Section &text = *prepared.text_sections().front();
  std::vector<EntryKey> keys;
  std::vector<uint64_t> wait_offsets;
  size_t native_count = 0;
  for (const ImageEntryFacts &entry : facts.entries) {
    if (!entry.selected) {
      ++native_count;
      EXPECT_EQ(entry.binding.name, "mk_c");
      EXPECT_EQ(entry.binding.original_group_bytes, entry.binding.prepared_group_bytes);
      EXPECT_EQ(entry.binding.prepared_sgprs, entry.original_sgprs);
      EXPECT_EQ(entry.binding.prepared_vgprs, entry.original_vgprs);
      continue;
    }
    keys.push_back(entry.key);
    const Manifest &manifest = *entry.selected;
    const FailureOr<InputProgram> program =
        build_image_entry_program(original, target, entry.binding.name, error);
    ASSERT_TRUE(program.succeeded()) << error.message;
    EXPECT_EQ(program.value().repeated, repeated);
    ASSERT_EQ(program.value().barriers.size(), 1u);
    ASSERT_EQ(manifest.barriers.size(), 1u);
    EXPECT_EQ(manifest.scope, expected_scope);
    EXPECT_EQ(manifest.entry.workgroup_id_scalar, kWorkgroupIdTtmp9Selector);
    ASSERT_EQ(manifest.sites.size(), program.value().accesses.size());
    for (size_t index = 0; index < manifest.sites.size(); ++index) {
      EXPECT_EQ(manifest.sites[index].width, program.value().accesses[index].width);
      EXPECT_EQ(manifest.sites[index].original_offset,
                program.value().accesses[index].original_offset);
    }
    const BarrierFacts &barrier = manifest.barriers.front();
    const BarrierFacts &source_barrier = program.value().barriers.front();
    EXPECT_EQ(barrier.original_drain, source_barrier.original_drain);
    EXPECT_EQ(barrier.original_signal, source_barrier.original_signal);
    EXPECT_EQ(barrier.original_wait, source_barrier.original_wait);
    EXPECT_EQ(barrier.identity, source_barrier.identity);
    EXPECT_EQ(barrier.prepared_signal, barrier.original_signal);
    ASSERT_LT(barrier.prepared_wait + 4, text.size());
    EXPECT_GE(barrier.completion_probe, barrier.prepared_wait + 4);
    EXPECT_GT(barrier.probe_size, 0u);
    EXPECT_EQ(std::memcmp(
                  original.data() + program.value().text_file_offset + barrier.original_wait,
                  artifact.value().image.data() + text.sectionOffset() + barrier.prepared_wait, 4),
              0);
    wait_offsets.push_back(barrier.original_wait);
    const LaunchDimensions dimensions = {.grid = {128, 1, 1}, .workgroup = {64, 1, 1}};
    const FailureOr<LaunchLayout> layout =
        plan_launch(manifest, dimensions, manifest.entry.original_group_bytes, 0);
    ASSERT_TRUE(layout.succeeded());
    EXPECT_EQ(layout.value().workgroup_count, 2u);
    EXPECT_EQ(layout.value().waves_per_workgroup, 2u);
    EXPECT_EQ(layout.value().wave_count, 4u);
    EXPECT_EQ(layout.value().row_stride, report_row_bytes(manifest.sites.size(), true));
    EXPECT_GT(layout.value().row_stride, report_row_bytes(manifest.sites.size(), false));
  }
  EXPECT_EQ(native_count, 1u);
  ASSERT_EQ(keys.size(), 2u);
  ASSERT_EQ(wait_offsets.size(), 2u);
  EXPECT_NE(wait_offsets[0], wait_offsets[1]);
  EXPECT_EQ(facts.selection_profile, selection_profile_digest(keys, expected_scope));
  util::StringDiagnostic contract_error;
  EXPECT_TRUE(
      verify_artifact_images(facts, original, artifact.value().image, contract_error.emitter())
          .succeeded())
      << contract_error.message();
  const FailureOr<std::vector<uint8_t>> encoded = encode_image_facts(facts);
  ASSERT_TRUE(encoded.succeeded());
  const FailureOr<ImageFacts> decoded = decode_image_facts(encoded.value());
  ASSERT_TRUE(decoded.succeeded());
  EXPECT_EQ(decoded.value(), facts);
}
#endif

#ifdef CONSAN_MULTI_ENTRY_BARRIER_FIXTURE
TEST(ConSanPrepareImageScopes, RequiredBarrierWorkgroupMustPermitTwoWavesBeforePreparation) {
  const std::filesystem::path abi_path =
      std::filesystem::path(CONSAN_MULTI_ENTRY_BARRIER_FIXTURE).parent_path() /
      "multi-entry-abi.hsaco";
  const std::vector<uint8_t> original = test::read_fixture(abi_path);
  const std::vector<uint8_t> barrier_image = test::read_fixture(CONSAN_MULTI_ENTRY_BARRIER_FIXTURE);
  ASSERT_FALSE(original.empty());
  ASSERT_FALSE(barrier_image.empty());
  const TargetProfile &target = *target_profile("gfx1250");
  InputError error;
  const FailureOr<InputProgram> no_sync =
      build_image_entry_program(original, target, "mk_a", error);
  ASSERT_TRUE(no_sync.succeeded()) << error.message;
  ASSERT_EQ(no_sync.value().wave_size, 32u);
  ASSERT_EQ(no_sync.value().accesses.size(), 2u);
  const FailureOr<InputProgram> barrier =
      build_image_entry_program(barrier_image, target, "mk_a", error);
  ASSERT_TRUE(barrier.succeeded()) << error.message;
  ASSERT_EQ(barrier.value().barriers.size(), 1u);
  const BarrierFacts &group = barrier.value().barriers.front();
  ASSERT_EQ(group.original_signal, group.original_drain + 4);
  ASSERT_EQ(group.original_wait, group.original_drain + 8);
  ASSERT_GE(no_sync.value().accesses.back().original_offset, 12u);
  const uint64_t wait_offset =
      no_sync.value().text_file_offset + no_sync.value().accesses.back().original_offset - 12;
  struct Requirement {
    bool barrier;
    uint32_t required;
    uint32_t maximum;
  };
  const std::array<Requirement, 6> requirements = {{
      {.barrier = true, .required = 16, .maximum = 64},
      {.barrier = true, .required = 32, .maximum = 64},
      {.barrier = true, .required = 33, .maximum = 64},
      {.barrier = true, .required = 64, .maximum = 64},
      {.barrier = true, .required = 32, .maximum = 32},
      {.barrier = false, .required = 32, .maximum = 64},
  }};
  for (const Requirement &requirement : requirements) {
    SCOPED_TRACE(requirement.barrier);
    SCOPED_TRACE(requirement.required);
    SCOPED_TRACE(requirement.maximum);
    std::vector<uint8_t> image = original;
    // Replace the fixture's three wait words after the write with a canonical
    // drain/signal/wait group, retaining the argument note's required shape.
    if (requirement.barrier)
      std::copy_n(barrier_image.begin() + barrier.value().text_file_offset + group.original_drain,
                  12, image.begin() + wait_offset);
    const FailureOr<amdhsa::MetadataDocument> metadata = amdhsa::MetadataDocument::parse(image);
    ASSERT_TRUE(metadata.succeeded());
    const amdhsa::MetadataValue *entries = metadata.value().root().field("amdhsa.kernels");
    ASSERT_NE(entries, nullptr);
    const amdhsa::MetadataValue &entry = entries->array.front();
    const amdhsa::MetadataValue *shape = entry.field(".reqd_workgroup_size");
    const amdhsa::MetadataValue *maximum = entry.field(".max_flat_workgroup_size");
    ASSERT_NE(shape, nullptr);
    ASSERT_NE(maximum, nullptr);
    ASSERT_EQ(shape->array.size(), 3u);
    ASSERT_EQ(shape->array.front().integer_bytes, 0u);
    ASSERT_EQ(maximum->integer_bytes, 0u);
    const size_t payload_offset = metadata.value().payload().data() - image.data();
    image[payload_offset + shape->array.front().offset] =
        static_cast<uint8_t>(requirement.required);
    image[payload_offset + maximum->offset] = static_cast<uint8_t>(requirement.maximum);
    const std::array<std::string_view, 1> selected = {"mk_a"};
    const FailureOr<PreparedImageArtifact> artifact = prepare_image(image, target, selected, error);
    if (requirement.barrier && requirement.required <= no_sync.value().wave_size) {
      EXPECT_TRUE(artifact.failed());
      EXPECT_EQ(error.code, InputErrorCode::UnsupportedEntry);
      const char *diagnostic =
          requirement.maximum <= no_sync.value().wave_size
              ? "barrier profile requires a maximum workgroup size permitting two waves"
              : "required workgroup size must permit two waves for barrier profile";
      EXPECT_EQ(error.message, diagnostic);
      continue;
    }
    ASSERT_TRUE(artifact.succeeded()) << error.message;
    ASSERT_TRUE(artifact.value().facts.entries.front().selected);
    const Manifest &manifest = *artifact.value().facts.entries.front().selected;
    EXPECT_EQ(manifest.entry.required_workgroup_size,
              (std::array<uint32_t, 3>{requirement.required, 1, 1}));
    EXPECT_EQ(manifest.scope, requirement.barrier ? ScopeKind::NativeLdsWorkgroupBarrier
                                                  : ScopeKind::NativeLdsNoSynchronization);
    EXPECT_EQ(manifest.barriers.size(), requirement.barrier ? 1u : 0u);
    EXPECT_TRUE(plan_launch(manifest, {{requirement.required, 1, 1}, {requirement.required, 1, 1}},
                            manifest.entry.original_group_bytes, 0)
                    .succeeded());
  }
}

TEST(ConSanPrepareImageScopes, WholeImageKeepsPerEntryBarrierCompletionAndWorkgroupFacts) {
  ASSERT_NO_FATAL_FAILURE(expect_scoped_multi_entry_image(
      CONSAN_MULTI_ENTRY_BARRIER_FIXTURE, ScopeKind::NativeLdsWorkgroupBarrier, false));
}
#endif

#ifdef CONSAN_MULTI_ENTRY_LOOP_FIXTURE
TEST(ConSanPrepareImageScopes, WholeImageKeepsPerEntryLoopCompletionAndWorkgroupFacts) {
  ASSERT_NO_FATAL_FAILURE(expect_scoped_multi_entry_image(
      CONSAN_MULTI_ENTRY_LOOP_FIXTURE, ScopeKind::NativeLdsWorkgroupBarrierLoop, true));
}
#endif

#ifdef CONSAN_MULTI_ENTRY_MIXED_FIXTURE
TEST(ConSanPrepareImageScopes, MixedLdsScopesPreserveEachEntryWhileHomogeneousSubsetsRemainValid) {
  std::ifstream file(CONSAN_MULTI_ENTRY_MIXED_FIXTURE, std::ios::binary);
  const std::vector<uint8_t> original = {std::istreambuf_iterator<char>(file),
                                         std::istreambuf_iterator<char>()};
  ASSERT_FALSE(original.empty());
  const TargetProfile &target = *target_profile("gfx1250");
  const std::array<std::string_view, 2> selected = {"mk_a", "mk_b"};
  InputError error;
  const FailureOr<PreparedImageArtifact> mixed = prepare_image(original, target, selected, error);
  ASSERT_TRUE(mixed.succeeded()) << error.message;
  EXPECT_FALSE(selected_scope(mixed.value().facts));
  for (const ImageEntryFacts &entry : mixed.value().facts.entries) {
    if (!entry.selected)
      continue;
    EXPECT_EQ(entry.selected->scope, entry.binding.name == "mk_a"
                                         ? ScopeKind::NativeLdsWorkgroupBarrier
                                         : ScopeKind::NativeLdsNoSynchronization);
  }
  const FailureOr<std::vector<uint8_t>> encoded = encode_image_facts(mixed.value().facts);
  ASSERT_TRUE(encoded.succeeded());
  const FailureOr<ImageFacts> decoded = decode_image_facts(encoded.value());
  ASSERT_TRUE(decoded.succeeded());
  EXPECT_EQ(decoded.value(), mixed.value().facts);
  for (const std::string_view name : selected) {
    const std::array<std::string_view, 1> subset = {name};
    const FailureOr<PreparedImageArtifact> artifact =
        prepare_image(original, target, subset, error);
    ASSERT_TRUE(artifact.succeeded()) << error.message;
    const ScopeKind expected = name == "mk_a" ? ScopeKind::NativeLdsWorkgroupBarrier
                                              : ScopeKind::NativeLdsNoSynchronization;
    EXPECT_EQ(selected_scope(artifact.value().facts), expected);
  }
}
#endif

class ConSanPrepare : public ::testing::Test {
protected:
  void SetUp() override {
#ifndef CONSAN_FIXTURE_DIR
    GTEST_SKIP() << "gfx1100 assembler/linker fixtures unavailable";
#else
    original_ = load("race");
    ASSERT_FALSE(original_.empty());
#endif
  }
  static std::vector<uint8_t> load(std::string_view name) {
#ifdef CONSAN_FIXTURE_DIR
    std::ifstream file(std::string(CONSAN_FIXTURE_DIR) + "/" + std::string(name) + ".hsaco",
                       std::ios::binary);
    return {std::istreambuf_iterator<char>(file), std::istreambuf_iterator<char>()};
#else
    (void)name;
    return {};
#endif
  }
  std::vector<uint8_t> original_;
  InputError error_;
};

TEST_F(ConSanPrepare, StaticSelectionPreservesRequiredBarrierWithNoAccessProbes) {
  const TargetProfile &target = *target_profile("gfx1100");
  const std::vector<uint8_t> original = load("targets/gfx1100/wave32/native-15");
  const FailureOr<PreparedArtifact> dense =
      prepare(original, target, "lds_producer_consumer", error_);
  ASSERT_TRUE(dense.succeeded()) << error_.message;
  const FailureOr<PreparedArtifact> sampled =
      prepare(original, target, "lds_producer_consumer", error_, FlatPolicy::Likely,
              {.stride = 4, .offset = 3});
  ASSERT_TRUE(sampled.succeeded()) << error_.message;
  const Manifest &manifest = sampled.value().manifest;
  ASSERT_EQ(manifest.scope, ScopeKind::NativeLdsWorkgroupBarrier);
  ASSERT_TRUE(manifest.sites.empty());
  EXPECT_EQ(manifest.excluded_sites.size(), dense.value().manifest.sites.size());
  ASSERT_EQ(manifest.barriers.size(), 1u);
  EXPECT_EQ(manifest.barriers.front().original_wait,
            dense.value().manifest.barriers.front().original_wait);
  EXPECT_NE(manifest.barriers.front().probe_size, 0u);
}

TEST_F(ConSanPrepare, V3SingleEntryPreparationRetainsVersionAndResourceMetadata) {
  const std::vector<uint8_t> original =
      metadata_variant(original_, ELFABIVERSION_AMDGPU_HSA_V3, 0, true, "generic");
  ASSERT_FALSE(original.empty());
  const FailureOr<PreparedArtifact> artifact =
      prepare(original, *target_profile("gfx1100"), "lds_producer_consumer", error_);
  ASSERT_TRUE(artifact.succeeded()) << error_.message;
  EXPECT_EQ(artifact.value().manifest.code_object_abi, 3u);
  EXPECT_EQ(artifact.value().image[EI_ABIVERSION], ELFABIVERSION_AMDGPU_HSA_V3);
  EXPECT_TRUE(validate_prepared(original, artifact.value(), error_).succeeded()) << error_.message;
}

TEST_F(ConSanPrepare, V4SingleEntryPreparationRetainsVersionAndResourceMetadata) {
  const std::vector<uint8_t> explicit_size =
      metadata_variant(original_, ELFABIVERSION_AMDGPU_HSA_V4, 1, true, "generic");
  ASSERT_FALSE(explicit_size.empty());
  for (const bool unspecified : {false, true}) {
    SCOPED_TRACE(unspecified);
    const std::vector<uint8_t> original =
        unspecified ? unspecified_kernarg_sizes(explicit_size) : explicit_size;
    ASSERT_FALSE(original.empty());
    const FailureOr<PreparedArtifact> artifact =
        prepare(original, *target_profile("gfx1100"), "lds_producer_consumer", error_);
    ASSERT_TRUE(artifact.succeeded()) << error_.message;
    EXPECT_EQ(artifact.value().manifest.code_object_abi, 4u);
    EXPECT_EQ(artifact.value().image[EI_ABIVERSION], ELFABIVERSION_AMDGPU_HSA_V4);
    EXPECT_TRUE(validate_prepared(original, artifact.value(), error_).succeeded())
        << error_.message;
  }
}

TEST_F(ConSanPrepare, AllAdmittedCompanionsHaveOwningValidatedReplayableArtifacts) {
  for (const std::string_view name :
       {"race", "disjoint", "read_read", "collision", "single_lane", "alias", "immediate",
        "four_ranges", "exhausted", "empty", "branched"}) {
    const std::vector<uint8_t> original = load(name);
    const FailureOr<PreparedArtifact> artifact =
        prepare(original, *target_profile("gfx1100"), "lds_producer_consumer", error_);
    ASSERT_TRUE(artifact.succeeded()) << name << ": " << error_.message;
    EXPECT_TRUE(validate_prepared(original, artifact.value(), error_).succeeded())
        << error_.message;
    util::StringDiagnostic image_error;
    EXPECT_TRUE(verify_artifact_images(artifact.value().manifest, original, artifact.value().image,
                                       image_error.emitter())
                    .succeeded())
        << name << ": " << image_error.message();
    const FailureOr<std::vector<uint8_t>> encoded = encode_manifest(artifact.value().manifest);
    ASSERT_TRUE(encoded.succeeded());
    const FailureOr<Manifest> decoded = decode_manifest(encoded.value());
    ASSERT_TRUE(decoded.succeeded());
    EXPECT_EQ(decoded.value(), artifact.value().manifest);
    const FailureOr<PreparedArtifact> repeated =
        prepare(original, *target_profile("gfx1100"), "lds_producer_consumer", error_);
    ASSERT_TRUE(repeated.succeeded());
    EXPECT_EQ(repeated.value().image, artifact.value().image);
    EXPECT_EQ(repeated.value().manifest, artifact.value().manifest);
  }
}

TEST_F(ConSanPrepare, DropBarrierMutantReceivesFreshPreparation) {
  std::vector<uint8_t> source_image = load("barrier");
  ASSERT_FALSE(source_image.empty());
  const std::vector<uint8_t> pristine = source_image;
  const TargetProfile *target = target_profile("gfx1100");
  ASSERT_NE(target, nullptr);
  EXPECT_TRUE(prepare(pristine, *target, "lds_producer_consumer", error_).failed());
  EXPECT_EQ(error_.code, InputErrorCode::UnsupportedSynchronization);

  std::vector<uint8_t> mutant;
  {
    FaultMutationContext context(source_image);
    FaultMutationError mutation_error;
    const FailureOr<FaultBarrierInventory> inventory =
        discover_drop_barriers(context, "lds_producer_consumer", mutation_error);
    ASSERT_TRUE(inventory.succeeded()) << mutation_error.message;
    ASSERT_EQ(inventory.value().owner().entry_offset, 0u);
    ASSERT_EQ(inventory.value().barriers().size(), 1u);
    const FailureOr<DropBarrierSelection> selected =
        select_drop_barrier(inventory.value(), {}, mutation_error);
    ASSERT_TRUE(selected.succeeded()) << mutation_error.message;
    ASSERT_EQ(selected.value().barrier().members.size(), 1u);
    EXPECT_EQ(selected.value().barrier().members.front().offset, 0x34u);
    const FailureOr<DropBarrierResult> dropped =
        apply_drop_barrier(context, selected.value(), mutation_error);
    ASSERT_TRUE(dropped.succeeded()) << mutation_error.message;
    EXPECT_EQ(dropped.value().logical_mutation_count, 1u);
    EXPECT_TRUE(std::ranges::equal(context.image(), pristine));
    EXPECT_EQ(source_image, pristine);
    mutant = dropped.value().image;
  }
  ASSERT_FALSE(mutant.empty());
  EXPECT_NE(mutant, pristine);

  // Preparation must own and reanalyze the emitted image after the FI context,
  // inventory, selection and result have expired, including a second DBI pass.
  const FailureOr<PreparedArtifact> artifact =
      prepare(mutant, *target, "lds_producer_consumer", error_);
  ASSERT_TRUE(artifact.succeeded()) << error_.message;
  const Manifest &manifest = artifact.value().manifest;
  EXPECT_EQ(manifest.original.sha256, digest(mutant));
  EXPECT_NE(manifest.original.sha256, digest(pristine));
  EXPECT_EQ(manifest.original.bytes, mutant.size());
  ASSERT_EQ(manifest.sites.size(), 2u);
  // native_lds.s case 7 has ds_store_b32 at 0x28 and ds_load_b32 at 0x40.
  // Keep these source expectations independent of the mutant input analysis.
  EXPECT_EQ(manifest.sites[0].id, 0u);
  EXPECT_EQ(manifest.sites[0].original_offset, 0x28u);
  EXPECT_EQ(manifest.sites[0].access, AccessKind::Write);
  EXPECT_EQ(manifest.sites[0].original_size, 8u);
  EXPECT_EQ(manifest.sites[1].id, 1u);
  EXPECT_EQ(manifest.sites[1].original_offset, 0x40u);
  EXPECT_EQ(manifest.sites[1].access, AccessKind::Read);
  EXPECT_EQ(manifest.sites[1].original_size, 8u);
  util::StringDiagnostic image_error;
  EXPECT_TRUE(
      verify_artifact_images(manifest, mutant, artifact.value().image, image_error.emitter())
          .succeeded())
      << image_error.message();
  EXPECT_EQ(source_image, pristine);
}

TEST_F(ConSanPrepare, NonExecutableOriginalCannotProduceAPublishableArtifact) {
  Elf64_Ehdr header{};
  std::memcpy(&header, original_.data(), sizeof(header));
  bool changed = false;
  for (size_t index = 0; index < header.e_phnum; ++index) {
    const size_t offset = header.e_phoff + index * sizeof(Elf64_Phdr);
    Elf64_Phdr segment{};
    std::memcpy(&segment, original_.data() + offset, sizeof(segment));
    if (segment.p_type == PT_LOAD && (segment.p_flags & PF_X) != 0) {
      segment.p_flags &= ~PF_X;
      std::memcpy(original_.data() + offset, &segment, sizeof(segment));
      changed = true;
    }
  }
  ASSERT_TRUE(changed);
  ASSERT_TRUE(
      build_input_program(original_, *target_profile("gfx1100"), "lds_producer_consumer", error_)
          .succeeded());
  EXPECT_TRUE(
      prepare(original_, *target_profile("gfx1100"), "lds_producer_consumer", error_).failed());
  EXPECT_NE(error_.message.find("executable .text"), std::string::npos);
}

TEST_F(ConSanPrepare, EntrySelectionIsIndependentOfTheExampleKernelName) {
  const std::vector<uint8_t> bytes = load("renamed");
  const FailureOr<PreparedArtifact> artifact =
      prepare(bytes, *target_profile("gfx1100"), "renamed_input", error_);
  ASSERT_TRUE(artifact.succeeded()) << error_.message;
  EXPECT_EQ(artifact.value().manifest.entry.name, "renamed_input");
  EXPECT_EQ(artifact.value().manifest.sites.size(), 2u);
  EXPECT_TRUE(prepare(bytes, *target_profile("gfx1100"), "lds_producer_consumer", error_).failed());
}

TEST_F(ConSanPrepare, EntryPrologueOffsetsMustMatchTheRuntimeWrapper) {
  const FailureOr<InputProgram> input =
      build_input_program(original_, *target_profile("gfx1100"), "lds_producer_consumer", error_);
  ASSERT_TRUE(input.succeeded()) << error_.message;
  const std::optional<KernargExtensionLayout> kernarg = make_kernarg_extension_layout(
      input.value().kernel.descriptor.kernarg_size, kContextPointerPayloads);
  ASSERT_TRUE(kernarg.has_value());
  const FailureOr<PreparedArtifact> artifact =
      prepare(original_, *target_profile("gfx1100"), "lds_producer_consumer", error_);
  ASSERT_TRUE(artifact.succeeded()) << error_.message;
  AmdGpuCodeObject object(artifact.value().image.data(), artifact.value().image.size());
  bool found = false;
  for (const std::unique_ptr<Section> &section : object.all_sections()) {
    if (section->name() != kKernargExtensionMetadataSectionName) {
      continue;
    }
    const std::optional<std::vector<KernargExtensionMetadata>> records =
        parse_kernarg_extension_metadata(
            {reinterpret_cast<const uint8_t *>(section->data()), section->size()});
    ASSERT_TRUE(records);
    ASSERT_EQ(records->size(), 1u);
    const KernargExtensionMetadata &record = records->front();
    EXPECT_EQ(record.kernel_name, "lds_producer_consumer");
    EXPECT_EQ(record.original_kernarg_size, kernarg->original_kernarg_size);
    ASSERT_EQ(record.payloads.size(), 1u);
    const std::array payloads{KernargExtensionPayloadLayout{record.payloads.front().size,
                                                            record.payloads.front().alignment}};
    const std::optional<KernargExtensionLayout> declared =
        make_kernarg_extension_layout(record.original_kernarg_size, payloads);
    ASSERT_TRUE(declared);
    EXPECT_EQ(declared->wrapper_size, kernarg->wrapper_size);
    EXPECT_EQ(declared->payload_offsets, kernarg->payload_offsets);
    EXPECT_EQ(declared->original_kernarg_pointer_offset, kernarg->original_kernarg_pointer_offset);
    found = true;
  }
  EXPECT_TRUE(found);
}

TEST_F(ConSanPrepare, EntryNamesMustBeUsableByTheShippedJsonAnalyzer) {
  constexpr std::string_view original_name = "lds_producer_consumer";
  for (const bool valid : {false, true}) {
    std::string name(original_name);
    name[0] = valid ? '\xc3' : '\xff';
    if (valid) {
      name[1] = '\xa9';
    }
    std::vector<uint8_t> image = original_;
    size_t replacements = 0;
    for (std::vector<uint8_t>::iterator position = image.begin();;) {
      position = std::search(position, image.end(), original_name.begin(), original_name.end());
      if (position == image.end()) {
        break;
      }
      std::memcpy(&*position, name.data(), name.size());
      position += name.size();
      ++replacements;
    }
    ASSERT_GE(replacements, 3u); // ELF symbols and AMDHSA metadata agree on the name.
    const FailureOr<InputProgram> input =
        build_input_program(image, *target_profile("gfx1100"), name, error_);
    ASSERT_TRUE(input.succeeded()) << error_.message;
    const FailureOr<PreparedArtifact> artifact =
        prepare(image, *target_profile("gfx1100"), name, error_);
    if (valid) {
      ASSERT_TRUE(artifact.succeeded()) << error_.message;
      EXPECT_EQ(artifact.value().manifest.entry.name, name);
    } else {
      EXPECT_TRUE(artifact.failed());
      EXPECT_EQ(error_.code, InputErrorCode::UnsupportedEntry);
      EXPECT_EQ(error_.message, "entry name is not valid UTF-8 for JSON output");
    }
  }
}

TEST_F(ConSanPrepare, CanonicalReloweringRejectsAnotherQuotaAfterSlotsAreAdjusted) {
  FailureOr<PreparedArtifact> artifact =
      prepare(original_, *target_profile("gfx1100"), "lds_producer_consumer", error_,
              FlatPolicy::Strict, {}, {}, {}, 8);
  ASSERT_TRUE(artifact.succeeded()) << error_.message;
  Manifest &manifest = artifact.value().manifest;
  manifest.address_groups_per_site = 4;
  for (SiteFacts &site : manifest.sites)
    site.first_slot = 4 * site.id;
  ASSERT_TRUE(validate_manifest(manifest).succeeded());
  EXPECT_TRUE(validate_prepared(original_, artifact.value(), error_).failed());
  EXPECT_NE(error_.message.find("canonical preservation plan"), std::string::npos);
}

TEST_F(ConSanPrepare, ModifiedPreparedIsaAndMappingsFailAfterRecomputingTheirImageDigest) {
  FailureOr<PreparedArtifact> artifact =
      prepare(original_, *target_profile("gfx1100"), "lds_producer_consumer", error_);
  ASSERT_TRUE(artifact.succeeded()) << error_.message;
  const FailureOr<InputProgram> input =
      build_input_program(original_, *target_profile("gfx1100"), "lds_producer_consumer", error_);
  ASSERT_TRUE(input.succeeded());
  PreparedArtifact broken = artifact.value();
  // Keep the altered envelope disjoint so canonical-plan validation, rather
  // than the structural overlap guard, rejects this mapping.
  ASSERT_GT(broken.manifest.sites[0].probe_size, 4u);
  broken.manifest.sites[0].probe_offset += 4;
  broken.manifest.sites[0].probe_size -= 4;
  EXPECT_TRUE(validate_manifest(broken.manifest).succeeded());
  EXPECT_TRUE(validate_prepared(original_, broken, error_).failed());
  EXPECT_NE(error_.message.find("canonical preservation plan"), std::string::npos);
  broken = artifact.value();
  // Mutate an original guest operand, not a file checksum or framing byte.
  broken
      .image[input.value().text_file_offset + broken.manifest.sites[0].prepared_guest_offset + 4] ^=
      1;
  broken.manifest.prepared.sha256 = digest(broken.image);
  EXPECT_TRUE(match_images(broken.manifest, original_, broken.image).succeeded());
  EXPECT_TRUE(validate_prepared(original_, broken, error_).failed());
}

TEST_F(ConSanPrepare, RegisterPressureReturnsAResourceErrorInsteadOfAnInternalAssertion) {
  const FailureOr<InputProgram> input =
      build_input_program(original_, *target_profile("gfx1100"), "lds_producer_consumer", error_);
  ASSERT_TRUE(input.succeeded()) << error_.message;
  std::string metadata_error;
  const FailureOr<MetadataResources> metadata =
      inspect_metadata(original_, input.value().kernel, &metadata_error);
  ASSERT_TRUE(metadata.succeeded()) << metadata_error;
  const uint32_t unavailable = static_cast<uint32_t>(REGISTER_SET_ALLOCATABLE_SGPRS);
  for (const uint32_t declared : {metadata.value().sgprs, unavailable}) {
    SCOPED_TRACE(declared);
    std::vector<uint8_t> image = original_;
    MetadataResources resources = metadata.value();
    resources.sgprs = declared;
    ASSERT_TRUE(amdhsa::update_resource_metadata(image, input.value().kernel,
                                                 input.value().kernel.descriptor, resources.sgprs,
                                                 resources.vgprs, &metadata_error)
                    .succeeded())
        << metadata_error;
    const FailureOr<InputProgram> qualified =
        build_input_program(image, *target_profile("gfx1100"), "lds_producer_consumer", error_);
    ASSERT_TRUE(qualified.succeeded()) << error_.message;
    EXPECT_EQ(qualified.value().original_sgprs, declared);
    const FailureOr<PreparedArtifact> artifact =
        prepare(image, *target_profile("gfx1100"), "lds_producer_consumer", error_);
    if (declared == metadata.value().sgprs) {
      ASSERT_TRUE(artifact.succeeded()) << error_.message;
      const Manifest &manifest = artifact.value().manifest;
      EXPECT_GE(manifest.entry.prepared_sgprs, declared);
      EXPECT_LE(manifest.entry.prepared_sgprs, REGISTER_SET_ALLOCATABLE_SGPRS);
      EXPECT_GE(manifest.entry.prepared_vgprs, metadata.value().vgprs);
      EXPECT_LE(manifest.entry.prepared_vgprs, 256u);
      util::StringDiagnostic image_error;
      EXPECT_TRUE(
          verify_artifact_images(manifest, image, artifact.value().image, image_error.emitter())
              .succeeded())
          << image_error.message();
    } else {
      EXPECT_TRUE(artifact.failed());
      EXPECT_EQ(error_.code, InputErrorCode::ResourceLimit);
      EXPECT_FALSE(error_.message.empty());
    }
  }
}

TEST_F(ConSanPrepare, DescriptorAndMetadataMismatchCannotProduceAnArtifact) {
  const FailureOr<InputProgram> input =
      build_input_program(original_, *target_profile("gfx1100"), "lds_producer_consumer", error_);
  ASSERT_TRUE(input.succeeded());
  rocjitsu::amdhsa::kernel_descriptor_t descriptor = input.value().kernel.descriptor;
  descriptor.kernarg_size += 8;
  std::memcpy(original_.data() + input.value().kernel.descriptor_file_offset, &descriptor,
              sizeof(descriptor));
  EXPECT_TRUE(
      prepare(original_, *target_profile("gfx1100"), "lds_producer_consumer", error_).failed());
  EXPECT_NE(error_.message.find("metadata"), std::string::npos);
}

TEST_F(ConSanPrepare, MetadataGrowthFailureDoesNotPartiallyMutateTheImage) {
  const FailureOr<InputProgram> input =
      build_input_program(original_, *target_profile("gfx1100"), "lds_producer_consumer", error_);
  ASSERT_TRUE(input.succeeded());
  const std::vector<uint8_t> saved = original_;
  std::string message;
  amdhsa::kernel_descriptor_t descriptor = input.value().kernel.descriptor;
  descriptor.kernarg_size = 4096;
  EXPECT_TRUE(amdhsa::update_resource_metadata(original_, input.value().kernel, descriptor, 28, 16,
                                               &message)
                  .failed());
  EXPECT_EQ(original_, saved);
  EXPECT_NE(message.find("wider"), std::string::npos);
}

TEST_F(ConSanPrepare, ConcreteElfTargetMismatchFailsEvenWhenTheRequestedTargetIsGfx1100) {
  Elf64_Ehdr header{};
  std::memcpy(&header, original_.data(), sizeof(header));
  header.e_flags ^= 1;
  std::memcpy(original_.data(), &header, sizeof(header));
  EXPECT_TRUE(
      prepare(original_, *target_profile("gfx1100"), "lds_producer_consumer", error_).failed());
  EXPECT_EQ(error_.code, InputErrorCode::UnsupportedTarget);
}

TEST_F(ConSanPrepare, Gfx1100Wave32RequiresTheInputSgprPaddingWorkaround) {
  const FailureOr<InputProgram> input =
      build_input_program(original_, *target_profile("gfx1100"), "lds_producer_consumer", error_);
  ASSERT_TRUE(input.succeeded());
  rocjitsu::amdhsa::kernel_descriptor_t descriptor = input.value().kernel.descriptor;
  set_kernel_descriptor_user_sgpr_count(rocjitsu::IsaFamily::Rdna3, descriptor, 2);
  std::memcpy(original_.data() + input.value().kernel.descriptor_file_offset, &descriptor,
              sizeof(descriptor));
  EXPECT_TRUE(
      prepare(original_, *target_profile("gfx1100"), "lds_producer_consumer", error_).failed());
  EXPECT_EQ(error_.code, InputErrorCode::UnsupportedEntry);
  EXPECT_NE(error_.message.find("SGPR padding"), std::string::npos);
}

TEST_F(ConSanPrepare, TransportStartsUnenteredAndOwnsExactParentAndGeometryBindings) {
  const FailureOr<PreparedArtifact> artifact =
      prepare(original_, *target_profile("gfx1100"), "lds_producer_consumer", error_);
  ASSERT_TRUE(artifact.succeeded()) << error_.message;
  const Manifest &manifest = artifact.value().manifest;
  const LaunchDimensions shape{{64, 1, 1}, {64, 1, 1}};
  const FailureOr<TransportImage> image = initialize_transport(manifest, shape, 8, 0, 101, 0x10000);
  ASSERT_TRUE(image.succeeded());
  EXPECT_EQ(wire::read_u64(image.value().context, wire::kContextSerial), 101u);
  EXPECT_EQ(wire::read_u64(image.value().context, wire::kContextReportPointer), 0x10000u);
  EXPECT_EQ(wire::read_u64(image.value().context, wire::kContextReportBytes),
            image.value().report.size());
  for (uint32_t wave = 0; wave < 2; ++wave) {
    const size_t row = kReportHeaderBytes + wave * 576;
    EXPECT_EQ(wire::read_u32(image.value().report, row + wire::kRowStatus), 0u);
    EXPECT_EQ(wire::read_u64(image.value().report, row + wire::kRowSerial), 101u);
    EXPECT_EQ(wire::read_u32(image.value().report, row + wire::kRowWave), wave);
  }
  EXPECT_TRUE(initialize_transport(manifest, shape, 8, 0, 0, 0x10000).failed());
  EXPECT_TRUE(initialize_transport(manifest, shape, 8, 0, 101, 0).failed());
  EXPECT_TRUE(initialize_transport(manifest, shape, 8, 0, 101, UINT64_MAX - 63).failed());
  EXPECT_FALSE(wire::read_u32({}, 0).has_value());
  EXPECT_FALSE(wire::read_u64({}, SIZE_MAX).has_value());
}

} // namespace
} // namespace rocjitsu::consan
