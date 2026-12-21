// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#include "../amdhsa_metadata_test_util.h"
#include "../dbi_test_util.h"

#include "rocjitsu/code/amdhsa_metadata.h"

#include <gtest/gtest.h>

#include <algorithm>
#include <cstring>
#include <string>
#include <utility>
#include <vector>

namespace rocjitsu {
namespace {

std::vector<KernelDescriptorInfo> descriptors(const std::vector<uint8_t> &image) {
  const AmdGpuCodeObject object(image.data(), image.size());
  if (!object.is_valid() || object.text_sections().size() != 1) {
    return {};
  }
  const Section &text = *object.text_sections().front();
  return scan_kernel_descriptors(image, text.sectionOffset(), text.size());
}

std::vector<uint8_t> plain_kernel() {
  return test::make_kernarg_kernel_elf({0xbf800000u, 0xbf810000u}, 4096,
                                       EF_AMDGPU_MACH_AMDGCN_GFX950, 20);
}

TEST(AmdhsaMetadata, UpdatesSelectedKernelDescriptorAndNoteTogether) {
  const std::vector<uint8_t> image = test::with_resource_metadata(
      test::make_gfx950_two_kernel_elf({0xbf800000u, 0xbf810000u}, 4096),
      {{"test_kernel0", 0, 16, 4}, {"test_kernel1", 0, 16, 4}});
  const std::vector<KernelDescriptorInfo> kernels = descriptors(image);
  ASSERT_EQ(kernels.size(), 2u);
  const AmdGpuCodeObject object(image.data(), image.size());
  CodeObjectPatcher patcher(object);
  amdhsa::kernel_descriptor_t descriptor = kernels.front().descriptor;
  descriptor.kernarg_size = 24;
  RJ_AMDHSA_BITS_SET(descriptor.compute_pgm_rsrc1,
                     amdhsa::COMPUTE_PGM_RSRC1_GRANULATED_WAVEFRONT_SGPR_COUNT, 5);
  RJ_AMDHSA_BITS_SET(descriptor.compute_pgm_rsrc1,
                     amdhsa::COMPUTE_PGM_RSRC1_GRANULATED_WORKITEM_VGPR_COUNT, 1);
  std::string error;
  ASSERT_TRUE(patcher.patch_kernel_resources(kernels.front(), descriptor, 40, 8, &error)) << error;
  const FailureOr<amdhsa::MetadataDocument> metadata =
      amdhsa::MetadataDocument::parse(patcher.image_bytes(), &error);
  ASSERT_TRUE(metadata.succeeded()) << error;
  const amdhsa::MetadataValue *entries = metadata.value().root().field("amdhsa.kernels");
  ASSERT_NE(entries, nullptr);
  ASSERT_EQ(entries->array.size(), 2u);
  EXPECT_EQ(entries->array[0].integer_field(".kernarg_segment_size"), 24u);
  EXPECT_EQ(entries->array[0].integer_field(".sgpr_count"), 40u);
  EXPECT_EQ(entries->array[0].integer_field(".vgpr_count"), 8u);
  EXPECT_EQ(entries->array[1].integer_field(".sgpr_count"), 16u);
  EXPECT_EQ(entries->array[1].integer_field(".kernarg_segment_size"), 0u);
  EXPECT_EQ(entries->array[0].integer_field(".private_segment_fixed_size"), 4096u);
  EXPECT_TRUE(metadata.value().root().text_field_is("vendor.extra", "unchanged"));
  const std::vector<uint8_t> updated = patcher.emit();
  const std::vector<KernelDescriptorInfo> changed = descriptors(updated);
  ASSERT_EQ(changed.size(), 2u);
  EXPECT_EQ(std::memcmp(&changed[0].descriptor, &descriptor, sizeof(descriptor)), 0);
  EXPECT_EQ(std::memcmp(&changed[1].descriptor, &kernels[1].descriptor, sizeof(descriptor)), 0);
}

TEST(AmdhsaMetadata, ResourceUpdatesRequireCoherentCodeObjectAndMetadataVersions) {
  struct VersionCase {
    uint8_t abi;
    uint8_t metadata_minor;
    bool valid;
  };
  for (const VersionCase version : {
           VersionCase{.abi = ELFABIVERSION_AMDGPU_HSA_V3, .metadata_minor = 0, .valid = true},
           VersionCase{.abi = ELFABIVERSION_AMDGPU_HSA_V4, .metadata_minor = 1, .valid = true},
           VersionCase{.abi = ELFABIVERSION_AMDGPU_HSA_V5, .metadata_minor = 2, .valid = true},
           VersionCase{.abi = ELFABIVERSION_AMDGPU_HSA_V6, .metadata_minor = 2, .valid = true},
           VersionCase{.abi = ELFABIVERSION_AMDGPU_HSA_V4, .metadata_minor = 2, .valid = false},
           VersionCase{.abi = ELFABIVERSION_AMDGPU_HSA_V5, .metadata_minor = 1, .valid = false},
           VersionCase{.abi = ELFABIVERSION_AMDGPU_HSA_V3, .metadata_minor = 1, .valid = false},
           VersionCase{.abi = ELFABIVERSION_AMDGPU_HSA_V6, .metadata_minor = 1, .valid = false},
           VersionCase{.abi = ELFABIVERSION_AMDGPU_HSA_V4, .metadata_minor = 0, .valid = false},
           VersionCase{.abi = ELFABIVERSION_AMDGPU_HSA_V5, .metadata_minor = 3, .valid = false},
           VersionCase{.abi = ELFABIVERSION_AMDGPU_HSA_V2, .metadata_minor = 0, .valid = false},
           VersionCase{.abi = 255, .metadata_minor = 2, .valid = false},
       }) {
    SCOPED_TRACE(version.abi);
    SCOPED_TRACE(version.metadata_minor);
    std::vector<uint8_t> image =
        test::with_resource_metadata(plain_kernel(), {{"test_kernel", 20, 16, 4}});
    const FailureOr<amdhsa::MetadataDocument> original = amdhsa::MetadataDocument::parse(image);
    ASSERT_TRUE(original.succeeded());
    const amdhsa::MetadataValue *metadata_version = original.value().root().field("amdhsa.version");
    ASSERT_NE(metadata_version, nullptr);
    ASSERT_EQ(metadata_version->array.size(), 2u);
    ASSERT_EQ(metadata_version->array[1].integer_bytes, 0u);
    const size_t payload_offset = original.value().payload().data() - image.data();
    image[payload_offset + metadata_version->array[1].offset] = version.metadata_minor;
    image[EI_ABIVERSION] = version.abi;
    const std::vector<KernelDescriptorInfo> kernels = descriptors(image);
    ASSERT_EQ(kernels.size(), 1u);
    const AmdGpuCodeObject object(image.data(), image.size());
    CodeObjectPatcher patcher(object);
    amdhsa::kernel_descriptor_t descriptor = kernels.front().descriptor;
    descriptor.kernarg_size = 40;
    std::string error;
    const bool updated = patcher.patch_kernel_resources(kernels.front(), descriptor, 40, 8, &error);
    ASSERT_EQ(updated, version.valid) << error;
    if (!version.valid) {
      EXPECT_NE(error.find("version"), std::string::npos);
      EXPECT_TRUE(std::ranges::equal(patcher.image_bytes(), image));
      continue;
    }
    EXPECT_EQ(patcher.image_bytes()[EI_ABIVERSION], version.abi);
    const FailureOr<amdhsa::MetadataDocument> metadata =
        amdhsa::MetadataDocument::parse(patcher.image_bytes());
    ASSERT_TRUE(metadata.succeeded());
    const amdhsa::MetadataValue *retained_version = metadata.value().root().field("amdhsa.version");
    ASSERT_NE(retained_version, nullptr);
    EXPECT_EQ(retained_version->array[1].integer, version.metadata_minor);
    const FailureOr<amdhsa::CodeObjectVersion> inspected =
        amdhsa::inspect_code_object_version(patcher.image_bytes(), metadata.value().root());
    ASSERT_TRUE(inspected.succeeded());
    EXPECT_EQ(inspected.value().number, uint32_t{version.abi} + 2);
    EXPECT_EQ(inspected.value().metadata_minor, version.metadata_minor);
    const amdhsa::MetadataValue *entries = metadata.value().root().field("amdhsa.kernels");
    ASSERT_NE(entries, nullptr);
    EXPECT_EQ(entries->array.front().integer_field(".kernarg_segment_size"), 40u);
    EXPECT_TRUE(metadata.value().root().text_field_is("vendor.extra", "unchanged"));
  }
}

TEST(AmdhsaMetadata, MalformedVersionMetadataRejectsWithoutMutation) {
  const std::vector<uint8_t> original =
      test::with_resource_metadata(plain_kernel(), {{"test_kernel", 20, 16, 4}});
  const std::vector<KernelDescriptorInfo> kernels = descriptors(original);
  ASSERT_EQ(kernels.size(), 1u);
  const FailureOr<amdhsa::MetadataDocument> metadata = amdhsa::MetadataDocument::parse(original);
  ASSERT_TRUE(metadata.succeeded());
  const amdhsa::MetadataValue *version = metadata.value().root().field("amdhsa.version");
  ASSERT_NE(version, nullptr);
  ASSERT_EQ(version->array.size(), 2u);
  const size_t payload_offset = metadata.value().payload().data() - original.data();
  for (const unsigned variant : {0u, 1u, 2u, 3u, 4u}) {
    SCOPED_TRACE(variant);
    std::vector<uint8_t> image = original;
    if (variant == 0) {
      constexpr std::string_view key = "amdhsa.version";
      const auto found = std::search(image.begin(), image.end(), key.begin(), key.end());
      ASSERT_NE(found, image.end());
      *(found + key.size() - 1) = 'X';
    } else if (variant == 1) {
      image[payload_offset + version->offset] = 0x91; // Incomplete version array.
    } else if (variant == 2) {
      image[payload_offset + version->array[0].offset] = 0xc3; // Boolean major.
    } else if (variant == 3) {
      image[payload_offset + version->array[1].offset] = 0xc3; // Boolean minor.
    } else {
      image[payload_offset + version->array[0].offset] = 2; // Unknown metadata major.
    }
    const std::vector<uint8_t> before = image;
    amdhsa::kernel_descriptor_t descriptor = kernels.front().descriptor;
    descriptor.kernarg_size = 40;
    std::string error;
    EXPECT_TRUE(amdhsa::update_resource_metadata(image, kernels.front(), descriptor, 40, 8, &error)
                    .failed());
    EXPECT_FALSE(error.empty());
    EXPECT_EQ(image, before);
  }
}

TEST(AmdhsaMetadata, VersionInspectionRequiresABoundedAmdhsaHeader) {
  const std::vector<uint8_t> original =
      test::with_resource_metadata(plain_kernel(), {{"test_kernel", 20, 16, 4}});
  const FailureOr<amdhsa::MetadataDocument> metadata = amdhsa::MetadataDocument::parse(original);
  ASSERT_TRUE(metadata.succeeded());
  const amdhsa::MetadataValue &root = metadata.value().root();
  for (const size_t length : {size_t{0}, sizeof(Elf64_Ehdr) - 1}) {
    std::string error;
    EXPECT_TRUE(amdhsa::inspect_code_object_version(std::span(original).first(length), root, &error)
                    .failed());
    EXPECT_NE(error.find("truncated"), std::string::npos);
  }
  for (const unsigned variant : {0u, 1u, 2u, 3u, 4u}) {
    SCOPED_TRACE(variant);
    std::vector<uint8_t> image = original;
    Elf64_Ehdr header{};
    std::memcpy(&header, image.data(), sizeof(header));
    if (variant == 0)
      header.e_ident[0] = 0;
    else if (variant == 1)
      header.e_ident[EI_CLASS] = ELFCLASS32;
    else if (variant == 2)
      header.e_ident[EI_DATA] = 2;
    else if (variant == 3)
      header.e_ident[EI_OSABI] = ELFOSABI_NONE;
    else
      header.e_machine = EM_X86_64;
    std::memcpy(image.data(), &header, sizeof(header));
    std::string error;
    EXPECT_TRUE(amdhsa::inspect_code_object_version(image, root, &error).failed());
    EXPECT_NE(error.find("invalid"), std::string::npos);
  }
}

TEST(AmdhsaMetadata, V6ResourceUpdatesPreserveOpaqueClusterDimensions) {
  std::vector<uint8_t> payload = test::resource_metadata_payload({{"test_kernel", 20, 16, 4}});
  const std::vector<uint8_t> original = test::with_metadata_note(plain_kernel(), payload);
  const FailureOr<amdhsa::MetadataDocument> original_metadata =
      amdhsa::MetadataDocument::parse(original);
  ASSERT_TRUE(original_metadata.succeeded());
  const amdhsa::MetadataValue *entries = original_metadata.value().root().field("amdhsa.kernels");
  ASSERT_NE(entries, nullptr);
  ASSERT_EQ(entries->array.size(), 1u);
  payload[entries->array.front().offset] = 0x87;
  constexpr std::string_view next_key = "vendor.extra";
  const auto next = std::search(payload.begin(), payload.end(), next_key.begin(), next_key.end());
  ASSERT_NE(next, payload.end());
  std::vector<uint8_t> cluster;
  test::append_metadata_text(cluster, ".cluster_dims");
  cluster.insert(cluster.end(), {0x93, 2, 3, 4});
  payload.insert(next - 1, cluster.begin(), cluster.end());
  std::vector<uint8_t> image = test::with_metadata_note(plain_kernel(), payload);
  image[EI_ABIVERSION] = ELFABIVERSION_AMDGPU_HSA_V6;
  const std::vector<KernelDescriptorInfo> kernels = descriptors(image);
  ASSERT_EQ(kernels.size(), 1u);
  const AmdGpuCodeObject object(image.data(), image.size());
  CodeObjectPatcher patcher(object);
  amdhsa::kernel_descriptor_t descriptor = kernels.front().descriptor;
  descriptor.kernarg_size = 40;
  std::string error;
  ASSERT_TRUE(patcher.patch_kernel_resources(kernels.front(), descriptor, 40, 8, &error)) << error;
  const FailureOr<amdhsa::MetadataDocument> metadata =
      amdhsa::MetadataDocument::parse(patcher.image_bytes());
  ASSERT_TRUE(metadata.succeeded());
  const amdhsa::MetadataValue *updated = metadata.value().root().field("amdhsa.kernels");
  ASSERT_NE(updated, nullptr);
  const amdhsa::MetadataValue *dimensions = updated->array.front().field(".cluster_dims");
  ASSERT_NE(dimensions, nullptr);
  ASSERT_EQ(dimensions->kind, amdhsa::MetadataValue::Kind::Array);
  ASSERT_EQ(dimensions->array.size(), 3u);
  EXPECT_EQ(dimensions->array[0].integer, 2u);
  EXPECT_EQ(dimensions->array[1].integer, 3u);
  EXPECT_EQ(dimensions->array[2].integer, 4u);
  EXPECT_EQ(updated->array.front().integer_field(".kernarg_segment_size"), 40u);
  EXPECT_TRUE(metadata.value().root().text_field_is("vendor.extra", "unchanged"));
}

TEST(AmdhsaMetadata, ResolvesUnspecifiedKernargSizeWithoutChangingTheDescriptor) {
  for (const uint8_t abi : {ELFABIVERSION_AMDGPU_HSA_V5, ELFABIVERSION_AMDGPU_HSA_V6}) {
    SCOPED_TRACE(abi);
    for (const uint32_t declared : {0u, 20u, 12u}) {
      SCOPED_TRACE(declared);
      std::vector<uint8_t> image =
          test::with_resource_metadata(plain_kernel(), {{"test_kernel", 20, 16, 4}});
      image[EI_ABIVERSION] = abi;
      std::vector<KernelDescriptorInfo> kernels = descriptors(image);
      ASSERT_EQ(kernels.size(), 1u);
      amdhsa::kernel_descriptor_t descriptor = kernels.front().descriptor;
      descriptor.kernarg_size = declared;
      std::memcpy(image.data() + kernels.front().descriptor_file_offset, &descriptor,
                  sizeof(descriptor));
      kernels = descriptors(image);
      const std::vector<uint8_t> original = image;
      std::string error;
      const FailureOr<uint32_t> size =
          amdhsa::resolve_kernel_kernarg_size(image, kernels.front(), &error);
      if (declared == 12) {
        EXPECT_TRUE(size.failed());
        EXPECT_NE(error.find("disagrees"), std::string::npos);
      } else {
        ASSERT_TRUE(size.succeeded()) << error;
        EXPECT_EQ(size.value(), 20u);
      }
      EXPECT_EQ(image, original);
      EXPECT_EQ(kernels.front().descriptor.kernarg_size, declared);
    }
  }
}

TEST(AmdhsaMetadata, UnspecifiedKernargsNeedCoherentUnambiguousMetadata) {
  std::vector<uint8_t> plain = plain_kernel();
  std::vector<KernelDescriptorInfo> kernels = descriptors(plain);
  ASSERT_EQ(kernels.size(), 1u);
  amdhsa::kernel_descriptor_t descriptor = kernels.front().descriptor;
  descriptor.kernarg_size = 0;
  std::memcpy(plain.data() + kernels.front().descriptor_file_offset, &descriptor,
              sizeof(descriptor));
  const std::vector<uint8_t> duplicate =
      test::with_resource_metadata(plain, {{"test_kernel", 20, 16, 4}, {"test_kernel", 20, 16, 4}});
  const std::vector<uint8_t> wrong =
      test::with_resource_metadata(plain, {{"other_kernel", 20, 16, 4}});
  std::vector<uint8_t> malformed =
      test::with_resource_metadata(plain, {{"test_kernel", 20, 16, 4}});
  malformed[EI_ABIVERSION] = ELFABIVERSION_AMDGPU_HSA_V4; // The note remains v1.2.
  for (const std::vector<uint8_t> &image : {plain, duplicate, wrong, malformed}) {
    kernels = descriptors(image);
    ASSERT_EQ(kernels.size(), 1u);
    std::string error;
    EXPECT_TRUE(amdhsa::resolve_kernel_kernarg_size(image, kernels.front(), &error).failed());
    EXPECT_FALSE(error.empty());
  }
}

TEST(AmdhsaMetadata, WrapperOnlyUpdateRetainsRegisterMetadata) {
  const std::vector<uint8_t> image =
      test::with_resource_metadata(plain_kernel(), {{"test_kernel", 20, 16, 4}});
  const std::vector<KernelDescriptorInfo> kernels = descriptors(image);
  ASSERT_EQ(kernels.size(), 1u);
  const AmdGpuCodeObject object(image.data(), image.size());
  CodeObjectPatcher patcher(object);
  amdhsa::kernel_descriptor_t descriptor = kernels.front().descriptor;
  descriptor.kernarg_size = 40;
  std::string error;
  ASSERT_TRUE(patcher.patch_kernel_resources(kernels.front(), descriptor, std::nullopt,
                                             std::nullopt, &error))
      << error;
  const FailureOr<amdhsa::MetadataDocument> metadata =
      amdhsa::MetadataDocument::parse(patcher.image_bytes(), &error);
  ASSERT_TRUE(metadata.succeeded()) << error;
  const amdhsa::MetadataValue *entries = metadata.value().root().field("amdhsa.kernels");
  ASSERT_NE(entries, nullptr);
  ASSERT_EQ(entries->array.size(), 1u);
  EXPECT_EQ(entries->array[0].integer_field(".kernarg_segment_size"), 40u);
  EXPECT_EQ(entries->array[0].integer_field(".sgpr_count"), 16u);
  EXPECT_EQ(entries->array[0].integer_field(".vgpr_count"), 4u);
}

TEST(AmdhsaMetadata, UnspecifiedDescriptorKeepsMetadataExtentDuringResourceUpdates) {
  for (const uint8_t abi : {ELFABIVERSION_AMDGPU_HSA_V5, ELFABIVERSION_AMDGPU_HSA_V6}) {
    SCOPED_TRACE(abi);
    std::vector<uint8_t> image =
        test::with_resource_metadata_padding(plain_kernel(), {{"test_kernel", 20, 16, 4}}, 1);
    image[EI_ABIVERSION] = abi;
    std::vector<KernelDescriptorInfo> kernels = descriptors(image);
    ASSERT_EQ(kernels.size(), 1u);
    amdhsa::kernel_descriptor_t descriptor = kernels.front().descriptor;
    descriptor.kernarg_size = 0;
    std::memcpy(image.data() + kernels.front().descriptor_file_offset, &descriptor,
                sizeof(descriptor));
    kernels = descriptors(image);
    const std::vector<uint8_t> original = image;
    const AmdGpuCodeObject object(image.data(), image.size());
    CodeObjectPatcher patcher(object);
    std::string error;
    ASSERT_TRUE(patcher.patch_kernel_resources(kernels.front(), descriptor, 128, 8, &error))
        << error;
    const FailureOr<amdhsa::MetadataDocument> metadata =
        amdhsa::MetadataDocument::parse(patcher.image_bytes());
    ASSERT_TRUE(metadata.succeeded());
    const amdhsa::MetadataValue *entries = metadata.value().root().field("amdhsa.kernels");
    ASSERT_NE(entries, nullptr);
    ASSERT_EQ(entries->array.size(), 1u);
    EXPECT_EQ(entries->array.front().integer_field(".kernarg_segment_size"), 20u);
    EXPECT_EQ(entries->array.front().integer_field(".sgpr_count"), 128u);
    EXPECT_EQ(entries->array.front().integer_field(".vgpr_count"), 8u);
    const std::vector<uint8_t> updated = patcher.emit();
    const std::vector<KernelDescriptorInfo> changed = descriptors(updated);
    ASSERT_EQ(changed.size(), 1u);
    EXPECT_EQ(changed.front().descriptor.kernarg_size, 0u);
    const FailureOr<uint32_t> effective =
        amdhsa::resolve_kernel_kernarg_size(updated, changed.front(), &error);
    ASSERT_TRUE(effective.succeeded()) << error;
    EXPECT_EQ(effective.value(), 20u);
    EXPECT_EQ(image, original);
  }
}

TEST(AmdhsaMetadata, NonzeroSourceKernargMismatchRejectsBeforeAnyResourceWrites) {
  const std::vector<uint8_t> image =
      test::with_resource_metadata(plain_kernel(), {{"test_kernel", 12, 16, 4}});
  const std::vector<KernelDescriptorInfo> kernels = descriptors(image);
  ASSERT_EQ(kernels.size(), 1u);
  ASSERT_EQ(kernels.front().descriptor.kernarg_size, 20u);
  const AmdGpuCodeObject object(image.data(), image.size());
  CodeObjectPatcher patcher(object);
  amdhsa::kernel_descriptor_t descriptor = kernels.front().descriptor;
  descriptor.kernarg_size = 40;
  std::string error;
  EXPECT_FALSE(patcher.patch_kernel_resources(kernels.front(), descriptor, 40, 8, &error));
  EXPECT_NE(error.find("disagrees"), std::string::npos);
  EXPECT_TRUE(std::ranges::equal(patcher.image_bytes(), image));
}

TEST(AmdhsaMetadata, ScratchGrowthUpdatesTheDescriptorAndNoteTogether) {
  const std::vector<uint8_t> image =
      test::with_resource_metadata(test::make_gfx950_kernel_elf({0xbf800000u, 0xbf810000u}, 4096),
                                   {{"test_kernel", 0, 16, 4, 4096}});
  const std::vector<KernelDescriptorInfo> kernels = descriptors(image);
  ASSERT_EQ(kernels.size(), 1u);
  const AmdGpuCodeObject object(image.data(), image.size());
  CodeObjectPatcher patcher(object);
  amdhsa::kernel_descriptor_t descriptor = kernels.front().descriptor;
  descriptor.kernarg_size = 24;
  descriptor.private_segment_fixed_size = 8192;
  std::string error;
  ASSERT_TRUE(patcher.patch_kernel_resources(kernels.front(), descriptor, std::nullopt,
                                             std::nullopt, &error))
      << error;
  const FailureOr<amdhsa::MetadataDocument> metadata =
      amdhsa::MetadataDocument::parse(patcher.image_bytes(), &error);
  ASSERT_TRUE(metadata.succeeded()) << error;
  const amdhsa::MetadataValue *entries = metadata.value().root().field("amdhsa.kernels");
  ASSERT_NE(entries, nullptr);
  ASSERT_EQ(entries->array.size(), 1u);
  EXPECT_EQ(entries->array.front().integer_field(".private_segment_fixed_size"), 8192u);
  EXPECT_EQ(entries->array.front().integer_field(".kernarg_segment_size"), 24u);
  const std::vector<KernelDescriptorInfo> updated = descriptors(patcher.emit());
  ASSERT_EQ(updated.size(), 1u);
  EXPECT_EQ(updated.front().descriptor.private_segment_fixed_size, 8192u);
}

TEST(AmdhsaMetadata, ScratchWidthFailureLeavesBothRepresentationsUnchanged) {
  const std::vector<uint8_t> image = test::with_resource_metadata_padding(
      test::make_gfx950_kernel_elf({0xbf800000u, 0xbf810000u}, 127),
      {{"test_kernel", 0, 16, 4, 127}}, 0);
  const std::vector<KernelDescriptorInfo> kernels = descriptors(image);
  ASSERT_EQ(kernels.size(), 1u);
  const AmdGpuCodeObject object(image.data(), image.size());
  CodeObjectPatcher patcher(object);
  amdhsa::kernel_descriptor_t descriptor = kernels.front().descriptor;
  descriptor.kernarg_size = 24;
  descriptor.private_segment_fixed_size = 128;
  std::string error;
  EXPECT_FALSE(patcher.patch_kernel_resources(kernels.front(), descriptor, std::nullopt,
                                              std::nullopt, &error));
  EXPECT_NE(error.find("wider"), std::string::npos);
  EXPECT_TRUE(std::ranges::equal(patcher.image_bytes(), image));
}

TEST(AmdhsaMetadata, WiderIntegerWithoutPaddingRejectsBeforeNoteOrDescriptorChanges) {
  const std::vector<uint8_t> image =
      test::with_resource_metadata_padding(plain_kernel(), {{"test_kernel", 20, 16, 4}}, 0);
  const std::vector<KernelDescriptorInfo> kernels = descriptors(image);
  ASSERT_EQ(kernels.size(), 1u);
  const AmdGpuCodeObject object(image.data(), image.size());
  CodeObjectPatcher patcher(object);
  amdhsa::kernel_descriptor_t descriptor = kernels.front().descriptor;
  descriptor.kernarg_size = 40;
  std::string error;
  EXPECT_FALSE(patcher.patch_kernel_resources(kernels.front(), descriptor, 128, 8, &error));
  EXPECT_NE(error.find("wider"), std::string::npos);
  EXPECT_TRUE(std::ranges::equal(patcher.image_bytes(), image));
}

TEST(AmdhsaMetadata, IntegerGrowthUsesOnlyExistingNotePaddingAndRetainsOtherEntries) {
  for (const uint32_t padding : {0u, 1u, 2u, 3u}) {
    for (const uint32_t number : {128u, 256u, 65536u}) {
      SCOPED_TRACE(padding);
      SCOPED_TRACE(number);
      const uint32_t growth = number == 128 ? 1 : number == 256 ? 2 : 4;
      std::vector<uint8_t> image = test::with_resource_metadata_padding(
          test::make_gfx950_two_kernel_elf({0xbf800000u, 0xbf810000u}, 4096),
          {{"test_kernel0", 20, 16, 4}, {"test_kernel1", 20, 16, 4}}, padding);
      const std::vector<KernelDescriptorInfo> kernels = descriptors(image);
      ASSERT_EQ(kernels.size(), 2u);
      const FailureOr<amdhsa::MetadataDocument> original_metadata =
          amdhsa::MetadataDocument::parse(image);
      ASSERT_TRUE(original_metadata.succeeded());
      const size_t payload_offset = original_metadata.value().payload().data() - image.data();
      const size_t payload_end = payload_offset + original_metadata.value().payload().size();
      std::fill(image.begin() + payload_end, image.begin() + payload_end + padding, uint8_t{0xa5});
      const amdhsa::MetadataValue &original_entry =
          original_metadata.value().root().field("amdhsa.kernels")->array.front();
      const amdhsa::MetadataValue &field = *original_entry.field(".kernarg_segment_size");
      ASSERT_EQ(field.integer_bytes, 0u);
      const AmdGpuCodeObject object(image.data(), image.size());
      CodeObjectPatcher patcher(object);
      amdhsa::kernel_descriptor_t descriptor = kernels.front().descriptor;
      descriptor.kernarg_size = number;
      std::string error;
      const bool changed = patcher.patch_kernel_resources(kernels.front(), descriptor, std::nullopt,
                                                          std::nullopt, &error);
      ASSERT_EQ(changed, growth <= padding) << error;
      if (!changed) {
        EXPECT_NE(error.find("note padding permits"), std::string::npos);
        EXPECT_TRUE(std::ranges::equal(patcher.image_bytes(), image));
        continue;
      }
      EXPECT_EQ(patcher.image_bytes().size(), image.size());
      const FailureOr<amdhsa::MetadataDocument> metadata =
          amdhsa::MetadataDocument::parse(patcher.image_bytes());
      ASSERT_TRUE(metadata.succeeded());
      const amdhsa::MetadataValue &entries = *metadata.value().root().field("amdhsa.kernels");
      EXPECT_EQ(entries.array.front().integer_field(".kernarg_segment_size"), number);
      EXPECT_EQ(entries.array[1].integer_field(".kernarg_segment_size"), 20u);
      EXPECT_EQ(entries.array[1].integer_field(".sgpr_count"), 16u);
      EXPECT_EQ(entries.array[1].integer_field(".vgpr_count"), 4u);
      EXPECT_TRUE(metadata.value().root().text_field_is("vendor.extra", "unchanged"));
      const std::span<const uint8_t> before = original_metadata.value().payload();
      const std::span<const uint8_t> after = metadata.value().payload();
      EXPECT_EQ(after.size(), before.size() + growth);
      EXPECT_TRUE(std::ranges::equal(
          std::span(image).subspan(payload_end + growth, padding - growth),
          patcher.image_bytes().subspan(payload_end + growth, padding - growth)));
      EXPECT_TRUE(std::ranges::equal(before.first(field.offset), after.first(field.offset)));
      EXPECT_TRUE(std::ranges::equal(before.subspan(field.offset + 1),
                                     after.subspan(field.offset + 1 + growth)));
      // ELF tables, other sections and descriptor addresses never move.
      Elf64_Ehdr header = {};
      std::memcpy(&header, image.data(), sizeof(header));
      EXPECT_EQ(std::memcmp(image.data(), patcher.image_bytes().data(), sizeof(header)), 0);
      EXPECT_EQ(std::memcmp(image.data() + header.e_shoff,
                            patcher.image_bytes().data() + header.e_shoff,
                            header.e_shnum * header.e_shentsize),
                0);
    }
  }
}

TEST(AmdhsaMetadata, DescriptorOverlappingNoteFramingRejectsWithoutMutation) {
  std::vector<uint8_t> image =
      test::with_resource_metadata_padding(plain_kernel(), {{"test_kernel", 20, 16, 4}}, 1);
  const std::vector<uint8_t> original = image;
  const std::vector<KernelDescriptorInfo> kernels = descriptors(image);
  ASSERT_EQ(kernels.size(), 1u);
  const FailureOr<amdhsa::MetadataDocument> document = amdhsa::MetadataDocument::parse(image);
  ASSERT_TRUE(document.succeeded());
  const size_t payload = document.value().payload().data() - image.data();
  ASSERT_GE(payload, sizeof(amdhsa::kernel_descriptor_t));
  KernelDescriptorInfo forged = kernels.front();
  // End at the payload start: payload-only overlap checks miss the note size word.
  forged.descriptor_file_offset = payload - sizeof(amdhsa::kernel_descriptor_t);
  amdhsa::kernel_descriptor_t descriptor = forged.descriptor;
  descriptor.kernarg_size = 128;
  std::string error;
  EXPECT_TRUE(amdhsa::update_resource_metadata(image, forged, descriptor, std::nullopt,
                                               std::nullopt, &error)
                  .failed());
  EXPECT_NE(error.find("framing or padding overlaps"), std::string::npos) << error;
  EXPECT_EQ(image, original);
}

TEST(AmdhsaMetadata, MissingResourceFieldRejectsBeforeAnyWrites) {
  std::vector<uint8_t> image =
      test::with_resource_metadata(plain_kernel(), {{"test_kernel", 20, 16, 4}});
  constexpr std::string_view key = ".sgpr_count";
  const std::vector<uint8_t>::iterator field =
      std::search(image.begin(), image.end(), key.begin(), key.end());
  ASSERT_NE(field, image.end());
  *(field + key.size() - 1) = 'X';
  const std::vector<KernelDescriptorInfo> kernels = descriptors(image);
  ASSERT_EQ(kernels.size(), 1u);
  const AmdGpuCodeObject object(image.data(), image.size());
  CodeObjectPatcher patcher(object);
  amdhsa::kernel_descriptor_t descriptor = kernels.front().descriptor;
  descriptor.kernarg_size = 40;
  std::string error;
  EXPECT_FALSE(patcher.patch_kernel_resources(kernels.front(), descriptor, 40, 8, &error));
  EXPECT_NE(error.find("resource field"), std::string::npos);
  EXPECT_TRUE(std::ranges::equal(patcher.image_bytes(), image));
}

TEST(AmdhsaMetadata, MissingOrAmbiguousKernelMetadataRejectsWithoutMutation) {
  const std::vector<uint8_t> plain = plain_kernel();
  const std::vector<uint8_t> wrong =
      test::with_resource_metadata(plain, {{"other_kernel", 20, 16, 4}});
  const std::vector<uint8_t> duplicate =
      test::with_resource_metadata(plain, {{"test_kernel", 20, 16, 4}, {"test_kernel", 20, 16, 4}});
  for (const std::vector<uint8_t> &image : {plain, wrong, duplicate}) {
    const std::vector<KernelDescriptorInfo> kernels = descriptors(image);
    ASSERT_EQ(kernels.size(), 1u);
    const AmdGpuCodeObject object(image.data(), image.size());
    CodeObjectPatcher patcher(object);
    amdhsa::kernel_descriptor_t descriptor = kernels.front().descriptor;
    descriptor.kernarg_size = 40;
    std::string error;
    EXPECT_FALSE(patcher.patch_kernel_resources(kernels.front(), descriptor, 40, 8, &error));
    EXPECT_FALSE(error.empty());
    EXPECT_TRUE(std::ranges::equal(patcher.image_bytes(), image));
  }
}

TEST(AmdhsaMetadata, DescriptorOverlapRejectsWithoutMutation) {
  const std::vector<uint8_t> image =
      test::with_resource_metadata(plain_kernel(), {{"test_kernel", 20, 16, 4}});
  const std::vector<KernelDescriptorInfo> kernels = descriptors(image);
  ASSERT_EQ(kernels.size(), 1u);
  const FailureOr<amdhsa::MetadataDocument> metadata = amdhsa::MetadataDocument::parse(image);
  ASSERT_TRUE(metadata.succeeded());
  KernelDescriptorInfo overlapping = kernels.front();
  overlapping.descriptor_file_offset = metadata.value().payload().data() - image.data();
  const AmdGpuCodeObject object(image.data(), image.size());
  CodeObjectPatcher patcher(object);
  std::string error;
  EXPECT_FALSE(
      patcher.patch_kernel_resources(overlapping, kernels.front().descriptor, 40, 8, &error));
  EXPECT_NE(error.find("overlaps"), std::string::npos);
  EXPECT_TRUE(std::ranges::equal(patcher.image_bytes(), image));
}

TEST(AmdhsaMetadata, DuplicateKeysAndTrailingPayloadAreRejected) {
  const std::vector<uint8_t> plain = plain_kernel();
  std::vector<uint8_t> duplicate = test::resource_metadata_payload({{"test_kernel", 20, 16, 4}});
  duplicate.front() = 0x84;
  test::append_metadata_text(duplicate, "amdhsa.version");
  duplicate.insert(duplicate.end(), {0x92, 1, 2});
  std::vector<uint8_t> trailing = test::resource_metadata_payload({{"test_kernel", 20, 16, 4}});
  trailing.push_back(0xc0);
  for (const std::vector<uint8_t> &payload : {duplicate, trailing}) {
    const std::vector<uint8_t> image = test::with_metadata_note(plain, payload);
    EXPECT_TRUE(amdhsa::MetadataDocument::parse(image).failed());
  }
}

TEST(AmdhsaMetadata, VisitsLargeKernelArrayWithRootFieldsAfterTheArray) {
  // 8192 records of 37 nodes exceed both the document default and 262144 nodes.
  constexpr size_t count = 8192;
  std::vector<uint8_t> payload = {0x83};
  test::append_metadata_text(payload, "amdhsa.kernels");
  payload.insert(payload.end(),
                 {0xdc, static_cast<uint8_t>(count >> 8), static_cast<uint8_t>(count)});
  for (size_t index = 0; index < count; ++index) {
    payload.push_back(0x82);
    test::append_metadata_text(payload, ".name");
    test::append_metadata_text(payload, std::to_string(index));
    test::append_metadata_text(payload, ".args");
    payload.insert(payload.end(), {0xdc, 0, 32});
    payload.insert(payload.end(), 32, 0x80);
  }
  test::append_metadata_text(payload, "amdhsa.version");
  payload.insert(payload.end(), {0x92, 1, 2});
  test::append_metadata_text(payload, "amdhsa.target");
  test::append_metadata_text(payload, "amdgcn-amd-amdhsa--gfx950");
  const std::vector<uint8_t> image = test::with_metadata_note(plain_kernel(), payload);
  ASSERT_FALSE(image.empty());
  EXPECT_TRUE(amdhsa::MetadataDocument::parse(image).failed());

  size_t visited = 0;
  const auto visit = [&](const amdhsa::MetadataValue &root, const amdhsa::MetadataValue &entry) {
    EXPECT_EQ(root.field("amdhsa.kernels"), nullptr);
    EXPECT_TRUE(root.text_field_is("amdhsa.target", "amdgcn-amd-amdhsa--gfx950"));
    EXPECT_TRUE(amdhsa::inspect_code_object_version(image, root).succeeded());
    EXPECT_TRUE(entry.text_field_is(".name", std::to_string(visited)));
    const amdhsa::MetadataValue *arguments = entry.field(".args");
    EXPECT_TRUE(arguments != nullptr && arguments->array.size() == 32);
    ++visited;
    return Result::success();
  };
  std::string error;
  EXPECT_TRUE(amdhsa::visit_kernel_metadata(image, count, visit, &error).succeeded()) << error;
  EXPECT_EQ(visited, count);
}

TEST(AmdhsaMetadata, KernelVisitorChecksLargeVendorFieldsWithoutRetainingThem) {
  std::vector<uint8_t> payload = test::resource_metadata_payload({{"test_kernel", 20, 16, 4}});
  payload.front() = 0x84;
  test::append_metadata_text(payload, "vendor.padding");
  payload.push_back(0x95);
  for (unsigned chunk = 0; chunk < 5; ++chunk) {
    payload.insert(payload.end(), {0xdc, 0xea, 0x60});
    payload.insert(payload.end(), 60000, 0xc0);
  }
  size_t visited = 0;
  const auto visit = [&](const amdhsa::MetadataValue &root, const amdhsa::MetadataValue &) {
    EXPECT_EQ(root.field("vendor.extra"), nullptr);
    EXPECT_EQ(root.field("vendor.padding"), nullptr);
    ++visited;
    return Result::success();
  };
  std::vector<uint8_t> image = test::with_metadata_note(plain_kernel(), payload);
  EXPECT_TRUE(amdhsa::visit_kernel_metadata(image, 1, visit).succeeded());
  EXPECT_EQ(visited, 1u);
  // A map nested in a discarded field must still have unique string keys.
  payload.pop_back();
  payload.insert(payload.end(), {0x82, 0xa1, 'x', 1, 0xa1, 'x', 2});
  image = test::with_metadata_note(plain_kernel(), payload);
  EXPECT_TRUE(amdhsa::visit_kernel_metadata(image, 1, visit).failed());
  EXPECT_EQ(visited, 1u);
}

TEST(AmdhsaMetadata, KernelVisitorRejectsCountMismatchAndStopsOnCallbackFailure) {
  const std::vector<uint8_t> image =
      test::with_resource_metadata(plain_kernel(), {{"first", 20, 16, 4}, {"second", 20, 16, 4}});
  size_t visited = 0;
  const auto stop = [&](const amdhsa::MetadataValue &, const amdhsa::MetadataValue &entry) {
    EXPECT_TRUE(entry.text_field_is(".name", "first"));
    ++visited;
    return Result::failure();
  };
  EXPECT_TRUE(amdhsa::visit_kernel_metadata(image, 1, stop).failed());
  EXPECT_TRUE(amdhsa::visit_kernel_metadata(image, 3, stop).failed());
  EXPECT_EQ(visited, 0u);
  EXPECT_TRUE(amdhsa::visit_kernel_metadata(image, 2, stop).failed());
  EXPECT_EQ(visited, 1u);
}

TEST(AmdhsaMetadata, KernelVisitorRejectsMalformedAndOversizedRecords) {
  std::vector<uint8_t> base = {0x81};
  test::append_metadata_text(base, "amdhsa.kernels");
  base.insert(base.end(), {0x91, 0x82});
  test::append_metadata_text(base, ".name");
  test::append_metadata_text(base, "test_kernel");
  test::append_metadata_text(base, "vendor.extra");
  const auto visit = [](const amdhsa::MetadataValue &, const amdhsa::MetadataValue &) {
    return Result::success();
  };
  const auto accepted = [&](const std::vector<uint8_t> &payload) {
    const std::vector<uint8_t> image = test::with_metadata_note(plain_kernel(), payload);
    return amdhsa::visit_kernel_metadata(image, 1, visit).succeeded();
  };
  EXPECT_FALSE(accepted(base));
  std::vector<uint8_t> duplicate = base;
  duplicate.insert(duplicate.end(), {0x82, 0xa1, 'x', 1, 0xa1, 'x', 2});
  EXPECT_FALSE(accepted(duplicate));
  std::vector<uint8_t> repeated = base;
  repeated.front() = 0x82;
  repeated.push_back(0xc0);
  repeated.insert(repeated.end(), base.begin() + 1, base.end());
  repeated.push_back(0xc0);
  EXPECT_FALSE(accepted(repeated));
  std::vector<uint8_t> trailing = base;
  trailing.insert(trailing.end(), {0xc0, 0xc0});
  EXPECT_FALSE(accepted(trailing));
  for (const unsigned depth : {29u, 30u}) {
    std::vector<uint8_t> payload = base;
    payload.insert(payload.end(), depth, 0x91);
    payload.push_back(0xc0);
    EXPECT_EQ(accepted(payload), depth == 29);
  }
  for (const size_t nodes : {65536u, 65537u}) {
    const size_t elements = nodes - 5;
    std::vector<uint8_t> payload = base;
    payload.insert(payload.end(),
                   {0xdc, static_cast<uint8_t>(elements >> 8), static_cast<uint8_t>(elements)});
    payload.insert(payload.end(), elements, 0xc0);
    EXPECT_EQ(accepted(payload), nodes == 65536);
  }
}

TEST(AmdhsaMetadata, RecursiveValuesHaveABoundedDepth) {
  for (const unsigned depth : {31u, 32u}) {
    std::vector<uint8_t> payload{0x81};
    test::append_metadata_text(payload, "nested");
    payload.insert(payload.end(), depth, 0x91);
    payload.push_back(0xc0);
    const std::vector<uint8_t> image = test::with_metadata_note(plain_kernel(), payload);
    EXPECT_EQ(amdhsa::MetadataDocument::parse(image).succeeded(), depth == 31);
    EXPECT_EQ(amdhsa::MetadataDocument::parse(image, nullptr, 262144).succeeded(), depth == 31);
  }
}

TEST(AmdhsaMetadata, ExplicitNodeBudgetDoesNotChangeTheDefaultLimit) {
  for (const uint32_t nodes : {65536u, 65537u}) {
    SCOPED_TRACE(nodes);
    const uint32_t elements = nodes - 3;
    std::vector<uint8_t> payload{0x81};
    test::append_metadata_text(payload, "padding");
    payload.insert(payload.end(),
                   {0xdc, static_cast<uint8_t>(elements >> 8), static_cast<uint8_t>(elements)});
    payload.insert(payload.end(), elements, 0xc0);
    const std::vector<uint8_t> image = test::with_metadata_note(plain_kernel(), payload);
    EXPECT_EQ(amdhsa::MetadataDocument::parse(image).succeeded(), nodes == 65536);
    const FailureOr<amdhsa::MetadataDocument> document =
        amdhsa::MetadataDocument::parse(image, nullptr, 262144);
    ASSERT_TRUE(document.succeeded());
    EXPECT_EQ(document.value().node_count(), nodes);
    EXPECT_TRUE(amdhsa::MetadataDocument::parse(image, nullptr, nodes - 1).failed());
  }
}

TEST(AmdhsaMetadata, MovedDocumentsKeepTheExactBorrowedImageIdentity) {
  const std::vector<uint8_t> image =
      test::with_resource_metadata(plain_kernel(), {{"test_kernel", 20, 16, 4}});
  FailureOr<amdhsa::MetadataDocument> parsed = amdhsa::MetadataDocument::parse(image);
  ASSERT_TRUE(parsed.succeeded());
  const size_t nodes = parsed.value().node_count();
  amdhsa::MetadataDocument moved = std::move(parsed.value());
  EXPECT_TRUE(moved.matches_image(image));
  EXPECT_EQ(moved.node_count(), nodes);
  const std::vector<uint8_t> copy = image;
  EXPECT_FALSE(moved.matches_image(copy));
  EXPECT_FALSE(moved.matches_image(std::span<const uint8_t>(image).first(image.size() - 1)));
  const amdhsa::MetadataValue *kernels = moved.root().field("amdhsa.kernels");
  ASSERT_NE(kernels, nullptr);
  ASSERT_EQ(kernels->array.size(), 1u);
  EXPECT_TRUE(kernels->array.front().text_field_is(".name", "test_kernel"));
}

} // namespace
} // namespace rocjitsu
