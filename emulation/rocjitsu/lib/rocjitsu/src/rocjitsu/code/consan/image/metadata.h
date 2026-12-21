// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#pragma once

#include "rocjitsu/code/amdhsa_metadata.h"
#include "rocjitsu/code/kernel_descriptor_scan.h"
#include "rocjitsu/result.h"

#include <array>
#include <map>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace rocjitsu::consan {

struct MetadataResources {
  uint32_t code_object_abi = 0;
  // The required metadata extent; a zero descriptor size means unspecified.
  uint32_t kernarg_bytes = 0;
  uint32_t sgprs = 0;
  uint32_t vgprs = 0;
  uint32_t maximum_workgroup_size = 0;
  uint32_t kernarg_alignment = 0;
  std::array<uint32_t, 3> required_workgroup_size{};
  bool uses_dynamic_stack = false;
};

enum class MetadataPolicy { Selected, Native };

/// @brief Validate an original image one record at a time in descriptor order.
/// @details Kernel names join the independent descriptor and metadata orders.
/// Only the resulting ABI resources survive the visit.
[[nodiscard]] FailureOr<std::vector<MetadataResources>>
inspect_native_metadata(std::span<const uint8_t> image,
                        std::span<const KernelDescriptorInfo> kernels, std::string &error);

/// @brief A parsed AMDHSA note with a validated index of its kernel names.
/// @details Name views borrow the immutable image. Array indices stay valid
/// when the document is moved between inventory and verification.
class ImageMetadata {
public:
  [[nodiscard]] static FailureOr<ImageMetadata> index(amdhsa::MetadataDocument document,
                                                      size_t entry_limit);
  [[nodiscard]] const amdhsa::MetadataDocument &document() const { return document_; }
  [[nodiscard]] size_t kernel_count() const { return kernels_.size(); }
  [[nodiscard]] const amdhsa::MetadataValue *find_kernel(std::string_view name) const;

private:
  amdhsa::MetadataDocument document_;
  std::map<std::string_view, size_t> kernels_;
};

/// @brief Read structurally consistent original AMDHSA argument/resource metadata.
/// @details Instrumentation eligibility is checked by the selected-entry consumer.
[[nodiscard]] FailureOr<MetadataResources>
inspect_metadata(std::span<const uint8_t> image, const KernelDescriptorInfo &kernel,
                 std::string *error = nullptr, MetadataPolicy policy = MetadataPolicy::Selected);

/// @brief Reuse indexed metadata parsed from exactly this immutable image span.
/// @details The image must remain alive and at the same address. All indexed
/// metadata, including native siblings, uses the artifact budgets.
[[nodiscard]] FailureOr<MetadataResources>
inspect_metadata(std::span<const uint8_t> image, const KernelDescriptorInfo &kernel,
                 const ImageMetadata &metadata, std::string *error = nullptr,
                 MetadataPolicy policy = MetadataPolicy::Selected);

} // namespace rocjitsu::consan
