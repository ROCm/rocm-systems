// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#pragma once

#include "rocjitsu/code/kernel_descriptor_scan.h"
#include "rocjitsu/result.h"

#include <cstddef>
#include <cstdint>
#include <functional>
#include <map>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace rocjitsu::amdhsa {

/// @brief Code-object version and its AMDHSA metadata minor version.
struct CodeObjectVersion {
  uint32_t number;
  uint32_t metadata_minor;
};

/// @brief Decode the ELF ABI byte for descriptor-based AMDHSA V3 through V6.
[[nodiscard]] std::optional<CodeObjectVersion> code_object_version(uint8_t elf_abi);
inline constexpr size_t kDefaultMetadataNodeLimit = 65536;

/// @brief One bounded MessagePack value from an AMDHSA metadata note.
/// @details Strings borrow the input image. Offsets retain the existing integer
/// encoding so resource edits can be validated before any bytes are changed.
class MetadataValue {
public:
  enum class Kind { Integer, String, Array, Map, Boolean, Nil };
  Kind kind = Kind::Nil;
  uint64_t integer = 0;
  std::string_view string;
  std::vector<MetadataValue> array;
  std::map<std::string_view, MetadataValue> map;
  size_t offset = 0;
  unsigned integer_bytes = 0;

  [[nodiscard]] const MetadataValue *field(std::string_view name) const;
  [[nodiscard]] std::optional<uint32_t> integer_field(std::string_view name) const;
  [[nodiscard]] bool text_field_is(std::string_view name, std::string_view expected) const;
};

/// @brief Check a bounded AMDHSA ELF header and its metadata version together.
/// @details Target, resources, arguments, and instrumentation admission remain
/// consumer policies. Unknown versions and inconsistent metadata are rejected.
[[nodiscard]] FailureOr<CodeObjectVersion>
inspect_code_object_version(std::span<const uint8_t> image, const MetadataValue &root,
                            std::string *error = nullptr);

using KernelMetadataVisitor =
    std::function<Result(const MetadataValue &root, const MetadataValue &entry)>;

/// @brief Visit a nonempty AMDHSA kernel array in order, one named map at a time.
/// @details Only amdhsa.version and amdhsa.target are retained in the root.
/// The retained root and each kernel independently use the default node
/// budget. References expire after the callback. Strings borrow the immutable
/// image. The caller checks name uniqueness and must discard
/// partial results if parsing or a callback fails.
[[nodiscard]] Result visit_kernel_metadata(std::span<const uint8_t> image, size_t expected_kernels,
                                           const KernelMetadataVisitor &visitor,
                                           std::string *error = nullptr);

/// @brief Parsed AMDHSA note whose container nodes own their storage.
/// @details Payload and string views borrow the image, which must remain alive
/// and at the same address while this document is inspected. Consumers retain
/// their own target, argument, launch, and analysis admission rules.
/// Parsing defaults to 65536 nodes; an explicit node budget retains the fixed
/// depth limit of 32 and the per-container element limit of 65536.
class MetadataDocument {
public:
  [[nodiscard]] static FailureOr<MetadataDocument>
  parse(std::span<const uint8_t> image, std::string *error = nullptr,
        size_t node_limit = kDefaultMetadataNodeLimit);
  [[nodiscard]] const MetadataValue &root() const { return root_; }
  [[nodiscard]] std::span<const uint8_t> payload() const { return payload_; }
  [[nodiscard]] size_t node_count() const { return node_count_; }
  /// @brief Check the exact immutable image span borrowed by this document.
  [[nodiscard]] bool matches_image(std::span<const uint8_t> image) const {
    return image_.data() == image.data() && image_.size() == image.size();
  }

private:
  std::span<const uint8_t> image_;
  std::span<const uint8_t> payload_;
  MetadataValue root_;
  size_t node_count_ = 0;
};

/// @brief Resolve a kernel's argument extent from coherent named AMDHSA metadata.
/// @details A zero descriptor KERNARG_SIZE leaves the extent unspecified. The
/// metadata supplies that extent; a nonzero descriptor must agree with it.
/// Missing, malformed, ambiguous or version-inconsistent metadata fails closed.
[[nodiscard]] FailureOr<uint32_t> resolve_kernel_kernarg_size(std::span<const uint8_t> image,
                                                              const KernelDescriptorInfo &kernel,
                                                              std::string *error = nullptr);

/// @brief Update one kernel's numeric resources within its existing note extent.
/// @details Only the named kernel in coherent V3 through V6 metadata is edited.
/// Integer encodings may grow into existing descriptor alignment padding; no
/// ELF extent or load address moves. Missing fields, ambiguous entries,
/// descriptor overlap, or insufficient padding fail before any writes. Explicit
/// kernarg and private-segment sizes come from the new descriptor. An unspecified
/// (zero) kernarg size preserves the metadata extent. Absent register counts
/// retain their original fields.
[[nodiscard]] Result
update_resource_metadata(std::span<uint8_t> image, const KernelDescriptorInfo &kernel,
                         const kernel_descriptor_t &descriptor, std::optional<uint32_t> sgprs,
                         std::optional<uint32_t> vgprs, std::string *error = nullptr);

} // namespace rocjitsu::amdhsa
