// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#include "rocjitsu/code/amdhsa_metadata.h"

#include "rocjitsu/code/amdgpu_elf.h"
#include "util/bit.h"

#include <algorithm>
#include <array>
#include <cstring>
#include <functional>
#include <limits>
#include <set>
#include <utility>

namespace rocjitsu::amdhsa {
namespace {

class Cursor {
public:
  Cursor(std::span<const uint8_t> bytes, size_t node_limit)
      : bytes_(bytes), node_limit_(node_limit) {}

  bool read(MetadataValue &value, unsigned depth = 0) {
    uint64_t count = 0;
    if (!read_header(value, depth, count)) {
      return false;
    }
    const bool map = value.kind == MetadataValue::Kind::Map;
    for (uint64_t index = 0; index < count; ++index) {
      MetadataValue key;
      MetadataValue child;
      if (map && (!read(key, depth + 1) || key.kind != MetadataValue::Kind::String)) {
        return false;
      }
      if (!read(child, depth + 1)) {
        return false;
      }
      if (map) {
        if (!value.map.emplace(key.string, std::move(child)).second) {
          return false;
        }
      } else {
        value.array.push_back(std::move(child));
      }
    }
    return true;
  }

  // The version and target can follow the kernel array. Scan past it without
  // building container nodes, then replay it with the same depth and offsets.
  bool seek_kernels(MetadataValue &root, size_t expected_kernels) {
    uint64_t fields = 0;
    if (!read_header(root, 0, fields) || root.kind != MetadataValue::Kind::Map) {
      return false;
    }
    std::optional<size_t> first_entry;
    std::set<std::string_view> keys;
    for (uint64_t index = 0; index < fields; ++index) {
      MetadataValue key;
      MetadataValue value;
      if (!read_key(1, keys, key)) {
        return false;
      }
      if (key.string == "amdhsa.version" || key.string == "amdhsa.target") {
        if (!read(value, 1)) {
          return false;
        }
        root.map.emplace(key.string, std::move(value));
        continue;
      }
      if (key.string != "amdhsa.kernels") {
        // Each skipped node consumes at least one byte. Unrelated vendor data
        // need not fit the budget for materialized nodes.
        Cursor extra(bytes_, bytes_.size());
        extra.offset_ = offset_;
        if (!extra.skip(1, SkipMode::Discard)) {
          return false;
        }
        offset_ = extra.offset_;
        continue;
      }

      uint64_t count = 0;
      if (!read_header(value, 1, count) || value.kind != MetadataValue::Kind::Array ||
          count != expected_kernels) {
        return false;
      }
      first_entry = offset_;
      const size_t root_nodes = nodes_;
      for (size_t entry = 0; entry < expected_kernels; ++entry) {
        nodes_ = 0;
        if (!skip(2, SkipMode::Replay)) {
          return false;
        }
      }
      nodes_ = root_nodes;
    }
    if (!first_entry || !at_end()) {
      return false;
    }
    offset_ = *first_entry;
    return true;
  }

  bool read_kernel(MetadataValue &entry) {
    nodes_ = 0;
    if (!read(entry, 2) || entry.kind != MetadataValue::Kind::Map) {
      return false;
    }
    const MetadataValue *name = entry.field(".name");
    return name != nullptr && name->kind == MetadataValue::Kind::String && !name->string.empty();
  }

  bool at_end() const { return offset_ == bytes_.size(); }
  size_t node_count() const { return nodes_; }

private:
  bool read_key(unsigned depth, std::set<std::string_view> &keys, MetadataValue &key) {
    uint64_t count = 0;
    return read_header(key, depth, count) && key.kind == MetadataValue::Kind::String &&
           keys.insert(key.string).second;
  }

  enum class SkipMode { Replay, Discard };

  // read() checks map keys on replay. For discarded subtrees, check them
  // here and release the borrowed keys when leaving each map.
  bool skip(unsigned depth, SkipMode mode) {
    MetadataValue value;
    uint64_t count = 0;
    if (!read_header(value, depth, count)) {
      return false;
    }
    if (value.kind == MetadataValue::Kind::Map) {
      if (mode == SkipMode::Discard) {
        std::set<std::string_view> keys;
        for (uint64_t index = 0; index < count; ++index) {
          MetadataValue key;
          if (!read_key(depth + 1, keys, key) || !skip(depth + 1, mode)) {
            return false;
          }
        }
        return true;
      }
      count *= 2;
    }
    for (uint64_t index = 0; index < count; ++index) {
      if (!skip(depth + 1, mode)) {
        return false;
      }
    }
    return true;
  }

  bool read_header(MetadataValue &value, unsigned depth, uint64_t &children) {
    children = 0;
    if (depth > 32 || nodes_ >= node_limit_ || offset_ >= bytes_.size()) {
      return false;
    }
    ++nodes_;
    value.offset = offset_;
    const uint8_t tag = bytes_[offset_++];
    uint64_t count = 0;
    if (tag < 128 || (tag >= 0xcc && tag <= 0xcf)) {
      value.kind = MetadataValue::Kind::Integer;
      value.integer_bytes = tag < 128 ? 0 : 1u << (tag - 0xcc);
      if (tag < 128) {
        value.integer = tag;
        return true;
      }
      return big_endian(value.integer_bytes, value.integer);
    }
    if ((tag & 0xe0) == 0xa0 || tag == 0xd9 || tag == 0xda || tag == 0xdb) {
      value.kind = MetadataValue::Kind::String;
      if ((tag & 0xe0) == 0xa0) {
        count = tag & 31;
      } else if (!big_endian(1u << (tag - 0xd9), count)) {
        return false;
      }
      if (count > bytes_.size() - offset_) {
        return false;
      }
      value.string = {reinterpret_cast<const char *>(bytes_.data() + offset_),
                      static_cast<size_t>(count)};
      offset_ += count;
      return true;
    }
    const bool map = (tag & 0xf0) == 0x80 || tag == 0xde || tag == 0xdf;
    const bool array = (tag & 0xf0) == 0x90 || tag == 0xdc || tag == 0xdd;
    if (map || array) {
      value.kind = map ? MetadataValue::Kind::Map : MetadataValue::Kind::Array;
      if ((tag & 0xe0) == 0x80) {
        count = tag & 15;
      } else if (!big_endian((tag == 0xdc || tag == 0xde) ? 2 : 4, count)) {
        return false;
      }
      if (count > 65536 || count > bytes_.size() - offset_) {
        return false;
      }
      children = count;
      return true;
    }
    if (tag == 0xc2 || tag == 0xc3) {
      value.kind = MetadataValue::Kind::Boolean;
      value.integer = tag == 0xc3;
      return true;
    }
    return tag == 0xc0;
  }

  bool big_endian(unsigned count, uint64_t &value) {
    if (count > 8 || count > bytes_.size() - offset_) {
      return false;
    }
    value = 0;
    for (unsigned index = 0; index < count; ++index) {
      value = (value << 8) | bytes_[offset_++];
    }
    return true;
  }

  std::span<const uint8_t> bytes_;
  size_t offset_ = 0;
  size_t nodes_ = 0;
  size_t node_limit_ = 0;
};

std::optional<std::span<const uint8_t>> find_metadata_note(std::span<const uint8_t> image,
                                                           size_t *size_field = nullptr,
                                                           size_t *capacity = nullptr) {
  Elf64_Ehdr header{};
  if (image.size() < sizeof(header)) {
    return std::nullopt;
  }
  std::memcpy(&header, image.data(), sizeof(header));
  if (header.e_shentsize != sizeof(Elf64_Shdr)) {
    return std::nullopt;
  }
  const std::optional<std::vector<Elf64_Shdr>> sections =
      read_elf_table<Elf64_Shdr>(image, header.e_shoff, header.e_shnum, header.e_shentsize);
  if (!sections) {
    return std::nullopt;
  }
  std::optional<std::span<const uint8_t>> result;
  for (const Elf64_Shdr &section : *sections) {
    if (section.sh_type != SHT_NOTE) {
      continue;
    }
    if (!util::is_range_in_bounds(section.sh_offset, section.sh_size, image.size())) {
      return std::nullopt;
    }
    const std::span<const uint8_t> bytes = image.subspan(section.sh_offset, section.sh_size);
    for (size_t offset = 0; offset < bytes.size();) {
      if (bytes.size() - offset < 12) {
        return std::nullopt;
      }
      std::array<uint32_t, 3> framing{};
      std::memcpy(framing.data(), bytes.data() + offset, 12);
      const uint64_t name_bytes = (uint64_t{framing[0]} + 3) & ~uint64_t{3};
      const uint64_t data_bytes = (uint64_t{framing[1]} + 3) & ~uint64_t{3};
      if (name_bytes + data_bytes > bytes.size() - offset - 12) {
        return std::nullopt;
      }
      if (framing[2] == NT_AMDGPU_METADATA) {
        if (result || framing[0] != 7 ||
            std::memcmp(bytes.data() + offset + 12, "AMDGPU", 7) != 0) {
          return std::nullopt;
        }
        result = bytes.subspan(offset + 12 + name_bytes, framing[1]);
        if (size_field != nullptr)
          *size_field = section.sh_offset + offset + sizeof(uint32_t);
        if (capacity != nullptr)
          *capacity = data_bytes;
      }
      offset += 12 + name_bytes + data_bytes;
    }
  }
  return result;
}

Result fail(std::string *error, std::string_view message) {
  if (error != nullptr) {
    *error = message;
  }
  return Result::failure();
}

const MetadataValue *find_kernel_metadata(const MetadataValue &root,
                                          const KernelDescriptorInfo &kernel, std::string *error) {
  const auto fail_entry = [error](const char *message) -> const MetadataValue * {
    if (error != nullptr)
      *error = message;
    return nullptr;
  };
  const MetadataValue *kernels = root.field("amdhsa.kernels");
  if (kernels == nullptr || kernels->kind != MetadataValue::Kind::Array)
    return fail_entry("missing AMDHSA kernel metadata");
  const MetadataValue *entry = nullptr;
  for (const MetadataValue &candidate : kernels->array) {
    if (candidate.kind != MetadataValue::Kind::Map)
      return fail_entry("invalid AMDHSA kernel metadata entry");
    if (!candidate.text_field_is(".name", kernel.kernel_name))
      continue;
    if (entry != nullptr || !candidate.text_field_is(".symbol", kernel.kernel_name + ".kd"))
      return fail_entry("ambiguous AMDHSA kernel metadata");
    entry = &candidate;
  }
  if (entry == nullptr)
    return fail_entry("missing AMDHSA metadata for the selected kernel");
  return entry;
}

FailureOr<uint32_t> read_original_kernarg_size(const MetadataValue &entry, uint32_t declared_size,
                                               std::string *error) {
  const std::optional<uint32_t> bytes = entry.integer_field(".kernarg_segment_size");
  if (!bytes)
    return fail(error, "missing or invalid AMDHSA kernarg size");
  if (declared_size != 0 && declared_size != *bytes)
    return fail(error, "AMDHSA kernarg size disagrees with the descriptor");
  return *bytes;
}

} // namespace

std::optional<CodeObjectVersion> code_object_version(uint8_t elf_abi) {
  switch (elf_abi) {
  case ELFABIVERSION_AMDGPU_HSA_V3:
    return CodeObjectVersion{3, 0};
  case ELFABIVERSION_AMDGPU_HSA_V4:
    return CodeObjectVersion{4, 1};
  case ELFABIVERSION_AMDGPU_HSA_V5:
    return CodeObjectVersion{5, 2};
  case ELFABIVERSION_AMDGPU_HSA_V6:
    return CodeObjectVersion{6, 2};
  default:
    return std::nullopt;
  }
}

FailureOr<CodeObjectVersion> inspect_code_object_version(std::span<const uint8_t> image,
                                                         const MetadataValue &root,
                                                         std::string *error) {
  Elf64_Ehdr header{};
  if (image.size() < sizeof(header))
    return fail(error, "truncated AMDHSA ELF header");
  std::memcpy(&header, image.data(), sizeof(header));
  if (std::memcmp(header.e_ident, EI_MAGIC, EI_MAGIC_SIZE) != 0 ||
      header.e_ident[EI_CLASS] != ELFCLASS64 || header.e_ident[EI_DATA] != ELFDATA2LSB ||
      header.e_ident[EI_OSABI] != ELFOSABI_AMDGPU_HSA || header.e_machine != EM_AMDGPU)
    return fail(error, "invalid AMDHSA ELF header");
  const std::optional<CodeObjectVersion> version =
      code_object_version(header.e_ident[EI_ABIVERSION]);
  if (!version)
    return fail(error, "unsupported AMDHSA code-object version");
  const MetadataValue *metadata = root.field("amdhsa.version");
  if (root.kind != MetadataValue::Kind::Map || metadata == nullptr ||
      metadata->kind != MetadataValue::Kind::Array || metadata->array.size() != 2 ||
      metadata->array[0].kind != MetadataValue::Kind::Integer || metadata->array[0].integer != 1 ||
      metadata->array[1].kind != MetadataValue::Kind::Integer ||
      metadata->array[1].integer != version->metadata_minor)
    return fail(error, "unsupported AMDHSA metadata version");
  return *version;
}

const MetadataValue *MetadataValue::field(std::string_view name) const {
  const std::map<std::string_view, MetadataValue>::const_iterator found = map.find(name);
  return found == map.end() ? nullptr : &found->second;
}

std::optional<uint32_t> MetadataValue::integer_field(std::string_view name) const {
  const MetadataValue *child = field(name);
  if (child == nullptr || child->kind != Kind::Integer ||
      child->integer > std::numeric_limits<uint32_t>::max()) {
    return std::nullopt;
  }
  return static_cast<uint32_t>(child->integer);
}

bool MetadataValue::text_field_is(std::string_view name, std::string_view expected) const {
  const MetadataValue *child = field(name);
  return child != nullptr && child->kind == Kind::String && child->string == expected;
}

Result visit_kernel_metadata(std::span<const uint8_t> image, size_t expected_kernels,
                             const KernelMetadataVisitor &visitor, std::string *error) {
  const std::optional<std::span<const uint8_t>> payload = find_metadata_note(image);
  if (!payload) {
    return fail(error, "missing or invalid AMDHSA metadata note");
  }
  Cursor cursor(*payload, kDefaultMetadataNodeLimit);
  MetadataValue root;
  if (!visitor || expected_kernels == 0 || !cursor.seek_kernels(root, expected_kernels)) {
    return fail(error, "invalid AMDHSA metadata or mismatched kernel count");
  }
  for (size_t index = 0; index < expected_kernels; ++index) {
    MetadataValue entry;
    if (!cursor.read_kernel(entry)) {
      return fail(error, "invalid AMDHSA kernel metadata entry");
    }
    if (visitor(root, entry).failed()) {
      return Result::failure();
    }
  }
  return Result::success();
}

FailureOr<MetadataDocument> MetadataDocument::parse(std::span<const uint8_t> image,
                                                    std::string *error, size_t node_limit) {
  const std::optional<std::span<const uint8_t>> payload = find_metadata_note(image);
  if (!payload) {
    return fail(error, "missing or invalid AMDHSA metadata note");
  }
  MetadataDocument document;
  document.image_ = image;
  document.payload_ = *payload;
  Cursor cursor(*payload, node_limit);
  if (!cursor.read(document.root_) || !cursor.at_end() ||
      document.root_.kind != MetadataValue::Kind::Map) {
    return fail(error, "unsupported AMDHSA metadata encoding");
  }
  document.node_count_ = cursor.node_count();
  return document;
}

FailureOr<uint32_t> resolve_kernel_kernarg_size(std::span<const uint8_t> image,
                                                const KernelDescriptorInfo &kernel,
                                                std::string *error) {
  const FailureOr<MetadataDocument> document = MetadataDocument::parse(image, error);
  if (document.failed())
    return Result::failure();
  const MetadataValue &root = document.value().root();
  if (inspect_code_object_version(image, root, error).failed())
    return Result::failure();
  const MetadataValue *entry = find_kernel_metadata(root, kernel, error);
  if (entry == nullptr)
    return Result::failure();
  return read_original_kernarg_size(*entry, kernel.descriptor.kernarg_size, error);
}

Result update_resource_metadata(std::span<uint8_t> image, const KernelDescriptorInfo &kernel,
                                const kernel_descriptor_t &descriptor,
                                std::optional<uint32_t> sgprs, std::optional<uint32_t> vgprs,
                                std::string *error) {
  if (!util::is_range_in_bounds(kernel.descriptor_file_offset, sizeof(kernel.descriptor),
                                image.size())) {
    return fail(error, "AMDHSA descriptor lies outside the image");
  }
  const FailureOr<MetadataDocument> document = MetadataDocument::parse(image, error);
  if (document.failed()) {
    return Result::failure();
  }
  const MetadataValue &root = document.value().root();
  if (inspect_code_object_version(image, root, error).failed()) {
    return Result::failure();
  }
  const MetadataValue *entry = find_kernel_metadata(root, kernel, error);
  if (entry == nullptr) {
    return Result::failure();
  }
  const std::span<const uint8_t> payload = document.value().payload();
  const size_t payload_offset = payload.data() - image.data();
  if (payload_offset < kernel.descriptor_file_offset + sizeof(kernel.descriptor) &&
      kernel.descriptor_file_offset < payload_offset + payload.size()) {
    return fail(error, "AMDHSA metadata overlaps the kernel descriptor");
  }
  const FailureOr<uint32_t> original_kernarg_bytes =
      read_original_kernarg_size(*entry, kernel.descriptor.kernarg_size, error);
  if (original_kernarg_bytes.failed())
    return Result::failure();
  // Zero leaves the descriptor's extent unspecified; it does not request
  // dropping a known argument block while unrelated resources change.
  const uint32_t kernarg_bytes =
      descriptor.kernarg_size != 0 ? descriptor.kernarg_size : original_kernarg_bytes.value();
  const std::array<std::pair<std::string_view, std::optional<uint32_t>>, 4> updates = {{
      {".kernarg_segment_size", kernarg_bytes},
      {".private_segment_fixed_size", descriptor.private_segment_fixed_size},
      {".sgpr_count", sgprs},
      {".vgpr_count", vgprs},
  }};
  struct IntegerEdit {
    size_t offset = 0;
    size_t old_bytes = 0;
    std::vector<uint8_t> replacement;
  };
  std::vector<IntegerEdit> edits;
  size_t growth = 0;
  for (const auto &[name, number] : updates) {
    if (!number) {
      continue;
    }
    const MetadataValue *value = entry->field(name);
    if (value == nullptr || value->kind != MetadataValue::Kind::Integer) {
      return fail(error, "missing or non-integer AMDHSA resource field");
    }
    unsigned width = value->integer_bytes;
    if (width == 0 && *number > 127)
      width = 1;
    while (width != 0 && width < 8 && *number >= (uint64_t{1} << (8 * width)))
      width *= 2;
    IntegerEdit edit = {
        .offset = value->offset, .old_bytes = value->integer_bytes + 1, .replacement = {}};
    if (width == 0) {
      edit.replacement.push_back(static_cast<uint8_t>(*number));
    } else {
      const uint8_t tag = width == 1 ? 0xcc : width == 2 ? 0xcd : width == 4 ? 0xce : 0xcf;
      edit.replacement.push_back(tag);
      for (unsigned index = 0; index < width; ++index)
        edit.replacement.push_back(
            static_cast<uint8_t>(uint64_t{*number} >> (8 * (width - index - 1))));
    }
    growth += edit.replacement.size() - edit.old_bytes;
    edits.push_back(std::move(edit));
  }
  size_t size_field = 0;
  size_t capacity = 0;
  if (!find_metadata_note(image, &size_field, &capacity) || payload.size() > capacity ||
      growth > capacity - payload.size() ||
      growth > std::numeric_limits<uint32_t>::max() - payload.size())
    return fail(
        error, "resource growth needs a wider metadata integer encoding than note padding permits");
  const uint64_t descriptor_end = kernel.descriptor_file_offset + sizeof(kernel.descriptor);
  if ((payload_offset < descriptor_end &&
       kernel.descriptor_file_offset < payload_offset + capacity) ||
      (size_field < descriptor_end &&
       kernel.descriptor_file_offset < size_field + sizeof(uint32_t)))
    return fail(error, "AMDHSA metadata framing or padding overlaps the kernel descriptor");
  // Rebuild into owning storage before publishing either bytes or note framing.
  // Only alignment padding is consumed; ELF extents and every load address stay
  // fixed. Existing wider integer encodings are retained rather than shrunk.
  std::vector<uint8_t> rewritten(payload.begin(), payload.end());
  std::ranges::sort(edits, std::greater{}, &IntegerEdit::offset);
  for (const IntegerEdit &edit : edits) {
    rewritten.erase(rewritten.begin() + edit.offset,
                    rewritten.begin() + edit.offset + edit.old_bytes);
    rewritten.insert(rewritten.begin() + edit.offset, edit.replacement.begin(),
                     edit.replacement.end());
  }
  std::memcpy(image.data() + payload_offset, rewritten.data(), rewritten.size());
  const uint32_t updated_size = static_cast<uint32_t>(rewritten.size());
  std::memcpy(image.data() + size_field, &updated_size, sizeof(updated_size));
  return Result::success();
}

} // namespace rocjitsu::amdhsa
