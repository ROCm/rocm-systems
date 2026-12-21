// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#include "rocjitsu/code/file_io.h"

#include <algorithm>
#include <cstddef>
#include <filesystem>
#include <fstream>
#include <ios>
#include <string>
#include <system_error>
#include <utility>

namespace rocjitsu::detail {

bool fits_in_bounds(uint64_t offset, uint64_t size, size_t limit) {
  return offset <= limit && size <= limit - offset;
}

util::FailureOr<std::vector<char>> read_file_bytes(std::string_view path, size_t max_bytes,
                                                   std::span<const std::string_view> prefixes) {
  std::string path_str(path);
  std::error_code error;
  if (!std::filesystem::is_regular_file(path_str, error)) {
    return util::Result::failure();
  }

  std::ifstream file(path_str, std::ios::binary | std::ios::ate);
  if (!file) {
    return util::Result::failure();
  }

  const std::streamoff end = file.tellg();
  if (end < 0 || !std::in_range<size_t>(end) || !std::in_range<std::streamsize>(end) ||
      std::cmp_greater(end, max_bytes)) {
    return util::Result::failure();
  }

  file.seekg(0, std::ios::beg);
  if (!file) {
    return util::Result::failure();
  }

  std::vector<char> bytes;
  if (!prefixes.empty()) {
    const auto longest = std::ranges::max(prefixes, {}, &std::string_view::size);
    bytes.resize(std::min(longest.size(), static_cast<size_t>(end)));
    if (!bytes.empty() && !file.read(bytes.data(), static_cast<std::streamsize>(bytes.size()))) {
      return util::Result::failure();
    }
    const std::string_view head(bytes.begin(), bytes.end());
    if (std::ranges::none_of(prefixes, [&](auto prefix) { return head.starts_with(prefix); })) {
      return std::vector<char>{};
    }
  }
  const size_t consumed = bytes.size();
  bytes.resize(static_cast<size_t>(end));
  if (consumed < bytes.size() &&
      !file.read(bytes.data() + consumed, static_cast<std::streamsize>(bytes.size() - consumed))) {
    return util::Result::failure();
  }

  return bytes;
}

} // namespace rocjitsu::detail
