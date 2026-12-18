// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// Locate and replace fields in already-parsed config JSON, preserving unrelated text.
#include "rocjitsu/config/json_fields.h"

#include <charconv>
#include <cstddef>
#include <cstdint>
#include <span>
#include <system_error>
#include <utility>

namespace rocjitsu::config {
namespace {

bool is_identifier_start(char c) {
  return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || c == '_';
}

bool is_identifier_char(char c) { return is_identifier_start(c) || (c >= '0' && c <= '9'); }

bool starts_comment(std::string_view json, size_t at) {
  return json[at] == '/' && at + 1 < json.size() && (json[at + 1] == '/' || json[at + 1] == '*');
}

/// @brief Advance past whitespace and the comment forms the config parser accepts.
void skip_filler(std::string_view json, size_t &at) {
  while (at < json.size()) {
    const char c = json[at];
    if (c == ' ' || c == '\t' || c == '\r' || c == '\n') {
      ++at;
    } else if (json.compare(at, 2, "//") == 0) {
      const size_t line_end = json.find_first_of("\r\n", at + 2);
      at = line_end == std::string_view::npos ? json.size() : line_end + 1;
    } else if (json.compare(at, 2, "/*") == 0) {
      const size_t block_end = json.find("*/", at + 2);
      at = block_end == std::string_view::npos ? json.size() : block_end + 2;
    } else {
      return;
    }
  }
}

FailureOr<uint32_t> parse_hex_digits(std::string_view json, size_t &at, size_t count,
                                     const util::DiagnosticEmitter &emit_error) {
  if (json.size() - at < count) {
    return emit_error.emit() << "unterminated escape sequence";
  }

  const std::string_view digits = json.substr(at, count);
  uint32_t value = 0;
  const auto [ptr, ec] = std::from_chars(digits.data(), digits.data() + digits.size(), value, 16);
  if (ec != std::errc{} || ptr != digits.data() + digits.size()) {
    return emit_error.emit() << "escape code must be followed by hexadecimal digits";
  }

  at += count;
  return value;
}

Result append_utf8(uint32_t code_point, std::string &decoded,
                   const util::DiagnosticEmitter &emit_error) {
  if (code_point <= 0x7f) {
    decoded += static_cast<char>(code_point);
  } else if (code_point <= 0x7ff) {
    decoded += static_cast<char>(0xc0 | (code_point >> 6));
    decoded += static_cast<char>(0x80 | (code_point & 0x3f));
  } else if (code_point <= 0xffff) {
    decoded += static_cast<char>(0xe0 | (code_point >> 12));
    decoded += static_cast<char>(0x80 | ((code_point >> 6) & 0x3f));
    decoded += static_cast<char>(0x80 | (code_point & 0x3f));
  } else if (code_point <= 0x10ffff) {
    decoded += static_cast<char>(0xf0 | (code_point >> 18));
    decoded += static_cast<char>(0x80 | ((code_point >> 12) & 0x3f));
    decoded += static_cast<char>(0x80 | ((code_point >> 6) & 0x3f));
    decoded += static_cast<char>(0x80 | (code_point & 0x3f));
  } else {
    return emit_error.emit() << "Unicode code point is out of range";
  }
  return Result::success();
}

/// @brief Decode a quoted string and advance past it.
FailureOr<std::string> parse_quoted_string(std::string_view json, size_t &at,
                                           const util::DiagnosticEmitter &emit_error) {
  if (at >= json.size() || (json[at] != '"' && json[at] != '\'')) {
    return emit_error.emit() << "expected a quoted string";
  }

  const char quote = json[at++];
  std::string decoded;
  int unicode_high_surrogate = -1;
  while (at < json.size()) {
    const char c = json[at++];
    if (c == quote) {
      if (unicode_high_surrogate != -1) {
        return emit_error.emit() << "illegal Unicode sequence";
      }
      return decoded;
    }

    if (static_cast<unsigned char>(c) < ' ') {
      return emit_error.emit() << "illegal character in string constant";
    }
    if (c != '\\') {
      if (unicode_high_surrogate != -1) {
        return emit_error.emit() << "illegal Unicode sequence";
      }
      decoded += c;
      continue;
    }

    if (at >= json.size()) {
      return emit_error.emit() << "unterminated escape sequence";
    }
    const char escape = json[at++];
    if (unicode_high_surrogate != -1 && escape != 'u') {
      return emit_error.emit() << "illegal Unicode sequence";
    }

    switch (escape) {
    case 'n':
      decoded += '\n';
      break;
    case 't':
      decoded += '\t';
      break;
    case 'r':
      decoded += '\r';
      break;
    case 'b':
      decoded += '\b';
      break;
    case 'f':
      decoded += '\f';
      break;
    case '"':
      decoded += '"';
      break;
    case '\'':
      decoded += '\'';
      break;
    case '\\':
      decoded += '\\';
      break;
    case '/':
      decoded += '/';
      break;
    case 'x': {
      FailureOr<uint32_t> digits = parse_hex_digits(json, at, 2, emit_error);
      if (digits.failed()) {
        return Result::failure();
      }
      decoded += static_cast<char>(digits.value());
      break;
    }
    case 'u': {
      FailureOr<uint32_t> digits = parse_hex_digits(json, at, 4, emit_error);
      if (digits.failed()) {
        return Result::failure();
      }
      const uint32_t value = digits.value();
      if (value >= 0xd800 && value <= 0xdbff) {
        if (unicode_high_surrogate != -1) {
          return emit_error.emit() << "illegal Unicode sequence";
        }
        unicode_high_surrogate = static_cast<int>(value);
      } else if (value >= 0xdc00 && value <= 0xdfff) {
        if (unicode_high_surrogate == -1) {
          return emit_error.emit() << "illegal Unicode sequence";
        }
        const uint32_t code_point =
            0x10000 + ((static_cast<uint32_t>(unicode_high_surrogate) & 0x3ff) << 10) +
            (value & 0x3ff);
        Result appended = append_utf8(code_point, decoded, emit_error);
        if (appended.failed()) {
          return Result::failure();
        }
        unicode_high_surrogate = -1;
      } else {
        if (unicode_high_surrogate != -1) {
          return emit_error.emit() << "illegal Unicode sequence";
        }
        Result appended = append_utf8(value, decoded, emit_error);
        if (appended.failed()) {
          return Result::failure();
        }
      }
      break;
    }
    default:
      return emit_error.emit() << "unknown escape code in string constant";
    }
  }

  return emit_error.emit() << "unterminated string constant";
}

/// @brief Advance past a quoted string, honoring the loader's escapes.
Result skip_string(std::string_view json, size_t &at, const util::DiagnosticEmitter &emit_error) {
  FailureOr<std::string> parsed = parse_quoted_string(json, at, emit_error);
  if (parsed.failed()) {
    return Result::failure();
  }
  return Result::success();
}

/// @brief Advance past one value, descending through nested objects and arrays.
Result skip_value(std::string_view json, size_t &at, const util::DiagnosticEmitter &emit_error) {
  if (at >= json.size()) {
    return Result::success();
  }

  if (json[at] == '"' || json[at] == '\'') {
    return skip_string(json, at, emit_error);
  }

  if (json[at] == '{' || json[at] == '[') {
    size_t depth = 0;
    while (at < json.size()) {
      const char c = json[at];
      if (c == '"' || c == '\'') {
        Result skipped = skip_string(json, at, emit_error);
        if (skipped.failed()) {
          return skipped;
        }
        continue;
      }
      if (starts_comment(json, at)) {
        skip_filler(json, at);
        continue;
      }
      if (c == '{' || c == '[') {
        ++depth;
      } else if (c == '}' || c == ']') {
        --depth;
        if (depth == 0) {
          ++at;
          return Result::success();
        }
      }
      ++at;
    }
    return emit_error.emit() << "unterminated JSON object or array";
  }

  while (at < json.size() && json[at] != ',' && json[at] != '}' && json[at] != ']' &&
         json[at] != ' ' && json[at] != '\t' && json[at] != '\r' && json[at] != '\n') {
    if (starts_comment(json, at)) {
      break;
    }
    ++at;
  }
  return Result::success();
}

struct FieldRange {
  /// Byte offset into the original document. For an existing field this points
  /// at the first byte of the value; for an absent field it is the insertion
  /// point immediately after the opening object brace and any BOM.
  size_t begin;
  /// Exclusive byte offset into the original document. Equal to begin when the
  /// field is absent.
  size_t end;
  /// Whether an inserted field needs a comma after its value because the object
  /// already contains at least one field.
  bool insertion_needs_comma;
};

FailureOr<std::string> parse_field_name(std::string_view json, size_t &at,
                                        const util::DiagnosticEmitter &emit_error) {
  if (json[at] == '"' || json[at] == '\'') {
    FailureOr<std::string> parsed_name = parse_quoted_string(json, at, emit_error);
    if (parsed_name.failed()) {
      return Result::failure();
    }
    return std::move(parsed_name.value());
  }

  const size_t name_begin = at;
  if (at >= json.size() || !is_identifier_start(json[at])) {
    return emit_error.emit() << "simulation config has an unreadable field name";
  }
  while (at < json.size() && is_identifier_char(json[at])) {
    ++at;
  }
  return std::string(json.substr(name_begin, at - name_begin));
}

bool field_selected(std::string_view name, std::span<const std::string_view> fields) {
  for (std::string_view field : fields) {
    if (name == field) {
      return true;
    }
  }
  return false;
}

/// @brief Locate a top-level value, or the insertion point for an absent field.
/// @details The returned offsets always refer to @p json. For present fields,
/// the half-open range spans only the original value text and @c end is
/// exclusive; callers can replace that slice without touching the field name,
/// separator, comments, or neighboring fields. For absent fields, @c begin ==
/// @c end and the range marks where a new field can be inserted inside the root
/// object.
FailureOr<FieldRange> find_top_level_field(std::string_view json, std::string_view field,
                                           const util::DiagnosticEmitter &emit_error) {
  size_t at = json.starts_with("\xef\xbb\xbf") ? 3 : 0;
  skip_filler(json, at);
  if (at >= json.size() || json[at] != '{') {
    return emit_error.emit() << "simulation config must be a JSON object";
  }
  const size_t fields_begin = ++at;

  skip_filler(json, at);
  const bool has_fields = at < json.size() && json[at] != '}';

  while (at < json.size()) {
    skip_filler(json, at);
    if (at >= json.size() || json[at] == '}') {
      break;
    }

    FailureOr<std::string> name = parse_field_name(json, at, emit_error);
    if (name.failed()) {
      return Result::failure();
    }

    skip_filler(json, at);
    if (at >= json.size() || json[at] != ':') {
      return emit_error.emit() << "simulation config field '" << name.value() << "' has no value";
    }
    ++at;

    skip_filler(json, at);
    const size_t value_begin = at;
    Result skipped_value = skip_value(json, at, emit_error);
    if (skipped_value.failed()) {
      return Result::failure();
    }
    if (name.value() == field) {
      return FieldRange{value_begin, at, false};
    }

    skip_filler(json, at);
    if (at < json.size() && json[at] == ',') {
      ++at;
    }
  }

  return FieldRange{fields_begin, fields_begin, has_fields};
}

// Check the original fields: the FlatBuffers loader may discard unknown fields.
// Plugin configuration is opaque to the simulator.
Result check_arithmetic_scope(std::string_view json, size_t &at, unsigned depth,
                              bool config_entries, const util::DiagnosticEmitter &emit_error) {
  skip_filler(json, at);
  if (at >= json.size() || (json[at] != '{' && json[at] != '[')) {
    return skip_value(json, at, emit_error);
  }
  const bool object = json[at++] == '{';
  skip_filler(json, at);
  while (at < json.size() && json[at] != (object ? '}' : ']')) {
    std::string field;
    if (object) {
      auto name = parse_field_name(json, at, emit_error);
      if (name.failed()) {
        return Result::failure();
      }
      field = std::move(name.value());
      skip_filler(json, at);
      if (at >= json.size() || json[at++] != ':') {
        return emit_error.emit() << "expected a config field value";
      }
      skip_filler(json, at);
      if ((depth && field == "arithmetic") || field == "arithmetic_semantics" ||
          field == "arithmetic_strict") {
        return emit_error.emit() << field << " belongs in the top-level arithmetic policy";
      }
    }
    if (config_entries && field == "key" && at < json.size() &&
        (json[at] == '"' || json[at] == '\'')) {
      auto key = parse_quoted_string(json, at, emit_error);
      if (key.failed()) {
        return Result::failure();
      }
      if (validate_component_key(key.value(), emit_error).failed()) {
        return Result::failure();
      }
    } else if (depth == 0 && field_selected(field, kPluginOwnedTopLevelFields)) {
      if (skip_value(json, at, emit_error).failed()) {
        return Result::failure();
      }
    } else if (check_arithmetic_scope(json, at, depth + 1,
                                      object ? (field == "config" || field == "overrides")
                                             : config_entries,
                                      emit_error)
                   .failed()) {
      return Result::failure();
    }
    skip_filler(json, at);
    if (at < json.size() && json[at] == ',') {
      ++at;
      skip_filler(json, at);
    }
  }
  if (at >= json.size()) {
    return emit_error.emit() << "unterminated config object or array";
  }
  ++at;
  return Result::success();
}

} // namespace

Result validate_component_key(std::string_view key, const util::DiagnosticEmitter &emit_error) {
  if (key == "arithmetic" || key.starts_with("arithmetic_")) {
    return emit_error.emit() << key << " belongs in the top-level arithmetic policy";
  }
  return Result::success();
}

Result validate_arithmetic_scope(std::string_view json, const util::DiagnosticEmitter &emit_error) {
  if (json.find("arithmetic") == json.npos && json.find('\\') == json.npos) {
    return Result::success();
  }
  size_t at = json.starts_with("\xef\xbb\xbf") ? 3 : 0;
  return check_arithmetic_scope(json, at, 0, false, emit_error);
}

/// @brief Replace one top-level value, preserving all unrelated configuration text.
FailureOr<std::string> set_top_level_field(std::string_view json, std::string_view field,
                                           std::string_view value,
                                           const util::DiagnosticEmitter &emit_error) {
  auto found = find_top_level_field(json, field, emit_error);
  if (found.failed()) {
    return Result::failure();
  }
  const auto range = found.value();
  std::string rewritten(json.substr(0, range.begin));
  if (range.begin == range.end) {
    rewritten.append("\"").append(field).append("\": ");
  }
  rewritten.append(value);
  if (range.insertion_needs_comma) {
    rewritten.append(",");
  }
  rewritten.append(json.substr(range.end));
  return rewritten;
}

FailureOr<std::string> json_top_level_field(std::string_view json, std::string_view field,
                                            const util::DiagnosticEmitter &emit_error) {
  auto found = find_top_level_field(json, field, emit_error);
  if (found.failed()) {
    return Result::failure();
  }
  const auto range = found.value();
  return std::string(json.substr(range.begin, range.end - range.begin));
}

FailureOr<std::string> json_without_top_level_fields(std::string_view json,
                                                     std::span<const std::string_view> fields,
                                                     const util::DiagnosticEmitter &emit_error) {
  size_t at = json.starts_with("\xef\xbb\xbf") ? 3 : 0;
  skip_filler(json, at);
  if (at >= json.size() || json[at] != '{') {
    return emit_error.emit() << "simulation config must be a JSON object";
  }
  ++at;

  std::string rewritten = "{";
  bool first_field = true;
  while (at < json.size()) {
    skip_filler(json, at);
    if (at >= json.size()) {
      return emit_error.emit() << "simulation config object is unterminated";
    }
    if (json[at] == '}') {
      ++at;
      skip_filler(json, at);
      if (at != json.size()) {
        return emit_error.emit() << "simulation config has trailing text";
      }
      rewritten += "}";
      return rewritten;
    }

    const size_t field_begin = at;
    FailureOr<std::string> name = parse_field_name(json, at, emit_error);
    if (name.failed()) {
      return Result::failure();
    }
    skip_filler(json, at);
    if (at >= json.size() || json[at] != ':') {
      return emit_error.emit() << "simulation config field '" << name.value() << "' has no value";
    }
    ++at;
    skip_filler(json, at);
    Result skipped_value = skip_value(json, at, emit_error);
    if (skipped_value.failed()) {
      return Result::failure();
    }
    const size_t field_end = at;

    if (!field_selected(name.value(), fields)) {
      if (!first_field) {
        rewritten += ",";
      }
      rewritten.append(json.substr(field_begin, field_end - field_begin));
      first_field = false;
    }

    skip_filler(json, at);
    if (at >= json.size()) {
      return emit_error.emit() << "simulation config object is unterminated";
    }
    if (json[at] == ',') {
      ++at;
    } else if (json[at] == '}') {
      ++at;
      skip_filler(json, at);
      if (at != json.size()) {
        return emit_error.emit() << "simulation config has trailing text";
      }
      rewritten += "}";
      return rewritten;
    } else {
      return emit_error.emit() << "simulation config fields must be separated by commas";
    }
  }

  return emit_error.emit() << "simulation config object is unterminated";
}

} // namespace rocjitsu::config
