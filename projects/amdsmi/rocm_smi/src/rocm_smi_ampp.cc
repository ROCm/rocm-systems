// Copyright Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// AMPP (amdsmi power profile): reads/writes the driver's app_modes/ sysfs
// tree at /sys/class/drm/<card>/device/app_modes/. All profile names, field
// names, field counts, and units are dynamically enumerated at runtime --
// nothing about the recipe table is hardcoded here, since the driver does
// not guarantee a fixed field set, profile count, or naming across SoC
// generations. See include/amd_smi/amdsmi.h (tagAMPP) for the public API
// contract this file implements (through rsmi_dev_ampp_* below).

#include "rocm_smi/rocm_smi_ampp.h"

#include <fcntl.h>
#include <unistd.h>

#include <algorithm>
#include <cctype>
#include <cerrno>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <sstream>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "rocm_smi/rocm_smi.h"
#include "rocm_smi/rocm_smi_common.h"  // Should go before rocm_smi.h
#include "rocm_smi/rocm_smi_device.h"
#include "rocm_smi/rocm_smi_exception.h"
#include "rocm_smi/rocm_smi_logger.h"
#include "rocm_smi/rocm_smi_main.h"
#include "rocm_smi/rocm_smi_utils.h"

using amd::smi::getRSMIStatusString;

#define TRY try {
#define CATCH                           \
  }                                     \
  catch (...) {                         \
    return amd::smi::handleException(); \
  }

namespace {

namespace fs = std::filesystem;

// The raw profile name lives in this file, directly
// under each profile_N/ directory. It is metadata about the profile, not a
// stageable/reportable field, so it is excluded everywhere field files and
// "is this slot configured" are enumerated.
constexpr char kAmppNameFile[] = "name";

// Maps an errno value observed while reading/writing an app_modes/ sysfs
// file to the closest rsmi_status_t. ENOENT means the file/dir does not
// exist -- for AMPP that is the "unconfigured slot" or "unpublished
// profile" case, not a hard I/O error, so callers decide INVALID_ARGS vs
// NO_DATA based on context; this helper covers the remaining, unambiguous
// cases.
rsmi_status_t convert_ampp_errno(int errno_val) {
  switch (errno_val) {
    case EINVAL:
      return RSMI_STATUS_INVALID_ARGS;
    case EPERM:
    case EACCES:
      return RSMI_STATUS_PERMISSION;
    case ENOTSUP:
      return RSMI_STATUS_NOT_SUPPORTED;
    case ENOENT:
      return RSMI_STATUS_NOT_FOUND;
    case ENOTDIR:
      return RSMI_STATUS_DIRECTORY_NOT_FOUND;
    case ERANGE:
    case EDOM:
      return RSMI_STATUS_INPUT_OUT_OF_BOUNDS;
    case EBUSY:
      return RSMI_STATUS_BUSY;
    case EINTR:
      return RSMI_STATUS_INTERRUPT;
    case ENOMEM:
    case ENOSPC:
      return RSMI_STATUS_OUT_OF_RESOURCES;
    default:
      return RSMI_STATUS_FILE_ERROR;
  }
}

// read_sysfs_line() already cut at the first newline; trim() would build three
// std::regex objects per call, which dominates enumerate_profiles().
std::string strip_blanks(const std::string& s) {
  constexpr char kBlanks[] = " \t\r\f\v";
  const size_t first = s.find_first_not_of(kBlanks);
  if (first == std::string::npos) {
    return std::string();
  }
  return s.substr(first, ((s.find_last_not_of(kBlanks) - first) + 1));
}

bool app_modes_supported(const std::string& root) {
  std::error_code ec;
  return fs::exists(root, ec) && !ec;
}

// Reads a single line from a sysfs file. ENOENT is preserved so callers can
// distinguish an optional file from a permission or I/O failure. If
// out_errno is non-null, it is filled with the raw errno whenever the
// result is not RSMI_STATUS_SUCCESS, so callers that need to distinguish a
// specific errno (e.g. EIO) from the rest of convert_ampp_errno()'s mapping
// can do so without re-deriving it.
rsmi_status_t read_sysfs_line(const std::string& path, std::string* out, int* out_errno = nullptr) {
  int fd = open(path.c_str(), O_RDONLY | O_CLOEXEC);
  if (fd < 0) {
    if (out_errno != nullptr) *out_errno = errno;
    return errno == ENOENT ? RSMI_STATUS_NO_DATA : convert_ampp_errno(errno);
  }

  char buffer[4096];
  ssize_t bytes_read;
  do {
    bytes_read = read(fd, buffer, sizeof(buffer) - 1);
  } while (bytes_read < 0 && errno == EINTR);
  int read_errno = errno;
  int close_result = close(fd);
  if (bytes_read < 0) {
    if (out_errno != nullptr) *out_errno = read_errno;
    return convert_ampp_errno(read_errno);
  }
  if (close_result != 0) {
    if (out_errno != nullptr) *out_errno = errno;
    return convert_ampp_errno(errno);
  }
  buffer[bytes_read] = '\0';
  *out = std::string(buffer);
  size_t newline = out->find('\n');
  if (newline != std::string::npos) out->resize(newline);
  return RSMI_STATUS_SUCCESS;
}

rsmi_status_t write_sysfs_value(const std::string& path, const std::string& value) {
  int fd = open(path.c_str(), O_WRONLY | O_CLOEXEC);
  if (fd < 0) return convert_ampp_errno(errno);

  size_t written = 0;
  while (written < value.size()) {
    ssize_t result = write(fd, value.data() + written, value.size() - written);
    while (result < 0 && errno == EINTR) {
      result = write(fd, value.data() + written, value.size() - written);
    }
    if (result < 0) {
      int write_errno = errno;
      close(fd);
      return write_errno == EINVAL ? RSMI_STATUS_INVALID_ARGS : convert_ampp_errno(write_errno);
    }
    if (result == 0) {
      close(fd);
      return RSMI_STATUS_FILE_ERROR;
    }
    written += static_cast<size_t>(result);
  }

  if (close(fd) != 0) return convert_ampp_errno(errno);
  return RSMI_STATUS_SUCCESS;
}

// Reads app_modes/profile_abi (e.g. "1.0\n") verbatim, trimmed of the
// trailing newline. This is the SMI-visible ABI version string; the
// driver's internal recipe-blob version (currently v3) is not surfaced
// here and has no SMI-visible impact. Returns false if profile_abi does
// not exist, leaving *version untouched.
rsmi_status_t read_profile_abi(const std::string& root, std::string* version) {
  std::string line;
  rsmi_status_t status = read_sysfs_line(root + "profile_abi", &line);
  if (status != RSMI_STATUS_SUCCESS) {
    return status;
  }
  *version = amd::smi::trim(line);
  return RSMI_STATUS_SUCCESS;
}

// <cctype> follows the process locale (Python sets LC_CTYPE), so tolower('I')
// and isalnum(0xE9) differ in 8-bit locales such as tr_TR.ISO-8859-9.
char to_lower_ascii(char c) {
  const bool is_upper = ((c >= 'A') && (c <= 'Z'));
  return (is_upper ? static_cast<char>((c - 'A') + 'a') : c);
}

// ASCII case-insensitive compare -- real driver field names (e.g.
// "ppt0_limit") are a fixed string per driver generation that a caller
// should not have to track the exact casing of, especially since
// amd-smi's own human-readable renderer displays them uppercased
// (AMDSMILogger._capitalize_keys()), which does not reflect what the
// driver actually calls them on disk.
bool iequals_ascii(const std::string& a, const std::string& b) {
  if (a.size() != b.size()) return false;
  for (size_t i = 0; i < a.size(); ++i) {
    if (to_lower_ascii(a[i]) != to_lower_ascii(b[i])) {
      return false;
    }
  }
  return true;
}

// Parses "<value> <unit...>" sysfs field content generically: first
// whitespace-delimited token is the numeric value, the remainder (verbatim,
// trimmed) is an opaque unit string. Never enumerates known unit types.
bool parse_field_content(const std::string& content, int64_t* value, std::string* unit) {
  std::istringstream iss(content);
  std::string first_token;
  if (!(iss >> first_token)) {
    return false;
  }
  char* end = nullptr;
  errno = 0;
  int64_t parsed_value = std::strtoll(first_token.c_str(), &end, 10);
  if (errno == ERANGE || end == first_token.c_str() || *end != '\0') {
    return false;
  }
  *value = parsed_value;
  std::string rest;
  std::getline(iss, rest);
  *unit = amd::smi::trim(rest);
  return true;
}

// Reads and parses config/writable_profile_mask into the set of writable
// custom slot indices. The pure parsing logic (no filesystem I/O) lives in
// amd::smi::parse_ampp_writable_slot_mask() (rocm_smi_ampp.h) so it can
// be unit-tested directly with malformed/adversarial input, without
// needing sysfs, root, or a mock-sysfs overlay.
rsmi_status_t read_writable_slots(const std::string& root, std::vector<uint32_t>* out_slots) {
  std::string line;
  rsmi_status_t status = read_sysfs_line(root + "config/writable_profile_mask", &line);
  if (status == RSMI_STATUS_NO_DATA) {
    // No config/writable_profile_mask file at all -- nothing is writable, not
    // a parse error.
    out_slots->clear();
    return RSMI_STATUS_SUCCESS;
  }
  if (status != RSMI_STATUS_SUCCESS) return status;
  return amd::smi::parse_ampp_writable_slot_mask(amd::smi::trim(line), out_slots);
}

bool is_writable_slot(const std::vector<uint32_t>& writable_slots, uint32_t index) {
  for (uint32_t s : writable_slots) {
    if (s == index) return true;
  }
  return false;
}

// Resolves a profile_name (e.g. "profile_2") to its numeric slot index.
// Returns false if the name doesn't parse as "profile_<N>".
bool parse_profile_index(const std::string& profile_name, uint32_t* index) {
  static constexpr std::string_view kPrefix = "profile_";
  if (profile_name.rfind(kPrefix, 0) != 0) {
    return false;
  }
  std::string suffix = profile_name.substr(kPrefix.size());
  if (suffix.empty()) {
    return false;
  }
  for (char c : suffix) {
    if (!std::isdigit(static_cast<unsigned char>(c))) return false;
  }
  char* end = nullptr;
  errno = 0;
  unsigned long parsed_index = std::strtoul(suffix.c_str(), &end, 10);
  if (errno == ERANGE || end == suffix.c_str() || *end != '\0' ||
      parsed_index > std::numeric_limits<uint32_t>::max()) {
    return false;
  }
  *index = static_cast<uint32_t>(parsed_index);
  return true;
}

bool parse_active_profile(const std::string& content, uint32_t* index) {
  std::string trimmed = amd::smi::trim(content);
  if (trimmed.empty() || !std::isdigit(static_cast<unsigned char>(trimmed[0]))) {
    return false;
  }
  char* end = nullptr;
  errno = 0;
  unsigned long parsed_index = std::strtoul(trimmed.c_str(), &end, 10);
  if (errno == ERANGE || end == trimmed.c_str() || *end != '\0' ||
      parsed_index > std::numeric_limits<uint32_t>::max()) {
    return false;
  }
  *index = static_cast<uint32_t>(parsed_index);
  return true;
}

// Enumerates the currently published profile_N directories under
// app_modes/. Discovered by iterating the directory rather than assuming
// any fixed slot count/range -- the driver does not guarantee how many
// profile_N slots exist across SoC generations. Sorted by numeric slot
// index (not directory-listing order) so callers get stable, predictable
// results.
struct AmppProfileInternal {
  uint32_t index;
  std::string dir_name;      // e.g. "profile_2"
  std::string raw_name;      // trimmed content of profile_N/name, empty if absent
  std::string display_name;  // raw_name, or dir_name fallback -- filled in below
};

std::vector<AmppProfileInternal> enumerate_profiles(const std::string& root,
                                                    rsmi_status_t* status) {
  std::vector<AmppProfileInternal> profiles;
  *status = RSMI_STATUS_SUCCESS;
  std::error_code ec;
  if (!fs::exists(root, ec) || !fs::is_directory(root, ec)) {
    if (ec) *status = convert_ampp_errno(ec.value());
    return profiles;
  }
  for (const auto& entry : fs::directory_iterator(root, ec)) {
    if (ec) {
      *status = convert_ampp_errno(ec.value());
      return {};
    }
    if (!entry.is_directory()) {
      continue;
    }
    std::string dir_name = entry.path().filename().string();
    uint32_t idx = 0;
    if (!parse_profile_index(dir_name, &idx)) {
      continue;
    }
    // Pure structural enumeration (directory walk + name read) only --
    // deliberately does not probe field content here. See
    // rsmi_dev_ampp_profiles_get() for the only caller that needs
    // is_configured, and probe_slot_configured() for how it gets it. A
    // failing "name" read of any kind degrades only this slot's display
    // name to its directory-name fallback; "name" is cosmetic metadata, so
    // it must not abort resolving every other profile.
    std::string raw_name;
    std::string name_line;
    if (read_sysfs_line(entry.path().string() + "/" + kAmppNameFile, &name_line) ==
        RSMI_STATUS_SUCCESS) {
      raw_name = strip_blanks(name_line);
    }
    profiles.push_back({idx, dir_name, raw_name, /*display_name=*/""});
  }
  if (ec) {
    *status = convert_ampp_errno(ec.value());
    return {};
  }
  std::sort(
      profiles.begin(), profiles.end(),
      [](const AmppProfileInternal& a, const AmppProfileInternal& b) { return a.index < b.index; });

  std::vector<std::string> dir_names, raw_names;
  dir_names.reserve(profiles.size());
  raw_names.reserve(profiles.size());
  for (const auto& p : profiles) {
    dir_names.push_back(p.dir_name);
    raw_names.push_back(p.raw_name);
  }
  std::vector<std::string> display_names =
      amd::smi::resolve_ampp_profile_display_names(dir_names, raw_names);
  for (size_t i = 0; i < profiles.size(); ++i) {
    profiles[i].display_name = display_names[i];
  }
  return profiles;
}

// Enumerates the field files that currently exist directly under
// app_modes/<profile_name>/. Field names are opaque strings -- whatever
// the driver happens to expose is what gets returned, sorted for stable,
// predictable results (directory-listing order is not guaranteed).
std::vector<std::string> enumerate_field_names(const std::string& profile_dir,
                                               rsmi_status_t* status) {
  std::vector<std::string> names;
  *status = RSMI_STATUS_SUCCESS;
  std::error_code ec;
  if (!fs::exists(profile_dir, ec) || !fs::is_directory(profile_dir, ec)) {
    if (ec) *status = convert_ampp_errno(ec.value());
    return names;
  }
  for (const auto& entry : fs::directory_iterator(profile_dir, ec)) {
    if (ec) {
      *status = convert_ampp_errno(ec.value());
      return {};
    }
    if (entry.is_regular_file() && entry.path().filename() != kAmppNameFile) {
      names.push_back(entry.path().filename().string());
    }
  }
  if (ec) {
    *status = convert_ampp_errno(ec.value());
    return {};
  }
  std::sort(names.begin(), names.end());
  return names;
}

// Probes whether a writable custom slot has ever had a recipe committed to
// it: a profile_N directory's field *files* always exist once published,
// regardless of commit state, so file presence alone cannot tell "never
// committed" apart from "committed" -- only actually reading one succeeds
// or fails with -EIO (see amd::smi::is_ampp_uncommitted_slot_errno()).
// field_names empty means trivially unconfigured, no read needed. Shared
// by rsmi_dev_ampp_profiles_get() (is_configured, writable slots only) and
// rsmi_dev_ampp_fields_get() (NO_DATA vs. a real file error), so both
// agree on exactly the same slots and the same errno classification.
rsmi_status_t probe_slot_configured(const std::string& profile_dir,
                                    const std::vector<std::string>& field_names,
                                    bool* out_configured) {
  if (field_names.empty()) {
    *out_configured = false;
    return RSMI_STATUS_SUCCESS;
  }
  std::string probe_content;
  int probe_errno = 0;
  rsmi_status_t probe_status =
      read_sysfs_line(profile_dir + "/" + field_names[0], &probe_content, &probe_errno);
  if (probe_status == RSMI_STATUS_SUCCESS) {
    *out_configured = true;
    return RSMI_STATUS_SUCCESS;
  }
  if (amd::smi::is_ampp_uncommitted_slot_errno(probe_errno)) {
    *out_configured = false;
    return RSMI_STATUS_SUCCESS;
  }
  return probe_status;
}

// Shared prefix of rsmi_dev_ampp_fields_get/_profile_activate/_configure:
// resolves the app_modes root and matches the caller-supplied profile_name
// against either a profile's directory name ("profile_<N>") or its resolved
// display name (readable raw name, or the directory-name fallback), and
// returns the matching slot index via *out_index (and, if requested, the
// actual directory name via *out_dir_name for path construction). A
// profile_name that does not parse as "profile_<N>" (see
// parse_profile_index()) is never concatenated onto a filesystem path --
// it is only compared against names already discovered by
// enumerate_profiles() -- so an unmatched input like "../../etc" or a
// control directory name (e.g. "config") simply fails to match and returns
// INVALID_ARGS without touching anything on disk beyond the app_modes/
// listing itself. A profile_name that does parse as "profile_<N>" is
// digits-only after the fixed "profile_" prefix, so it is safe to probe
// directly as a fast path below, skipping full enumeration; a display
// name can never collide with that shape (resolve_ampp_profile_display_names()
// rejects it).
rsmi_status_t resolve_ampp_profile_dir(const std::shared_ptr<amd::smi::Device>& dev,
                                       const char* profile_name, std::string* out_root,
                                       uint32_t* out_index, std::string* out_dir_name = nullptr) {
  if (profile_name == nullptr) {
    return RSMI_STATUS_INVALID_ARGS;
  }

  *out_root = dev->get_ampp_root_path();
  if (!app_modes_supported(*out_root)) {
    return RSMI_STATUS_NOT_SUPPORTED;
  }

  uint32_t literal_index = 0;
  const bool has_literal_index = parse_profile_index(profile_name, &literal_index);
  if (has_literal_index) {
    std::error_code ec;
    if (fs::is_directory(*out_root + profile_name, ec) && !ec) {
      *out_index = literal_index;
      if (out_dir_name != nullptr) *out_dir_name = profile_name;
      return RSMI_STATUS_SUCCESS;
    }
  }

  rsmi_status_t enumerate_status = RSMI_STATUS_SUCCESS;
  std::vector<AmppProfileInternal> found = enumerate_profiles(*out_root, &enumerate_status);
  if (enumerate_status != RSMI_STATUS_SUCCESS) return enumerate_status;

  const std::string requested(profile_name);
  for (const auto& p : found) {
    if ((p.dir_name == requested) || (p.display_name == requested) ||
        (has_literal_index && (p.index == literal_index))) {
      *out_index = p.index;
      if (out_dir_name != nullptr) *out_dir_name = p.dir_name;
      return RSMI_STATUS_SUCCESS;
    }
  }
  return RSMI_STATUS_INVALID_ARGS;
}

// node_-scoped fields (see amd::smi::is_node_scoped_field below) are only
// meaningful on the primary GPU (oam_id == 0), the same primary check
// amdsmi_get_node_handle() uses for the NPM API family -- a non-primary GPU
// showing/writing these would look like an independent per-GPU value when it
// is really one shared one.
bool is_primary_gpu(uint32_t dv_ind) {
  uint16_t physical_id = std::numeric_limits<uint16_t>::max();
  rsmi_status_t status = rsmi_dev_xgmi_physical_id_get(dv_ind, &physical_id);
  return status == RSMI_STATUS_SUCCESS && physical_id == 0;
}

}  // namespace

namespace amd::smi {

rsmi_status_t parse_ampp_writable_slot_mask(const std::string& trimmed_line,
                                            std::vector<uint32_t>* out_slots) {
  out_slots->clear();
  if (trimmed_line.empty()) {
    return RSMI_STATUS_SUCCESS;
  }
  // Require an explicit "0x"/"0X" prefix rather than letting strtoul accept
  // bare hex digits -- matches the driver's published format exactly.
  if (trimmed_line.size() < 3 || trimmed_line[0] != '0' ||
      (trimmed_line[1] != 'x' && trimmed_line[1] != 'X')) {
    return RSMI_STATUS_UNEXPECTED_DATA;
  }

  errno = 0;
  char* end_ptr = nullptr;
  uint64_t mask = std::strtoull(trimmed_line.c_str(), &end_ptr, 16);
  if (end_ptr != trimmed_line.c_str() + trimmed_line.size() || errno == ERANGE) {
    return RSMI_STATUS_UNEXPECTED_DATA;
  }

  // No slot-count ceiling: the number of published slots is a runtime
  // property of the driver, so every set bit in the mask is honored.
  for (uint32_t bit = 0; bit < 64; ++bit) {
    if (mask & (UINT64_C(1) << bit)) {
      out_slots->push_back(bit);
    }
  }
  return RSMI_STATUS_SUCCESS;
}

// A "node_"-prefixed field is node-wide (shared across every GPU on the
// board) rather than per-GPU; the driver marks these with this prefix in
// app_modes/. See is_primary_gpu() in the anonymous namespace above for the
// primary-GPU check that gates visibility/writability of these fields.
constexpr char kNodeScopedFieldPrefix[] = "node_";

bool is_node_scoped_field(const std::string& name) {
  return name.rfind(kNodeScopedFieldPrefix, 0) == 0;
}

bool is_ampp_uncommitted_slot_errno(int err) { return err == EIO; }

bool is_safe_ampp_profile_name(const std::string& name, size_t max_bytes) {
  if (name.empty() || name.size() >= max_bytes) {
    return false;
  }
  for (char c : name) {
    const bool is_ascii_alnum =
        (((c >= '0') && (c <= '9')) || ((c >= 'a') && (c <= 'z')) || ((c >= 'A') && (c <= 'Z')));
    const bool is_allowed = (is_ascii_alnum || (c == '_') || (c == '-'));
    if (!is_allowed) {
      return false;
    }
  }
  return true;
}

std::vector<std::string> resolve_ampp_profile_display_names(
    const std::vector<std::string>& directory_names, const std::vector<std::string>& raw_names) {
  std::unordered_map<std::string, uint32_t> occurrences;
  for (const auto& name : raw_names) {
    if (!name.empty()) ++occurrences[name];
  }
  // A raw name colliding with ANY profile's directory name (not just
  // another raw name) must also fall back -- otherwise two different
  // profiles could resolve to the same display name (one by raw name,
  // the other by directory-name fallback), making resolve_ampp_profile_dir's
  // first-match lookup ambiguous between them.
  const std::unordered_set<std::string> directory_name_set(directory_names.begin(),
                                                           directory_names.end());

  std::vector<std::string> display_names;
  display_names.reserve(directory_names.size());
  for (size_t i = 0; i < directory_names.size(); ++i) {
    const std::string& raw_name = i < raw_names.size() ? raw_names[i] : std::string();
    // A raw name shaped like "profile_<N>" is rejected even if no such
    // directory exists yet -- otherwise it could later collide with a
    // real profile_<N> slot, or with resolve_ampp_profile_dir()'s own
    // fast path for a literal directory-name lookup.
    uint32_t unused_index = 0;
    const bool usable = !raw_name.empty() && occurrences[raw_name] == 1 &&
                        directory_name_set.count(raw_name) == 0 &&
                        !parse_profile_index(raw_name, &unused_index) &&
                        is_safe_ampp_profile_name(raw_name, RSMI_AMPP_MAX_STRING_LENGTH);
    display_names.push_back(usable ? raw_name : directory_names[i]);
  }
  return display_names;
}

}  // namespace amd::smi

rsmi_status_t rsmi_dev_ampp_profiles_get(uint32_t dv_ind, char version[RSMI_AMPP_MAX_STRING_LENGTH],
                                         uint32_t* num_profiles, rsmi_ampp_profile_t* profiles) {
  TRY std::ostringstream ss;
  ss << __PRETTY_FUNCTION__ << "| ======= start =======, dv_ind=" << dv_ind;
  LOG_TRACE(ss);

  if (num_profiles == nullptr) {
    return RSMI_STATUS_INVALID_ARGS;
  }

  CHK_SUPPORT_NAME_ONLY(num_profiles)

  DEVICE_MUTEX

  std::string root = dev->get_ampp_root_path();
  if (!app_modes_supported(root)) {
    return RSMI_STATUS_NOT_SUPPORTED;
  }

  if (version != nullptr) {
    std::string abi_version_str;
    version[0] = '\0';
    rsmi_status_t abi_status = read_profile_abi(root, &abi_version_str);
    if (abi_status != RSMI_STATUS_SUCCESS && abi_status != RSMI_STATUS_NO_DATA) {
      return abi_status;
    }
    if (abi_status == RSMI_STATUS_SUCCESS) {
      snprintf(version, RSMI_AMPP_MAX_STRING_LENGTH, "%s", abi_version_str.c_str());
    }
  }

  uint32_t active_index = 0;
  std::string active_line;
  rsmi_status_t active_status = read_sysfs_line(root + "active_profile", &active_line);
  if (active_status != RSMI_STATUS_SUCCESS) return active_status;
  if (!parse_active_profile(active_line, &active_index)) {
    return RSMI_STATUS_UNEXPECTED_DATA;
  }

  std::vector<uint32_t> writable_slots;
  rsmi_status_t writable_slots_ret = read_writable_slots(root, &writable_slots);
  if (writable_slots_ret != RSMI_STATUS_SUCCESS) {
    return writable_slots_ret;
  }
  rsmi_status_t enumerate_status = RSMI_STATUS_SUCCESS;
  std::vector<AmppProfileInternal> found = enumerate_profiles(root, &enumerate_status);
  if (enumerate_status != RSMI_STATUS_SUCCESS) return enumerate_status;

  const uint32_t required = static_cast<uint32_t>(found.size());

  if (profiles == nullptr) {
    *num_profiles = required;
    return RSMI_STATUS_SUCCESS;
  }

  const uint32_t capacity = *num_profiles;
  *num_profiles = required;
  if (capacity < required) {
    return RSMI_STATUS_OUT_OF_RESOURCES;
  }

  const bool primary = is_primary_gpu(dv_ind);

  for (uint32_t i = 0; i < required; ++i) {
    rsmi_ampp_profile_t& p = profiles[i];
    memset(&p, 0, sizeof(p));
    snprintf(p.name, sizeof(p.name), "%s", found[i].display_name.c_str());
    p.index = found[i].index;
    p.is_active = (found[i].index == active_index);
    p.is_writable = is_writable_slot(writable_slots, found[i].index);

    if (p.is_writable) {
      // Only a writable custom slot can be "uncommitted" -- probing costs
      // a directory listing plus a field read, so it is scoped to just
      // these slots rather than every profile.
      rsmi_status_t field_names_status = RSMI_STATUS_SUCCESS;
      std::vector<std::string> field_names =
          enumerate_field_names(root + found[i].dir_name, &field_names_status);
      if (field_names_status != RSMI_STATUS_SUCCESS) return field_names_status;
      // Match rsmi_dev_ampp_fields_get()'s node-scope filtering so both
      // agree on which field the probe below reads first.
      if (!primary) {
        field_names.erase(
            std::remove_if(field_names.begin(), field_names.end(), amd::smi::is_node_scoped_field),
            field_names.end());
      }
      bool configured = false;
      rsmi_status_t probe_status =
          probe_slot_configured(root + found[i].dir_name, field_names, &configured);
      if (probe_status != RSMI_STATUS_SUCCESS) return probe_status;
      p.is_configured = configured;
    } else {
      // A driver-authored / PMFW-default profile is expected to always
      // have its full field set already committed.
      p.is_configured = true;
    }
  }

  return RSMI_STATUS_SUCCESS;
  CATCH
}

rsmi_status_t rsmi_dev_ampp_fields_get(uint32_t dv_ind, const char* profile_name,
                                       uint32_t* num_fields, rsmi_ampp_field_t* fields) {
  TRY std::ostringstream ss;
  ss << __PRETTY_FUNCTION__ << "| ======= start =======, dv_ind=" << dv_ind;
  LOG_TRACE(ss);

  if (profile_name == nullptr || num_fields == nullptr) {
    return RSMI_STATUS_INVALID_ARGS;
  }

  CHK_SUPPORT_NAME_ONLY(num_fields)

  DEVICE_MUTEX

  std::string root;
  uint32_t index = 0;
  std::string dir_name;
  rsmi_status_t resolve_ret = resolve_ampp_profile_dir(dev, profile_name, &root, &index, &dir_name);
  if (resolve_ret != RSMI_STATUS_SUCCESS) {
    return resolve_ret;
  }

  std::string profile_dir = root + dir_name;

  rsmi_status_t enumerate_status = RSMI_STATUS_SUCCESS;
  std::vector<std::string> field_names = enumerate_field_names(profile_dir, &enumerate_status);
  if (enumerate_status != RSMI_STATUS_SUCCESS) return enumerate_status;

  if (!is_primary_gpu(dv_ind)) {
    field_names.erase(
        std::remove_if(field_names.begin(), field_names.end(), amd::smi::is_node_scoped_field),
        field_names.end());
  }

  std::vector<uint32_t> writable_slots;
  rsmi_status_t writable_slots_ret = read_writable_slots(root, &writable_slots);
  if (writable_slots_ret != RSMI_STATUS_SUCCESS) {
    return writable_slots_ret;
  }
  const bool writable = is_writable_slot(writable_slots, index);

  if (writable) {
    // Shares probe_slot_configured() with rsmi_dev_ampp_profiles_get() so
    // both agree on exactly the same errno classification -- a writable
    // slot's field files always exist once published, but reading them
    // only succeeds once the slot has actually had a recipe committed
    // (confirmed on real hardware to be independent of whether this slot
    // is the currently active profile).
    bool configured = false;
    rsmi_status_t probe_status = probe_slot_configured(profile_dir, field_names, &configured);
    if (probe_status != RSMI_STATUS_SUCCESS) return probe_status;
    if (!configured) {
      *num_fields = 0;
      return RSMI_STATUS_NO_DATA;
    }
  } else if (field_names.empty()) {
    // A driver-authored / PMFW-default profile is expected to always have
    // its full field set.
    return RSMI_STATUS_INVALID_ARGS;
  }

  const uint32_t required = static_cast<uint32_t>(field_names.size());

  if (fields == nullptr) {
    *num_fields = required;
    return RSMI_STATUS_SUCCESS;
  }

  const uint32_t capacity = *num_fields;
  *num_fields = required;
  if (capacity < required) {
    return RSMI_STATUS_OUT_OF_RESOURCES;
  }

  // Zero the whole output range up front so a failure partway through the
  // fill loop below never leaves caller-visible entries holding stale data
  // from a previous call.
  memset(fields, 0, sizeof(*fields) * required);

  for (uint32_t i = 0; i < required; ++i) {
    rsmi_ampp_field_t& f = fields[i];
    snprintf(f.name, sizeof(f.name), "%s", field_names[i].c_str());

    std::string content;
    rsmi_status_t field_status = read_sysfs_line(profile_dir + "/" + field_names[i], &content);
    if (field_status != RSMI_STATUS_SUCCESS) return field_status;
    std::string unit;
    if (!parse_field_content(content, &f.value, &unit)) {
      return RSMI_STATUS_UNEXPECTED_DATA;
    }
    snprintf(f.unit, sizeof(f.unit), "%s", unit.c_str());

    std::string min_line, max_line;
    rsmi_status_t min_status = read_sysfs_line(root + "limits/min/" + field_names[i], &min_line);
    rsmi_status_t max_status = read_sysfs_line(root + "limits/max/" + field_names[i], &max_line);
    if (min_status != RSMI_STATUS_SUCCESS && min_status != RSMI_STATUS_NO_DATA) {
      return min_status;
    }
    if (max_status != RSMI_STATUS_SUCCESS && max_status != RSMI_STATUS_NO_DATA) {
      return max_status;
    }
    bool has_min = min_status == RSMI_STATUS_SUCCESS;
    bool has_max = max_status == RSMI_STATUS_SUCCESS;
    if (has_min) {
      std::string unused_unit;
      if (!parse_field_content(min_line, &f.limit_min, &unused_unit)) {
        return RSMI_STATUS_UNEXPECTED_DATA;
      }
    }
    if (has_max) {
      std::string unused_unit;
      if (!parse_field_content(max_line, &f.limit_max, &unused_unit)) {
        return RSMI_STATUS_UNEXPECTED_DATA;
      }
    }
    f.has_limits = has_min && has_max;
  }

  return RSMI_STATUS_SUCCESS;
  CATCH
}

rsmi_status_t rsmi_dev_ampp_profile_activate(uint32_t dv_ind, const char* profile_name) {
  TRY std::ostringstream ss;
  ss << __PRETTY_FUNCTION__ << "| ======= start =======, dv_ind=" << dv_ind;
  LOG_TRACE(ss);

  if (profile_name == nullptr) {
    return RSMI_STATUS_INVALID_ARGS;
  }

  CHK_SUPPORT_NAME_ONLY(profile_name)

  DEVICE_MUTEX

  std::string root;
  uint32_t index = 0;
  rsmi_status_t resolve_ret = resolve_ampp_profile_dir(dev, profile_name, &root, &index);
  if (resolve_ret != RSMI_STATUS_SUCCESS) {
    return resolve_ret;
  }

  return write_sysfs_value(root + "active_profile", std::to_string(index));
  CATCH
}

rsmi_status_t rsmi_dev_ampp_profile_configure(uint32_t dv_ind, const char* profile_name,
                                              const rsmi_ampp_field_t* fields,
                                              uint32_t num_fields) {
  TRY std::ostringstream ss;
  ss << __PRETTY_FUNCTION__ << "| ======= start =======, dv_ind=" << dv_ind;
  LOG_TRACE(ss);

  if (profile_name == nullptr) {
    return RSMI_STATUS_INVALID_ARGS;
  }

  CHK_SUPPORT_NAME_ONLY(profile_name)

  DEVICE_MUTEX

  std::string root;
  uint32_t index = 0;
  rsmi_status_t resolve_ret = resolve_ampp_profile_dir(dev, profile_name, &root, &index);
  if (resolve_ret != RSMI_STATUS_SUCCESS) {
    return resolve_ret;
  }

  // The driver's config/commit rejects with -EINVAL if config/profile was
  // never set for this attempt, or if no field was ever staged for this
  // attempt -- it does not fall back to "pull everything from the active
  // profile" the way an empty commit might suggest. Defensively require at
  // least one field before doing any sysfs I/O at all, so callers get a
  // clear RSMI_STATUS_INVALID_ARGS instead of an uninterpreted kernel
  // -EINVAL bubbling up from the commit write below. (config/profile is
  // always written by this function immediately before staging, so that
  // half of the driver's precondition is unconditionally satisfied here.)
  if (fields == nullptr || num_fields == 0) {
    return RSMI_STATUS_INVALID_ARGS;
  }

  std::vector<uint32_t> writable_slots;
  rsmi_status_t writable_slots_ret = read_writable_slots(root, &writable_slots);
  if (writable_slots_ret != RSMI_STATUS_SUCCESS) {
    return writable_slots_ret;
  }
  if (!is_writable_slot(writable_slots, index)) {
    return RSMI_STATUS_NOT_SUPPORTED;
  }

  // Validate requested field names against whatever fields the driver
  // currently recognizes for staging (config/<field> mirrors the field
  // set of a fully-configured profile of this generation).
  rsmi_status_t enumerate_status = RSMI_STATUS_SUCCESS;
  std::vector<std::string> stageable_fields =
      enumerate_field_names(root + "config", &enumerate_status);
  if (enumerate_status != RSMI_STATUS_SUCCESS) return enumerate_status;
  // config/ also contains non-field control files; filter those out.
  auto is_control_file = [](const std::string& name) {
    return name == "profile" || name == "writable_profile_mask" || name == "commit";
  };

  // node_-scoped fields only belong to the primary GPU (see
  // amd::smi::is_node_scoped_field); on any other GPU they are not a
  // recognized field for this profile, same as an unknown name. Matching
  // is case-insensitive (see iequals_ascii()), so the node-scope check
  // below runs against the real (as-enumerated, always correctly
  // cased) name, not the caller's input -- otherwise a caller typing e.g.
  // "NODE_POWER_LIMIT" would bypass the primary-GPU gate entirely.
  const bool primary = is_primary_gpu(dv_ind);
  auto resolve_stageable_field = [&](const std::string& name) -> const std::string* {
    // An exact-case match wins over an earlier case-variant of the same name.
    const std::string* match = nullptr;
    for (const auto& f : stageable_fields) {
      if (is_control_file(f) || !iequals_ascii(f, name)) {
        continue;
      }
      if (f == name) {
        match = &f;
        break;
      }
      if (match == nullptr) {
        match = &f;
      }
    }
    if ((match != nullptr) && !primary && amd::smi::is_node_scoped_field(*match)) {
      return nullptr;
    }
    return match;
  };

  std::vector<std::string> canonical_names(num_fields);
  for (uint32_t i = 0; i < num_fields; ++i) {
    std::string name(fields[i].name, strnlen(fields[i].name, sizeof(fields[i].name)));
    const std::string* canonical = resolve_stageable_field(name);
    if (canonical == nullptr) {
      return RSMI_STATUS_INVALID_ARGS;
    }
    canonical_names[i] = *canonical;
  }

  // Select the target slot.
  rsmi_status_t write_status = write_sysfs_value(root + "config/profile", std::to_string(index));
  if (write_status != RSMI_STATUS_SUCCESS) return write_status;

  // Stage only the fields the caller asked for -- partial staging is
  // intentional; do not force-write the full field set (the driver
  // resolves any unset fields from the active profile or this slot's
  // last-committed values). Written through the real field
  // name resolved above, not the caller's possibly-differently-cased input.
  for (uint32_t i = 0; i < num_fields; ++i) {
    std::string field_path = root + "config/" + canonical_names[i];
    write_status = write_sysfs_value(field_path, std::to_string(fields[i].value));
    if (write_status != RSMI_STATUS_SUCCESS) return write_status;
  }

  // Commit.
  return write_sysfs_value(root + "config/commit", "1");
  CATCH
}
