// Copyright Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// Build-internal helper exposed with real linkage (namespace amd::smi, not
// an anonymous namespace) purely so gtest can exercise the pure-parsing
// logic directly, without any sysfs I/O, root privileges, or mock-sysfs
// overlay -- mirroring the precedent set by
// amd::smi::translate_header_to_flag_version in rocm_smi_gpu_metrics.cc /
// dynamic_metrics_test.cc. Not part of the public amdsmi.h or rocm_smi.h API.

#ifndef ROCM_SMI_INCLUDE_ROCM_SMI_ROCM_SMI_AMPP_H_
#define ROCM_SMI_INCLUDE_ROCM_SMI_ROCM_SMI_AMPP_H_

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include "rocm_smi/rocm_smi.h"

namespace amd::smi {

// Parses the trimmed content of app_modes/config/writable_profile_mask (e.g.
// "0xe0") into the set of writable slot indices its set bits designate
// (bit N set => slot N writable). Pure string parsing -- no filesystem I/O
// -- so it can be unit-tested directly with arbitrary (including
// malformed/adversarial) input.
//
// The slot count is discovered at runtime, so no slot-count ceiling is
// imposed here: any bit the driver sets within the 64-bit mask is honored,
// letting a future driver publish more than today's 8 slots without an
// amdsmi rebuild. config/writable_profile_mask is still not trusted blindly --
// syntactically malformed content returns RSMI_STATUS_UNEXPECTED_DATA
// instead of being silently truncated, matching the convention used
// elsewhere in this codebase for malformed sysfs numeric content.
//
// @param[in]  trimmed_line Whitespace-trimmed content of
//             config/writable_profile_mask. An empty string yields an empty
//             *out_slots and RSMI_STATUS_SUCCESS (treated as "nothing
//             writable", not a parse error).
// @param[out] out_slots Cleared, then filled in ascending order with the
//             slot indices whose bit is set in the mask on success.
// @retval RSMI_STATUS_SUCCESS on a well-formed (possibly empty) mask.
// @retval RSMI_STATUS_UNEXPECTED_DATA if the content does not parse as a
//         "0x"-prefixed hex value or overflows a 64-bit unsigned value.
rsmi_status_t parse_ampp_writable_slot_mask(const std::string& trimmed_line,
                                            std::vector<uint32_t>* out_slots);

// True if |name| is a "node_"-prefixed field -- node-wide/shared across every
// GPU on the board rather than per-GPU (see is_primary_gpu() in
// rocm_smi_ampp.cc, which gates visibility/writability of these fields on
// non-primary GPUs). Pure string comparison, exposed the same way as
// parse_ampp_writable_slot_mask above so it can be unit-tested directly.
bool is_node_scoped_field(const std::string& name);

// True if |name| is safe to surface verbatim as an AMPP profile's display
// name: valid, non-overlong UTF-8, free of ASCII control characters, and
// no more than max_bytes - 1 bytes (room for a NUL terminator) -- so it can
// round-trip through a fixed-size char[max_bytes] buffer (snprintf())
// without being truncated mid-codepoint, decode cleanly in Python
// (amdsmi_interface.py's .decode("utf-8") never raises), and never contain
// a byte str.splitlines() treats as a line boundary the way it does "\n"
// (e.g. VT 0x0B, FF 0x0C), which would otherwise corrupt the CLI logger's
// line-oriented rendering. Pure predicate -- no filesystem I/O -- exposed
// the same way as parse_ampp_writable_slot_mask above so it can be
// unit-tested directly with adversarial input.
bool is_safe_ampp_profile_name(const std::string& name, size_t max_bytes);

// Resolves the readable display name for each profile_N directory
// enumerated under app_modes/: the raw name (raw_names[i])
// is used as-is when non-empty, unique across the whole set, not equal to
// any profile's directory name, and is_safe_ampp_profile_name() (above);
// otherwise the directory name (directory_names[i], e.g. "profile_2") is
// used as a fallback. The directory-name check prevents two different
// profiles from resolving to the same display name (one via its raw name,
// the other via its own directory-name fallback), which would make
// name-based lookup ambiguous. Pure string logic -- no filesystem I/O --
// exposed the same way as parse_ampp_writable_slot_mask above so it can be
// unit-tested directly.
//
// @param[in] directory_names Directory name of each profile (e.g.
//            "profile_0"), in the same order as raw_names.
// @param[in] raw_names Trimmed content of each profile's "name" file, or
//            an empty string if that profile has no "name" file.
// @return One display name per input profile, in the same order.
std::vector<std::string> resolve_ampp_profile_display_names(
    const std::vector<std::string>& directory_names, const std::vector<std::string>& raw_names);

// True if |err| is the errno the driver returns when reading a profile_N/
// field value file whose slot has never actually had a recipe committed to
// it (config/profile + a field + config/commit). Field *files* always
// exist once a profile_N/ directory is published -- the driver does not
// expose a dedicated "has this been committed" flag -- so this is the only
// way to tell a writable slot that merely looks configured (its field
// files exist) apart from one that has genuinely been committed and is
// readable. Confirmed against real hardware: a committed slot's fields
// stay readable regardless of whether it is the currently active profile;
// an uncommitted slot's fields return -EIO regardless of active state
// either. Pure predicate -- no filesystem I/O -- exposed the same way as
// parse_ampp_writable_slot_mask above so it can be unit-tested directly.
bool is_ampp_uncommitted_slot_errno(int err);

}  // namespace amd::smi

#endif  // ROCM_SMI_INCLUDE_ROCM_SMI_ROCM_SMI_AMPP_H_
