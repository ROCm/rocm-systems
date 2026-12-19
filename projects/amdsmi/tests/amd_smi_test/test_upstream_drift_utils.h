// Copyright Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// Shared parts of the tests that compare a file copied into this repository with its upstream
// original (for example a Linux kernel header), so a change upstream is noticed here instead of by
// a user.
//
// A test describes the file with an UpstreamSource, gets the original with FetchUpstream(), and
// compares the definitions it relies on, using the readers below. When upstream cannot be fetched,
// or returns something that is not the file, the test reports UNVERIFIED with the reason
// (ReportUnableToVerify) and passes, so an outage does not fail unrelated changes. The original is
// fetched from `url`, then `fallback_url`, with the first of curl, wget and python3 found on PATH,
// one attempt each and no retry. The environment variable named by `local_file_env` supplies a
// local copy instead; a copy that cannot be used fails the test.

#ifndef TESTS_AMD_SMI_TEST_TEST_UPSTREAM_DRIFT_UTILS_H_
#define TESTS_AMD_SMI_TEST_TEST_UPSTREAM_DRIFT_UTILS_H_

#include <cstddef>
#include <istream>
#include <map>
#include <string>

namespace amd::smi::testing {

// A file copied into this repository, and the upstream original it is compared with.
struct UpstreamSource {
  const char* file;                       // name used in messages, e.g. "kfd_ioctl.h"
  const char* url;                        // the original's raw text, tried first
  const char* fallback_url;               // the same text, tried when `url` fails
  const char* history_feed_url;           // Atom feed of the commits that changed it, newest first
  const char* local_file_env;             // environment variable naming a local copy to use instead
  const char* last_verified_commit;       // upstream commit that last changed it when last compared
  const char* last_verified_commit_date;  // that commit's day, YYYY-MM-DD
  const char* last_verified_on;           // the day of that comparison, YYYY-MM-DD
  // Text that identifies the original, such as its include guard. A fetch containing none of it is
  // not the file (a proxy or login page) and counts as failed. List lines that identify the file,
  // not the definitions a test compares, or a change upstream would read as a failed fetch.
  const char* const* expected_text;
  size_t expected_text_count;
};

struct FetchResult {
  std::string text;
  std::string unable_reason;    // empty when text was obtained
  std::string source;           // where text came from, for verbose output
  std::string upstream_commit;  // "<sha> (<date>)" of the newest commit that changed it, when read
  bool local_file_failed = false;  // the copy named by local_file_env could not be used
};

// Fetches the original once per process; every comparison of the same source shares the result.
// A failed download leaves the comparison UNVERIFIED, but a local copy named by local_file_env
// that is missing, empty or not the file fails each test that fetches it: it was asked for.
const FetchResult& FetchUpstream(const UpstreamSource& source);

// A test that can download (reach the network) has this in its name, such as
// KFD_EVENT_FMT__NETWORK__MatchesMainlineKernelHeader, so an offline run can leave it out with
// --gtest_filter='-*__NETWORK__*'. A download from a test without it fails that test.
constexpr const char* kNetworkTestTag = "__NETWORK__";

// Whether downloads are faked (a test's own curl first on PATH), so a test without
// kNetworkTestTag may run them. Set it for one scope with
// ScopedOverride<bool>(DownloadsFaked, SetDownloadsFaked, true) from test_fixture_utils.h.
bool DownloadsFaked();
void SetDownloadsFaked(bool faked);

// Why the running test may not download `url`, or empty when it may: its name has
// kNetworkTestTag, downloads are faked, or no test is running.
std::string NetworkUseRefusal(const std::string& url);

// Where `fetch` came from, its newest upstream commit and the commit last verified, plus a note
// when upstream has moved on since.
std::string UpstreamRecord(const UpstreamSource& source, const FetchResult& fetch);

// Prints why `what` could not be compared; the test then passes.
void ReportUnableToVerify(const UpstreamSource& source, const std::string& what,
                          const std::string& reason);

// What to do when a drift test fails. `what_to_copy` is the first thing to update; `follow_up` is
// any further numbered steps, starting at "  3.", each on its own line, or empty.
std::string UpstreamRefreshSteps(const UpstreamSource& source, const std::string& what_to_copy,
                                 const std::string& follow_up);

// Reading C headers. Comments are dropped, and line breaks and runs of whitespace outside string
// literals are collapsed to one space, so reformatting does not read as a change. Spaces inside a
// "..." literal are kept, as they are part of what a format string prints.

// An enum as {entry name -> value}, e.g. {"KFD_SMI_EVENT_VMFAULT", 1}.
using EnumValues = std::map<std::string, long>;

std::string CollapseSpaces(const std::string& s);

// A #define that starts on `line` and continues over backslash-ended lines read from `in`, as one
// line.
std::string JoinContinuedLines(std::istream& in, std::string line);

// One enum, e.g. "enum kfd_smi_event { ... };". An entry without "= value" is the previous value
// plus one, as in C; a value that is not a plain integer is reported as such by
// DescribeEnumDifferences(). Empty when the enum is not found.
EnumValues ParseEnum(const std::string& header, const std::string& name);

// What differs between two copies of an enum, one line per entry ("removed upstream", "changed" or
// "added upstream", `library` being this repository's copy); empty when they are the same.
std::string DescribeEnumDifferences(const EnumValues& library, const EnumValues& upstream);

// "#define NAME ..." with its continuation lines, normalized; empty when NAME is not defined.
std::string ExtractDefine(const std::string& text, const std::string& name);

// "struct NAME { ... };", normalized; empty when it is not defined.
std::string ExtractStruct(const std::string& text, const std::string& name);

}  // namespace amd::smi::testing

#endif  // TESTS_AMD_SMI_TEST_TEST_UPSTREAM_DRIFT_UTILS_H_
