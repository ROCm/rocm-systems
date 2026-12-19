// Copyright Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#include "test_upstream_drift_utils.h"

#include <fcntl.h>
#include <gtest/gtest.h>
#include <poll.h>
#include <spawn.h>
#include <sys/wait.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <climits>
#include <csignal>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <sstream>
#include <string_view>
#include <utility>
#include <vector>

#include "amd_smi/impl/amd_smi_utils.h"
#include "rocm_smi/rocm_smi_utils.h"
#include "test_common.h"

extern char** environ;

namespace amd::smi::testing {

namespace {

struct DownloadTool {
  std::string name;
  std::vector<std::string> argv;  // run directly, never through a shell
};

struct CommandResult {
  bool started = false;
  bool timed_out = false;  // killed after kDownloadTimeoutSeconds
  int status = 0;          // as returned by waitpid(); 0 on success
  std::string output;      // the body on success; the tool's error text, or why it did not start
};

constexpr size_t kDownloadChunkSize = 4096;
constexpr int kConnectTimeoutSeconds = 5;  // how long curl waits to connect
// The most one download may take. curl enforces it itself (--max-time); wget and python only
// time out each read, so RunCommand() kills any tool still running after this long.
constexpr int kDownloadTimeoutSeconds = 25;
constexpr size_t kShaLength = 40;

// Identifies the python3 fallback to the server. git.kernel.org answers 403 to urllib's default
// User-Agent; curl and wget send their own, which it accepts.
constexpr const char* kUserAgent =
    "amd-smi-lib-tests (upstream drift check; +https://github.com/ROCm/rocm-systems)";

// python3 fallback: argv[1] is the URL, argv[2] the timeout and argv[3] the User-Agent; refuses a
// redirect off https.
constexpr const char* kPythonFetchScript =
    "import sys, urllib.request\n"
    "req = urllib.request.Request(sys.argv[1], headers={'User-Agent': sys.argv[3]})\n"
    "r = urllib.request.urlopen(req, timeout=float(sys.argv[2]))\n"
    "if not r.geturl().startswith('https://'):\n"
    "    sys.exit('redirected to a non-https URL: ' + r.geturl())\n"
    "sys.stdout.write(r.read().decode())\n";

// Stands in for a value that is not a plain integer, so a comparison reports it instead of
// quietly reading a wrong number.
constexpr long kUnreadableValue = LONG_MIN;

// strtol base 0: "0x10" is read as hex and "16" as decimal, as in C source.
constexpr int kAutoDetectBase = 0;

bool OnPath(const std::string& tool) {
  const char* path = std::getenv("PATH");
  std::istringstream dirs(path != nullptr ? path : "");
  std::string dir;
  while (std::getline(dirs, dir, ':')) {
    if (!dir.empty() && access((dir + "/" + tool).c_str(), X_OK) == 0) {
      return true;
    }
  }
  return false;
}

// Runs argv[0] (found on PATH) directly with no shell, stdin from /dev/null and stderr merged
// into the captured output. Kills it if it runs longer than kDownloadTimeoutSeconds.
CommandResult RunCommand(const std::vector<std::string>& argv) {
  CommandResult result;
  int fds[2];
  if (pipe2(fds, O_CLOEXEC) != 0) {
    result.output = std::strerror(errno);
    return result;
  }
  posix_spawn_file_actions_t actions;
  posix_spawn_file_actions_init(&actions);
  posix_spawn_file_actions_addopen(&actions, STDIN_FILENO, "/dev/null", O_RDONLY, 0);
  posix_spawn_file_actions_adddup2(&actions, fds[1], STDOUT_FILENO);
  posix_spawn_file_actions_adddup2(&actions, fds[1], STDERR_FILENO);

  std::vector<char*> args;
  for (const std::string& arg : argv) {
    args.push_back(const_cast<char*>(arg.c_str()));  // posix_spawnp does not modify it
  }
  args.push_back(nullptr);

  pid_t pid = 0;
  const int spawn_error = posix_spawnp(&pid, args[0], &actions, nullptr, args.data(), environ);
  posix_spawn_file_actions_destroy(&actions);
  close(fds[1]);  // the child holds the only write end now
  if (spawn_error != 0) {
    close(fds[0]);
    result.output = std::strerror(spawn_error);
    return result;
  }

  result.started = true;
  const auto deadline =
      std::chrono::steady_clock::now() + std::chrono::seconds(kDownloadTimeoutSeconds);
  char buf[kDownloadChunkSize];
  for (;;) {
    const auto left = std::chrono::duration_cast<std::chrono::milliseconds>(
                          deadline - std::chrono::steady_clock::now())
                          .count();
    if (left <= 0) {
      result.timed_out = true;
      kill(pid, SIGKILL);
      break;
    }
    pollfd output_ready = {fds[0], POLLIN, 0};
    const int polled = poll(&output_ready, 1, static_cast<int>(left));
    if (polled == 0 || (polled < 0 && errno == EINTR)) {
      continue;  // the deadline check above decides whether to keep waiting
    }
    if (polled < 0) {
      break;
    }
    const ssize_t n = read(fds[0], buf, sizeof(buf));
    if (n > 0) {
      result.output.append(buf, static_cast<size_t>(n));
    } else if (n == 0 || errno != EINTR) {
      break;
    }
  }
  close(fds[0]);
  while (waitpid(pid, &result.status, 0) < 0) {
    if (errno != EINTR) {
      result.status = -1;
      break;
    }
  }
  return result;
}

// A python traceback ends with the exception, so the last line is the useful one.
std::string LastLine(std::string text) {
  while (!text.empty() && text.back() == '\n') {
    text.pop_back();
  }
  const size_t last_newline = text.find_last_of('\n');
  return last_newline == std::string::npos ? text : text.substr(last_newline + 1);
}

// A fetch that failed: there is no text and no upstream commit.
FetchResult FetchFailed(std::string reason) {
  FetchResult result;
  result.unable_reason = std::move(reason);
  return result;
}

// Text read from `where`. The caller sets upstream_commit when it looks the commit up.
FetchResult Fetched(std::string text, std::string where) {
  FetchResult result;
  result.text = std::move(text);
  result.source = std::move(where);
  return result;
}

// Downloads `url` with the first of curl, wget and python3 on PATH, or says why it could not.
FetchResult FetchUrl(const std::string& url) {
  // Quiet modes print only errors, and stderr joins the output, so a failure keeps its reason.
  // https only: curl and python3 refuse a redirect to http; wget (whose --https-only affects only
  // recursive downloads) follows none, which is enough because the URL does not redirect.
  const std::string connect_timeout = std::to_string(kConnectTimeoutSeconds);
  const std::string timeout = std::to_string(kDownloadTimeoutSeconds);
  const std::vector<DownloadTool> kTools = {
      {"curl",
       {"curl", "-fsSL", "--proto", "=https", "--proto-redir", "=https", "--connect-timeout",
        connect_timeout, "--max-time", timeout, url}},
      {"wget",
       {"wget", "-q", "-O", "-", "--max-redirect=0", "--timeout=" + timeout, "--tries=1", url}},
      {"python3", {"python3", "-c", kPythonFetchScript, url, timeout, kUserAgent}},
  };
  const DownloadTool* tool = nullptr;
  for (const DownloadTool& candidate : kTools) {
    if (OnPath(candidate.name)) {
      tool = &candidate;
      break;
    }
  }
  if (tool == nullptr) {
    return FetchFailed("no download tool on PATH (tried curl, wget, python3)");
  }
  // Fails the test, not only the fetch: a failed fetch would pass as UNVERIFIED.
  if (const std::string refusal = NetworkUseRefusal(url); !refusal.empty()) {
    ADD_FAILURE() << refusal;
    return FetchFailed(refusal);
  }
  // stderr is unbuffered, so this shows while the download runs.
  std::cerr << "[  FETCHING  ] " << url << " with " << tool->name << " (up to "
            << kDownloadTimeoutSeconds << " s)\n";
  const CommandResult attempt = RunCommand(tool->argv);
  if (!attempt.started) {
    return FetchFailed("could not start " + tool->name + ": " + attempt.output);
  }
  if (attempt.timed_out) {
    return FetchFailed(tool->name + " did not finish within " +
                       std::to_string(kDownloadTimeoutSeconds) + " s");
  }
  if (attempt.status != 0) {
    std::string reason =
        tool->name + " exited with status " +
        std::to_string(WIFEXITED(attempt.status) ? WEXITSTATUS(attempt.status) : attempt.status);
    const std::string error_line = LastLine(attempt.output);
    if (!error_line.empty()) {
      reason += ": " + error_line;
    }
    return FetchFailed(reason);
  }
  const std::string& out = attempt.output;
  return Fetched(out, url + " (via " + tool->name + ")");
}

// The text between the first `open` and the next `close` after it, or "".
std::string TextBetween(const std::string& text, const std::string& open,
                        const std::string& close) {
  const size_t start = text.find(open);
  if (start == std::string::npos) {
    return "";
  }
  const size_t end = text.find(close, start + open.size());
  if (end == std::string::npos) {
    return "";
  }
  return text.substr(start + open.size(), end - start - open.size());
}

// The newest commit that changed the file, as "<sha> (<date>)", from the source's feed of the
// file's history, or "unknown (...)". Informational: no comparison depends on it.
std::string LatestUpstreamCommit(const UpstreamSource& source) {
  const FetchResult feed = FetchUrl(source.history_feed_url);
  if (!feed.unable_reason.empty()) {
    return "unknown (" + feed.unable_reason + ")";
  }
  const std::string entry = TextBetween(feed.text, "<entry>", "</entry>");
  const std::string sha = TextBetween(entry, "urn:sha1:", "<");
  const std::string date = TextBetween(entry, "<updated>", "T");
  if (sha.size() != kShaLength || date.empty()) {
    return "unknown (unexpected feed format)";
  }
  return sha + " (" + date + ")";
}

// `fetched`, or a failed fetch when its text contains none of the source's expected text. `what`
// names the text in the reason, such as "the download" or "file /path".
FetchResult RequireExpectedText(FetchResult fetched, const UpstreamSource& source,
                                const std::string& what) {
  if (!fetched.unable_reason.empty() || source.expected_text_count == 0) {
    return fetched;
  }
  std::string listed;
  for (size_t i = 0; i < source.expected_text_count; ++i) {
    if (fetched.text.find(source.expected_text[i]) != std::string::npos) {
      return fetched;
    }
    listed += std::string(i == 0 ? "" : ", ") + "\"" + source.expected_text[i] + "\"";
  }
  return FetchFailed(what + " contains none of " + listed + ", so it is not " + source.file +
                     " (a proxy or login page?)");
}

FetchResult Fetch(const UpstreamSource& source) {
  if (const char* local = std::getenv(source.local_file_env)) {
    const std::string where = std::string("file ") + local;
    std::string text = ReadTextFile(local);
    FetchResult result =
        text.empty()
            ? FetchFailed(std::string(source.local_file_env) + "=" + local + " is missing or empty")
            : RequireExpectedText(Fetched(text, where), source, where);
    result.local_file_failed = !result.unable_reason.empty();
    if (!result.local_file_failed) {
      result.upstream_commit = "not looked up (local file)";
    }
    return result;
  }
  FetchResult result = RequireExpectedText(FetchUrl(source.url), source, "the download");
  if (result.unable_reason.empty()) {
    result.upstream_commit = LatestUpstreamCommit(source);
    return result;
  }
  FetchResult fallback = RequireExpectedText(FetchUrl(source.fallback_url), source, "the download");
  if (fallback.unable_reason.empty()) {
    fallback.upstream_commit = "unknown (primary source failed: " + result.unable_reason + ")";
  } else {
    fallback.unable_reason = std::string(source.url) + ": " + result.unable_reason + "; " +
                             source.fallback_url + ": " + fallback.unable_reason;
  }
  return fallback;
}

// True when the newest upstream commit was read and is not the one last verified.
bool UpstreamHasNewerCommit(const UpstreamSource& source, const FetchResult& fetch) {
  const std::string& commit = fetch.upstream_commit;  // "<sha> (<date>)" once it was read
  return commit.find_first_not_of("0123456789abcdef") == kShaLength &&
         commit.compare(0, kShaLength, source.last_verified_commit) != 0;
}

// Replaces each /* */ and // comment with a space, in one pass. A loop, not std::regex: libstdc++'s
// regex recurses once per character, so a long comment would overflow the stack and crash the run.
// As before, an unterminated /* is kept and string literals are not treated specially.
std::string StripComments(const std::string& code) {
  constexpr std::string_view kBlockCommentStart = "/*";
  constexpr std::string_view kBlockCommentEnd = "*/";
  constexpr std::string_view kLineCommentStart = "//";
  constexpr char kCommentReplacement = ' ';
  // True when `code` has `token` at `pos`.
  const auto has_token_at = [&code](size_t pos, std::string_view token) {
    return code.compare(pos, token.size(), token) == 0;
  };

  std::string out;
  out.reserve(code.size());
  size_t pos = 0;
  while (pos < code.size()) {
    if (has_token_at(pos, kBlockCommentStart)) {
      const size_t end = code.find(kBlockCommentEnd, pos + kBlockCommentStart.size());
      const bool terminated = end != std::string::npos;
      if (terminated) {
        out += kCommentReplacement;
        pos = end + kBlockCommentEnd.size();  // continue after the closing */
        continue;
      }
      // Unterminated: fall through and keep the text as it is.
    } else if (has_token_at(pos, kLineCommentStart)) {
      out += kCommentReplacement;
      const size_t newline = code.find('\n', pos);
      pos = newline == std::string::npos ? code.size() : newline;  // the newline itself is kept
      continue;
    }
    out += code[pos];
    ++pos;
  }
  return out;
}

std::string NormalizeCode(const std::string& code) {
  std::string flat = StripComments(code);
  std::replace(flat.begin(), flat.end(), '\n', ' ');
  return CollapseSpaces(flat);
}

std::string DescribeValue(long value) {
  return value == kUnreadableValue ? "not a plain integer" : std::to_string(value);
}

bool downloads_faked = false;

}  // namespace

bool DownloadsFaked() { return downloads_faked; }

void SetDownloadsFaked(bool faked) { downloads_faked = faked; }

std::string NetworkUseRefusal(const std::string& url) {
  const ::testing::TestInfo* test = ::testing::UnitTest::GetInstance()->current_test_info();
  if (test == nullptr || downloads_faked ||
      std::string(test->name()).find(kNetworkTestTag) != std::string::npos) {
    return "";
  }
  return std::string(test->test_suite_name()) + "." + test->name() + " downloads " + url +
         " but its name does not have " + kNetworkTestTag +
         "; add it, as docs/conceptual/test-design.md says, so offline runs can leave the test out";
}

const FetchResult& FetchUpstream(const UpstreamSource& source) {
  static std::map<std::string, FetchResult> fetched;
  auto it = fetched.find(source.url);
  if (it == fetched.end()) {
    it = fetched.emplace(source.url, Fetch(source)).first;
  }
  if (it->second.local_file_failed) {
    ADD_FAILURE() << it->second.unable_reason;
  }
  return it->second;
}

std::string UpstreamRecord(const UpstreamSource& source, const FetchResult& fetch) {
  std::string record =
      std::string("upstream newest commit that changed ") + source.file + ": " +
      (fetch.upstream_commit.empty() ? std::string("not looked up") : fetch.upstream_commit) +
      "; last verified: " + source.last_verified_commit + " (" + source.last_verified_commit_date +
      "), checked " + source.last_verified_on;
  if (UpstreamHasNewerCommit(source, fetch)) {
    record += std::string("\n\t      NOTE: upstream changed ") + source.file +
              " after the last verified commit. Only the compared definitions can fail these "
              "tests, so a change elsewhere, such as comments, still passes; update "
              "last_verified_commit in the UpstreamSource when you have reviewed it.";
  }
  return record;
}

void ReportUnableToVerify(const UpstreamSource& source, const std::string& what,
                          const std::string& reason) {
  std::cerr << "[  UNVERIFIED ] Unable to compare " << what << " with upstream " << source.url
            << "\n                Reason: " << reason << "\n                To check offline, set "
            << source.local_file_env << "=<path to a downloaded " << source.file << ">.\n";
}

std::string UpstreamRefreshSteps(const UpstreamSource& source, const std::string& what_to_copy,
                                 const std::string& follow_up) {
  return std::string("Upstream's ") + source.file +
         " changed; the code under test did not break.\n" +
         UpstreamRecord(source, FetchUpstream(source)) +
         "\nTo fix:\n"
         "  1. Download " +
         source.url + " (or point " + source.local_file_env +
         " at a local copy).\n"
         "  2. " +
         what_to_copy + "\n" + follow_up;
}

std::string CollapseSpaces(const std::string& s) {
  std::string out;
  bool in_literal = false;       // between the quotes of a "..." string
  bool after_backslash = false;  // the previous character in the literal was a backslash
  bool pending_space = false;    // whitespace was seen; write one space before the next character
  for (const char c : s) {
    if (in_literal) {
      out += c;
      if (after_backslash) {
        after_backslash = false;  // an escaped character, such as \", cannot end the literal
      } else if (c == '\\') {
        after_backslash = true;
      } else if (c == '"') {
        in_literal = false;
      }
      continue;
    }
    if (c == ' ' || c == '\t' || c == '\r') {
      pending_space = !out.empty();  // none at the start
      continue;
    }
    if (pending_space) {
      out += ' ';
      pending_space = false;
    }
    out += c;
    in_literal = (c == '"');
  }
  return out;
}

std::string JoinContinuedLines(std::istream& in, std::string line) {
  while (!line.empty() && line.back() == '\\') {
    line.pop_back();
    std::string next;
    if (!std::getline(in, next)) {
      break;
    }
    line += ' ' + next;
  }
  return line;
}

// Reads one enum out of a C header:
//
//     enum kfd_smi_event {
//         KFD_SMI_EVENT_NONE = 0,  /* not used */
//         KFD_SMI_EVENT_VMFAULT = 1,
//     };
EnumValues ParseEnum(const std::string& header, const std::string& name) {
  EnumValues values;
  const size_t keyword = header.find("enum " + name + " {");
  if (keyword == std::string::npos) {
    return values;
  }
  // Only the enum body is scanned, not the whole header. Enum bodies hold no nested braces.
  const size_t open = header.find('{', keyword);
  const size_t close = header.find('}', open);
  const std::string body = StripComments(header.substr(open + 1, close - open - 1));

  long value = 0;
  for (const std::string& entry : split_string(body, ',')) {  // trimmed, none empty
    const size_t equals = entry.find('=');
    if (equals != std::string::npos) {
      const std::string text = entry.substr(equals + 1);
      char* rest = nullptr;
      const long parsed = std::strtol(text.c_str(), &rest, kAutoDetectBase);
      const bool plain_integer = rest != text.c_str() && amd::smi::trim(std::string(rest)).empty();
      value = plain_integer ? parsed : kUnreadableValue;
    }
    values[amd::smi::trim(entry.substr(0, equals))] = value;
    if (value != kUnreadableValue) {
      ++value;
    }
  }
  return values;
}

std::string DescribeEnumDifferences(const EnumValues& library, const EnumValues& upstream) {
  std::ostringstream differences;
  for (const auto& [entry, value] : library) {
    const auto in_upstream = upstream.find(entry);
    if (in_upstream == upstream.end()) {
      differences << "  removed upstream: " << entry << " = " << DescribeValue(value) << "\n";
    } else if (in_upstream->second != value) {
      differences << "  changed: " << entry << " = " << DescribeValue(value) << " here, "
                  << DescribeValue(in_upstream->second) << " upstream\n";
    }
  }
  for (const auto& [entry, value] : upstream) {
    if (library.find(entry) == library.end()) {
      differences << "  added upstream: " << entry << " = " << DescribeValue(value) << "\n";
    }
  }
  return differences.str();
}

std::string ExtractDefine(const std::string& text, const std::string& name) {
  const std::string prefix = "#define " + name;
  std::istringstream in(text);
  std::string line;
  while (std::getline(in, line)) {
    const size_t start = line.find_first_not_of(" \t");
    if (start == std::string::npos || line.compare(start, prefix.size(), prefix) != 0) {
      continue;
    }
    const size_t after = start + prefix.size();
    if (after < line.size() && std::strchr(" \t(\\", line[after]) == nullptr) {
      continue;  // a longer name that starts with this one
    }
    return NormalizeCode(JoinContinuedLines(in, line.substr(start)));
  }
  return "";
}

std::string ExtractStruct(const std::string& text, const std::string& name) {
  const size_t start = text.find("struct " + name + " {");
  const size_t end = start == std::string::npos ? start : text.find("};", start);
  if (end == std::string::npos) {
    return "";
  }
  return NormalizeCode(text.substr(start, end + 2 - start));
}

}  // namespace amd::smi::testing
