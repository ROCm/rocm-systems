// Copyright Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// Checks the readers and the fetch override in test_upstream_drift_utils.h with inline text.
// Nothing here uses the network: the fetch tests set the source's local-file variable, or put a
// fake curl first on PATH, so FetchUpstream() never downloads.

#include <gtest/gtest-spi.h>
#include <gtest/gtest.h>
#include <sys/stat.h>
#include <unistd.h>

#include <cstdlib>
#include <iterator>
#include <optional>
#include <sstream>
#include <string>

#include "test_fixture_utils.h"
#include "test_upstream_drift_utils.h"

namespace {

using amd::smi::testing::DescribeEnumDifferences;
using amd::smi::testing::DownloadsFaked;
using amd::smi::testing::EnumValues;
using amd::smi::testing::ExtractDefine;
using amd::smi::testing::ExtractStruct;
using amd::smi::testing::FetchResult;
using amd::smi::testing::FetchUpstream;
using amd::smi::testing::kNetworkTestTag;
using amd::smi::testing::NetworkUseRefusal;
using amd::smi::testing::ParseEnum;
using amd::smi::testing::ScopedEnvVar;
using amd::smi::testing::ScopedOverride;
using amd::smi::testing::SetDownloadsFaked;
using amd::smi::testing::UpstreamRecord;
using amd::smi::testing::UpstreamSource;

constexpr const char* kSha = "5b1541c7b0dae224bec29c626ca31a0c31b57d6b";

// Lines that identify the sample file; the fetch tests' files contain the first.
constexpr const char* kSampleExpectedText[] = {"#define SAMPLE", "SAMPLE_END"};

// FetchUpstream() caches by `url`, so each test that fetches uses its own.
UpstreamSource SourceFor(const char* url, const char* local_file_env) {
  return {"sample.h",
          url,
          "https://example.invalid/fallback",
          "https://example.invalid/feed",
          local_file_env,
          kSha,
          "2026-08-12",
          "2026-12-02",
          kSampleExpectedText,
          std::size(kSampleExpectedText)};
}

// Path of a file in `tree`.
std::string PathIn(const FakeSysfsTree& tree, const std::string& name) {
  return tree.root() + "/" + name;
}

// Puts a fake curl first on PATH for one test, so the fetch code's download path runs without the
// network. The fake prints `reply` when the URL contains `match`, and `otherwise` for any other
// URL. PATH is restored and the files are removed when the test ends.
class ScopedFakeCurl {
 public:
  ScopedFakeCurl(const std::string& match, const std::string& reply, const std::string& otherwise) {
    tree_.WriteFile("match.txt", reply + "\n");
    tree_.WriteFile("otherwise.txt", otherwise + "\n");
    // $* is every argument curl was given, including the URL.
    tree_.WriteFile("curl", "#!/bin/sh\ncase \"$*\" in\n  *" + match + "*) cat '" +
                                PathIn(tree_, "match.txt") + "' ;;\n  *) cat '" +
                                PathIn(tree_, "otherwise.txt") + "' ;;\nesac\n");
    tree_.SetPermissions("curl", S_IRWXU);
    // Without this, the fetch would find the real curl on PATH and use the network.
    if (access(PathIn(tree_, "curl").c_str(), X_OK) != 0) {
      skip_reason_ = "cannot run a program from " + tree_.root() + " (mounted noexec?)";
      return;
    }
    const char* old_path = std::getenv("PATH");
    path_.emplace("PATH", (tree_.root() + ":" + (old_path != nullptr ? old_path : "")).c_str());
  }

  // Empty when the fake curl is first on PATH; otherwise why the test should skip.
  const std::string& skip_reason() const { return skip_reason_; }

 private:
  FakeSysfsTree tree_;
  ScopedOverride<bool> faked_{DownloadsFaked, SetDownloadsFaked, true};  // never the network
  std::optional<ScopedEnvVar> path_;
  std::string skip_reason_;
};

TEST(SystemUnit, UPSTREAM_DRIFT__ParseEnumReadsValuesAndImplicitSteps) {
  const std::string header = R"(
enum sample {
  SAMPLE_NONE = 0, /* not used */
  SAMPLE_ONE = 1,  // one
  SAMPLE_NEXT,
  SAMPLE_HEX = 0x10,
  SAMPLE_AFTER_HEX,
  SAMPLE_MASK = (1 << 3),
};
)";
  const EnumValues values = ParseEnum(header, "sample");
  EXPECT_EQ(values.at("SAMPLE_NONE"), 0);
  EXPECT_EQ(values.at("SAMPLE_ONE"), 1);
  EXPECT_EQ(values.at("SAMPLE_NEXT"), 2);
  EXPECT_EQ(values.at("SAMPLE_HEX"), 16);
  EXPECT_EQ(values.at("SAMPLE_AFTER_HEX"), 17);
  EXPECT_EQ(values.size(), 6u);
  EXPECT_TRUE(ParseEnum(header, "missing").empty());
  EXPECT_NE(DescribeEnumDifferences(values, {{"SAMPLE_MASK", 8}}).find("not a plain integer"),
            std::string::npos)
      << "an expression is not a number the comparison can trust";
}

TEST(SystemUnit, UPSTREAM_DRIFT__EnumDifferencesNameEachKind) {
  const EnumValues library = {{"A", 1}, {"B", 2}, {"C", 3}};
  const EnumValues upstream = {{"A", 1}, {"B", 5}, {"D", 4}};

  const std::string differences = DescribeEnumDifferences(library, upstream);
  EXPECT_NE(differences.find("changed: B = 2 here, 5 upstream"), std::string::npos) << differences;
  EXPECT_NE(differences.find("removed upstream: C = 3"), std::string::npos) << differences;
  EXPECT_NE(differences.find("added upstream: D = 4"), std::string::npos) << differences;
  EXPECT_EQ(differences.find("A ="), std::string::npos) << differences;
  EXPECT_TRUE(DescribeEnumDifferences(library, library).empty());
}

TEST(SystemUnit, UPSTREAM_DRIFT__ExtractDefineIgnoresFormattingAndLongerNames) {
  const std::string text = R"(
#define SAMPLE_SIZE_LONG 99
#define SAMPLE_SIZE(x)   \
    ((x) * 4)  /* bytes */
)";
  EXPECT_EQ(ExtractDefine(text, "SAMPLE_SIZE"), "#define SAMPLE_SIZE(x) ((x) * 4)");
  EXPECT_EQ(ExtractDefine(text, "SAMPLE_SIZE_LONG"), "#define SAMPLE_SIZE_LONG 99");
  EXPECT_TRUE(ExtractDefine(text, "SAMPLE_MISSING").empty());
}

// ExtractDefine() squeezes the layout of a #define line but keeps what is inside a "..." string
// exactly, because those spaces are part of what a format prints.
TEST(SystemUnit, UPSTREAM_DRIFT__ExtractDefineKeepsSpacesInsideAString) {
  struct Case {
    const char* what;
    std::string line;      // the #define line as it appears in a header
    std::string expected;  // what ExtractDefine() returns for it
  };
  const Case cases[] = {
      {"spaces outside the quotes are squeezed to one", "#define FMT(x)     \"%x  %s\",     (x)",
       R"cpp(#define FMT(x) "%x  %s", (x))cpp"},
      {"a tab outside the quotes is squeezed to one space", "#define FMT(x)\t\"%x  %s\",\t(x)",
       R"cpp(#define FMT(x) "%x  %s", (x))cpp"},
      {"two spaces inside the quotes stay two", R"cpp(#define FMT(x) "%x  %s", (x))cpp",
       R"cpp(#define FMT(x) "%x  %s", (x))cpp"},
      {"one space inside the quotes stays one", R"cpp(#define FMT(x) "%x %s", (x))cpp",
       R"cpp(#define FMT(x) "%x %s", (x))cpp"},
      {"three spaces inside the quotes stay three", R"cpp(#define FMT(x) "%x   %s", (x))cpp",
       R"cpp(#define FMT(x) "%x   %s", (x))cpp"},
      {"leading and trailing spaces inside the quotes stay",
       R"cpp(#define FMT(x) "  %x %s  ", (x))cpp", R"cpp(#define FMT(x) "  %x %s  ", (x))cpp"},
      {"an escaped quote does not end the string, so the spaces after it stay",
       "#define FMT(x) \"a\\\"  b\",     (x)", R"cpp(#define FMT(x) "a\"  b", (x))cpp"},
      {"a string that is never closed is kept to the end", R"cpp(#define FMT(x) "a  b,   (x))cpp",
       R"cpp(#define FMT(x) "a  b,   (x))cpp"},
  };
  for (const Case& c : cases) {
    ::testing::ScopedTrace trace(__FILE__, __LINE__, c.what);
    EXPECT_EQ(ExtractDefine(c.line + "\n", "FMT"), c.expected);
  }
}

TEST(SystemUnit, UPSTREAM_DRIFT__ExtractStructIgnoresCommentsAndLayout) {
  const std::string compact = "struct s { __u32 a; /* x */ __u32 b; };";
  const std::string spread = "struct s {\n\t__u32 a;\n\t__u32   b;  // y\n};\n";
  EXPECT_FALSE(ExtractStruct(compact, "s").empty());
  EXPECT_EQ(ExtractStruct(compact, "s"), ExtractStruct(spread, "s"));
  EXPECT_NE(ExtractStruct("struct s { __u64 a; };", "s"), ExtractStruct(compact, "s"));
  EXPECT_TRUE(ExtractStruct(compact, "missing").empty());
}

// A comment of 200 KB is stripped like any other. The readers used std::regex, whose libstdc++
// implementation recurses once per character and crashed the run on a comment this long.
TEST(SystemUnit, UPSTREAM_DRIFT__ReadersStripAVeryLongComment) {
  const std::string block_comment = "/*" + std::string(200000, 'x') + "*/";
  const std::string line_comment = "// " + std::string(200000, 'y') + "\n";
  const std::string text =
      "struct s {\n" + block_comment + "\n__u32 a;\n" + line_comment + "__u32 b; };";
  EXPECT_EQ(ExtractStruct(text, "s"), ExtractStruct("struct s { __u32 a; __u32 b; };", "s"));
}

TEST(SystemUnit, UPSTREAM_DRIFT__FetchUsesTheLocalFileWithoutDownloading) {
  FakeSysfsTree tree;
  tree.WriteFile("upstream.h", "#define SAMPLE 1\n");
  const ScopedEnvVar env("AMDSMI_UPSTREAM_DRIFT_TEST_FILE", PathIn(tree, "upstream.h").c_str());
  const UpstreamSource source =
      SourceFor("https://example.invalid/local", "AMDSMI_UPSTREAM_DRIFT_TEST_FILE");

  const FetchResult& fetched = FetchUpstream(source);
  EXPECT_TRUE(fetched.unable_reason.empty()) << fetched.unable_reason;
  EXPECT_EQ(fetched.text, "#define SAMPLE 1\n");
  EXPECT_EQ(fetched.source, "file " + PathIn(tree, "upstream.h"));
  EXPECT_EQ(fetched.upstream_commit, "not looked up (local file)");
  EXPECT_EQ(&fetched, &FetchUpstream(source)) << "a second call should reuse the first result";
}

// A test whose name lacks kNetworkTestTag may not download, unless its downloads are faked.
TEST(SystemUnit, UPSTREAM_DRIFT__DownloadsNeedTheNetworkTag) {
  const std::string refusal = NetworkUseRefusal("https://example.invalid/refused");
  EXPECT_NE(refusal.find(kNetworkTestTag), std::string::npos) << refusal;
  EXPECT_NE(refusal.find("UPSTREAM_DRIFT__DownloadsNeedTheNetworkTag"), std::string::npos)
      << refusal;

  const ScopedOverride<bool> faked(DownloadsFaked, SetDownloadsFaked, true);
  EXPECT_EQ(NetworkUseRefusal("https://example.invalid/refused"), "");
}

TEST(SystemUnit, UPSTREAM_DRIFT__FetchReportsAMissingLocalFile) {
  const ScopedEnvVar env("AMDSMI_UPSTREAM_DRIFT_TEST_MISSING", "/nonexistent/upstream_drift_test");
  const UpstreamSource source =
      SourceFor("https://example.invalid/missing", "AMDSMI_UPSTREAM_DRIFT_TEST_MISSING");

  // The local copy was asked for, so a missing one fails the test instead of passing UNVERIFIED.
  const FetchResult* fetched = nullptr;
  EXPECT_NONFATAL_FAILURE(fetched = &FetchUpstream(source), "is missing or empty");
  ASSERT_NE(fetched, nullptr);
  EXPECT_TRUE(fetched->text.empty());
  EXPECT_NE(fetched->unable_reason.find("AMDSMI_UPSTREAM_DRIFT_TEST_MISSING"), std::string::npos)
      << fetched->unable_reason;
}

// A proxy or login page answers 200 with its own page; without the expected text it is not the
// file.
TEST(SystemUnit, UPSTREAM_DRIFT__FetchRejectsTextWithNoneOfTheExpectedText) {
  FakeSysfsTree tree;
  tree.WriteFile("upstream.h", "<html><body>Access to this site is blocked.</body></html>\n");
  const ScopedEnvVar env("AMDSMI_UPSTREAM_DRIFT_TEST_PROXY", PathIn(tree, "upstream.h").c_str());
  const UpstreamSource source =
      SourceFor("https://example.invalid/proxy", "AMDSMI_UPSTREAM_DRIFT_TEST_PROXY");

  const FetchResult* fetched = nullptr;
  EXPECT_NONFATAL_FAILURE(fetched = &FetchUpstream(source), "is not sample.h");
  ASSERT_NE(fetched, nullptr);
  EXPECT_TRUE(fetched->text.empty());
  EXPECT_NE(fetched->unable_reason.find("contains none of \"#define SAMPLE\", \"SAMPLE_END\""),
            std::string::npos)
      << fetched->unable_reason;
}

// One expected line is enough, so renaming another upstream still lets the file be compared.
TEST(SystemUnit, UPSTREAM_DRIFT__FetchAcceptsTextWithAnyOfTheExpectedText) {
  FakeSysfsTree tree;
  tree.WriteFile("upstream.h", "#define SAMPLE 1\n#define SAMPLE_LAST 1\n");  // no SAMPLE_END
  const ScopedEnvVar env("AMDSMI_UPSTREAM_DRIFT_TEST_RENAMED", PathIn(tree, "upstream.h").c_str());
  const UpstreamSource source =
      SourceFor("https://example.invalid/renamed", "AMDSMI_UPSTREAM_DRIFT_TEST_RENAMED");

  const FetchResult& fetched = FetchUpstream(source);
  EXPECT_TRUE(fetched.unable_reason.empty()) << fetched.unable_reason;
  EXPECT_FALSE(fetched.text.empty());
}

// A download that is not the file falls back to the next source, as a failed download does.
TEST(SystemUnit, UPSTREAM_DRIFT__FetchFallsBackWhenTheFirstDownloadIsNotTheFile) {
  const ScopedFakeCurl curl("/proxied", "<html>blocked</html>", "#define SAMPLE 1");
  if (!curl.skip_reason().empty()) GTEST_SKIP() << curl.skip_reason();
  const UpstreamSource source =
      SourceFor("https://example.invalid/proxied", "AMDSMI_UPSTREAM_DRIFT_TEST_UNSET");

  const FetchResult& fetched = FetchUpstream(source);
  EXPECT_TRUE(fetched.unable_reason.empty()) << fetched.unable_reason;
  EXPECT_NE(fetched.text.find("#define SAMPLE 1"), std::string::npos) << fetched.text;
  EXPECT_NE(fetched.upstream_commit.find("primary source failed: the download contains none of"),
            std::string::npos)
      << fetched.upstream_commit;
}

// When no source returns the file, the fetch fails and names each source's reason.
TEST(SystemUnit, UPSTREAM_DRIFT__FetchFailsWhenNoDownloadIsTheFile) {
  const ScopedFakeCurl curl("example.invalid", "<html>blocked</html>", "<html>blocked</html>");
  if (!curl.skip_reason().empty()) GTEST_SKIP() << curl.skip_reason();
  const UpstreamSource source =
      SourceFor("https://example.invalid/proxied-both", "AMDSMI_UPSTREAM_DRIFT_TEST_UNSET");

  const FetchResult& fetched = FetchUpstream(source);
  EXPECT_TRUE(fetched.text.empty());
  EXPECT_NE(fetched.unable_reason.find(
                "https://example.invalid/proxied-both: the download contains none of"),
            std::string::npos)
      << fetched.unable_reason;
  EXPECT_NE(fetched.unable_reason.find("https://example.invalid/fallback: the download contains"),
            std::string::npos)
      << fetched.unable_reason;
}

TEST(SystemUnit, UPSTREAM_DRIFT__RecordNotesOnlyAKnownNewerCommit) {
  const UpstreamSource source = SourceFor("https://example.invalid/record", "UNUSED");
  FetchResult fetched;

  fetched.upstream_commit = std::string(kSha) + " (2026-08-12)";
  EXPECT_EQ(UpstreamRecord(source, fetched).find("NOTE"), std::string::npos);

  fetched.upstream_commit = "0123456789abcdef0123456789abcdef01234567 (2026-09-01)";
  EXPECT_NE(UpstreamRecord(source, fetched).find("NOTE"), std::string::npos);

  fetched.upstream_commit = "unknown (curl exited with status 22)";
  EXPECT_EQ(UpstreamRecord(source, fetched).find("NOTE"), std::string::npos);

  fetched.upstream_commit.clear();
  EXPECT_NE(UpstreamRecord(source, fetched).find("not looked up"), std::string::npos);
}

}  // namespace
