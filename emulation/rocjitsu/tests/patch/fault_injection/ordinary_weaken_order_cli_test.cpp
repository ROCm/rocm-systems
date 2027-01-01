// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#include "cli_test_support.h"
#include "legacy_ordinary_fixture.h"
#include "ordinary_fixture.h"
#include "rdna3_ordinary_fixture.h"
#include "rocjitsu/code/file_io.h"
#include "rocjitsu/code/patch/fault_injection/ordinary_weaken_order.h"
#include "scoped_temp.h"

#include <gtest/gtest.h>

#include <array>
#include <cstdint>
#include <fcntl.h>
#include <filesystem>
#include <fstream>
#include <span>
#include <string>
#include <sys/wait.h>
#include <system_error>
#include <unistd.h>
#include <vector>

namespace rocjitsu {
namespace {

class FaultOrdinaryOrderCliTest : public ::testing::Test {
protected:
  test::ScopedTempDirectory temporary_;
  std::filesystem::path root_, input_, output_;
  std::string cli_, stdout_, stderr_;

  void SetUp() override {
    ASSERT_TRUE(test::mutation_cli_path(cli_));
    ASSERT_TRUE(temporary_.initialize("ordinary-order-cli-"));
    root_ = temporary_.path();
    input_ = root_ / "source.hsaco";
    output_ = root_ / "mutant.hsaco";
  }

  static void write(const std::filesystem::path &path, std::span<const uint8_t> image) {
    std::ofstream file(path, std::ios::binary);
    file.write(reinterpret_cast<const char *>(image.data()),
               static_cast<std::streamsize>(image.size()));
    file.close();
    ASSERT_FALSE(file.fail());
  }

  static std::vector<uint8_t> read(const std::filesystem::path &path) {
    const FailureOr<std::vector<char>> bytes = detail::read_file_bytes(path.string());
    EXPECT_TRUE(bytes.succeeded()) << path;
    return bytes.succeeded() ? std::vector<uint8_t>(bytes.value().begin(), bytes.value().end())
                             : std::vector<uint8_t>{};
  }

  int run(std::vector<std::string> arguments) {
    arguments.insert(arguments.begin(), cli_);
    std::vector<char *> pointers;
    for (std::string &argument : arguments) {
      pointers.push_back(argument.data());
    }
    pointers.push_back(nullptr);
    const int out = open((root_ / "stdout").c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0600);
    const int err = open((root_ / "stderr").c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0600);
    if (out < 0 || err < 0) {
      if (out >= 0) {
        close(out);
      }
      if (err >= 0) {
        close(err);
      }
      return -1;
    }
    const pid_t child = fork();
    if (child == 0) {
      if (dup2(out, STDOUT_FILENO) < 0 || dup2(err, STDERR_FILENO) < 0) {
        _exit(126);
      }
      close(out);
      close(err);
      execv(pointers.front(), pointers.data());
      _exit(127);
    }
    close(out);
    close(err);
    if (child < 0) {
      return -1;
    }
    int status = 0;
    if (waitpid(child, &status, 0) != child || !WIFEXITED(status)) {
      return -1;
    }
    const FailureOr<std::vector<char>> out_bytes =
        detail::read_file_bytes((root_ / "stdout").string());
    const FailureOr<std::vector<char>> err_bytes =
        detail::read_file_bytes((root_ / "stderr").string());
    stdout_ = out_bytes.succeeded()
                  ? std::string(out_bytes.value().begin(), out_bytes.value().end())
                  : std::string();
    stderr_ = err_bytes.succeeded()
                  ? std::string(err_bytes.value().begin(), err_bytes.value().end())
                  : std::string();
    return WEXITSTATUS(status);
  }
};

TEST_F(FaultOrdinaryOrderCliTest, HelpAndCapabilitiesExposeOrdinaryWeakenOrder) {
  ASSERT_EQ(run({"--help"}), 0) << stderr_;
  EXPECT_NE(stdout_.find("eligible for OrdinaryWeakenOrder"), std::string::npos);
  EXPECT_EQ(stdout_.find("011"), std::string::npos);

  ASSERT_EQ(run({"--capabilities"}), 0) << stderr_;
  for (const std::string_view expected : {
           "kind=OrdinaryWeakenOrder target=gfx1201 wave=64 profile=Rdna4GlobalB32 "
           "admission=proven-all-owners\n",
           "kind=OrdinaryWeakenOrder target=gfx1201 wave=32 profile=Rdna4GlobalB32 "
           "admission=proven-all-owners\n",
           "kind=OrdinaryWeakenOrder target=gfx1250 wave=32 profile=Cdna5GlobalB32 "
           "admission=proven-all-owners\n",
           "kind=OrdinaryWeakenOrder target=gfx950 wave=64 profile=Cdna34GlobalDword "
           "admission=proven-all-owners\n",
           "kind=OrdinaryWeakenOrder target=gfx942 wave=64 profile=Cdna34GlobalDword "
           "admission=proven-all-owners\n",
           "kind=OrdinaryWeakenOrder target=gfx1100 wave=32 profile=Rdna3GlobalB32Pair "
           "admission=proven-all-owners\n",
           "kind=OrdinaryWeakenOrder target=gfx1100 wave=64 profile=Rdna3GlobalB32Pair "
           "admission=proven-all-owners\n",
       }) {
    EXPECT_NE(stdout_.find(expected), std::string::npos) << expected;
  }
}

TEST_F(FaultOrdinaryOrderCliTest, ListAndMutateMatchLibraryAcrossAllFourFamilies) {
  struct CliCase {
    std::string target_name;
    std::string profile_name;
    std::vector<uint8_t> image;
    size_t expected_cache_members;
  };
  const std::vector<CliCase> cases = {
      {.target_name = "gfx1201",
       .profile_name = "Rdna4GlobalB32",
       .image = test::make_ordinary_elf(test::kOrdinaryTargetCases[3]),
       .expected_cache_members = 1},
      {.target_name = "gfx1250",
       .profile_name = "Cdna5GlobalB32",
       .image = test::make_ordinary_elf(test::kOrdinaryTargetCases[0]),
       .expected_cache_members = 1},
      {.target_name = "gfx950",
       .profile_name = "Cdna34GlobalDword",
       .image = test::make_cdna34_ordinary_elf(test::kCdna34OrdinaryCases[0]),
       .expected_cache_members = 1},
      {.target_name = "gfx1100",
       .profile_name = "Rdna3GlobalB32Pair",
       .image = test::make_rdna3_ordinary_elf(test::kRdna3OrdinaryCases[0], 4, false, 1),
       .expected_cache_members = 2},
  };

  for (const CliCase &test_case : cases) {
    SCOPED_TRACE(test_case.target_name);
    std::error_code ignored;
    std::filesystem::remove(output_, ignored);
    write(input_, test_case.image);

    ASSERT_EQ(run({"--input", input_.string(), "--kernel", "test_kernel", "--kind",
                   "OrdinaryWeakenOrder", "--target", test_case.target_name, "--list"}),
              0)
        << stderr_;
    EXPECT_NE(stdout_.find("ordinal=0 exact=0 "), std::string::npos) << stdout_;
    EXPECT_NE(stdout_.find("order_supported=1"), std::string::npos) << stdout_;
    EXPECT_NE(stdout_.find("profile=" + test_case.profile_name), std::string::npos) << stdout_;
    EXPECT_NE(stdout_.find("cache_members=" + std::to_string(test_case.expected_cache_members)),
              std::string::npos)
        << stdout_;

    ASSERT_EQ(
        run({"--input", input_.string(), "--kernel", "test_kernel", "--kind", "OrdinaryWeakenOrder",
             "--target", test_case.target_name, "--exact", "0", "--output", output_.string()}),
        0)
        << stderr_;
    EXPECT_NE(stdout_.find("kind=OrdinaryWeakenOrder target=" + test_case.target_name),
              std::string::npos)
        << stdout_;
    EXPECT_NE(stdout_.find("logical_mutations=1"), std::string::npos) << stdout_;
    EXPECT_NE(stdout_.find("physical_edits=" + std::to_string(test_case.expected_cache_members)),
              std::string::npos)
        << stdout_;

    const FaultMutationContext context(test_case.image);
    FaultMutationError error;
    const FailureOr<OrdinaryAcquireInventory> found =
        discover_ordinary_acquires(context, "test_kernel", error);
    ASSERT_TRUE(found.succeeded()) << error.message;
    const FailureOr<OrdinaryAcquireSelection> selected =
        select_ordinary_acquire(found.value(), {.exact = std::nullopt, .ordinal = 0}, error);
    ASSERT_TRUE(selected.succeeded()) << error.message;
    const FailureOr<OrdinaryWeakenOrderResult> expected =
        apply_ordinary_weaken_order(context, selected.value(), error);
    ASSERT_TRUE(expected.succeeded()) << error.message;
    EXPECT_EQ(read(output_), expected.value().image);
    EXPECT_EQ(read(input_), test_case.image);
  }
}

TEST_F(FaultOrdinaryOrderCliTest, RejectsInvalidFlagsInvalidExactAndExistingOutput) {
  const std::vector<uint8_t> image = test::make_ordinary_elf(test::kOrdinaryTargetCases[3]);
  write(input_, image);

  // Rejects --address-delta and --address-vgpr for OrdinaryWeakenOrder.
  EXPECT_NE(run({"--input", input_.string(), "--kernel", "test_kernel", "--kind",
                 "OrdinaryWeakenOrder", "--address-delta", "4", "--output", output_.string()}),
            0);
  EXPECT_FALSE(std::filesystem::exists(output_));
  EXPECT_NE(run({"--input", input_.string(), "--kernel", "test_kernel", "--kind",
                 "OrdinaryWeakenOrder", "--address-vgpr", "2", "--output", output_.string()}),
            0);
  EXPECT_FALSE(std::filesystem::exists(output_));

  // Invalid --exact (pointing at the cache offset 16 instead of load offset 0) never falls back.
  EXPECT_NE(
      run({"--input", input_.string(), "--kernel", "test_kernel", "--kind", "OrdinaryWeakenOrder",
           "--exact", "16", "--ordinal", "0", "--output", output_.string()}),
      0);
  EXPECT_NE(stderr_.find("eligible for OrdinaryWeakenOrder"), std::string::npos) << stderr_;
  EXPECT_EQ(stderr_.find("011"), std::string::npos);
  EXPECT_FALSE(std::filesystem::exists(output_));

  // Existing output file is refused without modifying it.
  const std::vector<uint8_t> sentinel = {0xde, 0xad, 0xbe, 0xef};
  write(output_, sentinel);
  EXPECT_NE(run({"--input", input_.string(), "--kernel", "test_kernel", "--kind",
                 "OrdinaryWeakenOrder", "--output", output_.string()}),
            0);
  EXPECT_EQ(read(output_), sentinel);

  // Shared fallthrough boundary: 011 --list omits the rejected site and apply fails without output,
  // while 009 --list preserves its existing ordinal 0 row.
  std::error_code ignored;
  std::filesystem::remove(output_, ignored);
  write(input_, test::make_ordinary_fallthrough_elf(test::kOrdinaryTargetCases[3]));
  ASSERT_EQ(run({"--input", input_.string(), "--kernel", "test_kernel", "--kind",
                 "OrdinaryWrongAddress", "--target", "gfx1201", "--list"}),
            0)
      << stderr_;
  EXPECT_NE(stdout_.find("ordinal=0 exact=4 "), std::string::npos) << stdout_;
  ASSERT_EQ(run({"--input", input_.string(), "--kernel", "test_kernel", "--kind",
                 "OrdinaryWeakenOrder", "--target", "gfx1201", "--list"}),
            0)
      << stderr_;
  EXPECT_TRUE(stdout_.empty()) << stdout_;
  EXPECT_NE(run({"--input", input_.string(), "--kernel", "test_kernel", "--kind",
                 "OrdinaryWeakenOrder", "--target", "gfx1201", "--output", output_.string()}),
            0);
  EXPECT_FALSE(std::filesystem::exists(output_));
}

TEST_F(FaultOrdinaryOrderCliTest, RedundantAndSharedInvalidatesAllowOnlyAddressMutation) {
  const test::OrdinaryTargetCase &fixture = test::kOrdinaryTargetCases[3]; // gfx1201 wave64
  // Load 0 has two covering invalidates at 16 and 32, separated by a wait.
  std::vector<uint32_t> words = test::ordinary_acquire_words(fixture.arch);
  words.push_back(test::kOrdinaryWaitLoadZero);
  words.insert(words.end(), test::kOrdinaryAcquireCache.begin(), test::kOrdinaryAcquireCache.end());
  // Loads 44 and 60 each have a completion wait but share the invalidate at 76.
  const std::array<uint32_t, 3> first_flag = test::ordinary_load_words(2, 4);
  words.insert(words.end(), first_flag.begin(), first_flag.end());
  words.push_back(test::kOrdinaryWaitLoadZero);
  const std::vector<uint32_t> second_flag = test::ordinary_acquire_words(fixture.arch, 2, 8);
  words.insert(words.end(), second_flag.begin(), second_flag.end());
  write(input_, test::make_ordinary_words_elf(fixture, std::move(words)));

  ASSERT_EQ(run({"--input", input_.string(), "--kernel", "test_kernel", "--kind",
                 "OrdinaryWrongAddress", "--list"}),
            0)
      << stderr_;
  EXPECT_NE(stdout_.find("ordinal=0 exact=0 "), std::string::npos) << stdout_;
  EXPECT_NE(stdout_.find("ordinal=1 exact=60 "), std::string::npos) << stdout_;
  ASSERT_EQ(run({"--input", input_.string(), "--kernel", "test_kernel", "--kind",
                 "OrdinaryWeakenOrder", "--list"}),
            0)
      << stderr_;
  EXPECT_TRUE(stdout_.empty()) << stdout_;
  for (const std::string offset : {"0", "60"}) {
    SCOPED_TRACE(offset);
    const std::filesystem::path output = root_ / ("mutant-" + offset + ".hsaco");
    EXPECT_EQ(run({"--input", input_.string(), "--kernel", "test_kernel", "--kind",
                   "OrdinaryWeakenOrder", "--exact", offset, "--output", output.string()}),
              2);
    EXPECT_NE(stderr_.find("code=InvalidParameters offset=" + offset + " "), std::string::npos)
        << stderr_;
    EXPECT_TRUE(stdout_.empty()) << stdout_;
    EXPECT_FALSE(std::filesystem::exists(output));
  }
}

TEST_F(FaultOrdinaryOrderCliTest, MixedRejectedAndQualifiedCandidatesUse011QualifiedOrdinals) {
  const test::OrdinaryTargetCase &fixture = test::kOrdinaryTargetCases[3]; // gfx1201 wave64
  std::vector<uint32_t> words{test::ordinary_vccz_branch(5, fixture.arch)};
  const std::array<uint32_t, 3> load0 = test::ordinary_load_words();
  words.insert(words.end(), load0.begin(), load0.end());
  words.push_back(test::kOrdinaryWaitLoadZero);
  words.push_back(test::kOrdinaryDelay);
  words.insert(words.end(), test::kOrdinaryAcquireCache.begin(), test::kOrdinaryAcquireCache.end());
  const std::vector<uint32_t> load1 = test::ordinary_acquire_words(fixture.arch, 2, 4);
  words.insert(words.end(), load1.begin(), load1.end());
  const std::vector<uint8_t> image = test::make_ordinary_words_elf(fixture, std::move(words));
  write(input_, image);

  // 009 preserves ordinals 0 (exact=4) and 1 (exact=36).
  ASSERT_EQ(run({"--input", input_.string(), "--kernel", "test_kernel", "--kind",
                 "OrdinaryWrongAddress", "--target", "gfx1201", "--list"}),
            0)
      << stderr_;
  EXPECT_NE(stdout_.find("ordinal=0 exact=4 "), std::string::npos) << stdout_;
  EXPECT_NE(stdout_.find("ordinal=1 exact=36 "), std::string::npos) << stdout_;

  // 011 lists only the admitted site at ordinal=0 exact=36; rejected exact=4 never takes ordinal 0.
  ASSERT_EQ(run({"--input", input_.string(), "--kernel", "test_kernel", "--kind",
                 "OrdinaryWeakenOrder", "--target", "gfx1201", "--list"}),
            0)
      << stderr_;
  EXPECT_EQ(stdout_.find("exact=4 "), std::string::npos) << stdout_;
  EXPECT_EQ(stdout_.find("ordinal=1 "), std::string::npos) << stdout_;
  EXPECT_NE(stdout_.find("ordinal=0 exact=36 "), std::string::npos) << stdout_;
  EXPECT_NE(stdout_.find("order_supported=1"), std::string::npos) << stdout_;

  // Requesting the rejected offset via --exact fails closed without falling back to ordinal 0.
  EXPECT_NE(
      run({"--input", input_.string(), "--kernel", "test_kernel", "--kind", "OrdinaryWeakenOrder",
           "--target", "gfx1201", "--exact", "4", "--ordinal", "0", "--output", output_.string()}),
      0);
  EXPECT_FALSE(std::filesystem::exists(output_));

  // Selecting --ordinal 0 mutates exact=36 and matches library discover_ordinary_weaken_order.
  ASSERT_EQ(
      run({"--input", input_.string(), "--kernel", "test_kernel", "--kind", "OrdinaryWeakenOrder",
           "--target", "gfx1201", "--ordinal", "0", "--output", output_.string()}),
      0)
      << stderr_;
  EXPECT_NE(stdout_.find("exact=36 "), std::string::npos) << stdout_;
  const std::vector<uint8_t> by_ordinal = read(output_);

  const FaultMutationContext context(image);
  FaultMutationError error;
  const FailureOr<OrdinaryAcquireInventory> order_inv =
      discover_ordinary_weaken_order(context, "test_kernel", error);
  ASSERT_TRUE(order_inv.succeeded()) << error.message;
  const FailureOr<OrdinaryAcquireSelection> order_sel =
      select_ordinary_acquire(order_inv.value(), {.exact = std::nullopt, .ordinal = 0}, error);
  ASSERT_TRUE(order_sel.succeeded()) << error.message;
  const FailureOr<OrdinaryWeakenOrderResult> expected =
      apply_ordinary_weaken_order(context, order_sel.value(), error);
  ASSERT_TRUE(expected.succeeded()) << error.message;
  EXPECT_EQ(by_ordinal, expected.value().image);

  // Selecting --exact 36 produces the exact same mutant as --ordinal 0.
  const std::filesystem::path output_exact = root_ / "mutant-exact.hsaco";
  ASSERT_EQ(
      run({"--input", input_.string(), "--kernel", "test_kernel", "--kind", "OrdinaryWeakenOrder",
           "--target", "gfx1201", "--exact", "36", "--output", output_exact.string()}),
      0)
      << stderr_;
  EXPECT_EQ(read(output_exact), by_ordinal);
}

} // namespace
} // namespace rocjitsu
