// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#include "atomic_fixture.h"
#include "atomic_legacy_fixture.h"
#include "cli_test_support.h"
#include "rocjitsu/code/file_io.h"
#include "rocjitsu/code/patch/fault_injection/atomic_weaken_order.h"
#include "scoped_temp.h"

#include <gtest/gtest.h>

#include <array>
#include <bit>
#include <cstdint>
#include <fcntl.h>
#include <filesystem>
#include <fstream>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <sys/wait.h>
#include <system_error>
#include <unistd.h>
#include <vector>

namespace rocjitsu {
namespace {

class FaultAtomicOrderCliTest : public ::testing::Test {
protected:
  test::ScopedTempDirectory temporary_;
  std::filesystem::path root_, input_, output_;
  std::string cli_, stdout_, stderr_;

  void SetUp() override {
    ASSERT_TRUE(test::mutation_cli_path(cli_));
    ASSERT_TRUE(temporary_.initialize("atomic-order-cli-"));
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

TEST_F(FaultAtomicOrderCliTest, HelpAndCapabilitiesExposeAtomicWeakenOrder) {
  ASSERT_EQ(run({"--help"}), 0) << stderr_;
  EXPECT_NE(stdout_.find("AtomicWeakenOrder"), std::string::npos);
  EXPECT_NE(stdout_.find("--order-edge"), std::string::npos);
  EXPECT_NE(stdout_.find("acquire-only"), std::string::npos);
  EXPECT_NE(stdout_.find("--order-edge acquire"), std::string::npos);

  ASSERT_EQ(run({"--capabilities"}), 0) << stderr_;
  for (const std::string_view expected : {
           "kind=AtomicWeakenOrder target=gfx1201 wave=32 family=flat_atomic "
           "admission=proven-all-owners\n",
           "kind=AtomicWeakenOrder target=gfx1201 wave=64 family=global_atomic "
           "admission=proven-all-owners\n",
           "kind=AtomicWeakenOrder target=gfx1201 wave=64 family=buffer_atomic "
           "admission=proven-all-owners\n",
           "kind=AtomicWeakenOrder target=gfx1250 wave=32 family=global_atomic "
           "admission=proven-all-owners\n",
           "kind=AtomicWeakenOrder target=gfx1250 wave=32 family=buffer_atomic "
           "admission=proven-all-owners\n",
           "kind=AtomicWeakenOrder target=gfx950 wave=64 family=flat_atomic "
           "admission=proven-all-owners\n",
           "kind=AtomicWeakenOrder target=gfx942 wave=64 family=global_atomic "
           "admission=proven-all-owners\n",
           "kind=AtomicWeakenOrder target=gfx1100 wave=32 family=flat_atomic "
           "admission=proven-all-owners\n",
           "kind=AtomicWeakenOrder target=gfx1100 wave=64 family=global_atomic "
           "admission=proven-all-owners\n",
       }) {
    EXPECT_NE(stdout_.find(expected), std::string::npos) << expected;
  }
}

TEST_F(FaultAtomicOrderCliTest, ListAndMutateReleaseAcquireAndAnyMatchLibrary) {
  const test::AtomicTargetCase &fixture = test::kAtomicTargetCases[3]; // gfx1201 wave64
  const std::array<uint32_t, 3> atomic =
      test::atomic_test_words(fixture, test::AtomicTestForm::GlobalAdd, 0);
  // global_wb + s_wait_storecnt 0 + global_atomic_add_u32 + s_wait_loadcnt 0 + global_inv.
  std::vector<uint32_t> words = {0xee0b007cu, 2u << 18,  0,         0xbfc10000u,
                                 atomic[0],   atomic[1], atomic[2], 0xbfc00000u,
                                 0xee0ac07cu, 2u << 18,  0};
  const std::vector<uint8_t> image = test::make_atomic_sequence_elf(fixture, std::move(words));
  write(input_, image);

  ASSERT_EQ(run({"--input", input_.string(), "--kernel", "test_kernel", "--kind",
                 "AtomicWeakenOrder", "--target", "gfx1201", "--list"}),
            0)
      << stderr_;
  EXPECT_NE(stdout_.find("ordinal=0 exact=16 size=12 order_supported=1"), std::string::npos)
      << stdout_;
  EXPECT_NE(stdout_.find("release_members=2 acquire_members=1"), std::string::npos) << stdout_;

  const FaultMutationContext context(image);
  FaultMutationError error;
  const FailureOr<AtomicOrderInventory> inv =
      discover_atomic_weaken_order(context, "test_kernel", error);
  ASSERT_TRUE(inv.succeeded()) << error.message;
  const FailureOr<AtomicOrderSelection> sel =
      select_atomic_weaken_order(inv.value(), {.exact = std::nullopt, .ordinal = 0}, error);
  ASSERT_TRUE(sel.succeeded()) << error.message;

  for (const std::pair<std::string, AtomicOrderEdge> &edge_case :
       std::vector<std::pair<std::string, AtomicOrderEdge>>{{"release", AtomicOrderEdge::Release},
                                                            {"acquire", AtomicOrderEdge::Acquire},
                                                            {"any", AtomicOrderEdge::Any}}) {
    SCOPED_TRACE(edge_case.first);
    std::error_code ignored;
    std::filesystem::remove(output_, ignored);
    ASSERT_EQ(run({"--input", input_.string(), "--kernel", "test_kernel", "--kind",
                   "AtomicWeakenOrder", "--target", "gfx1201", "--exact", "16", "--order-edge",
                   edge_case.first, "--output", output_.string()}),
              0)
        << stderr_;
    const FailureOr<AtomicOrderResult> expected =
        apply_atomic_weaken_order(context, sel.value(), edge_case.second, error);
    ASSERT_TRUE(expected.succeeded()) << error.message;
    EXPECT_EQ(read(output_), expected.value().image);
    EXPECT_NE(stdout_.find("kind=AtomicWeakenOrder target=gfx1201 exact=16"), std::string::npos)
        << stdout_;
    EXPECT_NE(stdout_.find("logical_mutations=1"), std::string::npos) << stdout_;
  }
}

TEST_F(FaultAtomicOrderCliTest, AnyPreservesStoreWaitBeforeSystemAcquireWithoutWriteback) {
  const test::AtomicTargetCase &fixture = test::kAtomicTargetCases[3]; // gfx1201 wave64
  const std::array<uint32_t, 3> atomic =
      rdna4::build_vglobal(rdna4::kGlobalAtomicAddU32Vglobal, {.saddr = amdgpu::kModernNullSelector,
                                                               .vdst = 6,
                                                               .scope = 3,
                                                               .th = 1,
                                                               .vsrc = 4,
                                                               .vaddr = 2});
  // A preceding agent release fence can supply this store wait without a SYS writeback.
  constexpr std::array<uint32_t, 3> kInvSys = {0xee0ac07cu, 3u << 18, 0};
  const std::vector<uint8_t> image =
      test::make_atomic_sequence_elf(fixture, {0xbfc10000u, atomic[0], atomic[1], atomic[2],
                                               0xbfc00000u, kInvSys[0], kInvSys[1], kInvSys[2]});
  write(input_, image);

  ASSERT_EQ(run({"--input", input_.string(), "--kernel", "test_kernel", "--kind",
                 "AtomicWeakenOrder", "--list"}),
            0)
      << stderr_;
  EXPECT_NE(stdout_.find("release_members=0 acquire_members=1 acquire=20:12:global_inv"),
            std::string::npos)
      << stdout_;

  ASSERT_EQ(
      run({"--input", input_.string(), "--kernel", "test_kernel", "--kind", "AtomicWeakenOrder",
           "--exact", "4", "--order-edge", "release", "--output", output_.string()}),
      2)
      << stderr_;
  EXPECT_NE(stderr_.find("code=NoCandidates"), std::string::npos) << stderr_;
  EXPECT_TRUE(stdout_.empty()) << stdout_;
  EXPECT_FALSE(std::filesystem::exists(output_));

  ASSERT_EQ(run({"--input", input_.string(), "--kernel", "test_kernel", "--kind",
                 "AtomicWeakenOrder", "--exact", "4", "--output", output_.string()}),
            0)
      << stderr_;
  EXPECT_NE(stdout_.find("exact=4 edge=acquire logical_mutations=1 physical_edits=1 "),
            std::string::npos)
      << stdout_;
  const FaultMutationContext source(image);
  const std::array<uint8_t, 12> inv = std::bit_cast<std::array<uint8_t, 12>>(kInvSys);
  const std::array<uint8_t, 4> nop =
      std::bit_cast<std::array<uint8_t, 4>>(build_s_nop(0, fixture.arch).value());
  const std::array<test::ExpectedReplacement, 1> edits = {{
      {.offset = 20, .expected = {inv.begin(), inv.end()}, .replacement = {nop.begin(), nop.end()}},
  }};
  const std::optional<std::vector<uint8_t>> expected =
      test::expected_replacement_image(source.source(), edits, fixture.arch);
  ASSERT_TRUE(expected);
  EXPECT_EQ(read(output_), *expected);
  EXPECT_EQ(read(input_), image);
}

TEST_F(FaultAtomicOrderCliTest, RejectsInvalidEdgeFlagsAndInvalidExact) {
  const test::AtomicTargetCase &fixture = test::kAtomicTargetCases[3];
  const std::array<uint32_t, 3> atomic =
      test::atomic_test_words(fixture, test::AtomicTestForm::GlobalAdd, 0);
  std::vector<uint32_t> words = {0xee0b007cu, 2u << 18,  0,        0xbfc10000u,
                                 atomic[0],   atomic[1], atomic[2]};
  write(input_, test::make_atomic_sequence_elf(fixture, std::move(words)));

  // Rejects invalid --order-edge value.
  EXPECT_NE(run({"--input", input_.string(), "--kernel", "test_kernel", "--kind",
                 "AtomicWeakenOrder", "--order-edge", "bogus", "--output", output_.string()}),
            0);
  EXPECT_FALSE(std::filesystem::exists(output_));

  // Rejects --order-edge with --list or another kind.
  EXPECT_NE(run({"--input", input_.string(), "--kernel", "test_kernel", "--kind",
                 "AtomicWeakenOrder", "--order-edge", "release", "--list"}),
            0);
  EXPECT_NE(run({"--input", input_.string(), "--kernel", "test_kernel", "--kind",
                 "OrdinaryWeakenOrder", "--order-edge", "release", "--output", output_.string()}),
            0);
  EXPECT_FALSE(std::filesystem::exists(output_));

  // Rejects --address-delta with AtomicWeakenOrder.
  EXPECT_NE(run({"--input", input_.string(), "--kernel", "test_kernel", "--kind",
                 "AtomicWeakenOrder", "--address-delta", "4", "--output", output_.string()}),
            0);
  EXPECT_FALSE(std::filesystem::exists(output_));

  // Rejects invalid --exact (pointing at global_wb at 0 instead of atomic at 16) with no fallback.
  EXPECT_NE(
      run({"--input", input_.string(), "--kernel", "test_kernel", "--kind", "AtomicWeakenOrder",
           "--exact", "0", "--ordinal", "0", "--output", output_.string()}),
      0);
  EXPECT_FALSE(std::filesystem::exists(output_));

  // Rejects absent Acquire edge on release-only atomic.
  EXPECT_NE(
      run({"--input", input_.string(), "--kernel", "test_kernel", "--kind", "AtomicWeakenOrder",
           "--exact", "16", "--order-edge", "acquire", "--output", output_.string()}),
      0);
  EXPECT_FALSE(std::filesystem::exists(output_));
}

TEST_F(FaultAtomicOrderCliTest, CliMatchesLibraryAcrossCdna5Cdna4Cdna3AndRdna3Profiles) {
  struct ProfileCliCase {
    std::string target_name;
    std::vector<uint8_t> image;
    uint64_t exact_offset;
    std::string edge_name;
    AtomicOrderEdge edge;
    uint64_t expected_physical_edits;
  };
  const std::array<uint32_t, 3> cdna5_atomic =
      test::atomic_test_words(test::kAtomicTargetCases[0], test::AtomicTestForm::GlobalAdd, 4);
  const std::array<uint32_t, 2> cdna4_atomic = test::legacy_atomic_words(
      test::kLegacyAtomicTargetCases[0], test::LegacyAtomicForm::GlobalAdd, 4, true);
  const std::array<uint32_t, 2> cdna3_atomic = test::legacy_atomic_words(
      test::kLegacyAtomicTargetCases[1], test::LegacyAtomicForm::FlatAdd, 4, true);
  const std::array<uint32_t, 2> rdna3_atomic = test::legacy_atomic_words(
      test::kLegacyAtomicTargetCases[2], test::LegacyAtomicForm::GlobalAdd, 4, true);

  std::vector<ProfileCliCase> cases;
  cases.push_back({.target_name = "gfx1250",
                   .image = test::make_atomic_sequence_elf(
                       test::kAtomicTargetCases[0],
                       {0xee0b007cu, 2u << 18, 0, 0xbfc10000u, 0xbfc70000u, cdna5_atomic[0],
                        cdna5_atomic[1], cdna5_atomic[2], 0xbfc00000u, 0xee0ac07cu, 2u << 18, 0}),
                   .exact_offset = 20,
                   .edge_name = "release",
                   .edge = AtomicOrderEdge::Release,
                   .expected_physical_edits = 2});
  cases.push_back(
      {.target_name = "gfx950",
       .image = test::make_legacy_atomic_sequence_elf(
           test::kLegacyAtomicTargetCases[0], {0xe0a08000u, 0, 0xbf8c0070u, cdna4_atomic[0],
                                               cdna4_atomic[1], 0xbf8c0f70u, 0xe0a48000u, 0}),
       .exact_offset = 12,
       .edge_name = "release",
       .edge = AtomicOrderEdge::Release,
       .expected_physical_edits = 2});
  cases.push_back(
      {.target_name = "gfx942",
       .image = test::make_legacy_atomic_sequence_elf(
           test::kLegacyAtomicTargetCases[1], {0xe0a08000u, 0, 0xbf8c0070u, cdna3_atomic[0],
                                               cdna3_atomic[1], 0xbf8c0070u, 0xe0a48000u, 0}),
       .exact_offset = 12,
       .edge_name = "acquire",
       .edge = AtomicOrderEdge::Acquire,
       .expected_physical_edits = 1});
  cases.push_back(
      {.target_name = "gfx1100",
       .image = test::make_legacy_atomic_sequence_elf(
           test::kLegacyAtomicTargetCases[2], {0xbc7c0000u, rdna3_atomic[0], rdna3_atomic[1],
                                               0xbf8903f7u, 0xe0b00000u, 0, 0xe0ac0000u, 0}),
       .exact_offset = 4,
       .edge_name = "acquire",
       .edge = AtomicOrderEdge::Acquire,
       .expected_physical_edits = 2});

  for (const ProfileCliCase &item : cases) {
    SCOPED_TRACE(item.target_name + "_" + item.edge_name);
    write(input_, item.image);
    std::error_code ignored;
    std::filesystem::remove(output_, ignored);
    ASSERT_EQ(run({"--input", input_.string(), "--kernel", "test_kernel", "--kind",
                   "AtomicWeakenOrder", "--target", item.target_name, "--list"}),
              0)
        << stderr_;
    EXPECT_NE(stdout_.find("ordinal=0 exact=" + std::to_string(item.exact_offset)),
              std::string::npos)
        << stdout_;
    EXPECT_NE(stdout_.find("order_supported=1"), std::string::npos) << stdout_;

    ASSERT_EQ(
        run({"--input", input_.string(), "--kernel", "test_kernel", "--kind", "AtomicWeakenOrder",
             "--target", item.target_name, "--exact", std::to_string(item.exact_offset),
             "--order-edge", item.edge_name, "--output", output_.string()}),
        0)
        << stderr_;

    const FaultMutationContext context(item.image);
    FaultMutationError error;
    const FailureOr<AtomicOrderInventory> inv =
        discover_atomic_weaken_order(context, "test_kernel", error);
    ASSERT_TRUE(inv.succeeded()) << error.message;
    const FailureOr<AtomicOrderSelection> sel =
        select_atomic_weaken_order(inv.value(), {.exact = std::nullopt, .ordinal = 0}, error);
    ASSERT_TRUE(sel.succeeded()) << error.message;
    const FailureOr<AtomicOrderResult> expected =
        apply_atomic_weaken_order(context, sel.value(), item.edge, error);
    ASSERT_TRUE(expected.succeeded()) << error.message;
    EXPECT_EQ(read(output_), expected.value().image);
    EXPECT_NE(stdout_.find("kind=AtomicWeakenOrder target=" + item.target_name), std::string::npos)
        << stdout_;
    EXPECT_NE(stdout_.find("physical_edits=" + std::to_string(item.expected_physical_edits)),
              std::string::npos)
        << stdout_;
  }

  // Model-only CLI path must also guard pending CDNA scalar loads (s_load_dword + lgkmcnt(0)).
  const std::vector<uint8_t> pending_scalar_image = test::make_legacy_atomic_sequence_elf(
      test::kLegacyAtomicTargetCases[0],
      {0xc0020104u, 0x00000000u, 0xbf8cc07fu, cdna4_atomic[0], cdna4_atomic[1]});
  write(input_, pending_scalar_image);
  std::error_code ignored;
  std::filesystem::remove(output_, ignored);
  ASSERT_EQ(run({"--input", input_.string(), "--kernel", "test_kernel", "--kind",
                 "AtomicWeakenOrder", "--target", "gfx950", "--list"}),
            0)
      << stderr_;
  EXPECT_NE(stdout_.find("order_supported=0"), std::string::npos) << stdout_;
  EXPECT_NE(stdout_.find("release_members=0"), std::string::npos) << stdout_;
  EXPECT_NE(
      run({"--input", input_.string(), "--kernel", "test_kernel", "--kind", "AtomicWeakenOrder",
           "--target", "gfx950", "--order-edge", "release", "--output", output_.string()}),
      0);
  EXPECT_FALSE(std::filesystem::exists(output_));
}

} // namespace
} // namespace rocjitsu
