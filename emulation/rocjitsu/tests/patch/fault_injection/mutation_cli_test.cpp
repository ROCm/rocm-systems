// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#include "barrier_fixture.h"
#include "barrier_oracle.h"
#include "cdna_lds_fixture.h"
#include "lds_fixture.h"
#include "lds_owner_fixture.h"
#include "legacy_target_coverage_fixture.h"
#include "remaining_subword_fixture.h"
#include "rocjitsu/code/file_io.h"
#include "rocjitsu/code/patch/code_object_patcher.h"
#include "rocjitsu/code/patch/fault_injection/atomic_weaken_order.h"
#include "rocjitsu/code/patch/fault_injection/atomic_wrong_address.h"
#include "rocjitsu/code/patch/fault_injection/barrier_id_scope.h"
#include "rocjitsu/code/patch/fault_injection/barrier_participant_count.h"
#include "rocjitsu/code/patch/fault_injection/drop_barrier.h"
#include "rocjitsu/code/patch/fault_injection/lds_wrong_address.h"
#include "rocjitsu/code/patch/fault_injection/ordinary_weaken_order.h"
#include "rocjitsu/code/patch/fault_injection/ordinary_wrong_address.h"
#include "rocjitsu/isa/decoder.h"
#include "rocjitsu/isa/instruction.h"
#include "scoped_temp.h"
#include "subword_fixture.h"
#include "target_coverage_fixture.h"
#include "two_address_fixture.h"

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <csignal>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <fcntl.h>
#include <filesystem>
#include <format>
#include <fstream>
#include <ios>
#include <memory>
#include <optional>
#include <span>
#include <sstream>
#include <string>
#include <string_view>
#include <sys/resource.h>
#include <sys/wait.h>
#include <system_error>
#include <unistd.h>
#include <utility>
#include <vector>

namespace rocjitsu {
namespace {
using test::checked_encoding;

class FaultMutationCli : public ::testing::Test {
protected:
  test::ScopedTempDirectory directory_;
  std::filesystem::path root_, input_, output_;
  std::string cli_, stdout_, stderr_;

  void SetUp() override {
    std::error_code error;
    const std::filesystem::path executable = std::filesystem::read_symlink("/proc/self/exe", error);
    ASSERT_FALSE(error) << error.message();
    // Relocated tests must use their package even while the build tree exists.
    cli_ = executable == RJ_CODE_MUTATE_TEST_PATH
               ? RJ_CODE_MUTATE_PATH
               : (executable.parent_path() / RJ_INSTALLED_CODE_MUTATE_PATH)
                     .lexically_normal()
                     .string();
    ASSERT_TRUE(std::filesystem::is_regular_file(cli_));
    ASSERT_TRUE(directory_.initialize("fault-cli-"));
    root_ = directory_.path();
    input_ = root_ / "original.hsaco";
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
    const util::FailureOr<std::vector<char>> bytes = detail::read_file_bytes(path.string());
    EXPECT_TRUE(bytes.succeeded()) << path;
    return bytes.succeeded() ? std::vector<uint8_t>(bytes.value().begin(), bytes.value().end())
                             : std::vector<uint8_t>{};
  }
  enum class StreamFailure { None, FullDevice, ClosedPipe };
  struct InvokeOptions {
    bool limit_write = false;
    StreamFailure stdout_failure = StreamFailure::None;
    StreamFailure stderr_failure = StreamFailure::None;
  };
  static int open_capture(const std::filesystem::path &path, StreamFailure failure) {
    if (failure == StreamFailure::ClosedPipe) {
      int descriptors[2] = {};
      if (pipe(descriptors) != 0) {
        return -1;
      }
      close(descriptors[0]);
      return descriptors[1];
    }
    return failure == StreamFailure::FullDevice
               ? open("/dev/full", O_WRONLY)
               : open(path.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0600);
  }
  int invoke(std::vector<std::string> arguments, InvokeOptions options) {
    arguments.insert(arguments.begin(), cli_);
    std::vector<char *> pointers;
    for (std::string &argument : arguments) {
      pointers.push_back(argument.data());
    }
    pointers.push_back(nullptr);
    const int out = open_capture(root_ / "stdout", options.stdout_failure);
    const int err = open_capture(root_ / "stderr", options.stderr_failure);
    EXPECT_GE(out, 0);
    EXPECT_GE(err, 0);
    const pid_t child = fork();
    if (child == 0) {
      if (chdir(root_.c_str()) != 0 || dup2(out, STDOUT_FILENO) < 0 ||
          dup2(err, STDERR_FILENO) < 0) {
        _exit(126);
      }
      close(out);
      close(err);
      // Exercise the executable's signal policy, independent of the test runner.
      if (std::signal(SIGPIPE, SIG_DFL) == SIG_ERR || std::signal(SIGXFSZ, SIG_DFL) == SIG_ERR) {
        _exit(126);
      }
      if (options.limit_write) {
        const rlimit core_limit = {.rlim_cur = 0, .rlim_max = 0};
        const rlimit limit = {.rlim_cur = 512, .rlim_max = 512};
        if (setrlimit(RLIMIT_CORE, &core_limit) != 0 || setrlimit(RLIMIT_FSIZE, &limit) != 0) {
          _exit(126);
        }
      }
      execv(pointers.front(), pointers.data());
      _exit(127);
    }
    close(out);
    close(err);
    if (child < 0) {
      return -1;
    }
    int status = 0;
    if (waitpid(child, &status, 0) != child) {
      return -1;
    }
    const std::vector<uint8_t> out_bytes = options.stdout_failure == StreamFailure::None
                                               ? read(root_ / "stdout")
                                               : std::vector<uint8_t>{};
    const std::vector<uint8_t> err_bytes = options.stderr_failure == StreamFailure::None
                                               ? read(root_ / "stderr")
                                               : std::vector<uint8_t>{};
    stdout_.assign(out_bytes.begin(), out_bytes.end());
    stderr_.assign(err_bytes.begin(), err_bytes.end());
    if (WIFEXITED(status)) {
      return WEXITSTATUS(status);
    }
    return WIFSIGNALED(status) ? 128 + WTERMSIG(status) : -1;
  }
  int invoke(std::vector<std::string> arguments) { return invoke(std::move(arguments), {}); }
  std::vector<std::string> args(std::vector<std::string> extra = {}) {
    std::vector<std::string> result{"--input",     input_.string(), "--kernel",
                                    "test_kernel", "--output",      output_.string()};
    result.insert(result.end(), extra.begin(), extra.end());
    return result;
  }
  static void expect_complete_output(std::span<const uint8_t> image,
                                     const std::vector<uint8_t> &candidate,
                                     std::string_view entry = "test_kernel") {
    const FaultMutationContext context(image);
    FaultMutationError error;
    const FailureOr<FaultBarrierInventory> inventory =
        discover_drop_barriers(context, entry, error);
    ASSERT_TRUE(inventory.succeeded()) << error.message;
    const FailureOr<DropBarrierSelection> selection =
        select_drop_barrier(inventory.value(), {}, error);
    ASSERT_TRUE(selection.succeeded()) << error.message;
    const std::optional<std::vector<uint8_t>> expected =
        test::expected_drop_image(context, selection.value());
    ASSERT_TRUE(expected);
    ASSERT_EQ(candidate.size(), expected->size());
    EXPECT_EQ(candidate, *expected);
    EXPECT_TRUE(test::matches_drop_output(context, selection.value(), candidate, error).succeeded())
        << error.message;
  }
  void expect_rejected(std::vector<std::string> arguments, int status = 2) {
    EXPECT_EQ(invoke(std::move(arguments)), status) << stderr_;
    EXPECT_FALSE(stderr_.empty());
    EXPECT_TRUE(stdout_.empty());
    EXPECT_FALSE(std::filesystem::exists(output_));
  }
};

class FaultMutationCliFamily : public FaultMutationCli,
                               public ::testing::WithParamInterface<test::DropTargetRow> {};

TEST_F(FaultMutationCli, BarrierIdScopeRequiresSignedDestinationAndExactSignal) {
  const std::vector<uint8_t> image = test::make_barrier_elf_for_target(
      test::kDropRows[2], {test::kSignal, test::kWait, 0xbfb00000u});
  write(input_, image);
  ASSERT_EQ(invoke({"--input", input_.string(), "--kernel", "test_kernel", "--kind",
                    "BarrierIdScope", "--list"}),
            0)
      << stderr_;
  EXPECT_NE(stdout_.find("exact=0 target=gfx1201"), std::string::npos);
  EXPECT_NE(stdout_.find("id=-1 scope=workgroup members=0:4,4:4"), std::string::npos);
  EXPECT_EQ(stdout_.find("ordinal="), std::string::npos);
  expect_rejected(args({"--kind", "BarrierIdScope", "--barrier-id", "-2"}));
  expect_rejected(args({"--kind", "BarrierIdScope", "--exact", "0"}));
  expect_rejected(args({"--kind", "BarrierIdScope", "--exact", "4", "--barrier-id", "-2"}));
  expect_rejected(args({"--kind", "BarrierIdScope", "--ordinal", "0", "--barrier-id", "-2"}));
  expect_rejected(
      args({"--kind", "BarrierIdScope", "--exact", "0", "--barrier-id", "-2", "--named"}));
  expect_rejected(args({"--barrier-id", "-2"}));
  for (const char *bad : {"-1", "0", "-3", "-4", "17", "-2147483649", "-2x", "0xfffe"}) {
    expect_rejected(args({"--kind", "BarrierIdScope", "--exact", "0", "--barrier-id", bad}));
  }
  ASSERT_EQ(invoke({"--input", input_.string(), "--kernel", "test_kernel", "--kind",
                    "BarrierIdScope", "--exact", "0", "--barrier-id", "-2", "--dry-run"}),
            0)
      << stderr_;
  EXPECT_NE(
      stdout_.find(
          "target_id=-2 target_scope=workgroup dry_run=true planned=1 members=2 output_bytes=0"),
      std::string::npos);
  EXPECT_NE(stderr_.find("Trap-only"), std::string::npos);
  EXPECT_FALSE(std::filesystem::exists(output_));
  ASSERT_EQ(invoke(args({"--kind", "BarrierIdScope", "--exact", "0", "--barrier-id=-2"})), 0)
      << stderr_;
  EXPECT_NE(stderr_.find("Trap-only"), std::string::npos);
  EXPECT_NE(stdout_.find("logical_mutations=1 members=2"), std::string::npos);
  const FaultMutationContext context(image);
  FaultMutationError error;
  const FailureOr<BarrierIdPlan> plan = plan_barrier_id_scope(context, "test_kernel", 0, -2, error);
  ASSERT_TRUE(plan.succeeded());
  const FailureOr<BarrierIdResult> result = apply_barrier_id_scope(context, plan.value(), error);
  ASSERT_TRUE(result.succeeded());
  EXPECT_EQ(read(output_), result.value().image);
  EXPECT_EQ(read(input_), image);
}

TEST_F(FaultMutationCli, BarrierIdScopeDistinguishesMissingSignalsFromMissingKernels) {
  write(input_, test::make_barrier_elf_for_target(
                    test::kDropRows[2], {test::kMov, test::kSignal, test::kWait, 0xbfb00000u}));
  for (const char *offset : {"0", "8"}) {
    expect_rejected(args({"--kind", "BarrierIdScope", "--exact", offset, "--barrier-id", "-2"}));
    EXPECT_NE(stderr_.find(std::format("code=InvalidParameters offset={} ", offset)),
              std::string::npos)
        << stderr_;
  }
  expect_rejected({"--input", input_.string(), "--kernel", "missing", "--kind", "BarrierIdScope",
                   "--exact", "0", "--barrier-id", "-2", "--dry-run"});
  EXPECT_NE(stderr_.find("code=BadIdentity"), std::string::npos) << stderr_;
  EXPECT_EQ(stderr_.find("offset="), std::string::npos) << stderr_;
}

TEST_F(FaultMutationCli, BarrierIdScopeReportsClusterAssumptionsAndRejectsLateFailure) {
  write(input_, test::make_barrier_elf_for_target(test::kDropRows[4],
                                                  {test::kSignal, test::kWait, 0xbfb00000u}));
  ASSERT_EQ(invoke({"--input", input_.string(), "--kernel", "test_kernel", "--kind",
                    "BarrierIdScope", "--exact", "0", "--barrier-id", "-3", "--dry-run"}),
            0)
      << stderr_;
  EXPECT_NE(stdout_.find("target_scope=cluster"), std::string::npos);
  EXPECT_NE(stderr_.find("clustered dispatch"), std::string::npos);
  EXPECT_NE(stderr_.find("image using -3 (original or mutant) requires exactly one signal per "
                         "workgroup"),
            std::string::npos)
      << stderr_;
  EXPECT_EQ(stderr_.find("Trap-only"), std::string::npos);
  const std::string preview_warnings = stderr_;
  ASSERT_EQ(invoke(args({"--kind", "BarrierIdScope", "--exact", "0", "--barrier-id", "-3"})), 0)
      << stderr_;
  EXPECT_EQ(stderr_, preview_warnings);
  ASSERT_TRUE(std::filesystem::remove(output_));

  write(input_, test::make_out_of_range_second_member_elf());
  expect_rejected(args({"--kind", "BarrierIdScope", "--exact", "0", "--barrier-id", "-4"}));
  EXPECT_NE(stderr_.find("Trap-only"), std::string::npos);
  EXPECT_NE(stderr_.find("ValidationFailure"), std::string::npos);
}

TEST_F(FaultMutationCli, BarrierParticipantCountListsPreviewsAndEmitsOnlySelectedSetup) {
  for (const test::DropTargetRow &row : test::kDropRows) {
    if (row.arch != IsaFamily::Cdna5) {
      continue;
    }
    SCOPED_TRACE(row.name);
    const std::vector<uint8_t> image = test::make_barrier_elf_for_target(
        row, {0xbefd00ffu, 0x000c0001u, 0xbe80517du, 0xbe805281u, 0xbe804e81u, 0xbf940001u,
              0xbf950000u, 0xbefd00ffu, 0x000c0001u, 0xbe80517du, 0xbe805281u, 0xbe804e81u,
              0xbf940001u, 0xbf950000u, 0xbfb00000u});
    write(input_, image);
    ASSERT_EQ(invoke({"--input", input_.string(), "--kernel", "test_kernel", "--kind",
                      "BarrierParticipantCount", "--list"}),
              0)
        << stderr_;
    EXPECT_NE(stdout_.find("exact=44"), std::string::npos);
    EXPECT_NE(
        stdout_.find("form=literal-m0 id=1 count=12 setup=28:8 init=36 joins=40 wait=48 leave=52"),
        std::string::npos);
    EXPECT_EQ(stdout_.find("ordinal="), std::string::npos);
    for (const std::string bad : {"0", "64", "12", "-1", "4294967304"}) {
      expect_rejected(
          args({"--kind", "BarrierParticipantCount", "--exact", "44", "--participant-count", bad}));
    }
    expect_rejected(
        args({"--kind", "BarrierParticipantCount", "--exact", "44", "--participant-mask", "0x3"}));
    EXPECT_NE(stderr_.find("code=UnsupportedForm"), std::string::npos);
    expect_rejected(args({"--kind", "BarrierParticipantCount", "--exact", "44"}));
    expect_rejected(
        args({"--kind", "BarrierParticipantCount", "--ordinal", "1", "--participant-count", "8"}));
    expect_rejected(
        args({"--kind", "BarrierParticipantCount", "--exact", "28", "--participant-count", "8"}));
    expect_rejected(args({"--kind", "BarrierParticipantCount", "--exact", "44",
                          "--participant-count", "8", "--named"}));
    expect_rejected(args({"--kind", "BarrierParticipantCount", "--exact", "44",
                          "--participant-count", "8", "--target", "gfx1200"}));
    expect_rejected(args({"--participant-count", "8"}));
    ASSERT_EQ(invoke({"--input", input_.string(), "--kernel", "test_kernel", "--kind",
                      "BarrierParticipantCount", "--exact", "44", "--participant-count", "8",
                      "--dry-run"}),
              0)
        << stderr_;
    EXPECT_NE(stdout_.find("count=12 target_count=8 setup=28:8 dry_run=true planned=1 "
                           "physical_edits=1 output_bytes=0"),
              std::string::npos);
    EXPECT_NE(stderr_.find("multi-wave workgroups"), std::string::npos);
    EXPECT_FALSE(std::filesystem::exists(output_));
    const FaultMutationContext context(image);
    FaultMutationError error;
    const FailureOr<BarrierCountPlan> plan =
        plan_barrier_participant_count(context, "test_kernel", 44, 8, error);
    ASSERT_TRUE(plan.succeeded()) << error.message;
    EXPECT_NE(stderr_.find(plan.value().warning()), std::string::npos);
    const FailureOr<BarrierCountResult> result =
        apply_barrier_participant_count(context, plan.value(), error);
    ASSERT_TRUE(result.succeeded()) << error.message;
    const test::ExpectedReplacement edit = {.offset = 28,
                                            .expected = {0xff, 0, 0xfd, 0xbe, 1, 0, 12, 0},
                                            .replacement = {0xff, 0, 0xfd, 0xbe, 1, 0, 8, 0}};
    const std::optional<std::vector<uint8_t>> expected =
        test::expected_replacement_image(context.source(), std::span(&edit, 1), row.arch);
    ASSERT_TRUE(expected);
    EXPECT_EQ(result.value().image, *expected);
    ASSERT_EQ(invoke(args({"--kind", "BarrierParticipantCount", "--exact", "44",
                           "--participant-count", "8"})),
              0)
        << stderr_;
    EXPECT_NE(stdout_.find("logical_mutations=1 physical_edits=1"), std::string::npos);
    EXPECT_NE(stderr_.find("wave participation"), std::string::npos);
    EXPECT_NE(stderr_.find(result.value().plan.warning()), std::string::npos);
    EXPECT_EQ(read(output_), result.value().image);
    EXPECT_EQ(read(input_), image);
    ASSERT_TRUE(std::filesystem::remove(output_));
  }
}

TEST_F(FaultMutationCli, BarrierParticipantCountDoesNotPublishAfterBranchFailure) {
  std::vector<uint32_t> words = {0xbefd00ffu, 0x000c0001u, 0xbe80517du, 0xbe805281u,
                                 0xbe804e81u, 0xbf940001u, 0xbf950000u};
  words.resize(32769, 0xbf800000u);
  words.back() = 0xbfb00000u;
  const std::vector<uint8_t> image = test::make_barrier_elf_for_target(test::kDropRows[4], words);
  write(input_, image);
  expect_rejected(
      args({"--kind", "BarrierParticipantCount", "--exact", "16", "--participant-count", "8"}));
  EXPECT_NE(stderr_.find("branch"), std::string::npos);
  EXPECT_EQ(read(input_), image);
}

TEST_F(FaultMutationCli, NamedBarrierIdListsPreviewsAndEmitsOnlyTheSelectedRun) {
  const std::array<test::ExpectedReplacement, 4> edits = {
      {{.offset = 20,
        .expected = {0x81, 0x51, 0x80, 0xbe},
        .replacement = {0x82, 0x51, 0x80, 0xbe}},
       {.offset = 24,
        .expected = {0x81, 0x52, 0x80, 0xbe},
        .replacement = {0x82, 0x52, 0x80, 0xbe}},
       {.offset = 28,
        .expected = {0x81, 0x4e, 0x80, 0xbe},
        .replacement = {0x82, 0x4e, 0x80, 0xbe}},
       {.offset = 32, .expected = {1, 0, 0x94, 0xbf}, .replacement = {2, 0, 0x94, 0xbf}}}};
  for (const test::DropTargetRow &row : test::kDropRows) {
    if (row.arch != IsaFamily::Cdna5) {
      continue;
    }
    SCOPED_TRACE(row.name);
    const std::vector<uint8_t> image = test::make_barrier_elf_for_target(
        row, {0xbe805181u, 0xbe805281u, 0xbe804e81u, 0xbf940001u, 0xbf950000u, 0xbe805181u,
              0xbe805281u, 0xbe804e81u, 0xbf940001u, 0xbf950000u, 0xbfb00000u});
    write(input_, image);
    const FaultMutationContext context(image);
    const std::optional<std::vector<uint8_t>> expected =
        test::expected_replacement_image(context.source(), edits, row.arch);
    ASSERT_TRUE(expected);
    ASSERT_EQ(invoke({"--input", input_.string(), "--kernel", "test_kernel", "--kind",
                      "BarrierIdScope", "--named", "--list"}),
              0)
        << stderr_;
    EXPECT_NE(stdout_.find("exact=28"), std::string::npos);
    EXPECT_NE(stdout_.find("form=named-lifecycle id=1 scope=workgroup init=20 joins=24 "
                           "members=28:4,32:4 leave=36"),
              std::string::npos);
    EXPECT_EQ(stdout_.find("ordinal="), std::string::npos);
    expect_rejected(
        args({"--kind", "BarrierIdScope", "--named", "--exact", "24", "--barrier-id", "2"}));
    EXPECT_NE(stderr_.find("code=InvalidParameters offset=24 "), std::string::npos) << stderr_;
    expect_rejected(
        args({"--kind", "BarrierIdScope", "--named", "--exact", "28", "--barrier-id", "1"}));
    expect_rejected(
        args({"--kind", "BarrierIdScope", "--named", "--ordinal", "1", "--barrier-id", "2"}));
    ASSERT_EQ(
        invoke({"--input", input_.string(), "--kernel", "test_kernel", "--kind", "BarrierIdScope",
                "--named", "--exact", "28", "--barrier-id", "2", "--dry-run"}),
        0)
        << stderr_;
    EXPECT_NE(stdout_.find("dry_run=true planned=1 members=5 named=true physical_edits=4 "
                           "edits=20,24,28,32 leave=36"),
              std::string::npos);
    EXPECT_NE(stderr_.find("both source and destination IDs exceed"), std::string::npos);
    EXPECT_FALSE(std::filesystem::exists(output_));
    ASSERT_EQ(
        invoke(args({"--kind", "BarrierIdScope", "--named", "--exact", "28", "--barrier-id", "2"})),
        0)
        << stderr_;
    EXPECT_NE(stdout_.find("logical_mutations=1 members=5 named=true physical_edits=4"),
              std::string::npos);
    EXPECT_NE(stderr_.find("multi-wave workgroups"), std::string::npos);
    EXPECT_NE(stderr_.find("participant count in M0"), std::string::npos);
    EXPECT_EQ(read(output_), *expected);
    EXPECT_EQ(read(input_), image);
    ASSERT_TRUE(std::filesystem::remove(output_));
  }
}

TEST_F(FaultMutationCli, NamedBarrierIdWarnsBeyondTheDescriptorAllocation) {
  const std::vector<uint8_t> image = test::make_barrier_elf_for_target(
      test::kDropRows[4],
      {0xbe805181u, 0xbe805281u, 0xbe804e81u, 0xbf940001u, 0xbf950000u, 0xbfb00000u},
      /*siblings=*/false, /*first_named_barrier_blocks=*/1);
  write(input_, image);
  for (const char *id : {"4", "5", "16"}) {
    SCOPED_TRACE(id);
    ASSERT_EQ(
        invoke({"--input", input_.string(), "--kernel", "test_kernel", "--kind", "BarrierIdScope",
                "--named", "--exact", "8", "--barrier-id", id, "--dry-run"}),
        0)
        << stderr_;
    EXPECT_FALSE(std::filesystem::exists(output_));
    EXPECT_NE(stderr_.find("multi-wave workgroups"), std::string::npos);
    EXPECT_NE(stderr_.find("participant count in M0"), std::string::npos);
    if (std::string_view(id) == "4") {
      EXPECT_EQ(stderr_.find("descriptor allocation"), std::string::npos);
    } else {
      EXPECT_NE(stderr_.find("destination ID exceeds the descriptor allocation"),
                std::string::npos);
      EXPECT_NE(stderr_.find("skips the wait"), std::string::npos);
    }
    const std::string preview_warnings = stderr_;
    ASSERT_EQ(
        invoke(args({"--kind", "BarrierIdScope", "--named", "--exact", "8", "--barrier-id", id})),
        0)
        << stderr_;
    EXPECT_EQ(stderr_, preview_warnings);
    EXPECT_NE(stdout_.find("logical_mutations=1 members=5 named=true physical_edits=4"),
              std::string::npos);
    EXPECT_FALSE(read(output_).empty());
    ASSERT_TRUE(std::filesystem::remove(output_));
  }
  EXPECT_EQ(read(input_), image);
}

TEST_F(FaultMutationCli, NamedDropSelectsOnlyTheCompletingSignalOffset) {
  write(input_, test::make_barrier_elf_for_target(test::kDropRows[4],
                                                  {0xbe805181u, 0xbe805281u, 0xbe804e81u,
                                                   0xbf940001u, 0xbf950000u, 0xbfb00000u}));
  ASSERT_EQ(invoke({"--input", input_.string(), "--kernel", "test_kernel", "--named", "--list"}), 0)
      << stderr_;
  EXPECT_NE(stdout_.find("ordinal=0 exact=8"), std::string::npos);
  EXPECT_NE(
      stdout_.find("form=named-pair id=1 scope=workgroup init=0 joins=4 members=8:4,12:4 leave=16"),
      std::string::npos);
  expect_rejected(args({"--named", "--exact", "12", "--ordinal", "0"}));
  expect_rejected(args({"--named", "--exact", "0"}));
  expect_rejected(args({"--named", "--physical"}));
  expect_rejected(args({"--named", "--allow-destructive"}));
  expect_rejected(args({"--named", "--exact", "8", "--companion-exact", "12"}));
  write(input_, test::make_barrier_elf_for_target(test::kDropRows[2],
                                                  {test::kSignal, test::kWait, 0xbfb00000u}));
  expect_rejected(args({"--named"}));
  EXPECT_NE(stderr_.find("named barriers require a CDNA5 user kernel"), std::string::npos);
}

TEST_F(FaultMutationCli, NamedDropRequiresTheWaitImmediateToMatchTheJoinedId) {
  std::vector<uint32_t> words = {0xbe805182u, 0xbe805282u, 0xbe804e82u,
                                 0xbf940002u, 0xbf950000u, 0xbfb00000u};
  const std::vector<std::string> list = {"--input",     input_.string(), "--kernel",
                                         "test_kernel", "--named",       "--list"};
  write(input_, test::make_barrier_elf_for_target(test::kDropRows[4], words));
  ASSERT_EQ(invoke(list), 0) << stderr_;
  EXPECT_NE(stdout_.find("form=named-pair id=2"), std::string::npos);

  words[3] = 0xbf940001u; // wait 1 still waits on the joined barrier 2 on CDNA5.
  write(input_, test::make_barrier_elf_for_target(test::kDropRows[4], words));
  expect_rejected(list);
  EXPECT_NE(stderr_.find("IncompleteSelection"), std::string::npos);
}

TEST_F(FaultMutationCli, NamedDropPreservesTheUnselectedRunOnBothCdna5Targets) {
  const std::array<test::ExpectedReplacement, 2> edits = {
      {{.offset = 8, .expected = {0x81, 0x4e, 0x80, 0xbe}, .replacement = {0, 0, 0x80, 0xbf}},
       {.offset = 12, .expected = {1, 0, 0x94, 0xbf}, .replacement = {0, 0, 0x80, 0xbf}}}};
  for (const test::DropTargetRow &row : test::kDropRows) {
    if (row.arch != IsaFamily::Cdna5) {
      continue;
    }
    SCOPED_TRACE(row.name);
    const std::vector<uint8_t> image = test::make_barrier_elf_for_target(
        row, {0xbe805181u, 0xbe805281u, 0xbe804e81u, 0xbf940001u, 0xbf950000u, 0xbe805182u,
              0xbe805282u, 0xbe804e82u, 0xbf940002u, 0xbf950000u, 0xbfb00000u});
    write(input_, image);
    const FaultMutationContext context(image);
    const std::optional<std::vector<uint8_t>> expected =
        test::expected_replacement_image(context.source(), edits, row.arch);
    ASSERT_TRUE(expected);
    ASSERT_EQ(invoke(args({"--named", "--exact", "8", "--ordinal", "1"})), 0) << stderr_;
    EXPECT_NE(stdout_.find("named=true exact=8 logical_mutations=1 members=2"), std::string::npos);
    EXPECT_NE(stderr_.find("descriptor allocates the selected ID"), std::string::npos);
    EXPECT_NE(stderr_.find("multi-wave workgroups"), std::string::npos);
    EXPECT_NE(stderr_.find("M0 holds a valid participant count"), std::string::npos);
    EXPECT_NE(stderr_.find("finish init before the first required signal"), std::string::npos);
    EXPECT_NE(stderr_.find("original kernel can hang"), std::string::npos);
    EXPECT_EQ(read(output_), *expected);
    EXPECT_EQ(read(input_), image);
    ASSERT_TRUE(std::filesystem::remove(output_));
  }
}

TEST_F(FaultMutationCli, PhysicalOrdinalsSpanBothBarrierPairs) {
  const test::DropTargetRow &row = test::kDropRows[2];
  write(input_, test::make_barrier_elf_for_target(row, test::make_barrier_words(row)));
  ASSERT_EQ(invoke({"--input", input_.string(), "--kernel", "test_kernel", "--physical", "--list"}),
            0)
      << stderr_;
  std::istringstream listing(stdout_);
  std::string line;
  for (const std::string_view prefix : {"ordinal=0 exact=4 ", "ordinal=1 exact=12 ",
                                        "ordinal=2 exact=20 ", "ordinal=3 exact=28 "}) {
    ASSERT_TRUE(std::getline(listing, line)) << "Missing " << prefix << "in " << stdout_;
    EXPECT_TRUE(line.starts_with(prefix)) << line;
  }
  EXPECT_FALSE(std::getline(listing, line)) << line;

  ASSERT_EQ(invoke({"--input", input_.string(), "--kernel", "test_kernel", "--physical",
                    "--ordinal", "3", "--allow-destructive", "--dry-run"}),
            0)
      << stderr_;
  EXPECT_NE(stdout_.find("physical=true exact=28 planned=1 members=1"), std::string::npos);
  EXPECT_NE(stderr_.find("may hang"), std::string::npos);
  EXPECT_EQ(stderr_.find("no workgroup synchronization"), std::string::npos);
  EXPECT_FALSE(std::filesystem::exists(output_));
}

TEST_F(FaultMutationCli, PhysicalDropChecksOptInBeforePreviewAndEmission) {
  const std::vector<uint8_t> image = test::make_barrier_elf_for_target(
      test::kDropRows[2], {test::kSignal, test::kWait, 0xbfb00000u});
  write(input_, image);
  ASSERT_EQ(invoke({"--input", input_.string(), "--kernel", "test_kernel", "--physical", "--list"}),
            0);
  EXPECT_NE(stdout_.find("ordinal=0 exact=0"), std::string::npos);
  EXPECT_NE(stdout_.find("ordinal=1 exact=4"), std::string::npos);
  EXPECT_NE(stdout_.find("peer=0 requires=--allow-destructive"), std::string::npos);
  expect_rejected(args({"--physical", "--exact", "0"}));
  expect_rejected(args({"--physical", "--allow-destructive", "--exact", "8", "--ordinal", "0"}));
  expect_rejected(args({"--allow-destructive", "--exact", "0"}));
  expect_rejected(
      args({"--physical", "--allow-destructive", "--exact", "0", "--companion-exact", "4"}));
  expect_rejected(args({"--physical", "--kind", "LdsWrongAddress", "--address-vgpr", "2"}));
  expect_rejected(args({"--physical", "--allow-destructive", "--target", "gfx1250"}));
  std::vector<std::string> preview{
      "--input",   input_.string(), "--kernel", "test_kernel", "--physical",
      "--dry-run", "--ordinal",     "0",        "--exact",     "4"};
  expect_rejected(preview);
  EXPECT_NE(stderr_.find("destructive opt-in"), std::string::npos);
  preview.push_back("--allow-destructive");
  ASSERT_EQ(invoke(preview), 0) << stderr_;
  EXPECT_NE(stdout_.find("exact=4 planned=1 members=1"), std::string::npos);
  EXPECT_FALSE(std::filesystem::exists(output_));
  ASSERT_EQ(invoke(args({"--physical", "--allow-destructive", "--exact", "4", "--ordinal", "0"})),
            0)
      << stderr_;
  EXPECT_NE(stdout_.find("physical=true exact=4 logical_mutations=1 members=1"), std::string::npos);
  EXPECT_NE(stderr_.find("may hang"), std::string::npos);
  const FaultMutationContext context(image);
  FaultMutationError error;
  const FailureOr<FaultBarrierInventory> inventory =
      discover_drop_barriers(context, "test_kernel", error, DropProfile::Physical);
  ASSERT_TRUE(inventory.succeeded());
  const FailureOr<DropBarrierSelection> selected = select_physical_drop(
      inventory.value(), {.exact = std::nullopt, .ordinal = 1, .allow_destructive = true}, error);
  ASSERT_TRUE(selected.succeeded());
  const FailureOr<DropBarrierResult> result = apply_drop_barrier(context, selected.value(), error);
  ASSERT_TRUE(result.succeeded());
  EXPECT_EQ(read(output_), result.value().image);
  EXPECT_EQ(read(input_), image);
}

TEST_F(FaultMutationCli, PhysicalClusterPreviewRequiresOptInAndReportsDispatchAssumption) {
  for (const test::DropTargetRow &row : test::kDropRows) {
    if (row.arch != IsaFamily::Cdna5) {
      continue;
    }
    SCOPED_TRACE(row.name);
    const std::vector<uint8_t> image =
        test::make_barrier_elf_for_target(row, {0xbe804ec3u, 0xbf94fffdu, 0xbfb00000u});
    write(input_, image);
    std::vector<std::string> preview{"--input",    input_.string(), "--kernel", "test_kernel",
                                     "--physical", "--dry-run",     "--exact",  "4"};
    expect_rejected(preview);
    EXPECT_NE(stderr_.find("destructive opt-in"), std::string::npos);
    preview.push_back("--allow-destructive");
    ASSERT_EQ(invoke(preview), 0) << stderr_;
    EXPECT_NE(stderr_.find("may hang"), std::string::npos);
    EXPECT_NE(stderr_.find("clustered dispatch with multiple workgroups per cluster"),
              std::string::npos);
    EXPECT_NE(stdout_.find("exact=4 planned=1 members=1"), std::string::npos);
    EXPECT_FALSE(std::filesystem::exists(output_));
    EXPECT_EQ(read(input_), image);
  }
}

TEST_F(FaultMutationCli, PhysicalStandaloneWaitDoesNotChangeLogicalDrop) {
  write(input_, test::make_barrier_elf_for_target(test::kDropRows[2],
                                                  {0xbf940000u, 0xbf940000u, 0xbfb00000u}));
  expect_rejected(args({"--exact", "4"}));
  expect_rejected(args({"--physical", "--ordinal", "2"}));
  ASSERT_EQ(invoke({"--input", input_.string(), "--kernel", "test_kernel", "--physical", "--exact",
                    "4", "--dry-run"}),
            0)
      << stderr_;
  EXPECT_NE(stderr_.find("removes no workgroup synchronization"), std::string::npos);
  EXPECT_EQ(stderr_.find("may hang"), std::string::npos);
  EXPECT_FALSE(std::filesystem::exists(output_));
  ASSERT_EQ(invoke(args({"--physical", "--ordinal", "0", "--exact", "4"})), 0) << stderr_;
  EXPECT_NE(stdout_.find("physical=true exact=4 logical_mutations=1 members=1"), std::string::npos);
  EXPECT_NE(stderr_.find("removes no workgroup synchronization"), std::string::npos);
  EXPECT_TRUE(std::filesystem::exists(output_));
}

TEST_P(FaultMutationCliFamily, ListsSelectsAndEmitsExactLibraryBytes) {
  const test::DropTargetRow &row = GetParam();
  const std::vector<uint8_t> image =
      test::make_barrier_elf_for_target(row, test::make_barrier_words(row));
  write(input_, image);
  const FaultMutationContext context(image);
  FaultMutationError error;
  const FailureOr<FaultBarrierInventory> inventory =
      discover_drop_barriers(context, "test_kernel", error);
  ASSERT_TRUE(inventory.succeeded()) << error.message;
  ASSERT_EQ(inventory.value().barriers().size(), 2u);
  ASSERT_EQ(invoke({"--input", input_.string(), "--kernel", "test_kernel", "--list"}), 0)
      << stderr_;
  for (size_t ordinal = 0; ordinal < 2; ++ordinal) {
    const StaticBarrier &barrier = inventory.value().barriers()[ordinal];
    EXPECT_EQ(barrier.members.size(), row.split ? 2u : 1u);
    std::string members;
    for (const StaticBarrierMember &member : barrier.members) {
      if (!members.empty()) {
        members += ',';
      }
      members += std::to_string(member.offset) + ":4";
    }
    EXPECT_NE(stdout_.find("ordinal=" + std::to_string(ordinal) +
                           " exact=" + std::to_string(barrier.members.front().offset)),
              std::string::npos);
    EXPECT_NE(stdout_.find("members=" + members + "\n"), std::string::npos);
  }
  const std::string target(default_isa_target_registry().find_target(row.target)->id);
  for (const std::string mode : {"default", "ordinal", "exact"}) {
    SCOPED_TRACE(mode);
    const size_t ordinal = mode == "default" ? 0 : 1;
    const StaticBarrier &barrier = inventory.value().barriers()[ordinal];
    std::vector<std::string> options{"--kind", "DropBarrier", "--target", target};
    if (mode == "ordinal") {
      options.insert(options.end(), {"--ordinal", "1"});
    }
    if (mode == "exact") {
      options.insert(options.end(),
                     {"--exact", std::format("{:#x}", barrier.members.front().offset), "--ordinal",
                      "18446744073709551615"});
    }
    ASSERT_EQ(invoke(args(options)), 0) << stderr_;
    const std::vector<uint8_t> mutant = read(output_);
    const std::string expected_stdout = std::format(
        "kind=DropBarrier target={} exact={} logical_mutations=1 members={} output_bytes={}\n",
        target, barrier.members.front().offset, barrier.members.size(), mutant.size());
    EXPECT_EQ(stdout_, expected_stdout);
    const FailureOr<DropBarrierSelection> selection =
        select_drop_barrier(inventory.value(), {.exact = std::nullopt, .ordinal = ordinal}, error);
    ASSERT_TRUE(selection.succeeded());
    const FailureOr<DropBarrierResult> library =
        apply_drop_barrier(context, selection.value(), error);
    ASSERT_TRUE(library.succeeded()) << error.message;
    std::string expected_stderr;
    for (const std::string &assumption : library.value().assumptions) {
      expected_stderr += "rj_code_mutate: assumption: " + assumption + '\n';
    }
    EXPECT_EQ(stderr_, expected_stderr);
    EXPECT_EQ(mutant, library.value().image);
    const std::optional<std::vector<uint8_t>> expected =
        test::expected_drop_image(context, selection.value());
    ASSERT_TRUE(expected);
    ASSERT_EQ(mutant.size(), expected->size());
    EXPECT_EQ(mutant, *expected);
    EXPECT_TRUE(test::matches_drop_output(context, selection.value(), mutant, error).succeeded())
        << error.message;
    const FaultMutationContext fresh(mutant);
    EXPECT_EQ(fresh.source().target_id(), row.target);
    const FailureOr<FaultBarrierInventory> remaining =
        discover_drop_barriers(fresh, "test_kernel", error);
    ASSERT_TRUE(remaining.succeeded()) << error.message;
    ASSERT_EQ(remaining.value().barriers().size(), 1u);
    EXPECT_TRUE(test::same_barrier_members(remaining.value().barriers()[0],
                                           inventory.value().barriers()[1 - ordinal]));
    std::filesystem::remove(output_);
    ASSERT_EQ(invoke(args(options)), 0) << stderr_;
    EXPECT_EQ(stdout_, expected_stdout);
    EXPECT_EQ(read(output_), mutant);
    std::filesystem::remove(output_);
  }
  EXPECT_EQ(read(input_), image);
}

TEST_P(FaultMutationCliFamily, GroupMatchesTwoExactLibrarySelections) {
  const test::DropTargetRow &row = GetParam();
  const std::vector<uint8_t> image =
      test::make_barrier_elf_for_target(row, test::make_barrier_words(row));
  write(input_, image);
  const std::string companion = row.split ? "20" : "16";
  ASSERT_EQ(invoke(args({"--exact", "0x4", "--companion-exact", companion, "--ordinal", "999"})), 0)
      << stderr_;
  EXPECT_NE(stdout_.find("exact=4 companion_exact=" + companion +
                         " logical_mutations=1 members=" + (row.split ? "4 " : "2 ")),
            std::string::npos);
  const FaultMutationContext context(image);
  FaultMutationError error;
  const FailureOr<FaultBarrierInventory> inventory =
      discover_drop_barriers(context, "test_kernel", error);
  ASSERT_TRUE(inventory.succeeded()) << error.message;
  const FailureOr<DropBarrierSelection> first = select_drop_barrier(inventory.value(), {}, error);
  const FailureOr<DropBarrierSelection> second =
      select_drop_barrier(inventory.value(), {.exact = std::nullopt, .ordinal = 1}, error);
  ASSERT_TRUE(first.succeeded());
  ASSERT_TRUE(second.succeeded());
  const FailureOr<DropBarrierSelection> group =
      select_drop_barrier_group(first.value(), second.value(), error);
  ASSERT_TRUE(group.succeeded()) << error.message;
  const FailureOr<DropBarrierResult> library = apply_drop_barrier(context, group.value(), error);
  ASSERT_TRUE(library.succeeded()) << error.message;
  EXPECT_EQ(read(output_), library.value().image);
  EXPECT_TRUE(test::matches_drop_output(context, group.value(), read(output_), error).succeeded());
  EXPECT_EQ(read(input_), image);
}

TEST_F(FaultMutationCli, GroupRejectsInvalidCoordinatesAndLateFailureWithoutOutput) {
  const test::DropTargetRow &row = test::kDropRows[4];
  write(input_, test::make_barrier_elf_for_target(row, test::make_barrier_words(row)));
  for (const std::vector<std::string> &options : std::vector<std::vector<std::string>>{
           {"--companion-exact", "20"},
           {"--exact", "4", "--companion-exact"},
           {"--exact", "4", "--companion-exact", "4"},
           {"--exact", "20", "--companion-exact", "4"},
           {"--exact", "12", "--companion-exact", "20", "--ordinal", "0"},
           {"--exact", "4", "--companion-exact", "28", "--ordinal", "1"},
           {"--exact", "4", "--companion-exact", "20", "--kind", "LdsWrongAddress",
            "--address-vgpr", "6"}}) {
    expect_rejected(args(options));
  }
  const std::vector<uint8_t> image = test::make_out_of_range_group_elf();
  write(input_, image);
  expect_rejected(args({"--exact", "0", "--companion-exact", "8"}));
  EXPECT_NE(stderr_.find("mutation failed"), std::string::npos) << stderr_;
  EXPECT_EQ(read(input_), image);
}

INSTANTIATE_TEST_SUITE_P(TargetWaves, FaultMutationCliFamily, ::testing::ValuesIn(test::kDropRows),
                         [](const ::testing::TestParamInfo<test::DropTargetRow> &info) {
                           return info.param.name;
                         });

TEST_F(FaultMutationCli, ListsLoadAndStoreForms) {
  write(input_, test::make_lds_load_elf(EF_AMDGPU_MACH_AMDGCN_GFX1200));
  ASSERT_EQ(invoke({"--input", input_.string(), "--kernel", "test_kernel", "--kind",
                    "LdsWrongAddress", "--list"}),
            0);
  EXPECT_NE(stdout_.find(
                "ordinal=0 exact=0 address_vgpr=2 address_bank=0 target=gfx1200 form=ds_load_b32"),
            std::string::npos);
  EXPECT_NE(stdout_.find(
                "ordinal=1 exact=8 address_vgpr=1 address_bank=0 target=gfx1200 form=ds_store_b32"),
            std::string::npos);
}

TEST_F(FaultMutationCli, LdsMutationSummaryMatchesSelectedLibraryResultAndEmittedImage) {
  const std::vector<uint8_t> image =
      test::make_lds_load_elf(EF_AMDGPU_MACH_AMDGCN_GFX1200, true, 0);
  write(input_, image);
  const FaultMutationContext source(image);
  FaultMutationError error;
  const FailureOr<LdsInventory> inventory =
      discover_lds_wrong_address(source, "test_kernel", error);
  ASSERT_TRUE(inventory.succeeded()) << error.message;
  const FailureOr<LdsSelection> selection =
      select_lds_wrong_address(inventory.value(), {.exact = std::nullopt, .ordinal = 1}, error);
  ASSERT_TRUE(selection.succeeded()) << error.message;
  const FailureOr<LdsResult> result = apply_lds_wrong_address(source, selection.value(), 7, error);
  ASSERT_TRUE(result.succeeded()) << error.message;
  ASSERT_EQ(result.value().logical_mutation_count, 1u);
  ASSERT_EQ(invoke({"--input", input_.string(), "--output", output_.string(), "--kernel",
                    "test_kernel", "--kind", "LdsWrongAddress", "--exact",
                    std::to_string(selection.value().site().offset), "--ordinal", "999",
                    "--address-vgpr", "7"}),
            0);
  const std::vector<uint8_t> emitted = read(output_);
  ASSERT_EQ(emitted, result.value().image);
  const AmdGpuCodeObject mutant(emitted.data(), emitted.size());
  ASSERT_TRUE(mutant.is_valid());
  EXPECT_EQ(mutant.target_id(), source.source().target_id());
  EXPECT_TRUE(test::lds_output_matches(source, selection.value().site().offset, 7, emitted));
  EXPECT_EQ(stdout_, "kind=LdsWrongAddress target=gfx1200 exact=" +
                         std::to_string(selection.value().site().offset) +
                         " address_vgpr=7 logical_mutations=" +
                         std::to_string(result.value().logical_mutation_count) +
                         " output_bytes=" + std::to_string(emitted.size()) +
                         " affected_owners=1 owner=test_kernel:0:276\n");
  EXPECT_TRUE(stderr_.empty());
}

TEST_F(FaultMutationCli, ListsCdnaAndBankedForms) {
  for (const test::CdnaLdsTarget &target : test::kCdnaLdsTargets) {
    write(input_, test::make_cdna_lds_elf(target));
    ASSERT_EQ(invoke({"--input", input_.string(), "--kernel", "test_kernel", "--kind",
                      "LdsWrongAddress", "--list"}),
              0);
    EXPECT_NE(stdout_.find("form=ds_write_b32"), std::string::npos);
    EXPECT_NE(stdout_.find("form=ds_write_b128"), std::string::npos);
  }
  constexpr std::array<uint32_t, 1> set_bank =
      cdna5::build_sopp(cdna5::kSSetVgprMsbSopp, {.simm16 = 1});
  constexpr std::array<uint32_t, 2> load =
      cdna5::build_vds(cdna5::kDsLoadB32Vds, {.addr = 2, .vdst = 5});
  write(input_, test::make_cdna5_lds_elf({set_bank[0], load[0], load[1]}, 16));
  ASSERT_EQ(invoke({"--input", input_.string(), "--kernel", "test_kernel", "--kind",
                    "LdsWrongAddress", "--list"}),
            0);
  EXPECT_NE(stdout_.find("address_bank=1 target=gfx1250 form=ds_load_b32"), std::string::npos);
}

class FaultLegacyLdsCli : public FaultMutationCli,
                          public testing::WithParamInterface<test::LdsFormCase> {};

TEST_P(FaultLegacyLdsCli, ListExactOrdinalAndMutationMatchLibrary) {
  ASSERT_EQ(test::retained_lds_cases().size(), 145u);
  const test::LdsFormCase &fixture = GetParam();
  const IsaTargetBinding *binding = default_isa_target_registry().find_target(fixture.target);
  ASSERT_NE(binding, nullptr);
  for (bool wave32 : {false, true}) {
    if (wave32 && fixture.arch != IsaFamily::Rdna4) {
      continue;
    }
    SCOPED_TRACE(wave32);
    const std::vector<uint8_t> image = test::make_lds_form_elf(fixture, false, wave32);
    write(input_, image);
    const FaultMutationContext source(image);
    FaultMutationError error;
    const FailureOr<LdsInventory> inventory =
        discover_lds_wrong_address(source, "test_kernel", error);
    ASSERT_TRUE(inventory.succeeded()) << error.message;
    ASSERT_EQ(inventory.value().sites().size(), 1u);
    const LdsSite &site = inventory.value().sites().front();
    EXPECT_EQ(site.offset, 0u);
    EXPECT_EQ(site.form, fixture.form);
    EXPECT_EQ(site.address_vgpr, fixture.words[1] & 255u);
    EXPECT_EQ(site.address_bank, 0u);
    ASSERT_EQ(site.affected_owners.size(), 1u);
    const FaultMutationOwner &owner = site.affected_owners.front();
    const std::vector<std::string> common = {
        "--input", input_.string(),   "--kernel", "test_kernel",
        "--kind",  "LdsWrongAddress", "--target", std::string(binding->id)};
    std::vector<std::string> command = common;
    command.push_back("--list");
    ASSERT_EQ(invoke(command), 0) << stderr_;
    EXPECT_EQ(stdout_, "ordinal=0 exact=0 address_vgpr=" + std::to_string(site.address_vgpr) +
                           " address_bank=0 target=" + std::string(binding->id) + " form=" +
                           std::string(fixture.form) + " affected_owners=1 owner=" + owner.entry +
                           ":" + std::to_string(owner.entry_offset) + ":" +
                           std::to_string(owner.descriptor_file_offset) + "\n");
    const FailureOr<LdsSelection> selected = select_lds_wrong_address(inventory.value(), {}, error);
    ASSERT_TRUE(selected.succeeded()) << error.message;
    const FailureOr<LdsResult> expected =
        apply_lds_wrong_address(source, selected.value(), 6, error);
    ASSERT_TRUE(expected.succeeded()) << error.message;
    for (bool exact : {false, true}) {
      command = common;
      command.insert(command.end(), {"--output", output_.string(), "--address-vgpr", "6"});
      if (exact) {
        command.insert(command.end(), {"--exact", "0", "--ordinal", "999"});
      } else {
        command.insert(command.end(), {"--ordinal", "0"});
      }
      ASSERT_EQ(invoke(command), 0) << stderr_;
      const std::vector<uint8_t> output = read(output_);
      EXPECT_EQ(output, expected.value().image);
      EXPECT_TRUE(test::lds_form_output_matches(source, fixture, 0, 6, output));
      EXPECT_NE(stdout_.find("logical_mutations=1"), std::string::npos);
      ASSERT_TRUE(std::filesystem::remove(output_));
    }
    EXPECT_EQ(read(input_), image);
  }
}

INSTANTIATE_TEST_SUITE_P(RetainedCatalog, FaultLegacyLdsCli,
                         testing::ValuesIn(test::retained_lds_cases()),
                         [](const testing::TestParamInfo<test::LdsFormCase> &info) {
                           return "T" + std::to_string(static_cast<int>(info.param.target)) + "_" +
                                  std::string(info.param.form);
                         });

TEST_F(FaultMutationCli, NewTargetSharedLdsReportsEveryOwnerAndAllocationBoundary) {
  for (rj_code_target_id_t target : {ROCJITSU_CODE_TARGET_GFX1100, ROCJITSU_CODE_TARGET_GFX1251}) {
    for (test::TargetLdsCase fixture : test::target_lds_cases(target)) {
      if (fixture.form.form != "ds_store_b32") {
        continue;
      }
      SCOPED_TRACE(fixture.wave);
      fixture.form.words = {0xd8340104u, 0x00000302u};
      fixture.expected = {0xd8340104u, 0x00000306u};
      const std::vector<uint8_t> image = test::make_target_shared_lds_elf(fixture, {3, 0});
      write(input_, image);
      const FaultMutationContext source(image);
      const uint32_t bound = test::target_lds_allocation(fixture, 0);
      for (const std::string owner : {"test_kernel0", "test_kernel1"}) {
        SCOPED_TRACE(owner);
        FaultMutationError error;
        const FailureOr<LdsInventory> inventory = discover_lds_wrong_address(source, owner, error);
        ASSERT_TRUE(inventory.succeeded()) << error.message;
        ASSERT_EQ(inventory.value().sites().size(), 1u);
        const LdsSite &site = inventory.value().sites().front();
        ASSERT_EQ(site.affected_owners.size(), 2u);
        const std::vector<std::string> common = {"--input", input_.string(), "--kernel",
                                                 owner,     "--kind",        "LdsWrongAddress"};
        std::vector<std::string> command = common;
        command.push_back("--list");
        ASSERT_EQ(invoke(command), 0) << stderr_;
        std::string expected = "ordinal=0 exact=512 address_vgpr=2 address_bank=0 target=" +
                               std::string(default_isa_target_registry().find_target(target)->id) +
                               " form=ds_store_b32 affected_owners=2";
        for (const FaultMutationOwner &affected : site.affected_owners) {
          expected += " owner=" + affected.entry + ":" + std::to_string(affected.entry_offset) +
                      ":" + std::to_string(affected.descriptor_file_offset);
        }
        EXPECT_EQ(stdout_, expected + "\n");
        const FailureOr<LdsSelection> selected =
            select_lds_wrong_address(inventory.value(), {}, error);
        ASSERT_TRUE(selected.succeeded()) << error.message;
        const FailureOr<LdsResult> library =
            apply_lds_wrong_address(source, selected.value(), bound - 1, error);
        ASSERT_TRUE(library.succeeded()) << error.message;
        command = common;
        command.insert(command.end(), {"--exact", "512", "--ordinal", "999", "--address-vgpr",
                                       std::to_string(bound - 1), "--output", output_.string()});
        ASSERT_EQ(invoke(command), 0) << stderr_;
        const std::vector<uint8_t> output = read(output_);
        EXPECT_EQ(output, library.value().image);
        EXPECT_TRUE(test::target_lds_output_matches(source, fixture, 512, bound - 1, output));
        EXPECT_NE(stdout_.find("affected_owners=2 owner=test_kernel0:"), std::string::npos);
        EXPECT_NE(stdout_.find(" owner=test_kernel1:"), std::string::npos);
        ASSERT_TRUE(std::filesystem::remove(output_));
        command = common;
        command.insert(command.end(), {"--exact", "512", "--address-vgpr", std::to_string(bound),
                                       "--output", output_.string()});
        EXPECT_NE(invoke(command), 0);
        EXPECT_FALSE(std::filesystem::exists(output_));
        EXPECT_EQ(read(input_), image);
      }
    }
  }
}

TEST_F(FaultMutationCli, Gfx1251SharedBankDisagreementCannotPublishAMutant) {
  const test::TargetLdsCase fixture = test::target_lds_cases(ROCJITSU_CODE_TARGET_GFX1251).front();
  const std::array<uint32_t, 1> bank_one = {
      cdna5::build_sopp(cdna5::kSSetVgprMsbSopp, {.simm16 = 1})[0]};
  const std::array<uint32_t, 1> bank_zero = {
      cdna5::build_sopp(cdna5::kSSetVgprMsbSopp, {.simm16 = 0})[0]};
  const std::vector<uint8_t> image =
      test::make_target_shared_lds_elf(fixture, {16, 16}, bank_one, bank_zero);
  write(input_, image);
  for (const std::string owner : {"test_kernel0", "test_kernel1"}) {
    ASSERT_EQ(invoke({"--input", input_.string(), "--kernel", owner, "--kind", "LdsWrongAddress",
                      "--list"}),
              0)
        << stderr_;
    EXPECT_TRUE(stdout_.empty());
    EXPECT_NE(invoke({"--input", input_.string(), "--kernel", owner, "--kind", "LdsWrongAddress",
                      "--exact", "512", "--address-vgpr", "6", "--output", output_.string()}),
              0);
    EXPECT_FALSE(std::filesystem::exists(output_));
    EXPECT_EQ(read(input_), image);
  }
}

TEST_F(FaultMutationCli, HelpCapabilitiesAndArguments) {
  EXPECT_EQ(invoke({"--help"}), 0);
  EXPECT_NE(stdout_.find("NAMED_BAR_CNT"), std::string::npos);
  EXPECT_NE(stdout_.find("wait immediate to match the joined ID"), std::string::npos);
  EXPECT_NE(stdout_.find("finish init before the first required signal"), std::string::npos);
  EXPECT_NE(stdout_.find("BarrierParticipantCount requires --exact SIGNAL and --participant-count"),
            std::string::npos);
  EXPECT_NE(stdout_.find("--companion-exact"), std::string::npos);
  EXPECT_NE(stdout_.find("Exact takes precedence"), std::string::npos);
  EXPECT_NE(stdout_.find("LdsWrongAddress admits gfx1100/gfx1200/gfx1201 wave32/wave64 scalar"),
            std::string::npos);
  EXPECT_NE(stdout_.find("gfx1251 wave32 scalar/two-address forms."), std::string::npos);
  EXPECT_NE(stdout_.find("allocated --address-vgpr"), std::string::npos);
  EXPECT_NE(stdout_.find("LDS output lists every affected owner when a helper is shared."),
            std::string::npos);
  EXPECT_NE(stdout_.find("Selected subword and transpose forms are also supported."),
            std::string::npos);
  EXPECT_NE(stdout_.find("the first member of a barrier, or the LDS instruction"),
            std::string::npos);
  EXPECT_EQ(invoke({"--capabilities"}), 0);
  const std::string capabilities = stdout_;
  EXPECT_NE(capabilities.find("target=gfx1250 wave=32 form=split-pair named=immediate-1..16"),
            std::string::npos);
  EXPECT_NE(capabilities.find("physical=standalone-wait-0,destructive-pair-member"),
            std::string::npos);
  EXPECT_NE(capabilities.find("kind=BarrierIdScope target=gfx1201 wave=64 form=split-pair "
                              "exact=signal destinations=-2"),
            std::string::npos);
  EXPECT_NE(capabilities.find("kind=BarrierIdScope target=gfx1251 wave=32 form=split-pair "
                              "exact=signal destinations=-1,-2,-3,-4"),
            std::string::npos);
  EXPECT_NE(capabilities.find("kind=BarrierIdScope target=gfx1251 wave=32 form=named-lifecycle "
                              "exact=signal destinations=1..16"),
            std::string::npos);
  for (const std::string target : {"gfx1250", "gfx1251"}) {
    EXPECT_NE(capabilities.find("kind=BarrierParticipantCount target=" + target +
                                " wave=32 form=literal-m0 exact=signal counts=1..63"),
              std::string::npos);
  }
  EXPECT_NE(capabilities.find("ordered exact group of two"), std::string::npos);
  EXPECT_EQ(std::count(capabilities.begin(), capabilities.end(), '\n'),
            319 + static_cast<std::ptrdiff_t>(atomic_wrong_address_capabilities().size() +
                                              atomic_weaken_order_capabilities().size() +
                                              ordinary_wrong_address_capabilities().size() +
                                              ordinary_weaken_order_capabilities().size()));
  EXPECT_NE(capabilities.find("kind=LdsWrongAddress target=gfx1250 wave=32 "
                              "form=ds_store_b32 admission=proven-all-owners\n"),
            std::string::npos);
  EXPECT_NE(capabilities.find("kind=LdsWrongAddress target=gfx1250 wave=32 "
                              "form=ds_load_b32 admission=proven-all-owners\n"),
            std::string::npos);
  constexpr std::string_view lds1200 = "kind=LdsWrongAddress target=gfx1200 wave=64 "
                                       "form=ds_store_b32 admission=proven-all-owners\n";
  constexpr std::string_view lds1201 = "kind=LdsWrongAddress target=gfx1201 wave=64 "
                                       "form=ds_store_b32 admission=proven-all-owners\n";
  ASSERT_NE(capabilities.find(lds1200), std::string::npos);
  ASSERT_NE(capabilities.find(lds1201), std::string::npos);
  for (const std::string target : {"gfx1200", "gfx1201"}) {
    EXPECT_NE(capabilities.find("kind=LdsWrongAddress target=" + target +
                                " wave=64 form=ds_load_b32 admission=proven-all-owners\n"),
              std::string::npos);
  }
  for (const std::string target : {"gfx1200", "gfx1201"}) {
    for (const std::string form : {"ds_store_b32", "ds_load_b32"}) {
      EXPECT_NE(capabilities.find("kind=LdsWrongAddress target=" + target +
                                  " wave=32 form=" + form + " admission=proven-all-owners\n"),
                std::string::npos);
    }
  }
  for (const std::string target : {"gfx942", "gfx950"}) {
    for (const std::string form : {"ds_write_b32", "ds_write_b128"}) {
      EXPECT_NE(capabilities.find("kind=LdsWrongAddress target=" + target +
                                  " wave=64 form=" + form + " admission=proven-all-owners\n"),
                std::string::npos);
    }
  }
  const std::vector<LdsCapability> lds_capabilities = lds_wrong_address_capabilities();
  ASSERT_EQ(lds_capabilities.size(), 299u);
  for (const LdsCapability &capability : lds_capabilities) {
    const IsaTargetBinding *target = default_isa_target_registry().find_target(capability.target);
    ASSERT_NE(target, nullptr);
    const std::string line = "kind=LdsWrongAddress target=" + std::string(target->id) +
                             " wave=" + std::to_string(capability.wave_size) +
                             " form=" + std::string(capability.form) +
                             " admission=proven-all-owners\n";
    const size_t position = capabilities.find(line);
    ASSERT_NE(position, std::string::npos) << line;
    EXPECT_EQ(capabilities.find(line, position + line.size()), std::string::npos) << line;
  }
  for (const FaultMutationCapability &capability : fault_mutation_capabilities()) {
    const std::string target(default_isa_target_registry().find_target(capability.target)->id);
    EXPECT_NE(capabilities.find("kind=DropBarrier target=" + target +
                                " wave=" + std::to_string(capability.wave_size)),
              std::string::npos);
  }
  write(input_, test::make_barrier_elf_for_target(test::kDropRows[4],
                                                  test::make_barrier_words(test::kDropRows[4])));
  for (const std::vector<std::string> &options :
       std::vector<std::vector<std::string>>{{"--kind", "MoveBarrierPair"},
                                             {"--ordinal", "-1"},
                                             {"--ordinal", "1junk"},
                                             {"--ordinal", "18446744073709551616"},
                                             {"--exact", "0x"},
                                             {"--exact", "no"},
                                             {"--kind"},
                                             {"--unknown"},
                                             {"--ordinal", "0", "--ordinal", "1"},
                                             {"--target", "gfx1251"},
                                             {"--target", "bogus"},
                                             {"--list"}}) {
    expect_rejected(args(options));
  }
  expect_rejected({});
  expect_rejected({"--input", input_.string(), "--output", output_.string()});
}

TEST_F(FaultMutationCli, EqualsSyntaxPreservesSelectionAndSummary) {
  const test::DropTargetRow &row = test::kDropRows[4];
  const std::vector<uint8_t> image =
      test::make_barrier_elf_for_target(row, test::make_barrier_words(row));
  write(input_, image);
  const FaultMutationContext context(image);
  FaultMutationError error;
  const FailureOr<FaultBarrierInventory> inventory =
      discover_drop_barriers(context, "test_kernel", error);
  ASSERT_TRUE(inventory.succeeded()) << error.message;
  ASSERT_EQ(inventory.value().barriers().size(), 2u);
  const StaticBarrier &barrier = inventory.value().barriers()[1];
  ASSERT_EQ(barrier.members.size(), 2u);
  const std::string target(default_isa_target_registry().find_target(row.target)->id);
  ASSERT_EQ(invoke({"--input", input_.string(), "--kernel", "test_kernel", "--list"}), 0)
      << stderr_;
  const std::string listing = stdout_;
  ASSERT_EQ(invoke({"--input=" + input_.string(), "--kernel=test_kernel", "--kind=DropBarrier",
                    "--target=" + target, "--list=true"}),
            0)
      << stderr_;
  EXPECT_EQ(stdout_, listing);
  EXPECT_TRUE(stderr_.empty());
  EXPECT_FALSE(std::filesystem::exists(output_));
  const FailureOr<DropBarrierSelection> selection =
      select_drop_barrier(inventory.value(), {.exact = std::nullopt, .ordinal = 1}, error);
  ASSERT_TRUE(selection.succeeded()) << error.message;
  const FailureOr<DropBarrierResult> library =
      apply_drop_barrier(context, selection.value(), error);
  ASSERT_TRUE(library.succeeded()) << error.message;
  for (const std::string &exact : {std::to_string(barrier.members.front().offset),
                                   std::format("{:#x}", barrier.members.front().offset)}) {
    SCOPED_TRACE(exact);
    ASSERT_EQ(invoke({"--input=" + input_.string(), "--kernel=test_kernel", "--kind=DropBarrier",
                      "--target=" + target, "--output=" + output_.string(), "--exact=" + exact,
                      "--ordinal=0"}),
              0)
        << stderr_;
    const std::vector<uint8_t> mutant = read(output_);
    EXPECT_EQ(mutant, library.value().image);
    EXPECT_EQ(stdout_,
              std::format("kind=DropBarrier target={} exact={} logical_mutations=1 members={} "
                          "output_bytes={}\n",
                          target, barrier.members.front().offset, barrier.members.size(),
                          mutant.size()));
    EXPECT_TRUE(test::matches_drop_output(context, selection.value(), mutant, error).succeeded())
        << error.message;
    EXPECT_EQ(read(input_), image);
    std::filesystem::remove(output_);
  }
}

TEST_F(FaultMutationCli, SharedParserRejectsAmbiguousAndMalformedArguments) {
  const test::DropTargetRow &row = test::kDropRows[4];
  const std::vector<uint8_t> image =
      test::make_barrier_elf_for_target(row, test::make_barrier_words(row));
  write(input_, image);
  const std::vector<std::vector<std::string>> rejected_arguments = {
      args({"--ordinal=0", "--ordinal", "1"}),
      args({"--kernel=test_kernel"}),
      {"--input", input_.string(), "--kernel", "test_kernel", "--list", "--list=true"},
      {"--help", "--help=true"},
      args({"--exact"}),
      {"--input", input_.string(), "--kernel", "test_kernel", "--output", "--list"},
      args({"--target="}),
      args({"--ordinal="}),
      args({"--exact="}),
      args({"--unknown=value"}),
      args({"unexpected"}),
      args({"--", "--unknown"}),
      args({"--help"}),
      args({"--capabilities"}),
      {"--help", "--capabilities"},
      {"--capabilities", "--help"},
      {"--help", "--unknown"},
      {"--help", "unexpected"},
      args({"--help=false"}),
      args({"--capabilities=0"}),
      args({"--list=false"}),
      {"--input", input_.string(), "--kernel", "test_kernel", "--list", "--ordinal=0"},
      {"--input", input_.string(), "--kernel", "test_kernel", "--list", "--exact=0"},
      args({"--ordinal=18446744073709551616"}),
      args({"--exact=0x10000000000000000"}),
      args({"--exact=-0"}),
      args({"--ordinal=1junk"})};
  for (const std::vector<std::string> &arguments : rejected_arguments) {
    SCOPED_TRACE(::testing::PrintToString(arguments));
    expect_rejected(arguments);
    EXPECT_FALSE(std::filesystem::exists(root_ / "--list"));
    EXPECT_EQ(read(input_), image);
  }
  for (const std::string exact : {"18446744073709551615", "0xffffffffffffffff"}) {
    SCOPED_TRACE(exact);
    expect_rejected(args({"--exact=" + exact, "--ordinal=0"}));
    EXPECT_NE(stderr_.find("selection failed: code=InvalidParameters offset=18446744073709551615 "),
              std::string::npos)
        << stderr_;
    EXPECT_EQ(read(input_), image);
  }
}

TEST_F(FaultMutationCli, GeneratedHelpListsRegisteredFlagsAndValuePlaceholders) {
  ASSERT_EQ(invoke({"--help"}), 0) << stderr_;
  const std::string help = stdout_;
  for (const std::string_view entry :
       {"--input FILE\n", "--output NEW-FILE\n", "--kernel ENTRY\n", "--kind KIND\n",
        "--barrier-id ID\n", "--target GFX-NAME\n", "--exact TEXT-OFFSET\n", "--ordinal N\n",
        "--list\n", "--capabilities\n", "--help\n"}) {
    SCOPED_TRACE(entry);
    EXPECT_NE(help.find(entry), std::string::npos) << help;
  }
  EXPECT_TRUE(stderr_.empty());
  EXPECT_FALSE(std::filesystem::exists(output_));
  ASSERT_EQ(invoke({"--help=true"}), 0) << stderr_;
  EXPECT_EQ(stdout_, help);
  EXPECT_TRUE(stderr_.empty());
  EXPECT_FALSE(std::filesystem::exists(output_));
}

TEST_F(FaultMutationCli, SelectionAndMalformedInputsFailWithoutPublication) {
  const test::DropTargetRow &row = test::kDropRows[4];
  const std::vector<uint8_t> image =
      test::make_barrier_elf_for_target(row, test::make_barrier_words(row));
  write(input_, image);
  expect_rejected(args({"--ordinal", "2"}));
  EXPECT_NE(stderr_.find("code=OrdinalOutOfRange"), std::string::npos) << stderr_;
  for (const uint64_t offset : {0, 5, 8, 12, 16, 9999}) {
    SCOPED_TRACE(offset);
    expect_rejected(args({"--exact", std::to_string(offset), "--ordinal", "0"}));
    EXPECT_NE(stderr_.find("no complete barrier starts at .text offset " + std::to_string(offset) +
                           " for this entry"),
              std::string::npos)
        << stderr_;
    EXPECT_NE(stderr_.find("code=InvalidParameters"), std::string::npos) << stderr_;
    EXPECT_NE(stderr_.find("offset=" + std::to_string(offset) + ' '), std::string::npos) << stderr_;
    EXPECT_EQ(stderr_.find("BadIdentity"), std::string::npos) << stderr_;
  }
  expect_rejected({"--input", input_.string(), "--kernel", "test", "--output", output_.string()});
  for (const std::string name : {"missing.hsaco", "."}) {
    expect_rejected({"--input", (root_ / name).string(), "--kernel", "test_kernel", "--output",
                     output_.string()});
  }
  for (size_t size : {size_t{0}, size_t{10}, image.size() - 1}) {
    write(input_, std::span(image).first(size));
    expect_rejected(args());
  }
  // Empty inventories and a corrupt final physical member must not become half-drops.
  for (const std::vector<uint32_t> &words : std::vector<std::vector<uint32_t>>{
           {checked_encoding(build_s_endpgm(row.arch))},
           {test::kSignal, test::kMov, 0xffffffffu, checked_encoding(build_s_endpgm(row.arch))},
           {test::kSignal, test::kMov, checked_encoding(build_s_endpgm(row.arch))}}) {
    write(input_, test::make_barrier_elf_for_target(row, words));
    expect_rejected(args());
  }
  for (int field : {EI_CLASS, EI_DATA, EI_OSABI}) {
    std::vector<uint8_t> malformed = image;
    malformed[static_cast<size_t>(field)] = 0;
    write(input_, malformed);
    expect_rejected(args());
  }
  for (uint16_t type : {uint16_t{ET_REL}, uint16_t{2}}) {
    std::vector<uint8_t> malformed = image;
    std::memcpy(malformed.data() + offsetof(Elf64_Ehdr, e_type), &type, sizeof(type));
    write(input_, malformed);
    expect_rejected(args());
  }
  for (const std::string magic : {"__CLANG_OFFLOAD_BUNDLE__", "!<arch>\n"}) {
    write(input_, std::span(reinterpret_cast<const uint8_t *>(magic.data()), magic.size()));
    expect_rejected(args());
  }
  write(input_, image);
  std::filesystem::resize_file(input_, 256 * 1024 * 1024 + 1);
  expect_rejected(args());
  EXPECT_NE(stderr_.find("bounded input"), std::string::npos);
}

TEST_F(FaultMutationCli, UnknownKernelListsDescriptorEntries) {
  const test::DropTargetRow &row = test::kDropRows[7];
  for (const bool siblings : {false, true}) {
    SCOPED_TRACE(siblings);
    const std::vector<uint8_t> image =
        test::make_barrier_elf_for_target(row, test::make_barrier_words(row), siblings);
    write(input_, image);
    for (const bool list : {false, true}) {
      SCOPED_TRACE(list);
      std::vector<std::string> arguments = {"--input", input_.string(), "--kernel",
                                            "missing_kernel"};
      if (list) {
        arguments.push_back("--list");
      } else {
        arguments.insert(arguments.end(), {"--output", output_.string()});
      }
      expect_rejected(std::move(arguments));
      EXPECT_NE(stderr_.find("discovery failed: code=BadIdentity"), std::string::npos);
      EXPECT_NE(stderr_.find("descriptor entries:"), std::string::npos);
      if (siblings) {
        EXPECT_NE(stderr_.find("test_kernel0"), std::string::npos);
        EXPECT_NE(stderr_.find("test_kernel1"), std::string::npos);
      } else {
        EXPECT_NE(stderr_.find("test_kernel"), std::string::npos);
      }
      EXPECT_EQ(stderr_.find("offset="), std::string::npos);
      EXPECT_EQ(read(input_), image);
    }
  }
}

TEST_F(FaultMutationCli, PreservesTypedDiscoveryAndSelectionErrors) {
  const test::DropTargetRow &row = test::kDropRows[4];
  std::vector<uint8_t> image =
      test::make_barrier_elf_for_target(row, test::make_barrier_words(row));
  write(input_, image);
  expect_rejected(
      {"--input", input_.string(), "--kernel", "missing", "--output", output_.string()});
  EXPECT_NE(stderr_.find("discovery failed: code=BadIdentity"), std::string::npos) << stderr_;
  EXPECT_EQ(stderr_.find("offset="), std::string::npos) << stderr_;
  image[EI_DATA] = 0;
  write(input_, image);
  expect_rejected(args());
  EXPECT_NE(stderr_.find("discovery failed: code=UnsupportedForm"), std::string::npos) << stderr_;
  image[EI_DATA] = ELFDATA2LSB;
  const uint32_t unsupported = EF_AMDGPU_MACH_AMDGCN_GFX90A;
  std::memcpy(image.data() + offsetof(Elf64_Ehdr, e_flags), &unsupported, sizeof(unsupported));
  write(input_, image);
  expect_rejected(args());
  EXPECT_NE(stderr_.find("discovery failed: code=UnsupportedTarget"), std::string::npos) << stderr_;
  write(input_,
        test::make_barrier_elf_for_target(row, {checked_encoding(build_s_endpgm(row.arch))}));
  expect_rejected(args());
  EXPECT_NE(stderr_.find("selection failed: code=NoCandidates"), std::string::npos) << stderr_;
  EXPECT_EQ(stderr_.find("offset="), std::string::npos) << stderr_;
}

TEST_F(FaultMutationCli, EmissionFailureDoesNotPublishOutput) {
  const std::vector<uint8_t> image = test::make_out_of_range_second_member_elf();
  write(input_, image);
  ASSERT_EQ(invoke({"--input", input_.string(), "--kernel", "test_kernel", "--list"}), 0)
      << stderr_;
  EXPECT_NE(stdout_.find("ordinal=0 exact=0 "), std::string::npos) << stdout_;
  expect_rejected(args({"--exact", "0"}));
  EXPECT_NE(stderr_.find("mutation failed: code=ValidationFailure"), std::string::npos) << stderr_;
  EXPECT_NE(stderr_.find("return branch exceeds s_branch simm16"), std::string::npos) << stderr_;
  EXPECT_EQ(read(input_), image);
}

TEST_F(FaultMutationCli, FailedStdoutReturnsOutputIoError) {
  const test::DropTargetRow &row = test::kDropRows[4];
  const std::vector<uint8_t> image =
      test::make_barrier_elf_for_target(row, test::make_barrier_words(row));
  write(input_, image);
  for (const std::vector<std::string> &arguments : std::vector<std::vector<std::string>>{
           {"--help"},
           {"--capabilities"},
           {"--input", input_.string(), "--kernel", "test_kernel", "--list"},
           args()}) {
    SCOPED_TRACE(::testing::PrintToString(arguments));
    EXPECT_EQ(invoke(arguments, {.stdout_failure = StreamFailure::FullDevice}), 3) << stderr_;
    EXPECT_NE(stderr_.find("cannot write/flush stdout"), std::string::npos) << stderr_;
  }
  // The complete file survives a later failure to report the mutation summary.
  const FaultMutationContext mutant(read(output_));
  FaultMutationError error;
  const FailureOr<FaultBarrierInventory> remaining =
      discover_drop_barriers(mutant, "test_kernel", error);
  ASSERT_TRUE(remaining.succeeded()) << error.message;
  EXPECT_EQ(remaining.value().barriers().size(), 1u);
  EXPECT_EQ(read(input_), image);
}

TEST_F(FaultMutationCli, FailedAssumptionOutputDoesNotReportSuccess) {
  const test::DropTargetRow &row = test::kDropRows[4];
  const std::vector<uint8_t> image =
      test::make_barrier_elf_for_target(row, test::make_barrier_words(row));
  write(input_, image);
  EXPECT_EQ(invoke(args(), {.stderr_failure = StreamFailure::FullDevice}), 3);
  EXPECT_TRUE(stdout_.empty());
  expect_complete_output(image, read(output_));
  EXPECT_EQ(read(input_), image);
}

TEST_F(FaultMutationCli, ClosedOutputPipesReturnOutputIoError) {
  const test::DropTargetRow &row = test::kDropRows[4];
  const std::vector<uint8_t> image =
      test::make_barrier_elf_for_target(row, test::make_barrier_words(row));
  write(input_, image);
  for (const std::vector<std::string> &arguments : std::vector<std::vector<std::string>>{
           {"--help"},
           {"--capabilities"},
           {"--input", input_.string(), "--kernel", "test_kernel", "--list"},
           args()}) {
    SCOPED_TRACE(::testing::PrintToString(arguments));
    EXPECT_EQ(invoke(arguments, {.stdout_failure = StreamFailure::ClosedPipe}), 3) << stderr_;
    EXPECT_NE(stderr_.find("cannot write/flush stdout"), std::string::npos) << stderr_;
  }
  // A summary failure preserves the same complete mutant as an assumption failure.
  const std::vector<uint8_t> mutant = read(output_);
  expect_complete_output(image, mutant);
  std::filesystem::remove(output_);
  EXPECT_EQ(invoke(args(), {.stderr_failure = StreamFailure::ClosedPipe}), 3);
  EXPECT_TRUE(stdout_.empty());
  EXPECT_EQ(read(output_), mutant);
  EXPECT_EQ(read(input_), image);
}

TEST_F(FaultMutationCli, RejectsIllegalWavesAndForms) {
  for (test::DropTargetRow row : {test::kDropRows[6], test::kDropRows[7]}) {
    row.wave_size = row.wave_size == 32 ? 64 : 32;
    write(input_, test::make_barrier_elf_for_target(row, test::make_barrier_words(row)));
    expect_rejected(args());
  }
  const test::DropTargetRow &row = test::kDropRows[4];
  // Named signal/wait cannot be admitted by the CLI as builtin complete Drop.
  write(input_, test::make_barrier_elf_for_target(
                    row, {0xbe804e80u, 0xbf940000u, checked_encoding(build_s_endpgm(row.arch))}));
  expect_rejected(args());
}

TEST_F(FaultMutationCli, RejectsTrapBarriersBeforeSelectingUserBarrier) {
  for (const test::DropTargetRow &row : test::kDropRows) {
    if (!row.split) {
      continue;
    }
    SCOPED_TRACE(row.name);
    for (const int32_t id : {-2, -4}) {
      SCOPED_TRACE(id);
      const uint32_t signal = 0xbe804e00u | static_cast<uint32_t>(192 - id);
      const uint32_t wait = 0xbf940000u | static_cast<uint16_t>(id);
      const std::vector<uint8_t> image =
          test::make_barrier_elf_for_target(row, {signal, wait, test::kSignal, test::kWait,
                                                  checked_encoding(build_s_endpgm(row.arch))});
      const std::string_view diagnostic =
          row.arch == IsaFamily::Rdna4 && id == -4 ? "invalid scalar source selector" : "trap-only";
      write(input_, image);
      expect_rejected({"--input", input_.string(), "--kernel", "test_kernel", "--list"});
      EXPECT_NE(stderr_.find(diagnostic), std::string::npos) << stderr_;
      expect_rejected(args());
      EXPECT_NE(stderr_.find(diagnostic), std::string::npos) << stderr_;
      EXPECT_EQ(read(input_), image);
    }
  }
}

TEST_F(FaultMutationCli, EmitsAdmittedClusterBarrierAtExactOffsetZero) {
  for (const test::DropTargetRow &row : {test::kDropRows[4], test::kDropRows[5]}) {
    SCOPED_TRACE(row.name);
    const int32_t id = -3;
    const uint32_t signal = 0xbe804e00u | static_cast<uint32_t>(192 - id);
    const uint32_t wait = 0xbf940000u | static_cast<uint16_t>(id);
    const std::vector<uint8_t> image = test::make_barrier_elf_for_target(
        row, {signal, wait, checked_encoding(build_s_endpgm(row.arch))});
    write(input_, image);
    ASSERT_EQ(invoke({"--input", input_.string(), "--kernel", "test_kernel", "--list"}), 0)
        << stderr_;
    EXPECT_NE(stdout_.find("exact=0"), std::string::npos);
    EXPECT_NE(stdout_.find("id=-3 scope=cluster members=0:4,4:4"), std::string::npos);
    ASSERT_EQ(invoke(args({"--exact", "0", "--ordinal", "18446744073709551615"})), 0) << stderr_;
    EXPECT_NE(stderr_.find("Same-block membership does not prove barrier convergence."),
              std::string::npos)
        << stderr_;
    EXPECT_NE(stderr_.find("Execution and detector qualification have not been performed."),
              std::string::npos)
        << stderr_;
    for (const std::string_view required_fact :
         {"Cluster barrier -3 assumes a clustered dispatch with multiple workgroups per cluster",
          "it is inert otherwise", "exactly one signal per workgroup",
          "after workgroup synchronization", "every wave waiting",
          "does not verify workgroup size or this protocol"}) {
      EXPECT_NE(stderr_.find(required_fact), std::string::npos) << required_fact << '\n' << stderr_;
    }
    expect_complete_output(image, read(output_));
    EXPECT_EQ(read(input_), image);
    std::filesystem::remove(output_);
  }
}

TEST_F(FaultMutationCli, SharedAbiAndFixedCdna5WaveAdmission) {
  test::DropTargetRow row = test::kDropRows[4];
  // kernel_wavefront_size() fixes CDNA5 at Wave32 irrespective of the RDNA bit.
  row.wave_size = 64;
  std::vector<uint8_t> image =
      test::make_barrier_elf_for_target(row, test::make_barrier_words(row));
  image[EI_ABIVERSION] = ELFABIVERSION_AMDGPU_HSA_V4;
  write(input_, image);
  ASSERT_EQ(invoke(args()), 0) << stderr_;
  const std::vector<uint8_t> mutant = read(output_);
  expect_complete_output(image, mutant);
  ASSERT_GT(mutant.size(), static_cast<size_t>(EI_ABIVERSION));
  EXPECT_EQ(mutant[EI_ABIVERSION], ELFABIVERSION_AMDGPU_HSA_V4);
  EXPECT_EQ(read(input_), image);
}

TEST_F(FaultMutationCli, ExactSiblingEntryPreservesUnselectedKernel) {
  const test::DropTargetRow &row = test::kDropRows[4];
  const std::vector<uint8_t> image =
      test::make_barrier_elf_for_target(row, test::make_barrier_words(row), true);
  write(input_, image);
  expect_rejected({"--input", input_.string(), "--kernel", "test_kernel1", "--exact", "4",
                   "--output", output_.string()});
  ASSERT_EQ(invoke({"--input", input_.string(), "--kernel", "test_kernel1", "--output",
                    output_.string()}),
            0)
      << stderr_;
  const FaultMutationContext context(image);
  FaultMutationError error;
  const FailureOr<FaultBarrierInventory> inventory =
      discover_drop_barriers(context, "test_kernel1", error);
  ASSERT_TRUE(inventory.succeeded()) << error.message;
  const FailureOr<DropBarrierSelection> selected =
      select_drop_barrier(inventory.value(), {}, error);
  ASSERT_TRUE(selected.succeeded());
  const FailureOr<DropBarrierResult> mutant = apply_drop_barrier(context, selected.value(), error);
  ASSERT_TRUE(mutant.succeeded());
  EXPECT_EQ(read(output_), mutant.value().image);
  expect_complete_output(image, read(output_), "test_kernel1");
  const FaultMutationContext fresh(read(output_));
  const FailureOr<FaultBarrierInventory> sibling =
      discover_drop_barriers(fresh, "test_kernel0", error);
  ASSERT_TRUE(sibling.succeeded()) << error.message;
  EXPECT_EQ(sibling.value().barriers().size(), 2u);
  EXPECT_EQ(read(input_), image);
}

TEST_F(FaultMutationCli, RejectsAmbiguousEntryAndUnsupportedConcreteTarget) {
  const test::DropTargetRow &row = test::kDropRows[4];
  std::vector<uint8_t> image =
      test::make_barrier_elf_for_target(row, test::make_barrier_words(row), true);
  const AmdGpuCodeObject source(image.data(), image.size());
  const CodeObjectPatcher patcher(source);
  for (const Elf64_Shdr &section : patcher.section_headers()) {
    if (section.sh_type != SHT_SYMTAB) {
      continue;
    }
    Elf64_Sym first = {}, second = {};
    std::memcpy(&first, image.data() + section.sh_offset + sizeof(Elf64_Sym), sizeof(first));
    std::memcpy(&second, image.data() + section.sh_offset + 2 * sizeof(Elf64_Sym), sizeof(second));
    second.st_name = first.st_name;
    std::memcpy(image.data() + section.sh_offset + 2 * sizeof(Elf64_Sym), &second, sizeof(second));
  }
  write(input_, image);
  expect_rejected(
      {"--input", input_.string(), "--kernel", "test_kernel0", "--output", output_.string()});
  EXPECT_EQ(read(input_), image);
  image = test::make_barrier_elf_for_target(row, test::make_barrier_words(row));
  // A model provider is linked for gfx90a, but its family has no Drop recipe.
  const uint32_t unsupported = EF_AMDGPU_MACH_AMDGCN_GFX90A;
  std::memcpy(image.data() + offsetof(Elf64_Ehdr, e_flags), &unsupported, sizeof(unsupported));
  write(input_, image);
  expect_rejected(args());
  EXPECT_EQ(read(input_), image);
}

TEST_F(FaultMutationCli, FileFailuresPreserveInputAndExistingDestination) {
  const test::DropTargetRow &row = test::kDropRows[4];
  const std::vector<uint8_t> image =
      test::make_barrier_elf_for_target(row, test::make_barrier_words(row));
  write(input_, image);
  for (const std::filesystem::path &destination : {input_, root_ / "absent" / "output", root_}) {
    EXPECT_EQ(invoke({"--input", input_.string(), "--kernel", "test_kernel", "--output",
                      destination.string()}),
              3)
        << stderr_;
    EXPECT_EQ(read(input_), image);
  }
  write(output_, image);
  EXPECT_EQ(invoke(args()), 3);
  EXPECT_EQ(read(output_), image);
  std::filesystem::remove(output_);
  for (bool hardlink : {false, true}) {
    if (hardlink) {
      std::filesystem::create_hard_link(input_, output_);
    } else {
      std::filesystem::create_symlink(input_, output_);
    }
    EXPECT_EQ(invoke(args()), 3);
    EXPECT_EQ(read(input_), image);
    EXPECT_EQ(read(output_), image);
    std::filesystem::remove(output_);
  }
  std::filesystem::create_symlink(root_ / "missing", output_);
  EXPECT_EQ(invoke(args()), 3);
  EXPECT_TRUE(std::filesystem::is_symlink(output_));
  EXPECT_FALSE(std::filesystem::exists(root_ / "missing"));
  std::filesystem::remove(output_);
  EXPECT_EQ(invoke(args(), {.limit_write = true}), 3) << stderr_;
  EXPECT_NE(stderr_.find("write/close"), std::string::npos);
  EXPECT_FALSE(std::filesystem::exists(output_));
  EXPECT_EQ(read(input_), image);
}

TEST_F(FaultMutationCli, ListsTwoAddressForms) {
  for (const test::TwoAddressTarget &target : test::kTwoAddressTargets) {
    for (bool wave32 : {false, true}) {
      if (target.cdna && wave32) {
        continue;
      }
      SCOPED_TRACE(static_cast<int>(target.target));
      SCOPED_TRACE(wave32);
      write(input_, test::make_two_address_elf(target, wave32));
      ASSERT_EQ(invoke({"--input", input_.string(), "--kernel", "test_kernel", "--kind",
                        "LdsWrongAddress", "--list"}),
                0);
      EXPECT_NE(stdout_.find(target.cdna ? "form=ds_read2_b64" : "form=ds_load_2addr_b64"),
                std::string::npos);
      EXPECT_NE(stdout_.find(target.cdna ? "form=ds_write2st64_b64" : "form=ds_store_2addr_b32"),
                std::string::npos);
    }
  }
}

TEST_F(FaultMutationCli, ListsSubwordAndTransposeForms) {
  for (const test::LdsFormCase &fixture : test::kSubwordCases) {
    for (bool wave32 : {false, true}) {
      if (fixture.arch != IsaFamily::Rdna4 && wave32) {
        continue;
      }
      SCOPED_TRACE(wave32);
      SCOPED_TRACE(fixture.form);
      write(input_, test::make_lds_form_elf(fixture, false, wave32));
      ASSERT_EQ(invoke({"--input", input_.string(), "--kernel", "test_kernel", "--kind",
                        "LdsWrongAddress", "--list"}),
                0);
      EXPECT_NE(stdout_.find("form=" + std::string(fixture.form)), std::string::npos);
    }
  }
}

TEST_F(FaultMutationCli, ListsRemainingSubwordForms) {
  for (const test::LdsFormCase &fixture : test::kRemainingSubwordCases) {
    for (bool wave32 : {false, true}) {
      if (fixture.arch != IsaFamily::Rdna4 && wave32) {
        continue;
      }
      SCOPED_TRACE(wave32);
      SCOPED_TRACE(fixture.form);
      SCOPED_TRACE(static_cast<int>(fixture.target));
      write(input_, test::make_lds_form_elf(fixture, false, wave32));
      ASSERT_EQ(invoke({"--input", input_.string(), "--kernel", "test_kernel", "--kind",
                        "LdsWrongAddress", "--list"}),
                0);
      EXPECT_NE(stdout_.find("form=" + std::string(fixture.form)), std::string::npos);
    }
  }
}

TEST_F(FaultMutationCli, Rdna4Wave32ListsSourceSites) {
  for (const std::pair<uint32_t, const char *> &row :
       std::array<std::pair<uint32_t, const char *>, 2>{
           {{EF_AMDGPU_MACH_AMDGCN_GFX1200, "gfx1200"},
            {EF_AMDGPU_MACH_AMDGCN_GFX1201, "gfx1201"}}}) {
    const uint32_t machine = row.first;
    const char *target = row.second;
    SCOPED_TRACE(target);
    write(input_, test::make_lds_load_elf(machine, true, 0));
    ASSERT_EQ(invoke({"--input", input_.string(), "--kernel", "test_kernel", "--kind",
                      "LdsWrongAddress", "--list"}),
              0)
        << stderr_;
    EXPECT_NE(stdout_.find(
                  "ordinal=0 exact=0 address_vgpr=2 address_bank=0 target=" + std::string(target) +
                  " form=ds_load_b32 affected_owners=1 owner=test_kernel:0:276\n"),
              std::string::npos);
    EXPECT_NE(stdout_.find(
                  "ordinal=1 exact=8 address_vgpr=1 address_bank=0 target=" + std::string(target) +
                  " form=ds_store_b32 affected_owners=1 owner=test_kernel:0:276\n"),
              std::string::npos);
  }
}

TEST_F(FaultMutationCli, SharedLdsDisclosesBothOwnersAndMatchesLibrary) {
  std::vector<uint8_t> image = test::make_shared_lds_elf(false);
  constexpr size_t offset = 0x100 + 131 * sizeof(uint32_t) + sizeof(amdhsa::kernel_descriptor_t);
  amdhsa::kernel_descriptor_t sibling = {};
  std::memcpy(&sibling, image.data() + offset, sizeof(sibling));
  RJ_AMDHSA_BITS_SET(sibling.kernel_code_properties,
                     amdhsa::KERNEL_CODE_PROPERTY_ENABLE_WAVEFRONT_SIZE32, 1);
  std::memcpy(image.data() + offset, &sibling, sizeof(sibling));
  write(input_, image);
  const FaultMutationContext source(image);
  for (std::string_view entry : {"test_kernel0", "test_kernel1"}) {
    SCOPED_TRACE(entry);
    const std::vector<std::string> common = {
        "--input", input_.string(), "--kernel", std::string(entry), "--kind", "LdsWrongAddress"};
    std::vector<std::string> list = common;
    list.push_back("--list");
    ASSERT_EQ(invoke(list), 0) << stderr_;
    EXPECT_NE(stdout_.find("affected_owners=2"), std::string::npos);
    EXPECT_NE(stdout_.find("owner=test_kernel0:"), std::string::npos);
    EXPECT_NE(stdout_.find("owner=test_kernel1:"), std::string::npos);
    FaultMutationError error;
    const FailureOr<LdsInventory> inventory = discover_lds_wrong_address(source, entry, error);
    ASSERT_TRUE(inventory.succeeded()) << error.message;
    const FailureOr<LdsSelection> selection =
        select_lds_wrong_address(inventory.value(), {}, error);
    ASSERT_TRUE(selection.succeeded());
    const FailureOr<LdsResult> expected =
        apply_lds_wrong_address(source, selection.value(), 1, error);
    ASSERT_TRUE(expected.succeeded()) << error.message;
    for (const std::vector<std::string> &selector :
         {std::vector<std::string>{"--ordinal", "0"},
          std::vector<std::string>{"--exact", "512", "--ordinal", "999"}}) {
      std::vector<std::string> command = common;
      command.insert(command.end(), {"--output", output_.string(), "--address-vgpr", "1"});
      command.insert(command.end(), selector.begin(), selector.end());
      ASSERT_EQ(invoke(command), 0) << stderr_;
      EXPECT_NE(stdout_.find("affected_owners=2"), std::string::npos);
      EXPECT_NE(stdout_.find("owner=test_kernel0:"), std::string::npos);
      EXPECT_NE(stdout_.find("owner=test_kernel1:"), std::string::npos);
      EXPECT_EQ(stdout_, "kind=LdsWrongAddress target=gfx1201 exact=512 address_vgpr=1 "
                         "logical_mutations=1 output_bytes=" +
                             std::to_string(expected.value().image.size()) +
                             " affected_owners=2 owner=test_kernel0:0:780 "
                             "owner=test_kernel1:256:844\n");
      EXPECT_EQ(read(output_), expected.value().image);
      EXPECT_TRUE(test::lds_owner_output_matches(source, 512, 1, read(output_)));
      ASSERT_TRUE(std::filesystem::remove(output_));
    }
  }
  EXPECT_NE(invoke({"--input", input_.string(), "--kernel", "unrelated", "--kind",
                    "LdsWrongAddress", "--list"}),
            0);
  EXPECT_NE(stderr_.find("test_kernel0"), std::string::npos);
  EXPECT_NE(stderr_.find("test_kernel1"), std::string::npos);
  EXPECT_FALSE(std::filesystem::exists(output_));
}

TEST_F(FaultMutationCli, RecoveredSharedLdsListsOwnersAndRejectsGrowth) {
  const std::vector<uint8_t> image = test::make_shared_lds_elf(true);
  write(input_, image);
  const FaultMutationContext source(image);
  for (std::string_view entry : {"test_kernel0", "test_kernel1"}) {
    SCOPED_TRACE(entry);
    ASSERT_EQ(invoke({"--input", input_.string(), "--kernel", std::string(entry), "--kind",
                      "LdsWrongAddress", "--list"}),
              0)
        << stderr_;
    EXPECT_NE(stdout_.find("affected_owners=2"), std::string::npos);
    EXPECT_NE(stdout_.find("owner=test_kernel0:"), std::string::npos);
    EXPECT_NE(stdout_.find("owner=test_kernel1:"), std::string::npos);
    FaultMutationError error;
    const FailureOr<LdsInventory> inventory = discover_lds_wrong_address(source, entry, error);
    ASSERT_TRUE(inventory.succeeded()) << error.message;
    const FailureOr<LdsSelection> selection =
        select_lds_wrong_address(inventory.value(), {}, error);
    ASSERT_TRUE(selection.succeeded());
    EXPECT_TRUE(apply_lds_wrong_address(source, selection.value(), 1, error).failed());
    const std::string expected_error = error.message;
    EXPECT_NE(invoke({"--input", input_.string(), "--kernel", std::string(entry), "--kind",
                      "LdsWrongAddress", "--output", output_.string(), "--address-vgpr", "1",
                      "--exact", "512", "--ordinal", "999"}),
              0);
    EXPECT_NE(stderr_.find(expected_error), std::string::npos);
    EXPECT_TRUE(stdout_.empty());
    EXPECT_FALSE(std::filesystem::exists(output_));
    EXPECT_EQ(read(input_), image);
  }
}

} // namespace
} // namespace rocjitsu
