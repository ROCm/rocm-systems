// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#include "launch_preload.h"
#include "scoped_temp.h"

#include <algorithm>
#include <cstdlib>
#include <filesystem>
#include <gtest/gtest.h>
#include <optional>
#include <string>
#include <system_error>
#include <utility>
#include <vector>

#include <sys/wait.h>
#include <unistd.h>

namespace {

class ScopedUnsetLdPreload {
public:
  ScopedUnsetLdPreload() {
    if (const char *value = std::getenv("LD_PRELOAD")) {
      original_value_ = value;
    }
    unset_result_ = unsetenv("LD_PRELOAD");
  }

  ~ScopedUnsetLdPreload() {
    if (original_value_) {
      setenv("LD_PRELOAD", original_value_->c_str(), 1);
    }
  }

  int unset_result() const { return unset_result_; }

private:
  std::optional<std::string> original_value_;
  int unset_result_ = -1;
};

class ScopedEnvironmentVariable {
public:
  ScopedEnvironmentVariable(std::string name, std::string value) : name_(std::move(name)) {
    if (const char *original = std::getenv(name_.c_str())) {
      original_value_ = original;
    }
    set_result_ = setenv(name_.c_str(), value.c_str(), 1);
  }

  ~ScopedEnvironmentVariable() {
    if (original_value_) {
      setenv(name_.c_str(), original_value_->c_str(), 1);
    } else {
      unsetenv(name_.c_str());
    }
  }

  int set_result() const { return set_result_; }

private:
  std::string name_;
  std::optional<std::string> original_value_;
  int set_result_ = -1;
};

std::vector<std::string> copy_environment(char *const *envp) {
  std::vector<std::string> entries;
  while (*envp != nullptr) {
    entries.emplace_back(*envp);
    ++envp;
  }
  EXPECT_EQ(nullptr, *envp);
  return entries;
}

void expect_ld_preload_eq(const rocjitsu::launcher::LaunchEnvironment &environment,
                          const std::string &expected) {
  const char *ld_preload = environment.get("LD_PRELOAD");
  ASSERT_NE(nullptr, ld_preload);
  EXPECT_EQ(expected, ld_preload);
}

#if defined(RJ_EXPECT_SHARED_ASAN_RUNTIME) || defined(RJ_EXPECT_SHARED_TSAN_RUNTIME)
std::string canonical_existing_path(const std::filesystem::path &path) {
  std::error_code ec;
  std::filesystem::path canonical = std::filesystem::canonical(path, ec);
  return ec ? std::string{} : canonical.string();
}
#endif

#if !defined(RJ_EXPECT_SHARED_ASAN_RUNTIME) && !defined(RJ_EXPECT_SHARED_TSAN_RUNTIME)
void expect_no_sanitizer_preload_order() {
  const std::string interposer = "/tmp/librocjitsu.so";
  const std::string existing = "/tmp/libexisting.so";
  rocjitsu::launcher::LaunchEnvironment environment;
  environment.set("LD_PRELOAD", existing);

  ASSERT_TRUE(rocjitsu::launcher::find_loaded_asan_runtime().empty());
  ASSERT_TRUE(rocjitsu::launcher::find_loaded_tsan_runtime().empty());

  rocjitsu::launcher::prepend_launch_preloads(environment, interposer);

  expect_ld_preload_eq(environment, interposer + ":" + existing);
}
#endif

} // namespace

TEST(LaunchPreloadTest, EnvpCacheRebuildsAfterSet) {
  const std::string name = "RJ_LAUNCH_ENV_CACHE_TEST_" + std::to_string(getpid());
  const std::string before = name + "=before";
  const std::string after = name + "=after";
  rocjitsu::launcher::LaunchEnvironment environment;
  environment.set(name, "before");

  const std::vector<std::string> initial = copy_environment(environment.envp());
  EXPECT_NE(std::ranges::find(initial, before), initial.end());

  environment.set(name, "after");

  const std::vector<std::string> rebuilt = copy_environment(environment.envp());
  EXPECT_EQ(std::ranges::find(rebuilt, before), rebuilt.end());
  EXPECT_NE(std::ranges::find(rebuilt, after), rebuilt.end());
}

TEST(LaunchPreloadTest, CanStartWithoutParentEnvironment) {
  const std::string name = "RJ_LAUNCH_ENV_CLEAR_TEST_" + std::to_string(getpid());
  ScopedEnvironmentVariable variable(name, "parent");
  ASSERT_EQ(variable.set_result(), 0);

  rocjitsu::launcher::LaunchEnvironment inherited;
  EXPECT_STREQ(inherited.get(name), "parent");

  rocjitsu::launcher::LaunchEnvironment clean(rocjitsu::launcher::ParentEnvironment::Omit);
  EXPECT_EQ(clean.get(name), nullptr);

  clean.set(name, "child");
  EXPECT_STREQ(clean.get(name), "child");
}

TEST(LaunchPreloadTest, FailedExecRestoresOriginalEnvironment) {
  const std::string name = "RJ_LAUNCH_ENV_EXEC_RESTORE_TEST_" + std::to_string(getpid());
  ScopedEnvironmentVariable variable(name, "parent");
  ASSERT_EQ(variable.set_result(), 0);

  {
    rocjitsu::launcher::LaunchEnvironment environment(rocjitsu::launcher::ParentEnvironment::Omit);
    environment.set(name, "child");
    char executable[] = "/definitely-not-a-rocjitsu-test-executable";
    char *argv[] = {executable, nullptr};

    EXPECT_EQ(rocjitsu::launcher::execvp_with_environment(executable, argv, environment), -1);
  }

  ASSERT_NE(std::getenv(name.c_str()), nullptr);
  EXPECT_STREQ(std::getenv(name.c_str()), "parent");
}

TEST(LaunchPreloadTest, DbtGuestToolsDisableAutomaticHotswapLoading) {
  rocjitsu::launcher::LaunchEnvironment environment;
  environment.set("HSA_HOTSWAP_ENABLE", "1");
  environment.set("HSA_HOTSWAP_DISABLE", "0");
  environment.set("HSA_TOOLS_DISABLE_REGISTER", "0");
  environment.set("HSA_TOOLS_LIB", "/tmp/libother-tool.so");

  rocjitsu::launcher::configure_dbt_guest_tool_environment(environment,
                                                           "/tmp/librocjitsu_hooks.so");

  EXPECT_STREQ("0", environment.get("HSA_HOTSWAP_ENABLE"));
  EXPECT_STREQ("1", environment.get("HSA_HOTSWAP_DISABLE"));
  EXPECT_STREQ("1", environment.get("HSA_TOOLS_DISABLE_REGISTER"));
  EXPECT_STREQ("/tmp/librocjitsu_hooks.so", environment.get("HSA_TOOLS_LIB"));
}

TEST(LaunchPreloadTest, NoAsanPrependsInterposerBeforeExistingPreload) {
#if defined(RJ_EXPECT_SHARED_ASAN_RUNTIME) || defined(RJ_EXPECT_SHARED_TSAN_RUNTIME)
  GTEST_SKIP() << "shared sanitizer builds exercise sanitizer ordering cases";
#else
  expect_no_sanitizer_preload_order();
#endif
}

TEST(LaunchPreloadTest, UnsetLdPreloadUsesInterposerOnly) {
#if defined(RJ_EXPECT_SHARED_ASAN_RUNTIME) || defined(RJ_EXPECT_SHARED_TSAN_RUNTIME)
  GTEST_SKIP() << "shared sanitizer builds include the sanitizer runtime";
#else
  ScopedUnsetLdPreload scoped_unset;
  ASSERT_EQ(0, scoped_unset.unset_result());

  const std::string interposer = "/tmp/librocjitsu.so";
  rocjitsu::launcher::LaunchEnvironment environment;
  ASSERT_EQ(nullptr, environment.get("LD_PRELOAD"));

  rocjitsu::launcher::prepend_launch_preloads(environment, interposer);

  expect_ld_preload_eq(environment, interposer);
#endif
}

TEST(LaunchPreloadTest, EmptyLdPreloadUsesInterposerOnly) {
#if defined(RJ_EXPECT_SHARED_ASAN_RUNTIME) || defined(RJ_EXPECT_SHARED_TSAN_RUNTIME)
  GTEST_SKIP() << "shared sanitizer builds include the sanitizer runtime";
#else
  const std::string interposer = "/tmp/librocjitsu.so";
  rocjitsu::launcher::LaunchEnvironment environment;
  environment.set("LD_PRELOAD", "");

  rocjitsu::launcher::prepend_launch_preloads(environment, interposer);

  expect_ld_preload_eq(environment, interposer);
#endif
}

TEST(LaunchPreloadTest, SanitizerNamedExecutableAliasDoesNotPreloadExecutable) {
#if defined(RJ_EXPECT_SHARED_ASAN_RUNTIME) || defined(RJ_EXPECT_SHARED_TSAN_RUNTIME)
  GTEST_SKIP() << "shared sanitizer builds exercise sanitizer ordering cases";
#else
  if (std::getenv("RJ_LAUNCH_PRELOAD_ALIAS_CHILD")) {
    expect_no_sanitizer_preload_order();
    return;
  }

  std::error_code ec;
  const std::filesystem::path exe = std::filesystem::read_symlink("/proc/self/exe", ec);
  ASSERT_FALSE(ec) << ec.message();

  rocjitsu::test::ScopedTempDirectory temp_dir_owner;
  ASSERT_TRUE(temp_dir_owner.initialize("rocjitsu-launch-preload-"));
  const std::filesystem::path temp_dir(temp_dir_owner.path());

  static constexpr const char *alias_names[] = {"launch-asan-preload-test",
                                                "launch-tsan-preload-test"};
  for (const char *alias_name : alias_names) {
    const std::filesystem::path alias = temp_dir / alias_name;
    std::filesystem::create_symlink(exe, alias, ec);
    ASSERT_FALSE(ec) << ec.message();

    pid_t pid = fork();
    ASSERT_NE(-1, pid);
    if (pid == 0) {
      setenv("RJ_LAUNCH_PRELOAD_ALIAS_CHILD", "1", 1);
      const std::string alias_string = alias.string();
      execl(alias_string.c_str(), alias_string.c_str(),
            "--gtest_filter=LaunchPreloadTest."
            "SanitizerNamedExecutableAliasDoesNotPreloadExecutable",
            nullptr);
      _exit(127);
    }

    int status = 0;
    ASSERT_EQ(pid, waitpid(pid, &status, 0));
    ASSERT_TRUE(WIFEXITED(status));
    EXPECT_EQ(0, WEXITSTATUS(status));
  }
#endif
}

TEST(LaunchPreloadTest, SharedAsanPrependsAsanBeforeInterposerAndExistingPreload) {
#if !defined(RJ_EXPECT_SHARED_ASAN_RUNTIME)
  GTEST_SKIP() << "requires a shared-ASan build";
#else
  const std::string interposer = "/tmp/librocjitsu.so";
  const std::string existing = "/tmp/libexisting.so";
  const std::string expected_asan = canonical_existing_path(RJ_EXPECTED_SHARED_ASAN_RUNTIME);
  rocjitsu::launcher::LaunchEnvironment environment;
  environment.set("LD_PRELOAD", existing);

  ASSERT_FALSE(expected_asan.empty()) << RJ_EXPECTED_SHARED_ASAN_RUNTIME;
  EXPECT_EQ(expected_asan, rocjitsu::launcher::find_loaded_asan_runtime());

  rocjitsu::launcher::prepend_launch_preloads(environment, interposer);

  expect_ld_preload_eq(environment, expected_asan + ":" + interposer + ":" + existing);
#endif
}

TEST(LaunchPreloadTest, SharedTsanPrependsTsanBeforeInterposerAndExistingPreload) {
#if !defined(RJ_EXPECT_SHARED_TSAN_RUNTIME)
  GTEST_SKIP() << "requires a shared-TSan build";
#else
  const std::string interposer = "/tmp/librocjitsu.so";
  const std::string existing = "/tmp/libexisting.so";
  const std::string expected_tsan = canonical_existing_path(RJ_EXPECTED_SHARED_TSAN_RUNTIME);
  rocjitsu::launcher::LaunchEnvironment environment;
  environment.set("LD_PRELOAD", existing);

  ASSERT_FALSE(expected_tsan.empty()) << RJ_EXPECTED_SHARED_TSAN_RUNTIME;
  EXPECT_EQ(expected_tsan, rocjitsu::launcher::find_loaded_tsan_runtime());

  rocjitsu::launcher::prepend_launch_preloads(environment, interposer);

  expect_ld_preload_eq(environment, expected_tsan + ":" + interposer + ":" + existing);
#endif
}
