// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

/// @file daemon_test.cpp
/// @brief Runs HIP kernel tests through the rocjitsu daemon via RPC.
///
/// Each test starts a daemon process, runs the HIP test binary with
/// LD_PRELOAD as a subprocess, verifies the result, and tears down the
/// daemon. CMake's rj_add_test_path stores paths in a generated data object.

#include "instruction_failure_test_util.h"
#include "sanitizer_diagnostic_test_util.h"
#include "scoped_temp.h"
#include "shell_quote.h"
#include "syscall_error_filter.h"

#include "rocjitsu/kmd/linux/syscall_compat.h"

#include <flatbuffers/util.h>
#include <gtest/gtest.h>

#include <array>
#include <cerrno>
#include <chrono>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <string>
#include <string_view>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/un.h>
#include <sys/wait.h>
#include <thread>
#include <unistd.h>

namespace {

using rocjitsu::test::initialize_runtime_directory;
using rocjitsu::test::ScopedTempDirectory;

using rocjitsu::test::shell_quote;

struct ProcessResult {
  std::string output;
  int exit_code = -1;
};

bool daemon_ready(const std::string &path) {
  int fd = socket(AF_UNIX, SOCK_STREAM | SOCK_CLOEXEC, 0);
  if (fd < 0) {
    return false;
  }
  sockaddr_un addr{};
  addr.sun_family = AF_UNIX;
  path.copy(addr.sun_path, sizeof(addr.sun_path) - 1);
  bool ok = connect(fd, reinterpret_cast<sockaddr *>(&addr), sizeof(addr)) == 0;
  close(fd);
  return ok;
}

/// Call only in a forked child before exec.
void redirect_output_or_exit(const std::string &path) {
  const int output = open(path.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0600);
  if (output < 0 || dup2(output, STDOUT_FILENO) < 0 || dup2(output, STDERR_FILENO) < 0) {
    _exit(127);
  }
  close(output);
}

bool wait_for_exit(pid_t pid, int &status, std::chrono::seconds timeout) {
  const auto deadline = std::chrono::steady_clock::now() + timeout;
  do {
    const pid_t exited = waitpid(pid, &status, WNOHANG);
    if (exited == pid) {
      return true;
    }
    if (exited < 0 && errno != EINTR) {
      return false;
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(10));
  } while (std::chrono::steady_clock::now() < deadline);
  return false;
}

std::string read_file(const std::string &path) {
  std::ifstream input(path);
  return {std::istreambuf_iterator<char>(input), std::istreambuf_iterator<char>()};
}

struct TestPaths {
  std::string daemon_bin = RJ_DAEMON_BIN;
  std::string daemon_config = RJ_DAEMON_CONFIG;
  std::string sanitizer_preload = RJ_DAEMON_SANITIZER_PRELOAD;
  std::string preload_lib = RJ_PRELOAD_LIB;
  std::string hip_vector_add_bin = RJ_HIP_VECTOR_ADD_BIN;
  std::string hip_memcpy_bin = RJ_HIP_MEMCPY_BIN;
  std::string hip_instruction_failure_bin = RJ_HIP_INSTRUCTION_FAILURE_BIN;
  std::string daemon_logging_config = RJ_DAEMON_LOGGING_CONFIG;
  std::string interposer_dup_bin = RJ_INTERPOSER_DUP_BIN;
};

std::filesystem::path resolve_relative_to_exe(const std::filesystem::path &exe_dir,
                                              const char *path) {
  std::filesystem::path candidate(path);
  if (!candidate.is_absolute()) {
    candidate = exe_dir / candidate;
  }
  return candidate.lexically_normal();
}

std::filesystem::path current_exe_dir() {
  std::error_code ec;
  std::filesystem::path exe = std::filesystem::read_symlink("/proc/self/exe", ec);
  if (ec) {
    return {};
  }
  return exe.parent_path();
}

bool installed_paths_exist(const TestPaths &paths) {
  return std::filesystem::exists(paths.daemon_bin) &&
         std::filesystem::exists(paths.daemon_config) &&
         std::filesystem::exists(paths.preload_lib) &&
         std::filesystem::exists(paths.hip_vector_add_bin) &&
         std::filesystem::exists(paths.hip_memcpy_bin) &&
         std::filesystem::exists(paths.daemon_logging_config) &&
         std::filesystem::exists(paths.interposer_dup_bin);
}

TestPaths installed_paths(const std::filesystem::path &exe_dir) {
  return {
      resolve_relative_to_exe(exe_dir, RJ_INSTALLED_DAEMON_BIN).string(),
      resolve_relative_to_exe(exe_dir, RJ_INSTALLED_DAEMON_CONFIG).string(),
      RJ_DAEMON_SANITIZER_PRELOAD,
      resolve_relative_to_exe(exe_dir, RJ_INSTALLED_PRELOAD_LIB).string(),
      resolve_relative_to_exe(exe_dir, RJ_INSTALLED_HIP_VECTOR_ADD_BIN).string(),
      resolve_relative_to_exe(exe_dir, RJ_INSTALLED_HIP_MEMCPY_BIN).string(),
      resolve_relative_to_exe(exe_dir, RJ_INSTALLED_HIP_INSTRUCTION_FAILURE_BIN).string(),
      resolve_relative_to_exe(exe_dir, RJ_INSTALLED_DAEMON_LOGGING_CONFIG).string(),
      resolve_relative_to_exe(exe_dir, RJ_INSTALLED_INTERPOSER_DUP_BIN).string(),
  };
}

TestPaths &test_paths() {
  static TestPaths paths = [] {
    std::filesystem::path exe_dir = current_exe_dir();
    if (!exe_dir.empty()) {
      TestPaths installed = installed_paths(exe_dir);
      if (installed_paths_exist(installed)) {
        return installed;
      }
    }
    return TestPaths{};
  }();
  return paths;
}

const char *daemon_bin() { return test_paths().daemon_bin.c_str(); }

const char *daemon_config() { return test_paths().daemon_config.c_str(); }

const char *sanitizer_preload() { return test_paths().sanitizer_preload.c_str(); }

const char *preload_lib() { return test_paths().preload_lib.c_str(); }

const char *hip_vector_add_bin() { return test_paths().hip_vector_add_bin.c_str(); }

const char *hip_memcpy_bin() { return test_paths().hip_memcpy_bin.c_str(); }

#ifdef RJ_HAS_INSTRUCTION_FAILURE_TEST
const char *hip_instruction_failure_bin() {
  return test_paths().hip_instruction_failure_bin.c_str();
}
#endif

const char *daemon_logging_config() { return test_paths().daemon_logging_config.c_str(); }
const char *interposer_dup_bin() { return test_paths().interposer_dup_bin.c_str(); }

TEST(RocjitsuCliDaemon, LaunchesApplicationAfterDaemonIsReady) {
  ScopedTempDirectory directory;
  ASSERT_TRUE(initialize_runtime_directory(directory, "rj-l-"));
  const std::string &tmp_dir = directory.path();
  const std::string runtime_dir = tmp_dir + "/rocjitsu";
  const std::string socket_path = runtime_dir + "/daemon.sock";

  const pid_t launcher = fork();
  ASSERT_GE(launcher, 0) << "fork failed: " << strerror(errno);
  if (launcher == 0) {
    setenv("XDG_RUNTIME_DIR", tmp_dir.c_str(), 1);
    setenv("ROCJITSU_RUNTIME_DIR", runtime_dir.c_str(), 1);
    execl(daemon_bin(), daemon_bin(), "--daemon", "--config", daemon_config(), "--",
          hip_vector_add_bin(), "--gtest_filter=HipVectorAddTest.CorrectResult", nullptr);
    _exit(127);
  }

  int status = 0;
  ASSERT_EQ(waitpid(launcher, &status, 0), launcher);
  EXPECT_TRUE(WIFEXITED(status));
  EXPECT_EQ(WEXITSTATUS(status), 0);

  const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
  while (std::filesystem::exists(socket_path) && std::chrono::steady_clock::now() < deadline) {
    std::this_thread::sleep_for(std::chrono::milliseconds(20));
  }
  EXPECT_FALSE(std::filesystem::exists(socket_path));
}

TEST(RocjitsuCliDaemon, VacantStandardSlotsRemainVacantOnlyInTheApplication) {
  // The readiness pipe can take two low numbers. Releasing it must
  // leave the daemon able to allocate even after the application
  // restores its own files. Exercise each pair and the fully vacant case.
  for (unsigned mask : {3u, 5u, 6u, 7u}) {
    SCOPED_TRACE(mask);
    ScopedTempDirectory directory;
    ASSERT_TRUE(initialize_runtime_directory(directory, "rj-l-"));
    const std::string runtime = directory.path() + "/rocjitsu";
    std::string check;
    for (int fd = 0; fd <= STDERR_FILENO; ++fd) {
      check += "[ -L /proc/self/fd/" + std::to_string(fd) + " ] ";
      check += (mask & (1u << fd)) ? "&& exit 42\n" : "|| exit 43\n";
    }
    check += "exec \"$1\" --gtest_filter=InterposerDupTest.TrackedMunmapFailureUsesLibcErrno "
             "</dev/null >/dev/null 2>/dev/null";
    const pid_t launcher = fork();
    ASSERT_GE(launcher, 0);
    if (launcher == 0) {
      setenv("XDG_RUNTIME_DIR", directory.path().c_str(), 1);
      setenv("ROCJITSU_RUNTIME_DIR", runtime.c_str(), 1);
      for (int fd = 0; fd <= STDERR_FILENO; ++fd) {
        if (mask & (1u << fd)) {
          close(fd);
        }
      }
      execl(daemon_bin(), daemon_bin(), "--daemon", "--config", daemon_config(), "--", "/bin/sh",
            "-c", check.c_str(), "stdio", interposer_dup_bin(), nullptr);
      _exit(127);
    }
    int status = 0;
    ASSERT_EQ(waitpid(launcher, &status, 0), launcher);
    ASSERT_TRUE(WIFEXITED(status));
    EXPECT_EQ(WEXITSTATUS(status), 0);
  }
}

class DaemonTest : public ::testing::Test {
protected:
  // Config the daemon is launched with. The base fixture uses the plain KMD
  // config; subclasses can synthesize a config (e.g. to enable plugins) into
  // tmp_dir_ and return its path.
  virtual std::string daemon_config_for_test() { return daemon_config(); }

  void SetUp() override {
    // Give each daemon socket its own directory so parallel tests cannot collide.
    ASSERT_TRUE(initialize_runtime_directory(tmp_dir_, "rj-d-"));
    runtime_dir_ = tmp_dir_.path() + "/rocjitsu";
    sock_path_ = runtime_dir_ + "/daemon.sock";

    ASSERT_NO_FATAL_FAILURE(config_path_ = daemon_config_for_test());
    ASSERT_FALSE(config_path_.empty()) << "daemon config unavailable";

    daemon_pid_ = fork();
    ASSERT_GE(daemon_pid_, 0) << "fork failed: " << strerror(errno);

    if (daemon_pid_ == 0) {
      redirect_output_or_exit(tmp_dir_.path() + "/daemon.log");
      setenv("XDG_RUNTIME_DIR", tmp_dir_.path().c_str(), 1);
      setenv("ROCJITSU_RUNTIME_DIR", runtime_dir_.c_str(), 1);
      execl(daemon_bin(), daemon_bin(), "--daemon", "--config", config_path_.c_str(), nullptr);
      _exit(127);
    }

    auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(30);
    while (std::chrono::steady_clock::now() < deadline) {
      if (daemon_ready(sock_path_)) {
        return;
      }
      int status = 0;
      if (waitpid(daemon_pid_, &status, WNOHANG) > 0) {
        daemon_pid_ = -1;
        FAIL() << "daemon exited before creating socket";
      }
      std::this_thread::sleep_for(std::chrono::milliseconds(50));
    }
    FAIL() << "daemon socket not created after 30s";
  }

  void TearDown() override {
    if (daemon_pid_ > 0) {
      int status = 0;
      bool exited = false;
      if (expected_daemon_exit_ != EXIT_SUCCESS) {
        // Fatal VM failures must stop the daemon without a teardown signal.
        // SIGTERM sent after its signal-wait loop has ended can remain pending
        // until the CLI restores its signal mask, replacing the failure exit.
        exited = wait_for_exit(daemon_pid_, status, std::chrono::seconds(5));
        EXPECT_TRUE(exited) << "daemon did not exit after a fatal VM failure";
      }
      if (!exited) {
        EXPECT_EQ(kill(daemon_pid_, SIGTERM), 0);
        EXPECT_EQ(waitpid(daemon_pid_, &status, 0), daemon_pid_);
      }
      EXPECT_TRUE(WIFEXITED(status)) << "daemon exit status=" << status;
      if (WIFEXITED(status)) {
        EXPECT_EQ(WEXITSTATUS(status), expected_daemon_exit_);
      }
      EXPECT_FALSE(std::filesystem::exists(sock_path_));
      daemon_pid_ = -1;
    }
    if (tmp_dir_.path().empty()) {
      return;
    }
    const std::string output = read_file(tmp_dir_.path() + "/daemon.log");
    EXPECT_FALSE(rocjitsu::test::has_unexpected_failure_diagnostic(output))
        << "daemon output contains " << rocjitsu::test::kUnexpectedFailureDiagnostics;
    if (expected_daemon_diagnostic_) {
      const ::testing::Matcher<const std::string &> diagnostic =
          ::testing::ContainsRegex(expected_daemon_diagnostic_);
      EXPECT_TRUE(diagnostic.Matches(output))
          << "expected daemon diagnostic: " << expected_daemon_diagnostic_;
    }
    if (HasFailure()) {
      std::fputs(output.c_str(), stderr);
    }
  }

  ProcessResult run_hip_test(const char *binary, const char *gtest_filter,
                             bool signal_exit = false) {
    // CTest sets ROCJITSU_RUNTIME_DIR for isolation and the RPC layer prefers it
    // over XDG_RUNTIME_DIR. Override both here so the daemon and all client
    // subprocesses agree on the same socket and config-path directory.
    std::string cmd = "ROCJITSU_RUNTIME_DIR=";
    cmd += shell_quote(runtime_dir_);
    cmd += " XDG_RUNTIME_DIR=";
    cmd += shell_quote(tmp_dir_.path());
    cmd += " LD_PRELOAD=";
    cmd += sanitizer_preload();
    cmd += preload_lib();
    // Apply HIP runtime suppressions only to this client, leaving the daemon
    // and its simulator threads subject to full TSan checking.
    if (signal_exit) {
      // Deliberate pthread_exit from a seccomp handler loads the unwinder.
      // Leave the other client diagnostics and all daemon checks enabled.
      cmd += " TSAN_OPTIONS=\"${ROCJITSU_TEST_HIP_TSAN_OPTIONS:-$TSAN_OPTIONS}:report_signal_"
             "unsafe=0\"";
    } else if (std::getenv("ROCJITSU_TEST_HIP_TSAN_OPTIONS")) {
      cmd += " TSAN_OPTIONS=\"$ROCJITSU_TEST_HIP_TSAN_OPTIONS\"";
    }
    cmd += " HSA_ENABLE_SDMA=1 ";
    cmd += binary;
    if (gtest_filter && gtest_filter[0]) {
      cmd += " --gtest_filter=";
      cmd += gtest_filter;
    }
    // Clients exercise descriptor exhaustion even when the test runner
    // inherits a terminal or regular file that the worker cannot copy.
    cmd += " </dev/null 2>&1";

    ProcessResult result;
    std::array<char, 4096> buf;
    FILE *pipe = popen(cmd.c_str(), "r");
    if (!pipe) {
      result.exit_code = -1;
      return result;
    }
    while (fgets(buf.data(), buf.size(), pipe) != nullptr) {
      result.output += buf.data();
    }
    int status = pclose(pipe);
    result.exit_code = WIFEXITED(status) ? WEXITSTATUS(status) : -1;
    return result;
  }

  pid_t daemon_pid_ = -1;
  int expected_daemon_exit_ = 0;
  ScopedTempDirectory tmp_dir_;
  std::string runtime_dir_;
  std::string sock_path_;
  std::string config_path_;
  const char *expected_daemon_diagnostic_ = nullptr;
};

// --- hip_vector_add_test ---

TEST_F(DaemonTest, HipVectorAdd) {
  auto r = run_hip_test(hip_vector_add_bin(), "HipVectorAddTest.CorrectResult");
  EXPECT_EQ(r.exit_code, 0) << r.output;
}

#ifdef RJ_HAS_INSTRUCTION_FAILURE_TEST
TEST_F(DaemonTest, HipUnsupportedInstructionExitsWithFailure) {
  expected_daemon_exit_ = EXIT_FAILURE;
  expected_daemon_diagnostic_ = rocjitsu::test::kUnimplementedInstructionDiagnostic.c_str();
  auto r = run_hip_test(hip_instruction_failure_bin(),
                        "HipDaemonInstructionFailureTest.UnsupportedInstructionExitsWithFailure");
  EXPECT_EQ(r.exit_code, 0) << r.output;
}

TEST_F(DaemonTest, HipDecodeFailureExitsWithFailure) {
  expected_daemon_exit_ = EXIT_FAILURE;
  expected_daemon_diagnostic_ = rocjitsu::test::kDecodeFailureDiagnostic.c_str();
  auto r = run_hip_test(hip_instruction_failure_bin(),
                        "HipDaemonInstructionFailureTest.DecodeFailureExitsWithFailure");
  EXPECT_EQ(r.exit_code, 0) << r.output;
}

TEST_F(DaemonTest, HipFatalDecodeDisconnectsValidClient) {
  const std::string ready_path = tmp_dir_.path() + "/valid-client-ready";
  const std::string output_path = tmp_dir_.path() + "/valid-client.log";
  const pid_t valid_client = fork();
  ASSERT_GE(valid_client, 0);
  if (valid_client == 0) {
    // Kill the death-test child along with its launcher if the test hangs.
    if (setpgid(0, 0) != 0) {
      _exit(127);
    }
    redirect_output_or_exit(output_path);
    setenv("XDG_RUNTIME_DIR", tmp_dir_.path().c_str(), 1);
    setenv("ROCJITSU_RUNTIME_DIR", runtime_dir_.c_str(), 1);
    setenv("ROCJITSU_TEST_CLIENT_READY", ready_path.c_str(), 1);
    if (const char *tsan_options = std::getenv("ROCJITSU_TEST_HIP_TSAN_OPTIONS")) {
      setenv("TSAN_OPTIONS", tsan_options, 1);
    }
    const std::string preload = std::string(sanitizer_preload()) + preload_lib();
    setenv("LD_PRELOAD", preload.c_str(), 1);
    execl(hip_instruction_failure_bin(), hip_instruction_failure_bin(),
          "--gtest_filter=HipDaemonInstructionFailureTest.ValidClientExitsWhenAnotherClientFails",
          nullptr);
    _exit(127);
  }
  class ClientGuard {
  public:
    explicit ClientGuard(pid_t pid) : pid_(pid) {}
    ~ClientGuard() {
      if (pid_ > 0) {
        kill(-pid_, SIGKILL);
        waitpid(pid_, nullptr, 0);
      }
    }
    void reaped() { pid_ = -1; }

  private:
    pid_t pid_;
  } guard(valid_client);
  const auto ready_deadline = std::chrono::steady_clock::now() + std::chrono::seconds(10);
  while (!std::filesystem::exists(ready_path) &&
         std::chrono::steady_clock::now() < ready_deadline) {
    std::this_thread::sleep_for(std::chrono::milliseconds(10));
  }
  ASSERT_TRUE(std::filesystem::exists(ready_path)) << "valid client did not complete its kernel";

  expected_daemon_exit_ = EXIT_FAILURE;
  expected_daemon_diagnostic_ = rocjitsu::test::kDecodeFailureDiagnostic.c_str();
  const ProcessResult faulting =
      run_hip_test(hip_instruction_failure_bin(),
                   "HipDaemonInstructionFailureTest.DecodeFailureExitsWithFailure");
  EXPECT_EQ(faulting.exit_code, 0) << faulting.output;
  int status = 0;
  ASSERT_TRUE(wait_for_exit(valid_client, status, std::chrono::seconds(10)))
      << "valid client did not exit after shared engine failure";
  guard.reaped();
  const std::string output = read_file(output_path);
  ASSERT_TRUE(WIFEXITED(status)) << output;
  EXPECT_EQ(WEXITSTATUS(status), 0) << output;
}
#endif

TEST_F(DaemonTest, AttachExecFailurePreservesDaemonSocket) {
  const pid_t client = fork();
  ASSERT_GE(client, 0) << "fork failed: " << strerror(errno);
  if (client == 0) {
    setenv("XDG_RUNTIME_DIR", tmp_dir_.path().c_str(), 1);
    setenv("ROCJITSU_RUNTIME_DIR", runtime_dir_.c_str(), 1);
    execl(daemon_bin(), daemon_bin(), "--attach", "default", "--config", daemon_config(), "--",
          "/does/not/exist", nullptr);
    _exit(127);
  }

  int status = 0;
  ASSERT_EQ(waitpid(client, &status, 0), client);
  EXPECT_TRUE(WIFEXITED(status));
  EXPECT_EQ(WEXITSTATUS(status), 1);
  EXPECT_TRUE(std::filesystem::is_socket(sock_path_));
  EXPECT_TRUE(daemon_ready(sock_path_));
}

// --- hip_memcpy_test ---

TEST_F(DaemonTest, HipMemcpyRoundTripFloat) {
  auto r = run_hip_test(hip_memcpy_bin(), "HipMemcpyTest.RoundTripFloat");
  EXPECT_EQ(r.exit_code, 0) << r.output;
}

TEST_F(DaemonTest, HipMemcpyRoundTripInt) {
  auto r = run_hip_test(hip_memcpy_bin(), "HipMemcpyTest.RoundTripInt");
  EXPECT_EQ(r.exit_code, 0) << r.output;
}

TEST_F(DaemonTest, HipVmmShareableAliasesRoundTrip) {
  auto r = run_hip_test(hip_memcpy_bin(), "HipMemcpyTest.VmmShareableAliasesRoundTrip");
  EXPECT_EQ(r.exit_code, 0) << r.output;
}

TEST_F(DaemonTest, HipMemcpyRoundTripPageableAbovePinThreshold) {
  auto r = run_hip_test(hip_memcpy_bin(), "HipMemcpyTest.RoundTripPageableAbovePinThreshold");
  EXPECT_EQ(r.exit_code, 0) << r.output;
}

TEST_F(DaemonTest, HipMaskedStreamLdsReuse) {
  auto r = run_hip_test(hip_memcpy_bin(), "HipMemcpyTest.MaskedStreamLdsReuse");
  EXPECT_EQ(r.exit_code, 0) << r.output;
}

TEST_F(DaemonTest, HipMemcpyDeviceToDevice) {
  auto r = run_hip_test(hip_memcpy_bin(), "HipMemcpyTest.DeviceToDevice");
  EXPECT_EQ(r.exit_code, 0) << r.output;
}

// --- Multi-client tests ---

TEST_F(DaemonTest, TwoIndependentClients) {
  std::thread t1, t2;
  ProcessResult r1, r2;

  t1 = std::thread(
      [&] { r1 = run_hip_test(hip_vector_add_bin(), "HipVectorAddTest.CorrectResult"); });
  t2 = std::thread([&] { r2 = run_hip_test(hip_memcpy_bin(), "HipMemcpyTest.RoundTripFloat"); });

  t1.join();
  t2.join();

  EXPECT_EQ(r1.exit_code, 0) << "Client 1 (vector_add):\n" << r1.output;
  EXPECT_EQ(r2.exit_code, 0) << "Client 2 (memcpy):\n" << r2.output;
}

TEST_F(DaemonTest, TwoIndependentVmmClients) {
  ProcessResult first, second;
  std::thread first_client([&] {
    first = run_hip_test(hip_memcpy_bin(), "HipMemcpyTest.VmmShareableAliasesRoundTrip");
  });
  std::thread second_client([&] {
    second = run_hip_test(hip_memcpy_bin(), "HipMemcpyTest.VmmShareableAliasesRoundTrip");
  });
  first_client.join();
  second_client.join();
  EXPECT_EQ(first.exit_code, 0) << first.output;
  EXPECT_EQ(second.exit_code, 0) << second.output;
}

// --- Daemon-mode plugin coverage ---
//
// Plugins declared in the config load and run inside the forked daemon, not the
// interposer. The daemon resolves librocjitsu_plugin_logging.so by explicit
// path from the CLI's own directory, so this exercises the same plugin
// discovery + load contract as the interposer path.
class DaemonPluginTest : public DaemonTest {
protected:
  // Rewrite the logging-plugin config template's placeholder sink dir to a
  // private, writable directory for this test, then run the daemon on it.
  std::string daemon_config_for_test() override {
    // Exercise JSON escaping even when the parent path has no special characters.
    sink_dir_ = tmp_dir_.path() + R"(/plugin"\backslash_sink)";
    std::error_code ec;
    std::filesystem::create_directories(sink_dir_, ec);

    std::ifstream in(daemon_logging_config());
    if (!in.good()) {
      ADD_FAILURE() << "cannot open daemon logging config: " << daemon_logging_config();
      return {};
    }
    std::string cfg{std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>()};

    std::string sink_json;
    if (!flatbuffers::EscapeString(sink_dir_.c_str(), sink_dir_.size(), &sink_json,
                                   /*allow_non_utf8=*/false, /*natural_utf8=*/false)) {
      ADD_FAILURE() << "cannot encode daemon logging sink path as JSON: " << sink_dir_;
      return {};
    }
    constexpr std::string_view token = "\"" RJ_DAEMON_LOGGING_SINK_TOKEN "\"";
    for (size_t pos = cfg.find(token); pos != std::string::npos; pos = cfg.find(token, pos)) {
      cfg.replace(pos, token.size(), sink_json);
      pos += sink_json.size();
    }

    std::string out_path = tmp_dir_.path() + "/daemon_logging_config.json";
    std::ofstream out(out_path);
    out << cfg;
    if (!out.good()) {
      ADD_FAILURE() << "cannot write daemon logging config: " << out_path;
      return {};
    }
    return out_path;
  }

  std::string sink_dir_;
};

TEST_F(DaemonPluginTest, LoggingPluginDispatchLogged) {
  auto r = run_hip_test(hip_vector_add_bin(), "HipVectorAddTest.CorrectResult");
  ASSERT_EQ(r.exit_code, 0) << r.output;

  // The logging plugin runs in the daemon and writes <sink_dir>/logging.log as
  // it executes the client's kernel dispatch. Its presence and contents prove
  // the plugin loaded and ran in daemon mode.
  std::string log = sink_dir_ + "/logging.log";
  ASSERT_TRUE(std::filesystem::exists(log))
      << "daemon did not produce plugin log at " << log << "\n"
      << r.output;
  std::ifstream f(log);
  std::string contents{std::istreambuf_iterator<char>(f), std::istreambuf_iterator<char>()};
  EXPECT_NE(contents.find("dispatch"), std::string::npos) << "log:\n" << contents;
  EXPECT_NE(contents.find("vgprs="), std::string::npos) << "log:\n" << contents;
}

// --- Remote-backend dup/backend bookkeeping ---
//
// Runs the interposer dup/dup2/dup3 regression binary against a live daemon, so
// open("/dev/kfd") is serviced by the RemoteDriver (Remote backend) rather than
// the in-process SimulatedKfd.

TEST_F(DaemonTest, InterposerKfdExhaustionRemote) {
  auto r = run_hip_test(interposer_dup_bin(),
                        "InterposerDupTest.KfdOpenAndDupPreserveRoutingOnExhaustion");
  EXPECT_EQ(r.exit_code, 0) << r.output;
}

TEST_F(DaemonTest, InterposerKfdOpenReplacesStaleDrmTrackingRemote) {
  auto r = run_hip_test(interposer_dup_bin(), "InterposerDupTest.KfdOpenReplacesStaleDrmTracking");
  EXPECT_EQ(r.exit_code, 0) << r.output;
}

TEST_F(DaemonTest, InterposerEventWaitThreadExitRemote) {
  auto r =
      run_hip_test(interposer_dup_bin(), "InterposerDupTest.EventWaitAllowsThreadExitFromSignal");
  EXPECT_EQ(r.exit_code, 0) << r.output;
}

TEST_F(DaemonTest, InterposerKfdOverwriteRaceRemote) {
  auto r = run_hip_test(interposer_dup_bin(),
                        "InterposerDupTest.KfdOverwriteRaceKeepsRoutingConsistent");
  EXPECT_EQ(r.exit_code, 0) << r.output;
}

TEST_F(DaemonTest, ForkserverChildrenInitializeIndependentBackends) {
  const ProcessResult result =
      run_hip_test(interposer_dup_bin(),
                   "InterposerFreshForkTest.ChildAndGrandchildInitializeIndependentBackends");
  EXPECT_EQ(result.exit_code, 0) << result.output;
}

TEST_F(DaemonTest, InterposerDupReopenAfterPrimaryOverwriteRemote) {
  auto r = run_hip_test(interposer_dup_bin(),
                        "InterposerDupTest.ReopenAfterPrimaryOverwriteKeepsBackend");
  EXPECT_EQ(r.exit_code, 0) << r.output;
}

TEST_F(DaemonTest, InterposerRemoteOpenAvoidsPendingTargets) {
  auto r = run_hip_test(interposer_dup_bin(), "InterposerDupTest.RemoteOpenAvoidsPendingTargets");
  EXPECT_EQ(r.exit_code, 0) << r.output;
}

TEST_F(DaemonTest, InterposerDupSerializedReopenUnderContentionRemote) {
  auto r = run_hip_test(interposer_dup_bin(),
                        "InterposerDupTest.SerializedReopenUnderContentionStaysRoutable");
  EXPECT_EQ(r.exit_code, 0) << r.output;
}

TEST_F(DaemonTest, InterposerDupKeepsRoutingAfterPrimaryCloseRemote) {
  auto r =
      run_hip_test(interposer_dup_bin(), "InterposerDupTest.DupKeepsKfdRoutingAfterPrimaryClose");
  EXPECT_EQ(r.exit_code, 0) << r.output;
}

TEST_F(DaemonTest, InterposerDup2OverPrimaryInvalidatesRemote) {
  auto r =
      run_hip_test(interposer_dup_bin(), "InterposerDupTest.Dup2OverPrimaryInvalidatesKfdIdentity");
  EXPECT_EQ(r.exit_code, 0) << r.output;
}

TEST_F(DaemonTest, InterposerProcMapsNamesRemoteKfdMarker) {
  const auto check = [&] {
    auto r = run_hip_test(interposer_dup_bin(), "InterposerDupTest.ProcMapsNamesRemoteKfdMarker");
    EXPECT_EQ(r.exit_code, 0) << r.output;
    EXPECT_EQ(r.output.find("[  SKIPPED ]"), std::string::npos) << r.output;
  };
  std::thread([&] {
    // Exclude inherited logs and locks from both clients without
    // closing any files in the fixture's table.
    ASSERT_EQ(syscall(SYS_close_range, 3U, ~0U, 2U /* CLOSE_RANGE_UNSHARE */), 0);
    check();
    // A legacy KFD keeps private fdinfo readers. They must not prevent
    // the maps worker from copying the table when no spare slot remains.
    rocjitsu::test::set_syscall_error(SYS_fcntl, EINVAL, 1027 /* F_DUPFD_QUERY */);
    rocjitsu::test::set_syscall_error(SYS_statmount, ENOSYS);
    check();
  }).join();
}

TEST_F(DaemonTest, ShortHugeReplacementClearsSvmTail) {
  auto r =
      run_hip_test(interposer_dup_bin(), "InterposerDupTest.ShortHugeReplacementClearsSvmTail");
  ASSERT_EQ(r.exit_code, 0) << r.output;
  if (r.output.find("[  SKIPPED ]") != std::string::npos) {
    GTEST_SKIP() << r.output;
  }
}

TEST_F(DaemonTest, ClientHostChangesClearOnlyReplacedSvmPolicy) {
  auto r = run_hip_test(interposer_dup_bin(),
                        "InterposerDupTest.ClientHostChangesClearOnlyReplacedSvmPolicy");
  EXPECT_EQ(r.exit_code, 0) << r.output;
}

TEST_F(DaemonTest, InterposerHandledSeccompTrapsReachCaller) {
  auto r = run_hip_test(interposer_dup_bin(), "InterposerDupTest.HandledSeccompTrapsReachCaller");
  EXPECT_EQ(r.exit_code, 0) << r.output;
}

TEST_F(DaemonTest, InterposerStartupDuringNativeFifoWait) {
  auto r = run_hip_test(interposer_dup_bin(), "InterposerDupTest.StartupDuringNativeFifoWait");
  EXPECT_EQ(r.exit_code, 0) << r.output;
}

TEST_F(DaemonTest, RemoteRenderGrowthPreservesBacking) {
  auto r =
      run_hip_test(interposer_dup_bin(), "InterposerDupTest.RemoteRenderGrowthPreservesBacking",
                   /*signal_exit=*/true);
  EXPECT_EQ(r.exit_code, 0) << r.output;
}

TEST_F(DaemonTest, RemotePrimeImportRetainsExportedBacking) {
  auto r = run_hip_test(interposer_dup_bin(),
                        "InterposerDupTest.RemotePrimeImportRetainsExportedBacking");
  EXPECT_EQ(r.exit_code, 0) << r.output;
}

class TokenBackingDaemonTest : public DaemonTest {
protected:
  void SetUp() override {
    if (const char *old = std::getenv("RJ_TEST_FORCE_TOKEN_BACKING")) {
      had_previous_ = true;
      previous_ = old;
    }
    ASSERT_EQ(setenv("RJ_TEST_FORCE_TOKEN_BACKING", "1", 1), 0);
    DaemonTest::SetUp();
  }

  void TearDown() override {
    DaemonTest::TearDown();
    if (had_previous_) {
      EXPECT_EQ(setenv("RJ_TEST_FORCE_TOKEN_BACKING", previous_.c_str(), 1), 0);
    } else {
      EXPECT_EQ(unsetenv("RJ_TEST_FORCE_TOKEN_BACKING"), 0);
    }
  }

private:
  bool had_previous_ = false;
  std::string previous_;
};

TEST_F(TokenBackingDaemonTest, RemotePrimeImportRetainsExportedBacking) {
  auto r = run_hip_test(interposer_dup_bin(),
                        "InterposerDupTest.RemotePrimeImportRetainsExportedBacking");
  EXPECT_EQ(r.exit_code, 0) << r.output;
}

TEST_F(DaemonTest, RemoteGemVaPartialClearKeepsRemainingRange) {
  auto r = run_hip_test(interposer_dup_bin(),
                        "InterposerDupTest.RemoteGemVaPartialClearKeepsRemainingRange");
  EXPECT_EQ(r.exit_code, 0) << r.output;
}

TEST_F(DaemonTest, RemoteGemVaRejectedReplacePreservesOriginal) {
  auto r = run_hip_test(interposer_dup_bin(),
                        "InterposerDupTest.RemoteGemVaRejectedReplacePreservesOriginal");
  EXPECT_EQ(r.exit_code, 0) << r.output;
}

TEST_F(DaemonTest, RemoteGemVaReplacePreservesOriginalTail) {
  auto r = run_hip_test(interposer_dup_bin(),
                        "InterposerDupTest.RemoteGemVaReplacePreservesOriginalTail");
  EXPECT_EQ(r.exit_code, 0) << r.output;
}

} // namespace
