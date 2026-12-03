/*
 * Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
 *
 * SPDX-License-Identifier: MIT
 */

#include <hip_test_isolation.hh>
#include <catch2/catch_all.hpp>
#include <cerrno>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <iomanip>
#include <memory>
#include <sstream>
#include <thread>

#if defined(__linux__)
#include <fcntl.h>
#include <signal.h>
#include <spawn.h>
#include <sys/wait.h>
#include <unistd.h>
extern char** environ;
#endif

namespace HipTest {
namespace Isolation {
namespace {
Catch::ConfigData configuration;
std::vector<std::string> customArguments;
#if defined(__linux__)
constexpr int resultFd = 3;
constexpr const char* markerName = "HIP_TEST_ISOLATION_NAME";
constexpr const char* markerToken = "HIP_TEST_ISOLATION_TOKEN";
constexpr const char* markerParent = "HIP_TEST_ISOLATION_PARENT";
std::string executable, workerName, workerToken;
pid_t workerPid = -1;
Catch::Totals workerTotals;
unsigned workerCases = 0;
bool unsupportedCase = false;
bool strictWorkerFailed = false;

class Observer : public Catch::EventListenerBase {
 public:
  using EventListenerBase::EventListenerBase;
  void testCaseEnded(const Catch::TestCaseStats& stats) override {
    if (workerPid == getpid()) {
      workerTotals = stats.totals;
      ++workerCases;
    }
  }
};
CATCH_REGISTER_LISTENER(Observer)

bool isolatedCase(const std::string& name) {
  unsigned matches = 0;
  for (const auto* info : Catch::getRegistryHub().getTestCaseRegistry().getAllInfos()) {
    if (info->name != name) continue;
    bool isolated = false;
    for (const auto& tag : info->tags) isolated |= tag.original == "hip-isolated";
    // Catch wildcard syntax and expected-failure accounting are not supported by this wrapper.
    if (!isolated || info->okToFail() || info->expectedToFail() ||
        name.find_first_of("*?,[]\\\"\n\r") != std::string::npos) return false;
    ++matches;
  }
  return matches == 1;
}

struct CloseFile {
  void operator()(FILE* file) const { fclose(file); }
};
using File = std::unique_ptr<FILE, CloseFile>;

void enforce(bool condition) {
  if (!condition) FAIL("isolated worker launch or completion validation failed");
}
std::string readFile(FILE* file) {
  rewind(file);
  std::string text;
  char buffer[4096];
  while (const auto count = fread(buffer, 1, sizeof(buffer), file)) text.append(buffer, count);
  return text;
}

struct Descriptor {
  int value = -1;
  ~Descriptor() { if (value >= 0) close(value); }
};

int timeoutSeconds() {
  const char* value = getenv("HIP_TEST_ISOLATION_TIMEOUT_SECONDS");
  if (!value) return 300;
  if (!*value) return -1;
  for (const char* p = value; *p; ++p) if (*p < '0' || *p > '9') return -1;
  errno = 0;
  char* end = nullptr;
  const long seconds = strtol(value, &end, 10);
  return errno || *end || seconds < 1 || seconds > 86400 ? -1 : static_cast<int>(seconds);
}
#endif
}  // namespace

int initialize() {
#if defined(__linux__)
  char path[4096];
  const auto length = readlink("/proc/self/exe", path, sizeof(path) - 1);
  if (length < 0 || length == sizeof(path) - 1) return EXIT_FAILURE;
  path[length] = 0;
  executable = path;
  const char* name = getenv(markerName);
  const char* token = getenv(markerToken);
  const char* parent = getenv(markerParent);
  const bool marker = name || token || parent;
  if (!marker) return 0;
  const bool complete = name && token && parent;
  if (name) workerName = name;
  if (token) workerToken = token;
  const std::string parentText = parent ? parent : "";
  unsetenv(markerName);
  unsetenv(markerToken);
  unsetenv(markerParent);
  if (!complete || workerName.empty() || workerToken.empty() ||
      parentText != std::to_string(getppid())) return EXIT_FAILURE;
  const int flags = fcntl(resultFd, F_GETFD);
  if (flags < 0 || fcntl(resultFd, F_SETFD, flags | FD_CLOEXEC) < 0) return EXIT_FAILURE;
  workerPid = getpid();
#endif
  return 0;
}

int configure(const Catch::ConfigData& config, const std::vector<std::string>& arguments) {
  configuration = config;
  customArguments = arguments;
#if defined(__linux__)
  if (workerPid == getpid() &&
      (config.testsOrTags.size() != 1 || config.testsOrTags.front() != workerName ||
       config.listTests || config.listTags || config.listReporters || config.listListeners ||
       config.showHelp || !isolatedCase(workerName))) return EXIT_FAILURE;
#endif
  return 0;
}

void invoke(const char* name, void (*body)()) {
#if defined(__linux__)
  if (workerPid == getpid() && workerName == name) {
    body();
    return;
  }
  INFO("Isolation requires exactly one registered [hip-isolated] case with a literal name; "
       "[!mayfail] and [!shouldfail] are unsupported");
  if (!isolatedCase(name)) {
    unsupportedCase = true;
    FAIL("unsupported isolated test registration");
  }
  const int seconds = timeoutSeconds();
  INFO("HIP_TEST_ISOLATION_TIMEOUT_SECONDS must be an integer from 1 to 86400");
  enforce(seconds > 0);
  File output(tmpfile()), record(tmpfile());
  enforce(static_cast<bool>(output));
  enforce(static_cast<bool>(record));
  enforce(fcntl(fileno(output.get()), F_SETFD, FD_CLOEXEC) == 0);
  enforce(fcntl(fileno(record.get()), F_SETFD, FD_CLOEXEC) == 0);
  // Duplication sources must not alias stdout, stderr, or the private result destination.
  Descriptor outputSource{fcntl(fileno(output.get()), F_DUPFD_CLOEXEC, 10)};
  Descriptor recordSource{fcntl(fileno(record.get()), F_DUPFD_CLOEXEC, 10)};
  enforce(outputSource.value >= 0);
  enforce(recordSource.value >= 0);
  const std::string token = std::to_string(getpid()) + "-" +
      std::to_string(std::chrono::steady_clock::now().time_since_epoch().count());
  std::vector<std::string> arguments{executable, name, "--reporter", "compact", "--rng-seed",
                                    std::to_string(configuration.rngSeed)};
  if (configuration.noThrow) arguments.push_back("--nothrow");
  if (configuration.shouldDebugBreak) arguments.push_back("--break");
  if (configuration.allowZeroTests) arguments.push_back("--allow-running-no-tests");
  if (configuration.abortAfter > 0) {
    arguments.push_back("--abortx");
    arguments.push_back(std::to_string(configuration.abortAfter));
  }
  if (configuration.warnings & Catch::WarnAbout::NoAssertions) {
    arguments.push_back("--warn");
    arguments.push_back("NoAssertions");
  }
  if (configuration.warnings & Catch::WarnAbout::UnmatchedTestSpec) {
    arguments.push_back("--warn");
    arguments.push_back("UnmatchedTestSpec");
  }
  if (configuration.skipBenchmarks) arguments.push_back("--skip-benchmarks");
  if (configuration.benchmarkNoAnalysis) arguments.push_back("--benchmark-no-analysis");
  arguments.insert(arguments.end(), {
      "--benchmark-samples", std::to_string(configuration.benchmarkSamples),
      "--benchmark-resamples", std::to_string(configuration.benchmarkResamples),
      "--benchmark-confidence-interval", std::to_string(configuration.benchmarkConfidenceInterval),
      "--benchmark-warmup-time", std::to_string(configuration.benchmarkWarmupTime)});
  for (const auto& section : configuration.sectionsToRun) {
    arguments.push_back("--section");
    arguments.push_back(section);
  }
  arguments.insert(arguments.end(), customArguments.begin(), customArguments.end());
  std::vector<std::string> environment;
  for (char** entry = environ; *entry; ++entry) {
    const std::string value(*entry);
    const std::string key = value.substr(0, value.find('='));
    // Catch's Bazel integration can replace the exact worker filter and reporter after parsing.
    if (key == markerName || key == markerToken || key == markerParent ||
        key == "BAZEL_TEST" || key == "TESTBRIDGE_TEST_ONLY" || key == "TEST_TOTAL_SHARDS" ||
        key == "TEST_SHARD_INDEX" || key == "TEST_SHARD_STATUS_FILE" || key == "XML_OUTPUT_FILE")
      continue;
    environment.push_back(value);
  }
  environment.push_back(std::string(markerName) + "=" + name);
  environment.push_back(std::string(markerToken) + "=" + token);
  environment.push_back(std::string(markerParent) + "=" + std::to_string(getpid()));
  std::vector<char*> argv, envp;
  for (auto& argument : arguments) argv.push_back(argument.data());
  argv.push_back(nullptr);
  for (auto& entry : environment) envp.push_back(entry.data());
  envp.push_back(nullptr);
  posix_spawn_file_actions_t actions;
  posix_spawnattr_t attributes;
  const int actionsInitialized = posix_spawn_file_actions_init(&actions);
  const int attributesInitialized = posix_spawnattr_init(&attributes);
  int setup = actionsInitialized ? actionsInitialized : attributesInitialized;
  if (!setup) setup = posix_spawn_file_actions_adddup2(&actions, outputSource.value, STDOUT_FILENO);
  if (!setup) setup = posix_spawn_file_actions_adddup2(&actions, outputSource.value, STDERR_FILENO);
  if (!setup) setup = posix_spawn_file_actions_adddup2(&actions, recordSource.value, resultFd);
  if (!setup) setup = posix_spawnattr_setflags(&attributes, POSIX_SPAWN_SETPGROUP);
  if (!setup) setup = posix_spawnattr_setpgroup(&attributes, 0);
  pid_t pid = -1;
  const int launched = setup ? setup : posix_spawn(&pid, executable.c_str(), &actions,
                                                  &attributes, argv.data(), envp.data());
  if (!actionsInitialized) posix_spawn_file_actions_destroy(&actions);
  if (!attributesInitialized) posix_spawnattr_destroy(&attributes);
  INFO("posix_spawn error " << launched);
  enforce(launched == 0);
  const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(seconds);
  int status = 0;
  bool timedOut = false;
  pid_t waited = -1;
  for (;;) {
    siginfo_t information{};
    const int observed = waitid(P_PID, pid, &information, WEXITED | WNOHANG | WNOWAIT);
    if (observed < 0 && errno != EINTR) {
      if (errno != ECHILD) {
        kill(-pid, SIGKILL);
        int ignoredStatus = 0;
        pid_t reaped;
        do { reaped = waitpid(pid, &ignoredStatus, 0); } while (reaped < 0 && errno == EINTR);
      }
      break;
    }
    timedOut = std::chrono::steady_clock::now() >= deadline;
    if ((observed == 0 && information.si_pid == pid) || timedOut) {
      // WNOWAIT keeps the leader unreaped until descendants are killed: no group-ID reuse.
      kill(-pid, SIGKILL);
      do { waited = waitpid(pid, &status, 0); } while (waited < 0 && errno == EINTR);
      break;
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(10));
  }
  const std::string diagnostics = readFile(output.get()), completion = readFile(record.get());
  INFO("isolated worker diagnostics:\n" << diagnostics);
  INFO("worker timedOut=" << timedOut << " wait=" << waited << " status=" << status);
  enforce(!timedOut);
  enforce(waited == pid);
  enforce(WIFEXITED(status));
  std::istringstream input(completion);
  std::string version, actualToken, actualName, outcome, extra;
  long actualPid = 0;
  unsigned cases = 0;
  unsigned long long passed = 0, failed = 0, failedButOk = 0, skipped = 0;
  const bool parsed = static_cast<bool>(input >> version >> actualPid >> std::quoted(actualToken) >>
      std::quoted(actualName) >> outcome >> cases >> passed >> failed >> failedButOk >> skipped);
  INFO("worker completion record:\n" << completion);
  enforce(parsed);
  enforce(!static_cast<bool>(input >> extra));
  enforce(version == "HIPISOLATION1");
  enforce(actualPid == pid);
  enforce(actualToken == token);
  enforce(actualName == name);
  enforce(cases == 1);
  enforce(outcome == "pass" || outcome == "fail" || outcome == "skip");
  const int exitStatus = WEXITSTATUS(status);
  enforce(outcome == "fail" ? (exitStatus == EXIT_FAILURE || exitStatus == 42)
                            : exitStatus == (outcome == "skip" ? 4 : 0));
  if (outcome == "fail" && exitStatus == EXIT_FAILURE) strictWorkerFailed = true;
  INFO("worker native assertions passed=" << passed << " failed=" << failed <<
       " failedButOk=" << failedButOk << " skipped=" << skipped);
  if (outcome == "skip")
    SKIP("isolated worker skipped (including mixed pass/skip sections):\n" << diagnostics);
  if (outcome == "pass" && !diagnostics.empty())
    WARN("isolated worker diagnostics:\n" << diagnostics);
  // The wrapper reports an aggregate result, not the worker's native assertion count.
  CHECK(outcome == "pass");
#else
  WARN("HIP subprocess isolation is unsupported on this platform; running the original body directly");
  body();
#endif
}

int finish(int status) {
#if defined(__linux__)
  if (workerPid == getpid()) {
    const auto& assertions = workerTotals.assertions;
    const bool skipped = assertions.skipped || workerTotals.testCases.skipped;
    const bool failed = (status != 0 && !(status == 4 && skipped)) || workerCases != 1 ||
                        assertions.failed || assertions.failedButOk;
    const std::string outcome = failed ? "fail" : skipped ? "skip" : "pass";
    std::ostringstream report;
    report << "HIPISOLATION1 " << getpid() << ' ' << std::quoted(workerToken) << ' ' <<
        std::quoted(workerName) << ' ' << outcome << ' ' << workerCases << ' ' <<
        assertions.passed << ' ' << assertions.failed << ' ' << assertions.failedButOk << ' ' <<
        assertions.skipped << '\n';
    const std::string text = report.str();
    size_t written = 0;
    while (written < text.size()) {
      const auto count = write(resultFd, text.data() + written, text.size() - written);
      if (count < 0 && errno == EINTR) continue;
      if (count <= 0) { close(resultFd); return EXIT_FAILURE; }
      written += count;
    }
    close(resultFd);
    return outcome == "fail" ? (status == EXIT_FAILURE ? EXIT_FAILURE : 42)
                             : outcome == "skip" ? 4 : 0;
  }
  if (unsupportedCase || strictWorkerFailed) return EXIT_FAILURE;
#endif
  return status;
}
}  // namespace Isolation
}  // namespace HipTest
