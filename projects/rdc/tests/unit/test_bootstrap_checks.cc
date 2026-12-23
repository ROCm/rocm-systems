/*
Copyright (c) 2026 - present Advanced Micro Devices, Inc. All rights reserved.

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in
all copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT.  IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
THE SOFTWARE.
*/

// field_id_string(), get_rocm_path() and RDC_LOG, all from librdc_bootstrap, and the
// argument checks of C API calls that come before the handle is used.

#include <fcntl.h>
#include <gtest/gtest.h>
#include <link.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <atomic>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <limits>
#include <memory>
#include <regex>
#include <set>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include "rdc/rdc.h"
#include "rdc/rdc_private.h"
#include "rdc_lib/RdcLogger.h"

namespace {

// No field has this ID (rdc.h), and it is within rdc_field_t's range.
constexpr rdc_field_t kUnknownField = static_cast<rdc_field_t>(9999);

// A library no process maps, so get_rocm_path() falls back to ROCM_PATH or /opt/rocm.
constexpr char kNoLibrary[] = "librdc_no_such_library.so";

// field_id_string() of an unknown ID read past the field table; it runs in a child process,
// which that can crash.
TEST(FieldIdStringTest, NamesAnUnknownFieldInvalid) {
  EXPECT_STREQ(field_id_string(RDC_FI_GPU_COUNT), "GPU_COUNT");
  EXPECT_STREQ(field_id_string(RDC_FI_INVALID), "INVALID");
  EXPECT_EXIT(_exit(strcmp(field_id_string(kUnknownField), "INVALID") == 0 ? 0 : 1),
              ::testing::ExitedWithCode(0), "");
}

// With one or two of the three TLS strings, rdc_connect() connected over plain text.
// Each combination runs in a child process: a connection, if one is made, is not cleaned up.
TEST(ConnectTest, RefusesAPartialTlsSetup) {
  const char* const kPem = "not a pem";
  static int sentinel;  // the handle's value before the call
  for (int mask = 1; mask < 7; mask++) {
    SCOPED_TRACE(mask);
    EXPECT_EXIT(
        {
          rdc_handle_t handle = &sentinel;
          const rdc_status_t status =
              rdc_connect("localhost:1", &handle, (mask & 1) ? kPem : nullptr,
                          (mask & 2) ? kPem : nullptr, (mask & 4) ? kPem : nullptr);
          _exit(status == RDC_ST_BAD_PARAMETER && handle == nullptr ? 0 : 1);
        },
        ::testing::ExitedWithCode(0), "");
  }
}

// A NULL argument returned RDC_ST_FAIL_LOAD_MODULE, which points at a library that cannot
// load, and left the handle as it was.
TEST(ConnectTest, RefusesNullArguments) {
  static int sentinel;  // the handle's value before the call
  rdc_handle_t handle = &sentinel;
  EXPECT_EQ(rdc_connect(nullptr, &handle, nullptr, nullptr, nullptr), RDC_ST_BAD_PARAMETER);
  EXPECT_EQ(handle, nullptr);
  EXPECT_EQ(rdc_connect("localhost:1", nullptr, nullptr, nullptr, nullptr), RDC_ST_BAD_PARAMETER);
}

// rdc_start_embedded() with a mode as a C caller can pass it: the value is copied into the
// enum's bytes, not converted. Loading a value outside the enum is undefined, here as in such
// a caller, so UBSan's enum check is off for this call.
__attribute__((no_sanitize("enum"))) static rdc_status_t start_with_mode(int value,
                                                                         rdc_handle_t* handle) {
  rdc_operation_mode_t mode;
  static_assert(sizeof(mode) == sizeof(value), "rdc_operation_mode_t has 32 bits");
  memcpy(&mode, &value, sizeof(mode));
  return rdc_start_embedded(mode, handle);
}

// rdc_start_embedded() ran with any operation mode but RDC_OPERATION_MODE_AUTO as
// RDC_OPERATION_MODE_MANUAL, which collects no data by itself.
TEST(StartEmbeddedTest, RefusesAnUnknownModeAndANullHandle) {
  static int sentinel;  // the handle's value before the call
  for (const int value : {2, 99, -1}) {
    rdc_handle_t handle = &sentinel;
    EXPECT_EQ(start_with_mode(value, &handle), RDC_ST_BAD_PARAMETER) << "mode " << value;
    EXPECT_EQ(handle, nullptr) << "mode " << value;
  }
  EXPECT_EQ(rdc_start_embedded(RDC_OPERATION_MODE_MANUAL, nullptr), RDC_ST_BAD_PARAMETER);
}

// The two modes that rdc.h defines get past the check: they open RDC, or fail for another
// reason, such as a host without a GPU. Each runs in a child process, which keeps the handle.
TEST(StartEmbeddedTest, TakesTheTwoModes) {
  for (const rdc_operation_mode_t mode : {RDC_OPERATION_MODE_AUTO, RDC_OPERATION_MODE_MANUAL}) {
    EXPECT_EXIT(
        {
          rdc_handle_t handle = nullptr;
          _exit(rdc_start_embedded(mode, &handle) == RDC_ST_BAD_PARAMETER ? 1 : 0);
        },
        ::testing::ExitedWithCode(0), "")
        << "mode " << mode;
  }
}

// Both ROCM_PATH values are short enough for one std::string's own buffer, so a result that
// shares storage with a later call's shows the later value.
TEST(GetRocmPathTest, ResultsKeepTheirValues) {
  ASSERT_EQ(setenv("ROCM_PATH", "/first/rocm", 1), 0);
  const char* first = get_rocm_path(kNoLibrary);
  ASSERT_NE(first, nullptr);
  EXPECT_STREQ(first, "/first/rocm");

  ASSERT_EQ(setenv("ROCM_PATH", "/second/rocm", 1), 0);
  const char* second = get_rocm_path(kNoLibrary);
  ASSERT_NE(second, nullptr);
  EXPECT_STREQ(second, "/second/rocm");
  EXPECT_STREQ(first, "/first/rocm");

  ASSERT_EQ(unsetenv("ROCM_PATH"), 0);
  EXPECT_STREQ(get_rocm_path(kNoLibrary), "/opt/rocm");
}

// The canonical form of `path`, or "" if it does not resolve.
std::string canonical(const std::string& path) {
  char* resolved = realpath(path.c_str(), nullptr);
  if (resolved == nullptr) {
    return "";
  }
  std::string result(resolved);
  free(resolved);
  return result;
}

// The directory of the loaded object whose file name starts with `prefix`, or "".
std::string loaded_library_dir(const std::string& prefix) {
  std::pair<std::string, std::string> search{prefix, ""};
  dl_iterate_phdr(
      [](struct dl_phdr_info* info, size_t, void* data) {
        auto* s = static_cast<std::pair<std::string, std::string>*>(data);
        const std::string path = info->dlpi_name != nullptr ? info->dlpi_name : "";
        const size_t slash = path.find_last_of('/');
        if (slash == std::string::npos || path.compare(slash + 1, s->first.size(), s->first) != 0) {
          return 0;
        }
        s->second = path.substr(0, slash);
        return 1;
      },
      &search);
  return search.second;
}

// A mapped library gives the parent of its directory.
TEST(GetRocmPathTest, FindsAMappedLibrary) {
  const std::string dir = loaded_library_dir("librdc_bootstrap.so");
  ASSERT_FALSE(dir.empty()) << "librdc_bootstrap.so is not loaded";

  ASSERT_EQ(unsetenv("ROCM_PATH"), 0);
  const char* path = get_rocm_path("librdc_bootstrap.so");
  ASSERT_NE(path, nullptr);
  const std::string rocm(path);
  ASSERT_GE(rocm.size(), 3u);
  EXPECT_EQ(rocm.substr(rocm.size() - 3), "/..") << rocm;
  EXPECT_EQ(canonical(rocm), canonical(dir + "/..")) << rocm;
}

// Any part of a mapped file's path finds it, and text that is in no path, such as the
// permissions of a mapping, finds none. The path was cut where the text started:
// ".../lib/lib.." for "rdc_bootstrap", and ".." for "r-xp".
TEST(GetRocmPathTest, FindsAPartOfAPath) {
  const std::string dir = loaded_library_dir("librdc_bootstrap.so");
  ASSERT_FALSE(dir.empty()) << "librdc_bootstrap.so is not loaded";

  ASSERT_EQ(unsetenv("ROCM_PATH"), 0);
  for (const char* part : {"rdc_bootstrap", "bootstrap.so"}) {
    const std::string rocm(get_rocm_path(part));
    ASSERT_GE(rocm.size(), 3u) << part;
    EXPECT_EQ(rocm.substr(rocm.size() - 3), "/..") << part << ": " << rocm;
    EXPECT_EQ(canonical(rocm), canonical(dir + "/..")) << part << ": " << rocm;
  }
  EXPECT_STREQ(get_rocm_path("r-xp"), "/opt/rocm");
}

// A directory name finds a file too, in a path with spaces as well. The path was cut where
// the name started, so "portable-rdc" in ".../portable-rdc/lib/librdc.so" gave ".../..".
TEST(GetRocmPathTest, FindsADirectoryNameInAPathWithSpaces) {
  char root[] = "/tmp/rdc rocm path.XXXXXX";
  ASSERT_NE(mkdtemp(root), nullptr);
  const std::string lib = std::string(root) + "/lib";
  const std::string file = lib + "/mapped";
  ASSERT_EQ(mkdir(lib.c_str(), 0700), 0);
  const int fd = open(file.c_str(), O_RDWR | O_CREAT | O_EXCL, 0600);
  ASSERT_GE(fd, 0);
  ASSERT_EQ(write(fd, "x", 1), 1);
  void* map = mmap(nullptr, 1, PROT_READ, MAP_PRIVATE, fd, 0);  // a line in /proc/self/maps
  ASSERT_NE(map, MAP_FAILED);

  ASSERT_EQ(unsetenv("ROCM_PATH"), 0);
  const std::string name = strrchr(root, '/') + 1;  // "rdc rocm path.XXXXXX"
  EXPECT_EQ(std::string(get_rocm_path(name.c_str())), lib + "/..");

  munmap(map, 1);
  close(fd);
  unlink(file.c_str());
  rmdir(lib.c_str());
  rmdir(root);
}

// A null search string crashed in std::string::find(); it runs in a child process.
TEST(GetRocmPathTest, AcceptsANullSearchString) {
  ASSERT_EQ(unsetenv("ROCM_PATH"), 0);
  EXPECT_EXIT(
      {
        const char* path = get_rocm_path(nullptr);
        _exit(path != nullptr && strcmp(path, "/opt/rocm") == 0 ? 0 : 1);
      },
      ::testing::ExitedWithCode(0), "");
}

// rdc_config_get() left total_settings as the caller had it when the call failed. A NULL
// settings is a bad argument, not a bad handle.
TEST(ConfigGetTest, ReportsNoSettingWhenItFails) {
  rdc_config_setting_list_t settings;
  memset(&settings, 0xA5, sizeof(settings));
  EXPECT_EQ(rdc_config_get(nullptr, 1, &settings), RDC_ST_INVALID_HANDLER);
  EXPECT_EQ(settings.total_settings, 0u);
  EXPECT_EQ(rdc_config_get(nullptr, 1, nullptr), RDC_ST_BAD_PARAMETER);
}

// Each of these wrappers returns RDC_ST_INVALID_HANDLER for a null handle and valid other
// arguments.
TEST(NullHandleTest, WrappersRefuseANullHandle) {
  constexpr rdc_status_t kRefused = RDC_ST_INVALID_HANDLER;
  rdc_device_attributes_t attributes;
  rdc_field_group_info_t field_group_info;
  auto test_result = std::make_unique<rdc_diag_test_result_t>();
  rdc_config_setting_t setting = {};
  rdc_config_setting_list_t settings;
  unsigned int components = 0;
  auto health = std::make_unique<rdc_health_response_t>();
  rdc_policy_t policy = {};
  uint32_t count = 0;
  rdc_policy_t policies[RDC_MAX_POLICY_SETTINGS];
  auto topology = std::make_unique<rdc_device_topology_t>();
  auto link_status = std::make_unique<rdc_link_status_t>();

  EXPECT_EQ(rdc_field_update_all(nullptr, 0), kRefused);
  EXPECT_EQ(rdc_job_remove_all(nullptr), kRefused);
  EXPECT_EQ(rdc_group_gpu_add(nullptr, 1, 0), kRefused);
  EXPECT_EQ(rdc_device_get_attributes(nullptr, 0, &attributes), kRefused);
  EXPECT_EQ(rdc_group_field_add_field(nullptr, 1, RDC_FI_GPU_COUNT), kRefused);
  EXPECT_EQ(rdc_group_field_get_info(nullptr, 1, &field_group_info), kRefused);
  EXPECT_EQ(rdc_field_unwatch(nullptr, 1, 1), kRefused);
  EXPECT_EQ(rdc_group_gpu_destroy(nullptr, 1), kRefused);
  EXPECT_EQ(rdc_group_field_destroy(nullptr, 1), kRefused);
  EXPECT_EQ(rdc_test_case_run(nullptr, 1, RDC_DIAG_COMPUTE_PROCESS, nullptr, 0, test_result.get(),
                              nullptr),
            kRefused);
  EXPECT_EQ(rdc_config_set(nullptr, 1, setting), kRefused);
  EXPECT_EQ(rdc_config_get(nullptr, 1, &settings), kRefused);
  EXPECT_EQ(rdc_config_clear(nullptr, 1), kRefused);
  EXPECT_EQ(rdc_health_set(nullptr, 1, RDC_HEALTH_WATCH_PCIE), kRefused);
  EXPECT_EQ(rdc_health_get(nullptr, 1, &components), kRefused);
  EXPECT_EQ(rdc_health_check(nullptr, 1, health.get()), kRefused);
  EXPECT_EQ(rdc_health_clear(nullptr, 1), kRefused);
  EXPECT_EQ(rdc_policy_set(nullptr, 1, policy), kRefused);
  EXPECT_EQ(rdc_policy_get(nullptr, 1, &count, policies), kRefused);
  EXPECT_EQ(rdc_policy_delete(nullptr, 1, RDC_POLICY_COND_THERMAL), kRefused);
  EXPECT_EQ(rdc_policy_unregister(nullptr, 1), kRefused);
  EXPECT_EQ(rdc_device_topology_get(nullptr, 0, topology.get()), kRefused);
  EXPECT_EQ(rdc_link_status_get(nullptr, link_status.get()), kRefused);
}

// Calls from several threads at once; ThreadSanitizer checks how they share state.
TEST(GetRocmPathTest, ConcurrentCallsAgree) {
  ASSERT_EQ(setenv("ROCM_PATH", "/concurrent/rocm", 1), 0);
  constexpr int kThreads = 8;
  constexpr int kCalls = 50;
  std::atomic<int> wrong{0};
  std::vector<std::thread> threads;
  for (int t = 0; t < kThreads; t++) {
    threads.emplace_back([&wrong] {
      for (int i = 0; i < kCalls; i++) {
        const char* path = get_rocm_path(kNoLibrary);
        if (path == nullptr || strcmp(path, "/concurrent/rocm") != 0) {
          wrong++;
        }
      }
    });
  }
  for (auto& thread : threads) {
    thread.join();
  }
  EXPECT_EQ(wrong.load(), 0);
  ASSERT_EQ(unsetenv("ROCM_PATH"), 0);
}

// A NULL argument returned RDC_ST_INVALID_HANDLER, which names a bad handle. The arguments
// are checked first, so a NULL handle and a NULL argument give RDC_ST_BAD_PARAMETER too.
TEST(NullArgumentTest, IsABadParameterNotABadHandle) {
  uint32_t gpus[RDC_MAX_NUM_DEVICES];
  rdc_gpu_group_t groups[RDC_MAX_NUM_GROUPS];
  rdc_field_grp_t field_groups[RDC_MAX_NUM_FIELD_GROUPS];
  rdc_field_t fields[] = {RDC_FI_GPU_TEMP};
  rdc_field_grp_t field_group = 0;
  rdc_field_value value;
  uint64_t since = 0;
  rdc_group_info_t group_info;
  uint32_t count = 0;

  EXPECT_EQ(rdc_device_get_all(nullptr, gpus, nullptr), RDC_ST_BAD_PARAMETER);
  EXPECT_EQ(rdc_device_get_attributes(nullptr, 0, nullptr), RDC_ST_BAD_PARAMETER);
  EXPECT_EQ(rdc_device_get_component_version(nullptr, RDC_AMDSMI_COMPONENT, nullptr),
            RDC_ST_BAD_PARAMETER);
  EXPECT_EQ(rdc_group_field_create(nullptr, 1, nullptr, "f", &field_group), RDC_ST_BAD_PARAMETER);
  EXPECT_EQ(rdc_group_field_create(nullptr, 1, fields, nullptr, &field_group),
            RDC_ST_BAD_PARAMETER);
  EXPECT_EQ(rdc_group_field_create(nullptr, 1, fields, "f", nullptr), RDC_ST_BAD_PARAMETER);
  EXPECT_EQ(rdc_group_gpu_get_info(nullptr, 0, nullptr), RDC_ST_BAD_PARAMETER);
  EXPECT_EQ(rdc_group_get_all_ids(nullptr, groups, nullptr), RDC_ST_BAD_PARAMETER);
  EXPECT_EQ(rdc_group_field_get_all_ids(nullptr, field_groups, nullptr), RDC_ST_BAD_PARAMETER);
  EXPECT_EQ(rdc_field_get_latest_value(nullptr, 0, RDC_FI_GPU_TEMP, nullptr), RDC_ST_BAD_PARAMETER);
  EXPECT_EQ(rdc_field_get_value_since(nullptr, 0, RDC_FI_GPU_TEMP, 0, nullptr, &value),
            RDC_ST_BAD_PARAMETER);
  EXPECT_EQ(rdc_field_get_value_since(nullptr, 0, RDC_FI_GPU_TEMP, 0, &since, nullptr),
            RDC_ST_BAD_PARAMETER);
  EXPECT_EQ(rdc_get_num_partition(nullptr, 0, nullptr), RDC_ST_BAD_PARAMETER);
  EXPECT_EQ(rdc_instance_profile_get(nullptr, 0, RDC_ACCELERATOR_XCC, nullptr),
            RDC_ST_BAD_PARAMETER);
  EXPECT_EQ(get_mixed_component_version(nullptr, RDCD_COMPONENT, nullptr), RDC_ST_BAD_PARAMETER);
  // These two crashed through rdcd: the client wrote through the NULL results.
  EXPECT_EQ(rdc_device_topology_get(nullptr, 0, nullptr), RDC_ST_BAD_PARAMETER);
  EXPECT_EQ(rdc_link_status_get(nullptr, nullptr), RDC_ST_BAD_PARAMETER);
  // These three wrote through a NULL list once there was a GPU or a group to list.
  EXPECT_EQ(rdc_device_get_all(nullptr, nullptr, &count), RDC_ST_BAD_PARAMETER);
  EXPECT_EQ(rdc_group_get_all_ids(nullptr, nullptr, &count), RDC_ST_BAD_PARAMETER);
  EXPECT_EQ(rdc_group_field_get_all_ids(nullptr, nullptr, &count), RDC_ST_BAD_PARAMETER);
  // A NULL handle alone is still a bad handle.
  EXPECT_EQ(rdc_group_gpu_get_info(nullptr, 0, &group_info), RDC_ST_INVALID_HANDLER);
}

// RDC_LOG lines from 8 threads at once must each come out whole. The logger writes to
// std::cout, so fd 1 goes to a file during the test.
TEST(RdcLogTest, ConcurrentLinesDoNotInterleave) {
  constexpr int kThreads = 8;
  constexpr int kLines = 200;
  std::string path = ::testing::TempDir() + "rdc_log_XXXXXX";
  const int file = mkstemp(&path[0]);
  ASSERT_GE(file, 0);
  std::cout.flush();
  fflush(stdout);
  const int saved_stdout = dup(STDOUT_FILENO);
  ASSERT_GE(saved_stdout, 0);
  ASSERT_EQ(dup2(file, STDOUT_FILENO), STDOUT_FILENO);
  std::vector<std::thread> threads;
  for (int t = 0; t < kThreads; t++) {
    threads.emplace_back([t] {
      for (int i = 0; i < kLines; i++) {
        RDC_LOG(RDC_ERROR, "thread " << t << " line " << i << " end");
      }
    });
  }
  for (auto& thread : threads) {
    thread.join();
  }
  std::cout.flush();
  fflush(stdout);
  ASSERT_EQ(dup2(saved_stdout, STDOUT_FILENO), STDOUT_FILENO);
  close(saved_stdout);
  close(file);

  std::ifstream log(path);
  const std::regex whole(
      R"(\d+\.\d{3} ERROR test_bootstrap_checks\.cc\(\d+\): thread (\d+) line (\d+) end)");
  std::set<std::pair<int, int>> lines;
  std::vector<std::string> broken;
  std::string line;
  while (std::getline(log, line)) {
    std::smatch match;
    if (std::regex_match(line, match, whole)) {
      lines.insert({std::stoi(match[1].str()), std::stoi(match[2].str())});
    } else if (broken.size() < 3) {
      broken.push_back(line);
    }
  }
  unlink(path.c_str());
  std::string examples;
  for (const auto& b : broken) {
    examples += "\n  " + b;
  }
  EXPECT_TRUE(broken.empty()) << "broken lines, for example:" << examples;
  EXPECT_EQ(lines.size(), static_cast<size_t>(kThreads * kLines));
}

// Not a handle: a call that uses it instead of refusing its arguments first crashes the
// child process the check runs in.
const rdc_handle_t kNotAHandle = reinterpret_cast<rdc_handle_t>(static_cast<uintptr_t>(16));

// get_field_id_from_name(NULL) built a std::string from NULL, which threw and ended the
// process.
TEST(GetFieldIdFromNameTest, NamesNullInvalid) {
  EXPECT_EXIT(_exit(get_field_id_from_name(nullptr) == RDC_FI_INVALID ? 0 : 1),
              ::testing::ExitedWithCode(0), "");
}

// The name that field_id_string() returns, such as "GPU_TEMP", gives the field back; only
// the enum name, such as "RDC_FI_GPU_TEMP", did.
TEST(GetFieldIdFromNameTest, TakesTheNamesOfFieldIdString) {
  int fields = 0;
  for (uint32_t id = 1; id < 16384; id++) {  // rdc_field_t's values: every field is below 16384
    const rdc_field_t field = static_cast<rdc_field_t>(id);
    const std::string name = field_id_string(field);
    if (name == "INVALID") {
      continue;  // no such field
    }
    fields++;
    EXPECT_EQ(get_field_id_from_name(name.c_str()), field) << name;
  }
  EXPECT_GT(fields, 200);
  EXPECT_EQ(get_field_id_from_name("GPU_TEMP"), RDC_FI_GPU_TEMP);
  EXPECT_EQ(get_field_id_from_name("RDC_FI_GPU_TEMP"), RDC_FI_GPU_TEMP);
  EXPECT_EQ(get_field_id_from_name("gpu_temp"), RDC_FI_INVALID);
}

// A max_keep_age of NaN made the cache drop every sample of the field, also for later watches.
TEST(FieldWatchTest, RefusesAMaxKeepAgeThatIsNotAFiniteNumberOfSecondsOrMore) {
  for (const double age :
       {std::numeric_limits<double>::quiet_NaN(), std::numeric_limits<double>::infinity(),
        -std::numeric_limits<double>::infinity(), -1.0, -1e-9}) {
    SCOPED_TRACE(age);
    EXPECT_EXIT(
        _exit(rdc_field_watch(kNotAHandle, 1, 1, 1000000, age, 10) == RDC_ST_BAD_PARAMETER ? 0 : 1),
        ::testing::ExitedWithCode(0), "");
  }
}

// rdc_connect()'s handle called a NULL callback for the first notification.
TEST(PolicyRegisterTest, RefusesANullCallback) {
  EXPECT_EXIT(_exit(rdc_policy_register(kNotAHandle, 1, nullptr) == RDC_ST_BAD_PARAMETER ? 0 : 1),
              ::testing::ExitedWithCode(0), "");
}

// rdc_policy_get() wrote through a NULL policies array once the group had a policy. A NULL
// argument is checked before the handle, so a NULL handle with it is a bad parameter too.
TEST(PolicyGetTest, RefusesNullOutputs) {
  rdc_policy_t policies[RDC_MAX_POLICY_SETTINGS];
  uint32_t count = 0;
  EXPECT_EQ(rdc_policy_get(nullptr, 1, &count, nullptr), RDC_ST_BAD_PARAMETER);
  EXPECT_EQ(rdc_policy_get(nullptr, 1, nullptr, policies), RDC_ST_BAD_PARAMETER);
}

}  // namespace
