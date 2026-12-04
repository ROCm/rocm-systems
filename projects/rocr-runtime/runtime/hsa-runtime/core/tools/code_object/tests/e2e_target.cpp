////////////////////////////////////////////////////////////////////////////////
//
// The University of Illinois/NCSA
// Open Source License (NCSA)
//
// Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
//
// Developed by:
//
//                 AMD Research and AMD HSA Software Development
//
//                 Advanced Micro Devices, Inc.
//
//                 www.amd.com
//
// Permission is hereby granted, free of charge, to any person obtaining a copy
// of this software and associated documentation files (the "Software"), to
// deal in the Software without restriction, including without limitation
// the rights to use, copy, modify, merge, publish, distribute, sublicense,
// and/or sell copies of the Software, and to permit persons to whom the
// Software is furnished to do so, subject to the following conditions:
//
//  - Redistributions of source code must retain the above copyright notice,
//    this list of conditions and the following disclaimers.
//  - Redistributions in binary form must reproduce the above copyright
//    notice, this list of conditions and the following disclaimers in the
//    documentation and/or other materials provided with the distribution.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL
// THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
// THE SOFTWARE.
//
////////////////////////////////////////////////////////////////////////////////

#include "core/tools/code_object/tests/e2e_test.hpp"

#include <gtest/gtest.h>
#include <hsa.h>
#include <hsa_ext_amd.h>
#include <hsa_ven_amd_loader.h>

#include <cerrno>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iterator>
#include <string>
#include <vector>

#include <climits>
#include <fcntl.h>
#include <sys/resource.h>
#include <sys/wait.h>
#include <unistd.h>

namespace code_object_e2e {
namespace {

hsa_ven_amd_loader_1_04_pfn_t loader_api = {};

bool Fail(const char* operation, hsa_status_t status = HSA_STATUS_SUCCESS) {
  std::fprintf(stderr, "target: %s failed (status %d)\n", operation, static_cast<int>(status));
  return false;
}

std::string FixturePath() {
  char path[PATH_MAX];
  const ssize_t length = readlink("/proc/self/exe", path, sizeof(path) - 1);
  if (length <= 0) return ROCR_CODEOBJ_FIXTURE_PATH;
  std::string executable(path, static_cast<size_t>(length));
  const auto slash = executable.rfind('/');
  const std::string local = executable.substr(0, slash) + "/rocr-code-object-e2e.hsaco";
  return access(local.c_str(), F_OK) == 0 ? local : std::string(ROCR_CODEOBJ_FIXTURE_PATH);
}

hsa_status_t FindGpu(hsa_agent_t agent, void* data) {
  hsa_device_type_t type;
  const hsa_status_t status = hsa_agent_get_info(agent, HSA_AGENT_INFO_DEVICE, &type);
  if (status != HSA_STATUS_SUCCESS) return status;
  if (type == HSA_DEVICE_TYPE_GPU) {
    *static_cast<hsa_agent_t*>(data) = agent;
    return HSA_STATUS_INFO_BREAK;
  }
  return HSA_STATUS_SUCCESS;
}

hsa_status_t RecordObject(hsa_executable_t, hsa_loaded_code_object_t loaded, void* data) {
  auto* message = static_cast<TargetMessage*>(data);
  if (message->count >= 2) return HSA_STATUS_ERROR;
  auto& output = message->objects[message->count];
  hsa_agent_t agent = {};
  size_t uri_length = 0;
  hsa_status_t status = loader_api.hsa_ven_amd_loader_loaded_code_object_get_info(
      loaded, HSA_VEN_AMD_LOADER_LOADED_CODE_OBJECT_INFO_EXECUTABLE, &output.executable);
#define LOADER_INFO(name, field)                                                                   \
  if (status == HSA_STATUS_SUCCESS)                                                                \
  status = loader_api.hsa_ven_amd_loader_loaded_code_object_get_info(                              \
      loaded, HSA_VEN_AMD_LOADER_LOADED_CODE_OBJECT_INFO_##name, &output.field)
  LOADER_INFO(LOAD_BASE, load_base);
  LOADER_INFO(LOAD_SIZE, load_size);
  LOADER_INFO(LOAD_DELTA, load_delta);
  LOADER_INFO(CODE_OBJECT_STORAGE_MEMORY_SIZE, elf_size);
  if (status == HSA_STATUS_SUCCESS)
    status = loader_api.hsa_ven_amd_loader_loaded_code_object_get_info(
        loaded, HSA_VEN_AMD_LOADER_LOADED_CODE_OBJECT_INFO_AGENT, &agent);
#undef LOADER_INFO
  if (status != HSA_STATUS_SUCCESS) return status;
  status = hsa_agent_get_info(agent, static_cast<hsa_agent_info_t>(HSA_AMD_AGENT_INFO_DRIVER_UID),
                              &output.gpu_id);
  if (status != HSA_STATUS_SUCCESS) return status;
  status = loader_api.hsa_ven_amd_loader_loaded_code_object_get_info(
      loaded, HSA_VEN_AMD_LOADER_LOADED_CODE_OBJECT_INFO_URI_LENGTH, &uri_length);
  if (status != HSA_STATUS_SUCCESS || uri_length >= sizeof(output.uri)) return HSA_STATUS_ERROR;
  status = loader_api.hsa_ven_amd_loader_loaded_code_object_get_info(
      loaded, HSA_VEN_AMD_LOADER_LOADED_CODE_OBJECT_INFO_URI, output.uri);
  if (status != HSA_STATUS_SUCCESS) return status;
  output.uri[uri_length] = '\0';
  output.memory = std::strncmp(output.uri, "memory://", 9) == 0;
  ++message->count;
  return HSA_STATUS_SUCCESS;
}

struct LoadedObjects {
  std::vector<uint8_t> bytes;
  hsa_executable_t executables[2] = {};
  hsa_code_object_reader_t readers[2] = {};
  uint32_t count = 0;
};

bool Initialize(hsa_agent_t& agent) {
  hsa_status_t status = hsa_init();
  if (status != HSA_STATUS_SUCCESS) return Fail("hsa_init", status);
  status = hsa_system_get_major_extension_table(HSA_EXTENSION_AMD_LOADER, 1, sizeof(loader_api),
                                                &loader_api);
  if (status != HSA_STATUS_SUCCESS) return Fail("loader extension", status);
  status = hsa_iterate_agents(FindGpu, &agent);
  return status == HSA_STATUS_INFO_BREAK || Fail("find GPU", status);
}

bool Load(LoadedObjects& loaded, hsa_agent_t agent, bool file, TargetMessage& message) {
  hsa_executable_t executable = {};
  hsa_code_object_reader_t reader = {};
  hsa_status_t status = hsa_executable_create_alt(
      HSA_PROFILE_FULL, HSA_DEFAULT_FLOAT_ROUNDING_MODE_DEFAULT, nullptr, &executable);
  if (status != HSA_STATUS_SUCCESS) return Fail("create executable", status);
  if (file) {
    const int fd = open(FixturePath().c_str(), O_RDONLY);
    if (fd < 0) return Fail("open fixture");
    status = hsa_code_object_reader_create_from_file(fd, &reader);
    if (close(fd) != 0) return Fail("close caller fd");
  } else {
    status = hsa_code_object_reader_create_from_memory(loaded.bytes.data(), loaded.bytes.size(),
                                                       &reader);
  }
  if (status != HSA_STATUS_SUCCESS) return Fail("create reader", status);
  status = hsa_executable_load_agent_code_object(executable, agent, reader, nullptr, nullptr);
  if (status != HSA_STATUS_SUCCESS) return Fail("load object", status);
  status = loader_api.hsa_ven_amd_loader_executable_iterate_loaded_code_objects(
      executable, RecordObject, &message);
  if (status != HSA_STATUS_SUCCESS) return Fail("iterate object", status);
  loaded.executables[loaded.count] = executable;
  loaded.readers[loaded.count] = reader;
  ++loaded.count;
  return true;
}

bool LoadBoth(LoadedObjects& loaded, hsa_agent_t agent, TargetMessage& message) {
  loaded.bytes = ReadFixture();
  if (loaded.bytes.empty()) return Fail("read fixture");
  return Load(loaded, agent, false, message) && Load(loaded, agent, true, message);
}

void Cleanup(LoadedObjects& loaded) {
  for (uint32_t i = 0; i < loaded.count; ++i) {
    if (loaded.executables[i].handle != 0) hsa_executable_destroy(loaded.executables[i]);
    if (loaded.readers[i].handle != 0) hsa_code_object_reader_destroy(loaded.readers[i]);
  }
}

bool LoadWithoutBytes(LoadedObjects& loaded, hsa_agent_t agent, TargetMessage& message) {
  rlimit saved = {};
  if (getrlimit(RLIMIT_NOFILE, &saved) != 0) return Fail("getrlimit");
  rlimit exhausted = saved;
  exhausted.rlim_cur = 0;
  if (setrlimit(RLIMIT_NOFILE, &exhausted) != 0) return Fail("setrlimit");
  const bool result = Load(loaded, agent, false, message);
  const int load_errno = errno;
  if (setrlimit(RLIMIT_NOFILE, &saved) != 0) return Fail("restore rlimit");
  errno = load_errno;
  return result;
}

bool RunTarget(TargetMode mode, int output, int control) {
  hsa_agent_t agent = {};
  if (!Initialize(agent)) return false;
  LoadedObjects loaded;
  TargetMessage message = {};
  char command = 0;
  if (mode == TargetMode::live) {
    if (!WriteFull(output, &message, sizeof(message))) return false;
    if (!ReadFull(control, &command, 1) || !LoadBoth(loaded, agent, message)) return false;
    if (!WriteFull(output, &message, sizeof(message))) return false;
    if (!ReadFull(control, &command, 1)) return false;
    for (uint32_t i = 0; i < loaded.count; ++i) {
      hsa_executable_destroy(loaded.executables[i]);
      loaded.executables[i].handle = 0;
    }
    message = {};
    if (!WriteFull(output, &message, sizeof(message))) return false;
    if (!ReadFull(control, &command, 1)) return false;
  } else if (mode == TargetMode::archive) {
    if (!LoadBoth(loaded, agent, message)) return false;
    for (uint32_t i = 0; i < loaded.count; ++i) {
      hsa_executable_destroy(loaded.executables[i]);
      loaded.executables[i].handle = 0;
    }
    if (!WriteFull(output, &message, sizeof(message)) || !ReadFull(control, &command, 1))
      return false;
  } else if (mode == TargetMode::exit_after_attach) {
    loaded.bytes = ReadFixture();
    if (!Load(loaded, agent, false, message) || !WriteFull(output, &message, sizeof(message)) ||
        !ReadFull(control, &command, 1))
      return false;
    _exit(0);
  } else if (mode == TargetMode::exit_before_attach) {
    loaded.bytes = ReadFixture();
    if (!Load(loaded, agent, false, message)) return false;
    _exit(0);
  } else if (mode == TargetMode::reinit || mode == TargetMode::no_bytes_reinit) {
    if (mode == TargetMode::no_bytes_reinit &&
        (!WriteFull(output, &message, sizeof(message)) || !ReadFull(control, &command, 1)))
      return false;
    loaded.bytes = ReadFixture();
    const bool loaded_ok = mode == TargetMode::no_bytes_reinit
        ? LoadWithoutBytes(loaded, agent, message)
        : Load(loaded, agent, false, message);
    if (!loaded_ok || !WriteFull(output, &message, sizeof(message)) ||
        !ReadFull(control, &command, 1))
      return false;
    if (hsa_shut_down() != HSA_STATUS_SUCCESS) return false;
    for (uint32_t i = 0; i < loaded.count; ++i) {
      loaded.executables[i].handle = 0;
      loaded.readers[i].handle = 0;
    }
    if (!Initialize(agent)) return false;
    TargetMessage second = {};
    if (!Load(loaded, agent, false, second) || !WriteFull(output, &second, sizeof(second)) ||
        !ReadFull(control, &command, 1))
      return false;
  }
  Cleanup(loaded);
  return hsa_shut_down() == HSA_STATUS_SUCCESS;
}

}  // namespace

bool WriteFull(int fd, const void* data, size_t size) {
  const auto* bytes = static_cast<const char*>(data);
  while (size != 0) {
    const ssize_t amount = write(fd, bytes, size);
    if (amount < 0 && errno == EINTR) continue;
    if (amount <= 0) return false;
    bytes += amount;
    size -= static_cast<size_t>(amount);
  }
  return true;
}

bool ReadFull(int fd, void* data, size_t size) {
  auto* bytes = static_cast<char*>(data);
  while (size != 0) {
    const ssize_t amount = read(fd, bytes, size);
    if (amount < 0 && errno == EINTR) continue;
    if (amount <= 0) return false;
    bytes += amount;
    size -= static_cast<size_t>(amount);
  }
  return true;
}

bool ReadMessage(TargetProcess& target, TargetMessage& message) {
  return ReadFull(target.output, &message, sizeof(message));
}

void SendCommand(TargetProcess& target, char command) {
  ASSERT_TRUE(WriteFull(target.control, &command, 1));
}

TargetProcess StartTarget(TargetMode mode) {
  int output[2] = {-1, -1};
  int control[2] = {-1, -1};
  if (pipe(output) != 0) return {};
  if (pipe(control) != 0) {
    close(output[0]);
    close(output[1]);
    return {};
  }
  const pid_t pid = fork();
  if (pid == 0) {
    close(output[0]);
    close(control[1]);
    _exit(RunTarget(mode, output[1], control[0]) ? 0 : 1);
  }
  if (pid < 0) {
    close(output[0]);
    close(output[1]);
    close(control[0]);
    close(control[1]);
    return {};
  }
  close(output[1]);
  close(control[0]);
  return {pid, output[0], control[1]};
}

TargetProcess::~TargetProcess() {
  if (control >= 0) close(control);
  if (output >= 0) close(output);
  if (pid > 0) {
    int status;
    while (waitpid(pid, &status, 0) < 0 && errno == EINTR) {
    }
  }
}

void FinishTarget(TargetProcess& target) {
  if (target.control >= 0) SendCommand(target, 'X');
  if (target.control >= 0) close(target.control);
  if (target.output >= 0) close(target.output);
  target.control = target.output = -1;
  int status = 0;
  ASSERT_EQ(waitpid(target.pid, &status, 0), target.pid);
  EXPECT_TRUE(WIFEXITED(status) && WEXITSTATUS(status) == 0);
  target.pid = -1;
}

std::vector<uint8_t> ReadFixture() {
  std::ifstream input(FixturePath(), std::ios::binary);
  return std::vector<uint8_t>(std::istreambuf_iterator<char>(input), {});
}

}  // namespace code_object_e2e
