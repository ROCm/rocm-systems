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

#include "core/inc/amd_hsa_loader.hpp"

#include <gtest/gtest.h>
#include <hsa.h>
#include <hsa_ext_amd.h>
#include <hsa_ven_amd_loader.h>

#include <atomic>
#include <cerrno>
#include <climits>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iterator>
#include <string>
#include <thread>
#include <vector>

#include <dlfcn.h>
#include <fcntl.h>
#include <sys/types.h>
#include <sys/wait.h>
#include <unistd.h>

extern "C" const uint8_t rocr_embedded_hsaco_start[];
extern "C" const uint8_t rocr_embedded_hsaco_end[];

namespace code_object_e2e {

bool WriteFull(int fd, const void* data, size_t size) {
  const auto* bytes = static_cast<const char*>(data);
  while (size != 0) {
    const ssize_t written = write(fd, bytes, size);
    if (written < 0 && errno == EINTR) continue;
    if (written <= 0) return false;
    bytes += written;
    size -= static_cast<size_t>(written);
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

bool TargetFailure(const char* operation, hsa_status_t status = HSA_STATUS_SUCCESS) {
  std::fprintf(stderr, "target: %s failed (status %d)\n", operation, static_cast<int>(status));
  return false;
}

std::string ExecutableDirectory() {
  char path[PATH_MAX];
  const ssize_t length = readlink("/proc/self/exe", path, sizeof(path) - 1);
  if (length <= 0) return ".";
  std::string executable(path, static_cast<size_t>(length));
  const auto separator = executable.rfind('/');
  return separator == std::string::npos ? "." : executable.substr(0, separator);
}

const std::string& FixturePath() {
  static const std::string path = []() {
    const char* override_path = std::getenv("ROCR_CODEOBJ_FIXTURE_PATH");
    if (override_path != nullptr) return std::string(override_path);
    std::string local = ExecutableDirectory() + "/rocr-code-object-e2e.hsaco";
    return access(local.c_str(), F_OK) == 0 ? local : std::string(ROCR_CODEOBJ_FIXTURE_PATH);
  }();
  return path;
}

std::vector<uint8_t> ReadFixture() {
  std::ifstream input(FixturePath(), std::ios::binary);
  return std::vector<uint8_t>(std::istreambuf_iterator<char>(input), {});
}

std::string LoadedHsaPath() {
  std::ifstream maps("/proc/self/maps");
  std::string line;
  while (std::getline(maps, line)) {
    const auto path = line.find("libhsa-runtime64.so");
    if (path == std::string::npos) continue;
    const auto begin = line.rfind(" /", path);
    if (begin != std::string::npos) return line.substr(begin + 1);
  }
  return {};
}

hsa_ven_amd_loader_1_04_pfn_t loader_api = {};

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

hsa_status_t RecordLoaderObject(hsa_executable_t, hsa_loaded_code_object_t loaded, void* data) {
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
  LOADER_INFO(CODE_OBJECT_STORAGE_MEMORY_BASE, elf_addr);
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
  if (status != HSA_STATUS_SUCCESS || uri_length >= uri_capacity) return HSA_STATUS_ERROR;
  status = loader_api.hsa_ven_amd_loader_loaded_code_object_get_info(
      loaded, HSA_VEN_AMD_LOADER_LOADED_CODE_OBJECT_INFO_URI, output.uri);
  if (status != HSA_STATUS_SUCCESS) return status;
  output.uri[uri_length] = '\0';
  output.memory = std::strncmp(output.uri, "memory://", 9) == 0;
  ++message->count;
  return HSA_STATUS_SUCCESS;
}

const std::string& WrapperLibraryPath() {
  static const std::string path = []() {
    const char* override_path = std::getenv("ROCR_CODEOBJ_WRAPPER_PATH");
    if (override_path != nullptr) return std::string(override_path);
    std::string local = ExecutableDirectory() + "/librocr-code-object-tool-wrapper.so";
    return access(local.c_str(), F_OK) == 0 ? local : std::string(ROCR_CODEOBJ_WRAPPER_LIBRARY);
  }();
  return path;
}

bool ReadWrapperCounts(TargetMessage& message) {
  if (std::getenv("ROCR_CODEOBJ_ENABLE_WRAPPER") == nullptr) return true;
  void* handle = dlopen(WrapperLibraryPath().c_str(), RTLD_NOW | RTLD_NOLOAD);
  if (handle == nullptr) return false;
  auto* loads =
      static_cast<std::atomic<uint32_t>*>(dlsym(handle, "rocr_code_object_wrapper_loads"));
  auto* unloads =
      static_cast<std::atomic<uint32_t>*>(dlsym(handle, "rocr_code_object_wrapper_unloads"));
  if (loads == nullptr || unloads == nullptr) {
    dlclose(handle);
    return false;
  }
  message.wrapper_loads = loads->load(std::memory_order_relaxed);
  message.wrapper_unloads = unloads->load(std::memory_order_relaxed);
  return dlclose(handle) == 0;
}

bool SendMessage(int fd, uint32_t count) {
  TargetMessage message = {};
  message.magic = message_magic;
  message.count = count;
  if (!ReadWrapperCounts(message)) return false;
  const std::string path = LoadedHsaPath();
  if (path.size() >= sizeof(message.hsa_path)) return false;
  std::strcpy(message.hsa_path, path.c_str());
  return WriteFull(fd, &message, sizeof(message));
}

bool RunBasicTarget(int output, int control) {
  hsa_status_t status = hsa_init();
  if (status != HSA_STATUS_SUCCESS) return TargetFailure("hsa_init", status);
  status = hsa_system_get_major_extension_table(HSA_EXTENSION_AMD_LOADER, 1, sizeof(loader_api),
                                                &loader_api);
  if (status != HSA_STATUS_SUCCESS) return TargetFailure("get loader extension", status);
  hsa_agent_t agent = {};
  status = hsa_iterate_agents(FindGpu, &agent);
  if (status != HSA_STATUS_INFO_BREAK) return TargetFailure("hsa_iterate_agents", status);
  const auto bytes = ReadFixture();
  if (bytes.empty()) return TargetFailure("read fixture");

  hsa_executable_t executable = {};
  status = hsa_executable_create_alt(HSA_PROFILE_FULL, HSA_DEFAULT_FLOAT_ROUNDING_MODE_DEFAULT,
                                     nullptr, &executable);
  if (status != HSA_STATUS_SUCCESS) return TargetFailure("hsa_executable_create_alt", status);
  hsa_code_object_reader_t memory_reader = {};
  status = hsa_code_object_reader_create_from_memory(bytes.data(), bytes.size(), &memory_reader);
  if (status != HSA_STATUS_SUCCESS) return TargetFailure("create memory reader", status);
  const int file = open(FixturePath().c_str(), O_RDONLY);
  if (file < 0) return TargetFailure("open fixture");
  hsa_code_object_reader_t file_reader = {};
  status = hsa_code_object_reader_create_from_file(file, &file_reader);
  if (status != HSA_STATUS_SUCCESS) return TargetFailure("create file reader", status);
  const int retained =
      rocr::amd::hsa::loader::CodeObjectReaderImpl::Object(file_reader)->GetFileDescriptor();
  const int descriptor_flags = fcntl(retained, F_GETFD);
  if (retained == file || descriptor_flags == -1 || (descriptor_flags & FD_CLOEXEC) == 0)
    return TargetFailure("create private file reader descriptor");
  if (close(file) != 0) return TargetFailure("close caller fd");
  status =
      hsa_executable_load_agent_code_object(executable, agent, memory_reader, nullptr, nullptr);
  if (status != HSA_STATUS_SUCCESS) return TargetFailure("load memory object", status);
  hsa_executable_t file_executable = {};
  status = hsa_executable_create_alt(HSA_PROFILE_FULL, HSA_DEFAULT_FLOAT_ROUNDING_MODE_DEFAULT,
                                     nullptr, &file_executable);
  if (status != HSA_STATUS_SUCCESS) return TargetFailure("create file executable", status);
  status =
      hsa_executable_load_agent_code_object(file_executable, agent, file_reader, nullptr, nullptr);
  if (status != HSA_STATUS_SUCCESS) return TargetFailure("load file object", status);
  status = hsa_executable_freeze(executable, nullptr);
  if (status != HSA_STATUS_SUCCESS) return TargetFailure("freeze memory executable", status);
  status = hsa_executable_freeze(file_executable, nullptr);
  if (status != HSA_STATUS_SUCCESS) return TargetFailure("freeze file executable", status);

  TargetMessage message = {};
  message.magic = message_magic;
  const std::string path = LoadedHsaPath();
  if (path.size() >= sizeof(message.hsa_path)) return TargetFailure("libhsa path");
  std::strcpy(message.hsa_path, path.c_str());
  status = loader_api.hsa_ven_amd_loader_executable_iterate_loaded_code_objects(
      executable, RecordLoaderObject, &message);
  if (status == HSA_STATUS_SUCCESS)
    status = loader_api.hsa_ven_amd_loader_executable_iterate_loaded_code_objects(
        file_executable, RecordLoaderObject, &message);
  if (status != HSA_STATUS_SUCCESS) return TargetFailure("iterate loaded objects", status);
  if (!ReadWrapperCounts(message)) return TargetFailure("read wrapper counts");
  if (message.count != 2 || !WriteFull(output, &message, sizeof(message)))
    return TargetFailure("send loaded message");

  char command;
  if (!ReadFull(control, &command, 1)) return TargetFailure("read destroy command");
  status = hsa_executable_destroy(executable);
  if (status == HSA_STATUS_SUCCESS) status = hsa_executable_destroy(file_executable);
  if (status != HSA_STATUS_SUCCESS) return TargetFailure("destroy executable", status);
  if (!SendMessage(output, 0)) return TargetFailure("send unloaded message");
  if (!ReadFull(control, &command, 1)) return TargetFailure("read exit command");

  hsa_code_object_reader_destroy(file_reader);
  hsa_code_object_reader_destroy(memory_reader);
  hsa_shut_down();
  return true;
}

bool RunChurnTarget(int output, int control) {
  hsa_status_t status = hsa_init();
  if (status != HSA_STATUS_SUCCESS) return TargetFailure("hsa_init", status);
  hsa_agent_t agent = {};
  status = hsa_iterate_agents(FindGpu, &agent);
  if (status != HSA_STATUS_INFO_BREAK) return TargetFailure("hsa_iterate_agents", status);
  const auto bytes = ReadFixture();
  if (bytes.empty()) return TargetFailure("read fixture");

  std::atomic<bool> failed{false};
  std::vector<std::thread> threads;
  for (size_t t = 0; t < 8; ++t) {
    threads.emplace_back([&]() {
      for (size_t i = 0; i < 200 && !failed.load(); ++i) {
        hsa_executable_t executable = {};
        hsa_code_object_reader_t reader = {};
        hsa_status_t thread_status = hsa_executable_create_alt(
            HSA_PROFILE_FULL, HSA_DEFAULT_FLOAT_ROUNDING_MODE_DEFAULT, nullptr, &executable);
        if (thread_status == HSA_STATUS_SUCCESS)
          thread_status =
              hsa_code_object_reader_create_from_memory(bytes.data(), bytes.size(), &reader);
        if (thread_status == HSA_STATUS_SUCCESS)
          thread_status =
              hsa_executable_load_agent_code_object(executable, agent, reader, nullptr, nullptr);
        if (thread_status == HSA_STATUS_SUCCESS) thread_status = hsa_executable_destroy(executable);
        if (thread_status == HSA_STATUS_SUCCESS)
          thread_status = hsa_code_object_reader_destroy(reader);
        if (thread_status != HSA_STATUS_SUCCESS) {
          TargetFailure("churn iteration", thread_status);
          failed.store(true);
        }
      }
    });
  }
  const char started = 'S';
  if (!WriteFull(output, &started, 1)) return TargetFailure("send churn start");
  for (auto& thread : threads) thread.join();
  const char done = failed.load() ? 'F' : 'D';
  if (!WriteFull(output, &done, 1)) return TargetFailure("send churn done");
  char command;
  if (!ReadFull(control, &command, 1)) return TargetFailure("read churn exit");
  hsa_shut_down();
  return !failed.load();
}

bool RunEmbeddedTarget(int output, int control) {
  hsa_status_t status = hsa_init();
  if (status != HSA_STATUS_SUCCESS) return TargetFailure("hsa_init", status);
  status = hsa_system_get_major_extension_table(HSA_EXTENSION_AMD_LOADER, 1, sizeof(loader_api),
                                                &loader_api);
  if (status != HSA_STATUS_SUCCESS) return TargetFailure("get loader extension", status);
  hsa_agent_t agent = {};
  status = hsa_iterate_agents(FindGpu, &agent);
  if (status != HSA_STATUS_INFO_BREAK) return TargetFailure("hsa_iterate_agents", status);

  const size_t size = static_cast<size_t>(rocr_embedded_hsaco_end - rocr_embedded_hsaco_start);
  if (size == 0) return TargetFailure("embedded fixture");
  hsa_executable_t executable = {};
  status = hsa_executable_create_alt(HSA_PROFILE_FULL, HSA_DEFAULT_FLOAT_ROUNDING_MODE_DEFAULT,
                                     nullptr, &executable);
  if (status != HSA_STATUS_SUCCESS) return TargetFailure("create executable", status);
  hsa_code_object_reader_t reader = {};
  status = hsa_code_object_reader_create_from_memory(rocr_embedded_hsaco_start, size, &reader);
  if (status != HSA_STATUS_SUCCESS) return TargetFailure("create embedded reader", status);
  status = hsa_executable_load_agent_code_object(executable, agent, reader, nullptr, nullptr);
  if (status != HSA_STATUS_SUCCESS) return TargetFailure("load embedded object", status);

  TargetMessage message = {};
  message.magic = message_magic;
  const std::string path = LoadedHsaPath();
  if (path.size() >= sizeof(message.hsa_path)) return TargetFailure("libhsa path");
  std::strcpy(message.hsa_path, path.c_str());
  status = loader_api.hsa_ven_amd_loader_executable_iterate_loaded_code_objects(
      executable, RecordLoaderObject, &message);
  if (status != HSA_STATUS_SUCCESS || message.count != 1)
    return TargetFailure("record embedded object", status);
  message.objects[0].embedded = true;
  if (!WriteFull(output, &message, sizeof(message))) return TargetFailure("send embedded message");

  char command;
  if (!ReadFull(control, &command, 1)) return TargetFailure("read freeze command");
  status = hsa_executable_freeze(executable, nullptr);
  if (status != HSA_STATUS_SUCCESS) return TargetFailure("freeze embedded executable", status);
  status = hsa_executable_destroy(executable);
  if (status != HSA_STATUS_SUCCESS) return TargetFailure("destroy embedded executable", status);
  if (!SendMessage(output, 0)) return TargetFailure("send embedded unload");
  if (!ReadFull(control, &command, 1)) return TargetFailure("read embedded exit");
  hsa_code_object_reader_destroy(reader);
  hsa_shut_down();
  return true;
}

bool RunShutdownTarget(int output, int control) {
  hsa_status_t status = hsa_init();
  if (status != HSA_STATUS_SUCCESS) return TargetFailure("hsa_init", status);
  status = hsa_system_get_major_extension_table(HSA_EXTENSION_AMD_LOADER, 1, sizeof(loader_api),
                                                &loader_api);
  if (status != HSA_STATUS_SUCCESS) return TargetFailure("get loader extension", status);
  hsa_agent_t agent = {};
  status = hsa_iterate_agents(FindGpu, &agent);
  if (status != HSA_STATUS_INFO_BREAK) return TargetFailure("hsa_iterate_agents", status);
  const auto bytes = ReadFixture();
  if (bytes.empty()) return TargetFailure("read fixture");

  hsa_executable_t executable = {};
  status = hsa_executable_create_alt(HSA_PROFILE_FULL, HSA_DEFAULT_FLOAT_ROUNDING_MODE_DEFAULT,
                                     nullptr, &executable);
  if (status != HSA_STATUS_SUCCESS) return TargetFailure("create executable", status);
  hsa_code_object_reader_t reader = {};
  status = hsa_code_object_reader_create_from_memory(bytes.data(), bytes.size(), &reader);
  if (status != HSA_STATUS_SUCCESS) return TargetFailure("create reader", status);
  status = hsa_executable_load_agent_code_object(executable, agent, reader, nullptr, nullptr);
  if (status != HSA_STATUS_SUCCESS) return TargetFailure("load object", status);
  status = hsa_code_object_reader_destroy(reader);
  if (status != HSA_STATUS_SUCCESS) return TargetFailure("destroy reader", status);

  TargetMessage message = {};
  message.magic = message_magic;
  const std::string path = LoadedHsaPath();
  if (path.size() >= sizeof(message.hsa_path)) return TargetFailure("libhsa path");
  std::strcpy(message.hsa_path, path.c_str());
  status = loader_api.hsa_ven_amd_loader_executable_iterate_loaded_code_objects(
      executable, RecordLoaderObject, &message);
  if (status != HSA_STATUS_SUCCESS || !WriteFull(output, &message, sizeof(message)))
    return TargetFailure("send initial shutdown message", status);

  char command;
  if (!ReadFull(control, &command, 1)) return TargetFailure("read shutdown command");
  status = hsa_shut_down();
  if (status != HSA_STATUS_SUCCESS) return TargetFailure("hsa_shut_down", status);
  if (!SendMessage(output, 0)) return TargetFailure("send shutdown message");

  if (!ReadFull(control, &command, 1)) return TargetFailure("read reinit command");
  status = hsa_init();
  if (status != HSA_STATUS_SUCCESS) return TargetFailure("second hsa_init", status);
  status = hsa_system_get_major_extension_table(HSA_EXTENSION_AMD_LOADER, 1, sizeof(loader_api),
                                                &loader_api);
  if (status != HSA_STATUS_SUCCESS) return TargetFailure("second loader extension", status);
  status = hsa_iterate_agents(FindGpu, &agent);
  if (status != HSA_STATUS_INFO_BREAK) return TargetFailure("second hsa_iterate_agents", status);
  executable = {};
  status = hsa_executable_create_alt(HSA_PROFILE_FULL, HSA_DEFAULT_FLOAT_ROUNDING_MODE_DEFAULT,
                                     nullptr, &executable);
  if (status != HSA_STATUS_SUCCESS) return TargetFailure("create second executable", status);
  reader = {};
  status = hsa_code_object_reader_create_from_memory(bytes.data(), bytes.size(), &reader);
  if (status != HSA_STATUS_SUCCESS) return TargetFailure("create second reader", status);
  status = hsa_executable_load_agent_code_object(executable, agent, reader, nullptr, nullptr);
  if (status != HSA_STATUS_SUCCESS) return TargetFailure("load second object", status);

  message = {};
  message.magic = message_magic;
  std::strcpy(message.hsa_path, path.c_str());
  status = loader_api.hsa_ven_amd_loader_executable_iterate_loaded_code_objects(
      executable, RecordLoaderObject, &message);
  if (status != HSA_STATUS_SUCCESS || !WriteFull(output, &message, sizeof(message)))
    return TargetFailure("send reinit message", status);

  if (!ReadFull(control, &command, 1)) return TargetFailure("read second destroy command");
  status = hsa_executable_destroy(executable);
  if (status != HSA_STATUS_SUCCESS) return TargetFailure("destroy second executable", status);
  if (!SendMessage(output, 0)) return TargetFailure("send second unload");
  if (!ReadFull(control, &command, 1)) return TargetFailure("read second exit");
  hsa_code_object_reader_destroy(reader);
  hsa_shut_down();
  return true;
}

hsa_status_t FindCpu(hsa_agent_t agent, void* data) {
  hsa_device_type_t type;
  const hsa_status_t status = hsa_agent_get_info(agent, HSA_AGENT_INFO_DEVICE, &type);
  if (status != HSA_STATUS_SUCCESS) return status;
  if (type == HSA_DEVICE_TYPE_CPU) {
    *static_cast<hsa_agent_t*>(data) = agent;
    return HSA_STATUS_INFO_BREAK;
  }
  return HSA_STATUS_SUCCESS;
}

hsa_status_t FindDevicePool(hsa_amd_memory_pool_t pool, void* data) {
  hsa_amd_segment_t segment;
  hsa_status_t status =
      hsa_amd_memory_pool_get_info(pool, HSA_AMD_MEMORY_POOL_INFO_SEGMENT, &segment);
  if (status != HSA_STATUS_SUCCESS || segment != HSA_AMD_SEGMENT_GLOBAL) return status;
  uint32_t flags = 0;
  status = hsa_amd_memory_pool_get_info(pool, HSA_AMD_MEMORY_POOL_INFO_GLOBAL_FLAGS, &flags);
  if (status != HSA_STATUS_SUCCESS) return status;
  if ((flags & HSA_AMD_MEMORY_POOL_GLOBAL_FLAG_KERNARG_INIT) != 0) return HSA_STATUS_SUCCESS;
  *static_cast<hsa_amd_memory_pool_t*>(data) = pool;
  return HSA_STATUS_INFO_BREAK;
}

bool RunVenLoaderTarget(int output, int control) {
  hsa_status_t status = hsa_init();
  if (status != HSA_STATUS_SUCCESS) return TargetFailure("hsa_init", status);
  status = hsa_system_get_major_extension_table(HSA_EXTENSION_AMD_LOADER, 1, sizeof(loader_api),
                                                &loader_api);
  if (status != HSA_STATUS_SUCCESS) return TargetFailure("get loader extension", status);
  hsa_agent_t agent = {};
  hsa_agent_t cpu = {};
  status = hsa_iterate_agents(FindGpu, &agent);
  if (status != HSA_STATUS_INFO_BREAK) return TargetFailure("find GPU", status);
  status = hsa_iterate_agents(FindCpu, &cpu);
  if (status != HSA_STATUS_INFO_BREAK) return TargetFailure("find CPU", status);

  const int file = open(FixturePath().c_str(), O_RDONLY);
  if (file < 0) return TargetFailure("open fixture");
  hsa_code_object_reader_t reader = {};
  status = hsa_code_object_reader_create_from_file(file, &reader);
  if (status != HSA_STATUS_SUCCESS) return TargetFailure("create file reader", status);
  if (close(file) != 0) return TargetFailure("close caller fd");
  size_t load_size = 0;
  status = loader_api.hsa_ven_amd_loader_code_object_reader_get_load_size(reader, &load_size);
  if (status != HSA_STATUS_SUCCESS) return TargetFailure("get load size", status);
  hsa_amd_memory_pool_t pool = {};
  status = hsa_amd_agent_iterate_memory_pools(agent, FindDevicePool, &pool);
  if (status != HSA_STATUS_INFO_BREAK) return TargetFailure("find device pool", status);
  size_t granule = 0;
  status =
      hsa_amd_memory_pool_get_info(pool, HSA_AMD_MEMORY_POOL_INFO_RUNTIME_ALLOC_GRANULE, &granule);
  if (status != HSA_STATUS_SUCCESS) return TargetFailure("get allocation granule", status);
  const size_t page_size = static_cast<size_t>(sysconf(_SC_PAGESIZE));
  const size_t align = granule > page_size ? granule : page_size;
  const size_t span = ((load_size + align - 1) / align) * align;

  void* address = nullptr;
  status = hsa_amd_vmem_address_reserve(&address, span, 0, 0);
  if (status != HSA_STATUS_SUCCESS) return TargetFailure("reserve address", status);
  hsa_amd_vmem_alloc_handle_t handle = {};
  status = hsa_amd_vmem_handle_create(pool, span, MEMORY_TYPE_NONE, 0, &handle);
  if (status != HSA_STATUS_SUCCESS) return TargetFailure("create vmem handle", status);
  status = hsa_amd_vmem_map(address, span, 0, handle, 0);
  if (status != HSA_STATUS_SUCCESS) return TargetFailure("map vmem", status);
  hsa_amd_memory_access_desc_t access[] = {
      {static_cast<hsa_access_permission_t>(HSA_ACCESS_PERMISSION_RW | HSA_ACCESS_PERMISSION_EX),
       agent},
      {HSA_ACCESS_PERMISSION_RO, cpu}};
  status = hsa_amd_vmem_set_access(address, span, access, 2);
  if (status != HSA_STATUS_SUCCESS) return TargetFailure("set vmem access", status);

  hsa_executable_t executable = {};
  status = hsa_executable_create_alt(HSA_PROFILE_FULL, HSA_DEFAULT_FLOAT_ROUNDING_MODE_DEFAULT,
                                     nullptr, &executable);
  if (status != HSA_STATUS_SUCCESS) return TargetFailure("create executable", status);
  status = loader_api.hsa_ven_amd_loader_executable_load_agent_code_object_at_address(
      executable, agent, reader, nullptr, address, span, nullptr);
  if (status != HSA_STATUS_SUCCESS) return TargetFailure("load at address", status);
  status = hsa_executable_freeze(executable, nullptr);
  if (status != HSA_STATUS_SUCCESS) return TargetFailure("freeze at-address executable", status);

  TargetMessage message = {};
  message.magic = message_magic;
  const std::string path = LoadedHsaPath();
  if (path.size() >= sizeof(message.hsa_path)) return TargetFailure("libhsa path");
  std::strcpy(message.hsa_path, path.c_str());
  status = loader_api.hsa_ven_amd_loader_executable_iterate_loaded_code_objects(
      executable, RecordLoaderObject, &message);
  if (status != HSA_STATUS_SUCCESS || message.count != 1)
    return TargetFailure("record at-address object", status);
  if (!WriteFull(output, &message, sizeof(message)))
    return TargetFailure("send at-address message");

  char command;
  if (!ReadFull(control, &command, 1)) return TargetFailure("read at-address destroy");
  status = hsa_executable_destroy(executable);
  if (status != HSA_STATUS_SUCCESS) return TargetFailure("destroy at-address executable", status);
  if (!SendMessage(output, 0)) return TargetFailure("send at-address unload");
  status = hsa_amd_vmem_unmap(address, span);
  if (status == HSA_STATUS_SUCCESS) status = hsa_amd_vmem_handle_release(handle);
  if (status == HSA_STATUS_SUCCESS) status = hsa_amd_vmem_address_free(address, span);
  if (status != HSA_STATUS_SUCCESS) return TargetFailure("release vmem", status);
  if (!ReadFull(control, &command, 1)) return TargetFailure("read at-address exit");
  hsa_code_object_reader_destroy(reader);
  hsa_shut_down();
  return true;
}

TargetProcess StartTarget(TargetMode mode) {
  int output_pipe[2] = {-1, -1};
  int control_pipe[2] = {-1, -1};
  if (pipe(output_pipe) != 0) return {-1, -1, -1};
  if (pipe(control_pipe) != 0) {
    close(output_pipe[0]);
    close(output_pipe[1]);
    return {-1, -1, -1};
  }
  const pid_t pid = fork();
  if (pid == 0) {
    close(output_pipe[0]);
    close(control_pipe[1]);
    if (mode == TargetMode::disabled && setenv("HSA_CODE_OBJECT_REGISTRY", "0", 1) != 0) _exit(1);
    if (mode == TargetMode::wrapper) {
      if (setenv("HSA_TOOLS_LIB", WrapperLibraryPath().c_str(), 1) != 0 ||
          setenv("ROCR_CODEOBJ_ENABLE_WRAPPER", "1", 1) != 0)
        _exit(1);
    }
    bool ok = false;
    switch (mode) {
      case TargetMode::basic:
      case TargetMode::disabled:
      case TargetMode::wrapper:
        ok = RunBasicTarget(output_pipe[1], control_pipe[0]);
        break;
      case TargetMode::churn:
        ok = RunChurnTarget(output_pipe[1], control_pipe[0]);
        break;
      case TargetMode::embedded:
        ok = RunEmbeddedTarget(output_pipe[1], control_pipe[0]);
        break;
      case TargetMode::shutdown:
        ok = RunShutdownTarget(output_pipe[1], control_pipe[0]);
        break;
      case TargetMode::ven_loader:
        ok = RunVenLoaderTarget(output_pipe[1], control_pipe[0]);
        break;
    }
    _exit(ok ? 0 : 1);
  }
  if (pid < 0) {
    close(output_pipe[0]);
    close(output_pipe[1]);
    close(control_pipe[0]);
    close(control_pipe[1]);
    return {-1, -1, -1};
  }
  close(output_pipe[1]);
  close(control_pipe[0]);
  return {pid, output_pipe[0], control_pipe[1]};
}

void FinishTarget(const TargetProcess& target) {
  char command = 'X';
  EXPECT_TRUE(WriteFull(target.control, &command, 1));
  close(target.control);
  close(target.output);
  int status = 0;
  ASSERT_EQ(waitpid(target.pid, &status, 0), target.pid);
  EXPECT_TRUE(WIFEXITED(status) && WEXITSTATUS(status) == 0);
}

}  // namespace code_object_e2e
