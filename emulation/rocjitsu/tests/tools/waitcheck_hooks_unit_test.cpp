// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#include "hsa/hsa_api_trace.h"
#include "waitcheck_fixture.h"

#include <gtest/gtest.h>

#include <array>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <mutex>
#include <string>
#include <string_view>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

extern "C" bool OnLoad(HsaApiTable *table, uint64_t runtime_version, uint64_t failed_tool_count,
                       const char *const *failed_tool_names);
extern "C" void OnUnload();
extern "C" void rj_waitcheck_test_prior_queue_configure(
    decltype(hsa_queue_create) *create, decltype(hsa_queue_destroy) *destroy,
    decltype(AmdExtTable::hsa_amd_queue_create_fn) amd_create,
    decltype(AmdExtTable::hsa_amd_queue_intercept_create_fn) intercept_create);
extern "C" size_t rj_waitcheck_test_prior_queue_count();
extern "C" hsa_status_t HSA_API rj_waitcheck_test_prior_queue_create(
    hsa_agent_t agent, uint32_t size, hsa_queue_type32_t type,
    void (*callback)(hsa_status_t, hsa_queue_t *, void *), void *data,
    uint32_t private_segment_size, uint32_t group_segment_size, hsa_queue_t **queue);
extern "C" hsa_status_t HSA_API rj_waitcheck_test_prior_amd_queue_create(
    hsa_agent_t agent, hsa_amd_queue_create_desc_t *descs, uint32_t num_descs);
extern "C" hsa_status_t HSA_API rj_waitcheck_test_prior_intercept_create(
    hsa_agent_t agent, uint32_t size, hsa_queue_type32_t type,
    void (*callback)(hsa_status_t, hsa_queue_t *, void *), void *data,
    uint32_t private_segment_size, uint32_t group_segment_size, hsa_queue_t **queue);
extern "C" hsa_status_t HSA_API rj_waitcheck_test_prior_queue_destroy(hsa_queue_t *queue);

namespace {

using CreateFromFileWithOffsetSizeFn = hsa_status_t (*)(hsa_file_t, size_t, size_t,
                                                        hsa_code_object_reader_t *);
using LoadedCodeObjectGetInfoFn = hsa_status_t (*)(hsa_loaded_code_object_t, uint32_t, void *);

struct AmdLoaderTablePrefix {
  void *query_host_address = nullptr;
  void *query_segment_descriptors = nullptr;
  void *query_executable = nullptr;
  void *executable_iterate_loaded_code_objects = nullptr;
  LoadedCodeObjectGetInfoFn loaded_code_object_get_info = nullptr;
  CreateFromFileWithOffsetSizeFn create_from_file_with_offset_size = nullptr;
};

uint64_t g_next_reader = 1;
int g_load_calls = 0;
hsa_status_t g_load_status = HSA_STATUS_SUCCESS;
hsa_status_t g_freeze_during_load_status = HSA_STATUS_ERROR;
decltype(hsa_executable_freeze) *g_freeze_during_load = nullptr;
std::mutex g_load_pause_mutex;
std::condition_variable g_load_pause_changed;
bool g_pause_after_real_load = false;
bool g_real_load_reached = false;
bool g_release_real_load = false;
bool g_real_freeze_reached = false;
int g_first_tool_memory_calls = 0;
int g_first_tool_load_calls = 0;
int g_writer_calls = 0;
int g_preceding_packet_calls = 0;
int g_intercept_create_calls = 0;
uint64_t g_preceding_replacement_kernel = 0;
uint64_t g_written_kernel_object = 0;
size_t g_interceptor_chain_index = 0;
int64_t g_load_delta = 0x100000;
bool g_delta_available = true;
hsa_amd_queue_intercept_handler g_intercept_handler = nullptr;
void *g_intercept_data = nullptr;
hsa_queue_t g_intercept_queue{};
hsa_queue_t g_descriptor_queue{};
int g_queue_capacity = -1;
int g_live_queues = 0;
uint64_t g_loaded_image_base_override = 0;
size_t g_mapped_image_size = 0;
bool g_descriptor_create_returns_intercept = false;
std::vector<hsa_amd_queue_intercept_handler> g_registered_interceptors;
int g_amd_queue_create_calls = 0;
hsa_status_t g_amd_queue_create_status = HSA_STATUS_SUCCESS;
hsa_queue_t *g_last_destroyed_queue = nullptr;
hsa_queue_t *g_priority_queue = nullptr;
hsa_amd_queue_priority_t g_priority = HSA_AMD_QUEUE_PRIORITY_NORMAL;
hsa_queue_t *g_cu_mask_queue = nullptr;
uint32_t g_cu_mask_count = 0;
uint32_t g_cu_mask_first_word = 0;

decltype(hsa_code_object_reader_create_from_memory) *g_inner_create = nullptr;
decltype(hsa_code_object_reader_destroy) *g_inner_destroy = nullptr;
decltype(hsa_executable_load_agent_code_object) *g_inner_load = nullptr;
std::vector<uint8_t> g_replacement_bytes;
std::unordered_map<uint64_t, std::vector<uint8_t>> g_reader_images;
std::unordered_map<uint64_t, std::vector<uint8_t>> g_loaded_images;
std::unordered_map<uint64_t, uintptr_t> g_reader_image_bases;
std::unordered_map<uint64_t, uintptr_t> g_loaded_image_bases;
struct FileImage {
  int file = -1;
  size_t offset = 0;
  size_t size = 0;
  std::string uri;
};
std::unordered_map<uint64_t, FileImage> g_reader_files;
std::unordered_map<uint64_t, FileImage> g_loaded_files;

hsa_status_t HSA_API fake_get_extension_table(uint16_t, uint16_t, uint16_t, void *) {
  return HSA_STATUS_ERROR_INVALID_ARGUMENT;
}

hsa_status_t HSA_API fake_reader_create_from_file(hsa_file_t file,
                                                  hsa_code_object_reader_t *reader) {
  if (reader == nullptr) {
    return HSA_STATUS_ERROR_INVALID_ARGUMENT;
  }
  reader->handle = g_next_reader++;
  struct stat status {};
  if (fstat(file, &status) == 0 && status.st_size > 0) {
    g_reader_files[reader->handle] = {file, 0, static_cast<size_t>(status.st_size), "file:///fake"};
  }
  return HSA_STATUS_SUCCESS;
}

hsa_status_t HSA_API fake_reader_create_from_memory(const void *bytes, size_t size,
                                                    hsa_code_object_reader_t *reader) {
  if (reader == nullptr) {
    return HSA_STATUS_ERROR_INVALID_ARGUMENT;
  }
  reader->handle = g_next_reader++;
  if (bytes != nullptr && size != 0) {
    const auto *first = static_cast<const uint8_t *>(bytes);
    g_reader_images[reader->handle] = {first, first + size};
    g_reader_image_bases[reader->handle] = reinterpret_cast<uintptr_t>(first);
  }
  return HSA_STATUS_SUCCESS;
}

hsa_status_t HSA_API first_tool_reader_create_from_memory(const void *bytes, size_t size,
                                                          hsa_code_object_reader_t *reader) {
  ++g_first_tool_memory_calls;
  return fake_reader_create_from_memory(bytes, size, reader);
}

hsa_status_t HSA_API fake_reader_create_from_file_range(hsa_file_t file, size_t offset, size_t size,
                                                        hsa_code_object_reader_t *reader) {
  if (reader == nullptr) {
    return HSA_STATUS_ERROR_INVALID_ARGUMENT;
  }
  reader->handle = g_next_reader++;
  g_reader_files[reader->handle] = {file, offset, size,
                                    "file:///fake#offset=" + std::to_string(offset) +
                                        "&size=" + std::to_string(size)};
  return HSA_STATUS_SUCCESS;
}

hsa_status_t HSA_API fake_get_major_extension_table(uint16_t extension, uint16_t version_major,
                                                    size_t table_length, void *table) {
  if (extension != HSA_EXTENSION_AMD_LOADER || version_major != 1 || table == nullptr ||
      table_length < sizeof(AmdLoaderTablePrefix)) {
    return HSA_STATUS_ERROR_INVALID_ARGUMENT;
  }
  auto *loader = static_cast<AmdLoaderTablePrefix *>(table);
  *loader = {};
  loader->loaded_code_object_get_info = [](hsa_loaded_code_object_t loaded, uint32_t attribute,
                                           void *value) -> hsa_status_t {
    if (value == nullptr) {
      return HSA_STATUS_ERROR_INVALID_ARGUMENT;
    }
    if (attribute == 8) {
      if (!g_delta_available) {
        return HSA_STATUS_ERROR;
      }
      *static_cast<int64_t *>(value) = g_load_delta;
      return HSA_STATUS_SUCCESS;
    }
    if (const auto it = g_loaded_images.find(loaded.handle); it != g_loaded_images.end()) {
      if (attribute == 4) {
        *static_cast<uint32_t *>(value) = 2;
      } else if (attribute == 5) {
        *static_cast<uint64_t *>(value) = g_loaded_image_bases.at(loaded.handle);
      } else if (attribute == 6) {
        *static_cast<uint64_t *>(value) = it->second.size();
      } else {
        return HSA_STATUS_ERROR_INVALID_ARGUMENT;
      }
      return HSA_STATUS_SUCCESS;
    }
    if (const auto it = g_loaded_files.find(loaded.handle); it != g_loaded_files.end()) {
      if (attribute == 4) {
        *static_cast<uint32_t *>(value) = 1;
      } else if (attribute == 7) {
        *static_cast<int *>(value) = it->second.file;
      } else if (attribute == 11) {
        *static_cast<uint32_t *>(value) = it->second.uri.size();
      } else if (attribute == 12) {
        std::memcpy(value, it->second.uri.c_str(), it->second.uri.size() + 1);
      } else {
        return HSA_STATUS_ERROR_INVALID_ARGUMENT;
      }
      return HSA_STATUS_SUCCESS;
    }
    return HSA_STATUS_ERROR_INVALID_ARGUMENT;
  };
  loader->create_from_file_with_offset_size = fake_reader_create_from_file_range;
  return HSA_STATUS_SUCCESS;
}

hsa_status_t HSA_API fake_reader_destroy(hsa_code_object_reader_t reader) {
  g_reader_images.erase(reader.handle);
  g_reader_image_bases.erase(reader.handle);
  g_reader_files.erase(reader.handle);
  return HSA_STATUS_SUCCESS;
}

hsa_status_t HSA_API fake_load(hsa_executable_t executable, hsa_agent_t,
                               hsa_code_object_reader_t reader, const char *,
                               hsa_loaded_code_object_t *loaded) {
  ++g_load_calls;
  if (g_load_status != HSA_STATUS_SUCCESS) {
    return g_load_status;
  }
  if (loaded != nullptr) {
    loaded->handle = static_cast<uint64_t>(g_load_calls);
    if (const auto it = g_reader_images.find(reader.handle); it != g_reader_images.end()) {
      g_loaded_images[loaded->handle] = it->second;
      g_loaded_image_bases[loaded->handle] = g_loaded_image_base_override != 0
                                                 ? g_loaded_image_base_override
                                                 : g_reader_image_bases.at(reader.handle);
    } else if (const auto it = g_reader_files.find(reader.handle); it != g_reader_files.end()) {
      if (g_mapped_image_size != 0) {
        g_loaded_image_bases[loaded->handle] = g_loaded_image_base_override;
        g_loaded_images[loaded->handle].resize(g_mapped_image_size);
      } else {
        g_loaded_files[loaded->handle] = it->second;
      }
    }
  }
  if (g_freeze_during_load != nullptr) {
    g_freeze_during_load_status = g_freeze_during_load(executable, nullptr);
  }
  if (g_pause_after_real_load) {
    std::unique_lock lock(g_load_pause_mutex);
    g_real_load_reached = true;
    g_load_pause_changed.notify_all();
    g_load_pause_changed.wait(lock, [] { return g_release_real_load; });
  }
  return HSA_STATUS_SUCCESS;
}

hsa_status_t HSA_API fake_executable_freeze(hsa_executable_t, const char *) {
  {
    std::lock_guard lock(g_load_pause_mutex);
    g_real_freeze_reached = true;
  }
  g_load_pause_changed.notify_all();
  return HSA_STATUS_SUCCESS;
}

std::function<hsa_status_t(hsa_executable_t)> g_on_executable_destroy;

hsa_status_t HSA_API fake_executable_destroy(hsa_executable_t executable) {
  return g_on_executable_destroy ? g_on_executable_destroy(executable) : HSA_STATUS_SUCCESS;
}

hsa_status_t HSA_API fake_queue_destroy(hsa_queue_t *queue) {
  g_last_destroyed_queue = queue;
  if (g_live_queues > 0) {
    --g_live_queues;
  }
  return HSA_STATUS_SUCCESS;
}

hsa_status_t HSA_API fake_prior_intercept_queue_destroy(hsa_queue_t *queue) {
  return queue == &g_intercept_queue ? rj_waitcheck_test_prior_queue_destroy(queue)
                                     : fake_queue_destroy(queue);
}

hsa_status_t HSA_API fake_queue_intercept_create(hsa_agent_t, uint32_t, hsa_queue_type32_t,
                                                 void (*)(hsa_status_t, hsa_queue_t *, void *),
                                                 void *, uint32_t, uint32_t, hsa_queue_t **queue) {
  ++g_intercept_create_calls;
  if (queue == nullptr) {
    return HSA_STATUS_ERROR_INVALID_ARGUMENT;
  }
  if (g_queue_capacity >= 0 && g_live_queues >= g_queue_capacity) {
    return HSA_STATUS_ERROR_OUT_OF_RESOURCES;
  }
  ++g_live_queues;
  *queue = &g_intercept_queue;
  return HSA_STATUS_SUCCESS;
}

hsa_status_t HSA_API fake_plain_queue_create(hsa_agent_t, uint32_t, hsa_queue_type32_t,
                                             void (*)(hsa_status_t, hsa_queue_t *, void *), void *,
                                             uint32_t, uint32_t, hsa_queue_t **queue) {
  if (queue == nullptr) {
    return HSA_STATUS_ERROR_INVALID_ARGUMENT;
  }
  ++g_live_queues;
  *queue = &g_descriptor_queue;
  return HSA_STATUS_SUCCESS;
}

hsa_status_t HSA_API fake_queue_intercept_register(hsa_queue_t *queue,
                                                   hsa_amd_queue_intercept_handler handler,
                                                   void *data) {
  if (queue != &g_intercept_queue) {
    return HSA_STATUS_ERROR_INVALID_QUEUE;
  }
  g_registered_interceptors.push_back(handler);
  g_intercept_handler = handler;
  g_intercept_data = data;
  return HSA_STATUS_SUCCESS;
}

hsa_status_t HSA_API fake_amd_queue_create(hsa_agent_t, hsa_amd_queue_create_desc_t *descs,
                                           uint32_t num_descs) {
  ++g_amd_queue_create_calls;
  if (descs == nullptr) {
    return HSA_STATUS_ERROR_INVALID_ARGUMENT;
  }
  if (g_amd_queue_create_status != HSA_STATUS_SUCCESS) {
    return g_amd_queue_create_status;
  }
  for (uint32_t index = 0; index < num_descs; ++index) {
    if (descs[index].engine_type == HSA_AMD_QUEUE_ENGINE_COMPUTE) {
      if (g_queue_capacity >= 0 && g_live_queues >= g_queue_capacity) {
        return HSA_STATUS_ERROR_OUT_OF_RESOURCES;
      }
      ++g_live_queues;
      descs[index].queue =
          g_descriptor_create_returns_intercept ? &g_intercept_queue : &g_descriptor_queue;
    }
  }
  return HSA_STATUS_SUCCESS;
}

hsa_status_t HSA_API fake_queue_set_priority(hsa_queue_t *queue,
                                             hsa_amd_queue_priority_t priority) {
  g_priority_queue = queue;
  g_priority = priority;
  return HSA_STATUS_SUCCESS;
}

hsa_status_t HSA_API fake_queue_cu_set_mask(const hsa_queue_t *queue, uint32_t count,
                                            const uint32_t *mask) {
  g_cu_mask_queue = const_cast<hsa_queue_t *>(queue);
  g_cu_mask_count = count;
  g_cu_mask_first_word = mask == nullptr ? 0u : mask[0];
  return HSA_STATUS_SUCCESS;
}

void fake_packet_writer(const void *packets, uint64_t packet_count) {
  g_writer_calls += static_cast<int>(packet_count);
  if (packets != nullptr && packet_count != 0) {
    g_written_kernel_object =
        static_cast<const hsa_kernel_dispatch_packet_t *>(packets)->kernel_object;
  }
}

void chain_packet_writer(const void *packets, uint64_t packet_count) {
  if (g_interceptor_chain_index == 0) {
    fake_packet_writer(packets, packet_count);
    return;
  }
  --g_interceptor_chain_index;
  const auto callback = g_registered_interceptors[g_interceptor_chain_index];
  callback(packets, packet_count, 0, nullptr, chain_packet_writer);
  ++g_interceptor_chain_index;
}

void preceding_queue_intercept(const void *packets, uint64_t packet_count, uint64_t, void *,
                               hsa_amd_queue_intercept_packet_writer writer) {
  g_preceding_packet_calls += static_cast<int>(packet_count);
  if (g_preceding_replacement_kernel != 0 && packet_count == 1) {
    auto replacement = *static_cast<const hsa_kernel_dispatch_packet_t *>(packets);
    replacement.kernel_object = g_preceding_replacement_kernel;
    writer(&replacement, 1);
    return;
  }
  writer(packets, packet_count);
}

void fail_if_packet_written(const void *, uint64_t) { std::_Exit(77); }

hsa_status_t HSA_API first_tool_load(hsa_executable_t executable, hsa_agent_t agent,
                                     hsa_code_object_reader_t reader, const char *options,
                                     hsa_loaded_code_object_t *loaded) {
  ++g_first_tool_load_calls;
  return fake_load(executable, agent, reader, options, loaded);
}

hsa_status_t HSA_API outer_create(const void *bytes, size_t size,
                                  hsa_code_object_reader_t *reader) {
  return g_inner_create(bytes, size, reader);
}

hsa_status_t HSA_API outer_load(hsa_executable_t executable, hsa_agent_t agent,
                                hsa_code_object_reader_t, const char *options,
                                hsa_loaded_code_object_t *loaded) {
  hsa_code_object_reader_t replacement{};
  hsa_status_t status =
      g_inner_create(g_replacement_bytes.data(), g_replacement_bytes.size(), &replacement);
  if (status != HSA_STATUS_SUCCESS) {
    return status;
  }
  status = g_inner_load(executable, agent, replacement, options, loaded);
  (void)g_inner_destroy(replacement);
  return status;
}

CoreApiTable make_core_table() {
  CoreApiTable core{};
  core.version.major_id = 1;
  core.version.minor_id = sizeof(CoreApiTable);
  core.hsa_system_get_extension_table_fn = fake_get_extension_table;
  core.hsa_system_get_major_extension_table_fn = fake_get_major_extension_table;
  core.hsa_queue_create_fn = fake_queue_intercept_create;
  core.hsa_queue_destroy_fn = fake_queue_destroy;
  core.hsa_executable_destroy_fn = fake_executable_destroy;
  core.hsa_executable_freeze_fn = fake_executable_freeze;
  core.hsa_code_object_reader_create_from_file_fn = fake_reader_create_from_file;
  core.hsa_code_object_reader_create_from_memory_fn = fake_reader_create_from_memory;
  core.hsa_code_object_reader_destroy_fn = fake_reader_destroy;
  core.hsa_executable_load_agent_code_object_fn = fake_load;
  return core;
}

AmdExtTable make_amd_ext_table() {
  AmdExtTable table{};
  table.version.major_id = 1;
  table.version.minor_id = sizeof(AmdExtTable);
  table.hsa_amd_queue_intercept_create_fn = fake_queue_intercept_create;
  table.hsa_amd_queue_intercept_register_fn = fake_queue_intercept_register;
  table.hsa_amd_queue_set_priority_fn = fake_queue_set_priority;
  table.hsa_amd_queue_cu_set_mask_fn = fake_queue_cu_set_mask;
  table.hsa_amd_queue_create_fn = fake_amd_queue_create;
  return table;
}

HsaApiTable make_api_table(CoreApiTable *core, AmdExtTable *amd_ext = nullptr) {
  HsaApiTable table{};
  table.version.major_id = 1;
  table.version.minor_id = sizeof(HsaApiTable);
  table.core_ = core;
  table.amd_ext_ = amd_ext;
  return table;
}

struct CapturedCall {
  hsa_status_t status = HSA_STATUS_ERROR;
  std::string stderr_text;
};

CapturedCall capture_stderr(const std::function<hsa_status_t()> &call) {
  std::array<int, 2> pipe_fds{-1, -1};
  if (pipe(pipe_fds.data()) != 0) {
    return {};
  }
  std::fflush(stderr);
  const int saved_stderr = dup(STDERR_FILENO);
  if (saved_stderr < 0) {
    return {};
  }
  if (dup2(pipe_fds[1], STDERR_FILENO) < 0) {
    return {};
  }
  close(pipe_fds[1]);

  CapturedCall captured;
  captured.status = call();

  std::fflush(stderr);
  (void)dup2(saved_stderr, STDERR_FILENO);
  close(saved_stderr);
  std::array<char, 4096> buffer{};
  for (;;) {
    const ssize_t read_size = read(pipe_fds[0], buffer.data(), buffer.size());
    if (read_size <= 0) {
      break;
    }
    captured.stderr_text.append(buffer.data(), static_cast<size_t>(read_size));
  }
  close(pipe_fds[0]);
  return captured;
}

bool contains(std::string_view text, std::string_view needle) {
  return text.find(needle) != std::string_view::npos;
}

uint64_t kernel_descriptor_vaddr(const std::vector<uint8_t> &image, std::string_view symbol_name) {
  if (image.size() < sizeof(rocjitsu::Elf64_Ehdr)) {
    return 0;
  }
  rocjitsu::Elf64_Ehdr ehdr{};
  std::memcpy(&ehdr, image.data(), sizeof(ehdr));
  if (ehdr.e_shoff > image.size() ||
      static_cast<uint64_t>(ehdr.e_shnum) * sizeof(rocjitsu::Elf64_Shdr) >
          image.size() - ehdr.e_shoff) {
    return 0;
  }
  const auto *shdrs = reinterpret_cast<const rocjitsu::Elf64_Shdr *>(image.data() + ehdr.e_shoff);
  for (uint16_t i = 0; i < ehdr.e_shnum; ++i) {
    const auto &symtab = shdrs[i];
    if (symtab.sh_type != rocjitsu::SHT_SYMTAB ||
        symtab.sh_entsize != sizeof(rocjitsu::Elf64_Sym) || symtab.sh_link >= ehdr.e_shnum) {
      continue;
    }
    const auto &strtab = shdrs[symtab.sh_link];
    const auto *symbols =
        reinterpret_cast<const rocjitsu::Elf64_Sym *>(image.data() + symtab.sh_offset);
    const char *names = reinterpret_cast<const char *>(image.data() + strtab.sh_offset);
    for (size_t j = 0; j < symtab.sh_size / sizeof(rocjitsu::Elf64_Sym); ++j) {
      if (symbols[j].st_name < strtab.sh_size &&
          std::string_view(names + symbols[j].st_name) == symbol_name) {
        return symbols[j].st_value;
      }
    }
  }
  return 0;
}

struct TempFile {
  std::string path;
  int fd = -1;

  TempFile() = default;
  TempFile(const TempFile &) = delete;
  TempFile &operator=(const TempFile &) = delete;
  TempFile(TempFile &&other) noexcept : path(std::move(other.path)), fd(other.fd) { other.fd = -1; }
  ~TempFile() {
    if (fd >= 0) {
      close(fd);
    }
    if (!path.empty()) {
      unlink(path.c_str());
    }
  }
};

TempFile write_temp_bytes(const std::vector<uint8_t> &bytes) {
  std::array<char, 64> name{};
  std::snprintf(name.data(), name.size(), "/tmp/waitcheck_hooks_%ld_XXXXXX",
                static_cast<long>(getpid()));
  TempFile file;
  file.fd = mkstemp(name.data());
  if (file.fd < 0) {
    return file;
  }
  file.path = name.data();
  size_t written = 0;
  while (written < bytes.size()) {
    const ssize_t write_size = write(file.fd, bytes.data() + written, bytes.size() - written);
    if (write_size <= 0) {
      break;
    }
    written += static_cast<size_t>(write_size);
  }
  return file;
}

class WaitcheckHooksTest : public ::testing::Test {
protected:
  void SetUp() override {
    g_next_reader = 1;
    g_load_delta = 0x100000;
    g_delta_available = true;
    g_load_calls = 0;
    g_load_status = HSA_STATUS_SUCCESS;
    g_freeze_during_load_status = HSA_STATUS_ERROR;
    g_freeze_during_load = nullptr;
    g_pause_after_real_load = false;
    g_real_load_reached = false;
    g_release_real_load = false;
    g_real_freeze_reached = false;
    g_first_tool_memory_calls = 0;
    g_first_tool_load_calls = 0;
    g_writer_calls = 0;
    g_preceding_packet_calls = 0;
    g_intercept_create_calls = 0;
    g_preceding_replacement_kernel = 0;
    g_written_kernel_object = 0;
    g_interceptor_chain_index = 0;
    g_intercept_handler = nullptr;
    g_intercept_data = nullptr;
    g_queue_capacity = -1;
    g_live_queues = 0;
    g_loaded_image_base_override = 0;
    g_mapped_image_size = 0;
    g_descriptor_create_returns_intercept = false;
    g_registered_interceptors.clear();
    g_amd_queue_create_calls = 0;
    g_amd_queue_create_status = HSA_STATUS_SUCCESS;
    g_last_destroyed_queue = nullptr;
    g_priority_queue = nullptr;
    g_priority = HSA_AMD_QUEUE_PRIORITY_NORMAL;
    g_cu_mask_queue = nullptr;
    g_cu_mask_count = 0;
    g_cu_mask_first_word = 0;
    g_reader_images.clear();
    g_loaded_images.clear();
    g_reader_image_bases.clear();
    g_loaded_image_bases.clear();
    g_reader_files.clear();
    g_loaded_files.clear();
    setenv("ROCJITSU_WAITCHECK", "1", 1);
    setenv("ROCJITSU_WAITCHECK_FAIL", "1", 1);
    setenv("ROCJITSU_WAITCHECK_MODE", "eager", 1);
    unsetenv("ROCJITSU_WAITCHECK_SUMMARY");
    core_ = make_core_table();
    table_ = make_api_table(&core_);
    ASSERT_TRUE(OnLoad(&table_, 1, 0, nullptr));
    loaded_ = true;
  }

  void TearDown() override {
    if (loaded_) {
      OnUnload();
    }
    g_freeze_during_load = nullptr;
    g_on_executable_destroy = {};
    unsetenv("ROCJITSU_WAITCHECK");
    unsetenv("ROCJITSU_WAITCHECK_FAIL");
    unsetenv("ROCJITSU_WAITCHECK_MODE");
    unsetenv("ROCJITSU_WAITCHECK_SUMMARY");
  }

  bool install_dispatch() {
    OnUnload();
    setenv("ROCJITSU_WAITCHECK_MODE", "dispatch", 1);
    core_ = make_core_table();
    amd_ext_ = make_amd_ext_table();
    table_ = make_api_table(&core_, &amd_ext_);
    loaded_ = OnLoad(&table_, 1, 0, nullptr);
    return loaded_;
  }

  CapturedCall load_memory(const std::vector<uint8_t> &bytes, hsa_agent_t agent = {}) {
    hsa_code_object_reader_t reader{};
    EXPECT_EQ(
        core_.hsa_code_object_reader_create_from_memory_fn(bytes.data(), bytes.size(), &reader),
        HSA_STATUS_SUCCESS);
    CapturedCall captured = capture_stderr([&] {
      return core_.hsa_executable_load_agent_code_object_fn({}, agent, reader, nullptr, nullptr);
    });
    EXPECT_EQ(core_.hsa_code_object_reader_destroy_fn(reader), HSA_STATUS_SUCCESS);
    return captured;
  }

  CoreApiTable core_{};
  AmdExtTable amd_ext_{};
  HsaApiTable table_{};
  bool loaded_ = false;
};

TEST_F(WaitcheckHooksTest, RejectsMissingWaitAtLoadRatherThanReaderCreation) {
  const auto bytes = rocjitsu::waitcheck_test::make_gfx1200_missing_wait_code_object();
  hsa_code_object_reader_t reader{};
  EXPECT_EQ(core_.hsa_code_object_reader_create_from_memory_fn(bytes.data(), bytes.size(), &reader),
            HSA_STATUS_SUCCESS);

  CapturedCall captured = capture_stderr([&] {
    return core_.hsa_executable_load_agent_code_object_fn({}, {}, reader, nullptr, nullptr);
  });
  EXPECT_EQ(captured.status, HSA_STATUS_ERROR_INVALID_CODE_OBJECT);
  EXPECT_EQ(g_load_calls, 0);
  EXPECT_TRUE(contains(captured.stderr_text, "1 waitcnt hazard")) << captured.stderr_text;
  EXPECT_TRUE(contains(captured.stderr_text, "in gfx1200 code object")) << captured.stderr_text;
  EXPECT_TRUE(contains(captured.stderr_text, "missing s_wait_loadcnt 0")) << captured.stderr_text;
  EXPECT_EQ(core_.hsa_code_object_reader_destroy_fn(reader), HSA_STATUS_SUCCESS);
}

TEST_F(WaitcheckHooksTest, ReportOnlyModeShowsHazardAndIncompleteControlFlow) {
  setenv("ROCJITSU_WAITCHECK_FAIL", "0", 1);
  const CapturedCall captured =
      load_memory(rocjitsu::waitcheck_test::make_gfx1200_incomplete_missing_wait_code_object());
  EXPECT_EQ(captured.status, HSA_STATUS_SUCCESS);
  EXPECT_EQ(g_load_calls, 1);
  EXPECT_TRUE(contains(captured.stderr_text, "1 waitcnt hazard(s) in gfx1200 code object"))
      << captured.stderr_text;
  EXPECT_TRUE(contains(captured.stderr_text, "missing s_wait_loadcnt 0")) << captured.stderr_text;
  EXPECT_TRUE(contains(captured.stderr_text, "analysis failed for gfx1200 code object"))
      << captured.stderr_text;
  EXPECT_TRUE(contains(captured.stderr_text, "incomplete control flow")) << captured.stderr_text;
}

TEST_F(WaitcheckHooksTest, CleanMemoryReaderChainsToRuntime) {
  const CapturedCall captured =
      load_memory(rocjitsu::waitcheck_test::make_gfx1200_correct_wait_code_object());
  EXPECT_EQ(captured.status, HSA_STATUS_SUCCESS);
  EXPECT_EQ(g_load_calls, 1);
  EXPECT_FALSE(contains(captured.stderr_text, "rocjitsu-waitcheck:")) << captured.stderr_text;
}

TEST_F(WaitcheckHooksTest, ReportOnlyModeChainsHazardToRuntimeOncePerReader) {
  setenv("ROCJITSU_WAITCHECK_FAIL", "0", 1);
  const auto bytes = rocjitsu::waitcheck_test::make_gfx1200_missing_wait_code_object();
  hsa_code_object_reader_t reader{};
  ASSERT_EQ(core_.hsa_code_object_reader_create_from_memory_fn(bytes.data(), bytes.size(), &reader),
            HSA_STATUS_SUCCESS);
  const CapturedCall first = capture_stderr([&] {
    return core_.hsa_executable_load_agent_code_object_fn({}, {}, reader, nullptr, nullptr);
  });
  const CapturedCall second = capture_stderr([&] {
    return core_.hsa_executable_load_agent_code_object_fn({}, {}, reader, nullptr, nullptr);
  });
  EXPECT_EQ(first.status, HSA_STATUS_SUCCESS);
  EXPECT_EQ(second.status, HSA_STATUS_SUCCESS);
  EXPECT_TRUE(contains(first.stderr_text, "1 waitcnt hazard"));
  EXPECT_TRUE(second.stderr_text.empty()) << second.stderr_text;
  EXPECT_EQ(g_load_calls, 2);
  EXPECT_EQ(core_.hsa_code_object_reader_destroy_fn(reader), HSA_STATUS_SUCCESS);
}

TEST_F(WaitcheckHooksTest, StorageCapReportsExactTotalAndOmittedCount) {
  for (bool clean : {false, true}) {
    const CapturedCall captured =
        load_memory(rocjitsu::waitcheck_test::make_diagnostic_count_code_object(80, clean));
    EXPECT_EQ(captured.status, clean ? HSA_STATUS_SUCCESS : HSA_STATUS_ERROR_INVALID_CODE_OBJECT);
    if (clean) {
      EXPECT_TRUE(captured.stderr_text.empty()) << captured.stderr_text;
    } else {
      EXPECT_TRUE(contains(captured.stderr_text, "rocjitsu-waitcheck: 80 waitcnt hazard(s)"))
          << captured.stderr_text;
      EXPECT_TRUE(contains(captured.stderr_text, "omitted 48 diagnostic(s) after limit"))
          << captured.stderr_text;
    }
  }
}

TEST_F(WaitcheckHooksTest, FileReaderIsCheckedAtLoad) {
  const auto bytes = rocjitsu::waitcheck_test::make_gfx1200_missing_wait_code_object();
  TempFile file = write_temp_bytes(bytes);
  ASSERT_GE(file.fd, 0);
  hsa_code_object_reader_t reader{};
  ASSERT_EQ(core_.hsa_code_object_reader_create_from_file_fn(file.fd, &reader), HSA_STATUS_SUCCESS);
  const CapturedCall captured = capture_stderr([&] {
    return core_.hsa_executable_load_agent_code_object_fn({}, {}, reader, nullptr, nullptr);
  });
  EXPECT_EQ(captured.status, HSA_STATUS_ERROR_INVALID_CODE_OBJECT);
  EXPECT_TRUE(contains(captured.stderr_text, "1 waitcnt hazard")) << captured.stderr_text;
  EXPECT_EQ(core_.hsa_code_object_reader_destroy_fn(reader), HSA_STATUS_SUCCESS);
}

TEST_F(WaitcheckHooksTest, LoaderExtensionFileRangeIsCheckedAtLoad) {
  const auto bytes = rocjitsu::waitcheck_test::make_gfx1200_missing_wait_code_object();
  std::vector<uint8_t> file_bytes = {'p', 'a', 'd'};
  const size_t offset = file_bytes.size();
  file_bytes.insert(file_bytes.end(), bytes.begin(), bytes.end());
  file_bytes.push_back(0);
  TempFile file = write_temp_bytes(file_bytes);
  ASSERT_GE(file.fd, 0);

  AmdLoaderTablePrefix loader{};
  ASSERT_EQ(core_.hsa_system_get_major_extension_table_fn(HSA_EXTENSION_AMD_LOADER, 1,
                                                          sizeof(loader), &loader),
            HSA_STATUS_SUCCESS);
  ASSERT_NE(loader.create_from_file_with_offset_size, nullptr);
  ASSERT_NE(loader.create_from_file_with_offset_size, fake_reader_create_from_file_range);

  hsa_code_object_reader_t reader{};
  ASSERT_EQ(loader.create_from_file_with_offset_size(file.fd, offset, bytes.size(), &reader),
            HSA_STATUS_SUCCESS);
  const CapturedCall captured = capture_stderr([&] {
    return core_.hsa_executable_load_agent_code_object_fn({}, {}, reader, nullptr, nullptr);
  });
  EXPECT_EQ(captured.status, HSA_STATUS_ERROR_INVALID_CODE_OBJECT);
  EXPECT_TRUE(contains(captured.stderr_text, "1 waitcnt hazard")) << captured.stderr_text;
  EXPECT_EQ(core_.hsa_code_object_reader_destroy_fn(reader), HSA_STATUS_SUCCESS);
}

TEST_F(WaitcheckHooksTest, MissingFileSnapshotCannotPublishAnUncheckedStrictReader) {
  const auto bytes = rocjitsu::waitcheck_test::make_gfx1200_missing_wait_code_object();
  TempFile file = write_temp_bytes(bytes);
  ASSERT_GE(file.fd, 0);
  // Force pread to fail without a process-wide resource limit. The fake
  // predecessor accepts this descriptor, so continuing would bypass analysis.
  close(file.fd);
  file.fd = open(file.path.c_str(), O_WRONLY);
  ASSERT_GE(file.fd, 0);

  for (bool dispatch : {false, true}) {
    if (dispatch) {
      ASSERT_TRUE(install_dispatch());
    }
    AmdLoaderTablePrefix loader{};
    ASSERT_EQ(core_.hsa_system_get_major_extension_table_fn(HSA_EXTENSION_AMD_LOADER, 1,
                                                            sizeof(loader), &loader),
              HSA_STATUS_SUCCESS);
    hsa_code_object_reader_t reader{};
    EXPECT_EQ(core_.hsa_code_object_reader_create_from_file_fn(file.fd, &reader),
              HSA_STATUS_ERROR_INVALID_CODE_OBJECT);
    EXPECT_EQ(loader.create_from_file_with_offset_size(file.fd, 0, bytes.size(), &reader),
              HSA_STATUS_ERROR_INVALID_CODE_OBJECT);
    EXPECT_EQ(reader.handle, 0u);
    EXPECT_EQ(g_next_reader, 1u);
  }

  hsa_code_object_reader_t reader{};
  setenv("ROCJITSU_WAITCHECK_FAIL", "0", 1);
  EXPECT_EQ(core_.hsa_code_object_reader_create_from_file_fn(file.fd, &reader), HSA_STATUS_SUCCESS);
  EXPECT_EQ(core_.hsa_code_object_reader_destroy_fn(reader), HSA_STATUS_SUCCESS);
  setenv("ROCJITSU_WAITCHECK_FAIL", "1", 1);
  setenv("ROCJITSU_WAITCHECK", "0", 1);
  EXPECT_EQ(core_.hsa_code_object_reader_create_from_file_fn(file.fd, &reader), HSA_STATUS_SUCCESS);
  EXPECT_EQ(core_.hsa_code_object_reader_destroy_fn(reader), HSA_STATUS_SUCCESS);
}

TEST_F(WaitcheckHooksTest, MappedFileMayOmitOnlyPaddingAfterTheElfImage) {
  auto bytes = rocjitsu::waitcheck_test::make_gfx1200_correct_wait_code_object();
  const size_t elf_size = bytes.size();
  ASSERT_EQ(bytes.back(), 0);
  bytes.resize(elf_size + 4096);
  TempFile file = write_temp_bytes(bytes);
  ASSERT_GE(file.fd, 0);
  void *mapping = mmap(nullptr, elf_size, PROT_READ | PROT_WRITE, MAP_PRIVATE, file.fd, 0);
  ASSERT_NE(mapping, MAP_FAILED);
  g_loaded_image_base_override = reinterpret_cast<uintptr_t>(mapping);

  for (bool dispatch : {false, true}) {
    if (dispatch) {
      ASSERT_TRUE(install_dispatch());
    }
    hsa_code_object_reader_t reader{};
    ASSERT_EQ(core_.hsa_code_object_reader_create_from_file_fn(file.fd, &reader),
              HSA_STATUS_SUCCESS);
    const auto load = [&] {
      return core_.hsa_executable_load_agent_code_object_fn({}, {}, reader, nullptr, nullptr);
    };
    g_mapped_image_size = elf_size;
    setenv("ROCJITSU_WAITCHECK_FAIL", "1", 1);
    EXPECT_EQ(load(), HSA_STATUS_SUCCESS);

    // All remaining bytes are zero, but the first is part of a table.
    setenv("ROCJITSU_WAITCHECK_FAIL", "0", 1);
    --g_mapped_image_size;
    EXPECT_TRUE(contains(capture_stderr(load).stderr_text, "differs from reader"));

    // A private change inside the ELF must still be detected.
    ++g_mapped_image_size;
    static_cast<uint8_t *>(mapping)[0] ^= 1;
    EXPECT_TRUE(contains(capture_stderr(load).stderr_text, "differs from reader"));
    static_cast<uint8_t *>(mapping)[0] ^= 1;
    EXPECT_EQ(core_.hsa_code_object_reader_destroy_fn(reader), HSA_STATUS_SUCCESS);
  }
  EXPECT_EQ(munmap(mapping, elf_size), 0);
}

TEST_F(WaitcheckHooksTest, LoaderFileRangeMatchesSelectedImageAtItsOffset) {
  const auto bytes = rocjitsu::waitcheck_test::make_gfx1200_correct_wait_code_object();
  std::vector<uint8_t> file_bytes = {'p', 'a', 'd'};
  const size_t offset = file_bytes.size();
  file_bytes.insert(file_bytes.end(), bytes.begin(), bytes.end());
  file_bytes.push_back(0);
  TempFile file = write_temp_bytes(file_bytes);
  ASSERT_GE(file.fd, 0);

  AmdLoaderTablePrefix loader{};
  ASSERT_EQ(core_.hsa_system_get_major_extension_table_fn(HSA_EXTENSION_AMD_LOADER, 1,
                                                          sizeof(loader), &loader),
            HSA_STATUS_SUCCESS);
  ASSERT_NE(loader.create_from_file_with_offset_size, nullptr);
  hsa_code_object_reader_t reader{};
  ASSERT_EQ(loader.create_from_file_with_offset_size(file.fd, offset, bytes.size(), &reader),
            HSA_STATUS_SUCCESS);
  const CapturedCall matching = capture_stderr([&] {
    return core_.hsa_executable_load_agent_code_object_fn({}, {}, reader, nullptr, nullptr);
  });
  EXPECT_EQ(matching.status, HSA_STATUS_SUCCESS);
  EXPECT_FALSE(contains(matching.stderr_text, "check unavailable")) << matching.stderr_text;

  // A changed range at the same file descriptor must not inherit the reader check.
  ASSERT_TRUE(g_reader_files.contains(reader.handle));
  g_reader_files[reader.handle].offset = offset + 1;
  g_reader_files[reader.handle].uri =
      "file:///fake#offset=" + std::to_string(offset + 1) + "&size=" + std::to_string(bytes.size());
  setenv("ROCJITSU_WAITCHECK_FAIL", "0", 1);
  const CapturedCall changed = capture_stderr([&] {
    return core_.hsa_executable_load_agent_code_object_fn({}, {}, reader, nullptr, nullptr);
  });
  EXPECT_EQ(changed.status, HSA_STATUS_SUCCESS);
  EXPECT_TRUE(contains(changed.stderr_text, "differs from reader; check unavailable"))
      << changed.stderr_text;
  EXPECT_EQ(core_.hsa_code_object_reader_destroy_fn(reader), HSA_STATUS_SUCCESS);
}

TEST_F(WaitcheckHooksTest, DoesNotReadAnUnownedLoadedMemoryBase) {
  setenv("ROCJITSU_WAITCHECK_FAIL", "0", 1);
  // The loader may report a temporary substitution buffer after it has been
  // released. A same-sized image at an unreadable address must be reported as
  // unavailable without dereferencing that address.
  g_loaded_image_base_override = 1;
  const CapturedCall captured =
      load_memory(rocjitsu::waitcheck_test::make_gfx1200_correct_wait_code_object());
  EXPECT_EQ(captured.status, HSA_STATUS_SUCCESS);
  EXPECT_TRUE(contains(captured.stderr_text, "loaded code object image is unavailable"))
      << captured.stderr_text;
}

TEST_F(WaitcheckHooksTest, DisabledHookPassesHazardThroughWithoutDiagnostics) {
  setenv("ROCJITSU_WAITCHECK", "0", 1);
  const CapturedCall captured =
      load_memory(rocjitsu::waitcheck_test::make_gfx1200_missing_wait_code_object());
  EXPECT_EQ(captured.status, HSA_STATUS_SUCCESS);
  EXPECT_EQ(g_load_calls, 1);
  EXPECT_TRUE(captured.stderr_text.empty()) << captured.stderr_text;
}

TEST_F(WaitcheckHooksTest, SavesChainsAndRestoresPreviouslyInstalledWrappers) {
  OnUnload();
  loaded_ = false;
  core_ = make_core_table();
  core_.hsa_code_object_reader_create_from_memory_fn = first_tool_reader_create_from_memory;
  core_.hsa_executable_load_agent_code_object_fn = first_tool_load;
  table_ = make_api_table(&core_);
  ASSERT_TRUE(OnLoad(&table_, 1, 0, nullptr));
  loaded_ = true;

  const CapturedCall captured =
      load_memory(rocjitsu::waitcheck_test::make_gfx1200_correct_wait_code_object());
  EXPECT_EQ(captured.status, HSA_STATUS_SUCCESS);
  EXPECT_EQ(g_first_tool_memory_calls, 1);
  EXPECT_EQ(g_first_tool_load_calls, 1);

  OnUnload();
  loaded_ = false;
  EXPECT_EQ(core_.hsa_code_object_reader_create_from_memory_fn,
            first_tool_reader_create_from_memory);
  EXPECT_EQ(core_.hsa_executable_load_agent_code_object_fn, first_tool_load);
}

TEST_F(WaitcheckHooksTest, InnerWaitcheckAnalyzesOuterToolsFinalReplacement) {
  g_inner_create = core_.hsa_code_object_reader_create_from_memory_fn;
  g_inner_destroy = core_.hsa_code_object_reader_destroy_fn;
  g_inner_load = core_.hsa_executable_load_agent_code_object_fn;
  core_.hsa_code_object_reader_create_from_memory_fn = outer_create;
  core_.hsa_executable_load_agent_code_object_fn = outer_load;

  g_replacement_bytes = rocjitsu::waitcheck_test::make_gfx1200_correct_wait_code_object();
  CapturedCall captured =
      load_memory(rocjitsu::waitcheck_test::make_gfx1200_missing_wait_code_object());
  EXPECT_EQ(captured.status, HSA_STATUS_SUCCESS);
  EXPECT_FALSE(contains(captured.stderr_text, "waitcnt hazard")) << captured.stderr_text;

  g_replacement_bytes = rocjitsu::waitcheck_test::make_gfx1200_missing_wait_code_object();
  captured = load_memory(rocjitsu::waitcheck_test::make_gfx1200_correct_wait_code_object());
  EXPECT_EQ(captured.status, HSA_STATUS_ERROR_INVALID_CODE_OBJECT);
  EXPECT_TRUE(contains(captured.stderr_text, "1 waitcnt hazard")) << captured.stderr_text;

  core_.hsa_code_object_reader_create_from_memory_fn = g_inner_create;
  core_.hsa_executable_load_agent_code_object_fn = g_inner_load;
}

TEST_F(WaitcheckHooksTest, EagerModeRejectsDownstreamImageSubstitution) {
  OnUnload();
  loaded_ = false;
  g_inner_create = fake_reader_create_from_memory;
  g_inner_destroy = fake_reader_destroy;
  g_inner_load = fake_load;
  core_ = make_core_table();
  core_.hsa_executable_load_agent_code_object_fn = outer_load;
  table_ = make_api_table(&core_);
  ASSERT_TRUE(OnLoad(&table_, 1, 0, nullptr));
  loaded_ = true;

  g_replacement_bytes = rocjitsu::waitcheck_test::make_gfx1200_missing_wait_code_object();
  const auto clean = rocjitsu::waitcheck_test::make_gfx1200_correct_wait_code_object();
  hsa_code_object_reader_t reader{};
  ASSERT_EQ(core_.hsa_code_object_reader_create_from_memory_fn(clean.data(), clean.size(), &reader),
            HSA_STATUS_SUCCESS);
  EXPECT_EXIT(
      {
        hsa_loaded_code_object_t loaded{};
        (void)core_.hsa_executable_load_agent_code_object_fn({}, {}, reader, nullptr, &loaded);
        (void)core_.hsa_executable_freeze_fn({}, nullptr);
        std::_Exit(77);
      },
      ::testing::KilledBySignal(SIGABRT), "loaded code object image differs from reader; aborting");
  EXPECT_EQ(core_.hsa_code_object_reader_destroy_fn(reader), HSA_STATUS_SUCCESS);
  EXPECT_EQ(g_load_calls, 0);

  g_replacement_bytes = rocjitsu::waitcheck_test::make_gfx1200_correct_wait_code_object();
  const CapturedCall hazardous_caller =
      load_memory(rocjitsu::waitcheck_test::make_gfx1200_missing_wait_code_object());
  EXPECT_EQ(hazardous_caller.status, HSA_STATUS_ERROR_INVALID_CODE_OBJECT);
  EXPECT_TRUE(contains(hazardous_caller.stderr_text, "waitcnt hazard"))
      << hazardous_caller.stderr_text;
  // The caller image is rejected before the downstream loader can substitute it.
  EXPECT_EQ(g_load_calls, 0);
}

TEST_F(WaitcheckHooksTest, DispatchModeDoesNotMapDownstreamReplacement) {
  OnUnload();
  loaded_ = false;
  setenv("ROCJITSU_WAITCHECK_MODE", "dispatch", 1);
  g_inner_create = fake_reader_create_from_memory;
  g_inner_destroy = fake_reader_destroy;
  g_inner_load = fake_load;
  core_ = make_core_table();
  core_.hsa_executable_load_agent_code_object_fn = outer_load;
  amd_ext_ = make_amd_ext_table();
  table_ = make_api_table(&core_, &amd_ext_);
  ASSERT_TRUE(OnLoad(&table_, 1, 0, nullptr));
  loaded_ = true;

  g_replacement_bytes = rocjitsu::waitcheck_test::make_gfx1200_missing_wait_code_object();
  const auto clean = rocjitsu::waitcheck_test::make_gfx1200_correct_wait_code_object();
  hsa_code_object_reader_t reader{};
  ASSERT_EQ(core_.hsa_code_object_reader_create_from_memory_fn(clean.data(), clean.size(), &reader),
            HSA_STATUS_SUCCESS);
  EXPECT_EXIT(
      {
        hsa_loaded_code_object_t loaded{};
        (void)core_.hsa_executable_load_agent_code_object_fn({}, {}, reader, nullptr, &loaded);
        (void)core_.hsa_executable_freeze_fn({}, nullptr);
        hsa_queue_t *queue = nullptr;
        (void)core_.hsa_queue_create_fn({}, 64, HSA_QUEUE_TYPE_MULTI, nullptr, nullptr, 0, 0,
                                        &queue);
        hsa_kernel_dispatch_packet_t packet{};
        packet.header = HSA_PACKET_TYPE_KERNEL_DISPATCH << HSA_PACKET_HEADER_TYPE;
        packet.kernel_object =
            kernel_descriptor_vaddr(clean, "waitcheck.kd") + static_cast<uint64_t>(g_load_delta);
        if (g_intercept_handler != nullptr) {
          g_intercept_handler(&packet, 1, 0, g_intercept_data, fake_packet_writer);
        }
        std::_Exit(77);
      },
      ::testing::KilledBySignal(SIGABRT), "loaded code object image differs from reader; aborting");
  EXPECT_EQ(core_.hsa_code_object_reader_destroy_fn(reader), HSA_STATUS_SUCCESS);
  EXPECT_EQ(g_load_calls, 0);

  setenv("ROCJITSU_WAITCHECK_FAIL", "0", 1);
  const CapturedCall report_only =
      load_memory(rocjitsu::waitcheck_test::make_gfx1200_correct_wait_code_object());
  EXPECT_EQ(report_only.status, HSA_STATUS_SUCCESS);
  EXPECT_TRUE(contains(report_only.stderr_text, "differs from reader; check unavailable"))
      << report_only.stderr_text;
  EXPECT_FALSE(contains(report_only.stderr_text, "waitcnt hazard")) << report_only.stderr_text;
  EXPECT_EQ(g_load_calls, 1);

  g_replacement_bytes = rocjitsu::waitcheck_test::make_gfx1200_correct_wait_code_object();
  const auto hazardous_caller = rocjitsu::waitcheck_test::make_gfx1200_missing_wait_code_object();
  const uint64_t descriptor = kernel_descriptor_vaddr(hazardous_caller, "waitcheck.kd");
  ASSERT_NE(descriptor, 0u);
  const CapturedCall opposite = load_memory(hazardous_caller);
  EXPECT_EQ(opposite.status, HSA_STATUS_SUCCESS);
  EXPECT_TRUE(contains(opposite.stderr_text, "differs from reader; check unavailable"))
      << opposite.stderr_text;
  ASSERT_EQ(core_.hsa_executable_freeze_fn({}, nullptr), HSA_STATUS_SUCCESS);
  hsa_queue_t *queue = nullptr;
  ASSERT_EQ(core_.hsa_queue_create_fn({}, 64, HSA_QUEUE_TYPE_MULTI, nullptr, nullptr, 0, 0, &queue),
            HSA_STATUS_SUCCESS);
  ASSERT_NE(g_intercept_handler, nullptr);
  hsa_kernel_dispatch_packet_t packet{};
  packet.header = HSA_PACKET_TYPE_KERNEL_DISPATCH << HSA_PACKET_HEADER_TYPE;
  packet.kernel_object = descriptor + static_cast<uint64_t>(g_load_delta);
  const CapturedCall dispatch = capture_stderr([&] {
    g_intercept_handler(&packet, 1, 0, g_intercept_data, fake_packet_writer);
    return HSA_STATUS_SUCCESS;
  });
  EXPECT_FALSE(contains(dispatch.stderr_text, "waitcnt hazard")) << dispatch.stderr_text;
  EXPECT_EQ(g_writer_calls, 1);
}

TEST_F(WaitcheckHooksTest, DispatchModeVerifiesDescriptorlessSelectedImage) {
  OnUnload();
  loaded_ = false;
  setenv("ROCJITSU_WAITCHECK_MODE", "dispatch", 1);
  const auto descriptorless =
      rocjitsu::waitcheck_test::make_gfx1200_function_only_padded_code_object();

  core_ = make_core_table();
  amd_ext_ = make_amd_ext_table();
  table_ = make_api_table(&core_, &amd_ext_);
  ASSERT_TRUE(OnLoad(&table_, 1, 0, nullptr));
  loaded_ = true;
  const CapturedCall unchanged = load_memory(descriptorless);
  EXPECT_EQ(unchanged.status, HSA_STATUS_SUCCESS);
  EXPECT_FALSE(contains(unchanged.stderr_text, "loaded code object image"))
      << unchanged.stderr_text;
  EXPECT_EQ(g_load_calls, 1);

  OnUnload();
  loaded_ = false;
  g_inner_create = fake_reader_create_from_memory;
  g_inner_destroy = fake_reader_destroy;
  g_inner_load = fake_load;
  core_ = make_core_table();
  core_.hsa_executable_load_agent_code_object_fn = outer_load;
  amd_ext_ = make_amd_ext_table();
  table_ = make_api_table(&core_, &amd_ext_);
  ASSERT_TRUE(OnLoad(&table_, 1, 0, nullptr));
  loaded_ = true;
  g_replacement_bytes = rocjitsu::waitcheck_test::make_gfx1200_missing_wait_code_object();
  hsa_code_object_reader_t reader{};
  ASSERT_EQ(core_.hsa_code_object_reader_create_from_memory_fn(descriptorless.data(),
                                                               descriptorless.size(), &reader),
            HSA_STATUS_SUCCESS);
  EXPECT_EXIT(
      {
        hsa_loaded_code_object_t loaded{};
        (void)core_.hsa_executable_load_agent_code_object_fn({}, {}, reader, nullptr, &loaded);
        (void)core_.hsa_executable_freeze_fn({}, nullptr);
        std::_Exit(77);
      },
      ::testing::KilledBySignal(SIGABRT), "loaded code object image differs from reader; aborting");
  EXPECT_EQ(core_.hsa_code_object_reader_destroy_fn(reader), HSA_STATUS_SUCCESS);
  EXPECT_EQ(g_load_calls, 1);
}

TEST_F(WaitcheckHooksTest, DispatchModeRejectsUnindexedKernelDefinitionsBeforeLoad) {
  ASSERT_TRUE(install_dispatch());
  auto renamed = rocjitsu::waitcheck_test::make_gfx1200_missing_wait_code_object();
  const auto *header = reinterpret_cast<const rocjitsu::Elf64_Ehdr *>(renamed.data());
  const auto *sections =
      reinterpret_cast<const rocjitsu::Elf64_Shdr *>(renamed.data() + header->e_shoff);
  std::memcpy(renamed.data() + sections[header->e_shstrndx].sh_offset + sections[1].sh_name,
              ".code", sizeof(".code"));
  const auto empty_index = load_memory(renamed);
  EXPECT_EQ(empty_index.status, HSA_STATUS_ERROR_INVALID_CODE_OBJECT);
  EXPECT_TRUE(contains(empty_index.stderr_text, "unindexed kernel descriptor: waitcheck.kd"));

  using rocjitsu::waitcheck_test::DescriptorFault;
  for (auto fault : {DescriptorFault::EntryOutsideText, DescriptorFault::Unsized}) {
    const auto image =
        rocjitsu::waitcheck_test::make_gfx1201_unindexed_kernel_code_object(false, fault);
    const auto partial = load_memory(image);
    EXPECT_EQ(partial.status, HSA_STATUS_ERROR_INVALID_CODE_OBJECT);
    EXPECT_TRUE(contains(partial.stderr_text, "unindexed kernel descriptor: unindexed.kd"));
  }
  EXPECT_EQ(g_load_calls, 0);

  setenv("ROCJITSU_WAITCHECK_FAIL", "0", 1);
  const auto image = rocjitsu::waitcheck_test::make_gfx1201_unindexed_kernel_code_object(true);
  const auto report_only = load_memory(image);
  EXPECT_EQ(report_only.status, HSA_STATUS_SUCCESS);
  EXPECT_TRUE(contains(report_only.stderr_text, "unindexed kernel descriptor: unindexed.kd"));
  EXPECT_EQ(g_load_calls, 1);
  ASSERT_EQ(core_.hsa_executable_freeze_fn({}, nullptr), HSA_STATUS_SUCCESS);
  hsa_queue_t *queue = nullptr;
  ASSERT_EQ(core_.hsa_queue_create_fn({}, 64, HSA_QUEUE_TYPE_MULTI, nullptr, nullptr, 0, 0, &queue),
            HSA_STATUS_SUCCESS);
  ASSERT_NE(g_intercept_handler, nullptr);
  hsa_kernel_dispatch_packet_t packet{};
  packet.header = HSA_PACKET_TYPE_KERNEL_DISPATCH << HSA_PACKET_HEADER_TYPE;
  packet.kernel_object =
      kernel_descriptor_vaddr(image, "sibling.kd") + static_cast<uint64_t>(g_load_delta);
  const auto dispatched = capture_stderr([&] {
    g_intercept_handler(&packet, 1, 0, g_intercept_data, fake_packet_writer);
    return HSA_STATUS_SUCCESS;
  });
  EXPECT_TRUE(contains(dispatched.stderr_text, "kernel sibling"));
  EXPECT_EQ(g_writer_calls, 1);
}

TEST_F(WaitcheckHooksTest, DispatchModeChecksOnlySelectedKernelAndCachesIt) {
  OnUnload();
  loaded_ = false;
  setenv("ROCJITSU_WAITCHECK_MODE", "dispatch", 1);
  setenv("ROCJITSU_WAITCHECK_FAIL", "0", 1);

  core_ = make_core_table();
  amd_ext_ = make_amd_ext_table();
  table_ = make_api_table(&core_, &amd_ext_);
  ASSERT_TRUE(OnLoad(&table_, 1, 0, nullptr));
  loaded_ = true;

  std::vector<uint32_t> clean_words;
  rocjitsu::waitcheck_test::append_inst(clean_words, rocjitsu::waitcheck_test::global_load_b32(0));
  rocjitsu::waitcheck_test::append_inst(clean_words, rocjitsu::waitcheck_test::s_wait_loadcnt(0));
  rocjitsu::waitcheck_test::append_inst(clean_words, rocjitsu::waitcheck_test::v_mov_b32(1, 0));
  clean_words.push_back(0xBFB00000U); // s_endpgm
  std::vector<uint32_t> hazardous_words;
  rocjitsu::waitcheck_test::append_inst(hazardous_words,
                                        rocjitsu::waitcheck_test::global_load_b32(0));
  rocjitsu::waitcheck_test::append_inst(hazardous_words, rocjitsu::waitcheck_test::v_mov_b32(1, 0));
  hazardous_words.push_back(0xBFB00000U); // s_endpgm
  const auto bytes = rocjitsu::waitcheck_test::make_gfx_multi_kernel_code_object(
      {{"clean", clean_words}, {"hazardous", hazardous_words}},
      rocjitsu::EF_AMDGPU_MACH_AMDGCN_GFX1200);
  const uint64_t clean_descriptor = kernel_descriptor_vaddr(bytes, "clean.kd");
  const uint64_t hazardous_descriptor = kernel_descriptor_vaddr(bytes, "hazardous.kd");
  ASSERT_NE(clean_descriptor, 0U);
  ASSERT_NE(hazardous_descriptor, 0U);

  hsa_code_object_reader_t reader{};
  ASSERT_EQ(core_.hsa_code_object_reader_create_from_memory_fn(bytes.data(), bytes.size(), &reader),
            HSA_STATUS_SUCCESS);
  constexpr hsa_executable_t executable{77};
  const CapturedCall load = capture_stderr([&] {
    return core_.hsa_executable_load_agent_code_object_fn(executable, {}, reader, nullptr, nullptr);
  });
  EXPECT_EQ(load.status, HSA_STATUS_SUCCESS);
  EXPECT_TRUE(load.stderr_text.empty()) << load.stderr_text;
  ASSERT_EQ(core_.hsa_executable_freeze_fn(executable, nullptr), HSA_STATUS_SUCCESS);

  hsa_queue_t *queue = nullptr;
  ASSERT_EQ(core_.hsa_queue_create_fn({}, 64, HSA_QUEUE_TYPE_MULTI, nullptr, nullptr, 0, 0, &queue),
            HSA_STATUS_SUCCESS);
  ASSERT_EQ(queue, &g_intercept_queue);
  ASSERT_NE(g_intercept_handler, nullptr);

  hsa_kernel_dispatch_packet_t packet{};
  packet.header = static_cast<uint16_t>(HSA_PACKET_TYPE_KERNEL_DISPATCH << HSA_PACKET_HEADER_TYPE);
  packet.kernel_object = clean_descriptor + static_cast<uint64_t>(g_load_delta);
  const CapturedCall clean = capture_stderr([&] {
    g_intercept_handler(&packet, 1, 0, g_intercept_data, fake_packet_writer);
    return HSA_STATUS_SUCCESS;
  });
  packet.kernel_object = hazardous_descriptor + static_cast<uint64_t>(g_load_delta);
  const CapturedCall first_hazard = capture_stderr([&] {
    g_intercept_handler(&packet, 1, 0, g_intercept_data, fake_packet_writer);
    return HSA_STATUS_SUCCESS;
  });
  const CapturedCall cached_hazard = capture_stderr([&] {
    g_intercept_handler(&packet, 1, 0, g_intercept_data, fake_packet_writer);
    return HSA_STATUS_SUCCESS;
  });

  EXPECT_TRUE(clean.stderr_text.empty()) << clean.stderr_text;
  EXPECT_TRUE(contains(first_hazard.stderr_text, "kernel hazardous")) << first_hazard.stderr_text;
  EXPECT_TRUE(contains(first_hazard.stderr_text, "1 waitcnt hazard")) << first_hazard.stderr_text;
  EXPECT_TRUE(cached_hazard.stderr_text.empty()) << cached_hazard.stderr_text;
  setenv("ROCJITSU_WAITCHECK_FAIL", "1", 1);
  for (uint8_t format : {uint8_t{0}, uint8_t{3}, uint8_t{4}}) {
    if (format) {
      packet.header = HSA_PACKET_TYPE_VENDOR_SPECIFIC << HSA_PACKET_HEADER_TYPE;
      packet.setup = format;
    }
    EXPECT_EXIT(g_intercept_handler(&packet, 1, 0, g_intercept_data, fail_if_packet_written),
                ::testing::KilledBySignal(SIGABRT), "refusing to dispatch kernel hazardous");
  }
  EXPECT_EQ(g_writer_calls, 3);
  EXPECT_EQ(core_.hsa_executable_destroy_fn(executable), HSA_STATUS_SUCCESS);
  EXPECT_EQ(core_.hsa_code_object_reader_destroy_fn(reader), HSA_STATUS_SUCCESS);
}

TEST_F(WaitcheckHooksTest, DispatchModeShowsHazardAndIncompleteControlFlow) {
  OnUnload();
  loaded_ = false;
  setenv("ROCJITSU_WAITCHECK_MODE", "dispatch", 1);
  setenv("ROCJITSU_WAITCHECK_FAIL", "0", 1);
  core_ = make_core_table();
  amd_ext_ = make_amd_ext_table();
  table_ = make_api_table(&core_, &amd_ext_);
  ASSERT_TRUE(OnLoad(&table_, 1, 0, nullptr));
  loaded_ = true;

  const auto bytes = rocjitsu::waitcheck_test::make_gfx1200_incomplete_missing_wait_code_object();
  const uint64_t descriptor = kernel_descriptor_vaddr(bytes, "waitcheck.kd");
  ASSERT_NE(descriptor, 0U);
  hsa_code_object_reader_t reader{};
  ASSERT_EQ(core_.hsa_code_object_reader_create_from_memory_fn(bytes.data(), bytes.size(), &reader),
            HSA_STATUS_SUCCESS);
  constexpr hsa_executable_t executable{78};
  ASSERT_EQ(
      core_.hsa_executable_load_agent_code_object_fn(executable, {}, reader, nullptr, nullptr),
      HSA_STATUS_SUCCESS);
  ASSERT_EQ(core_.hsa_executable_freeze_fn(executable, nullptr), HSA_STATUS_SUCCESS);

  hsa_queue_t *queue = nullptr;
  ASSERT_EQ(core_.hsa_queue_create_fn({}, 64, HSA_QUEUE_TYPE_MULTI, nullptr, nullptr, 0, 0, &queue),
            HSA_STATUS_SUCCESS);
  ASSERT_NE(g_intercept_handler, nullptr);
  hsa_kernel_dispatch_packet_t packet{};
  packet.header = static_cast<uint16_t>(HSA_PACKET_TYPE_KERNEL_DISPATCH << HSA_PACKET_HEADER_TYPE);
  packet.kernel_object = descriptor + static_cast<uint64_t>(g_load_delta);
  const CapturedCall captured = capture_stderr([&] {
    g_intercept_handler(&packet, 1, 0, g_intercept_data, fake_packet_writer);
    return HSA_STATUS_SUCCESS;
  });
  EXPECT_EQ(captured.status, HSA_STATUS_SUCCESS);
  EXPECT_TRUE(
      contains(captured.stderr_text, "1 waitcnt hazard(s) in gfx1200 code object kernel waitcheck"))
      << captured.stderr_text;
  EXPECT_TRUE(
      contains(captured.stderr_text, "analysis failed for gfx1200 code object kernel waitcheck"))
      << captured.stderr_text;
  EXPECT_TRUE(contains(captured.stderr_text, "incomplete control flow")) << captured.stderr_text;
  EXPECT_EQ(g_writer_calls, 1);
  EXPECT_EQ(core_.hsa_executable_destroy_fn(executable), HSA_STATUS_SUCCESS);
  EXPECT_EQ(core_.hsa_code_object_reader_destroy_fn(reader), HSA_STATUS_SUCCESS);
}

TEST_F(WaitcheckHooksTest, DispatchModeUsesExactDescriptorRegisterAllocation) {
  OnUnload();
  loaded_ = false;
  setenv("ROCJITSU_WAITCHECK_MODE", "dispatch", 1);
  setenv("ROCJITSU_WAITCHECK_FAIL", "1", 1);
  core_ = make_core_table();
  amd_ext_ = make_amd_ext_table();
  table_ = make_api_table(&core_, &amd_ext_);
  ASSERT_TRUE(OnLoad(&table_, 1, 0, nullptr));
  loaded_ = true;

  std::vector<uint32_t> words;
  rocjitsu::waitcheck_test::append_inst(words, rocjitsu::waitcheck_test::global_load_b32(16));
  rocjitsu::waitcheck_test::append_inst(words, rocjitsu::waitcheck_test::v_mov_b32(1, 16));
  words.push_back(0xBFB00000U); // s_endpgm
  const auto bytes = rocjitsu::waitcheck_test::make_gfx_multi_kernel_code_object(
      {{"shared", words}}, rocjitsu::EF_AMDGPU_MACH_AMDGCN_GFX1201,
      /*wave32=*/false, /*allocation_alias=*/true);
  const uint64_t small_descriptor = kernel_descriptor_vaddr(bytes, "shared.kd");
  const uint64_t large_descriptor = kernel_descriptor_vaddr(bytes, "shared.fixture_allocation.kd");
  ASSERT_NE(small_descriptor, 0u);
  ASSERT_NE(large_descriptor, 0u);

  hsa_code_object_reader_t reader{};
  ASSERT_EQ(core_.hsa_code_object_reader_create_from_memory_fn(bytes.data(), bytes.size(), &reader),
            HSA_STATUS_SUCCESS);
  constexpr hsa_executable_t executable{83};
  ASSERT_EQ(
      core_.hsa_executable_load_agent_code_object_fn(executable, {}, reader, nullptr, nullptr),
      HSA_STATUS_SUCCESS);
  ASSERT_EQ(core_.hsa_executable_freeze_fn(executable, nullptr), HSA_STATUS_SUCCESS);
  hsa_queue_t *queue = nullptr;
  ASSERT_EQ(core_.hsa_queue_create_fn({}, 64, HSA_QUEUE_TYPE_MULTI, nullptr, nullptr, 0, 0, &queue),
            HSA_STATUS_SUCCESS);
  ASSERT_NE(g_intercept_handler, nullptr);

  hsa_kernel_dispatch_packet_t packet{};
  packet.header = HSA_PACKET_TYPE_KERNEL_DISPATCH << HSA_PACKET_HEADER_TYPE;
  packet.kernel_object = small_descriptor + static_cast<uint64_t>(g_load_delta);
  const CapturedCall small = capture_stderr([&] {
    g_intercept_handler(&packet, 1, 0, g_intercept_data, fake_packet_writer);
    return HSA_STATUS_SUCCESS;
  });
  EXPECT_TRUE(small.stderr_text.empty()) << small.stderr_text;
  EXPECT_EQ(g_writer_calls, 1);

  packet.kernel_object = large_descriptor + static_cast<uint64_t>(g_load_delta);
  EXPECT_EXIT(g_intercept_handler(&packet, 1, 0, g_intercept_data, fail_if_packet_written),
              ::testing::KilledBySignal(SIGABRT), "refusing to dispatch kernel shared");
  EXPECT_EQ(core_.hsa_executable_destroy_fn(executable), HSA_STATUS_SUCCESS);
  EXPECT_EQ(core_.hsa_code_object_reader_destroy_fn(reader), HSA_STATUS_SUCCESS);
}

TEST_F(WaitcheckHooksTest, FailedRuntimeLoadLeavesOutputUntouchedAndUntracksPendingEntry) {
  OnUnload();
  loaded_ = false;
  setenv("ROCJITSU_WAITCHECK_MODE", "dispatch", 1);
  core_ = make_core_table();
  amd_ext_ = make_amd_ext_table();
  table_ = make_api_table(&core_, &amd_ext_);
  ASSERT_TRUE(OnLoad(&table_, 1, 0, nullptr));
  loaded_ = true;

  const auto bytes = rocjitsu::waitcheck_test::make_gfx1200_missing_wait_code_object();
  hsa_code_object_reader_t reader{};
  ASSERT_EQ(core_.hsa_code_object_reader_create_from_memory_fn(bytes.data(), bytes.size(), &reader),
            HSA_STATUS_SUCCESS);
  g_load_status = HSA_STATUS_ERROR_FROZEN_EXECUTABLE;
  // The real loader leaves the caller's output unwritten on failure. An
  // uninitialized output also exposes an incorrect hook read under MSan.
  hsa_loaded_code_object_t loaded_code_object;
  EXPECT_EQ(core_.hsa_executable_load_agent_code_object_fn({79}, {}, reader, nullptr,
                                                           &loaded_code_object),
            HSA_STATUS_ERROR_FROZEN_EXECUTABLE);
  EXPECT_EQ(g_load_calls, 1);
  g_load_status = HSA_STATUS_SUCCESS;

  // A failed load must not make a later cooperative queue reject this image.
  hsa_queue_t *queue = nullptr;
  ASSERT_EQ(
      core_.hsa_queue_create_fn({}, 64, HSA_QUEUE_TYPE_COOPERATIVE, nullptr, nullptr, 0, 0, &queue),
      HSA_STATUS_SUCCESS);
  EXPECT_EQ(core_.hsa_queue_destroy_fn(queue), HSA_STATUS_SUCCESS);
  EXPECT_EQ(core_.hsa_code_object_reader_destroy_fn(reader), HSA_STATUS_SUCCESS);
}

TEST_F(WaitcheckHooksTest, FreezeChecksUnmappableDescriptorsEagerly) {
  ASSERT_TRUE(install_dispatch());
  g_delta_available = false;
  ASSERT_EQ(load_memory(rocjitsu::waitcheck_test::make_gfx1200_correct_wait_code_object()).status,
            HSA_STATUS_SUCCESS);
  const auto checked = capture_stderr([&] { return core_.hsa_executable_freeze_fn({}, nullptr); });
  EXPECT_EQ(checked.status, HSA_STATUS_SUCCESS);
  EXPECT_TRUE(contains(checked.stderr_text, "descriptor address unavailable"));
  ASSERT_EQ(core_.hsa_executable_destroy_fn({}), HSA_STATUS_SUCCESS);

  ASSERT_EQ(load_memory(rocjitsu::waitcheck_test::make_gfx1200_missing_wait_code_object()).status,
            HSA_STATUS_SUCCESS);
  EXPECT_EXIT((void)core_.hsa_executable_freeze_fn({}, nullptr), ::testing::KilledBySignal(SIGABRT),
              "eager check failed after freeze");
  g_delta_available = true;
  g_load_delta = INT64_MIN; // The returned delta would underflow every descriptor address.
  EXPECT_EXIT((void)core_.hsa_executable_freeze_fn({}, nullptr), ::testing::KilledBySignal(SIGABRT),
              "eager check failed after freeze");
}

TEST_F(WaitcheckHooksTest, ExecutableDestroyPreservesRecycledHandleAndAddress) {
  ASSERT_TRUE(install_dispatch());
  const auto old = rocjitsu::waitcheck_test::make_gfx1200_correct_wait_code_object();
  const auto replacement = rocjitsu::waitcheck_test::make_gfx1200_missing_wait_code_object();
  const auto old_descriptor = kernel_descriptor_vaddr(old, "waitcheck.kd");
  const auto new_descriptor = kernel_descriptor_vaddr(replacement, "waitcheck.kd");
  ASSERT_NE(old_descriptor, 0u);
  ASSERT_NE(new_descriptor, 0u);
  hsa_queue_t *queue = nullptr;
  ASSERT_EQ(core_.hsa_queue_create_fn({}, 64, HSA_QUEUE_TYPE_MULTI, nullptr, nullptr, 0, 0, &queue),
            HSA_STATUS_SUCCESS);
  ASSERT_NE(g_intercept_handler, nullptr);
  // Reuse just the executable handle, then also the runtime descriptor address.
  for (uint64_t gap : {0x1000u, 0u}) {
    ASSERT_EQ(load_memory(old).status, HSA_STATUS_SUCCESS);
    ASSERT_EQ(core_.hsa_executable_freeze_fn({}, nullptr), HSA_STATUS_SUCCESS);
    const uint64_t address = old_descriptor + static_cast<uint64_t>(g_load_delta) + gap;
    g_on_executable_destroy = [&](hsa_executable_t executable) {
      // A preceding tool is still returning from a successful ROCr destroy.
      // The replacement's load delta is available only when it freezes.
      EXPECT_EQ(load_memory(replacement).status, HSA_STATUS_SUCCESS);
      g_load_delta = static_cast<int64_t>(address - new_descriptor);
      EXPECT_EQ(core_.hsa_executable_freeze_fn(executable, nullptr), HSA_STATUS_SUCCESS);
      return HSA_STATUS_SUCCESS;
    };
    ASSERT_EQ(core_.hsa_executable_destroy_fn({}), HSA_STATUS_SUCCESS);
    g_on_executable_destroy = {};
    hsa_kernel_dispatch_packet_t packet{};
    packet.header = HSA_PACKET_TYPE_KERNEL_DISPATCH << HSA_PACKET_HEADER_TYPE;
    packet.kernel_object = address;
    EXPECT_EXIT(g_intercept_handler(&packet, 1, 0, g_intercept_data, fail_if_packet_written),
                ::testing::KilledBySignal(SIGABRT), "refusing to dispatch kernel waitcheck");

    // A failed destroy must preserve the live executable and its mappings.
    g_on_executable_destroy = [](hsa_executable_t) { return HSA_STATUS_ERROR; };
    EXPECT_EQ(core_.hsa_executable_destroy_fn({}), HSA_STATUS_ERROR);
    g_on_executable_destroy = {};
    EXPECT_EXIT(g_intercept_handler(&packet, 1, 0, g_intercept_data, fail_if_packet_written),
                ::testing::KilledBySignal(SIGABRT), "refusing to dispatch kernel waitcheck");
    EXPECT_EQ(core_.hsa_executable_destroy_fn({}), HSA_STATUS_SUCCESS);
  }
}

TEST_F(WaitcheckHooksTest, FreezeDuringRealLoadActivatesCompletedEntry) {
  OnUnload();
  loaded_ = false;
  setenv("ROCJITSU_WAITCHECK_MODE", "dispatch", 1);
  core_ = make_core_table();
  amd_ext_ = make_amd_ext_table();
  table_ = make_api_table(&core_, &amd_ext_);
  ASSERT_TRUE(OnLoad(&table_, 1, 0, nullptr));
  loaded_ = true;

  const auto bytes = rocjitsu::waitcheck_test::make_gfx1200_missing_wait_code_object();
  const uint64_t descriptor = kernel_descriptor_vaddr(bytes, "waitcheck.kd");
  ASSERT_NE(descriptor, 0u);
  hsa_code_object_reader_t reader{};
  ASSERT_EQ(core_.hsa_code_object_reader_create_from_memory_fn(bytes.data(), bytes.size(), &reader),
            HSA_STATUS_SUCCESS);
  constexpr hsa_executable_t executable{81};
  // This makes freeze finish after the real load writes the handle but before
  // the waitcheck load wrapper publishes the entry as ready.
  g_freeze_during_load = core_.hsa_executable_freeze_fn;
  ASSERT_EQ(
      core_.hsa_executable_load_agent_code_object_fn(executable, {}, reader, nullptr, nullptr),
      HSA_STATUS_SUCCESS);
  g_freeze_during_load = nullptr;
  ASSERT_EQ(g_freeze_during_load_status, HSA_STATUS_SUCCESS);

  hsa_queue_t *queue = nullptr;
  ASSERT_EQ(core_.hsa_queue_create_fn({}, 64, HSA_QUEUE_TYPE_MULTI, nullptr, nullptr, 0, 0, &queue),
            HSA_STATUS_SUCCESS);
  ASSERT_NE(g_intercept_handler, nullptr);
  hsa_kernel_dispatch_packet_t packet{};
  packet.header = HSA_PACKET_TYPE_KERNEL_DISPATCH << HSA_PACKET_HEADER_TYPE;
  packet.kernel_object = descriptor + static_cast<uint64_t>(g_load_delta);
  EXPECT_EXIT(g_intercept_handler(&packet, 1, 0, g_intercept_data, fail_if_packet_written),
              ::testing::KilledBySignal(SIGABRT), "refusing to dispatch kernel waitcheck");
  EXPECT_EQ(core_.hsa_executable_destroy_fn(executable), HSA_STATUS_SUCCESS);
  EXPECT_EQ(core_.hsa_code_object_reader_destroy_fn(reader), HSA_STATUS_SUCCESS);
}

TEST_F(WaitcheckHooksTest, FreezeWaitsForConcurrentLoadWrapperBeforeDispatch) {
  OnUnload();
  loaded_ = false;
  setenv("ROCJITSU_WAITCHECK_MODE", "dispatch", 1);
  core_ = make_core_table();
  amd_ext_ = make_amd_ext_table();
  table_ = make_api_table(&core_, &amd_ext_);
  ASSERT_TRUE(OnLoad(&table_, 1, 0, nullptr));
  loaded_ = true;

  const auto bytes = rocjitsu::waitcheck_test::make_gfx1200_missing_wait_code_object();
  const uint64_t descriptor = kernel_descriptor_vaddr(bytes, "waitcheck.kd");
  ASSERT_NE(descriptor, 0u);
  hsa_code_object_reader_t reader{};
  ASSERT_EQ(core_.hsa_code_object_reader_create_from_memory_fn(bytes.data(), bytes.size(), &reader),
            HSA_STATUS_SUCCESS);
  constexpr hsa_executable_t executable{82};
  hsa_queue_t *queue = nullptr;
  ASSERT_EQ(core_.hsa_queue_create_fn({}, 64, HSA_QUEUE_TYPE_MULTI, nullptr, nullptr, 0, 0, &queue),
            HSA_STATUS_SUCCESS);
  ASSERT_NE(g_intercept_handler, nullptr);
  hsa_kernel_dispatch_packet_t packet{};
  packet.header = HSA_PACKET_TYPE_KERNEL_DISPATCH << HSA_PACKET_HEADER_TYPE;
  packet.kernel_object = descriptor + static_cast<uint64_t>(g_load_delta);
  setenv("ROCJITSU_WAITCHECK_FAIL", "0", 1);
  g_pause_after_real_load = true;
  std::atomic<hsa_status_t> load_status{HSA_STATUS_ERROR};
  std::atomic<hsa_status_t> freeze_status{HSA_STATUS_ERROR};
  std::atomic<bool> freeze_returned{false};
  bool load_reached = false;
  bool freeze_reached = false;
  bool returned_while_load_paused = false;
  const CapturedCall dispatch = capture_stderr([&] {
    std::thread loading([&] {
      load_status.store(
          core_.hsa_executable_load_agent_code_object_fn(executable, {}, reader, nullptr, nullptr));
    });
    {
      std::unique_lock lock(g_load_pause_mutex);
      load_reached = g_load_pause_changed.wait_for(lock, std::chrono::seconds(2),
                                                   [] { return g_real_load_reached; });
    }
    std::thread freezing([&] {
      freeze_status.store(core_.hsa_executable_freeze_fn(executable, nullptr));
      freeze_returned.store(true);
      g_load_pause_changed.notify_all();
      // Dispatch from the caller that has just returned from freeze. If the
      // wrapper returns before the pending load is published, this dispatch
      // is unrecognized and emits no hazard warning.
      g_intercept_handler(&packet, 1, 0, g_intercept_data, fake_packet_writer);
    });
    {
      std::unique_lock lock(g_load_pause_mutex);
      freeze_reached = g_load_pause_changed.wait_for(lock, std::chrono::seconds(2),
                                                     [] { return g_real_freeze_reached; });
      returned_while_load_paused = g_load_pause_changed.wait_for(
          lock, std::chrono::milliseconds(500), [&] { return freeze_returned.load(); });
      g_release_real_load = true;
    }
    g_load_pause_changed.notify_all();
    loading.join();
    freezing.join();
    return HSA_STATUS_SUCCESS;
  });
  ASSERT_TRUE(load_reached);
  ASSERT_TRUE(freeze_reached);
  EXPECT_FALSE(returned_while_load_paused);
  ASSERT_EQ(load_status.load(), HSA_STATUS_SUCCESS);
  ASSERT_EQ(freeze_status.load(), HSA_STATUS_SUCCESS);
  EXPECT_EQ(g_writer_calls, 1);
  EXPECT_TRUE(contains(dispatch.stderr_text, "waitcnt hazard(s)")) << dispatch.stderr_text;
  EXPECT_EQ(core_.hsa_executable_destroy_fn(executable), HSA_STATUS_SUCCESS);
  EXPECT_EQ(core_.hsa_code_object_reader_destroy_fn(reader), HSA_STATUS_SUCCESS);
}

TEST_F(WaitcheckHooksTest, LastCooperativeQueueReleaseRestoresLazyLoads) {
  OnUnload();
  loaded_ = false;
  setenv("ROCJITSU_WAITCHECK_MODE", "dispatch", 1);
  core_ = make_core_table();
  amd_ext_ = make_amd_ext_table();
  table_ = make_api_table(&core_, &amd_ext_);
  ASSERT_TRUE(OnLoad(&table_, 1, 0, nullptr));
  loaded_ = true;
  hsa_amd_queue_create_desc_t desc{};
  desc.engine_type = HSA_AMD_QUEUE_ENGINE_COMPUTE;
  desc.engine.compute.type = HSA_QUEUE_TYPE_COOPERATIVE;
  ASSERT_EQ(amd_ext_.hsa_amd_queue_create_fn({}, &desc, 1), HSA_STATUS_SUCCESS);
  ASSERT_EQ(amd_ext_.hsa_amd_queue_create_fn({}, &desc, 1), HSA_STATUS_SUCCESS);
  ASSERT_EQ(core_.hsa_queue_destroy_fn(desc.queue), HSA_STATUS_SUCCESS);
  const auto bytes = rocjitsu::waitcheck_test::make_gfx1200_missing_wait_code_object();
  const int loads_before_rejection = g_load_calls;
  EXPECT_EQ(load_memory(bytes).status, HSA_STATUS_ERROR_INVALID_CODE_OBJECT);
  EXPECT_EQ(g_load_calls, loads_before_rejection);
  ASSERT_EQ(core_.hsa_queue_destroy_fn(desc.queue), HSA_STATUS_SUCCESS);
  EXPECT_EQ(load_memory(bytes).status, HSA_STATUS_SUCCESS);
  EXPECT_EQ(g_load_calls, loads_before_rejection + 1);
}

TEST_F(WaitcheckHooksTest, CooperativeQueueChecksOnlyCodeObjectsLoadedForItsAgent) {
  OnUnload();
  loaded_ = false;
  setenv("ROCJITSU_WAITCHECK_MODE", "dispatch", 1);
  core_ = make_core_table();
  amd_ext_ = make_amd_ext_table();
  table_ = make_api_table(&core_, &amd_ext_);
  ASSERT_TRUE(OnLoad(&table_, 1, 0, nullptr));
  loaded_ = true;

  constexpr hsa_agent_t agent_a{11};
  constexpr hsa_agent_t agent_b{22};
  const auto bytes = rocjitsu::waitcheck_test::make_gfx1200_missing_wait_code_object();
  ASSERT_EQ(load_memory(bytes, agent_a).status, HSA_STATUS_SUCCESS);
  ASSERT_EQ(g_load_calls, 1);

  hsa_queue_t *queue_b = nullptr;
  ASSERT_EQ(core_.hsa_queue_create_fn(agent_b, 64, HSA_QUEUE_TYPE_COOPERATIVE, nullptr, nullptr, 0,
                                      0, &queue_b),
            HSA_STATUS_SUCCESS);
  ASSERT_EQ(queue_b, &g_intercept_queue);

  hsa_queue_t *queue_a = nullptr;
  EXPECT_EQ(core_.hsa_queue_create_fn(agent_a, 64, HSA_QUEUE_TYPE_COOPERATIVE, nullptr, nullptr, 0,
                                      0, &queue_a),
            HSA_STATUS_ERROR_INVALID_CODE_OBJECT);
  EXPECT_EQ(queue_a, nullptr);
  EXPECT_EQ(load_memory(bytes, agent_a).status, HSA_STATUS_SUCCESS);
  EXPECT_EQ(g_load_calls, 2);
  EXPECT_EQ(load_memory(bytes, agent_b).status, HSA_STATUS_ERROR_INVALID_CODE_OBJECT);
  EXPECT_EQ(g_load_calls, 2);
  ASSERT_EQ(core_.hsa_queue_destroy_fn(queue_b), HSA_STATUS_SUCCESS);
  EXPECT_EQ(load_memory(bytes, agent_b).status, HSA_STATUS_SUCCESS);
  EXPECT_EQ(g_load_calls, 3);
}

TEST_F(WaitcheckHooksTest, CooperativeDescriptorScopesLaterLoadsAndQueueChecksToAgent) {
  OnUnload();
  loaded_ = false;
  setenv("ROCJITSU_WAITCHECK_MODE", "dispatch", 1);
  core_ = make_core_table();
  amd_ext_ = make_amd_ext_table();
  table_ = make_api_table(&core_, &amd_ext_);
  ASSERT_TRUE(OnLoad(&table_, 1, 0, nullptr));
  loaded_ = true;

  constexpr hsa_agent_t agent_a{11};
  constexpr hsa_agent_t agent_b{22};
  hsa_amd_queue_create_desc_t desc_b{};
  desc_b.engine_type = HSA_AMD_QUEUE_ENGINE_COMPUTE;
  desc_b.engine.compute.type = HSA_QUEUE_TYPE_COOPERATIVE;
  ASSERT_EQ(amd_ext_.hsa_amd_queue_create_fn(agent_b, &desc_b, 1), HSA_STATUS_SUCCESS);
  ASSERT_EQ(desc_b.queue, &g_descriptor_queue);

  const auto bytes = rocjitsu::waitcheck_test::make_gfx1200_missing_wait_code_object();
  EXPECT_EQ(load_memory(bytes, agent_a).status, HSA_STATUS_SUCCESS);
  EXPECT_EQ(g_load_calls, 1);
  EXPECT_EQ(load_memory(bytes, agent_b).status, HSA_STATUS_ERROR_INVALID_CODE_OBJECT);
  EXPECT_EQ(g_load_calls, 1);

  hsa_amd_queue_create_desc_t desc_a = desc_b;
  desc_a.queue = nullptr;
  EXPECT_EQ(amd_ext_.hsa_amd_queue_create_fn(agent_a, &desc_a, 1),
            HSA_STATUS_ERROR_INVALID_CODE_OBJECT);
  EXPECT_EQ(desc_a.queue, nullptr);
  EXPECT_EQ(g_amd_queue_create_calls, 1);
  ASSERT_EQ(core_.hsa_queue_destroy_fn(desc_b.queue), HSA_STATUS_SUCCESS);
  EXPECT_EQ(load_memory(bytes, agent_b).status, HSA_STATUS_SUCCESS);
  EXPECT_EQ(g_load_calls, 2);
}

TEST_F(WaitcheckHooksTest, DispatchModeWrapsDirectInterceptQueueCreationAndRestoresIt) {
  OnUnload();
  loaded_ = false;
  setenv("ROCJITSU_WAITCHECK_MODE", "dispatch", 1);

  core_ = make_core_table();
  amd_ext_ = make_amd_ext_table();
  table_ = make_api_table(&core_, &amd_ext_);
  ASSERT_TRUE(OnLoad(&table_, 1, 0, nullptr));
  loaded_ = true;

  ASSERT_NE(amd_ext_.hsa_amd_queue_intercept_create_fn, fake_queue_intercept_create);
  hsa_queue_t *queue = nullptr;
  ASSERT_EQ(amd_ext_.hsa_amd_queue_intercept_create_fn({}, 64, HSA_QUEUE_TYPE_MULTI, nullptr,
                                                       nullptr, 0, 0, &queue),
            HSA_STATUS_SUCCESS);
  EXPECT_EQ(queue, &g_intercept_queue);
  EXPECT_NE(g_intercept_handler, nullptr);

  OnUnload();
  loaded_ = false;
  EXPECT_EQ(amd_ext_.hsa_amd_queue_intercept_create_fn, fake_queue_intercept_create);
}

TEST_F(WaitcheckHooksTest, DispatchModeReplacesDescriptorComputeQueueAndRestoresIt) {
  OnUnload();
  loaded_ = false;
  setenv("ROCJITSU_WAITCHECK_MODE", "dispatch", 1);

  core_ = make_core_table();
  amd_ext_ = make_amd_ext_table();
  table_ = make_api_table(&core_, &amd_ext_);
  ASSERT_TRUE(OnLoad(&table_, 1, 0, nullptr));
  loaded_ = true;

  ASSERT_NE(amd_ext_.hsa_amd_queue_create_fn, fake_amd_queue_create);
  constexpr uint32_t cu_mask = 0x5u;
  hsa_amd_queue_create_desc_t desc{};
  desc.version = HSA_AMD_QUEUE_CREATE_DESC_VERSION;
  desc.engine_type = HSA_AMD_QUEUE_ENGINE_COMPUTE;
  desc.queue_size_bytes = 64u * sizeof(hsa_kernel_dispatch_packet_t);
  desc.priority = HSA_AMD_QUEUE_PRIORITY_HIGH;
  desc.engine.compute = {
      .cu_mask = &cu_mask,
      .type = HSA_QUEUE_TYPE_MULTI,
      .private_segment_size = HSA_AMD_PRIVATE_SEGMENT_SIZE_DEFAULT,
      .cu_mask_count = 1,
      .reserved = {},
  };

  ASSERT_EQ(amd_ext_.hsa_amd_queue_create_fn({}, &desc, 1), HSA_STATUS_SUCCESS);
  EXPECT_EQ(g_amd_queue_create_calls, 1);
  EXPECT_EQ(desc.queue, &g_intercept_queue);
  EXPECT_EQ(g_last_destroyed_queue, &g_descriptor_queue);
  EXPECT_NE(g_intercept_handler, nullptr);
  EXPECT_EQ(g_priority_queue, &g_intercept_queue);
  EXPECT_EQ(g_priority, HSA_AMD_QUEUE_PRIORITY_HIGH);
  EXPECT_EQ(g_cu_mask_queue, &g_intercept_queue);
  EXPECT_EQ(g_cu_mask_count, 1u);
  EXPECT_EQ(g_cu_mask_first_word, cu_mask);

  constexpr uint16_t device_flags =
      HSA_AMD_QUEUE_CREATE_DEVICE_MEM_RING_BUF | HSA_AMD_QUEUE_CREATE_DEVICE_MEM_QUEUE_DESCRIPTOR;
  desc.flags = device_flags;
  desc.queue = nullptr;
  EXPECT_EQ(amd_ext_.hsa_amd_queue_create_fn({}, &desc, 1),
            HSA_STATUS_ERROR_INVALID_QUEUE_CREATION);
  EXPECT_EQ(g_amd_queue_create_calls, 1);
  EXPECT_EQ(desc.queue, nullptr);

  setenv("ROCJITSU_WAITCHECK_FAIL", "0", 1);
  ASSERT_EQ(amd_ext_.hsa_amd_queue_create_fn({}, &desc, 1), HSA_STATUS_SUCCESS);
  EXPECT_EQ(desc.queue, &g_descriptor_queue);
  EXPECT_EQ(desc.flags, device_flags);
  EXPECT_EQ(g_amd_queue_create_calls, 2);

  OnUnload();
  loaded_ = false;
  EXPECT_EQ(amd_ext_.hsa_amd_queue_create_fn, fake_amd_queue_create);
}

TEST_F(WaitcheckHooksTest, DescriptorQueueNeedsOnlyOneHardwareSlot) {
  OnUnload();
  loaded_ = false;
  setenv("ROCJITSU_WAITCHECK_MODE", "dispatch", 1);
  core_ = make_core_table();
  amd_ext_ = make_amd_ext_table();
  table_ = make_api_table(&core_, &amd_ext_);
  ASSERT_TRUE(OnLoad(&table_, 1, 0, nullptr));
  loaded_ = true;

  g_queue_capacity = 1;
  hsa_amd_queue_create_desc_t desc{};
  desc.engine_type = HSA_AMD_QUEUE_ENGINE_COMPUTE;
  desc.queue_size_bytes = 64u * sizeof(hsa_kernel_dispatch_packet_t);
  desc.engine.compute.type = HSA_QUEUE_TYPE_MULTI;
  ASSERT_EQ(amd_ext_.hsa_amd_queue_create_fn({}, &desc, 1), HSA_STATUS_SUCCESS);
  EXPECT_EQ(desc.queue, &g_intercept_queue);
  EXPECT_EQ(g_last_destroyed_queue, &g_descriptor_queue);
  EXPECT_EQ(g_live_queues, 1);
  ASSERT_EQ(g_registered_interceptors.size(), 1u);
  EXPECT_EQ(core_.hsa_queue_destroy_fn(desc.queue), HSA_STATUS_SUCCESS);
  EXPECT_EQ(g_live_queues, 0);
}

TEST_F(WaitcheckHooksTest, PreservesPriorQueueOwnershipWithEagerFallback) {
  OnUnload();
  loaded_ = false;
  setenv("ROCJITSU_WAITCHECK_MODE", "dispatch", 1);
  rj_waitcheck_test_prior_queue_configure(fake_plain_queue_create, fake_queue_destroy,
                                          fake_amd_queue_create, fake_queue_intercept_create);
  core_ = make_core_table();
  core_.hsa_queue_create_fn = rj_waitcheck_test_prior_queue_create;
  core_.hsa_queue_destroy_fn = rj_waitcheck_test_prior_queue_destroy;
  amd_ext_ = make_amd_ext_table();
  amd_ext_.hsa_amd_queue_create_fn = rj_waitcheck_test_prior_amd_queue_create;
  amd_ext_.hsa_amd_queue_intercept_create_fn = rj_waitcheck_test_prior_intercept_create;
  table_ = make_api_table(&core_, &amd_ext_);
  ASSERT_TRUE(OnLoad(&table_, 1, 0, nullptr));
  loaded_ = true;

  hsa_queue_t *queue = nullptr;
  ASSERT_EQ(core_.hsa_queue_create_fn({}, 64, HSA_QUEUE_TYPE_MULTI, nullptr, nullptr, 0, 0, &queue),
            HSA_STATUS_SUCCESS);
  EXPECT_EQ(queue, &g_descriptor_queue);
  EXPECT_EQ(g_live_queues, 1);
  EXPECT_EQ(rj_waitcheck_test_prior_queue_count(), 1u);
  EXPECT_EQ(g_intercept_handler, nullptr);

  const CapturedCall hazard =
      load_memory(rocjitsu::waitcheck_test::make_gfx1200_missing_wait_code_object());
  EXPECT_EQ(hazard.status, HSA_STATUS_ERROR_INVALID_CODE_OBJECT);
  EXPECT_EQ(g_load_calls, 0);
  EXPECT_TRUE(contains(hazard.stderr_text, "waitcnt hazard")) << hazard.stderr_text;
  EXPECT_EQ(core_.hsa_queue_destroy_fn(queue), HSA_STATUS_SUCCESS);
  EXPECT_EQ(g_live_queues, 0);
  EXPECT_EQ(rj_waitcheck_test_prior_queue_count(), 0u);

  ASSERT_EQ(fake_queue_intercept_register(&g_intercept_queue, preceding_queue_intercept, nullptr),
            HSA_STATUS_SUCCESS);
  hsa_queue_t *explicit_intercept = nullptr;
  EXPECT_EQ(amd_ext_.hsa_amd_queue_intercept_create_fn({}, 64, HSA_QUEUE_TYPE_MULTI, nullptr,
                                                       nullptr, 0, 0, &explicit_intercept),
            HSA_STATUS_SUCCESS);
  EXPECT_EQ(explicit_intercept, &g_intercept_queue);
  EXPECT_EQ(g_intercept_create_calls, 1);
  ASSERT_EQ(g_registered_interceptors.size(), 1u);
  EXPECT_EQ(g_registered_interceptors.front(), preceding_queue_intercept);
  EXPECT_EQ(g_live_queues, 1);
  EXPECT_EQ(rj_waitcheck_test_prior_queue_count(), 1u);
  EXPECT_EQ(core_.hsa_queue_destroy_fn(explicit_intercept), HSA_STATUS_SUCCESS);
  EXPECT_EQ(g_live_queues, 0);
  EXPECT_EQ(rj_waitcheck_test_prior_queue_count(), 0u);

  hsa_amd_queue_create_desc_t desc{};
  desc.version = HSA_AMD_QUEUE_CREATE_DESC_VERSION;
  desc.engine_type = HSA_AMD_QUEUE_ENGINE_COMPUTE;
  desc.queue_size_bytes = 64u * sizeof(hsa_kernel_dispatch_packet_t);
  desc.engine.compute.type = HSA_QUEUE_TYPE_MULTI;
  ASSERT_EQ(amd_ext_.hsa_amd_queue_create_fn({}, &desc, 1), HSA_STATUS_SUCCESS);
  EXPECT_EQ(desc.queue, &g_descriptor_queue);
  EXPECT_EQ(g_live_queues, 1);
  EXPECT_EQ(rj_waitcheck_test_prior_queue_count(), 1u);
  EXPECT_EQ(core_.hsa_queue_destroy_fn(desc.queue), HSA_STATUS_SUCCESS);
  EXPECT_EQ(g_live_queues, 0);
  EXPECT_EQ(rj_waitcheck_test_prior_queue_count(), 0u);

  // A queue created after a load also checks that pending load before return.
  const CapturedCall loaded_hazard =
      load_memory(rocjitsu::waitcheck_test::make_gfx1200_missing_wait_code_object());
  EXPECT_EQ(loaded_hazard.status, HSA_STATUS_SUCCESS);
  queue = nullptr;
  const CapturedCall rejected = capture_stderr([&] {
    return core_.hsa_queue_create_fn({}, 64, HSA_QUEUE_TYPE_MULTI, nullptr, nullptr, 0, 0, &queue);
  });
  EXPECT_EQ(rejected.status, HSA_STATUS_ERROR_INVALID_CODE_OBJECT);
  EXPECT_EQ(queue, nullptr);
  EXPECT_EQ(g_live_queues, 0);
  EXPECT_EQ(rj_waitcheck_test_prior_queue_count(), 0u);
}

TEST_F(WaitcheckHooksTest, DescriptorQueuePreservesPrecedingPacketInterceptor) {
  OnUnload();
  loaded_ = false;
  setenv("ROCJITSU_WAITCHECK_MODE", "dispatch", 1);
  rj_waitcheck_test_prior_queue_configure(fake_queue_intercept_create, fake_queue_destroy,
                                          fake_amd_queue_create, fake_queue_intercept_create);
  core_ = make_core_table();
  core_.hsa_queue_destroy_fn = rj_waitcheck_test_prior_queue_destroy;
  amd_ext_ = make_amd_ext_table();
  amd_ext_.hsa_amd_queue_create_fn = rj_waitcheck_test_prior_amd_queue_create;
  table_ = make_api_table(&core_, &amd_ext_);
  ASSERT_TRUE(OnLoad(&table_, 1, 0, nullptr));
  loaded_ = true;

  g_queue_capacity = 1;
  g_descriptor_create_returns_intercept = true;
  ASSERT_EQ(fake_queue_intercept_register(&g_intercept_queue, preceding_queue_intercept, nullptr),
            HSA_STATUS_SUCCESS);
  hsa_amd_queue_create_desc_t desc{};
  desc.engine_type = HSA_AMD_QUEUE_ENGINE_COMPUTE;
  desc.queue_size_bytes = 64u * sizeof(hsa_kernel_dispatch_packet_t);
  desc.engine.compute.type = HSA_QUEUE_TYPE_MULTI;
  ASSERT_EQ(amd_ext_.hsa_amd_queue_create_fn({}, &desc, 1), HSA_STATUS_SUCCESS);
  EXPECT_EQ(desc.queue, &g_intercept_queue);
  EXPECT_EQ(g_last_destroyed_queue, nullptr);
  EXPECT_EQ(g_live_queues, 1);
  ASSERT_EQ(g_registered_interceptors.size(), 1u);
  EXPECT_EQ(g_registered_interceptors.front(), preceding_queue_intercept);
  EXPECT_EQ(rj_waitcheck_test_prior_queue_count(), 1u);
  hsa_kernel_dispatch_packet_t packet{};
  packet.kernel_object = 0x111u;
  g_preceding_replacement_kernel = 0x222u;
  g_interceptor_chain_index = g_registered_interceptors.size();
  chain_packet_writer(&packet, 1);
  EXPECT_EQ(g_preceding_packet_calls, 1);
  EXPECT_EQ(g_writer_calls, 1);
  EXPECT_EQ(g_written_kernel_object, 0x222u);

  const CapturedCall hazard =
      load_memory(rocjitsu::waitcheck_test::make_gfx1200_missing_wait_code_object());
  EXPECT_EQ(hazard.status, HSA_STATUS_ERROR_INVALID_CODE_OBJECT);
  EXPECT_EQ(g_load_calls, 0);
  EXPECT_TRUE(contains(hazard.stderr_text, "waitcnt hazard")) << hazard.stderr_text;

  EXPECT_EQ(core_.hsa_queue_destroy_fn(desc.queue), HSA_STATUS_SUCCESS);
  EXPECT_EQ(g_live_queues, 0);
  EXPECT_EQ(rj_waitcheck_test_prior_queue_count(), 0u);
}

TEST_F(WaitcheckHooksTest, PriorInterceptQueueChecksLoadedObjectsEagerly) {
  OnUnload();
  loaded_ = false;
  setenv("ROCJITSU_WAITCHECK_MODE", "dispatch", 1);
  rj_waitcheck_test_prior_queue_configure(fake_queue_intercept_create, fake_queue_destroy,
                                          fake_amd_queue_create, fake_queue_intercept_create);
  core_ = make_core_table();
  core_.hsa_queue_create_fn = rj_waitcheck_test_prior_queue_create;
  core_.hsa_queue_destroy_fn = rj_waitcheck_test_prior_queue_destroy;
  amd_ext_ = make_amd_ext_table();
  table_ = make_api_table(&core_, &amd_ext_);
  ASSERT_TRUE(OnLoad(&table_, 1, 0, nullptr));
  loaded_ = true;

  ASSERT_EQ(fake_queue_intercept_register(&g_intercept_queue, preceding_queue_intercept, nullptr),
            HSA_STATUS_SUCCESS);
  hsa_queue_t *queue = nullptr;
  ASSERT_EQ(core_.hsa_queue_create_fn({}, 64, HSA_QUEUE_TYPE_MULTI, nullptr, nullptr, 0, 0, &queue),
            HSA_STATUS_SUCCESS);
  EXPECT_EQ(queue, &g_intercept_queue);
  ASSERT_EQ(g_registered_interceptors.size(), 1u);
  EXPECT_EQ(g_registered_interceptors.front(), preceding_queue_intercept);

  const CapturedCall hazard =
      load_memory(rocjitsu::waitcheck_test::make_gfx1200_missing_wait_code_object());
  EXPECT_EQ(hazard.status, HSA_STATUS_ERROR_INVALID_CODE_OBJECT);
  EXPECT_EQ(g_load_calls, 0);
  EXPECT_TRUE(contains(hazard.stderr_text, "waitcnt hazard")) << hazard.stderr_text;
  EXPECT_EQ(core_.hsa_queue_destroy_fn(queue), HSA_STATUS_SUCCESS);
  EXPECT_EQ(rj_waitcheck_test_prior_queue_count(), 0u);
}

TEST_F(WaitcheckHooksTest, PriorAmdReplacementQueueChecksLoadedObjectsEagerly) {
  OnUnload();
  loaded_ = false;
  setenv("ROCJITSU_WAITCHECK_MODE", "dispatch", 1);
  rj_waitcheck_test_prior_queue_configure(fake_plain_queue_create, fake_queue_destroy,
                                          fake_amd_queue_create, fake_queue_intercept_create);
  core_ = make_core_table();
  core_.hsa_queue_create_fn = fake_plain_queue_create;
  core_.hsa_queue_destroy_fn = fake_prior_intercept_queue_destroy;
  amd_ext_ = make_amd_ext_table();
  amd_ext_.hsa_amd_queue_intercept_create_fn = rj_waitcheck_test_prior_intercept_create;
  table_ = make_api_table(&core_, &amd_ext_);
  ASSERT_TRUE(OnLoad(&table_, 1, 0, nullptr));
  loaded_ = true;

  ASSERT_EQ(fake_queue_intercept_register(&g_intercept_queue, preceding_queue_intercept, nullptr),
            HSA_STATUS_SUCCESS);
  hsa_queue_t *queue = nullptr;
  ASSERT_EQ(core_.hsa_queue_create_fn({}, 64, HSA_QUEUE_TYPE_MULTI, nullptr, nullptr, 0, 0, &queue),
            HSA_STATUS_SUCCESS);
  EXPECT_EQ(queue, &g_intercept_queue);
  EXPECT_EQ(g_last_destroyed_queue, &g_descriptor_queue);
  EXPECT_EQ(g_intercept_create_calls, 1);
  ASSERT_EQ(g_registered_interceptors.size(), 1u);
  EXPECT_EQ(g_registered_interceptors.front(), preceding_queue_intercept);
  EXPECT_EQ(rj_waitcheck_test_prior_queue_count(), 1u);

  const CapturedCall hazard =
      load_memory(rocjitsu::waitcheck_test::make_gfx1200_missing_wait_code_object());
  EXPECT_EQ(hazard.status, HSA_STATUS_ERROR_INVALID_CODE_OBJECT);
  EXPECT_EQ(g_load_calls, 0);
  EXPECT_TRUE(contains(hazard.stderr_text, "waitcnt hazard")) << hazard.stderr_text;
  EXPECT_EQ(core_.hsa_queue_destroy_fn(queue), HSA_STATUS_SUCCESS);
  EXPECT_EQ(g_live_queues, 0);
  EXPECT_EQ(rj_waitcheck_test_prior_queue_count(), 0u);
}

TEST_F(WaitcheckHooksTest, DisabledCheckingAllowsDeviceMemoryDescriptorQueues) {
  OnUnload();
  loaded_ = false;
  setenv("ROCJITSU_WAITCHECK_MODE", "dispatch", 1);
  setenv("ROCJITSU_WAITCHECK", "0", 1);
  core_ = make_core_table();
  amd_ext_ = make_amd_ext_table();
  table_ = make_api_table(&core_, &amd_ext_);
  ASSERT_TRUE(OnLoad(&table_, 1, 0, nullptr));
  loaded_ = true;

  hsa_amd_queue_create_desc_t desc{};
  desc.version = HSA_AMD_QUEUE_CREATE_DESC_VERSION;
  desc.engine_type = HSA_AMD_QUEUE_ENGINE_COMPUTE;
  desc.queue_size_bytes = 64u * sizeof(hsa_kernel_dispatch_packet_t);
  desc.engine.compute.type = HSA_QUEUE_TYPE_MULTI;
  for (uint16_t flag : {uint16_t{HSA_AMD_QUEUE_CREATE_DEVICE_MEM_RING_BUF},
                        uint16_t{HSA_AMD_QUEUE_CREATE_DEVICE_MEM_QUEUE_DESCRIPTOR}}) {
    desc.flags = flag;
    desc.queue = nullptr;
    const CapturedCall created =
        capture_stderr([&] { return amd_ext_.hsa_amd_queue_create_fn({}, &desc, 1); });
    EXPECT_EQ(created.status, HSA_STATUS_SUCCESS);
    EXPECT_TRUE(created.stderr_text.empty()) << created.stderr_text;
    EXPECT_EQ(desc.queue, &g_descriptor_queue);
  }
  EXPECT_EQ(g_amd_queue_create_calls, 2);
  EXPECT_EQ(g_intercept_handler, nullptr);
}

TEST_F(WaitcheckHooksTest, DisabledCheckingPreservesPredecessorQueues) {
  OnUnload();
  loaded_ = false;
  setenv("ROCJITSU_WAITCHECK_MODE", "dispatch", 1);
  setenv("ROCJITSU_WAITCHECK", "0", 1);
  core_ = make_core_table();
  core_.hsa_queue_create_fn = fake_plain_queue_create;
  amd_ext_ = make_amd_ext_table();
  table_ = make_api_table(&core_, &amd_ext_);
  ASSERT_TRUE(OnLoad(&table_, 1, 0, nullptr));
  loaded_ = true;

  hsa_queue_t *queue = nullptr;
  ASSERT_EQ(core_.hsa_queue_create_fn({}, 64, HSA_QUEUE_TYPE_MULTI, nullptr, nullptr, 0, 0, &queue),
            HSA_STATUS_SUCCESS);
  EXPECT_EQ(queue, &g_descriptor_queue);
  EXPECT_EQ(g_intercept_handler, nullptr);
  ASSERT_EQ(amd_ext_.hsa_amd_queue_intercept_create_fn({}, 64, HSA_QUEUE_TYPE_MULTI, nullptr,
                                                       nullptr, 0, 0, &queue),
            HSA_STATUS_SUCCESS);
  EXPECT_EQ(queue, &g_intercept_queue);
  EXPECT_EQ(g_intercept_handler, nullptr);
  EXPECT_EQ(amd_ext_.hsa_amd_queue_intercept_register_fn(queue, preceding_queue_intercept, nullptr),
            HSA_STATUS_SUCCESS);
  EXPECT_EQ(g_intercept_handler, preceding_queue_intercept);
  g_intercept_handler = nullptr;

  hsa_amd_queue_create_desc_t desc{};
  desc.version = HSA_AMD_QUEUE_CREATE_DESC_VERSION;
  desc.engine_type = HSA_AMD_QUEUE_ENGINE_COMPUTE;
  desc.queue_size_bytes = 64u * sizeof(hsa_kernel_dispatch_packet_t);
  desc.engine.compute.type = HSA_QUEUE_TYPE_MULTI;
  ASSERT_EQ(amd_ext_.hsa_amd_queue_create_fn({}, &desc, 1), HSA_STATUS_SUCCESS);
  EXPECT_EQ(desc.queue, &g_descriptor_queue);
  EXPECT_EQ(g_last_destroyed_queue, nullptr);
  EXPECT_EQ(g_intercept_handler, nullptr);
}

TEST_F(WaitcheckHooksTest, FailedDeviceRingDescriptorPreservesSuccessfulSiblingQueues) {
  OnUnload();
  loaded_ = false;
  setenv("ROCJITSU_WAITCHECK_MODE", "dispatch", 1);
  setenv("ROCJITSU_WAITCHECK_FAIL", "1", 1);
  core_ = make_core_table();
  amd_ext_ = make_amd_ext_table();
  table_ = make_api_table(&core_, &amd_ext_);
  ASSERT_TRUE(OnLoad(&table_, 1, 0, nullptr));
  loaded_ = true;

  for (bool device_first : {false, true}) {
    std::array<hsa_amd_queue_create_desc_t, 2> descs{};
    for (auto &desc : descs) {
      desc.version = HSA_AMD_QUEUE_CREATE_DESC_VERSION;
      desc.engine_type = HSA_AMD_QUEUE_ENGINE_COMPUTE;
      desc.queue_size_bytes = 64u * sizeof(hsa_kernel_dispatch_packet_t);
      desc.engine.compute.type = HSA_QUEUE_TYPE_MULTI;
      desc.queue = &g_descriptor_queue; // A failed descriptor must clear this stale output.
    }
    const size_t device_index = device_first ? 0 : 1;
    descs[device_index].flags = HSA_AMD_QUEUE_CREATE_DEVICE_MEM_RING_BUF;
    EXPECT_EQ(amd_ext_.hsa_amd_queue_create_fn({}, descs.data(), descs.size()),
              HSA_STATUS_ERROR_INVALID_QUEUE_CREATION);
    EXPECT_EQ(descs[device_index].queue, nullptr);
    EXPECT_EQ(descs[1 - device_index].queue, &g_intercept_queue);
  }
  EXPECT_EQ(g_amd_queue_create_calls, 2);
}

TEST_F(WaitcheckHooksTest, FailedCooperativeDescriptorPreservesSuccessfulSiblingQueue) {
  OnUnload();
  loaded_ = false;
  setenv("ROCJITSU_WAITCHECK_MODE", "dispatch", 1);
  setenv("ROCJITSU_WAITCHECK_FAIL", "1", 1);
  core_ = make_core_table();
  amd_ext_ = make_amd_ext_table();
  table_ = make_api_table(&core_, &amd_ext_);
  ASSERT_TRUE(OnLoad(&table_, 1, 0, nullptr));
  loaded_ = true;
  ASSERT_EQ(load_memory(rocjitsu::waitcheck_test::make_gfx1200_missing_wait_code_object()).status,
            HSA_STATUS_SUCCESS);

  std::array<hsa_amd_queue_create_desc_t, 2> descs{};
  for (auto &desc : descs) {
    desc.version = HSA_AMD_QUEUE_CREATE_DESC_VERSION;
    desc.engine_type = HSA_AMD_QUEUE_ENGINE_COMPUTE;
    desc.queue_size_bytes = 64u * sizeof(hsa_kernel_dispatch_packet_t);
    desc.engine.compute.type = HSA_QUEUE_TYPE_MULTI;
  }
  descs[0].engine.compute.type = HSA_QUEUE_TYPE_COOPERATIVE;
  EXPECT_EQ(amd_ext_.hsa_amd_queue_create_fn({}, descs.data(), descs.size()),
            HSA_STATUS_ERROR_INVALID_CODE_OBJECT);
  EXPECT_EQ(descs[0].queue, nullptr);
  EXPECT_EQ(descs[1].queue, &g_intercept_queue);
  EXPECT_EQ(g_amd_queue_create_calls, 1);
}

TEST_F(WaitcheckHooksTest, FailedDescriptorCreateClearsStaleQueueOutputs) {
  OnUnload();
  loaded_ = false;
  setenv("ROCJITSU_WAITCHECK_MODE", "dispatch", 1);
  core_ = make_core_table();
  amd_ext_ = make_amd_ext_table();
  table_ = make_api_table(&core_, &amd_ext_);
  ASSERT_TRUE(OnLoad(&table_, 1, 0, nullptr));
  loaded_ = true;

  g_amd_queue_create_status = HSA_STATUS_ERROR_INVALID_AGENT;
  hsa_amd_queue_create_desc_t desc{};
  desc.version = HSA_AMD_QUEUE_CREATE_DESC_VERSION;
  desc.engine_type = HSA_AMD_QUEUE_ENGINE_COMPUTE;
  desc.queue_size_bytes = 64u * sizeof(hsa_kernel_dispatch_packet_t);
  desc.engine.compute.type = HSA_QUEUE_TYPE_MULTI;
  desc.queue = &g_descriptor_queue;
  EXPECT_EQ(amd_ext_.hsa_amd_queue_create_fn({}, &desc, 1), HSA_STATUS_ERROR_INVALID_AGENT);
  EXPECT_EQ(desc.queue, nullptr);
  EXPECT_EQ(g_last_destroyed_queue, nullptr);
  EXPECT_EQ(g_intercept_handler, nullptr);

  desc.engine.compute.type = HSA_QUEUE_TYPE_COOPERATIVE;
  desc.queue = &g_descriptor_queue;
  EXPECT_EQ(amd_ext_.hsa_amd_queue_create_fn({}, &desc, 1), HSA_STATUS_ERROR_INVALID_AGENT);
  EXPECT_EQ(desc.queue, nullptr);
  EXPECT_EQ(g_last_destroyed_queue, nullptr);
  // A stale cooperative output must not make a later load reject bad code.
  EXPECT_EQ(load_memory(rocjitsu::waitcheck_test::make_gfx1200_missing_wait_code_object()).status,
            HSA_STATUS_SUCCESS);
  EXPECT_EQ(g_amd_queue_create_calls, 2);
}

TEST(WaitcheckHooksValidationTest, RejectsTruncatedCoreTable) {
  CoreApiTable core = make_core_table();
  core.version.minor_id = offsetof(CoreApiTable, hsa_executable_load_agent_code_object_fn);
  HsaApiTable table = make_api_table(&core);
  EXPECT_FALSE(OnLoad(&table, 1, 0, nullptr));
}

} // namespace
