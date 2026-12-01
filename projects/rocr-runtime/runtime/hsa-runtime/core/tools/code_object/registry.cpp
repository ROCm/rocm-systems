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

#include "core/tools/code_object/code_object.hpp"

#include "core/tools/code_object/xxh64.hpp"
#include "core/util/utils.h"
#include "core/util/atomic_helpers.h"

#include <cstdlib>
#include <cstring>
#include <limits>
#include <string>

#if defined(__linux__)
#include <sys/stat.h>
#endif

namespace rocr {
namespace core {
namespace tools {
namespace {

constexpr uint16_t rewritten_flag = 1u << 1;

bool IsFileUri(const char* uri) { return std::strncmp(uri, "file://", 7) == 0; }

#if defined(__linux__)
bool RecordStatIdentity(const struct stat& statbuf, amd_code_object_registry_entry_v1& entry) {
  if (!S_ISREG(statbuf.st_mode) || statbuf.st_mtim.tv_sec < 0 || statbuf.st_mtim.tv_nsec < 0 ||
      statbuf.st_mtim.tv_nsec >= 1000000000)
    return false;
  const auto sec = static_cast<uint64_t>(statbuf.st_mtim.tv_sec);
  const auto nsec = static_cast<uint64_t>(statbuf.st_mtim.tv_nsec);
  if (sec > (std::numeric_limits<uint64_t>::max() - nsec) / 1000000000ull) return false;
  entry.file_dev = statbuf.st_dev;
  entry.file_inode = statbuf.st_ino;
  entry.file_mtime_ns = sec * 1000000000ull + nsec;
  return true;
}

int HexDigit(char value) {
  if (value >= '0' && value <= '9') return value - '0';
  if (value >= 'a' && value <= 'f') return value - 'a' + 10;
  if (value >= 'A' && value <= 'F') return value - 'A' + 10;
  return -1;
}

bool RecordUriIdentity(const char* uri, amd_code_object_registry_entry_v1& entry) {
  std::string path;
  for (size_t i = 7; uri[i] != '\0' && uri[i] != '#' && uri[i] != '?'; ++i) {
    if (uri[i] != '%') {
      path.push_back(uri[i]);
      continue;
    }
    if (uri[i + 1] == '\0' || uri[i + 2] == '\0') return false;
    const int high = HexDigit(uri[i + 1]);
    const int low = HexDigit(uri[i + 2]);
    if (high < 0 || low < 0) return false;
    const char decoded = static_cast<char>((high << 4) | low);
    if (decoded == '\0') return false;
    path.push_back(decoded);
    i += 2;
  }
  if (path.empty() || path.front() != '/') return false;
  struct stat statbuf = {};
  return stat(path.c_str(), &statbuf) == 0 && RecordStatIdentity(statbuf, entry);
}
#endif

bool RecordFileIdentity(const hsa_tools_code_object_load_t& record,
                        amd_code_object_registry_entry_v1& entry) {
#if defined(__linux__)
  if (record.file_fd >= 0) {
    struct stat statbuf = {};
    if (fstat(record.file_fd, &statbuf) == 0 && RecordStatIdentity(statbuf, entry)) return true;
  }
  return RecordUriIdentity(record.uri, entry);
#else
  (void)record;
  (void)entry;
  return false;
#endif
}

}  // namespace

CodeObjectRegistry::CodeObjectRegistry(amd_code_object_registry_v1* storage) : storage_(storage) {}

CodeObjectRegistry::~CodeObjectRegistry() {
  while (allocations_ != nullptr) {
    Allocation* next = allocations_->next;
    std::free(allocations_->entries);
    std::free(allocations_);
    allocations_ = next;
  }
}

void CodeObjectRegistry::Initialize(bool enabled) {
  std::lock_guard<std::mutex> lock(mutex_);
  enabled_.store(enabled, std::memory_order_relaxed);
  if (!enabled && !published_) {
    active_.clear();
    return;
  }
  BeginUpdateLocked();
  active_.clear();
  storage_->count = 0;
  storage_->magic = enabled ? AMD_CODE_OBJECT_REGISTRY_MAGIC : 0;
  storage_->version = enabled ? AMD_CODE_OBJECT_REGISTRY_VERSION : 0;
  storage_->entry_size = enabled ? sizeof(amd_code_object_registry_entry_v1) : 0;
  EndUpdateLocked();
  if (enabled) published_ = true;
}

void CodeObjectRegistry::Reset() {
  std::lock_guard<std::mutex> lock(mutex_);
  if (!published_) {
    active_.clear();
    return;
  }
  BeginUpdateLocked();
  active_.clear();
  storage_->count = 0;
  EndUpdateLocked();
}

bool CodeObjectRegistry::GrowLocked(amd_code_object_registry_entry_v1** entries,
                                    uint64_t* capacity) {
  *entries = reinterpret_cast<amd_code_object_registry_entry_v1*>(
      static_cast<uintptr_t>(storage_->entries));
  *capacity = storage_->capacity;
  if (storage_->count < storage_->capacity) return true;
  if (storage_->capacity > std::numeric_limits<uint64_t>::max() / 2) return false;

  const uint64_t new_capacity = storage_->capacity == 0 ? 8 : storage_->capacity * 2;
  if (new_capacity > std::numeric_limits<size_t>::max() / sizeof(amd_code_object_registry_entry_v1))
    return false;

  auto* allocation = static_cast<Allocation*>(std::malloc(sizeof(Allocation)));
  auto* new_entries = static_cast<amd_code_object_registry_entry_v1*>(
      std::malloc(static_cast<size_t>(new_capacity) * sizeof(amd_code_object_registry_entry_v1)));
  if (allocation == nullptr || new_entries == nullptr) {
    std::free(allocation);
    std::free(new_entries);
    return false;
  }

  if (storage_->count != 0)
    std::memcpy(new_entries, *entries,
                static_cast<size_t>(storage_->count) * sizeof(amd_code_object_registry_entry_v1));

  allocation->entries = new_entries;
  allocation->next = allocations_;
  allocations_ = allocation;
  *entries = new_entries;
  *capacity = new_capacity;
  return true;
}

void CodeObjectRegistry::BeginUpdateLocked() {
  // The odd store and full fence precede all metadata writes; even release publishes them.
  atomic::Store(&storage_->seq, atomic::Load(&storage_->seq) + 1, std::memory_order_seq_cst);
  atomic::Fence(std::memory_order_seq_cst);
}

void CodeObjectRegistry::EndUpdateLocked() {
  atomic::Store(&storage_->seq, atomic::Load(&storage_->seq) + 1, std::memory_order_release);
}

uint64_t CodeObjectRegistry::Load(const hsa_tools_code_object_load_t& record,
                                  amd_code_object_registry_entry_v1* event_entry) {
  if (record.key == nullptr || record.uri == nullptr ||
      (record.elf == nullptr && record.elf_size != 0) ||
      record.elf_size > std::numeric_limits<size_t>::max())
    return 0;
  if (event_entry != nullptr) *event_entry = {};

  for (;;) {
    const bool enabled = enabled_.load(std::memory_order_relaxed);
    amd_code_object_registry_entry_v1 entry = {};
    entry.executable = record.executable;
    entry.load_base = record.load_base;
    entry.load_size = record.load_size;
    entry.load_delta = record.load_delta;
    entry.elf_addr = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(record.elf));
    entry.elf_size = record.elf_size;
    entry.gpu_id = record.gpu_id;
    entry.context = record.context;
    entry.flags = record.rewritten == 1 ? rewritten_flag : 0;
    entry.uri = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(record.uri));

    if (enabled) {
      const bool file_uri = IsFileUri(record.uri);
      bool has_file_identity = false;
      if (file_uri) has_file_identity = RecordFileIdentity(record, entry);
      if (std::strncmp(record.uri, "memory://", 9) == 0 || entry.flags != 0 ||
          (file_uri && !has_file_identity))
        entry.hash = Xxh64(record.elf, static_cast<size_t>(record.elf_size));
    }

    // Relaxed is sufficient because the locked recheck rejects a changed enable state.
    std::lock_guard<std::mutex> lock(mutex_);
    if (enabled_.load(std::memory_order_relaxed) != enabled) continue;
    const auto existing = active_.find(record.key);
    if (existing != active_.end()) {
      if (event_entry != nullptr) event_entry->load_id = existing->second;
      return existing->second;
    }

    const uint64_t load_id = next_load_id_++;
    active_.emplace(record.key, load_id);
    if (!enabled) {
      if (event_entry != nullptr) event_entry->load_id = load_id;
      return load_id;
    }
    entry.load_id = load_id;

    amd_code_object_registry_entry_v1* entries = nullptr;
    uint64_t capacity = 0;
    if (!GrowLocked(&entries, &capacity)) {
      active_.erase(record.key);
      return 0;
    }

    BeginUpdateLocked();
    storage_->entries = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(entries));
    storage_->capacity = capacity;
    entries[storage_->count] = entry;
    ++storage_->count;
    EndUpdateLocked();
    if (event_entry != nullptr) *event_entry = entry;
    return load_id;
  }
}

uint64_t CodeObjectRegistry::Unload(const void* key) {
  if (key == nullptr) return 0;
  std::lock_guard<std::mutex> lock(mutex_);
  const auto active = active_.find(key);
  if (active == active_.end()) return 0;
  const uint64_t load_id = active->second;
  active_.erase(active);
  if (!enabled_.load(std::memory_order_relaxed)) return load_id;

  BeginUpdateLocked();
  auto* entries = reinterpret_cast<amd_code_object_registry_entry_v1*>(
      static_cast<uintptr_t>(storage_->entries));
  for (uint64_t i = 0; i < storage_->count; ++i) {
    if (entries[i].load_id == load_id) {
      if (i != storage_->count - 1) entries[i] = entries[storage_->count - 1];
      --storage_->count;
      break;
    }
  }
  EndUpdateLocked();
  return load_id;
}

}  // namespace tools
}  // namespace core
}  // namespace rocr
