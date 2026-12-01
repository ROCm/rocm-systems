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

#include <gtest/gtest.h>

#include <array>
#include <cstdio>
#include <cstring>
#include <set>
#include <thread>
#include <vector>

#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

namespace rocr {
namespace core {
namespace tools {
namespace {

hsa_tools_code_object_load_t MakeRecord(const void* key, const void* elf, size_t elf_size,
                                        const char* uri) {
  hsa_tools_code_object_load_t record = {};
  record.key = key;
  record.executable = 0x1234;
  record.load_base = 0x2000;
  record.load_size = 0x1000;
  record.load_delta = 0x1000;
  record.elf = elf;
  record.elf_size = elf_size;
  record.gpu_id = 42;
  record.file_fd = -1;
  record.uri = uri;
  return record;
}

struct RegistryFixture {
  amd_code_object_registry_v1 storage = {};
  CodeObjectRegistry registry{&storage};

  explicit RegistryFixture(bool enabled = true) { registry.Initialize(enabled); }

  const amd_code_object_registry_entry_v1* entries() const {
    return reinterpret_cast<const amd_code_object_registry_entry_v1*>(
        static_cast<uintptr_t>(storage.entries));
  }
};

TEST(CodeObjectRegistry, LoadIdsAreMonotonicAndNeverReused) {
  RegistryFixture fixture;
  int key = 0;
  int other = 0;
  const auto first = MakeRecord(&key, "abc", 3, "memory://first");
  const auto second = MakeRecord(&other, "abc", 3, "memory://second");

  const uint64_t first_id = fixture.registry.Load(first);
  ASSERT_EQ(first_id, 1);
  ASSERT_EQ(fixture.registry.Unload(&key), first_id);
  const uint64_t reused_key_id = fixture.registry.Load(first);
  const uint64_t other_id = fixture.registry.Load(second);
  EXPECT_EQ(reused_key_id, 2);
  EXPECT_EQ(other_id, 3);
  EXPECT_EQ(fixture.registry.Unload(&key), reused_key_id);
  EXPECT_EQ(fixture.registry.Unload(&other), other_id);
  EXPECT_EQ(fixture.registry.Unload(&key), 0);
}

TEST(CodeObjectRegistry, SwapRemoveKeepsSeqEven) {
  RegistryFixture fixture;
  std::array<int, 3> keys = {};
  for (auto& key : keys) {
    EXPECT_NE(fixture.registry.Load(MakeRecord(&key, "abc", 3, "memory://object")), 0);
    EXPECT_EQ(fixture.storage.seq % 2, 0);
  }

  ASSERT_EQ(fixture.registry.Unload(&keys[1]), 2);
  ASSERT_EQ(fixture.storage.count, 2);
  EXPECT_EQ(fixture.entries()[1].load_id, 3);
  EXPECT_EQ(fixture.storage.seq % 2, 0);
  EXPECT_EQ(fixture.registry.Unload(&keys[0]), 1);
  EXPECT_EQ(fixture.registry.Unload(&keys[2]), 3);
  EXPECT_EQ(fixture.storage.count, 0);
  EXPECT_EQ(fixture.storage.seq, 14);
}

TEST(CodeObjectRegistry, GrowthRetiresOldArraysWithoutFreeingThem) {
  RegistryFixture fixture;
  std::array<int, 20> keys = {};
  ASSERT_NE(fixture.registry.Load(MakeRecord(&keys[0], "abc", 3, "memory://object")), 0);
  const auto* retired = fixture.entries();

  for (size_t i = 1; i < keys.size(); ++i)
    ASSERT_NE(fixture.registry.Load(MakeRecord(&keys[i], "abc", 3, "memory://object")), 0);

  EXPECT_EQ(fixture.storage.count, keys.size());
  EXPECT_GE(fixture.storage.capacity, keys.size());
  EXPECT_NE(static_cast<const void*>(retired), static_cast<const void*>(fixture.entries()));
  EXPECT_EQ(retired[0].load_id, 1);
  EXPECT_EQ(fixture.storage.seq, 42);
  for (auto& key : keys) EXPECT_NE(fixture.registry.Unload(&key), 0);
  EXPECT_EQ(fixture.storage.count, 0);
  EXPECT_EQ(fixture.storage.seq, 82);
}

TEST(CodeObjectRegistry, HashAndFlagsFollowUriAndRewrittenRules) {
  RegistryFixture fixture;
  int memory = 0;
  int file = 0;
  int rewritten = 0;

  ASSERT_NE(fixture.registry.Load(MakeRecord(&memory, "abc", 3, "memory://object")), 0);
  ASSERT_NE(fixture.registry.Load(MakeRecord(&file, "abc", 3, "file:///tmp/object")), 0);
  auto rewritten_record = MakeRecord(&rewritten, "abc", 3, "file:///tmp/object");
  rewritten_record.rewritten = 1;
  ASSERT_NE(fixture.registry.Load(rewritten_record), 0);

  EXPECT_EQ(fixture.entries()[0].hash, 0x44bc2cf5ad770999ull);
  EXPECT_EQ(fixture.entries()[0].flags, 0);
  EXPECT_EQ(fixture.entries()[1].hash, 0x44bc2cf5ad770999ull);
  EXPECT_EQ(fixture.entries()[1].flags, 0);
  EXPECT_EQ(fixture.entries()[2].hash, 0x44bc2cf5ad770999ull);
  EXPECT_EQ(fixture.entries()[2].flags, 2);
}

TEST(CodeObjectRegistry, FileIdentityUsesTheReadersFd) {
  char path[] = "/tmp/rocr-code-object-registry-XXXXXX";
  const int fd = mkstemp(path);
  ASSERT_GE(fd, 0);
  ASSERT_EQ(write(fd, "abc", 3), 3);
  struct stat statbuf = {};
  ASSERT_EQ(fstat(fd, &statbuf), 0);

  RegistryFixture fixture;
  int key = 0;
  auto record = MakeRecord(&key, "abc", 3, "file:///tmp/object");
  record.file_fd = fd;
  ASSERT_NE(fixture.registry.Load(record), 0);
  EXPECT_EQ(fixture.entries()[0].file_dev, static_cast<uint64_t>(statbuf.st_dev));
  EXPECT_EQ(fixture.entries()[0].file_inode, static_cast<uint64_t>(statbuf.st_ino));
  const auto expected_mtime = static_cast<uint64_t>(statbuf.st_mtim.tv_sec) * 1000000000ull +
      static_cast<uint64_t>(statbuf.st_mtim.tv_nsec);
  EXPECT_EQ(fixture.entries()[0].file_mtime_ns, expected_mtime);
  EXPECT_EQ(fixture.entries()[0].hash, 0);

  ASSERT_EQ(close(fd), 0);
  ASSERT_EQ(unlink(path), 0);
}

TEST(CodeObjectRegistry, DisabledRegistryStillAssignsIdsWithoutPublishing) {
  RegistryFixture fixture{false};
  int key = 0;
  const auto record = MakeRecord(&key, "abc", 3, "memory://object");
  EXPECT_EQ(fixture.registry.Load(record), 1);
  EXPECT_EQ(fixture.storage.magic, 0);
  EXPECT_EQ(fixture.storage.count, 0);
  EXPECT_EQ(fixture.storage.seq, 0);
  EXPECT_EQ(fixture.registry.Unload(&key), 1);
  EXPECT_EQ(fixture.registry.Load(record), 2);
  fixture.registry.Reset();
  EXPECT_EQ(fixture.storage.seq, 0);
}

TEST(CodeObjectRegistry, ReinitializeAndResetPreserveCountersAndCapacity) {
  RegistryFixture fixture;
  int key = 0;
  const auto record = MakeRecord(&key, "abc", 3, "memory://object");
  ASSERT_EQ(fixture.registry.Load(record), 1);
  const auto* entries = fixture.entries();
  const uint64_t capacity = fixture.storage.capacity;

  fixture.registry.Initialize(true);
  EXPECT_EQ(fixture.storage.count, 0);
  EXPECT_EQ(fixture.storage.seq, 6);
  EXPECT_EQ(static_cast<const void*>(fixture.entries()), static_cast<const void*>(entries));
  EXPECT_EQ(fixture.storage.capacity, capacity);
  EXPECT_EQ(fixture.registry.Load(record), 2);

  fixture.registry.Reset();
  EXPECT_EQ(fixture.storage.count, 0);
  EXPECT_EQ(fixture.storage.seq, 10);
  EXPECT_EQ(fixture.registry.Load(record), 3);
  fixture.registry.Initialize(false);
  EXPECT_EQ(fixture.storage.magic, 0);
  EXPECT_EQ(fixture.storage.count, 0);
  EXPECT_EQ(fixture.storage.seq, 14);
  fixture.registry.Initialize(true);
  EXPECT_EQ(fixture.registry.Load(record), 4);
  EXPECT_EQ(fixture.storage.seq, 18);
}

TEST(CodeObjectRegistry, DuplicateActiveKeyDoesNotDuplicateEntry) {
  RegistryFixture fixture;
  int key = 0;
  const auto record = MakeRecord(&key, "abc", 3, "memory://object");
  ASSERT_EQ(fixture.registry.Load(record), 1);
  EXPECT_EQ(fixture.registry.Load(record), 1);
  EXPECT_EQ(fixture.storage.count, 1);
  EXPECT_EQ(fixture.storage.seq, 4);
  EXPECT_EQ(fixture.registry.Unload(&key), 1);
  EXPECT_EQ(fixture.registry.Load(record), 2);
}

TEST(CodeObjectRegistry, FileIdentityFallsBackToUriStatAndHash) {
  char path[] = "/tmp/rocr code object-XXXXXX";
  const int fd = mkstemp(path);
  ASSERT_GE(fd, 0);
  ASSERT_EQ(write(fd, "abc", 3), 3);
  ASSERT_EQ(close(fd), 0);
  struct stat statbuf = {};
  ASSERT_EQ(stat(path, &statbuf), 0);

  RegistryFixture fixture;
  int closed_key = 0;
  std::string uri = "file://";
  for (const char* p = path; *p != '\0'; ++p) {
    if (*p == ' ')
      uri += "%20";
    else
      uri += *p;
  }
  auto closed_record = MakeRecord(&closed_key, "abc", 3, uri.c_str());
  closed_record.file_fd = fd;
  amd_code_object_registry_entry_v1 derived = {};
  ASSERT_NE(fixture.registry.Load(closed_record, &derived), 0);
  EXPECT_EQ(derived.hash, 0);
  EXPECT_EQ(derived.file_dev, static_cast<uint64_t>(statbuf.st_dev));
  EXPECT_EQ(derived.file_inode, static_cast<uint64_t>(statbuf.st_ino));

  int null_key = 0;
  const int null_fd = open("/dev/null", O_RDONLY);
  ASSERT_GE(null_fd, 0);
  auto null_record = MakeRecord(&null_key, "abc", 3, "file:///does/not/exist");
  null_record.file_fd = null_fd;
  ASSERT_NE(fixture.registry.Load(null_record, &derived), 0);
  EXPECT_EQ(derived.hash, Xxh64("abc", 3));
  EXPECT_EQ(derived.file_dev, 0);
  EXPECT_EQ(derived.file_inode, 0);
  EXPECT_EQ(derived.file_mtime_ns, 0);
  ASSERT_EQ(close(null_fd), 0);
  ASSERT_EQ(unlink(path), 0);
}

TEST(CodeObjectRegistry, FileUriQueryFormsAndEscapes) {
  char path[] = "/tmp/rocr-uri-XXXXXX";
  const int fd = mkstemp(path);
  ASSERT_GE(fd, 0);
  ASSERT_EQ(write(fd, "abc", 3), 3);
  ASSERT_EQ(close(fd), 0);
  struct stat statbuf = {};
  ASSERT_EQ(stat(path, &statbuf), 0);

  RegistryFixture fixture;
  std::array<int, 5> keys = {};
  const std::string base = std::string("file://") + path;
  for (size_t i = 0; i < 2; ++i) {
    const std::string uri = base + (i == 0 ? "?offset=0&size=3" : "#offset=0&size=3");
    auto record = MakeRecord(&keys[i], "abc", 3, uri.c_str());
    amd_code_object_registry_entry_v1 derived = {};
    ASSERT_NE(fixture.registry.Load(record, &derived), 0);
    EXPECT_EQ(derived.hash, 0);
    EXPECT_EQ(derived.file_dev, static_cast<uint64_t>(statbuf.st_dev));
    EXPECT_EQ(derived.file_inode, static_cast<uint64_t>(statbuf.st_ino));
  }

  const std::array<std::string, 3> invalid = {"file:///tmp/rocr%zzobject", "file:///tmp/rocr%4",
                                              "file://relative/path"};
  for (size_t i = 0; i < invalid.size(); ++i) {
    auto record = MakeRecord(&keys[i + 2], "abc", 3, invalid[i].c_str());
    amd_code_object_registry_entry_v1 derived = {};
    ASSERT_NE(fixture.registry.Load(record, &derived), 0);
    EXPECT_EQ(derived.hash, Xxh64("abc", 3));
    EXPECT_EQ(derived.file_dev, 0);
    EXPECT_EQ(derived.file_inode, 0);
    EXPECT_EQ(derived.file_mtime_ns, 0);
  }
  ASSERT_EQ(unlink(path), 0);
}

TEST(CodeObjectRegistry, DisabledRegistrySkipsDerivedEntryWork) {
  RegistryFixture fixture{false};
  int key = 0;
  const auto record = MakeRecord(&key, "abc", 3, "memory://object");
  amd_code_object_registry_entry_v1 derived = {};
  EXPECT_EQ(fixture.registry.Load(record, &derived), 1);
  EXPECT_EQ(derived.load_id, 1);
  EXPECT_EQ(derived.hash, 0);
  EXPECT_EQ(derived.file_dev, 0);
  EXPECT_EQ(derived.file_inode, 0);
  EXPECT_EQ(derived.file_mtime_ns, 0);
}

TEST(CodeObjectRegistry, ConcurrentLoadUnload) {
  RegistryFixture fixture;
  constexpr size_t thread_count = 8;
  constexpr size_t iterations = 100;
  std::array<std::array<int, iterations>, thread_count> keys = {};
  std::array<std::vector<uint64_t>, thread_count> ids;
  std::array<std::thread, thread_count> threads;

  for (size_t t = 0; t < thread_count; ++t) {
    threads[t] = std::thread([&, t]() {
      for (size_t i = 0; i < iterations; ++i) {
        ids[t].push_back(
            fixture.registry.Load(MakeRecord(&keys[t][i], "abc", 3, "memory://object")));
        EXPECT_NE(fixture.registry.Unload(&keys[t][i]), 0);
      }
    });
  }
  for (auto& thread : threads) thread.join();

  std::set<uint64_t> unique_ids;
  for (const auto& thread_ids : ids) unique_ids.insert(thread_ids.begin(), thread_ids.end());
  EXPECT_EQ(unique_ids.size(), thread_count * iterations);
  EXPECT_EQ(fixture.storage.count, 0);
  EXPECT_EQ(fixture.storage.seq % 2, 0);
}

TEST(CodeObjectXxh64, KnownVectors) {
  EXPECT_EQ(Xxh64("", 0), 0xef46db3751d8e999ull);
  EXPECT_EQ(Xxh64("a", 1), 0xd24ec4f1a98c6e5bull);
  EXPECT_EQ(Xxh64("abc", 3), 0x44bc2cf5ad770999ull);
  const char* text = "Nobody inspects the spammish repetition";
  EXPECT_EQ(Xxh64(text, std::strlen(text)), 0xfbcea83c8a378bf1ull);
}

}  // namespace
}  // namespace tools
}  // namespace core
}  // namespace rocr
