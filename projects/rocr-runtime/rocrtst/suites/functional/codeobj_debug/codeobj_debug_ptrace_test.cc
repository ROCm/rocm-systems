/*
Copyright © Advanced Micro Devices, Inc., or its affiliates.
SPDX-License-Identifier: MIT
*/

// Linux x86-64 external-consumer test. The child uses production emission helpers and the actual
// production marker against synthetic objects; it is not an HSA LoadCodeObject/Freeze test.

#include <dlfcn.h>
#include <errno.h>
#include <link.h>
#include <signal.h>
#include <sys/ptrace.h>
#include <sys/types.h>
#include <sys/uio.h>
#include <sys/user.h>
#include <sys/wait.h>
#include <unistd.h>

#include <array>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

#include "codeobj_debug_consumer.h"
#include "gtest/gtest.h"
#include "loader/codeobj_debug_event.hpp"

namespace {

using codeobj_debug_test::AttachResult;
using codeobj_debug_test::Consumer;
using rocr::amd::hsa::loader::AnnounceCodeObjectLoad;
using rocr::amd::hsa::loader::AnnounceCodeObjectPublish;
using rocr::amd::hsa::loader::AnnounceCodeObjectUnload;
using rocr::amd::hsa::loader::CodeObjectDebugInfo;
using rocr::amd::hsa::loader::InitCodeObjectDebugState;
using rocr::amd::hsa::loader::NextCodeObjectDebugId;
using rocr::amd::hsa::loader::NextCodeObjectDebugSequence;

struct SyntheticObject {
  link_map map = {};
  amd_codeobj_debug_event_t state = {};
  std::array<char, 64> uri = {};
  std::array<uint8_t, 128> elf = {};
};

SyntheticObject first_object;
SyntheticObject second_object;
SyntheticObject baseline_object;
std::atomic<uint64_t> child_ids{0};
std::atomic<uint64_t> child_sequences{0};

extern "C"
#if defined(__clang__)
    __attribute__((noinline, optnone))
#else
    __attribute__((noinline, noclone))
#endif
    void
    _loader_debug_state() {
  __asm__ __volatile__("" ::: "memory");
}

void InitObject(SyntheticObject* object, uint64_t agent, uint64_t executable, int index) {
  std::snprintf(object->uri.data(), object->uri.size(), "memory://synthetic/%d", index);
  for (size_t i = 0; i < object->elf.size(); ++i)
    object->elf[i] =
        i < 4 ? std::array<uint8_t, 4>{0x7f, 'E', 'L', 'F'}[i] : static_cast<uint8_t>(i);
  object->map.l_addr = 0x1000 + index * 0x100;
  object->map.l_name = object->uri.data();
  CodeObjectDebugInfo info = {agent,
                              executable,
                              reinterpret_cast<uintptr_t>(object),
                              object->uri.data(),
                              object->elf.size(),
                              true,
                              static_cast<int64_t>(object->map.l_addr),
                              uint64_t{0x700000} + index * uint64_t{0x10000},
                              0x4000};
  InitCodeObjectDebugState(&object->state, info, NextCodeObjectDebugId(child_ids),
                           NextCodeObjectDebugSequence(child_sequences));
  object->map.l_ld = reinterpret_cast<decltype(object->map.l_ld)>(&object->state);
}

uint64_t NextSequence() { return NextCodeObjectDebugSequence(child_sequences); }

[[noreturn]] void ChildMain() {
  if (ptrace(PTRACE_TRACEME, 0, nullptr, nullptr) != 0) _exit(90);
  raise(SIGSTOP);
  InitObject(&first_object, 0x1111, 0xaaaa, 1);
  InitObject(&second_object, 0x2222, 0xbbbb, 2);
  InitObject(&baseline_object, 0x3333, 0xcccc, 3);
  // Already loaded and published when the eventual all-stopped baseline is taken.
  AnnounceCodeObjectLoad(baseline_object.state, baseline_object.elf.data(),
                         &_amdgpu_codeobj_debug_event);

  _loader_debug_state();
  // No dedicated breakpoint is armed: this LOAD precedes external attach.
  AnnounceCodeObjectLoad(first_object.state, first_object.elf.data(), &_amdgpu_codeobj_debug_event);
  raise(SIGSTOP);

  // Successful Freeze would already have inserted first_object in r_debug at this point.
  AnnounceCodeObjectPublish(first_object.state, NextSequence(), &_amdgpu_codeobj_debug_event);
  _loader_debug_state();
  AnnounceCodeObjectLoad(second_object.state, second_object.elf.data(),
                         &_amdgpu_codeobj_debug_event);
  _loader_debug_state();
  // UNLOAD without PUBLISH is legal; first object's PUBLISH was already observed.
  AnnounceCodeObjectUnload(second_object.state, NextSequence(), &_amdgpu_codeobj_debug_event);
  AnnounceCodeObjectUnload(first_object.state, NextSequence(), &_amdgpu_codeobj_debug_event);
  AnnounceCodeObjectUnload(baseline_object.state, NextSequence(), &_amdgpu_codeobj_debug_event);
  _loader_debug_state();
  _exit(0);
}

bool ReadTarget(pid_t pid, uint64_t address, void* data, size_t size) {
  iovec local = {data, size};
  iovec remote = {reinterpret_cast<void*>(static_cast<uintptr_t>(address)), size};
  return process_vm_readv(pid, &local, 1, &remote, 1, 0) == static_cast<ssize_t>(size);
}

bool WriteTarget(pid_t pid, uint64_t address, const void* data, size_t size) {
  iovec local = {const_cast<void*>(data), size};
  iovec remote = {reinterpret_cast<void*>(static_cast<uintptr_t>(address)), size};
  return process_vm_writev(pid, &local, 1, &remote, 1, 0) == static_cast<ssize_t>(size);
}

long PeekWord(pid_t pid, uint64_t address) {
  errno = 0;
  long word = ptrace(PTRACE_PEEKDATA, pid, address, nullptr);
  EXPECT_EQ(errno, 0);
  return word;
}

void PokeWord(pid_t pid, uint64_t address, long word) {
  ASSERT_EQ(ptrace(PTRACE_POKEDATA, pid, address, word), 0);
}

int Wait(pid_t pid, int* status) {
  int result;
  do {
    result = waitpid(pid, status, 0);
  } while (result < 0 && errno == EINTR);
  return result;
}

struct ChildGuard {
  explicit ChildGuard(pid_t value) : pid(value) {}
  ~ChildGuard() {
    if (pid > 0) {
      if (kill(pid, SIGKILL) == 0 || errno != ESRCH) {
        int status;
        Wait(pid, &status);
      }
    }
  }
  pid_t pid;
};

struct Breakpoint {
  uint64_t address;
  long original = 0;
  bool armed = false;
};

void Arm(pid_t pid, Breakpoint* bp) {
  if (bp->armed) return;
  bp->original = PeekWord(pid, bp->address);
  PokeWord(pid, bp->address, (bp->original & ~0xffl) | 0xccl);
  bp->armed = true;
}

// Handles int3, restores and single-steps the original instruction, then rearms before resume.
void FinishBreakpoint(pid_t pid, Breakpoint* bp, const user_regs_struct& regs, ChildGuard* guard) {
  ASSERT_EQ(regs.rip, bp->address + 1);
  PokeWord(pid, bp->address, bp->original);
  bp->armed = false;
  user_regs_struct stepped = regs;
  stepped.rip = bp->address;
  ASSERT_EQ(ptrace(PTRACE_SETREGS, pid, nullptr, &stepped), 0);
  ASSERT_EQ(ptrace(PTRACE_SINGLESTEP, pid, nullptr, nullptr), 0);
  int status;
  ASSERT_EQ(Wait(pid, &status), pid);
  if (WIFEXITED(status) || WIFSIGNALED(status)) guard->pid = -1;
  ASSERT_TRUE(WIFSTOPPED(status));
  ASSERT_EQ(WSTOPSIG(status), SIGTRAP);
  Arm(pid, bp);
}

enum class SnapshotKind { kError, kLegacyOnly, kDescriptor };

SnapshotKind ReadSnapshot(pid_t pid, const SyntheticObject& object,
                          amd_codeobj_debug_event_t* state) {
  link_map map = {};
  if (!ReadTarget(pid, reinterpret_cast<uintptr_t>(&object.map), &map, sizeof(map)))
    return SnapshotKind::kError;
  if (map.l_ld == nullptr) return SnapshotKind::kLegacyOnly;
  amd_codeobj_debug_event_t copied = {};
  if (!ReadTarget(pid, reinterpret_cast<uintptr_t>(map.l_ld), &copied, sizeof(copied)))
    return SnapshotKind::kError;
  if (copied.magic != AMD_CODEOBJ_DEBUG_EVENT_MAGIC) return SnapshotKind::kLegacyOnly;
  if (amd_codeobj_debug_event_validate(&copied, sizeof(copied)) != 0) return SnapshotKind::kError;
  *state = copied;
  return SnapshotKind::kDescriptor;
}

struct ObservedEvent {
  amd_codeobj_debug_event_t event;
  std::vector<char> uri;
  std::vector<uint8_t> elf;
};

ObservedEvent CopyEvent(pid_t pid, uint64_t address) {
  ObservedEvent observed = {};
  if (!ReadTarget(pid, address, &observed.event, sizeof(observed.event)) ||
      amd_codeobj_debug_event_validate(&observed.event, sizeof(observed.event)) != 0) {
    observed.event.kind = AMD_CODEOBJ_DEBUG_EVENT_GAP;
    return observed;
  }
  if (observed.event.kind == AMD_CODEOBJ_DEBUG_EVENT_GAP) return observed;
  constexpr uint64_t kCollectorMaxUri = 1024 * 1024;
  constexpr uint64_t kCollectorMaxElf = 64 * 1024 * 1024;
  if (observed.event.uri_length > kCollectorMaxUri) {
    observed.event.kind = AMD_CODEOBJ_DEBUG_EVENT_GAP;
    return observed;
  }
  observed.uri.resize(observed.event.uri_length + 1);
  if (!ReadTarget(pid, observed.event.uri_address, observed.uri.data(), observed.uri.size()) ||
      !codeobj_debug_test::CopiedUriValid(observed.uri.data(), observed.event.uri_length)) {
    observed.event.kind = AMD_CODEOBJ_DEBUG_EVENT_GAP;
    return observed;
  }
  if (observed.event.flags & AMD_CODEOBJ_DEBUG_EVENT_FLAG_ELF) {
    if (observed.event.elf_size > kCollectorMaxElf) {
      observed.event.kind = AMD_CODEOBJ_DEBUG_EVENT_GAP;
      return observed;
    }
    observed.elf.resize(observed.event.elf_size);
    if (!ReadTarget(pid, observed.event.elf_address, observed.elf.data(), observed.elf.size())) {
      observed.event.kind = AMD_CODEOBJ_DEBUG_EVENT_GAP;
      return observed;
    }
  }
  return observed;
}

TEST(CodeObjectDebugPtrace, LoadPublishUnloadAndLegacyFallback) {
  ASSERT_EQ(dlsym(RTLD_DEFAULT, "_amdgpu_codeobj_debug_event"),
            reinterpret_cast<void*>(&_amdgpu_codeobj_debug_event));
  pid_t pid = fork();
  ASSERT_GE(pid, 0);
  if (pid == 0) ChildMain();
  ChildGuard guard(pid);
  Breakpoint legacy{reinterpret_cast<uintptr_t>(&_loader_debug_state)};
  Breakpoint dedicated{reinterpret_cast<uintptr_t>(&_amdgpu_codeobj_debug_event)};
  Consumer consumer;
  int legacy_events = 0;
  int publish_events = 0;
  int load_events = 0;
  int unload_events = 0;
  int status;
  ASSERT_EQ(Wait(pid, &status), pid);
  if (WIFEXITED(status) || WIFSIGNALED(status)) guard.pid = -1;
  ASSERT_TRUE(WIFSTOPPED(status));
  Arm(pid, &legacy);  // Deliberately leave dedicated unarmed for LOAD-before-attach.

  for (int stop = 0; stop < 12; ++stop) {
    ASSERT_EQ(ptrace(PTRACE_CONT, pid, nullptr, nullptr), 0);
    ASSERT_EQ(Wait(pid, &status), pid);
    if (WIFEXITED(status) || WIFSIGNALED(status)) {
      guard.pid = -1;
      break;
    }
    ASSERT_TRUE(WIFSTOPPED(status));
    if (WSTOPSIG(status) == SIGSTOP) {
      Arm(pid, &dedicated);  // Arm before baseline and before any subsequent resume.
      ASSERT_EQ(consumer.BeginAttach(true, true, true, false), AttachResult::kComplete);
      amd_codeobj_debug_event_t baseline;
      ASSERT_EQ(ReadSnapshot(pid, baseline_object, &baseline), SnapshotKind::kDescriptor);
      EXPECT_EQ(baseline.load_id, 3u);
      EXPECT_EQ(baseline.agent_handle, 0x3333u);
      EXPECT_EQ(baseline.executable_handle, 0xccccu);
      EXPECT_EQ(baseline.elf_size, baseline_object.elf.size());
      EXPECT_TRUE(consumer.AddBaseline(baseline));
      continue;
    }
    ASSERT_EQ(WSTOPSIG(status), SIGTRAP);
    user_regs_struct regs;
    ASSERT_EQ(ptrace(PTRACE_GETREGS, pid, nullptr, &regs), 0);
    if (regs.rip == legacy.address + 1) {
      ++legacy_events;  // No argument is read: legacy calls remain separate null notifications.
      FinishBreakpoint(pid, &legacy, regs, &guard);
      continue;
    }
    ASSERT_EQ(regs.rip, dedicated.address + 1);
    ObservedEvent observed = CopyEvent(pid, regs.rdi);
    ASSERT_NE(observed.event.kind, AMD_CODEOBJ_DEBUG_EVENT_GAP);
    ASSERT_TRUE(consumer.OnEvent(observed.event));
    if (observed.event.kind == AMD_CODEOBJ_DEBUG_EVENT_PUBLISH) {
      ++publish_events;
      EXPECT_EQ(observed.event.load_id, 1u);
      EXPECT_TRUE(consumer.Published(observed.event.load_id));
      EXPECT_TRUE(observed.elf.empty());
      EXPECT_STREQ(observed.uri.data(), "memory://synthetic/1");

      amd_codeobj_debug_event_t state;
      ASSERT_EQ(ReadSnapshot(pid, first_object, &state), SnapshotKind::kDescriptor);
      EXPECT_TRUE(consumer.AddBaseline(state));  // Duplicate baseline/PUBLISH is an upsert.
      EXPECT_EQ(state.agent_handle, 0x1111u);
      EXPECT_EQ(state.executable_handle, 0xaaaau);
      EXPECT_EQ(state.elf_size, first_object.elf.size());

      uint64_t address = reinterpret_cast<uintptr_t>(&first_object.state.magic);
      uint64_t magic = state.magic;
      uint64_t zero = 0;
      ASSERT_TRUE(WriteTarget(pid, address, &zero, sizeof(zero)));
      EXPECT_EQ(ReadSnapshot(pid, first_object, &state), SnapshotKind::kLegacyOnly);
      ASSERT_TRUE(WriteTarget(pid, address, &magic, sizeof(magic)));
      address = reinterpret_cast<uintptr_t>(&first_object.map.l_ld);
      ASSERT_TRUE(WriteTarget(pid, address, &zero, sizeof(zero)));
      EXPECT_EQ(ReadSnapshot(pid, first_object, &state), SnapshotKind::kLegacyOnly);
      auto* l_ld = reinterpret_cast<decltype(first_object.map.l_ld)>(&first_object.state);
      ASSERT_TRUE(WriteTarget(pid, address, &l_ld, sizeof(l_ld)));
      auto* bad_l_ld = reinterpret_cast<decltype(first_object.map.l_ld)>(uintptr_t{1});
      ASSERT_TRUE(WriteTarget(pid, address, &bad_l_ld, sizeof(bad_l_ld)));
      EXPECT_EQ(ReadSnapshot(pid, first_object, &state), SnapshotKind::kError);
      ASSERT_TRUE(WriteTarget(pid, address, &l_ld, sizeof(l_ld)));
      // A snapshot requested while stopped inside a marker is ambiguous and must retry.
      EXPECT_EQ(consumer.BeginAttach(true, true, true, true), AttachResult::kRetry);
    } else if (observed.event.kind == AMD_CODEOBJ_DEBUG_EVENT_LOAD) {
      ++load_events;
      EXPECT_EQ(observed.event.load_id, 2u);
      EXPECT_EQ(observed.event.agent_handle, 0x2222u);
      EXPECT_EQ(observed.event.executable_handle, 0xbbbbu);
      EXPECT_EQ(observed.event.load_base, 0x720000u);
      EXPECT_EQ(observed.event.load_size, 0x4000u);
      ASSERT_EQ(observed.elf.size(), second_object.elf.size());
      for (size_t i = 0; i < observed.elf.size(); ++i) {
        const uint8_t expected =
            i < 4 ? std::array<uint8_t, 4>{0x7f, 'E', 'L', 'F'}[i] : static_cast<uint8_t>(i);
        EXPECT_EQ(observed.elf[i], expected);
      }
    } else {
      ASSERT_EQ(observed.event.kind, AMD_CODEOBJ_DEBUG_EVENT_UNLOAD);
      ++unload_events;
      EXPECT_TRUE(observed.elf.empty());
      EXPECT_TRUE(consumer.Unloaded(observed.event.load_id));
    }
    FinishBreakpoint(pid, &dedicated, regs, &guard);
  }
  ASSERT_TRUE(WIFEXITED(status));
  EXPECT_EQ(WEXITSTATUS(status), 0);
  EXPECT_EQ(legacy_events, 4);
  EXPECT_EQ(publish_events, 1);
  EXPECT_EQ(load_events, 1);
  EXPECT_EQ(unload_events, 3);
  EXPECT_TRUE(consumer.Unloaded(1));
  EXPECT_TRUE(consumer.Unloaded(2));
  EXPECT_TRUE(consumer.Unloaded(3));
  EXPECT_FALSE(consumer.gap());
  guard.pid = -1;
}

}  // namespace
