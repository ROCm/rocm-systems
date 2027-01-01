/*
Copyright © Advanced Micro Devices, Inc., or its affiliates.
SPDX-License-Identifier: MIT
*/

// Draft real-HSA event target, not an all-stop/concurrent-consumer test. Before GPU execution it
// needs all-thread seize/interrupt and exclusion of other threads during int3 single-step.

#include <dlfcn.h>
#include <errno.h>
#include <fcntl.h>
#include <link.h>
#include <signal.h>
#include <sys/ptrace.h>
#include <sys/uio.h>
#include <sys/user.h>
#include <sys/wait.h>
#include <unistd.h>

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

#include "codeobj_debug_consumer.h"
#include "gtest/gtest.h"
#include "hsa.h"
#include "inc/amd_hsa_codeobj_debug_event.h"

extern "C" r_debug _amdgpu_r_debug;

namespace {

const char* fixture_path;

hsa_status_t FindGpu(hsa_agent_t agent, void* data) {
  hsa_device_type_t type{};
  if (hsa_agent_get_info(agent, HSA_AGENT_INFO_DEVICE, &type) != HSA_STATUS_SUCCESS)
    return HSA_STATUS_ERROR;
  if (type == HSA_DEVICE_TYPE_GPU) {
    *static_cast<hsa_agent_t*>(data) = agent;
    return HSA_STATUS_INFO_BREAK;
  }
  return HSA_STATUS_SUCCESS;
}

void CheckChild(hsa_status_t status, int code) {
  if (status != HSA_STATUS_SUCCESS) _exit(code);
}

[[noreturn]] void ChildMain() {
  if (ptrace(PTRACE_TRACEME, 0, nullptr, nullptr) != 0) _exit(90);
  raise(SIGSTOP);
  CheckChild(hsa_init(), 91);
  hsa_agent_t gpu{};
  const hsa_status_t iterate_status = hsa_iterate_agents(FindGpu, &gpu);
  if (iterate_status != HSA_STATUS_INFO_BREAK && iterate_status != HSA_STATUS_SUCCESS) _exit(92);
  if (gpu.handle == 0) _exit(93);
  int fd = open(fixture_path, O_RDONLY | O_CLOEXEC);
  if (fd < 0) _exit(94);
  hsa_code_object_reader_t reader{};
  CheckChild(hsa_code_object_reader_create_from_file(fd, &reader), 95);

  hsa_executable_t first{};
  CheckChild(hsa_executable_create_alt(HSA_PROFILE_FULL, HSA_DEFAULT_FLOAT_ROUNDING_MODE_DEFAULT,
                                       nullptr, &first),
             96);
  // LOAD precedes marker arming. The reader and fd stay alive through both executable lifetimes.
  CheckChild(hsa_executable_load_agent_code_object(first, gpu, reader, nullptr, nullptr), 97);
  raise(SIGSTOP);
  CheckChild(hsa_executable_freeze(first, nullptr), 98);
  raise(SIGSTOP);

  hsa_executable_t second{};
  CheckChild(hsa_executable_create_alt(HSA_PROFILE_FULL, HSA_DEFAULT_FLOAT_ROUNDING_MODE_DEFAULT,
                                       nullptr, &second),
             99);
  CheckChild(hsa_executable_load_agent_code_object(second, gpu, reader, nullptr, nullptr), 100);
  CheckChild(hsa_executable_destroy(second), 101);  // Legal UNLOAD without PUBLISH.
  CheckChild(hsa_executable_destroy(first), 102);
  CheckChild(hsa_code_object_reader_destroy(reader), 103);
  if (close(fd) != 0) _exit(104);
  CheckChild(hsa_shut_down(), 105);
  _exit(0);
}

bool ReadTarget(pid_t pid, uint64_t address, void* data, size_t size) {
  iovec local{data, size};
  iovec remote{reinterpret_cast<void*>(static_cast<uintptr_t>(address)), size};
  return process_vm_readv(pid, &local, 1, &remote, 1, 0) == static_cast<ssize_t>(size);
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
  long original;
};

long PeekWord(pid_t pid, uint64_t address) {
  errno = 0;
  long word = ptrace(PTRACE_PEEKDATA, pid, address, nullptr);
  EXPECT_EQ(errno, 0);
  return word;
}

void Arm(pid_t pid, Breakpoint* bp) {
  bp->original = PeekWord(pid, bp->address);
  ASSERT_EQ(ptrace(PTRACE_POKEDATA, pid, bp->address, (bp->original & ~0xffl) | 0xccl), 0);
}

void FinishBreakpoint(pid_t pid, Breakpoint bp, const user_regs_struct& regs, ChildGuard* guard) {
  ASSERT_EQ(regs.rip, bp.address + 1);
  ASSERT_EQ(ptrace(PTRACE_POKEDATA, pid, bp.address, bp.original), 0);
  user_regs_struct stepped = regs;
  stepped.rip = bp.address;
  ASSERT_EQ(ptrace(PTRACE_SETREGS, pid, nullptr, &stepped), 0);
  ASSERT_EQ(ptrace(PTRACE_SINGLESTEP, pid, nullptr, nullptr), 0);
  int status;
  ASSERT_EQ(Wait(pid, &status), pid);
  if (WIFEXITED(status) || WIFSIGNALED(status)) guard->pid = -1;
  ASSERT_TRUE(WIFSTOPPED(status));
  ASSERT_EQ(WSTOPSIG(status), SIGTRAP);
  Arm(pid, &bp);
}

struct CopiedEvent {
  amd_codeobj_debug_event_t event = {};
  std::vector<char> uri;
  std::vector<uint8_t> elf;
  bool valid = false;
};

CopiedEvent CopyEvent(pid_t pid, uint64_t address) {
  CopiedEvent copy;
  if (!ReadTarget(pid, address, &copy.event, sizeof(copy.event)) ||
      amd_codeobj_debug_event_validate(&copy.event, sizeof(copy.event)) != 0)
    return copy;
  if (copy.event.kind == AMD_CODEOBJ_DEBUG_EVENT_GAP) {
    copy.valid = true;
    return copy;
  }
  constexpr uint64_t kMaxUri = 1024 * 1024;
  constexpr uint64_t kMaxElf = 64 * 1024 * 1024;
  if (copy.event.uri_length > kMaxUri) return copy;
  copy.uri.resize(copy.event.uri_length + 1);
  if (!ReadTarget(pid, copy.event.uri_address, copy.uri.data(), copy.uri.size()) ||
      !codeobj_debug_test::CopiedUriValid(copy.uri.data(), copy.event.uri_length))
    return copy;
  if (copy.event.flags & AMD_CODEOBJ_DEBUG_EVENT_FLAG_ELF) {
    if (copy.event.elf_size > kMaxElf) return copy;
    copy.elf.resize(copy.event.elf_size);
    if (!ReadTarget(pid, copy.event.elf_address, copy.elf.data(), copy.elf.size())) return copy;
  }
  copy.valid = true;
  return copy;
}

TEST(CodeObjectDebugGpuPtrace, RealHsaLoadFreezeDestroy) {
  ASSERT_NE(fixture_path, nullptr);
  void* marker = dlsym(RTLD_DEFAULT, "_amdgpu_codeobj_debug_event");
  ASSERT_NE(marker, nullptr) << "modified hsa-runtime with the experimental export is required";
  FILE* input = fopen(fixture_path, "rb");
  ASSERT_NE(input, nullptr);
  std::vector<uint8_t> fixture;
  uint8_t buffer[4096];
  size_t bytes;
  while ((bytes = fread(buffer, 1, sizeof(buffer), input)) != 0)
    fixture.insert(fixture.end(), buffer, buffer + bytes);
  ASSERT_EQ(ferror(input), 0);
  ASSERT_EQ(fclose(input), 0);
  ASSERT_GT(fixture.size(), 64u);

  pid_t pid = fork();
  ASSERT_GE(pid, 0);
  if (pid == 0) ChildMain();
  ChildGuard guard(pid);
  codeobj_debug_test::Consumer consumer;
  Breakpoint dedicated{reinterpret_cast<uintptr_t>(marker), 0};
  Breakpoint legacy{0, 0};
  bool armed = false;
  uint64_t first_id = 0;
  uint64_t second_id = 0;
  int legacy_events = 0;
  int publish_events = 0;
  int load_events = 0;
  int unload_events = 0;
  int sigstops = 1;
  int status;
  ASSERT_EQ(Wait(pid, &status), pid);
  if (WIFEXITED(status) || WIFSIGNALED(status)) guard.pid = -1;
  ASSERT_TRUE(WIFSTOPPED(status));
  ASSERT_EQ(WSTOPSIG(status), SIGSTOP);

  for (int stop = 0; stop < 24; ++stop) {
    ASSERT_EQ(ptrace(PTRACE_CONT, pid, nullptr, nullptr), 0);
    ASSERT_EQ(Wait(pid, &status), pid);
    if (WIFEXITED(status) || WIFSIGNALED(status)) {
      guard.pid = -1;
      break;
    }
    ASSERT_TRUE(WIFSTOPPED(status));
    if (WSTOPSIG(status) == SIGSTOP) {
      ++sigstops;
      if (sigstops == 2) {
        r_debug debug;
        ASSERT_TRUE(
            ReadTarget(pid, reinterpret_cast<uintptr_t>(&_amdgpu_r_debug), &debug, sizeof(debug)));
        legacy.address = debug.r_brk;
        ASSERT_NE(legacy.address, 0u);
        Arm(pid, &dedicated);
        Arm(pid, &legacy);
        armed = true;
        // Main-pid stopping only sequences marker arming; it is not an all-thread baseline.
      } else if (sigstops == 3) {
        ASSERT_NE(first_id, 0u);
      }
      continue;
    }
    ASSERT_EQ(WSTOPSIG(status), SIGTRAP);
    ASSERT_TRUE(armed);
    user_regs_struct regs;
    ASSERT_EQ(ptrace(PTRACE_GETREGS, pid, nullptr, &regs), 0);
    if (regs.rip == legacy.address + 1) {
      ++legacy_events;
      FinishBreakpoint(pid, legacy, regs, &guard);
      continue;
    }
    ASSERT_EQ(regs.rip, dedicated.address + 1);
    CopiedEvent copy = CopyEvent(pid, regs.rdi);
    ASSERT_TRUE(copy.valid);
    ASSERT_TRUE(consumer.OnEvent(copy.event));
    if (copy.event.kind == AMD_CODEOBJ_DEBUG_EVENT_PUBLISH) {
      ++publish_events;
      first_id = copy.event.load_id;
      EXPECT_NE(first_id, 0u);
      EXPECT_EQ(copy.event.flags & AMD_CODEOBJ_DEBUG_EVENT_FLAG_ELF, 0u);
      EXPECT_FALSE(copy.uri.empty());
      EXPECT_TRUE(consumer.Published(first_id));
    } else if (copy.event.kind == AMD_CODEOBJ_DEBUG_EVENT_LOAD) {
      ++load_events;
      second_id = copy.event.load_id;
      EXPECT_NE(second_id, first_id);
      EXPECT_NE(copy.event.executable_handle, 0u);
      ASSERT_EQ(copy.elf.size(), fixture.size());
      EXPECT_EQ(memcmp(copy.elf.data(), fixture.data(), fixture.size()), 0);
    } else {
      ASSERT_EQ(copy.event.kind, AMD_CODEOBJ_DEBUG_EVENT_UNLOAD);
      ++unload_events;
      EXPECT_TRUE(copy.elf.empty());
      EXPECT_TRUE(consumer.Unloaded(copy.event.load_id));
      if (unload_events == 1) {
        EXPECT_EQ(copy.event.load_id, second_id);
      }
      if (unload_events == 2) {
        EXPECT_EQ(copy.event.load_id, first_id);
      }
    }
    FinishBreakpoint(pid, dedicated, regs, &guard);
  }
  ASSERT_TRUE(WIFEXITED(status));
  EXPECT_EQ(WEXITSTATUS(status), 0);
  EXPECT_EQ(sigstops, 3);
  // Existing code emits DELETE/CONSISTENT for every destroy, even an unfrozen executable.
  EXPECT_EQ(legacy_events, 6);  // Freeze ADD/CONSISTENT plus two pairs for the two destroys.
  EXPECT_EQ(publish_events, 1);
  EXPECT_EQ(load_events, 1);
  EXPECT_EQ(unload_events, 2);
  EXPECT_NE(first_id, 0u);
  EXPECT_NE(second_id, 0u);
  EXPECT_TRUE(consumer.Unloaded(first_id));
  EXPECT_TRUE(consumer.Unloaded(second_id));
  EXPECT_FALSE(consumer.gap());
  guard.pid = -1;
}

}  // namespace

int main(int argc, char** argv) {
  if (argc != 2) {
    std::fprintf(stderr, "usage: %s <gfx1201.hsaco>\n", argv[0]);
    return 2;
  }
  fixture_path = argv[1];
  testing::InitGoogleTest(&argc, argv);
  return RUN_ALL_TESTS();
}
