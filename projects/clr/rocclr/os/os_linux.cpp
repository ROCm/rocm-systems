/*
 * Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
 *
 * SPDX-License-Identifier: MIT
 */

// Linux parts of the POSIX OS layer. The shared code is in os_posix.cpp.

#include "os/os.hpp"
#include "os/os_posix.hpp"
#include "utils/debug.hpp"

#include <pthread.h>
#include <sys/prctl.h>
#include <sys/syscall.h>
#include <sys/sysinfo.h>
#include <unistd.h>

#include <cstring>  // GNU basename()
#include <fstream>
#include <memory>
#include <sstream>
#include <string>

namespace amd {

int GetAffinityMask(size_t size, void* mask) {
  return syscall(__NR_sched_getaffinity, 0, size, mask) < 0 ? -1 : 0;
}

int SetAffinityMask(size_t size, const void* mask) {
  return syscall(__NR_sched_setaffinity, 0, size, mask) < 0 ? -1 : 0;
}

int GetThreadAttributes(pthread_t thread, pthread_attr_t* attr) {
  return ::pthread_getattr_np(thread, attr);
}

#if defined(ATI_ARCH_X86)
address GetInstructionPointer(const ucontext_t* uc) {
  return (address)uc->uc_mcontext.gregs[LP64_SWITCH(REG_EIP, REG_RIP)];
}

void SetInstructionPointer(ucontext_t* uc, address ip) {
  uc->uc_mcontext.gregs[LP64_SWITCH(REG_EIP, REG_RIP)] = (greg_t)ip;
}
#endif

void Os::setCurrentThreadName(const char* name) { ::prctl(PR_SET_NAME, name); }

size_t Os::getPhysicalMemSize() {
  struct ::sysinfo si;

  if (::sysinfo(&si) != 0) {
    return 0;
  }

  if (si.mem_unit == 0) {
    // Linux kernels prior to 2.3.23 return sizes in bytes.
    si.mem_unit = 1;
  }

  return (size_t)si.totalram * si.mem_unit;
}

void Os::getAppPathAndFileName(std::string& appName, std::string& appPathAndName) {
  std::unique_ptr<char[]> buff(new char[FILE_PATH_MAX_LENGTH]());

  if (readlink("/proc/self/exe", buff.get(), FILE_PATH_MAX_LENGTH) > 0) {
    // Get filename without path and extension.
    appName = std::string(basename(buff.get()));
    appPathAndName = std::string(buff.get());
  } else {
    appName = "";
    appPathAndName = "";
  }
  return;
}

bool amd::Os::FindFileNameFromAddress(const void* image, std::string* fname_ptr,
                                      size_t* foffset_ptr) {
  // Get the list of mapped file list
  bool ret_value = false;
  std::ifstream proc_maps;
  proc_maps.open("/proc/self/maps", std::ifstream::in);
  if (!proc_maps.is_open() || !proc_maps.good()) {
    return ret_value;
  }

  // For every line on the list map find out low, high address
  std::string line;
  while (std::getline(proc_maps, line)) {
    char dash;
    std::stringstream tokens(line);
    uintptr_t low_address, high_address;
    tokens >> std::hex >> low_address >> std::dec >> dash >> std::hex >> high_address >> std::dec;
    if (dash != '-') {
      continue;
    }

    // If address is > low_address and < high_address, then this
    // is the mapped file. Get the URI path and offset.
    uintptr_t address = reinterpret_cast<uintptr_t>(image);
    if ((address >= low_address) && (address < high_address)) {
      std::string permissions, device, uri_file_path;
      size_t offset;
      uint64_t inode;
      tokens >> permissions >> std::hex >> offset >> std::dec >> device >> inode;
      std::getline(tokens >> std::ws, uri_file_path);

      if (inode == 0 || uri_file_path.empty()) {
        return ret_value;
      }

      *fname_ptr = uri_file_path;
      *foffset_ptr = offset + address - low_address;
      ret_value = true;
      break;
    }
  }

  return ret_value;
}

namespace numa {

// ================================================================================================
uint32_t getCurrentNumaNode() {
  unsigned cpu, node;
  if (syscall(__NR_getcpu, &cpu, &node, nullptr) < 0) {
    return static_cast<uint32_t>(-1);
  }
  return static_cast<uint32_t>(node);
}

// ================================================================================================
bool NumaPolicy::GetMemPolicy() {
  int policy = 0;
  if (syscall(__NR_get_mempolicy, &policy, node_map_.data(), node_map_.size() * kBitsPerUInt64,
              nullptr, 0) < 0) {
    ClPrint(amd::LOG_DEBUG, amd::LOG_RESOURCE,
            "syscall(__NR_get_mempolicy, size=%zu) failed to query policy",
            node_map_.size() * kBitsPerUInt64);
    return false;
  }
  if (policy < static_cast<int>(Policy::kDefault) || policy > static_cast<int>(Policy::kMax)) {
    ClPrint(amd::LOG_DEBUG, amd::LOG_RESOURCE,
            "syscall(__NR_get_mempolicy) returned wrong policy %d", policy);
    return false;
  }
  policy_ = static_cast<Policy>(policy);
  return true;
}

}  // namespace numa

}  // namespace amd
