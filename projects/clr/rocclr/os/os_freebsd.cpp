/*
 * Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
 *
 * SPDX-License-Identifier: MIT
 */

// FreeBSD parts of the POSIX OS layer. The shared code is in os_posix.cpp.

#include "os/os.hpp"
#include "os/os_posix.hpp"
#include "utils/debug.hpp"

#include <sys/types.h>
#include <sys/cpuset.h>
#include <sys/sysctl.h>
#include <sys/user.h>  // struct kinfo_vmentry
#include <errno.h>
#include <libgen.h>
#include <pthread.h>
#include <pthread_np.h>
#include <sched.h>
#include <unistd.h>

#include <algorithm>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

namespace amd {

// FreeBSD has no raw affinity syscalls, only libc's sched_{get,set}affinity(), and its kernel
// rejects masks smaller than its own cpuset_t, so the mask goes through a full cpuset_t.
int GetAffinityMask(size_t size, void* mask) {
  cpuset_t set;
  CPU_ZERO(&set);
  if (sched_getaffinity(0, sizeof(set), &set) != 0) {
    return -1;
  }
  std::memcpy(mask, &set, std::min(size, sizeof(set)));
  return 0;
}

int SetAffinityMask(size_t size, const void* mask) {
  cpuset_t set;
  CPU_ZERO(&set);
  std::memcpy(&set, mask, std::min(size, sizeof(set)));
  return sched_setaffinity(0, sizeof(set), &set);
}

// Unlike Linux's pthread_getattr_np(), pthread_attr_get_np() needs an initialized attr.
int GetThreadAttributes(pthread_t thread, pthread_attr_t* attr) {
  const int err = ::pthread_attr_init(attr);
  return err != 0 ? err : ::pthread_attr_get_np(thread, attr);
}

#if defined(ATI_ARCH_X86)
address GetInstructionPointer(const ucontext_t* uc) { return (address)uc->uc_mcontext.mc_rip; }

void SetInstructionPointer(ucontext_t* uc, address ip) { uc->uc_mcontext.mc_rip = (register_t)ip; }
#endif

void Os::setCurrentThreadName(const char* name) { ::pthread_setname_np(::pthread_self(), name); }

size_t Os::getPhysicalMemSize() {
  unsigned long physmem = 0;
  size_t len = sizeof(physmem);
  if (sysctlbyname("hw.physmem", &physmem, &len, nullptr, 0) != 0) {
    return 0;
  }
  return (size_t)physmem;
}

void Os::getAppPathAndFileName(std::string& appName, std::string& appPathAndName) {
  std::unique_ptr<char[]> buff(new char[FILE_PATH_MAX_LENGTH]());

  int mib[4] = {CTL_KERN, KERN_PROC, KERN_PROC_PATHNAME, -1};
  size_t len = FILE_PATH_MAX_LENGTH - 1;
  if (sysctl(mib, 4, buff.get(), &len, nullptr, 0) == 0 && buff[0] != '\0') {
    // Get filename without path and extension.
    appName = std::string(basename(buff.get()));
    appPathAndName = std::string(buff.get());
  } else {
    appName = "";
    appPathAndName = "";
  }
}

// FreeBSD has no /proc/self/maps; the kern.proc.vmmap sysctl lists the same mappings.
bool amd::Os::FindFileNameFromAddress(const void* image, std::string* fname_ptr,
                                      size_t* foffset_ptr) {
  int mib[4] = {CTL_KERN, KERN_PROC, KERN_PROC_VMMAP, (int)getpid()};
  std::vector<char> buf;
  size_t len = 0;
  // The map can grow between sizing the buffer and filling it, which fails with ENOMEM; size it
  // again and retry a few times.
  for (int attempt = 0;; attempt++) {
    if (sysctl(mib, 4, nullptr, &len, nullptr, 0) != 0) {
      return false;
    }
    len = len * 4 / 3;
    buf.resize(len);
    if (sysctl(mib, 4, buf.data(), &len, nullptr, 0) == 0) {
      break;
    }
    if (errno != ENOMEM || attempt == 3) {
      return false;
    }
  }

  const uintptr_t address = reinterpret_cast<uintptr_t>(image);
  for (size_t off = 0; off < len;) {
    const auto* kve = reinterpret_cast<const struct kinfo_vmentry*>(&buf[off]);
    if (kve->kve_structsize == 0) {
      break;
    }
    if (address >= kve->kve_start && address < kve->kve_end) {
      if (kve->kve_type != KVME_TYPE_VNODE || kve->kve_path[0] == '\0') {
        return false;
      }
      *fname_ptr = kve->kve_path;
      *foffset_ptr = kve->kve_offset + address - kve->kve_start;
      return true;
    }
    off += kve->kve_structsize;
  }
  return false;
}

namespace numa {

// ================================================================================================
// FreeBSD has no getcpu(): find the memory domain whose CPU set contains the CPU this thread is
// running on.
uint32_t getCurrentNumaNode() {
  const int cpu = sched_getcpu();
  int ndomains = 0;
  size_t len = sizeof(ndomains);
  if (cpu < 0 || sysctlbyname("vm.ndomains", &ndomains, &len, nullptr, 0) != 0) {
    return static_cast<uint32_t>(-1);
  }
  for (int domain = 0; domain < ndomains; domain++) {
    cpuset_t cpus;
    if (cpuset_getaffinity(CPU_LEVEL_WHICH, CPU_WHICH_DOMAIN, domain, sizeof(cpus), &cpus) == 0 &&
        CPU_ISSET(cpu, &cpus)) {
      return static_cast<uint32_t>(domain);
    }
  }
  return static_cast<uint32_t>(-1);
}

// ================================================================================================
// FreeBSD has no get_mempolicy(): report the default policy.
bool NumaPolicy::GetMemPolicy() {
  policy_ = Policy::kDefault;
  return true;
}

}  // namespace numa

}  // namespace amd
