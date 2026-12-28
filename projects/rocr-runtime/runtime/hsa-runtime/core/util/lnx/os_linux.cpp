////////////////////////////////////////////////////////////////////////////////
//
// The University of Illinois/NCSA
// Open Source License (NCSA)
//
// Copyright (c) 2014-2025, Advanced Micro Devices, Inc. All rights reserved.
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
// deal with the Software without restriction, including without limitation
// the rights to use, copy, modify, merge, publish, distribute, sublicense,
// and/or sell copies of the Software, and to permit persons to whom the
// Software is furnished to do so, subject to the following conditions:
//
//  - Redistributions of source code must retain the above copyright notice,
//    this list of conditions and the following disclaimers.
//  - Redistributions in binary form must reproduce the above copyright
//    notice, this list of conditions and the following disclaimers in
//    the documentation and/or other materials provided with the distribution.
//  - Neither the names of Advanced Micro Devices, Inc,
//    nor the names of its contributors may be used to endorse or promote
//    products derived from this Software without specific prior written
//    permission.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL
// THE CONTRIBUTORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR
// OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE,
// ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER
// DEALINGS WITH THE SOFTWARE.
//
////////////////////////////////////////////////////////////////////////////////

#ifdef __linux__
#include "core/util/os.h"
#include "core/util/utils.h"

#include <link.h>
#include <dlfcn.h>
#include <pthread.h>
#include <limits.h>
#include <sched.h>
#include <sys/sysinfo.h>
#include <sys/time.h>
#include <sys/utsname.h>
#include <unistd.h>
#include <errno.h>
#include <cassert>
#include <cstddef>
#include <cstdlib>
#include <cstring>
#include <atomic>
#include <memory>
#include <string>
#include <string_view>
#include <utility>
#include <semaphore.h>
#include "core/inc/runtime.h"
#include <sys/mman.h>
#include <sys/socket.h>
#include <sys/un.h>
#include <dirent.h>
#include <cstdio>
#if defined(__i386__) || defined(__x86_64__)
#include <cpuid.h>
#endif

// On most glibc ports, DT_STRTAB (and other DT_* pointers) observed via
// dl_iterate_phdr()'s dl_phdr_info are already relocated to an absolute
// runtime address by ld.so before the program starts, so no further
// adjustment by the load bias (dlpi_addr) is needed. This does NOT hold on
// riscv64: ld-linux-riscv64.so leaves DT_STRTAB link-time-relative, so it
// must still be added to dlpi_addr like on non-glibc (e.g. musl) libcs --
// verified empirically: reading via (ptr) alone segfaults immediately on
// riscv64 glibc, while (base)+(ptr) yields valid ELF string table content.
#if defined(__GLIBC__) && !defined(__riscv)
#define ABS_ADDR(base, ptr) (ptr)
#else
#define ABS_ADDR(base, ptr) ((base) + (ptr))
#endif

namespace rocr {
namespace os {

struct ThreadArgs {
  void* entry_args;
  ThreadEntry entry_function;
};

void* __stdcall ThreadTrampoline(void* arg) {
  ThreadArgs* ar = (ThreadArgs*)arg;
  ThreadEntry CallMe = ar->entry_function;
  void* Data = ar->entry_args;
  CallMe(Data);
  return nullptr;
}

// Parses a sysfs CPU list such as "0-55,112-167" into cpus.
static bool ReadCpuList(const std::string& path, cpu_set_t* cpus, size_t cpus_size) {
  FILE* file = fopen(path.c_str(), "r");
  if (file == nullptr) return false;
  MAKE_SCOPE_GUARD([&]() { fclose(file); });

  CPU_ZERO_S(cpus_size, cpus);
  unsigned first_cpu, last_cpu;
  int num_matched;
  while ((num_matched = fscanf(file, "%u-%u", &first_cpu, &last_cpu)) >= 1) {
    if (num_matched == 1) last_cpu = first_cpu;
    for (unsigned cpu = first_cpu; cpu <= last_cpu; cpu++) CPU_SET_S(cpu, cpus_size, cpus);
    if (fgetc(file) != ',') break;
  }
  return true;
}

// Adds to cpuset every CPU of each NUMA node the calling thread is allowed to run on, so helper
// threads stay in the NUMA domain(s) the application bound itself to. A caller that may run on
// every node therefore yields every CPU. Returns false if no CPU could be added, e.g. when the
// kernel has no NUMA support or the node topology in sysfs is unreadable.
static bool FillCpuSetFromCallerNumaNodes(cpu_set_t* cpuset, int cores) {
  // sched_getaffinity rejects masks smaller than the kernel's possible-CPU count, which can
  // exceed get_nprocs_conf().
  const int num_mask_cpus = Max(cores, CPU_SETSIZE);
  const size_t mask_size = CPU_ALLOC_SIZE(num_mask_cpus);
  cpu_set_t* caller_cpus = CPU_ALLOC(num_mask_cpus);
  cpu_set_t* node_cpus = CPU_ALLOC(num_mask_cpus);
  cpu_set_t* caller_node_cpus = CPU_ALLOC(num_mask_cpus);
  MAKE_SCOPE_GUARD([&]() {
    CPU_FREE(caller_cpus);
    CPU_FREE(node_cpus);
    CPU_FREE(caller_node_cpus);
  });
  if (caller_cpus == nullptr || node_cpus == nullptr || caller_node_cpus == nullptr) return false;

  if (sched_getaffinity(0, mask_size, caller_cpus) != 0) return false;

  const std::string node_root = "/sys/devices/system/node/";
  DIR* node_dir = opendir(node_root.c_str());
  if (node_dir == nullptr) return false;
  MAKE_SCOPE_GUARD([&]() { closedir(node_dir); });

  const size_t cpuset_size = CPU_ALLOC_SIZE(cores);
  while (dirent* entry = readdir(node_dir)) {
    unsigned node_id;
    if (sscanf(entry->d_name, "node%u", &node_id) != 1) continue;
    if (!ReadCpuList(node_root + entry->d_name + "/cpulist", node_cpus, mask_size)) continue;

    CPU_AND_S(mask_size, caller_node_cpus, node_cpus, caller_cpus);
    if (CPU_COUNT_S(mask_size, caller_node_cpus) == 0) continue;

    for (int cpu = 0; cpu < cores; cpu++) {
      if (CPU_ISSET_S(cpu, mask_size, node_cpus)) CPU_SET_S(cpu, cpuset_size, cpuset);
    }
  }
  return CPU_COUNT_S(cpuset_size, cpuset) != 0;
}

// Thread container allows multiple waits and separate close (destroy).
class os_thread {
 public:
  explicit os_thread(ThreadEntry function,
                      void* threadArgument,
                      uint stackSize,
                      int priority)
      : thread(0), lock(nullptr), state(RUNNING) {
    int err;
    lock = CreateMutex();
    if (lock == nullptr) return;

    args.entry_args = threadArgument;
    args.entry_function = function;

    pthread_attr_t attrib;
    err = pthread_attr_init(&attrib);
    if (err != 0) {
      fprintf(stderr, "pthread_attr_init failed: %s\n", strerror(err));
      return;
    }

    MAKE_SCOPE_GUARD([&]() {
      if (pthread_attr_destroy(&attrib))
        fprintf(stderr, "pthread_attr_destroy failed: %s\n", strerror(err));
    });

    if (stackSize != 0) {
      stackSize = Max(uint(PTHREAD_STACK_MIN), stackSize);
      stackSize = AlignUp(stackSize, 4096);
      err = pthread_attr_setstacksize(&attrib, stackSize);
      if (err != 0) {
        fprintf(stderr, "pthread_attr_setstacksize failed: %s\n", strerror(err));
        return;
      }
    }

    int cores = 0;
    cpu_set_t* cpuset = nullptr;

    if (core::Runtime::runtime_singleton_->flag().override_cpu_affinity()) {
      cores = get_nprocs_conf();
      cpuset = CPU_ALLOC(cores);
      if (cpuset == nullptr) {
        fprintf(stderr, "CPU_ALLOC failed: %s\n", strerror(errno));
        return;
      }
      CPU_ZERO_S(CPU_ALLOC_SIZE(cores), cpuset);
      if (!FillCpuSetFromCallerNumaNodes(cpuset, cores)) {
        for (int i = 0; i < cores; i++) {
          CPU_SET_S(i, CPU_ALLOC_SIZE(cores), cpuset);
        }
      }
#ifdef HAVE_PTHREAD_ATTR_SETAFFINITY_NP
      err = pthread_attr_setaffinity_np(&attrib, CPU_ALLOC_SIZE(cores), cpuset);
      CPU_FREE(cpuset);
      if (err != 0) {
        fprintf(stderr, "pthread_setaffinity_np failed: %s\n", strerror(err));
        return;
      }
#endif
    }

    do {
      err = pthread_create(&thread, &attrib, ThreadTrampoline, &args);
      if (!err) break;

      if (err != EINVAL || stackSize == 0) {
        fprintf(stderr, "pthread_create failed %d (%s)\n", errno, strerror(errno));
        thread = 0;
        return;
      }

      // Probably a stack size error since system limits can be different from PTHREAD_STACK_MIN
      // Attempt to grow the stack within reason.
      stackSize *= 2;
      if (pthread_attr_setstacksize(&attrib, stackSize)) {
        fprintf(stderr, "pthread_attr_setstacksize failed: %s\n", strerror(err));
        thread = 0;
        return;
      }
    } while (stackSize < 20 * 1024 * 1024);

#ifndef HAVE_PTHREAD_ATTR_SETAFFINITY_NP
    if (cores && cpuset) {
      err = pthread_setaffinity_np(thread, CPU_ALLOC_SIZE(cores), cpuset);
      CPU_FREE(cpuset);
      if (err != 0) {
        fprintf(stderr, "pthread_setaffinity_np failed: %s\n", strerror(err));
        thread = 0;
        return;
      }
    }
#endif
    struct sched_param param = {};
    if (priority != OS_THREAD_PRIORITY_DEFAULT) {
      int set_priority;
      int max_priority = sched_get_priority_max(SCHED_FIFO);

      if (priority == OS_THREAD_PRIORITY_MAX)
        set_priority = max_priority;
      else if (priority == OS_THREAD_PRIORITY_HIGH)
        set_priority = max_priority - 1;
      else if (priority > max_priority)
        set_priority = max_priority;
      else
        set_priority = priority;

      param.sched_priority = set_priority;
      if (pthread_setschedparam(thread, SCHED_FIFO, &param)) {
        fprintf(stderr, "pthread_setschedparam failed\n");
        return;
      }

      int policy = 0;
      if (pthread_getschedparam(thread, &policy, &param))
        fprintf(stderr, "pthread_getschedparam failed: %s\n", strerror(err));

      if (policy != SCHED_FIFO || param.sched_priority != set_priority)
        fprintf(stderr, "Failed to adjust thread priority (policy:%s requested:%d current:%d)\n",
                          policy == SCHED_FIFO ? "FIFO" :
                          policy == SCHED_OTHER ? "OTHER" :
                          policy == SCHED_RR ? "RR" : "Unknown",
                          set_priority, param.sched_priority);
    }
  }

  os_thread(os_thread&& rhs) {
    thread = rhs.thread;
    args = rhs.args;
    lock = rhs.lock;
    state = int(rhs.state);
    rhs.thread = 0;
    rhs.lock = nullptr;
  }

  os_thread(os_thread&) = delete;

  ~os_thread() {
    if (lock != nullptr) DestroyMutex(lock);
    if ((state == RUNNING) && (thread != 0)) {
      int err = pthread_detach(thread);
      if (err != 0) fprintf(stderr, "pthread_detach failed: %s\n", strerror(err));
    }
  }

  bool Valid() { return (lock != nullptr) && (thread != 0); }

  bool Wait() {
    if (state == FINISHED) return true;
    AcquireMutex(lock);
    if (state == FINISHED) {
      ReleaseMutex(lock);
      return true;
    }
    int err = pthread_join(thread, NULL);
    bool success = (err == 0);
    if (success) state = FINISHED;
    ReleaseMutex(lock);
    return success;
  }

 private:
  pthread_t thread;
  struct ThreadArgs args;
  Mutex lock;
  std::atomic<int> state;
  enum { FINISHED = 0, RUNNING = 1 };
};

static_assert(sizeof(LibHandle) == sizeof(void*), "OS abstraction size mismatch");
static_assert(sizeof(Semaphore) == sizeof(sem_t*), "OS abstraction size mismatch");
static_assert(sizeof(Mutex) == sizeof(pthread_mutex_t*), "OS abstraction size mismatch");
static_assert(sizeof(Thread) == sizeof(os_thread*), "OS abstraction size mismatch");

LibHandle LoadLib(std::string filename) {
  // RTLD_NODELETE keeps the library mapped even after dlclose.
  // This prevents crashes when the library has circular dependencies:
  // if libA loads libB, and libB links against libA, then dlclose(libB)
  // could unmap libA while libA's code is still executing.
  // With RTLD_NODELETE, dlclose decrements the refcount but does not
  // unmap the code pages or run destructors - those happen at process exit.
  int dlopen_flags = RTLD_LAZY;
#ifdef RTLD_NODELETE
  dlopen_flags |= RTLD_NODELETE;
#endif
  void* ret = dlopen(filename.c_str(), dlopen_flags);
  if (ret == nullptr) debug_print("LoadLib(%s) failed: %s\n", filename.c_str(), dlerror());
  return ret;
}

void* GetExportAddress(LibHandle lib, std::string export_name) {
  void* ret = dlsym(*(void**)&lib, export_name.c_str());

  // dlsym searches the given library and all the library's load dependencies.
  // Remaining code limits symbol lookup to only the library handle given.
  // This lookup pattern matches Windows.
  if (ret == NULL) return ret;

  link_map* map;
  int err = dlinfo(*(void**)&lib, RTLD_DI_LINKMAP, &map);
  if (err == -1) {
    fprintf(stderr, "dlinfo failed: %s\n", dlerror());
    return nullptr;
  }

  Dl_info info;
  err = dladdr(ret, &info);
  if (err == 0) {
    fprintf(stderr, "dladdr failed.\n");
    return nullptr;
  }

  if (strcmp(info.dli_fname, map->l_name) == 0) return ret;

  return NULL;
}

bool CloseLib(LibHandle lib) { return (dlclose(*(void**)&lib) == 0) ? true : false; }

/*
 * @brief Look for a symbol called "HSA_AMD_TOOL_PRIORITY" across all loaded
 * shared libraries, and if found, store the name of the library
 *
 * @param[in]: info A dl_phdr_info struct pointer, which contains information
 * about library's load address, header, and name.
 *
 * @param[in]: size integer size of dl_phdr_info struct
 *
 * @param[out]: data copy of the data argument to dl_phdr_iterate call
 *
 * @retval:: Return 0 on Success. If callback returns a non-zero value,
 * dl_iterate_phdr() will stop processing, even if there are unprocessed
 * shared objects.
 */

// Disable ASAN: dl_iterate_phdr pointers may reside outside ASAN's shadow
// mapped range as ASLR makes this non-deterministic across nodes/runs
#if defined(__has_attribute)
#if __has_attribute(no_sanitize)
__attribute__((no_sanitize("address")))
#endif
#endif
static int callback(struct dl_phdr_info* info, size_t size, void* data) {
  std::vector<std::string>* loadedToolsLib = (std::vector<std::string>*)data;
  assert(loadedToolsLib != nullptr);
  /*
   * Check if lib name is not empty and its not a "vdso.so" lib,
   * The vDSO is a special shared object file that is built into the Linux kernel.
   * It is not a regular shared library and thus does not have all the properties
   * of regular shared libraries. The way the vDSO is loaded and organized in memory
   * is different from regular shared libraries and it's not guaranteed that it
   * will have a specific segment or section. Hence its skipped.
   */

  if ((info) && (info->dlpi_name) && (info->dlpi_name[0] != '\0')) {
    std::string_view name(info->dlpi_name);
    if (name.find("vdso64.so") != std::string_view::npos || name.find("vdso.so") != std::string_view::npos) return 0;

    /*
     * Iterate through the program headers of the loaded lib and check for PT_DYNAMIC program
     * header. If the PT_DYNAMIC program header is found, use dlpi_addr and dlpi_phdr members
     * of dl_phdr_info struct to get the address of the dynamic section of the loaded
     * library in memory
     */

    for (int i = 0; i < info->dlpi_phnum; i++) {
      if (info->dlpi_phdr[i].p_type == PT_DYNAMIC) {
        Elf64_Dyn* dyn_section = (Elf64_Dyn*)(info->dlpi_addr + info->dlpi_phdr[i].p_vaddr);

        char* strings = nullptr;
        Elf64_Xword limit = 0;

        /*
         * The dynamic section is searched for DT_STRTAB (address of string table),
         * and DT_STRSZ (size of string table)
         * DT_NULL - Marks the end of the _DYNAMIC array
         */

        for (int j = 0;; j++) {
          if (dyn_section[j].d_tag == DT_NULL) break;

          if (dyn_section[j].d_tag == DT_STRTAB) strings = (char*)ABS_ADDR(info->dlpi_addr, dyn_section[j].d_un.d_ptr);

          if (dyn_section[j].d_tag == DT_STRSZ) limit = dyn_section[j].d_un.d_val;
        }

        if (strings == nullptr) debug_print("String table not found");

        /*
         * Hacky lookup, if string and symbol tables are found,
         * iterate through the strings in string table and check if
         * any string matches "HSA_AMD_TOOL_PRIORITY".
         * If yes, then add the name of the library to the vector of
         * lib names
         */
        if (strings != nullptr) {
          char* end = strings + limit;
          while (strings < end) {
            if (strcmp(strings, "HSA_AMD_TOOL_PRIORITY") == 0) {
              loadedToolsLib->push_back(info->dlpi_name);
              return 0;
            }
            strings += (strlen(strings) + 1);
          }
        }
      }
    }
  }
  return 0;
}

std::vector<LibHandle> GetLoadedToolsLib() {
  std::vector<LibHandle> ret;
  std::vector<std::string> names;

  /* Iterate through all of the loaded shared libraries in the process */
  dl_iterate_phdr(callback, &names);

  if (!names.empty()) {
    for (auto& name : names) ret.push_back(LoadLib(name));
  }

  return ret;
}

std::string GetLibraryName(LibHandle lib) {
  link_map *map;
  if(dlinfo(lib, RTLD_DI_LINKMAP, &map)!=0)
    return "";
  return map->l_name;
}

std::string GetAdjacentLibraryPath(const void* address, const std::string& filename) {
  Dl_info info = {};
  if (dladdr(address, &info) == 0 || info.dli_fname == nullptr) return {};

  const std::string path(info.dli_fname);
  const auto slash = path.find_last_of('/');
  return slash == std::string::npos ? std::string{} : path.substr(0, slash + 1) + filename;
}

Semaphore CreateSemaphore() {
  sem_t *sem = new sem_t;
  sem_init(sem, 0, 0);
  return *(Semaphore*)&sem;
}

bool WaitSemaphore(Semaphore sem) {
  while(sem_wait(*(sem_t**)&sem))
    if (errno != EINTR) return false;

  return true;
}

void PostSemaphore(Semaphore sem) {
  int waitval = 1;
  if (sem_getvalue(*(sem_t**)&sem, &waitval))
    assert(false && "Failed to get semaphore waiters");

  /* sem_getvalue return <= 0 when there are threads blocked on sem_wait */
  if (waitval > 0)
    return;

  if (sem_post(*(sem_t**)&sem))
    assert(false && "Failed to post semaphore");
}

void DestroySemaphore(Semaphore sem) {
  sem_destroy(*(sem_t**)&sem);
  delete *(sem_t**)&sem;
}

Mutex CreateMutex() {
  pthread_mutex_t* mutex = new pthread_mutex_t;
  pthread_mutex_init(mutex, NULL);
  return *(Mutex*)&mutex;
}

bool TryAcquireMutex(Mutex lock) {
  return pthread_mutex_trylock(*(pthread_mutex_t**)&lock) == 0;
}

bool AcquireMutex(Mutex lock) {
  return pthread_mutex_lock(*(pthread_mutex_t**)&lock) == 0;
}

void ReleaseMutex(Mutex lock) {
  pthread_mutex_unlock(*(pthread_mutex_t**)&lock);
}

void DestroyMutex(Mutex lock) {
  pthread_mutex_destroy(*(pthread_mutex_t**)&lock);
  delete *(pthread_mutex_t**)&lock;
}

void Sleep(int delay_in_millisec) { usleep(delay_in_millisec * 1000); }

void uSleep(int delayInUs) { usleep(delayInUs); }

void YieldThread() { sched_yield(); }

Thread CreateThread(ThreadEntry function, void* threadArgument, uint stackSize, int priority) {
  os_thread* result = new os_thread(function, threadArgument, stackSize, priority);
  if (!result->Valid()) {
    delete result;
    return nullptr;
  }

  return reinterpret_cast<Thread>(result);
}

void CloseThread(Thread thread) { delete reinterpret_cast<os_thread*>(thread); }

bool WaitForThread(Thread thread) { return reinterpret_cast<os_thread*>(thread)->Wait(); }

bool WaitForAllThreads(Thread* threads, uint threadCount) {
  for (uint i = 0; i < threadCount; i++) WaitForThread(threads[i]);
  return true;
}

bool IsEnvVarSet(std::string env_var_name) {
  char* buff = NULL;
  buff = getenv(env_var_name.c_str());
  return (buff != NULL);
}

void SetEnvVar(std::string env_var_name, std::string env_var_value) {
  setenv(env_var_name.c_str(), env_var_value.c_str(), 1);
}

int GetProcessId() {
  return ::getpid();
}

std::string GetEnvVar(std::string env_var_name) {
  char* buff;
  buff = getenv(env_var_name.c_str());
  std::string ret;
  if (buff) {
    ret = buff;
  }
  return ret;
}

size_t GetUserModeVirtualMemorySize() {
#ifdef _LP64
  // https://www.kernel.org/doc/Documentation/x86/x86_64/mm.txt :
  // user space is 0000000000000000 - 00007fffffffffff (=47 bits)
  return (size_t)(0x800000000000);
#else
  return (size_t)(0xffffffff);  // ~4GB
#endif
}

size_t GetUsablePhysicalHostMemorySize() {
  struct sysinfo info = {0};
  if (sysinfo(&info) != 0) {
    return 0;
  }

  const size_t physical_size =
      static_cast<size_t>(info.totalram * info.mem_unit);
  return std::min(GetUserModeVirtualMemorySize(), physical_size);
}

uintptr_t GetUserModeVirtualMemoryBase() { return (uintptr_t)0; }

// Os event implementation
typedef struct EventDescriptor_ {
  pthread_cond_t event;
  pthread_mutex_t mutex;
  bool state;
  bool auto_reset;
} EventDescriptor;

EventHandle CreateOsEvent(bool auto_reset, bool init_state) {
  EventDescriptor* eventDescrp;
  eventDescrp = (EventDescriptor*)malloc(sizeof(EventDescriptor));

  if(!eventDescrp) { return nullptr; }

  pthread_mutex_init(&eventDescrp->mutex, NULL);
  pthread_cond_init(&eventDescrp->event, NULL);
  eventDescrp->auto_reset = auto_reset;
  eventDescrp->state = init_state;

  EventHandle handle = reinterpret_cast<EventHandle>(eventDescrp);

  return handle;
}

int DestroyOsEvent(EventHandle event) {
  if (event == NULL) {
    return -1;
  }

  EventDescriptor* eventDescrp = reinterpret_cast<EventDescriptor*>(event);
  int ret_code = pthread_cond_destroy(&eventDescrp->event);
  ret_code |= pthread_mutex_destroy(&eventDescrp->mutex);
  free(eventDescrp);
  return ret_code;
}

int WaitForOsEvent(EventHandle event, unsigned int milli_seconds) {
  if (event == NULL) {
    return -1;
  }

  EventDescriptor* eventDescrp = reinterpret_cast<EventDescriptor*>(event);
  // Event wait time is 0 and state is non-signaled, return directly
  if (milli_seconds == 0) {
    int tmp_ret = pthread_mutex_trylock(&eventDescrp->mutex);
    if (tmp_ret == EBUSY) {
      // Timeout
      return 1;
    }
  } else {
      pthread_mutex_lock(&eventDescrp->mutex);
  }

  int ret_code = 0;

  if (!eventDescrp->state) {
    if (milli_seconds == 0) {
      ret_code = 1;
    } else {
      struct timespec ts;
      struct timeval tp;

      ret_code = gettimeofday(&tp, NULL);
      ts.tv_sec = tp.tv_sec;
      ts.tv_nsec = tp.tv_usec * 1000;

      unsigned int sec = milli_seconds / 1000;
      unsigned int mSec = milli_seconds % 1000;

      ts.tv_sec += sec;
      ts.tv_nsec += mSec * 1000000;

      // More then one second, add 1 sec to the tv_sec elem
      if (ts.tv_nsec > 1000000000) {
        ts.tv_sec += 1;
        ts.tv_nsec = ts.tv_nsec - 1000000000;
      }

      ret_code =
          pthread_cond_timedwait(&eventDescrp->event, &eventDescrp->mutex, &ts);
      // Time out
      if (ret_code == 110) {
        ret_code = 0x14003;  // 1 means time out in HSA
      }

      if (ret_code == 0 && eventDescrp->auto_reset) {
        eventDescrp->state = false;
      }
    }
  } else if (eventDescrp->auto_reset) {
    eventDescrp->state = false;
  }
  pthread_mutex_unlock(&eventDescrp->mutex);

  return ret_code;
}

int SetOsEvent(EventHandle event) {
  if (event == NULL) {
    return -1;
  }

  EventDescriptor* eventDescrp = reinterpret_cast<EventDescriptor*>(event);
  int ret_code = 0;
  ret_code = pthread_mutex_lock(&eventDescrp->mutex);
  eventDescrp->state = true;
  ret_code = pthread_mutex_unlock(&eventDescrp->mutex);
  ret_code |= pthread_cond_signal(&eventDescrp->event);

  return ret_code;
}

int ResetOsEvent(EventHandle event) {
  if (event == NULL) {
    return -1;
  }

  EventDescriptor* eventDescrp = reinterpret_cast<EventDescriptor*>(event);
  int ret_code = 0;
  ret_code = pthread_mutex_lock(&eventDescrp->mutex);
  eventDescrp->state = false;
  ret_code = pthread_mutex_unlock(&eventDescrp->mutex);

  return ret_code;
}

static double invPeriod = 0.0;

uint64_t ReadAccurateClock() {
  if (invPeriod == 0.0) AccurateClockFrequency();
  timespec time;
  int err = clock_gettime(CLOCK_MONOTONIC_RAW, &time);
  if (err != 0) {
    perror("clock_gettime(CLOCK_MONOTONIC_RAW,...) failed");
    abort();
  }
  return (uint64_t(time.tv_sec) * 1000000000ull + uint64_t(time.tv_nsec)) * invPeriod;
}

uint64_t AccurateClockFrequency() {
  static clockid_t clock = CLOCK_MONOTONIC;
  static std::atomic<bool> first(true);
  // Check kernel version - not a concurrency concern.
  // use non-RAW for getres due to bug in older 2.6.x kernels
  if (first.load(std::memory_order_acquire)) {
    utsname kernelInfo;
    if (uname(&kernelInfo) == 0) {
      try {
        std::string ver = kernelInfo.release;
        size_t idx;
        int major = std::stoi(ver, &idx);
        int minor = std::stoi(ver.substr(idx + 1));
        if ((major >= 4) && (minor >= 4)) {
          clock = CLOCK_MONOTONIC_RAW;
        }
      } catch (...) {
        // Kernel version string doesn't conform to the standard pattern.
        // Keep using the "safe" (non-RAW) clock.
      }
    }
    first.store(false, std::memory_order_release);
  }
  timespec time;
  int err = clock_getres(clock, &time);
  if (err != 0) {
    perror("clock_getres failed");
    abort();
  }
  if (time.tv_sec != 0 || time.tv_nsec >= 0xFFFFFFFF) {
    fprintf(stderr,
            "clock_getres(CLOCK_MONOTONIC(_RAW),...) returned very low "
            "frequency (<1Hz).\n");
    abort();
  }
  if (invPeriod == 0.0) invPeriod = 1.0 / double(time.tv_nsec);
  return 1000000000ull / uint64_t(time.tv_nsec);
}

static uint64_t sys_clock_period_ = 0;

uint64_t ReadSystemClock() {
  struct timespec ts;
  clock_gettime(CLOCK_BOOTTIME, &ts);
  uint64_t time = (uint64_t(ts.tv_sec) * 1000000000 + uint64_t(ts.tv_nsec));
  if (sys_clock_period_ != 1)
    return time / sys_clock_period_;
  else
    return time;
}

uint64_t SystemClockFrequency() {
  struct timespec ts;
  clock_getres(CLOCK_BOOTTIME, &ts);
  sys_clock_period_ = (uint64_t(ts.tv_sec) * 1000000000 + uint64_t(ts.tv_nsec));
  return 1000000000 / sys_clock_period_;
}

bool ParseCpuID(cpuid_t* cpuinfo) {
  memset(cpuinfo, 0, sizeof(*cpuinfo));
#if defined(__i386__) || defined(__x86_64__)
  uint32_t eax, ebx, ecx, edx, max_eax = 0;

  /* Make sure current CPU supports at least EAX 4 */
  if (!__get_cpuid_max(0x80000004, NULL)) return false;

  // Manufacturer ID is a twelve-character ASCII string stored in order EBX, EDX, ECX.
  if (!__get_cpuid(0, &max_eax, (uint32_t*)&cpuinfo->ManufacturerID[0],
                   (uint32_t*)&cpuinfo->ManufacturerID[8],
                   (uint32_t*)&cpuinfo->ManufacturerID[4])) {
    return false;
  }

  if (!strcmp(cpuinfo->ManufacturerID, "AuthenticAMD")) {
    if (__get_cpuid(0x80000001, &eax, &ebx, &ecx, &edx)) {
      cpuinfo->mwaitx = !!((ecx >> 29) & 0x1);
    }
  }
  if ((max_eax >= 7) && __get_cpuid_count(7, 0, &eax, &ebx, &ecx, &edx)) {
    cpuinfo->clflushopt = !!((ebx >> 23) & 0x1);
  }
  return true;
#else
  return false;
#endif
}

uint64_t TimeNanos() {
  struct timespec tp;
  ::clock_gettime(CLOCK_MONOTONIC, &tp);
  return (uint64_t)tp.tv_sec * (1000ULL * 1000ULL * 1000ULL) + (uint64_t)tp.tv_nsec;
}

static inline int MemProtToOsProt(MemProt prot) {
  switch (prot) {
    case MEM_PROT_NONE:
      return PROT_NONE;
    case MEM_PROT_READ:
      return PROT_READ;
    case MEM_PROT_RW:
      return PROT_READ | PROT_WRITE;
    case MEM_PROT_RWX:
      return PROT_READ | PROT_WRITE | PROT_EXEC;
    default:
      break;
  }
  return -1;
}

size_t PageSize() {
  static size_t g_page_size_ = 0;  //!< The default os page size
  if (g_page_size_ == 0) {
    g_page_size_ = (size_t)::sysconf(_SC_PAGESIZE);
  }
  return g_page_size_;
}

bool UnmapMemory(void* va, size_t size) { return ::munmap(va, size) == 0; }

bool MapMemory(void* va, size_t size, MemProt perms, int fd, uint64_t cpu_addr) {
  if (fd < 0)  return false;

  void* mapped_ptr = ::mmap(va, size, MemProtToOsProt(perms),
                            MAP_SHARED | MAP_FIXED, fd, cpu_addr);
  if (mapped_ptr != va)
      return false;
  return true;
}

hsa_status_t DmaBufClose(int* dmabuf) {
  if (dmabuf == nullptr) return HSA_STATUS_ERROR_INVALID_ARGUMENT;
  if (*dmabuf < 0) return HSA_STATUS_SUCCESS;
  if (::close(*dmabuf) != 0) {
    *dmabuf = -1;
    return HSA_STATUS_ERROR_RESOURCE_FREE;
  }
  /* Set to -1 even on close failure: the fd is no longer valid regardless of errno. */
  *dmabuf = -1;
  return HSA_STATUS_SUCCESS;
}

int DmaBufDup(int dmabuf) {
  if (dmabuf < 0) return -1;
  int dup_fd = ::dup(dmabuf);
  if (dup_fd < 0) {
    return -1;
  }
  return dup_fd;
}

void* ReserveMemory(void* start, size_t size, size_t alignment, MemProt prot) {
  size = AlignUp(size, PageSize());
  // check for invalid input size
  if (size == 0) {
    return NULL;
  }
  alignment = std::max(PageSize(), AlignUp(alignment, PageSize()));
  assert(IsPowerOfTwo(alignment) && "not a power of 2");

  size_t requested = size + alignment - PageSize();
  address mem = (address)::mmap(start, requested, MemProtToOsProt(prot),
                                MAP_PRIVATE | MAP_NORESERVE | MAP_ANONYMOUS, 0, 0);

  // check for out of memory
  if (mem == MAP_FAILED) return NULL;

  address aligned = AlignUp(mem, alignment);

  // return the unused leading pages to the free state
  if (&aligned[0] != &mem[0]) {
    assert(&aligned[0] > &mem[0] && "check this code");
    if (::munmap(&mem[0], &aligned[0] - &mem[0]) != 0) {
      assert(!"::munmap failed");
    }
  }
  // return the unused trailing pages to the free state
  if (&aligned[size] != &mem[requested]) {
    assert(&aligned[size] < &mem[requested] && "check this code");
    if (::munmap(&aligned[size], &mem[requested] - &aligned[size]) != 0) {
      assert(!"::munmap failed");
    }
  }

  // Hint to enable THP for large host allocations which can help in performance gain
  constexpr size_t kLargePageSize = 2 * 1024 * 1024;
  if (size >= kLargePageSize) {
    int status = madvise(aligned, size, MADV_HUGEPAGE);
    if (status) {
      fprintf(stderr,
              "madvise with advice MADV_HUGEPAGE"
              " starting at address %p and page size 0x%zx, returned %d, errno: %s",
              aligned, size, status, strerror(errno));
    }
  }

  return aligned;
}

bool ReleaseMemory(void* addr, size_t size) {
  assert(IsMultipleOf(addr, PageSize()) && "not page aligned!");
  size = AlignUp(size, PageSize());

  return 0 == ::munmap(addr, size);
}

bool CommitMemory(void* addr, size_t size, MemProt prot) {
  assert(IsMultipleOf(addr, PageSize()) && "not page aligned!");
  size = AlignUp(size, PageSize());

  return ::mmap(addr, size, MemProtToOsProt(prot), MAP_PRIVATE | MAP_FIXED | MAP_ANONYMOUS, -1,
                0) != MAP_FAILED;
}

bool UncommitMemory(void* addr, size_t size) {
  assert(IsMultipleOf(addr, PageSize()) && "not page aligned!");
  size = AlignUp(size, PageSize());

  return ::mmap(addr, size, PROT_NONE, MAP_PRIVATE | MAP_FIXED | MAP_NORESERVE | MAP_ANONYMOUS, -1,
                0) != MAP_FAILED;
}

bool ProtectMemory(void* va, size_t size, MemProt perms) {
  return ::mprotect(va, size, MemProtToOsProt(perms)) == 0;
}

uint64_t HostTotalPhysicalMemory() {
  static uint64_t totalPhys = 0;

  if (totalPhys != 0) {
    return totalPhys;
  }

  totalPhys = sysconf(_SC_PAGESIZE) * sysconf(_SC_PHYS_PAGES);
  return totalPhys;
}

int Ffs(int i) { return ffs(i); }

int Ctz(uint64_t i) { return __builtin_ctz(i); }

int Popcount(uint32_t i) { return __builtin_popcount(i); }

char* DlError() { return dlerror(); }

static inline int IPCSockToFd(IPCSocket sock) {
  return static_cast<int>(sock);
}

static inline IPCSocket FdToIPCSock(int fd) {
  return static_cast<IPCSocket>(fd);
}

IPCSocket CreateIPCServer(const char* name, int backlog) {
  int fd = socket(AF_UNIX, SOCK_STREAM | SOCK_CLOEXEC, 0);
  if (fd == -1) return INVALID_SOCKET_VALUE;

  struct sockaddr_un address;
  memset(&address, 0, sizeof(address));
  address.sun_family = AF_UNIX;
  strncpy(address.sun_path, name, sizeof(address.sun_path) - 1);
  address.sun_path[0] = 0;  // abstract namespace

  if (bind(fd, (struct sockaddr*)&address, sizeof(address)) != 0) {
    close(fd);
    return INVALID_SOCKET_VALUE;
  }
  if (listen(fd, backlog) != 0) {
    close(fd);
    return INVALID_SOCKET_VALUE;
  }
  return FdToIPCSock(fd);
}

IPCSocket AcceptIPCConnection(IPCSocket server) {
  int fd = accept4(IPCSockToFd(server), NULL, NULL, SOCK_CLOEXEC);
  if (fd == -1) return INVALID_SOCKET_VALUE;
  return FdToIPCSock(fd);
}

IPCSocket ConnectToIPCServer(const char* name, std::chrono::milliseconds timeout,
                             std::chrono::milliseconds retryInterval) {
  int fd = socket(AF_UNIX, SOCK_STREAM | SOCK_CLOEXEC, 0);
  if (fd == -1) return INVALID_SOCKET_VALUE;

  struct sockaddr_un address;
  memset(&address, 0, sizeof(address));
  address.sun_family = AF_UNIX;
  strncpy(address.sun_path, name, sizeof(address.sun_path) - 1);
  address.sun_path[0] = 0;  // abstract namespace

  auto deadline = std::chrono::steady_clock::now() + timeout;
  while (std::chrono::steady_clock::now() < deadline) {
    if (connect(fd, (struct sockaddr*)&address, sizeof(address)) == 0)
      return FdToIPCSock(fd);
    usleep(static_cast<useconds_t>(retryInterval.count()) * 1000);
  }

  close(fd);
  return INVALID_SOCKET_VALUE;
}

IPCSocket CreateIPCServerUnique(uint32_t* token_out, int backlog) {
  int fd = socket(AF_UNIX, SOCK_STREAM | SOCK_CLOEXEC, 0);
  if (fd == -1) return INVALID_SOCKET_VALUE;

  struct sockaddr_un address;
  memset(&address, 0, sizeof(address));
  address.sun_family = AF_UNIX;

  // Autobind: pass only the family length; the kernel assigns a unique
  // abstract-namespace name of the form "\0XXXXX" (5 lowercase hex digits),
  // guaranteed unique within this network namespace (see unix(7)). Unlike
  // pid-derived names, autobound names cannot collide across containers
  // that share a network namespace but have separate pid namespaces.
  if (bind(fd, (struct sockaddr*)&address, sizeof(sa_family_t)) != 0) {
    close(fd);
    return INVALID_SOCKET_VALUE;
  }

  // Read back the kernel-assigned name.
  socklen_t addrlen = sizeof(address);
  if (getsockname(fd, (struct sockaddr*)&address, &addrlen) != 0 ||
      address.sun_path[0] != '\0' ||
      addrlen != offsetof(struct sockaddr_un, sun_path) + 1 + 5) {
    close(fd);
    return INVALID_SOCKET_VALUE;
  }
  char hexname[6];
  memcpy(hexname, &address.sun_path[1], 5);
  hexname[5] = '\0';
  *token_out = static_cast<uint32_t>(strtoul(hexname, nullptr, 16));

  if (listen(fd, backlog) != 0) {
    close(fd);
    return INVALID_SOCKET_VALUE;
  }
  return FdToIPCSock(fd);
}

IPCSocket ConnectToIPCServerByToken(uint32_t token, std::chrono::milliseconds timeout,
                                    std::chrono::milliseconds retryInterval) {
  // Autobound abstract socket names are exactly 5 hex digits, so valid tokens
  // occupy 20 bits. A larger value would be silently truncated by the %05x
  // formatting below and connect to a name that cannot exist, burning the
  // full retry window. Make the contract explicit and fail fast instead.
  assert(token <= 0xFFFFFu && "IPC connection token exceeds the 20-bit autobind name domain");
  if (token > 0xFFFFFu) return INVALID_SOCKET_VALUE;

  int fd = socket(AF_UNIX, SOCK_STREAM | SOCK_CLOEXEC, 0);
  if (fd == -1) return INVALID_SOCKET_VALUE;

  struct sockaddr_un address;
  memset(&address, 0, sizeof(address));
  address.sun_family = AF_UNIX;
  address.sun_path[0] = '\0';  // abstract namespace
  char hexname[6];
  // The kernel formats autobound names with lowercase %05x; reproduce exactly.
  snprintf(hexname, sizeof(hexname), "%05x", token);
  memcpy(&address.sun_path[1], hexname, 5);
  // Abstract socket names are defined by the address LENGTH, not by NUL
  // termination. Autobound names are exactly 5 bytes, so the exact length
  // must be passed; padding to sizeof(address) would address a different
  // socket.
  const socklen_t addrlen =
      static_cast<socklen_t>(offsetof(struct sockaddr_un, sun_path) + 1 + 5);

  auto deadline = std::chrono::steady_clock::now() + timeout;
  while (std::chrono::steady_clock::now() < deadline) {
    if (connect(fd, (struct sockaddr*)&address, addrlen) == 0)
      return FdToIPCSock(fd);
    usleep(static_cast<useconds_t>(retryInterval.count()) * 1000);
  }

  close(fd);
  return INVALID_SOCKET_VALUE;
}

void SetIPCSocketRecvTimeout(IPCSocket sock, std::chrono::seconds timeout) {
  struct timeval tv;
  tv.tv_sec = static_cast<time_t>(timeout.count());
  tv.tv_usec = 0;
  setsockopt(IPCSockToFd(sock), SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
}

int IPCSocketRead(IPCSocket conn, void* buf, size_t len) {
  return static_cast<int>(read(IPCSockToFd(conn), buf, len));
}

int IPCSocketWrite(IPCSocket conn, const void* buf, size_t len) {
  // MSG_NOSIGNAL: when the exporter rejects this peer and closes the connection
  // before reading the request, a bare write() would raise SIGPIPE and kill the
  // importing process. send() reports EPIPE instead, so the attach fails cleanly.
  return static_cast<int>(send(IPCSockToFd(conn), buf, len, MSG_NOSIGNAL));
}

int IPCSendHandle(IPCSocket conn, intptr_t handle) {
  int fd = static_cast<int>(handle);
  char iov_buf[1] = {'y'};
  struct iovec io = {.iov_base = iov_buf, .iov_len = 1};

  char cmsg_buf[CMSG_SPACE(sizeof(int))];
  memset(cmsg_buf, 0, sizeof(cmsg_buf));

  struct msghdr msg = {};
  msg.msg_iov = &io;
  msg.msg_iovlen = 1;
  msg.msg_control = cmsg_buf;
  msg.msg_controllen = sizeof(cmsg_buf);

  struct cmsghdr* cmsg = CMSG_FIRSTHDR(&msg);
  if (!cmsg) return -1;
  cmsg->cmsg_level = SOL_SOCKET;
  cmsg->cmsg_type = SCM_RIGHTS;
  cmsg->cmsg_len = CMSG_LEN(sizeof(int));
  memcpy(CMSG_DATA(cmsg), &fd, sizeof(int));

  msg.msg_controllen = CMSG_SPACE(sizeof(int));

  // MSG_NOSIGNAL: a peer that disconnects mid-send must not raise SIGPIPE, whose
  // default action would terminate the exporting process.
  return (sendmsg(IPCSockToFd(conn), &msg, MSG_NOSIGNAL) < 0) ? -1 : 0;
}

intptr_t IPCRecvHandle(IPCSocket conn) {
  char m_buffer[1];
  struct iovec io = {.iov_base = m_buffer, .iov_len = sizeof(m_buffer)};

  char c_buffer[256];
  struct msghdr msg = {};
  msg.msg_iov = &io;
  msg.msg_iovlen = 1;
  msg.msg_control = c_buffer;
  msg.msg_controllen = sizeof(c_buffer);

  ssize_t rcv = recvmsg(IPCSockToFd(conn), &msg, MSG_WAITALL);
  // 0 is end-of-stream: the exporter closed the connection without sending a
  // descriptor (for example because it rejected this peer). Retrying would spin
  // forever, so report the failure.
  if (rcv <= 0) return -1;

  struct cmsghdr* cmsg = CMSG_FIRSTHDR(&msg);
  if (!cmsg) return -1;
  int fd;
  memcpy(&fd, CMSG_DATA(cmsg), sizeof(fd));
  return fd;
}

bool IsIPCSocketPeerSameUser(IPCSocket conn) {
  // SO_PEERCRED reports the connecting peer's credentials as seen in this
  // process' user namespace, so a peer with a different (or unmapped) uid is
  // rejected. Fail closed if the credentials cannot be read.
  struct ucred cred;
  socklen_t cred_len = sizeof(cred);
  if (getsockopt(IPCSockToFd(conn), SOL_SOCKET, SO_PEERCRED, &cred, &cred_len) != 0 ||
      cred_len != sizeof(cred))
    return false;
  // The runtime's own shutdown ping connects to this process' socket. Its pid
  // matches ours, so it is always the same user, even if this thread's
  // credentials have diverged (for example after a raw setresuid).
  if (cred.pid == getpid()) return true;
  // Known gap: an unmapped peer is reported as the kernel overflow uid
  // (/proc/sys/kernel/overflowuid). If this process runs as that uid too (rootless
  // or hardened containers), such peers pass this comparison. Rejecting the overflow
  // uid would also refuse legitimate same-user peers in those setups, so the
  // comparison stays as is.
  return cred.uid == geteuid();
}

void CloseIPCSocket(IPCSocket sock) {
  if (sock != INVALID_SOCKET_VALUE)
    close(IPCSockToFd(sock));
}

}   //  namespace os
}   //  namespace rocr

#endif
