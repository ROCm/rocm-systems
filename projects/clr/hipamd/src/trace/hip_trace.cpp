/*
 * Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
 *
 * SPDX-License-Identifier: MIT
 */

#include "hip_trace.hpp"

#include "hip_trace_probes.h"

#include <rocm/trace/trace.h>

#if !defined(_WIN32)
#include <dlfcn.h>
#include <lttng/ust-fork.h>
#include <pthread.h>
#include <signal.h>
#endif

#include <cstdlib>
#include <cstring>

// The rocm_hip provider, with the name and GUID of the ROCm trace contract (rocm/trace/values.h).
ROCM_TRACE_DEFINE_PROVIDER(rocm_hip, HIP);

// What the probes record (ROCM_TRACE_CAPTURE_*), read by hip_trace_probes.cpp. Set once, before
// the first table is installed.
int rocm_hip_trace_capture = ROCM_TRACE_CAPTURE_FULL;

namespace hip {
namespace trace {
namespace {

// ROCM_TRACE_DISABLE=1: install no probes, so API calls go straight to the implementation.
bool DisabledByEnvironment() {
  const char* value = std::getenv("ROCM_TRACE_DISABLE");
  return value != nullptr && std::strcmp(value, "1") == 0;
}

#if !defined(_WIN32)
// fork() without exec copies lttng-ust's registration with the session daemon into the child,
// which then writes over its parent's trace. lttng-ust's fork hooks give the child its own
// registration; liblttng-ust-fork.so calls them from a fork() wrapper, which has to be
// preloaded. Calling them from pthread_atfork handlers instead covers every process that loads
// the HIP runtime, and only those. They run in the forking thread, before and after fork, so
// the saved signal mask is thread-local.
thread_local sigset_t fork_sigset;

void BeforeFork() { lttng_ust_before_fork(&fork_sigset); }
void AfterForkParent() { lttng_ust_after_fork_parent(&fork_sigset); }
void AfterForkChild() { lttng_ust_after_fork_child(&fork_sigset); }

// Whether fork() resolves to a wrapper that already calls this runtime's lttng-ust fork hooks,
// such as liblttng-ust-fork.so built against the same lttng-ust: calling them twice would
// deadlock on lttng-ust's fork mutex. The library fork() resolves to is asked for the
// lttng_ust_before_fork it sees (itself, then its dependencies). A wrapper linked against
// another lttng-ust, such as a distribution's, sees that copy and hooks only it, so this
// runtime's copy still needs the handlers; libc and other wrappers see none.
bool ForkHooksAlreadyCalled() {
  Dl_info info{};
  void* fork_symbol = dlsym(RTLD_DEFAULT, "fork");
  if (fork_symbol == nullptr || dladdr(fork_symbol, &info) == 0 || info.dli_fname == nullptr) {
    return false;
  }
  void* fork_library = dlopen(info.dli_fname, RTLD_LAZY | RTLD_NOLOAD);
  if (fork_library == nullptr) return false;
  void* their_hook = dlsym(fork_library, "lttng_ust_before_fork");
  dlclose(fork_library);
  return their_hook != nullptr && their_hook == reinterpret_cast<void*>(&lttng_ust_before_fork);
}

// Registered when the runtime is loaded, so a process that forks before its first HIP call is
// covered too.
struct ForkHooks {
  ForkHooks() {
    if (!DisabledByEnvironment() && !ForkHooksAlreadyCalled()) {
      pthread_atfork(BeforeFork, AfterForkParent, AfterForkChild);
    }
  }
};
const ForkHooks fork_hooks;
#endif

// ROCM_TRACE_CAPTURE=none|scalars|full; anything else, or unset, is full.
int CaptureLevelFromEnvironment() {
  const char* value = std::getenv("ROCM_TRACE_CAPTURE");
  if (value != nullptr && std::strcmp(value, "none") == 0) return ROCM_TRACE_CAPTURE_NONE;
  if (value != nullptr && std::strcmp(value, "scalars") == 0) return ROCM_TRACE_CAPTURE_SCALARS;
  return ROCM_TRACE_CAPTURE_FULL;
}

// Registered when the first table is installed, so a session can enable it from then on, and
// unregistered when libamdhip64 is unloaded, before the probes that write to it go away.
class Provider {
 public:
  Provider() {
    rocm_hip_trace_capture = CaptureLevelFromEnvironment();
    TraceLoggingRegister(rocm_hip);
  }
  ~Provider() { TraceLoggingUnregister(rocm_hip); }

  Provider(const Provider&) = delete;
  Provider& operator=(const Provider&) = delete;
};

bool Enabled() {
  static const bool enabled = !DisabledByEnvironment();
  if (enabled) {
    static Provider provider;
  }
  return enabled;
}

}  // namespace

void InstallProbes(HipDispatchTable* table) {
  if (Enabled()) rocm_trace_install_HipDispatchTable(table);
}

void InstallProbes(HipCompilerDispatchTable* table) {
  if (Enabled()) rocm_trace_install_HipCompilerDispatchTable(table);
}

void InstallProbes(HipToolsDispatchTable* table) {
  if (Enabled()) table->__hipToolsCopy_fn = &CopyTraceTool;
}

}  // namespace trace
}  // namespace hip
