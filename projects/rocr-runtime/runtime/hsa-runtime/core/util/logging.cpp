/*
 * Copyright © Advanced Micro Devices, Inc., or its affiliates.
 *
 * SPDX-License-Identifier: MIT
 */

#include "core/util/logging.h"

#include <cstdlib>
#include <cstring>
#include <chrono>
#include <inttypes.h>

#ifdef _WIN32
#include <windows.h>
#include <process.h>
#elif defined(__FreeBSD__)
#include <pthread_np.h>
#include <unistd.h>
#else
#include <unistd.h>
#include <sys/syscall.h>
#endif

namespace rocr {

// Global logging state instance
LoggingState g_log_state;

// ============================================================================
// Helper Functions
// ============================================================================

static uint32_t GetPid() {
#ifdef _WIN32
  return static_cast<uint32_t>(_getpid());
#else
  return static_cast<uint32_t>(getpid());
#endif
}

static uint32_t GetTid() {
#ifdef _WIN32
  return static_cast<uint32_t>(GetCurrentThreadId());
#elif defined(__FreeBSD__)
  return static_cast<uint32_t>(pthread_getthreadid_np());
#else
  return static_cast<uint32_t>(syscall(SYS_gettid));
#endif
}

// ============================================================================
// Timestamp
// ============================================================================

// Monotonic by construction. The only callers subtract two readings to report an
// elapsed wait, and high_resolution_clock aliases the non-monotonic system_clock
// on libstdc++, where a backward clock step would underflow that unsigned
// subtraction and report an absurd duration.
uint64_t get_timestamp_us() {
  auto now = std::chrono::steady_clock::now();
  auto duration = now.time_since_epoch();
  return std::chrono::duration_cast<std::chrono::microseconds>(duration).count();
}

// ============================================================================
// Help Text
// ============================================================================

static void PrintHelp() {
  fprintf(stderr,
          "\n"
          "ROCR Runtime Logging - Environment Variables\n"
          "=============================================\n"
          "\n"
          "For HIP applications, AMD_LOG_LEVEL=7 makes CLR configure ROCR through\n"
          "hsa_amd_enable_logging() with the AQL, SDMA and INFO categories; ROCR's\n"
          "MEM and ERROR categories stay off unless CLR also sets those flags.\n"
          "ROCR itself does not read AMD_LOG_LEVEL.\n"
          "\n"
          "For standalone HSA applications:\n"
          "  HSA_LOG_LEVEL=<0-6>   Log verbosity (see below). 'help' prints this text.\n"
          "  HSA_LOG_MASK=<hex>    Category bitmask (default=all categories)\n"
          "  HSA_LOG_FILE=<path>   Output file prefix (default=stderr)\n"
          "\n"
          "Log Levels:\n"
          "  0 NONE     No logging (default)\n"
          "  1 ERROR    Critical errors only\n"
          "  2 WARNING  Warnings + errors\n"
          "  3 INFO     General operational info\n"
          "  4 DEBUG    Detailed debug info\n"
          "  5 TRACE    Very detailed tracing\n"
          "  6 VERBOSE  Function entry/exit with arguments\n"
          "\n"
          "Categories (HSA_LOG_MASK):\n"
          "  0x1  MEM    Memory allocation, free and IPC sharing\n"
          "  0x2  INFO   Init, queue, signal, agent, AQL and SDMA activity\n"
          "  0x4  ERROR  Error and exception paths\n"
          "\n"
          "Examples:\n"
          "  HSA_LOG_LEVEL=1 ./app                   # Errors only\n"
          "  HSA_LOG_LEVEL=3 ./app                   # Info level, all categories\n"
          "  HSA_LOG_LEVEL=4 HSA_LOG_MASK=0x1 ./app  # Debug level, memory only\n"
          "\n"
          "Thunk (libhsakmt) logging is separate and is controlled by\n"
          "HSAKMT_DEBUG_LEVEL. Thunk output always goes to stderr.\n"
          "\n");
}

// ============================================================================
// Initialization
// ============================================================================

void log_init(const std::string& level_str, const std::string& mask_str,
              const std::string& file_str) {
  // Claim initialization exactly once. Concurrent callers that lose the race
  // return immediately instead of re-parsing the environment.
  bool expected = false;
  if (!g_log_state.initialized.compare_exchange_strong(expected, true, std::memory_order_acq_rel,
                                                       std::memory_order_acquire)) {
    return;
  }

  // A caller that configures logging through hsa_amd_enable_logging()
  // overrides these values, because the API can only run once the runtime is
  // loaded.

  // Parse HSA_LOG_LEVEL
  int level = 0;
  if (!level_str.empty()) {
    if (level_str == "help" || level_str == "HELP") {
      // Print usage and continue with logging disabled. A library must not
      // terminate the host process.
      PrintHelp();
    } else {
      level = atoi(level_str.c_str());
      if (level < LOG_NONE) level = LOG_NONE;
      if (level > LOG_VERBOSE) level = LOG_VERBOSE;
    }
  }

  // Parse HSA_LOG_MASK. The default is every category, not the live value: the
  // state is a global that outlives the runtime, so seeding from it would let a
  // mask an earlier instance chose restrict this one.
  uint64_t mask = LOG_ALWAYS;
  if (!mask_str.empty()) {
    mask = strtoull(mask_str.c_str(), nullptr, 0);
  }

  // Parse HSA_LOG_FILE, only when logging is actually enabled: leaving this
  // unconditional would create an empty file on every run that sets
  // HSA_LOG_FILE without a non-zero HSA_LOG_LEVEL. The process id is appended
  // so that concurrent processes do not share one file. Opened for append,
  // not truncation, so a later hsa_init/hsa_shut_down cycle in the same
  // process does not discard what an earlier cycle logged.
  if (level > LOG_NONE && !file_str.empty()) {
    char filename[512];
    snprintf(filename, sizeof(filename), "%s.%u", file_str.c_str(), GetPid());
    FILE* f = fopen(filename, "a");
    if (f) {
      std::lock_guard<std::mutex> lock(g_log_state.file_mutex);
      g_log_state.log_file = f;
      g_log_state.owns_log_file = true;
    } else {
      fprintf(stderr, "[ROCR] Could not open log file '%s', logging to stderr\n", filename);
    }
  }

  g_log_state.log_mask.store(mask, std::memory_order_relaxed);
  g_log_state.log_level.store(level, std::memory_order_relaxed);

  if (level > LOG_NONE) {
    fprintf(stderr, "[ROCR] Logging enabled: level=%d mask=0x%" PRIx64 "\n", level, mask);
  }
}

void log_shutdown() {
  {
    // Level and file reset share this lock with log_configure(), so a
    // concurrent EnableLogging() call cannot install a stream after shutdown
    // has already decided to close it, or leave the level set with the file
    // handle gone.
    std::lock_guard<std::mutex> lock(g_log_state.file_mutex);
    g_log_state.log_level.store(LOG_NONE, std::memory_order_relaxed);
    if (g_log_state.owns_log_file && g_log_state.log_file && g_log_state.log_file != stderr &&
        g_log_state.log_file != stdout) {
      fclose(g_log_state.log_file);
    }
    g_log_state.log_file = stderr;
    g_log_state.owns_log_file = false;
  }
  g_log_state.initialized.store(false, std::memory_order_release);
}

void log_configure(int level, uint64_t mask, FILE* file) {
  std::lock_guard<std::mutex> lock(g_log_state.file_mutex);
  if (g_log_state.owns_log_file && g_log_state.log_file && g_log_state.log_file != stderr &&
      g_log_state.log_file != stdout) {
    fclose(g_log_state.log_file);
  }
  g_log_state.log_file = file ? file : stderr;
  g_log_state.owns_log_file = false;
  g_log_state.log_mask.store(mask, std::memory_order_relaxed);
  g_log_state.log_level.store(level, std::memory_order_relaxed);
}

// ============================================================================
// Core Logging Function
// ============================================================================

void log_printf(int level, uint64_t mask, const char* file, int line, const char* format, ...) {
  if (g_log_state.log_level.load(std::memory_order_relaxed) < level) return;
  if (!(g_log_state.log_mask.load(std::memory_order_relaxed) & mask)) return;

  // Matches CLR's rocclr/utils/debug.cpp log_printf: ":level:file:line: timestamp us: [pid:X
  // tid: 0xY] message", so a unified AMD_LOG_LEVEL=7 stream interleaves both sources in one
  // shape. The [pid:tid] tag is CLR's own gate: only included from DEBUG level up.
  char buffer[4096];
  char pidtid[64] = "";
  if (g_log_state.log_level.load(std::memory_order_relaxed) >= LOG_DEBUG) {
    snprintf(pidtid, sizeof(pidtid), "[pid:%u tid: 0x%05x]", GetPid(), GetTid() & 0xFFFFF);
  }
  int offset = snprintf(buffer, sizeof(buffer), ":%d:%-25s:%-4d: %010" PRIu64 " us: %s ", level,
                        file, line, get_timestamp_us(), pidtid);

  if (offset > 0 && offset < (int)sizeof(buffer)) {
    va_list args;
    va_start(args, format);
    vsnprintf(buffer + offset, sizeof(buffer) - offset, format, args);
    va_end(args);
  }

  // Write to log file with mutex protection
  {
    std::lock_guard<std::mutex> lock(g_log_state.file_mutex);
    fprintf(g_log_state.log_file, "%s\n", buffer);
    fflush(g_log_state.log_file);
  }
}

}  // namespace rocr
