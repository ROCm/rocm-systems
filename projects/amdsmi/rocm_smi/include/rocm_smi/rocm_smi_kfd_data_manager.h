// Copyright Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

/*
 * =============================================================================
 * KFD Data Manager - In-Process and Isolated-Child KFD IOCTL Operations
 * =============================================================================
 *
 * PURPOSE:
 * --------
 * Opening /dev/kfd makes the caller a KFD process until it exits. While one
 * exists the driver refuses driver reloads and partition changes, and when one
 * exits it preempts compute queues on every GPU.
 *
 * By default the query runs in the calling process: polling never disturbs GPU
 * work, but the caller blocks reloads and partition changes until it exits.
 * With AMDSMI_KFD_USE_ORIG_VRAM=0 it runs in a short-lived child instead, so
 * the caller stays out of KFD, at the cost of preempting GPU work on every
 * child exit. The caching and timing below apply to that mode.
 *
 * CACHING:
 * --------
 * Batch queries support time-based caching with O(1) lookup by gpu_id.
 * On cache miss, a single child spawn refreshes data for ALL GPUs.
 * Cache is invalidated if any GPU query fails (full invalidation).
 *
 * TYPICAL TIMING (per query):
 * ---------------------------
 *   - Cache hit:             < 1 us (O(1) hash lookup)
 *   - Cache miss (spawn):    200-800 us typical
 *     - Spawn overhead:      100-300 us
 *     - IOCTL execution:     50-200 us
 *     - Cleanup verification: 10-50 us (stat-based polling)
 *
 * CONFIGURATION (environment variables):
 * --------------------------------------
 *   AMDSMI_KFD_USE_ORIG_VRAM:          0=isolated child, otherwise in-process ioctl (default: 1)
 *   The settings below take effect only with AMDSMI_KFD_USE_ORIG_VRAM=0:
 *   AMDSMI_KFD_DISABLE_INOTIFY_POLLING: 1=use stat polling (default: 1)
 *   AMDSMI_KFD_INOTIFY_POLL_MS:        poll timeout in ms (default: 2)
 *   AMDSMI_KFD_CLEANUP_POLL_US:        stat poll interval in us (default: 250)
 *   AMDSMI_KFD_CACHE_TTL_MS:           cache TTL in ms (default: 250, 0=disabled)
 *   AMDSMI_KFD_MAX_CLEANUP_WAIT_MS:    max wait for cleanup in ms (default: 100)
 *
 * THREAD SAFETY: All public functions are thread-safe.
 * =============================================================================
 */

#ifndef ROCM_SMI_KFD_DATA_MANAGER_H_
#define ROCM_SMI_KFD_DATA_MANAGER_H_

#include <cstdint>
#include <vector>

namespace amd::smi::kfd {

/// Configuration for KFD Data Manager timing and behavior
struct KFDManagerConfig {
  /// Query in the calling process instead of spawning a child (default: true)
  /// Set AMDSMI_KFD_USE_ORIG_VRAM=0 to use the isolated child
  bool use_original_vram_fcn = true;

  /// Use stat-based polling instead of inotify (default: true, faster)
  /// Set AMDSMI_KFD_DISABLE_INOTIFY_POLLING=0 to re-enable
  bool disable_inotify_polling = true;

  /// Poll timeout for inotify in milliseconds (default: 2ms)
  /// Set AMDSMI_KFD_INOTIFY_POLL_MS to adjust
  /// Ignored if disable_inotify_polling=true
  int64_t inotify_poll_ms = 2;

  /// Stat polling interval in microseconds (default: 250us)
  /// Set AMDSMI_KFD_CLEANUP_POLL_US to adjust
  int64_t cleanup_poll_us = 250;

  /// Cache time-to-live in milliseconds (default: 250ms, 0=disabled)
  /// When enabled, batch queries use O(1) cache lookup
  /// Set AMDSMI_KFD_CACHE_TTL_MS to adjust
  int64_t cache_ttl_ms = 250;

  /// Maximum wait time for child process cleanup in milliseconds (default: 100ms)
  /// This is a safety bound - normal cleanup takes <50ms. If this timeout fires,
  /// there's likely a kernel/driver issue that won't resolve with more waiting.
  /// Set AMDSMI_KFD_MAX_CLEANUP_WAIT_MS to adjust
  int64_t max_cleanup_wait_ms = 100;
};

/// Supported KFD operation types
enum class OpType : uint32_t { kQueryAvailableVram = 0, kOpTypeCount };

/// Result container for KFD operations
struct QueryResult {
  int err_code = 0;    ///< 0 on success, errno on failure
  uint64_t value = 0;  ///< Operation result (interpretation depends on OpType)
};

/// Load configuration from environment variables into cfg
void LoadConfigFromEnvironment(KFDManagerConfig& cfg);  // NOLINT(runtime/references)

/// Get current configuration (thread-safe)
KFDManagerConfig GetCurrentConfig();

/// Initialize manager with specified config (first call wins, thread-safe)
[[nodiscard]] int InitializeManager(const KFDManagerConfig& cfg);

/// Execute KFD operation in isolated child process (thread-safe, no caching)
[[nodiscard]] QueryResult ExecuteIsolatedQuery(OpType op, uint32_t gpu_id);

/// Batch query with caching - O(1) cache lookup by gpu_id
/// If target's cache is valid, returns immediately
/// Otherwise, refreshes cache for ALL gpu_ids in one child spawn
[[nodiscard]] QueryResult ExecuteBatchQueryCached(OpType op, const std::vector<uint32_t>& gpu_ids,
                                                  uint32_t target_gpu_id);

/// Purge cache entries (gpu_id < 0 means all entries for the operation)
void PurgeCacheEntries(OpType op, int32_t gpu_id = -1);

/// Purge all cache entries
void PurgeAllCacheEntries();

/// Convenience wrapper to query available VRAM (no caching)
[[nodiscard]] int QueryAvailableVram(uint32_t gpu_id, uint64_t* out_available);

/// Convenience wrapper for batched VRAM query (with caching)
[[nodiscard]] int QueryAvailableVramBatch(const std::vector<uint32_t>& gpu_ids,
                                          uint32_t target_gpu_id, uint64_t* out_available);

/// Forcefully terminate any active helper processes
void TerminateActiveHelpers();

}  // namespace amd::smi::kfd

#endif  // ROCM_SMI_KFD_DATA_MANAGER_H_
