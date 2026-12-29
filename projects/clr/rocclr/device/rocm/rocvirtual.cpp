/*
 * Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
 *
 * SPDX-License-Identifier: MIT
 */

#include "device/devhostcall.hpp"
#include "device/rocm/rocdevice.hpp"
#include "device/rocm/rocvirtual.hpp"
#include "device/rocm/rockernel.hpp"
#include "utils/nontemporal.hpp"
#include "device/rocm/rocmemory.hpp"
#include "device/rocm/rocblit.hpp"
#include "device/rocm/rocabce.hpp"
#include "device/rocm/rocabceblit.hpp"
#include "device/rocm/roccounters.hpp"
#include "platform/activity.hpp"
#include "platform/kernel.hpp"
#include "platform/context.hpp"
#include "platform/command.hpp"
#include "platform/command_utils.hpp"
#include "platform/memory.hpp"
#include "platform/sampler.hpp"
#include "utils/debug.hpp"
#include "os/os.hpp"

#include <fstream>
#include <limits>

#ifdef _WIN32
#include "device/rocm/rocd3d10interop.hpp"
#include "device/rocm/rocd3d11interop.hpp"
#include "platform/interop_d3d10.hpp"
#include "platform/interop_d3d11.hpp"
#endif
#include <memory>
#include <string>
#include <thread>
#include <vector>
#include <atomic>
#include <cinttypes>
#include <cstdarg>
#include <mutex>


/**
 * HSA image object size in bytes (see HSA spec)
 */
#define HSA_IMAGE_OBJECT_SIZE 48

/**
 * HSA image object alignment in bytes (see HSA spec)
 */
#define HSA_IMAGE_OBJECT_ALIGNMENT 16

/**
 * HSA sampler object size in bytes (see HSA spec)
 */
#define HSA_SAMPLER_OBJECT_SIZE 32

/**
 * HSA sampler object alignment in bytes (see HSA spec)
 */
#define HSA_SAMPLER_OBJECT_ALIGNMENT 16

namespace amd::roc {
// (HSA_FENCE_SCOPE_AGENT << HSA_PACKET_HEADER_ACQUIRE_FENCE_SCOPE) invalidates I, K and L1
// (HSA_FENCE_SCOPE_SYSTEM << HSA_PACKET_HEADER_RELEASE_FENCE_SCOPE) invalidates L1, L2 and flushes
// L2

static constexpr uint16_t kInvalidAql = (HSA_PACKET_TYPE_INVALID << HSA_PACKET_HEADER_TYPE);

static constexpr uint16_t kBarrierPacketHeader =
    (HSA_PACKET_TYPE_BARRIER_AND << HSA_PACKET_HEADER_TYPE) | (1 << HSA_PACKET_HEADER_BARRIER) |
    (HSA_FENCE_SCOPE_SYSTEM << HSA_PACKET_HEADER_ACQUIRE_FENCE_SCOPE) |
    (HSA_FENCE_SCOPE_SYSTEM << HSA_PACKET_HEADER_RELEASE_FENCE_SCOPE);

static constexpr uint16_t kNopPacketHeader =
    (HSA_PACKET_TYPE_BARRIER_AND << HSA_PACKET_HEADER_TYPE) | (1 << HSA_PACKET_HEADER_BARRIER) |
    (HSA_FENCE_SCOPE_NONE << HSA_PACKET_HEADER_ACQUIRE_FENCE_SCOPE) |
    (HSA_FENCE_SCOPE_NONE << HSA_PACKET_HEADER_RELEASE_FENCE_SCOPE);

static constexpr uint16_t kBarrierPacketAcquireHeader =
    (HSA_PACKET_TYPE_BARRIER_AND << HSA_PACKET_HEADER_TYPE) | (1 << HSA_PACKET_HEADER_BARRIER) |
    (HSA_FENCE_SCOPE_SYSTEM << HSA_PACKET_HEADER_ACQUIRE_FENCE_SCOPE) |
    (HSA_FENCE_SCOPE_NONE << HSA_PACKET_HEADER_RELEASE_FENCE_SCOPE);

static constexpr uint16_t kBarrierVendorPacketHeader =
    (HSA_PACKET_TYPE_VENDOR_SPECIFIC << HSA_PACKET_HEADER_TYPE) | (1 << HSA_PACKET_HEADER_BARRIER) |
    (HSA_FENCE_SCOPE_SYSTEM << HSA_PACKET_HEADER_ACQUIRE_FENCE_SCOPE) |
    (HSA_FENCE_SCOPE_SYSTEM << HSA_PACKET_HEADER_RELEASE_FENCE_SCOPE);

static constexpr uint16_t kBarrierVendorPacketNopScopeHeader =
    (HSA_PACKET_TYPE_VENDOR_SPECIFIC << HSA_PACKET_HEADER_TYPE) | (1 << HSA_PACKET_HEADER_BARRIER) |
    (HSA_FENCE_SCOPE_NONE << HSA_PACKET_HEADER_ACQUIRE_FENCE_SCOPE) |
    (HSA_FENCE_SCOPE_NONE << HSA_PACKET_HEADER_RELEASE_FENCE_SCOPE);

static constexpr uint16_t kBarrierBit = 1 << HSA_PACKET_HEADER_BARRIER;

// A barrier-AND header with the barrier bit and fence scopes of the given header
static constexpr uint16_t BarrierAndHeader(uint16_t header) {
  constexpr uint16_t kTypeMask = ((1 << HSA_PACKET_HEADER_WIDTH_TYPE) - 1)
                                 << HSA_PACKET_HEADER_TYPE;
  return (header & ~kTypeMask) | (HSA_PACKET_TYPE_BARRIER_AND << HSA_PACKET_HEADER_TYPE);
}

namespace {

void CL_CALLBACK ReleasePinnedMemoryCallback(cl_event event, int32_t command_exec_status,
                                             void* user_data) {
  (void)event;
  (void)command_exec_status;
  std::vector<amd::Memory*>* pinned_memories =
      reinterpret_cast<std::vector<amd::Memory*>*>(user_data);
  for (amd::Memory* pinned_memory : *pinned_memories) {
    pinned_memory->release();
  }
  delete pinned_memories;
}

}  // namespace

double Timestamp::ticksToTime_ = 0;

static unsigned extractAqlBits(unsigned v, unsigned pos, unsigned width) {
  return (v >> pos) & ((1 << width) - 1);
};

// Build the " virtual_pipe_id=N," log prefix when queue-pipe distribution is on,
// otherwise an empty string. Writes into the caller-provided buffer so the
// returned pointer stays valid for the enclosing ClPrint call.
static inline const char* formatVirtualPipePrefix(char* buf, size_t bufLen, const Device& dev,
                                                  const hsa_queue_t* queue) {
  if (dev.settings().queue_pipe_dist_) {
    snprintf(buf, bufLen, " virtual_pipe_id=%zu,", queue->id % dev.NumHwPipes());
    return buf;
  }
  return "";
}

// AQL diagnostic lines are emitted either through the debug log (gated by log level)
// or unconditionally to stderr for hang analysis (VirtualGPU::AnalyzeAqlQueue). The
// only difference between the two is the output routine, so the formatting lives in
// one place and the sink selects fprintf vs ClPrint.
enum class AqlLogSink { kLog, kStderr };

// Format a printf-style string into a std::string.
static inline std::string aqlFormat(const char* format, ...) {
  va_list args;
  va_start(args, format);
  va_list args_copy;
  va_copy(args_copy, args);
  const int len = vsnprintf(nullptr, 0, format, args);
  va_end(args);
  std::string result;
  if (len > 0) {
    result.resize(static_cast<size_t>(len));
    vsnprintf(&result[0], static_cast<size_t>(len) + 1, format, args_copy);
  }
  va_end(args_copy);
  return result;
}

static inline void emitAqlLine(AqlLogSink sink, amd::LogLevel level, const std::string& msg) {
  if (sink == AqlLogSink::kStderr) {
    fprintf(stderr, "%s\n", msg.c_str());
  } else {
    ClPrint(level, amd::LOG_AQL, "%s", msg.c_str());
  }
}

static inline void logAqlDispatchPacket(const Device& dev, const hsa_queue_t* queue,
                                        uint16_t header, const hsa_kernel_dispatch_packet_t* pkt,
                                        uint64_t wptr, amd::CommandQueue::Priority priority,
                                        AqlLogSink sink = AqlLogSink::kLog) {
  char buf[32];
  const char* prefix = formatVirtualPipePrefix(buf, sizeof(buf), dev, queue);
  const uint64_t rptr = Hsa::queue_load_read_index_relaxed(queue);

  emitAqlLine(sink, amd::LOG_DETAIL_DEBUG, aqlFormat(
          "SWq=0x%zx, HWq=0x%zx, id=%d, priority=%d,%s Dispatch Header = "
          "0x%x (type=%d, barrier=%d, acquire=%d, release=%d), "
          "setup=%d, grid=[%u, %u, %u], workgroup=[%u, %u, %u], "
          "private_seg_size=%u, group_seg_size=%u, kernel_obj=0x%zx, "
          "kernarg_address=0x%zx, completion_signal=0x%zx, "
          "rptr=%" PRIu64 ", wptr=%" PRIu64,
          queue, queue->base_address, queue->id, static_cast<int>(priority), prefix, header,
          extractAqlBits(header, HSA_PACKET_HEADER_TYPE, HSA_PACKET_HEADER_WIDTH_TYPE),
          extractAqlBits(header, HSA_PACKET_HEADER_BARRIER, HSA_PACKET_HEADER_WIDTH_BARRIER),
          extractAqlBits(header, HSA_PACKET_HEADER_SCACQUIRE_FENCE_SCOPE,
                         HSA_PACKET_HEADER_WIDTH_SCACQUIRE_FENCE_SCOPE),
          extractAqlBits(header, HSA_PACKET_HEADER_SCRELEASE_FENCE_SCOPE,
                         HSA_PACKET_HEADER_WIDTH_SCRELEASE_FENCE_SCOPE),
          pkt->setup, pkt->grid_size_x, pkt->grid_size_y, pkt->grid_size_z,
          pkt->workgroup_size_x, pkt->workgroup_size_y, pkt->workgroup_size_z,
          pkt->private_segment_size, pkt->group_segment_size, pkt->kernel_object,
          pkt->kernarg_address, pkt->completion_signal.handle,
          rptr, wptr));
}

// The preloaded kernargs are split across three arrays separated by the interleaved
// header dwords, so map a logical dword index onto the right section.
static inline uint32_t metadataPreloadDword(
    const hsa_amd_metadata_kernel_dispatch_packet_t* meta, uint16_t dword_idx) {
  constexpr uint16_t kSection0Dwords = sizeof(meta->kernarg_preload_0_14) / sizeof(uint32_t);
  constexpr uint16_t kSection1Dwords = sizeof(meta->kernarg_preload_15_29) / sizeof(uint32_t);
  if (dword_idx < kSection0Dwords) {
    return meta->kernarg_preload_0_14[dword_idx];
  }
  if (dword_idx < kSection0Dwords + kSection1Dwords) {
    return meta->kernarg_preload_15_29[dword_idx - kSection0Dwords];
  }
  return meta->kernarg_preload_30_31[dword_idx - kSection0Dwords - kSection1Dwords];
}

static inline void logAqlMetadataPacket(const Device& dev, const hsa_queue_t* queue,
                                        const hsa_amd_metadata_kernel_dispatch_packet_t* meta,
                                        uint64_t wptr, AqlLogSink sink = AqlLogSink::kLog) {
  if (meta == nullptr) {
    return;
  }
  const auto& desc = meta->kernel_descriptor;

  // Dump the kernargs the preloader actually embedded in the packet. Hang analysis
  // can reach here with a corrupted descriptor, so clamp the length before indexing.
  constexpr uint16_t kMaxPreloadDwords =
      (sizeof(meta->kernarg_preload_0_14) + sizeof(meta->kernarg_preload_15_29) +
       sizeof(meta->kernarg_preload_30_31)) / sizeof(uint32_t);
  const uint16_t preloadDwords =
      std::min<uint16_t>(desc.kernarg_preload.length, kMaxPreloadDwords);
  char preloadBlob[kMaxPreloadDwords * 11 + 1];
  size_t preloadOffset = 0;
  for (uint16_t dword_idx = 0; dword_idx < preloadDwords; ++dword_idx) {
    preloadOffset += snprintf(preloadBlob + preloadOffset, sizeof(preloadBlob) - preloadOffset,
                              "%s0x%08x", (dword_idx == 0) ? "" : " ",
                              metadataPreloadDword(meta, dword_idx));
  }
  preloadBlob[preloadOffset] = '\0';

  // Dump the launch descriptor as a raw dword blob (13 dwords / 52 bytes).
  constexpr size_t kNumLaunchDescriptorDwords =
      sizeof(meta->launch_descriptor) / sizeof(uint32_t);
  const uint32_t* launchDwords = reinterpret_cast<const uint32_t*>(&meta->launch_descriptor);
  char launchDescriptorBlob[kNumLaunchDescriptorDwords * 11 + 1];
  size_t offset = 0;
  for (size_t dword_idx = 0; dword_idx < kNumLaunchDescriptorDwords; ++dword_idx) {
    offset += snprintf(launchDescriptorBlob + offset, sizeof(launchDescriptorBlob) - offset,
                       "%s0x%08x", (dword_idx == 0) ? "" : " ", launchDwords[dword_idx]);
  }

  emitAqlLine(sink, amd::LOG_EXTRA_DEBUG, aqlFormat(
          "SWq=0x%zx, HWq=0x%zx, id=%d, Metadata Packet [wptr=%" PRIu64 "]: "
          "header=[0x%x, 0x%x, 0x%x, 0x%x], event_id=0x%x, "
          "kernel_code_entry_byte_offset=0x%llx, compute_pgm_rsrc1=0x%x, compute_pgm_rsrc2=0x%x, "
          "compute_pgm_rsrc3=0x%x, kernel_code_properties=0x%x, "
          "kernarg_preload=[length=%u, offset=%u, dwords=[%s]], launch_descriptor=[%s]",
          queue, queue->base_address, queue->id, wptr,
          meta->header0, meta->header1, meta->header2, meta->header3, meta->event_id,
          static_cast<unsigned long long>(desc.kernel_code_entry_byte_offset),
          desc.compute_pgm_rsrc1, desc.compute_pgm_rsrc2, desc.compute_pgm_rsrc3,
          desc.kernel_code_properties, desc.kernarg_preload.length, desc.kernarg_preload.offset,
          preloadBlob, launchDescriptorBlob));
}

static inline void logAqlDispatchPacketExtended(
    const Device& dev, const hsa_queue_t* queue, uint16_t header,
    const hsa_amd_ext_kernel_dispatch_packet_t* pkt, uint64_t wptr,
    amd::CommandQueue::Priority priority,
    const hsa_amd_metadata_kernel_dispatch_packet_t* meta = nullptr,
    AqlLogSink sink = AqlLogSink::kLog) {
  char buf[32];
  const char* prefix = formatVirtualPipePrefix(buf, sizeof(buf), dev, queue);
  const uint64_t rptr = Hsa::queue_load_read_index_relaxed(queue);

  const bool is_format4 =
      pkt->amd_format == HSA_AMD_PACKET_TYPE_EXT_KERNEL_DISPATCH_LD;

  emitAqlLine(sink, amd::LOG_DETAIL_DEBUG, aqlFormat(
          "SWq=0x%zx, HWq=0x%zx, id=%d, priority=%d,%s Dispatch Header = "
          "0x%x (type=%d, barrier=%d, acquire=%d, release=%d), "
          "amd_format=%d, setup=%d, cluster_count=[%u, %u, %u], cluster_size=[%u, %u, %u], "
          "workgroup=[%u, %u, %u], private_seg_size=%u, group_seg_size=%u, "
          "group_mem_carveout=%u, kernel_obj=0x%zx, "
          "kernarg_address=0x%zx, %s=0x%zx, completion_signal=0x%zx, "
          "rptr=%" PRIu64 ", wptr=%" PRIu64,
          queue, queue->base_address, queue->id, static_cast<int>(priority), prefix, header,
          extractAqlBits(header, HSA_PACKET_HEADER_TYPE, HSA_PACKET_HEADER_WIDTH_TYPE),
          extractAqlBits(header, HSA_PACKET_HEADER_BARRIER, HSA_PACKET_HEADER_WIDTH_BARRIER),
          extractAqlBits(header, HSA_PACKET_HEADER_SCACQUIRE_FENCE_SCOPE,
                         HSA_PACKET_HEADER_WIDTH_SCACQUIRE_FENCE_SCOPE),
          extractAqlBits(header, HSA_PACKET_HEADER_SCRELEASE_FENCE_SCOPE,
                         HSA_PACKET_HEADER_WIDTH_SCRELEASE_FENCE_SCOPE),
          static_cast<int>(pkt->amd_format),
          pkt->setup, pkt->cluster_count_x, pkt->cluster_count_y, pkt->cluster_count_z,
          pkt->cluster_size_x, pkt->cluster_size_y, pkt->cluster_size_z, pkt->workgroup_size_x,
          pkt->workgroup_size_y, pkt->workgroup_size_z, pkt->private_segment_size,
          pkt->group_segment_size, static_cast<unsigned>(pkt->perf_hint.group_mem_carveout),
          pkt->kernel_object, pkt->kernarg_address,
          is_format4 ? "launch_descriptor" : "dep_signal",
          pkt->dep_signal.handle,
          pkt->completion_signal.handle, rptr, wptr));

  if (is_format4) {
    auto* ld = pkt->launch_descriptor;
    if (ld != nullptr) {
      emitAqlLine(sink, amd::LOG_DETAIL_DEBUG, aqlFormat("launch_desc version=%u, cu_enable=0x%x, "
                  "dispatch_granularity_limiter=%u, tg_chunk_size=%u", ld->version, ld->cu_enable,
                  ld->dispatch_granularity_limiter, ld->tg_chunk_size));
      for (int r = 0; r < AMD_LAUNCH_DESCRIPTOR_MAX_PREFETCH_REGIONS; ++r) {
        const auto& p = ld->prefetch[r];
        emitAqlLine(sink, amd::LOG_DETAIL_DEBUG, aqlFormat("prefetch[%d]: mode=%u, num_burst=%u, "
                    "burst_size=%u, stride=%u, addr=0x%x:%07x, temporal=%u, scope=%u", r, p.mode,
                   p.num_burst, p.burst_size, p.stride, p.addr_hi, p.addr_lo, p.temporal, p.scope));
      }
    }
  }

  logAqlMetadataPacket(dev, queue, meta, wptr, sink);
}

static inline void logAqlBarrierPacket(const Device& dev, const hsa_queue_t* queue,
                                       uint16_t header, const hsa_barrier_and_packet_t* pkt,
                                       uint64_t wptr, amd::CommandQueue::Priority priority,
                                       AqlLogSink sink = AqlLogSink::kLog) {
  char buf[32];
  const char* prefix = formatVirtualPipePrefix(buf, sizeof(buf), dev, queue);
  const uint64_t rptr = Hsa::queue_load_read_index_relaxed(queue);

  uint16_t pktType = extractAqlBits(header, HSA_PACKET_HEADER_TYPE, HSA_PACKET_HEADER_WIDTH_TYPE);
  const char* typeStr = (pktType == HSA_PACKET_TYPE_BARRIER_OR) ? "Barrier-OR" : "Barrier-AND";
  emitAqlLine(sink, amd::LOG_DETAIL_DEBUG, aqlFormat(
          "SWq=0x%zx, HWq=0x%zx, id=%d, priority=%d,%s %s Header = "
          "0x%x (type=%d, barrier=%d, acquire=%d, release=%d), "
          "dep_signal=[0x%zx, 0x%zx, 0x%zx, 0x%zx, 0x%zx], "
          "completion_signal=0x%zx, rptr=%" PRIu64 ", wptr=%" PRIu64,
          queue, queue->base_address, queue->id, static_cast<int>(priority), prefix, typeStr, header,
          pktType,
          extractAqlBits(header, HSA_PACKET_HEADER_BARRIER, HSA_PACKET_HEADER_WIDTH_BARRIER),
          extractAqlBits(header, HSA_PACKET_HEADER_SCACQUIRE_FENCE_SCOPE,
                         HSA_PACKET_HEADER_WIDTH_SCACQUIRE_FENCE_SCOPE),
          extractAqlBits(header, HSA_PACKET_HEADER_SCRELEASE_FENCE_SCOPE,
                         HSA_PACKET_HEADER_WIDTH_SCRELEASE_FENCE_SCOPE),
          pkt->dep_signal[0].handle, pkt->dep_signal[1].handle,
          pkt->dep_signal[2].handle, pkt->dep_signal[3].handle,
          pkt->dep_signal[4].handle,
          pkt->completion_signal.handle, rptr, wptr));
}

static inline void logAqlBarrierValuePacket(const Device& dev, const hsa_queue_t* queue,
                                            uint16_t header,
                                            const hsa_amd_barrier_value_packet_t* pkt,
                                            uint64_t wptr, amd::CommandQueue::Priority priority,
                                            AqlLogSink sink = AqlLogSink::kLog) {
  char buf[32];
  const char* prefix = formatVirtualPipePrefix(buf, sizeof(buf), dev, queue);
  const uint64_t rptr = Hsa::queue_load_read_index_relaxed(queue);

  emitAqlLine(sink, amd::LOG_DETAIL_DEBUG, aqlFormat(
          "SWq=0x%zx, HWq=0x%zx, id=%d, priority=%d,%s BarrierValue Header = 0x%x AmdFormat = 0x%x "
          "(type=%d, barrier=%d, acquire=%d, release=%d), "
          "signal=0x%zx, value=0x%llx, mask=0x%llx, cond=%s, "
          "completion_signal=0x%zx, rptr=%" PRIu64 ", wptr=%" PRIu64,
          queue, queue->base_address, queue->id, static_cast<int>(priority), prefix,
          header, HSA_AMD_PACKET_TYPE_BARRIER_VALUE,
          extractAqlBits(header, HSA_PACKET_HEADER_TYPE, HSA_PACKET_HEADER_WIDTH_TYPE),
          extractAqlBits(header, HSA_PACKET_HEADER_BARRIER, HSA_PACKET_HEADER_WIDTH_BARRIER),
          extractAqlBits(header, HSA_PACKET_HEADER_SCACQUIRE_FENCE_SCOPE,
                         HSA_PACKET_HEADER_WIDTH_SCACQUIRE_FENCE_SCOPE),
          extractAqlBits(header, HSA_PACKET_HEADER_SCRELEASE_FENCE_SCOPE,
                         HSA_PACKET_HEADER_WIDTH_SCRELEASE_FENCE_SCOPE),
          pkt->signal.handle, pkt->value, pkt->mask,
          pkt->cond == 0 ? "EQ" : pkt->cond == 1 ? "NE" : pkt->cond == 2 ? "LT" : "GTE",
          pkt->completion_signal.handle, rptr, wptr));
}

// ================================================================================================
void ProfilingSignal::CacheTimingData(hsa_agent_t gpu_device, bool completed, bool refresh) {
  // Lock needed as async handler thread can also touch this structure
  std::scoped_lock lock(lock_);

  // Return if timing is already cached. refresh translates it again with ROCr's current clock pair
  // (see below for when the signal is read); only an event, which holds the signal of its
  // completed use, passes it.
  if (cached_timing_.valid_ && !refresh) {
    return;
  }
  // A refresh of a compute or ABCE use reads the two ticks only once, in one 16-byte load: the
  // signal may be in device memory, where each load crosses PCIe. Later refreshes reuse them. The
  // ticks are translated as in CacheTimingFromTicks, end first: ROCr re-synchronizes its clock pair
  // only for a tick too far past the pair, so the start normally uses the same pair. ROCr below
  // handles an async-copy SDMA use (translated with its copy agent's clock) and zero ticks.
  if (refresh && timed_use_ && (!IsSdmaEngine(engine_) || (engine_ == HwQueueEngine::SdmaAbce))) {
    if (cached_timing_.end_tick_ == 0) {
      const auto* amd_signal = reinterpret_cast<const amd_signal_t*>(signal_.handle);
      uint64_t ticks[2];
      // After the loads that proved the use completed
      amd::streamingLoadFence();
      amd::streamingLoad16(ticks, &amd_signal->start_ts);
      cached_timing_.start_tick_ = ticks[0];
      cached_timing_.end_tick_ = ticks[1];
    }
    if ((cached_timing_.start_tick_ != 0) && (cached_timing_.end_tick_ != 0)) {
      Hsa::profiling_convert_tick_to_system_domain(gpu_device, cached_timing_.end_tick_,
                                                   &cached_timing_.end_);
      Hsa::profiling_convert_tick_to_system_domain(gpu_device, cached_timing_.start_tick_,
                                                   &cached_timing_.start_);
      cached_timing_.valid_ = true;
      return;
    }
  }

  // Wait for this signal to complete if not already done. The wait loads the value first, so a
  // device-memory signal skips this load, which crosses PCIe on a PCIe host.
  if (!completed && (in_device_memory_ || Hsa::signal_load_relaxed(signal_) > 0)) {
    WaitForSignal(signal_, /*active_wait=*/false, /*yield=*/false, in_device_memory_);
  }

  // Extract timing and cache it
  if (!timed_use_) {
    cached_timing_.start_ = 0;
    cached_timing_.end_ = 0;
  } else if (engine_ == HwQueueEngine::SdmaAbce) {
    // ABCE writes SDMA global-clock timestamps directly into the signal but
    // does not submit through ROCr's async-copy API.
    hsa_amd_profiling_dispatch_time_t time = {};
    Hsa::profiling_get_dispatch_time(gpu_device, signal_, &time);
    cached_timing_.start_ = time.start;
    cached_timing_.end_ = time.end;
  } else if (IsSdmaEngine(engine_)) {
    hsa_amd_profiling_async_copy_time_t time = {};
    Hsa::profiling_get_async_copy_time(signal_, &time);
    cached_timing_.start_ = time.start;
    cached_timing_.end_ = time.end;
  } else {
    hsa_amd_profiling_dispatch_time_t time = {};
    Hsa::profiling_get_dispatch_time(gpu_device, signal_, &time);
    cached_timing_.start_ = time.start;
    cached_timing_.end_ = time.end;
  }
  cached_timing_.valid_ = true;
}

// ================================================================================================
void ProfilingSignal::CacheTimingFromTicks(hsa_agent_t gpu_device, uint64_t start_tick,
                                           uint64_t end_tick) {
  std::scoped_lock lock(lock_);
  if (cached_timing_.valid_) {
    return;
  }
  // As ROCr's TranslateTime: a use without timestamps reports zeros, and the end translates
  // first so clock measurement jitter doesn't shorten the duration
  if (start_tick != 0 && end_tick != 0) {
    Hsa::profiling_convert_tick_to_system_domain(gpu_device, end_tick, &cached_timing_.end_);
    Hsa::profiling_convert_tick_to_system_domain(gpu_device, start_tick, &cached_timing_.start_);
  }
  cached_timing_.valid_ = true;
}

// ================================================================================================
// Process GPU timing for signals
// If single_signal is nullptr, processes all signals and clears the list
// If single_signal is provided, processes only that signal with merge enabled
void Timestamp::checkGpuTime(ProfilingSignal* single_signal, bool completed) {
  std::scoped_lock s(lock_);

  // For single signal mode, validate it exists in the list
  if (single_signal != nullptr) {
    auto it = std::find(signals_.begin(), signals_.end(), single_signal);
    if (it == signals_.end()) {
      return;
    }
  }

  if (HwProfiling()) {
    uint64_t start = std::numeric_limits<uint64_t>::max();
    uint64_t end = 0;
    uint64_t sdmaStart = std::numeric_limits<uint64_t>::max();
    uint64_t sdmaEnd = 0;

    // Process either single signal or all signals
    auto process_signal = [&](ProfilingSignal* sig) {
      // Skip signals already processed
      if (sig->flags_.timing_processed_) {
        return;
      }

      // Ignore the wait if runtime processes API callback, because the signal value is bigger
      // than expected and the value reset will occur after API callback is done
      if (GetCallbackSignal().handle == 0 || GetBlocking() == false) {
        ExtractSignalTiming(sig, start, end, sdmaStart, sdmaEnd, completed);
      }

      if (IsLogEnabled(amd::LOG_INFO, amd::LOG_TS) &&
          (command().GetBatchHead() == nullptr || command().profilingInfo().signal_required_ ||
           command().type() == CL_COMMAND_TASK)) {
        uint64_t sig_start, sig_end;
        sig->GetCachedTiming(sig_start, sig_end);
        amd_signal_t* amdSignal = reinterpret_cast<amd_signal_t*>(sig->signal_.handle);

        ClPrint(amd::LOG_INFO, amd::LOG_TS,
                "Signal = (0x%lx), Translated start/end = %ld / %ld, Elapsed = %ld ns, "
                "ticks start/end = %ld / %ld, Ticks elapsed = %ld, Engine = %u",
                sig->signal_.handle, sig_start, sig_end, sig_end - sig_start,
                amdSignal->start_ts, amdSignal->end_ts, amdSignal->end_ts - amdSignal->start_ts,
                sig->engine_);
      }
    };

    if (single_signal != nullptr) {
      process_signal(single_signal);
      // Remove the signal from the list after extracting its timing.
      // This prevents a stale entry when ActiveSignal() recycles and re-adds
      // the same ProfilingSignal — without this, the recycled signal appears
      // twice in signals_ and the first (stale) entry re-reads wrong HW timestamps.
      auto it = std::find(signals_.begin(), signals_.end(), single_signal);
      if (it != signals_.end()) {
        signals_.erase(it);
      }
    } else {
      for (auto it : signals_) {
        process_signal(it);
      }
      signals_.clear();
    }

    // Aggregate timing based on command type
    if (end != 0 || sdmaEnd != 0) {
      uint64_t final_start, final_end;
      const auto cmd_type = command().type();

      if (cmd_type == CL_COMMAND_COPY_BUFFER || cmd_type == CL_COMMAND_READ_BUFFER ||
          cmd_type == CL_COMMAND_WRITE_BUFFER || cmd_type == CL_COMMAND_COPY_BUFFER_RECT ||
          cmd_type == CL_COMMAND_READ_BUFFER_RECT || cmd_type == CL_COMMAND_WRITE_BUFFER_RECT) {
        // Copy/Read/Write — prefer SDMA timing, fall back to compute
        final_start = ((sdmaEnd != 0) ? sdmaStart : start) * ticksToTime_;
        final_end = ((sdmaEnd != 0) ? sdmaEnd : end) * ticksToTime_;
      } else {
        // Batch copy and all other commands — min/max across all engines
        final_start = std::min(sdmaEnd != 0 ? sdmaStart : start,
                               end != 0 ? start : sdmaStart) * ticksToTime_;
        final_end = std::max(sdmaEnd, end) * ticksToTime_;
      }

      if (!accum_ena_) {
        start_ = final_start;
        accum_ena_ = true;
      } else {
        start_ = std::min(start_, final_start);
      }
      end_ = std::max(end_, final_end);
    }
  }
}

// ================================================================================================
// Extract timing from a single signal and update accumulators
void Timestamp::ExtractSignalTiming(ProfilingSignal* signal,
                                    uint64_t& start, uint64_t& end,
                                    uint64_t& sdmaStart, uint64_t& sdmaEnd, bool completed) {
  // Ensure timing data is cached
  if (!signal->IsTimingCached()) {
    signal->CacheTimingData(gpu()->gpu_device(), completed);
  }

  // Get cached timing
  uint64_t sig_start, sig_end;
  signal->GetCachedTiming(sig_start, sig_end);

  // Lock signal for accessing engine_ and flags_
  std::scoped_lock sig_lock(signal->LockSignalOps());

  if (!signal->timed_use_) {
    signal->flags_.timing_processed_ = true;
    return;
  }

  // Guard against invalid timestamps from GPU (e.g. HW didn't write start_ts/end_ts).
  // TranslateTime returns 0 for these cases. Skip accumulation to avoid corrupting timing.
  if (sig_start == 0 || sig_end == 0 || sig_end < sig_start) {
    ClPrint(amd::LOG_WARNING, amd::LOG_TS,
            "Invalid signal timing: start=%lu, end=%lu, signal=0x%lx",
            sig_start, sig_end, signal->signal_.handle);
    signal->flags_.timing_processed_ = true;
    return;
  }

  // Update appropriate accumulators based on engine type
  if (IsSdmaEngine(signal->engine_)) {
    sdmaStart = std::min(sig_start, sdmaStart);
    sdmaEnd = std::max(sig_end, sdmaEnd);
  } else {
    start = std::min(sig_start, start);
    end = std::max(sig_end, end);
  }

  // Write graph dispatch timing into the slot assigned when its AQL packet was
  // reported. Signals can be drained early during queue-pool reuse, so appending
  // here would order timestamps by drain order rather than packet order.
  if (command().type() == CL_COMMAND_TASK &&
      signal->dispatch_slot_ != ProfilingSignal::kNoDispatchSlot) {
    static_cast<amd::AccumulateCommand&>(command()).setDispatchTiming(
        signal->dispatch_slot_, static_cast<uint64_t>(sig_start * ticksToTime_),
        static_cast<uint64_t>(sig_end * ticksToTime_));
  }

  signal->flags_.timing_processed_ = true;
}

// True while this thread is executing inside HsaAmdSignalHandler (the ROCr
// async-events thread). Device::releaseQueue uses it to defer the blocking
// queue_destroy off this thread and avoid a self-deadlock.
namespace {
thread_local bool tls_in_async_handler = false;
struct AsyncHandlerScope {
  AsyncHandlerScope() { tls_in_async_handler = true; }
  ~AsyncHandlerScope() { tls_in_async_handler = false; }
};
}  // namespace

bool InAsyncSignalHandler() { return tls_in_async_handler; }

// ================================================================================================
// Completes the batch of a signal's use. The returned VirtualGPU still holds the reference the
// handler registration took.
static VirtualGPU* ProcessAsyncSignal(hsa_signal_value_t value, Timestamp* ts) {
  VirtualGPU* const gpu = ts->gpu();

  // Save callback signal
  hsa_signal_t callback_signal = ts->GetCallbackSignal();

  ClPrint(amd::LOG_INFO, amd::LOG_SIG, "Handler: value(%d), timestamp(%p), callback_signal(0x%lx)",
          static_cast<uint32_t>(value), ts, callback_signal.handle);

  bool isBlocking = ts->GetBlocking();

  // Update the batch, since signal is complete
  gpu->updateCommandsState(ts->command().GetBatchHead());

  // Opportunistically try to release the HW queue if it's now idle
  // This helps reclaim queues in async workloads without explicit sync
  gpu->ReleaseHwQueue();

  // Reset API callback signal. It will release AQL queue and start commands processing
  if (callback_signal.handle != 0 && isBlocking) {
    Hsa::signal_subtract_relaxed(callback_signal, 1);
  }

  gpu->QueuedAsyncHandlers()--;
  return gpu;
}

// ================================================================================================
bool HsaAmdSignalHandler(hsa_signal_value_t value, void* arg) {
  AsyncHandlerScope async_scope;
  ProcessAsyncSignal(value, reinterpret_cast<Timestamp*>(arg))->release();
  // Return false, so the callback will not be called again for this signal
  return false;
}

// ================================================================================================
struct TrackedHandlerArg {
  Timestamp* ts;
  ProfilingSignal* signal;
};

static bool HsaAmdSignalHandlerTracked(hsa_signal_value_t value, void* arg) {
  AsyncHandlerScope async_scope;
  auto* tracked_arg = static_cast<TrackedHandlerArg*>(arg);
  Timestamp* ts = tracked_arg->ts;
  ProfilingSignal* signal = tracked_arg->signal;
  delete tracked_arg;
  VirtualGPU* gpu = ProcessAsyncSignal(value, ts);
  // Released while the VirtualGPU, whose tracker holds its own reference to the signal, is still
  // alive, so the signal is never destroyed on the handler thread
  signal->release();
  gpu->release();
  return false;
}

// ================================================================================================
bool VirtualGPU::MemoryDependency::create(size_t numMemObj) {
  if (numMemObj > 0) {
    // Allocate the array of memory objects for dependency tracking
    memObjectsInQueue_ = new MemoryState[numMemObj];
    if (nullptr == memObjectsInQueue_) {
      return false;
    }
    memset(memObjectsInQueue_, 0, sizeof(MemoryState) * numMemObj);
    maxMemObjectsInQueue_ = numMemObj;
  }

  return true;
}

// ================================================================================================
void VirtualGPU::MemoryDependency::validate(VirtualGPU& gpu, const Memory* memory, bool readOnly) {
  bool flushL1Cache = false;

  if (maxMemObjectsInQueue_ == 0) {
    // Sync AQL packets
    gpu.setAqlHeader(gpu.dispatchPacketHeader_);
    return;
  }

  uint64_t curStart = reinterpret_cast<uint64_t>(memory->getDeviceMemory());
  uint64_t curEnd = curStart + memory->size();

  // Loop through all memory objects in the queue and find dependency
  // @note don't include objects from the current kernel
  for (size_t j = 0; j < endMemObjectsInQueue_; ++j) {
    // Check if the queue already contains this mem object and
    // GPU operations aren't readonly
    uint64_t busyStart = memObjectsInQueue_[j].start_;
    uint64_t busyEnd = memObjectsInQueue_[j].end_;

    // Check if the start inside the busy region
    if ((((curStart >= busyStart) && (curStart < busyEnd)) ||
         // Check if the end inside the busy region
         ((curEnd > busyStart) && (curEnd <= busyEnd)) ||
         // Check if the start/end cover the busy region
         ((curStart <= busyStart) && (curEnd >= busyEnd))) &&
        // If the buys region was written or the current one is for write
        (!memObjectsInQueue_[j].readOnly_ || !readOnly)) {
      flushL1Cache = true;
      break;
    }
  }

  // Did we reach the limit?
  if (maxMemObjectsInQueue_ <= numMemObjectsInQueue_) {
    flushL1Cache = true;
  }

  if (flushL1Cache) {
    // Sync AQL packets
    gpu.setAqlHeader(gpu.dispatchPacketHeader_);

    // Clear memory dependency state
    const static bool All = true;
    clear(!All);
  }

  // Insert current memory object into the queue always,
  // since runtime calls flush before kernel execution and it has to keep
  // current kernel in tracking
  memObjectsInQueue_[numMemObjectsInQueue_].start_ = curStart;
  memObjectsInQueue_[numMemObjectsInQueue_].end_ = curEnd;
  memObjectsInQueue_[numMemObjectsInQueue_].readOnly_ = readOnly;
  numMemObjectsInQueue_++;
}

// ================================================================================================
void VirtualGPU::MemoryDependency::clear(bool all) {
  if (numMemObjectsInQueue_ > 0) {
    if (all) {
      endMemObjectsInQueue_ = numMemObjectsInQueue_;
    }

    // If the current launch didn't start from the beginning, then move the data
    if (0 != endMemObjectsInQueue_) {
      // Preserve all objects from the current kernel
      size_t i, j;
      for (i = 0, j = endMemObjectsInQueue_; j < numMemObjectsInQueue_; i++, j++) {
        memObjectsInQueue_[i].start_ = memObjectsInQueue_[j].start_;
        memObjectsInQueue_[i].end_ = memObjectsInQueue_[j].end_;
        memObjectsInQueue_[i].readOnly_ = memObjectsInQueue_[j].readOnly_;
      }
    } else if (numMemObjectsInQueue_ >= maxMemObjectsInQueue_) {
      // note: The array growth shouldn't occur under the normal conditions,
      // but in a case when SVM path sends the amount of SVM ptrs over
      // the max size of kernel arguments
      MemoryState* ptr = new MemoryState[maxMemObjectsInQueue_ << 1];
      if (nullptr == ptr) {
        numMemObjectsInQueue_ = 0;
        return;
      }
      maxMemObjectsInQueue_ <<= 1;
      memcpy(ptr, memObjectsInQueue_, sizeof(MemoryState) * numMemObjectsInQueue_);
      delete[] memObjectsInQueue_;
      memObjectsInQueue_ = ptr;
    }

    numMemObjectsInQueue_ -= endMemObjectsInQueue_;
    endMemObjectsInQueue_ = 0;
  }
}

// ================================================================================================
VirtualGPU::HwQueueTracker::~HwQueueTracker() {
  for (auto& signal : signal_list_) {
    CpuWaitForSignal(signal);
  }
  // Every consumer of a pinned wait owns a use, or precedes one, on this queue. ~VirtualGPU
  // drained the queue first, so that also holds for AQL waiters no fence use followed.
  ReleaseAllPins();
  for (auto& signal : signal_list_) {
    signal->release();
  }
  // Destroy all extra signals. Note: these signals must be idle already
  while (signal_pool_.size() != 0) {
    signal_pool_.top()->release();
    signal_pool_.pop();
  }
  while (signal_pool_irq_.size() != 0) {
    signal_pool_irq_.top()->release();
    signal_pool_irq_.pop();
  }
}

// ================================================================================================
VirtualGPU::RetiringSignalTracker::~RetiringSignalTracker() {
  // An armed signal holds 1 with no work behind it, and ~ProfilingSignal waits for a value above
  // 0 to drop. Its last use is only harvested when the signal is handed out again.
  auto disarm = [this](ProfilingSignal* signal) {
    if (signal->armed_) {
      StoreValue(signal, 0);
      ProcessSignalTiming(signal);
      signal->armed_ = false;
    }
  };
  for (ProfilingSignal* signal : signal_list_) {
    disarm(signal);
  }
  ReleasePins(/*release_all=*/true);
  ReleaseHeldSignals();
  for (ProfilingSignal* signal : spare_signals_) {
    disarm(signal);
    signal->release();
  }
  for (ProfilingSignal* signal : host_signals_) {
    disarm(signal);
    signal->release();
  }
  for (ProfilingSignal* signal : parked_signals_) {
    ProcessSignalTiming(signal);
    signal->release();
  }
  while (signal_pool_.size() != 0) {
    disarm(signal_pool_.top());
    signal_pool_.top()->release();
    signal_pool_.pop();
  }
  while (signal_pool_irq_.size() != 0) {
    disarm(signal_pool_irq_.top());
    signal_pool_irq_.top()->release();
    signal_pool_irq_.pop();
  }
}

// ================================================================================================
uint64_t VirtualGPU::HwQueueTracker::SignalAttributes(bool& interrupt) const {
  // Use interrupts when active wait is disabled to avoid extra polling on the CPU.
  interrupt |= !gpu_.dev().ActiveWait();
  // Check if the interrupt was requested for the signal
  return (interrupt && gpu_.dev().settings().system_scope_signal_) ? 0
                                                                   : HSA_AMD_SIGNAL_AMD_GPU_ONLY;
}

// ================================================================================================
bool VirtualGPU::HwQueueTracker::CreateSignal(ProfilingSignal* signal, bool interrupt) const {
  const uint64_t attributes = SignalAttributes(interrupt);
  if (HSA_STATUS_SUCCESS != Hsa::signal_create(0, 0, nullptr, attributes, &signal->signal_)) {
    return false;
  }
  signal->flags_.interrupt_ = interrupt;
  signal->event_id_ = amd_signal_from_handle(signal->signal_.handle)->event_id;
  return true;
}

// ================================================================================================
bool VirtualGPU::HwQueueTracker::CreateSignals(uint32_t count, bool interrupt,
                                               std::vector<ProfilingSignal*>& signals,
                                               bool device_memory) const {
  const uint64_t attributes = SignalAttributes(interrupt);
  std::vector<hsa_signal_t> handles(count);
  bool in_device_memory = false;
  if (!gpu_.dev().CreateSignals(count, 0, attributes, /*batched=*/gpu_.dev().QueueDeviceSignals(),
                                gpu_.dev().QueueDeviceSignals() && device_memory, handles.data(),
                                in_device_memory)) {
    return false;
  }
  signals.reserve(signals.size() + count);
  for (hsa_signal_t handle : handles) {
    ProfilingSignal* signal = new ProfilingSignal(gpu_.dev().SignalHints());
    signal->signal_ = handle;
    signal->flags_.interrupt_ = interrupt;
    signal->in_device_memory_ = in_device_memory;
    signal->event_id_ = amd_signal_from_handle(handle.handle)->event_id;
    signals.push_back(signal);
  }
  return true;
}

// ================================================================================================
bool VirtualGPU::HwQueueTracker::Create() {
  if (!CreateSignals(ROC_SIGNAL_POOL_SIZE, /*interrupt=*/false, signal_list_)) {
    return false;
  }
  // Add extra signals with the interrupts for the callbacks
  if (gpu_.dev().ActiveWait()) {
    constexpr uint32_t kNumIrqSignals = 5;
    constexpr bool kEnableInterrupt = true;
    std::vector<ProfilingSignal*> irq_signals;
    if (!CreateSignals(kNumIrqSignals, kEnableInterrupt, irq_signals)) {
      return false;
    }
    // Arms and fences them: another thread may submit their first use
    PreparePooledSignals(irq_signals);
    for (ProfilingSignal* signal : irq_signals) {
      signal_pool_irq_.push(signal);
    }
  }
  return true;
}

// ================================================================================================
void VirtualGPU::RetiringSignalTracker::PreparePooledSignals(
    const std::vector<ProfilingSignal*>& signals) {
  // Pooled signals stay armed, so a swap needs no store on the launch path
  for (ProfilingSignal* signal : signals) {
    StoreValue(signal, kInitSignalValueOne);
    signal->armed_ = true;
  }
  FlushStores();
}

// ================================================================================================
bool VirtualGPU::RetiringSignalTracker::IsRetired(const ProfilingSignal* signal) const {
  // A stream synchronize waits on the command's signal outside the tracker and only records the
  // completion in use_completion_
  return signal->use_retired_ ||
         (signal->use_completion_.load(std::memory_order_acquire) &
          ProfilingSignal::kUseCompleteBit) != 0 ||
         (signal->use_aql_slot_ != kInvalidAqlSlot && signal->use_queue_gen_ == queue_gen_ &&
          signal->use_aql_slot_ < retired_below_);
}

// ================================================================================================
void VirtualGPU::RetiringSignalTracker::MarkCompleted(ProfilingSignal* signal) {
  signal->use_retired_ = true;
  // A barrier-bit packet completes only after every packet before it
  if (signal->use_fence_ && signal->use_aql_slot_ != kInvalidAqlSlot &&
      signal->use_queue_gen_ == queue_gen_) {
    retired_below_ = std::max(retired_below_, signal->use_aql_slot_ + 1);
  }
}

// ================================================================================================
void VirtualGPU::RetiringSignalTracker::NoteFence(ProfilingSignal* signal) {
  if (fences_.size() == kMaxFences) {
    RefreshRetiredBelow();
    if (fences_.size() == kMaxFences) {
      fences_.pop_front();
    }
  }
  fences_.push_back({signal, signal->use_seq_, signal->use_aql_slot_});
}

// ================================================================================================
void VirtualGPU::RetiringSignalTracker::NoteQueueChange() {
  ClosePins();
  ++queue_gen_;
  retired_below_ = 0;
  fences_.clear();
}

// ================================================================================================
void VirtualGPU::RetiringSignalTracker::NoteQueueDrained() {
  ClosePins();
  for (PinnedWait& pin : pins_) {
    if (pin.close_seq != 0 && pin.queue_gen == queue_gen_) {
      pin.consumers_passed = true;
    }
  }
  ReleasePins();
}

// ================================================================================================
void VirtualGPU::RetiringSignalTracker::RefreshRetiredBelow() {
  hsa_queue_t* queue = gpu_.gpu_queue_;
  if (queue == nullptr) {
    return;
  }
  const uint64_t read_index = Hsa::queue_load_read_index_scacquire(queue);
  size_t num_passed = 0;
  while (num_passed < fences_.size() && fences_[num_passed].aql_slot < read_index) {
    ++num_passed;
  }
  if (num_passed == 0) {
    return;
  }
  const FenceUse& newest_passed = fences_[num_passed - 1];
  ProfilingSignal* signal = newest_passed.signal;
  // A signal re-armed for a newer use completed this one first
  if (signal->use_seq_ == newest_passed.use_seq) {
    if (!IsRetired(signal) && LoadValue(signal) > 0) {
      return;
    }
    MarkCompleted(signal);
  } else {
    retired_below_ = std::max(retired_below_, newest_passed.aql_slot + 1);
  }
  fences_.erase(fences_.begin(), fences_.begin() + num_passed);
}

// ================================================================================================
void VirtualGPU::RetiringSignalTracker::ProbeFence(size_t first_offset) {
  const size_t size = signal_list_.size();
  const size_t last_offset = std::min(first_offset + kArmBatch, size - 1);
  for (size_t offset = last_offset; offset >= first_offset; --offset) {
    ProfilingSignal* signal = signal_list_[(current_id_ + offset) % size];
    if (signal->use_fence_ && signal->use_aql_slot_ != kInvalidAqlSlot &&
        signal->use_queue_gen_ == queue_gen_ && !IsRetired(signal)) {
      if (LoadValue(signal) <= 0) {
        MarkCompleted(signal);
      }
      return;
    }
  }
}

// ================================================================================================
ProfilingSignal* VirtualGPU::RetiringSignalTracker::TakeSpare() {
  // Before allocating a new batch, reuse a plain signal that ActiveSignal swapped out for an
  // interrupt signal. It is armed (AcquireSlot armed the slot) and unused (swapped out before
  // BeginUse). Without this nothing takes from signal_pool_ but the reverse swap, so a launch that
  // records a start event adds one plain signal to signal_pool_ and takes one spare: signal_pool_
  // grows by one signal per launch and a new batch of kSpareBatch (64) signals is allocated every
  // 64 launches.
  if (spare_signals_.empty() && !signal_pool_.empty()) {
    ProfilingSignal* signal = signal_pool_.top();
    signal_pool_.pop();
    return signal;
  }
  if (spare_signals_.empty()) {
    if (!CreateSignals(kSpareBatch, /*interrupt=*/false, spare_signals_)) {
      return nullptr;
    }
    PreparePooledSignals(spare_signals_);
  }
  ProfilingSignal* spare = spare_signals_.back();
  spare_signals_.pop_back();
  return spare;
}

// ================================================================================================
ProfilingSignal* VirtualGPU::RetiringSignalTracker::TakeHostSignal() {
  if (host_signals_.empty()) {
    if (!CreateSignals(kSpareBatch, /*interrupt=*/false, host_signals_, /*device_memory=*/false)) {
      return nullptr;
    }
    PreparePooledSignals(host_signals_);
  }
  ProfilingSignal* host_signal = host_signals_.back();
  host_signals_.pop_back();
  return host_signal;
}

// ================================================================================================
void VirtualGPU::RetiringSignalTracker::PlaceForUse(bool host_memory) {
  ProfilingSignal* current = signal_list_[current_id_];
  if (current->in_device_memory_ != host_memory) {
    return;
  }
  ProfilingSignal* replacement = host_memory ? TakeHostSignal() : TakeSpare();
  if (replacement == nullptr) {
    return;
  }
  // A device allocation that fell back to host memory leaves nothing better to swap in
  if (replacement->in_device_memory_ == current->in_device_memory_) {
    spare_signals_.push_back(replacement);
    return;
  }
  (host_memory ? spare_signals_ : host_signals_).push_back(current);
  signal_list_[current_id_] = replacement;
}

// ================================================================================================
bool VirtualGPU::RetiringSignalTracker::ReplaceWithSpare(size_t slot) {
  ProfilingSignal* spare = TakeSpare();
  if (spare == nullptr) {
    return false;
  }
  parked_signals_.push_back(signal_list_[slot]);
  signal_list_[slot] = spare;
  return true;
}

// ================================================================================================
void VirtualGPU::RetiringSignalTracker::RecycleParked() {
  // A batch's holders release together, so recycling every free signal at once stalls the
  // submission that triggers it. A bounded number per call keeps pace with the parking, which is
  // at most kArmBatch per Reclaim too.
  const size_t num_scans = std::min(parked_signals_.size(), kArmBatch);
  ProfilingSignal* free_signals[kArmBatch];
  size_t num_free = 0;
  for (size_t scan = 0; scan < num_scans; ++scan) {
    ProfilingSignal* signal = parked_signals_.front();
    parked_signals_.pop_front();
    if (signal->referenceCount() > 1) {
      parked_signals_.push_back(signal);
      continue;
    }
    ProcessSignalTiming(signal);
    free_signals[num_free++] = signal;
  }
  // As in Reclaim, the arms follow the timing work and its locks
  for (size_t free_idx = 0; free_idx < num_free; ++free_idx) {
    ProfilingSignal* signal = free_signals[free_idx];
    StoreValue(signal, kInitSignalValueOne);
    signal->armed_ = true;
    // ActiveSignal swaps interrupt and host-memory signals in from their own pools
    if (signal->flags_.interrupt_ && gpu_.dev().ActiveWait()) {
      signal_pool_irq_.push(signal);
    } else if (!signal->in_device_memory_) {
      host_signals_.push_back(signal);
    } else {
      spare_signals_.push_back(signal);
    }
  }
}

// ================================================================================================
void VirtualGPU::RetiringSignalTracker::Reclaim() {
  RefreshRetiredBelow();
  RecycleParked();
  const size_t size = signal_list_.size();
  const ProfilingSignal* newest = signal_list_[current_id_];
  oldest_unretired_seq_ = IsRetired(newest) ? next_use_seq_ : newest->use_seq_;
  reclaim_stalled_ = false;
  size_t num_armed = 0;
  bool probed = false;
  RetiredSlot retired[kArmBatch];
  size_t num_retired = 0;
  // Walk from the oldest use toward the newest
  for (size_t offset = 1; offset < size; ++offset) {
    const size_t slot = (current_id_ + offset) % size;
    ProfilingSignal* signal = signal_list_[slot];
    if (signal->armed_) {
      ++num_armed;
      continue;
    }
    if (!probed && !IsRetired(signal)) {
      probed = true;
      ProbeFence(offset);
    }
    // Checked again: the probe may have retired this use
    const bool busy = !IsRetired(signal) && LoadValue(signal) > 0;
    if (busy || num_retired == kArmBatch) {
      oldest_unretired_seq_ = std::min(oldest_unretired_seq_, signal->use_seq_);
      reclaim_stalled_ = busy;
      break;
    }
    MarkCompleted(signal);
    retired[num_retired++] = {slot, num_armed};
    ++num_armed;
  }
  // A Timestamp still listing a signal reads its timestamps, which the next use overwrites
  CacheRetiredTiming(retired, num_retired);
  // The arms follow all the timing work: ProcessSignalTiming takes a lock, and a locked
  // instruction waits for every earlier non-temporal store to device memory to land
  ProfilingSignal* arm_signals[kArmBatch];
  size_t num_arms = 0;
  for (size_t retired_idx = 0; retired_idx < num_retired; ++retired_idx) {
    const size_t slot = retired[retired_idx].slot;
    ProfilingSignal* signal = signal_list_[slot];
    // Another holder, such as an event, a pinned GPU wait or a pending async handler, may still
    // read the old use
    if (signal->referenceCount() > 1) {
      if (!ReplaceWithSpare(slot)) {
        oldest_unretired_seq_ = std::min(oldest_unretired_seq_, signal->use_seq_);
        num_armed = retired[retired_idx].num_armed_before;
        break;
      }
    } else {
      ProcessSignalTiming(signal);
      arm_signals[num_arms++] = signal;
    }
  }
  for (size_t arm_idx = 0; arm_idx < num_arms; ++arm_idx) {
    StoreValue(arm_signals[arm_idx], kInitSignalValueOne);
    arm_signals[arm_idx]->armed_ = true;
  }
  // One flush publishes every arm before any of the slots is handed to a packet
  FlushStores();
  num_armed_ahead_ = num_armed;
  ReleasePins();
}

// ================================================================================================
void VirtualGPU::RetiringSignalTracker::CacheRetiredTiming(const RetiredSlot* retired,
                                                           size_t num_retired) {
  ProfilingSignal* timed[kArmBatch];
  size_t num_timed = 0;
  for (size_t retired_idx = 0; retired_idx < num_retired; ++retired_idx) {
    ProfilingSignal* signal = signal_list_[retired[retired_idx].slot];
    if (signal->ts_ != nullptr && signal->in_device_memory_ && !IsSdmaEngine(signal->engine_) &&
        !signal->IsTimingCached()) {
      timed[num_timed++] = signal;
    }
  }
  if (num_timed == 0) {
    return;
  }
  uint64_t ticks[kArmBatch][2];
  // After the loads that proved the uses retired
  amd::streamingLoadFence();
  for (size_t timed_idx = 0; timed_idx < num_timed; ++timed_idx) {
    const auto* amd_signal =
        reinterpret_cast<const amd_signal_t*>(timed[timed_idx]->signal_.handle);
    amd::streamingLoad16(ticks[timed_idx], &amd_signal->start_ts);
  }
  for (size_t timed_idx = 0; timed_idx < num_timed; ++timed_idx) {
    timed[timed_idx]->CacheTimingFromTicks(gpu_.gpu_device(), ticks[timed_idx][0],
                                           ticks[timed_idx][1]);
  }
}

// ================================================================================================
void VirtualGPU::RetiringSignalTracker::AcquireSlot() {
  const size_t next = (current_id_ + 1) % signal_list_.size();
  if (!signal_list_[next]->armed_) {
    Reclaim();
  }
  if (!signal_list_[next]->armed_) {
    ProfilingSignal* spare = (signal_list_.size() < max_signals_) ? TakeSpare() : nullptr;
    if (spare != nullptr) {
      // The GPU is about a full ring behind, so grow instead of stalling
      signal_list_.insert(signal_list_.begin() + next, spare);
    } else {
      ProfilingSignal* oldest = signal_list_[next];
      CpuWaitForSignal(oldest);
      MarkCompleted(oldest);
      const bool replaced = oldest->referenceCount() > 1 && ReplaceWithSpare(next);
      if (!replaced) {
        if (oldest->referenceCount() > 1) {
          LogError("No spare signal: reusing a signal that another holder may still wait on");
        }
        assert(oldest->referenceCount() == 1 && "Signal reuse conflicts with another holder!");
        StoreValue(oldest, kInitSignalValueOne);
        FlushStores();
        oldest->armed_ = true;
      }
    }
  }
  current_id_ = next;
  if (num_armed_ahead_ > 0) {
    --num_armed_ahead_;
  }
  if (num_armed_ahead_ < kLowWatermark && !reclaim_stalled_) {
    Reclaim();
  }
}

// ================================================================================================
void VirtualGPU::RetiringSignalTracker::ClosePins() {
  if (num_open_pins_ == 0 || gpu_.gpu_queue_ == nullptr) {
    return;
  }
  CloseOpenPins(Hsa::queue_load_write_index_relaxed(gpu_.gpu_queue_), queue_gen_);
}

// ================================================================================================
void VirtualGPU::RetiringSignalTracker::ReleasePins(bool release_all) {
  if (release_all) {
    ReleaseAllPins();
    return;
  }
  const size_t num_closed = pins_.size() - num_open_pins_;
  auto pin = pins_.begin();
  for (size_t closed_idx = 0; closed_idx < num_closed; ++closed_idx) {
    // AQL consumers precede close_aql and the others own a use below close_seq
    const bool consumers_passed =
        pin->consumers_passed || (pin->queue_gen == queue_gen_ && pin->close_aql <= retired_below_);
    if (consumers_passed && oldest_unretired_seq_ >= pin->close_seq) {
      pin->signal->release();
      pin = pins_.erase(pin);
    } else {
      ++pin;
    }
  }
}

// ================================================================================================
hsa_signal_value_t VirtualGPU::RetiringSignalTracker::LoadValue(
    const ProfilingSignal* signal) const {
  const volatile hsa_signal_value_t* value =
      &reinterpret_cast<const amd_signal_t*>(signal->signal_.handle)->value;
  const hsa_signal_value_t loaded = *value;
  // A host that needs no PCIe flush reaches device memory over coherent xGMI and caches it
  if (signal->in_device_memory_ && !gpu_.dev().PcieStoresNeedFlush()) {
    amd::cachelineEvict(value);
  }
  return loaded;
}

// ================================================================================================
void VirtualGPU::RetiringSignalTracker::StoreValue(ProfilingSignal* signal,
                                                   hsa_signal_value_t value) {
  auto* amd_signal = reinterpret_cast<amd_signal_t*>(signal->signal_.handle);
  if (signal->in_device_memory_) {
    // A plain store would bring the line into the cache of a host that maps device memory
    // write-back, and the CP's completion atomic on the signal would have to probe it
    amd::nontemporalStore64(&amd_signal->value, value);
    unflushed_store_ = signal;
    unflushed_value_ = value;
  } else {
    amd_signal->value = value;
  }
}

// ================================================================================================
void VirtualGPU::RetiringSignalTracker::FlushStores() {
  if (unflushed_store_ == nullptr) {
    return;
  }
  // StoreValue writes device-memory signals with non-temporal stores, which can stay in this
  // core until a fence, unseen by any GPU, including a peer that waits on the signal over XGMI
  amd::nontemporalStoreFence();
  // A device-memory ring receives the packets that use these signals through the same BAR after
  // the stores, in order, so only a system-memory ring needs the HDP flush
  if (!gpu_.dev().AqlRingsInDeviceMemory()) {
    gpu_.dev().FlushSignalStores(unflushed_store_->signal_, unflushed_value_);
  }
  unflushed_store_ = nullptr;
}

// ================================================================================================
hsa_signal_t VirtualGPU::HwQueueTracker::ActiveSignal(hsa_signal_value_t init_val, Timestamp* ts,
                                                      bool attach_signal, uint64_t aql_slot,
                                                      bool barrier_bit, bool timing_only) {
  amd::Command* cmd = gpu_.command();

  // If no signal is needed, decrement the refcount and clear the hw_event of current command
  if (!attach_signal) {
    if (nullptr != cmd) {
      if (cmd->HwEvent() != nullptr) {
        reinterpret_cast<ProfilingSignal*>(cmd->HwEvent())->release();
      }
      cmd->SetHwEvent(nullptr);
    }
    return hsa_signal_t{0};
  }

  AcquireSlot();

  bool enqueHandler = false;
  if (ts != nullptr) {
    enqueHandler =
        (ts->command().Callback() != nullptr || ts->command().GetBatchHead() != nullptr) &&
        !ts->command().CpuWaitRequested();
  }
  bool use_irq = enqueHandler || (IS_WINDOWS && gpu_.ForceIrq());
  // Check if the signal doesn't match the requested one.
  // Note: runtime needs the interrupts for the callbacks and the marker events, but it can reuse
  // the non-interrupt signals for the regular dispatches
  if ((signal_list_[current_id_]->flags_.interrupt_ != use_irq) && gpu_.dev().ActiveWait()) {
    // Use different stacks if an interrupt is required or not.
    // @note: if runtime needs an interrupt, then the tracking list replaces the original signal
    // with the interrupt signal and saves the signal without interrupt, or vise versa
    auto& pool_get = (use_irq) ? signal_pool_irq_ : signal_pool_;
    auto& pool_save = (use_irq) ? signal_pool_ : signal_pool_irq_;

    // Check if a free signal in the pop stack isn't available
    if (pool_get.empty()) {
      std::unique_ptr<ProfilingSignal> signal(new ProfilingSignal(gpu_.dev().SignalHints()));
      if ((signal != nullptr) && CreateSignal(signal.get(), use_irq)) {
        PreparePooledSignals({signal.get()});
        pool_get.push(signal.release());
      }
    }
    // Make sure a free signal exists and replace it in the current slot
    if (!pool_get.empty()) {
      pool_save.push(signal_list_[current_id_]);
      signal_list_[current_id_] = pool_get.top();
      pool_get.pop();
    }
  }
  if (!use_irq) {
    // An SDMA submission reads and flushes a device-memory signal across the bus
    PlaceForUse(timing_only || IsSdmaEngine(engine_));
  }
  ProfilingSignal* prof_signal = signal_list_[current_id_];
  const bool blocking_callback = enqueHandler && ts->command().Callback() != nullptr &&
                                 ts->command().Callback()->blocking_;
  BeginUse(prof_signal, init_val, aql_slot, barrier_bit, blocking_callback);
  prof_signal->binary_use_ = (init_val == kInitSignalValueOne) && !blocking_callback;
  prof_signal->timed_use_ = true;
  prof_signal->flags_.timing_processed_ = false;
  prof_signal->engine_ = engine_;
  prof_signal->ResetCachedTiming();

  // Release any existing HwEvent before setting new one for the same command
  VirtualGPU::AttachHwEvent(cmd, prof_signal);

  if (ts != nullptr) {
    // Save HSA signal earlier to make sure the possible callback will have a valid
    // value for processing
    ts->retain();
    prof_signal->ts_ = ts;
    ts->AddProfilingSignal(prof_signal);
    // If an enqueue handler is requested, set up marker/callback handling that updates the batch
    // upon HSA signal completion
    if (enqueHandler) {
      uint32_t init_value = kInitSignalValueOne;
      // If API callback is enabled, then use a blocking signal for AQL queue.
      // HSA signal will be acquired in SW and released after HSA signal callback
      if (ts->command().Callback() != nullptr) {
        bool blocking = ts->command().Callback()->blocking_;
        ts->SetCallbackSignal(prof_signal->signal_, blocking);
        // Blocks AQL queue from further processing
        if (blocking) {
          Hsa::signal_add_relaxed(prof_signal->signal_, 1);
          init_value += 1;
        }
      }
      gpu_.QueuedAsyncHandlers()++;
      ts->gpu()->retain();
      if (HSA_STATUS_SUCCESS != SetAsyncHandler(prof_signal, ts, init_value)) {
        gpu_.QueuedAsyncHandlers()--;
        ts->gpu()->release();
        LogError("hsa_amd_signal_async_handler() failed to set the handler!");
      } else {
        ClPrint(amd::LOG_INFO, amd::LOG_SIG,
                "Set Handler: handle(0x%lx), timestamp(%p), blocking CB=%d",
                prof_signal->signal_.handle, prof_signal,
                ts->command().Callback() != nullptr && ts->GetBlocking());
      }
    }
  }
  return prof_signal->signal_;
}

// ================================================================================================
std::vector<hsa_signal_t>& VirtualGPU::HwQueueTracker::WaitingSignal(HwQueueEngine engine,
                                                                     uint32_t abce_ring) {
  bool explicit_wait = false;
  const bool same_abce_ring =
      engine == HwQueueEngine::SdmaAbce && engine_ == HwQueueEngine::SdmaAbce &&
      abce_ring != kInvalidAbceRing && abce_ring == abce_ring_;
  // Reset all current waiting signals
  waiting_signals_.clear();
  NoteWaitsSubmitted();

  // Does runtime switch the active engine?
  if (engine != engine_) {
    // Yes, return the signal from the previous operation for a wait
    explicit_wait = true;
  } else {
    // Unknown engine in use, hence return a wait signal always
    if (engine == HwQueueEngine::Unknown) {
      explicit_wait = true;
    } else {
      // Check if skip wait optimization is enabled. It will try to predict the same engine in ROCr
      // and ignore the signal wait, relying on in-order engine execution.
      if (engine == HwQueueEngine::SdmaAbce) {
        explicit_wait = !same_abce_ring;
      } else if (engine != HwQueueEngine::Compute) {
        explicit_wait = true;
      }
    }
  }
  engine_ = engine;
  abce_ring_ = engine == HwQueueEngine::SdmaAbce ? abce_ring : kInvalidAbceRing;

  // Check if a wait is required
  if (explicit_wait) {
    bool skip_internal_signal = false;

    for (uint32_t i = 0; i < external_signals_.size(); ++i) {
      // If external signal matches internal one, then skip it
      if (external_signals_[i]->signal_.handle == signal_list_[current_id_]->signal_.handle) {
        skip_internal_signal = true;
      }
    }
    // Add the oldest signal into the tracking for a wait
    if (!skip_internal_signal) {
      external_signals_.push_back(signal_list_[current_id_]);
    }
  }

  // Validate all signals for the wait and skip already completed
  for (uint32_t i = 0; i < external_signals_.size(); ++i) {
    const Settings& settings = gpu_.dev().settings();
    // DEBUG_CLR_GRAPH_FAST_LAUNCH: a signal in device memory (graph signals, device-memory queue
    // signals) is not read: the read crosses the host link, on PCIe it waits for the
    // write-combined packet stores ahead of it, on A+A (device memory mapped write-back) it
    // leaves the line in the CPU cache for the CP to probe, and the CP checks the wait anyway.
    // Only a wait the host bookkeeping proves retired, with no read, is left out
    const bool unread = DEBUG_CLR_GRAPH_FAST_LAUNCH && external_signals_[i]->in_device_memory_ &&
                        !settings.cpu_wait_for_signal_;
    // Early signal status check
    if (unread ? !IsKnownRetired(external_signals_[i]) : IsBusy(external_signals_[i])) {
      if (settings.cpu_wait_for_signal_) {
        // Wait on CPU for completion if requested
        CpuWaitForSignal(external_signals_[i]);
      } else {
        // Add HSA signal for tracking on GPU. Compute callers wait in AQL packets, the others
        // hand the waits to ROCr operations that each complete a use of this tracker.
        waiting_signals_.push_back(external_signals_[i]->signal_);
        gpu_.TrackWait(*external_signals_[i]);
        NoteGpuWait(external_signals_[i], engine == HwQueueEngine::Compute);
      }
    }
  }
  external_signals_.clear();

  // Append raw signals added via AddDynamicQueueWait (e.g. IPC dep signals)
  for (auto& s : dynamic_queue_waits_) {
    waiting_signals_.push_back(s);
  }
  dynamic_queue_waits_.clear();

  // Return the array of waiting HSA signals
  return waiting_signals_;
}

// ================================================================================================
void VirtualGPU::HwQueueTracker::NoteGpuWait(ProfilingSignal* signal, bool aql_waiter) {
  // Keep the owner from rearming the signal before the GPU waiter reads it
  signal->retain();
  PinnedWait pin{signal};
  pin.aql_waiter = aql_waiter;
  pins_.push_back(pin);
  ++num_open_pins_;
}

// ================================================================================================
void VirtualGPU::HwQueueTracker::CloseOpenPins(uint64_t close_aql, uint64_t queue_gen) {
  for (auto pin = pins_.end() - num_open_pins_; pin != pins_.end(); ++pin) {
    pin->close_seq = next_use_seq_;
    pin->close_aql = close_aql;
    pin->queue_gen = queue_gen;
  }
  num_open_pins_ = 0;
}

// ================================================================================================
void VirtualGPU::HwQueueTracker::ReleaseAllPins() {
  for (PinnedWait& pin : pins_) {
    pin.signal->release();
  }
  pins_.clear();
  num_open_pins_ = 0;
  for (ProfilingSignal* signal : unfenced_pins_) {
    signal->release();
  }
  unfenced_pins_.clear();
  for (ProfilingSignal* signal : stale_pins_) {
    signal->release();
  }
  stale_pins_.clear();
}

// ================================================================================================
bool VirtualGPU::HwQueueTracker::CpuWaitForSignal(ProfilingSignal* signal) {
  // Wait for the current signal to complete. The wait loads the value first, so a device-memory
  // signal skips this load, which crosses PCIe on a PCIe host.
  if (signal->in_device_memory_ || Hsa::signal_load_relaxed(signal->signal_) > 0) {
    ClPrint(amd::LOG_DEBUG, amd::LOG_COPY, "Host wait on completion_signal=0x%zx",
            signal->signal_.handle);
    if (!WaitForSignal(signal->signal_, gpu_.ActiveWait(), /*yield=*/false,
                       signal->in_device_memory_)) {
      LogPrintfError("Failed signal [0x%lx] wait", signal->signal_);
      return false;
    }
  }

  ProcessSignalTiming(signal);
  return true;
}

// ================================================================================================
void VirtualGPU::HwQueueTracker::ProcessSignalTiming(ProfilingSignal* signal) {
  // Process this signal's timing before signal reuse
  // This copies timing to the Timestamp
  if (signal->ts_ != nullptr) {
    signal->ts_->checkGpuTime(signal, /*completed=*/true);
    signal->ts_->release();
    signal->ts_ = nullptr;
  } else {
    // No timestamp, so no timing to read
    std::scoped_lock lock(signal->LockSignalOps());
    signal->flags_.timing_processed_ = true;
  }
}

// ================================================================================================
bool VirtualGPU::HwQueueTracker::WaitCurrent() {
  return CpuWaitForSignal(signal_list_[current_id_]);
}

// ================================================================================================
void VirtualGPU::LegacySignalTracker::AcquireSlot() {
  bool new_signal = false;

  // Peep signal +2 ahead to see if its done
  auto temp_id = (current_id_ + 2) % signal_list_.size();

  // If GPU is still busy with processing, then add more signals to avoid more frequent stalls
  if (Hsa::signal_load_relaxed(signal_list_[temp_id]->signal_) > 0) {
    std::unique_ptr<ProfilingSignal> signal(new ProfilingSignal(gpu_.dev().SignalHints()));
    if ((signal != nullptr) && CreateSignal(signal.get())) {
      // Find valid new index
      ++current_id_ %= signal_list_.size();
      // Insert the new signal into the current slot and ignore any wait
      signal_list_.insert(signal_list_.begin() + current_id_, signal.release());
      new_signal = true;
    }
  }

  // If it's the new signal, then the wait can be avoided.
  // That will allow to grow the list of signals without stalls
  if (!new_signal) {
    // Find valid index
    ++current_id_ %= signal_list_.size();
    // Make sure the previous operation on the current signal is done
    if (WaitCurrent()) {
      NoteCompleted(signal_list_[current_id_]);
    }

    // Have to wait the next signal in the queue to avoid a race condition between
    // a GPU waiter(which may be not triggered yet) and CPU signal reset below
    WaitNext();

    // The GPU waiters, beyond the one owning the next slot, that a pin protects may be done
    ReleaseCompletedPins();
    if (signal_list_[current_id_]->referenceCount() > 1 && pins_.size() > num_open_pins_) {
      // Several operations polled the signal, such as the ops of one batch copy. They are
      // usually long done, which saves replacing the signal.
      ProbeCompleted();
      ReleaseCompletedPins();
    }
  }

  if (signal_list_[current_id_]->referenceCount() > 1) {
    // The signal was assigned to the global marker's event, hence runtime can't reuse it
    // and needs a new signal
    std::unique_ptr<ProfilingSignal> signal(new ProfilingSignal(gpu_.dev().SignalHints()));

    // Ensure that signals of the same type are created with the same interrupt flag,
    // as the tracking list depends on this for reuse.
    if ((signal != nullptr) && CreateSignal(signal.get(), signal_list_[current_id_]->flags_.interrupt_)) {
      signal_list_[current_id_]->release();
      signal_list_[current_id_] = signal.release();
    } else {
      assert(!"ProfilingSignal reallocation failed! Marker has a conflict with signal reuse!");
    }
  }
}

// ================================================================================================
void VirtualGPU::HwQueueTracker::BeginUse(ProfilingSignal* signal, hsa_signal_value_t init_val,
                                          uint64_t aql_slot, bool barrier_bit,
                                          bool blocking_callback) {
  signal->StartUse();
  ArmForUse(signal, init_val, aql_slot, barrier_bit, blocking_callback);
}

// ================================================================================================
void VirtualGPU::LegacySignalTracker::ArmForUse(ProfilingSignal* signal,
                                                hsa_signal_value_t init_val, uint64_t aql_slot,
                                                bool barrier_bit, bool /*blocking_callback*/) {
  // Reset the signal and return
  Hsa::signal_silent_store_relaxed(signal->signal_, init_val);
  signal->use_seq_ = next_use_seq_++;
  signal->use_fence_ = barrier_bit && aql_slot != kInvalidAqlSlot;
  if (signal->use_fence_) {
    NoteFenceUse(signal->use_seq_);
  }
}

// ================================================================================================
void VirtualGPU::LegacySignalTracker::NoteWaitsSubmitted() {
  if (num_open_pins_ == 0) {
    return;
  }
  // Compacts the open pins that stay in pins_ toward the front of the open range
  const auto open_begin = pins_.end() - num_open_pins_;
  auto kept = open_begin;
  for (auto pin = open_begin; pin != pins_.end(); ++pin) {
    if (!pin->aql_waiter) {
      // Each consumer owns a use issued since the WaitingSignal call
      pin->close_seq = next_use_seq_;
    } else if (pin->close_seq == 0) {
      // A consumer may be an AQL packet without a signal, such as the barrier ahead of a kernel,
      // so only a later fence use proves that it passed the wait
      unfenced_pins_.push_back(pin->signal);
      continue;
    }
    *kept++ = *pin;
  }
  pins_.erase(kept, pins_.end());
  num_open_pins_ = 0;
}

// ================================================================================================
void VirtualGPU::LegacySignalTracker::NoteFenceUse(uint64_t fence_seq) {
  // The callers publish the AQL packets consuming a WaitingSignal result before the next use's
  // packet, so the fence follows them on the queue even while their pins are open. The pins
  // awaiting a fence when the HW queue changed are not in unfenced_pins_ any more (see
  // NoteQueueChange), so every one of them was published on the queue of this fence.
  for (auto pin = pins_.end() - num_open_pins_; pin != pins_.end(); ++pin) {
    if (pin->aql_waiter && pin->close_seq == 0) {
      pin->close_seq = fence_seq + 1;
    }
  }
  // The closed pins in pins_ closed at most at fence_seq, before this use was issued, so the
  // fenced pins go after them, ahead of the open ones, and keep close_seq non-decreasing. Only the
  // first fence after a WaitingSignal call finds unfenced pins, so the open ones close at
  // fence_seq + 1 or later.
  for (ProfilingSignal* signal : unfenced_pins_) {
    PinnedWait pin{signal, fence_seq + 1};
    pin.aql_waiter = true;
    pins_.insert(pins_.end() - num_open_pins_, pin);
  }
  unfenced_pins_.clear();
}

// ================================================================================================
void VirtualGPU::LegacySignalTracker::NoteQueueChange() {
  // The pins of the last WaitingSignal call stay open until the next one, so between submissions
  // their consumers are all published, on the queue that is being left. Close them first, which
  // moves the pins of AQL waiters that no fence followed to unfenced_pins_.
  NoteWaitsSubmitted();
  // The HW queue may change while the old one still holds the AQL consumers of these pins, as in
  // ReacquireQueueExcluding(). A fence use on the new queue doesn't order them, so they are kept
  // until the tracker is destroyed, like the pins of RetiringSignalTracker from an earlier queue.
  stale_pins_.insert(stale_pins_.end(), unfenced_pins_.begin(), unfenced_pins_.end());
  unfenced_pins_.clear();
}

// ================================================================================================
void VirtualGPU::LegacySignalTracker::NoteQueueDrained() {
  // The queue's last packet completed, and packets are processed in order, so every consumer of
  // a pin awaiting a fence passed its wait, including those of the last WaitingSignal call, which
  // closing its pins moves to unfenced_pins_
  NoteWaitsSubmitted();
  for (ProfilingSignal* signal : unfenced_pins_) {
    signal->release();
  }
  unfenced_pins_.clear();
}

// ================================================================================================
hsa_status_t VirtualGPU::LegacySignalTracker::SetAsyncHandler(ProfilingSignal* signal,
                                                              Timestamp* ts,
                                                              hsa_signal_value_t init_value) {
  return Hsa::signal_async_handler(signal->signal_, HSA_SIGNAL_CONDITION_LT, init_value,
                                   &HsaAmdSignalHandler, ts);
}

// ================================================================================================
bool VirtualGPU::LegacySignalTracker::IsBusy(const ProfilingSignal* signal) const {
  return Hsa::signal_load_relaxed(signal->signal_) > 0;
}

// ================================================================================================
void VirtualGPU::LegacySignalTracker::WaitNext() {
  size_t next = (current_id_ + 1) % signal_list_.size();
  ProfilingSignal* signal = signal_list_[next];
  // Only wait, there is no need to save timestamp for the next signal
  // It will be saved when the signal is actually used
  if (WaitForSignal(signal->signal_, gpu_.ActiveWait(), /*yield=*/false,
                    signal->in_device_memory_)) {
    NoteCompleted(signal);
  }
}

// ================================================================================================
void VirtualGPU::LegacySignalTracker::NoteCompleted(const ProfilingSignal* signal) {
  completed_below_seq_ = std::max(completed_below_seq_, signal->use_seq_ + 1);
}

// ================================================================================================
void VirtualGPU::LegacySignalTracker::ProbeCompleted() {
  // close_seq never decreases along pins_, so the newest closed pin needs the most uses
  const uint64_t needed_seq = pins_[pins_.size() - num_open_pins_ - 1].close_seq;
  const size_t size = signal_list_.size();
  // From the use after the next slot's toward the newest
  for (size_t offset = 2; offset < size && completed_below_seq_ < needed_seq; ++offset) {
    const ProfilingSignal* signal = signal_list_[(current_id_ + offset) % size];
    // Signals without a use in flight, unused or rolled back, prove nothing
    if (signal->use_seq_ < completed_below_seq_) {
      continue;
    }
    if (IsBusy(signal)) {
      break;
    }
    NoteCompleted(signal);
  }
}

// ================================================================================================
void VirtualGPU::LegacySignalTracker::ReleaseCompletedPins() {
  // The consumers of a pin own a use below its close_seq, or precede the fence use below it on
  // the AQL queue. A pin still awaiting its fence is not in pins_ and blocks nothing.
  while (pins_.size() > num_open_pins_ && pins_.front().close_seq <= completed_below_seq_) {
    pins_.front().signal->release();
    pins_.pop_front();
  }
}

// ================================================================================================
void VirtualGPU::LegacySignalTracker::ResetCurrentSignal() {
  // Only ROCr operations fail after taking their use, and those are never fences that closed pins
  assert(!signal_list_[current_id_]->use_fence_ && "Rolled back a fence use!");
  // Reset the signal and return
  Hsa::signal_silent_store_relaxed(signal_list_[current_id_]->signal_, 0);
  // The use never ran. Its slot is reused next, out of use order, so its wait proves nothing.
  signal_list_[current_id_]->use_seq_ = 0;
  // Fallback to the previous signal
  current_id_ = (current_id_ == 0) ? (signal_list_.size() - 1) : (current_id_ - 1);
}

// ================================================================================================
void VirtualGPU::RetiringSignalTracker::ArmForUse(ProfilingSignal* signal,
                                                  hsa_signal_value_t init_val, uint64_t aql_slot,
                                                  bool barrier_bit, bool blocking_callback) {
  assert(signal->armed_ && "Tracked signal handed out without arming!");
  signal->armed_ = false;
  if (init_val != kInitSignalValueOne) {
    StoreValue(signal, init_val);
    FlushStores();
  }
  // ROCr reads SDMA and blit packets from rings in system memory, which can overtake the stores
  if (engine_ != HwQueueEngine::Compute && signal->in_device_memory_ &&
      gpu_.dev().AqlRingsInDeviceMemory()) {
    gpu_.dev().FlushSignalStores(signal->signal_, init_val);
  }
  signal->use_seq_ = next_use_seq_++;
  signal->use_aql_slot_ = blocking_callback ? kInvalidAqlSlot : aql_slot;
  signal->use_fence_ = barrier_bit;
  signal->use_queue_gen_ = queue_gen_;
  signal->use_retired_ = false;
  if (barrier_bit && signal->use_aql_slot_ != kInvalidAqlSlot) {
    NoteFence(signal);
  }
}

// ================================================================================================
hsa_status_t VirtualGPU::RetiringSignalTracker::SetAsyncHandler(ProfilingSignal* signal,
                                                                Timestamp* ts,
                                                                hsa_signal_value_t init_value) {
  // The handler's reference keeps the tracker from rearming the signal until the handler
  // sampled the value and harvested the timing
  signal->retain();
  auto* tracked_arg = new TrackedHandlerArg{ts, signal};
  const hsa_status_t result = Hsa::signal_async_handler(
      signal->signal_, HSA_SIGNAL_CONDITION_LT, init_value, &HsaAmdSignalHandlerTracked,
      tracked_arg);
  if (HSA_STATUS_SUCCESS != result) {
    signal->release();
    delete tracked_arg;
  }
  return result;
}

// ================================================================================================
bool VirtualGPU::RetiringSignalTracker::IsBusy(const ProfilingSignal* signal) const {
  return !IsKnownRetired(signal) && LoadValue(signal) > 0;
}

// ================================================================================================
bool VirtualGPU::RetiringSignalTracker::IsKnownRetired(const ProfilingSignal* signal) const {
  return signal == signal_list_[current_id_] && IsRetired(signal);
}

// ================================================================================================
void VirtualGPU::RetiringSignalTracker::NoteWaitsSubmitted() { ClosePins(); }

// ================================================================================================
void VirtualGPU::RetiringSignalTracker::NoteGpuWait(ProfilingSignal* signal, bool aql_waiter) {
  // The command whose packets wait holds the pin until it completes, which follows the wait. A
  // queue that only waits, such as a graph side queue, never retires uses of its own to release
  // queue pins
  amd::Command* waiter = gpu_.command();
  if (waiter != nullptr) {
    // Keep the owner from rearming the signal before the GPU waiter reads it
    signal->retain();
    waiter->PinHwEvent(signal);
    return;
  }
  HwQueueTracker::NoteGpuWait(signal, aql_waiter);
}

// ================================================================================================
void VirtualGPU::RetiringSignalTracker::HoldSignal(ProfilingSignal* signal) {
  signal->retain();
  held_signals_.push_back(signal);
}

// ================================================================================================
void VirtualGPU::RetiringSignalTracker::ReleaseHeldSignals(size_t mark) {
  for (size_t i = mark; i < held_signals_.size(); ++i) {
    held_signals_[i]->release();
  }
  held_signals_.resize(std::min(mark, held_signals_.size()));
}

// ================================================================================================
void VirtualGPU::HwQueueTracker::KeepUntilRetired(const std::vector<void*>& pins) {
  for (void* pin : pins) {
    reinterpret_cast<ProfilingSignal*>(pin)->release();
  }
  ReleaseHeldSignals();
}

// ================================================================================================
void VirtualGPU::RetiringSignalTracker::KeepUntilRetired(const std::vector<void*>& pins) {
  // The references move into open pins, which close at the current queue position
  for (void* pin : pins) {
    pins_.push_back(PinnedWait{reinterpret_cast<ProfilingSignal*>(pin)});
  }
  for (ProfilingSignal* signal : held_signals_) {
    pins_.push_back(PinnedWait{signal});
  }
  num_open_pins_ += pins.size() + held_signals_.size();
  held_signals_.clear();
  ClosePins();
}

// ================================================================================================
bool VirtualGPU::RetiringSignalTracker::WaitCurrent() {
  if (!HwQueueTracker::WaitCurrent()) {
    return false;
  }
  MarkCompleted(signal_list_[current_id_]);
  return true;
}

// ================================================================================================
void VirtualGPU::RetiringSignalTracker::ResetCurrentSignal() {
  ProfilingSignal* signal = signal_list_[current_id_];
  // Fallback to the previous signal
  current_id_ = (current_id_ == 0) ? (signal_list_.size() - 1) : (current_id_ - 1);
  // The failed use never ran, so the slot is idle and proves nothing about earlier packets
  if (!fences_.empty() && fences_.back().signal == signal &&
      fences_.back().use_seq == signal->use_seq_) {
    fences_.pop_back();
  }
  StoreValue(signal, 0);
  // Fences the store: another thread may re-arm the slot next, and this store must not land after
  FlushStores();
  signal->use_retired_ = true;
  signal->use_aql_slot_ = kInvalidAqlSlot;
  // The slot now precedes the armed ones, so the next reclaim recounts them
  num_armed_ahead_ = 0;
}

// ================================================================================================
bool VirtualGPU::processMemObjects(const amd::Kernel& kernel, const_address params,
                                   size_t& ldsAddress, bool cooperativeGroups,
                                   bool& imageBufferWrtBack,
                                   std::vector<device::Memory*>& wrtBackImageBuffer) {
  Kernel& hsaKernel =
      const_cast<Kernel&>(static_cast<const Kernel&>(*(kernel.getDeviceKernel(dev()))));
  const amd::KernelSignature& signature = kernel.signature();
  const amd::KernelParameters& kernelParams = kernel.parameters();

  if (!cooperativeGroups && memoryDependency().maxMemObjectsInQueue() != 0) {
    // AQL packets
    setAqlHeader(dispatchPacketHeaderNoSync_);
  }

  amd::Memory* const* memories =
      reinterpret_cast<amd::Memory* const*>(params + kernelParams.memoryObjOffset());

  // HIP shouldn't use cache coherency layer at any time
  if (!amd::IS_HIP) {
    // Process cache coherency first, since the extra transfers may affect
    // other mem dependency tracking logic: TS and signalWrite()
    for (uint i = 0; i < signature.numMemories(); ++i) {
      amd::Memory* mem = memories[i];
      if (mem != nullptr) {
        roc::Memory* gpuMem = dev().getGpuMemory(mem);
        // Don't sync for internal objects, since they are not shared between devices
        if (gpuMem->owner()->getVirtualDevice() == nullptr) {
          // Synchronize data with other memory instances if necessary
          gpuMem->syncCacheFromHost(*this);
        }
      }
    }
  }

  // Mark the tracker with a new kernel, so it can avoid checks of the aliased objects
  memoryDependency().newKernel();

  bool deviceSupportFGS = 0 != dev().isFineGrainedSystem(true);
  bool supportFineGrainedSystem = deviceSupportFGS;
  FGSStatus status = kernelParams.getSvmSystemPointersSupport();
  switch (status) {
    case FGS_YES:
      if (!deviceSupportFGS) {
        return false;
      }
      supportFineGrainedSystem = true;
      break;
    case FGS_NO:
      supportFineGrainedSystem = false;
      break;
    case FGS_DEFAULT:
    default:
      break;
  }

  size_t count = kernelParams.getNumberOfSvmPtr();
  size_t execInfoOffset = kernelParams.getTotalSize();
  bool sync = true;

  amd::Memory* memory = nullptr;
  // get svm non arugment information
  void* const* svmPtrArray = reinterpret_cast<void* const*>(params + execInfoOffset);
  for (size_t i = 0; i < count; i++) {
    memory = amd::MemObjMap::FindMemObj(svmPtrArray[i]);
    if (nullptr == memory) {
      if (!supportFineGrainedSystem) {
        return false;
      } else if (sync) {
        // Sync AQL packets
        setAqlHeader(dispatchPacketHeader_);
        // Clear memory dependency state
        const static bool All = true;
        memoryDependency().clear(!All);
        continue;
      }
    } else {
      Memory* rocMemory = static_cast<Memory*>(memory->getDeviceMemory(dev()));
      if (nullptr != rocMemory) {
        // Synchronize data with other memory instances if necessary
        rocMemory->syncCacheFromHost(*this);

        const static bool IsReadOnly = false;
        // Validate SVM passed in the non argument list
        memoryDependency().validate(*this, rocMemory, IsReadOnly);
      } else {
        return false;
      }
    }
  }

  // Check all parameters for the current kernel
  for (size_t i = 0; i < signature.numParameters(); ++i) {
    const amd::KernelParameterDescriptor& desc = signature.at(i);
    Memory* gpuMem = nullptr;
    amd::Memory* mem = nullptr;

    // Find if current argument is a buffer
    if (desc.type_ == T_POINTER) {
      if (desc.addressQualifier_ == CL_KERNEL_ARG_ADDRESS_LOCAL) {
        // Align the LDS on the alignment requirement of type pointed to
        ldsAddress = amd::alignUp(ldsAddress, desc.info_.arrayIndex_);
        if (desc.size_ == 8) {
          // Save the original LDS size
          uint64_t ldsSize = *reinterpret_cast<const uint64_t*>(params + desc.offset_);
          // Patch the LDS address in the original arguments with an LDS address(offset)
          WriteAqlArgAt(const_cast<address>(params), ldsAddress, desc.size_, desc.offset_);
          // Add the original size
          ldsAddress += ldsSize;
        } else {
          // Save the original LDS size
          uint32_t ldsSize = *reinterpret_cast<const uint32_t*>(params + desc.offset_);
          // Patch the LDS address in the original arguments with an LDS address(offset)
          uint32_t ldsAddr = ldsAddress;
          WriteAqlArgAt(const_cast<address>(params), ldsAddr, desc.size_, desc.offset_);
          // Add the original size
          ldsAddress += ldsSize;
        }
      } else {
        uint32_t index = desc.info_.arrayIndex_;
        mem = memories[index];
        const void* globalAddress = *reinterpret_cast<const void* const*>(params + desc.offset_);
        if (mem == nullptr) {
          ClPrint(amd::LOG_DEBUG, amd::LOG_KERN, "Arg%d: %s %s = ptr:%p ", i, desc.typeName_.c_str(),
                  desc.name_.c_str(), globalAddress);
          //! This condition is for SVM fine-grain
          if (dev().isFineGrainedSystem(true)) {
            // Sync AQL packets
            setAqlHeader(dispatchPacketHeader_);
            // Clear memory dependency state
            const static bool All = true;
            memoryDependency().clear(!All);
          }
        } else {
          gpuMem = static_cast<Memory*>(mem->getDeviceMemory(dev()));

          const void* globalAddress = *reinterpret_cast<const void* const*>(params + desc.offset_);
          ClPrint(amd::LOG_DEBUG, amd::LOG_KERN, "Arg%d: %s %s = ptr:%p obj:[%p-%p]", i,
                  desc.typeName_.c_str(), desc.name_.c_str(), globalAddress,
                  gpuMem->getDeviceMemory(),
                  reinterpret_cast<address>(gpuMem->getDeviceMemory()) + mem->getSize());

          // Validate memory for a dependency in the queue
          memoryDependency().validate(*this, gpuMem, (desc.info_.readOnly_ == 1));

          assert((desc.addressQualifier_ == CL_KERNEL_ARG_ADDRESS_GLOBAL ||
                  desc.addressQualifier_ == CL_KERNEL_ARG_ADDRESS_CONSTANT) &&
                 "Unsupported address qualifier");

          const bool readOnly = (desc.typeQualifier_ == CL_KERNEL_ARG_TYPE_CONST) ||
                                ((mem->getMemFlags() & CL_MEM_READ_ONLY) != 0);

          if (!readOnly) {
            mem->signalWrite(&dev());
          }

          if (desc.info_.oclObject_ == amd::KernelParameterDescriptor::ImageObject) {
            Image* image = static_cast<Image*>(mem->getDeviceMemory(dev()));

            const uint64_t image_srd = image->getHsaImageObject().handle;
            assert(amd::isMultipleOf(image_srd, sizeof(image_srd)));
            WriteAqlArgAt(const_cast<address>(params), image_srd, sizeof(image_srd), desc.offset_);

            // Check if synchronization has to be performed
            if (image->CopyImageBuffer() != nullptr) {
              Memory* devBuf = dev().getGpuMemory(mem->parent());
              amd::Coord3D offs(0);
              Image* devCpImg = static_cast<Image*>(dev().getGpuMemory(image->CopyImageBuffer()));
              amd::Image* img = mem->asImage();

              // Copy memory from the original image buffer into the backing store image
              (void)blitMgr().copyBufferToImage(*devBuf, *devCpImg, offs, offs, img->getRegion(),
                                                true, img->getRowPitch(), img->getSlicePitch());
              // Make sure the copy operation is done
              setAqlHeader(dispatchPacketHeader_);
              // Use backing store SRD as the replacment
              const uint64_t srd = devCpImg->getHsaImageObject().handle;
              WriteAqlArgAt(const_cast<address>(params), srd, sizeof(srd), desc.offset_);

              // If it's not a read only resource, then runtime has to write back
              if (!desc.info_.readOnly_) {
                wrtBackImageBuffer.push_back(mem->getDeviceMemory(dev()));
                imageBufferWrtBack = true;
              }
            }
          }
        }
      }
    } else if (desc.type_ == T_QUEUE) {
      uint32_t index = desc.info_.arrayIndex_;
      const amd::DeviceQueue* queue =
          reinterpret_cast<amd::DeviceQueue* const*>(params + kernelParams.queueObjOffset())[index];

      if (!createVirtualQueue(queue->size()) || !createSchedulerParam()) {
        return false;
      }
      uint64_t vqVA = getVQVirtualAddress();
      WriteAqlArgAt(const_cast<address>(params), vqVA, sizeof(vqVA), desc.offset_);
    } else if (desc.type_ == T_VOID) {
      const_address srcArgPtr = params + desc.offset_;
      if (desc.info_.oclObject_ == amd::KernelParameterDescriptor::ReferenceObject) {
        void* mem = allocKernArg(desc.size_, 128);
        memcpy(mem, srcArgPtr, desc.size_);
        const auto it = hsaKernel.patch().find(desc.offset_);
        WriteAqlArgAt(const_cast<address>(params), mem, sizeof(void*), it->second);
      }

      if (IsLogEnabled(amd::LOG_INFO, amd::LOG_KERN)) {
        if (desc.size_ > 8) {
          std::string bytes = "0x";
          constexpr size_t kMaxBytes = 64;
          for (size_t j = 0; j < std::min(desc.size_, kMaxBytes); j++) {
            char byteStr[4];
            snprintf(byteStr, sizeof(byteStr), "%02x ",
                     reinterpret_cast<const uint8_t*>(srcArgPtr)[j]);
            bytes += byteStr;
          }
          if (desc.size_ > kMaxBytes) {
            bytes += "...";
          }
          ClPrint(amd::LOG_DEBUG, amd::LOG_KERN, "Arg%d: %s %s = %s (size:0x%x)", i,
                  desc.typeName_.c_str(), desc.name_.c_str(), bytes.c_str(), desc.size_);
        } else {
          ClPrint(amd::LOG_DEBUG, amd::LOG_KERN, "Arg%d: %s %s = val:0x%lx (size:0x%x)", i,
                  desc.typeName_.c_str(), desc.name_.c_str(),
                  (desc.size_ == 1)   ? *reinterpret_cast<const uint8_t*>(srcArgPtr)
                  : (desc.size_ == 2) ? *reinterpret_cast<const uint16_t*>(srcArgPtr)
                  : (desc.size_ == 4) ? *reinterpret_cast<const uint32_t*>(srcArgPtr)
                  : (desc.size_ == 8) ? *reinterpret_cast<const uint64_t*>(srcArgPtr)
                                      : 0LL,
                  desc.size_);
        }
      }
    } else if (desc.type_ == T_SAMPLER) {
      uint32_t index = desc.info_.arrayIndex_;
      const amd::Sampler* sampler =
          reinterpret_cast<amd::Sampler* const*>(params + kernelParams.samplerObjOffset())[index];

      device::Sampler* devSampler = sampler->getDeviceSampler(dev());

      uint64_t sampler_srd = devSampler->hwSrd();
      WriteAqlArgAt(const_cast<address>(params), sampler_srd, sizeof(sampler_srd), desc.offset_);
    }
  }

  if (hsaKernel.program()->hasGlobalStores()) {
    // Sync AQL packets
    setAqlHeader(dispatchPacketHeader_);
    // Clear memory dependency state
    const static bool All = true;
    memoryDependency().clear(!All);
  }

  return true;
}

// ================================================================================================
void VirtualGPU::TrackSignal(bool has_signal) {
  if (has_signal) {
    ProfilingSignal* signal = Barriers().GetLastSignal();
    signal->barrier_queue_id_ = gpu_queue_->id;
    signal->barrier_slot_ =
        (last_barrier_bit_slot_ == last_write_index_) ? last_write_index_ : kInvalidAqlSlot;
  }
  if (!graph_stream_ && !graph_replay_ &&
      amd::activity_prof::tool_attached.load(std::memory_order_relaxed)) {
    regular_work_->SetLastSignal(this, has_signal ? Barriers().GetLastSignal() : nullptr);
  }
}

// ================================================================================================
void VirtualGPU::TrackWait(const ProfilingSignal& signal) const {
  if (signal.barrier_slot_ != kInvalidAqlSlot) {
    auto& slot = waited_slots_[signal.barrier_queue_id_];
    slot = std::max(slot, signal.barrier_slot_);
  }
}

// ================================================================================================
void VirtualGPU::PinQueue(bool graph_stream) {
  std::scoped_lock lock(execution());
  queue_pinned_ = true;
  if (graph_stream && !graph_stream_) {
    roc_device_.AdjustGraphBindings(gpu_queue_, 1);
    graph_stream_ = true;
  }
}

// ================================================================================================
void VirtualGPU::UnpinQueue() {
  std::scoped_lock lock(execution());
  queue_pinned_ = false;
  if (graph_stream_) {
    roc_device_.AdjustGraphBindings(gpu_queue_, -1);
    graph_stream_ = false;
  }
}

// ================================================================================================
void VirtualGPU::SetGpuQueue(hsa_queue_t* queue) {
  if (gpu_queue_ != queue) {
    if (regular_work_ != nullptr) regular_work_->RemoveStream(this);
    last_aql_packet_slot_ = kInvalidAqlSlot;
    last_barrier_bit_slot_ = kInvalidAqlSlot;
    barriers_->NoteQueueChange();
  }
  gpu_queue_ = queue;

  cached_read_dispatch_id_ = 0;
  // The cached queue-progress state belongs to the previously assigned HW queue. When the HW
  // queue changes (released back to / reacquired from the shared dynamic-queue pool), that state
  // is stale: the write indices refer to a different queue. Reset to the "empty queue" sentinel
  // so IsQueueIdle() reports idle for the freshly assigned queue.
  last_write_index_ = kInvalidQueueIndex;
  last_packet_with_signal_index_ = kInvalidQueueIndex;

  if (queue) {
    auto extras = roc_device_.GetQueueExtras(queue);
    device_mem_ring_buf_ = extras.deviceMemRingBuf;
    use_movdir64b_ = roc_device_.info().movdir64b_ && device_mem_ring_buf_;
    doorbell_ptr_ = extras.doorbellPtr;
    largest_aql_barrier_bit_slot_ = extras.largestAqlBarrierBitSlot;
    regular_work_ = extras.regularWork;
    serialize_aql_header_publish_ = extras.serializeAqlHeaderPublish;
    metadata_preloader_.SetQueueBase(extras.metadataRingBuffer,
                                     roc_device_.MetadataVersionHeader());
  } else {
    device_mem_ring_buf_ = false;
    use_movdir64b_ = false;
    doorbell_ptr_ = nullptr;
    largest_aql_barrier_bit_slot_.reset();
    regular_work_.reset();
    serialize_aql_header_publish_.reset();
    metadata_preloader_.SetQueueBase(nullptr, roc_device_.MetadataVersionHeader());
  }
}

// ================================================================================================
void VirtualGPU::AcquireHwQueueIfNeeded() {
  if (!dedicated_queue_ && gpu_queue_ == nullptr) {
    SetGpuQueue(roc_device_.AcquireActiveQueue(priority_, last_hwq_));
    if (graph_stream_) roc_device_.AdjustGraphBindings(gpu_queue_, 1);
    last_hwq_ = nullptr;
    if (gpu_queue_ == nullptr) {
      LogError("Runtime failed to acquire a HW queue!");
    }
  }
}

// ================================================================================================
void VirtualGPU::AcquireQueueWithPreference() {
  std::scoped_lock lock(execution());
  // Graph launch: only reattach when a preferred queue was actually saved by SetPreferredQueue().
  if (last_hwq_ != nullptr) {
    AcquireHwQueueIfNeeded();
  }
}

// ================================================================================================
bool VirtualGPU::ReacquireQueueExcluding(const std::unordered_set<uint64_t>& excluded_ids) {
  std::scoped_lock lock(execution());
  if (gpu_queue_ != nullptr) {
    // Detach from the current queue: decrements refCount in the pool but never
    // destroys the queue.
    // Unlike ReleaseActiveQueue, this is unconditional — we are switching queues,
    // not conditionally reclaiming under pressure.
    if (graph_stream_) roc_device_.AdjustGraphBindings(gpu_queue_, -1);
    roc_device_.releaseQueue(gpu_queue_, std::vector<uint32_t>{}, false, true);
    gpu_queue_ = nullptr;
  }
  SetGpuQueue(roc_device_.AcquireActiveQueue(priority_, nullptr, &excluded_ids));
  if (graph_stream_) roc_device_.AdjustGraphBindings(gpu_queue_, 1);
  return gpu_queue_ != nullptr;
}

// ================================================================================================
void VirtualGPU::SelectGraphQueues(device::VirtualDevice* const* streams, size_t count,
                                   std::unordered_set<uint64_t>& avoid) {
  if (count == 0 || roc_device_.settings().max_hw_queues_ <= 1) return;

  uint64_t launch_qid = 0;
  std::pair<uint64_t, uint64_t> inline_waited[8];
  std::vector<std::pair<uint64_t, uint64_t>> heap_waited;
  size_t waited_count = 0;
  {
    std::scoped_lock launch_lock(execution());
    if (gpu_queue_ == nullptr) return;
    launch_qid = gpu_queue_->id;
    waited_count = waited_slots_.size();
    if (waited_count <= std::size(inline_waited)) {
      size_t idx = 0;
      for (const auto& kv : waited_slots_) inline_waited[idx++] = kv;
    } else {
      heap_waited.assign(waited_slots_.begin(), waited_slots_.end());
    }
  }
  const auto* waited_data =
      (waited_count <= std::size(inline_waited)) ? inline_waited : heap_waited.data();

  struct LockedStream {
    VirtualGPU* vgpu = nullptr;
    std::unique_lock<std::recursive_mutex> lock;
  };
  constexpr size_t kInlineStreams = 8;
  LockedStream inline_locked[kInlineStreams];
  Device::GraphQueueMove inline_moves[kInlineStreams];
  std::vector<LockedStream> heap_locked;
  std::vector<Device::GraphQueueMove> heap_moves;
  LockedStream* locked = inline_locked;
  Device::GraphQueueMove* moves = inline_moves;
  if (count > kInlineStreams) {
    heap_locked.resize(count);
    heap_moves.resize(count);
    locked = heap_locked.data();
    moves = heap_moves.data();
  }

  size_t eligible = 0;
  for (size_t i = 0; i < count; ++i) {
    auto* vgpu = static_cast<VirtualGPU*>(streams[i]);
    std::unique_lock<std::recursive_mutex> lock(vgpu->execution());
    if (!vgpu->graph_stream_ || vgpu->dedicated_queue_ || vgpu->gpu_queue_ == nullptr ||
        vgpu->GetStateFlag(kCooperative) || !vgpu->cuMask_.empty()) {
      continue;
    }
    locked[eligible] = LockedStream{vgpu, std::move(lock)};
    moves[eligible] = Device::GraphQueueMove{vgpu->gpu_queue_, vgpu->last_aql_packet_slot_, nullptr};
    ++eligible;
  }
  if (eligible == 0) return;

  roc_device_.SelectGraphQueues(moves, eligible, avoid, launch_qid, waited_data, waited_count);

  for (size_t i = 0; i < eligible; ++i) {
    if (moves[i].selected != nullptr) {
      locked[i].vgpu->SetGpuQueue(moves[i].selected);
    }
  }
}

// ================================================================================================
uint64_t VirtualGPU::getQueueID() {
  std::scoped_lock lock(execution());
  AcquireHwQueueIfNeeded();
  return gpu_queue_->id;
}

// ================================================================================================
static inline void packet_store_release(uint32_t* packet, uint16_t header, uint16_t rest) {
#if IS_WINDOWS
  std::atomic_ref<uint32_t> atomic_header(*packet);
  atomic_header.store(header | (rest << 16), std::memory_order_release);
#else
  __atomic_store_n(packet, header | (rest << 16), __ATOMIC_RELEASE);
#endif
}

// ================================================================================================
std::string VirtualGPU::AnalyzeAqlQueue() const {
  static constexpr char kBannerRule[] =
      "****************************************************************************";

  fprintf(stderr, "\n%s\n", kBannerRule);
  fprintf(stderr, "*** GPU HANG ANALYSIS - VGPU(%p) Queue(%p)\n", this, gpu_queue_);
  fprintf(stderr, "%s\n", kBannerRule);

  // The body has several early exits; running it as a separate call keeps them from
  // skipping the closing rule.
  const std::string kernelName = AnalyzeAqlQueueBody();

  fprintf(stderr, "%s\n\n", kBannerRule);
  return kernelName;
}

// ================================================================================================
std::string VirtualGPU::AnalyzeAqlQueueBody() const {
  std::string kernelName = "<not identified>";
  const uint32_t queueMask = gpu_queue_->size - 1;
  const uint64_t index = Hsa::queue_load_write_index_relaxed(gpu_queue_);
  const uint64_t read = Hsa::queue_load_read_index_relaxed(gpu_queue_);

  if (index <= read) {
    fprintf(stderr, "VGPU(%p) Queue(%p) is idle\n", this, gpu_queue_);
    return kernelName;
  }

  // Skip the drained (INVALID) packets to find the stuck one.
  int valid_packet_idx = 0;
  constexpr int kAqlSearchWindow = 32;
  while (valid_packet_idx < kAqlSearchWindow) {
    auto* aql_loc = &(reinterpret_cast<hsa_kernel_dispatch_packet_t*>(
        gpu_queue_->base_address))[(read + valid_packet_idx) & queueMask];
    if (extractAqlBits(aql_loc->header, HSA_PACKET_HEADER_TYPE, HSA_PACKET_HEADER_WIDTH_TYPE) ==
        HSA_PACKET_TYPE_INVALID) {
      valid_packet_idx++;
    } else {
      break;
    }
  }
  if (valid_packet_idx == kAqlSearchWindow) {
    fprintf(stderr, "VGPU(%p) Queue(%p). Couldn't find the hang AQL packet!\n", this, gpu_queue_);
    return kernelName;
  }

  const uint64_t slot = (read + valid_packet_idx) & queueMask;
  auto* aql_loc =
      &(reinterpret_cast<hsa_kernel_dispatch_packet_t*>(gpu_queue_->base_address))[slot];
  const hsa_kernel_dispatch_packet_t packet = *aql_loc;
  const uint16_t header = packet.header;
  const auto pkt_type = extractAqlBits(header, HSA_PACKET_HEADER_TYPE, HSA_PACKET_HEADER_WIDTH_TYPE);
  const auto* meta = metadata_preloader_.GetMetadataPacket(slot);

  auto lookupKernelName = [&](uint64_t kernel_object) {
    auto it = dev().KernelMap().find(kernel_object);
    if (it != dev().KernelMap().end()) {
      kernelName = it->second.getDemangledName();
    } else {
      fprintf(stderr, "VGPU(%p) Queue(%p). Couldn't find kernel\n", this, gpu_queue_);
    }
  };

  // Reuse the shared AQL packet formatters with the stderr sink so hang analysis
  // and the debug log print identical packet detail, including the metadata blob.
  if (pkt_type == HSA_PACKET_TYPE_VENDOR_SPECIFIC) {
    auto* vendor_hdr = reinterpret_cast<const hsa_amd_vendor_packet_header_t*>(aql_loc);
    if (vendor_hdr->AmdFormat == HSA_AMD_PACKET_TYPE_EXT_KERNEL_DISPATCH ||
        vendor_hdr->AmdFormat == HSA_AMD_PACKET_TYPE_EXT_KERNEL_DISPATCH_LD) {
      auto* ext = reinterpret_cast<const hsa_amd_ext_kernel_dispatch_packet_t*>(aql_loc);
      lookupKernelName(ext->kernel_object);
      logAqlDispatchPacketExtended(dev(), gpu_queue_, header, ext, index, priority_, meta,
                                   AqlLogSink::kStderr);
    } else {
      fprintf(stderr, "VGPU(%p) Queue(%p) rptr=%" PRIu64 ", wptr=%" PRIu64
             ". Vendor packet (amd_format=%d)\n",
             this, gpu_queue_, read, index, static_cast<int>(vendor_hdr->AmdFormat));
    }
  } else if (pkt_type == HSA_PACKET_TYPE_KERNEL_DISPATCH ||
             (index == read && packet.kernel_object != 0)) {
    lookupKernelName(packet.kernel_object);
    logAqlDispatchPacket(dev(), gpu_queue_, header, &packet, index, priority_, AqlLogSink::kStderr);
    logAqlMetadataPacket(dev(), gpu_queue_, meta, index, AqlLogSink::kStderr);
  } else {
    logAqlBarrierPacket(dev(), gpu_queue_, header,
                        reinterpret_cast<const hsa_barrier_and_packet_t*>(aql_loc), index,
                        priority_, AqlLogSink::kStderr);
  }
  return kernelName;
}

// ================================================================================================
// Write an AQL packet to the ring buffer with metadata prefetch.
//
// MOVDIR64B + device memory path (2 sfences):
//   metadata MOVDIR64B → sfence → AQL MOVDIR64B → ROCr doorbell sfence → doorbell
//
// Legacy + device memory (2 sfences):
//   AQL body NT → metadata 4x64B NT (staged) → sfence → AQL header → sfence → doorbell
//   (body+header within each 64B NT copy share one WC buffer fill — no internal sfence)
//
// APU + system memory (2 sfences):
//   AQL body WB (bytes 4-63, hdr skipped) → metadata direct writes →
//   sfence (drains NT kernarg stores) → AQL header → ROCr doorbell sfence → doorbell
//   WB stores are TSO-ordered; sfence is needed only to drain preceding NT kernarg stores.
//   APU only: CPU and GPU share coherent DRAM, so WB stores reach the CP without NT.
//   Discrete GPUs with system-memory rings still require NT stores (PCIe, no cache coherence).
//
// Legacy + system memory (3 sfences):
//   AQL body NT → metadata direct writes → sfence(body→hdr) → metadata headers →
//   sfence → AQL header → sfence → doorbell
template <typename AqlPacket>
void VirtualGPU::writePacketToRingBuffer(AqlPacket* aql_loc, AqlPacket* packet, uint16_t header,
                                         uint16_t rest, uint32_t queue_mask, uint64_t index,
                                         const AqlSlotReservation& reservation) {
  if (use_movdir64b_) {
    metadata_preloader_.SetMetadata(packet, header, index & queue_mask, true,
                                    device_mem_ring_buf_, rest, aql_loc);
    amd::nontemporalStoreFence();
    // A reservation can span several calls here: dispatchSplitEndMarker reserves two slots and
    // writes two headers. Only the first waits; the rest are already inside this producer's turn.
    if (index == reservation.start_slot) {
      SerializeAqlHeaderPublishBegin(reservation);
    }
    amd::nontemporalWriteAQL(aql_loc, packet, header, rest);
  } else if (!device_mem_ring_buf_ && roc_device_.settings().apuSystem_) {
    // APU WB-mapped ring: plain stores avoid the ~450 ns NT/WC-drain penalty on WB memory.
    // Skip header word (bytes 4-63) to keep the slot INVALID until packet_store_release;
    // zero-initialised callers leave header = HSA_PACKET_TYPE_VENDOR_SPECIFIC (valid to CP).
    // sfence drains preceding NT kernarg stores before the valid header is published.
    std::memcpy(reinterpret_cast<char*>(aql_loc) + 4,
                reinterpret_cast<const char*>(packet) + 4, 60);
    metadata_preloader_.SetMetadata(packet, header, index & queue_mask, false,
                                    device_mem_ring_buf_, rest, aql_loc);
    amd::nontemporalStoreFence();
    if (index == reservation.start_slot) {
      SerializeAqlHeaderPublishBegin(reservation);
    }
    packet_store_release(reinterpret_cast<uint32_t*>(aql_loc), header, rest);
  } else {
    amd::nontemporalCopyAQL(aql_loc, packet);
    metadata_preloader_.SetMetadata(packet, header, index & queue_mask, false,
                                    device_mem_ring_buf_, rest, aql_loc);
    amd::nontemporalStoreFence();
    if (index == reservation.start_slot) {
      SerializeAqlHeaderPublishBegin(reservation);
    }
    packet_store_release(reinterpret_cast<uint32_t*>(aql_loc), header, rest);
  }

  // Release only after the reservation's last header is written. Releasing earlier would let the
  // next producer publish while slots below it in this reservation are still unwritten.
  if (index + 1 == reservation.start_slot + reservation.packet_count) {
    SerializeAqlHeaderPublishEnd(reservation);
  }
}

// ================================================================================================
void VirtualGPU::ringQueueDoorbell(uint64_t index) {
  if (doorbell_ptr_) {
    amd::ringDoorbell(doorbell_ptr_, index, use_movdir64b_);
  } else {
    Hsa::signal_store_screlease(gpu_queue_->doorbell_signal, index);
  }
}

// ================================================================================================
AqlSlotReservation VirtualGPU::ReserveAqlSlots(size_t packet_count) {
  const uint64_t capacity = gpu_queue_->size - 1;
  assert(packet_count > 0 && packet_count <= capacity);
  assert(largest_aql_barrier_bit_slot_ != nullptr);

  uint64_t write_index = Hsa::queue_load_write_index_relaxed(gpu_queue_);
  while (true) {
    if (write_index + packet_count - cached_read_dispatch_id_ > capacity) {
      // Load the read index before the write index so the pair never shows read > write.
      cached_read_dispatch_id_ = Hsa::queue_load_read_index_scacquire(gpu_queue_);
      write_index = Hsa::queue_load_write_index_relaxed(gpu_queue_);
      if (write_index + packet_count - cached_read_dispatch_id_ > capacity) {
        amd::Os::yield();
        continue;
      }
    }
    const uint64_t barrier_bit_slot_before_reservation =
        largest_aql_barrier_bit_slot_->load(std::memory_order_acquire);
    const uint64_t observed_write_index = Hsa::queue_cas_write_index_screlease(
        gpu_queue_, write_index, write_index + packet_count);
    if (observed_write_index == write_index) {
      return {write_index, packet_count, barrier_bit_slot_before_reservation};
    }
    write_index = observed_write_index;
  }
}

// ================================================================================================
void VirtualGPU::SerializeAqlHeaderPublishBegin(const AqlSlotReservation& reservation) {
  if (DEBUG_CLR_SERIALIZE_AQL_HEADER_PUBLISH) {
    while (serialize_aql_header_publish_->load(std::memory_order_acquire) !=
           reservation.start_slot) {
      amd::Os::yield();
    }
  }
}

// ================================================================================================
void VirtualGPU::SerializeAqlHeaderPublishEnd(const AqlSlotReservation& reservation) {
  if (DEBUG_CLR_SERIALIZE_AQL_HEADER_PUBLISH) {
    // Drain the header before the next producer is released; ringDoorbell's fence is too late.
    amd::nontemporalStoreFence();
    serialize_aql_header_publish_->store(reservation.start_slot + reservation.packet_count,
                                         std::memory_order_release);
  }
}

// ================================================================================================
void VirtualGPU::OptimizeStreamOrderingBarrier(
    uint16_t& header, const AqlSlotReservation& reservation) const {
  if (!roc_device_.settings().aql_barrier_opt_ || barriers_->NeedsFence()) {
    return;
  }

  const bool needs_stream_ordering_barrier =
      last_aql_packet_slot_ != kInvalidAqlSlot &&
      (reservation.barrier_bit_slot_before_reservation == kInvalidAqlSlot ||
       reservation.barrier_bit_slot_before_reservation <= last_aql_packet_slot_);
  if (!needs_stream_ordering_barrier) {
    header &= ~kBarrierBit;
  }
}

// ================================================================================================
void VirtualGPU::RecordAqlPacketHeader(const AqlSlotReservation& reservation,
                                       size_t packet_offset, uint16_t header) {
  assert(packet_offset < reservation.packet_count);
  assert(largest_aql_barrier_bit_slot_ != nullptr);
  if ((header & kBarrierBit) != 0) {
    const uint64_t barrier_bit_slot = reservation.start_slot + packet_offset;
    last_barrier_bit_slot_ = barrier_bit_slot;
    uint64_t largest_barrier_bit_slot =
        largest_aql_barrier_bit_slot_->load(std::memory_order_relaxed);
    while ((largest_barrier_bit_slot == kInvalidAqlSlot ||
            largest_barrier_bit_slot < barrier_bit_slot) &&
           !largest_aql_barrier_bit_slot_->compare_exchange_weak(
               largest_barrier_bit_slot, barrier_bit_slot, std::memory_order_release,
               std::memory_order_relaxed)) {
    }
  }
}

// ================================================================================================
void VirtualGPU::CompleteAqlSubmission(const AqlSlotReservation& reservation, bool regular_work) {
  last_aql_packet_slot_ = reservation.start_slot + reservation.packet_count - 1;
  if (regular_work && !graph_stream_ && !graph_replay_) {
    auto& last_slot = regular_work_->lastSlot;
    uint64_t last = last_slot.load(std::memory_order_relaxed);
    while ((last == kInvalidAqlSlot || last < last_aql_packet_slot_) &&
           !last_slot.compare_exchange_weak(last, last_aql_packet_slot_, std::memory_order_release,
                                            std::memory_order_relaxed)) {
    }
  }
}

// ================================================================================================
template <typename AqlPacket>
bool VirtualGPU::dispatchGenericAqlPacket(AqlPacket* packet, uint16_t header, uint16_t rest,
                                          bool blocking, bool attach_signal) {
  const uint32_t queueSize = gpu_queue_->size;
  const uint32_t queueMask = queueSize - 1;

  const bool header_requested_barrier = (header & kBarrierBit) != 0;
  AqlSlotReservation reservation = ReserveAqlSlots(1);
  const uint64_t index = reservation.start_slot;
  adjustHeader(header);
  if (header_requested_barrier) {
    OptimizeStreamOrderingBarrier(header, reservation);
  }
  RecordAqlPacketHeader(reservation, 0, header);
  CompleteAqlSubmission(reservation);

  bool attachSignal = timestamp_ != nullptr || attach_signal;
  const bool barrier_bit = (header & kBarrierBit) != 0;
  // Get active signal for current dispatch if profiling is necessary
  packet->completion_signal =
      Barriers().ActiveSignal(kInitSignalValueOne, timestamp_, attachSignal, index, barrier_bit,
                              /*timing_only=*/timestamp_ != nullptr && !attach_signal);

  if (timestamp_ != nullptr) {
    // If profiling is enabled, store the correlation ID in the dispatch packet. The profiler
    // can retrieve this correlation ID to attribute waves to specific dispatch locations.
    // reserved2 exists only on the standard (non-ext) dispatch packet.
    if constexpr (std::is_same_v<AqlPacket, hsa_kernel_dispatch_packet_t>) {
      if (amd::activity_prof::IsEnabled(OP_ID_DISPATCH) &&
          extractAqlBits(header, HSA_PACKET_HEADER_TYPE, HSA_PACKET_HEADER_WIDTH_TYPE) !=
              HSA_PACKET_TYPE_VENDOR_SPECIFIC) {
        packet->reserved2 = timestamp_->command().profilingInfo().correlation_id_;
      }
    }
  }

  // Add blocking command if the original value of read index was behind of the queue size.
  // Note: direct dispatch relies on the slot stall in ReserveAqlSlots to keep the forward progress
  // of the app if a dispatched kernel requires some CPU input for completion
  if (blocking) {
    if (packet->completion_signal.handle == 0) {
      packet->completion_signal =
          Barriers().ActiveSignal(kInitSignalValueOne, nullptr, true, index, barrier_bit);
    }
    blocking = true;
  }
  if (packet->completion_signal.handle != 0) {
    packet->completion_signal = Barriers().GetLastSignal()->PacketHandle(timestamp_ != nullptr);
    metadata_preloader_.SetCompletionEventId(Barriers().GetLastSignal()->event_id_);
  }

  TrackQueueProgress(*packet, index);
  AqlPacket* aql_loc = &((AqlPacket*)(gpu_queue_->base_address))[index & queueMask];
  writePacketToRingBuffer(aql_loc, packet, header, rest, queueMask, index, reservation);

  if (IsLogEnabled(amd::LOG_DETAIL_DEBUG, amd::LOG_AQL)) {
    if constexpr (std::is_same_v<AqlPacket, hsa_amd_ext_kernel_dispatch_packet_t>) {
      // amd_format and setup travel in `rest`, not in the local packet struct,
      // so the log would otherwise print amd_format=0 and setup=0.
      packet->amd_format = static_cast<hsa_amd_packet_type8_t>(rest & 0xFF);
      packet->setup = static_cast<uint8_t>((rest >> 8) & 0xFF);
    }
    if (extractAqlBits(header, HSA_PACKET_HEADER_TYPE, HSA_PACKET_HEADER_WIDTH_TYPE) ==
        HSA_PACKET_TYPE_VENDOR_SPECIFIC) {
      logAqlDispatchPacketExtended(
          roc_device_, gpu_queue_, header,
          reinterpret_cast<hsa_amd_ext_kernel_dispatch_packet_t*>(packet), index, priority_,
          metadata_preloader_.GetMetadataPacket(index & queueMask));
    } else {
      logAqlDispatchPacket(roc_device_, gpu_queue_, header,
                           reinterpret_cast<hsa_kernel_dispatch_packet_t*>(packet), index,
                           priority_);
    }
  }
  // Batch doorbells where each ring is a KMD submit (Windows, and WSL via librocdxg), not
  // where it is an MMIO store (native Linux/KFD). Skipping does not work with PM4
  // emulation: a skipped doorbell never wakes the AQL->PM4 worker thread.
  uint32_t skip_limit = DEBUG_CLR_DOORBELL_SKIP;
  bool ring_for_non_profiler_signal = attach_signal && (packet->completion_signal.handle != 0);
  bool ring_doorbell = dev().IsDoorbellCheap() || dev().IsPm4Emulation() || blocking ||
                       (skippedDispatches_ >= skip_limit) || ring_for_non_profiler_signal;
  if (ring_doorbell) {
    ringQueueDoorbell(index);
    skippedDispatches_ = 0;
  } else {
    ++skippedDispatches_;
  }

  // Mark the flag indicating if a dispatch is outstanding.
  // We are not waiting after every dispatch.
  SetStateFlag(kHasPendingDispatch);

  // Wait on signal ?
  if (blocking) {
    LogInfo("Runtime reached the AQL queue limit. SW is much ahead of HW. Blocking AQL queue!");
    if (!Barriers().WaitCurrent()) {
      LogPrintfError("Failed blocking queue wait with signal [0x%lx]",
                     packet->completion_signal.handle);
      return false;
    }
  }

  return true;
}

// ================================================================================================
void VirtualGPU::applySystemScopeRequest(uint16_t& header) {
  if (TestAndClearStateFlag(kAddSystemScope)) {
    header &= ~(HSA_FENCE_SCOPE_AGENT << HSA_PACKET_HEADER_SCACQUIRE_FENCE_SCOPE |
                HSA_FENCE_SCOPE_AGENT << HSA_PACKET_HEADER_SCRELEASE_FENCE_SCOPE);
    header |= (HSA_FENCE_SCOPE_SYSTEM << HSA_PACKET_HEADER_SCACQUIRE_FENCE_SCOPE |
               HSA_FENCE_SCOPE_SYSTEM << HSA_PACKET_HEADER_SCRELEASE_FENCE_SCOPE);
  }
}

// ================================================================================================
void VirtualGPU::adjustHeader(uint16_t& header) {
  setFenceDirty(true);

  applySystemScopeRequest(header);

  auto expected_fence_state = extractAqlBits(header, HSA_PACKET_HEADER_SCRELEASE_FENCE_SCOPE,
                                             HSA_PACKET_HEADER_WIDTH_SCRELEASE_FENCE_SCOPE);

  // A system-scope release publishes the dispatch's writes to all agents and satisfies the
  // outstanding flush. Clear the dirty flag so later synchronization does not emit a redundant
  // system-scope barrier.
  if (expected_fence_state == amd::Device::kCacheStateSystem) {
    setFenceDirty(false);
  }

  // `fence_state_` tracks requested, not emitted, scope. Keep the first system-scope release in a
  // run, then restore the default header on later packets. With an agent-scoped default, their
  // writes remain dirty until one system-scope barrier publishes them at synchronization, avoiding
  // a flush after every dispatch. Preserve an explicit any-order request when replacing the header.
  if (fence_state_ == amd::Device::kCacheStateSystem &&
      expected_fence_state == amd::Device::kCacheStateSystem) {
    const bool any_order = (header & kBarrierBit) == 0;
    // Keep the launch's packet type: a kernel dispatch packet on an extended-packet queue
    constexpr uint16_t kTypeMask = ((1U << HSA_PACKET_HEADER_WIDTH_TYPE) - 1U)
                                   << HSA_PACKET_HEADER_TYPE;
    header = static_cast<uint16_t>((dispatchPacketHeader_ & ~kTypeMask) | (header & kTypeMask));
    if (any_order) {
      header &= ~kBarrierBit;
    }
    setFenceDirty(true);
  }

  fence_state_ = static_cast<Device::CacheState>(expected_fence_state);
}

// ================================================================================================
void VirtualGPU::dispatchBlockingWait(hsa_kernel_dispatch_packet_t* packet,
                                      hsa_amd_packet_type8_t amd_format) {
  auto wait_signals = Barriers().WaitingSignal();

  // Format 3 (DISPATCH) supports one dep_signal when there's exactly one wait signal
  if (amd_format == HSA_AMD_PACKET_TYPE_EXT_KERNEL_DISPATCH &&
      wait_signals.size() == 1 && packet != nullptr) {
    auto ext_packet = reinterpret_cast<hsa_amd_ext_kernel_dispatch_packet_t*>(packet);
    ext_packet->dep_signal = wait_signals[0];
  } else {
    // All other cases: use barrier packets for dependencies
    // - Format 4 (DISPATCH1): dep_signal field is launch_descriptor, must use barriers
    // - Format 3 with multiple signals or null packet: use barriers
    // - Standard dispatch packets: use barriers
    for (uint32_t i = 0; i < wait_signals.size(); ++i) {
      uint32_t j = i % 5;
      barrier_packet_.dep_signal[j] = wait_signals[i];
      constexpr bool kSkipSignal = true;
      // If runtime reached the packet limit or the count limit, then flush the barrier
      if ((j == 4) || ((i + 1) == wait_signals.size())) {
        dispatchBarrierPacket(kNopPacketHeader, kSkipSignal);
      }
    }
  }
}

// ================================================================================================
template <typename AqlPacket>
bool VirtualGPU::dispatchAqlPacket(AqlPacket* packet, uint16_t header,
                                   uint16_t rest, bool blocking, bool attach_signal) {
  if (command_ != nullptr && command_->getPktCapturingState()) {
    applySystemScopeRequest(header);
    packet->header = header;
    if constexpr (std::is_same_v<AqlPacket, hsa_amd_ext_kernel_dispatch_packet_t>) {
      // For ext dispatch packets the first 32 bits are {header(16), amd_format(8), setup(8)}.
      // rest already encodes (amd_format | (setup << 8)).
      packet->amd_format = static_cast<hsa_amd_packet_type8_t>(rest & 0xFF);
      packet->setup = static_cast<uint8_t>((rest >> 8) & 0xFF);
    } else {
      packet->setup = rest;
    }
    std::memcpy(const_cast<uint8_t*>(command_->getAqlPacket()), packet, sizeof(AqlPacket));

    if (metadata_preloader_.HasMetadataQueue()) {
      uint8_t* metaBuf = command_->getMetadataPacket();
      if (metaBuf != nullptr) {
        metadata_preloader_.CaptureMetadata(packet, header, metaBuf);
      }
    }
    return true;
  } else {
    // rest is setup (dimensions) for regular dispatch; amd_format lives in rest only for ext packets.
    hsa_amd_packet_type8_t amd_format = 0;
    if constexpr (std::is_same_v<AqlPacket, hsa_amd_ext_kernel_dispatch_packet_t>) {
      amd_format = static_cast<hsa_amd_packet_type8_t>(rest & 0xFF);
    }
    dispatchBlockingWait(reinterpret_cast<hsa_kernel_dispatch_packet_t*>(packet), amd_format);
    return dispatchGenericAqlPacket(packet, header, rest, blocking, attach_signal);
  }
}
// ================================================================================================
// Publish one metadata-prefetch packet (256B = 4 x 64B segments) to the metadata ring at |dst|.
// |src| is the captured metadata packet with valid headers already baked into each segment
// (INVALID for barrier/empty slots).  Each 64B segment carries its own header dword together
// with its body, so the header/body ordering within a segment is guaranteed by the single 64B
// store and no intra-packet fence is needed.  This mirrors the single-dispatch staged path
// (MetaDataPreloader::SetPacket): MOVDIR64B when available, otherwise non-temporal stores.
// A non-null |event_id| replaces the captured one, for a completion signal attached at dispatch.
static inline void writeMetadataPacketToRing(uint8_t* dst, const uint8_t* src,
                                             bool use_movdir64b,
                                             const uint32_t* event_id = nullptr) {
  static constexpr size_t kMetaSize = 256;
  alignas(64) uint8_t first_segment[64];
  if (event_id != nullptr) {
    std::memcpy(first_segment, src, sizeof(first_segment));
    std::memcpy(first_segment + kMetadataEventIdOffset, event_id, sizeof(*event_id));
  }
  for (size_t off = 0; off < kMetaSize; off += 64) {
    const uint8_t* segment = (off == 0 && event_id != nullptr) ? first_segment : src + off;
    if (use_movdir64b) {
      amd::movdir64b_copy64(dst + off, segment);
    } else {
      amd::nontemporalMemcpy(dst + off, segment, 64);
    }
  }
}

// ================================================================================================
// Unified flat-buffer graph dispatch.  Reserves all N queue slots with a single wptr bump,
// then processes them in kPeriod-sized chunks: yield-until-free → memcpy → per-packet fixups
// (profiling signals, correlation IDs, kernel-name printing) → valid-header writes → doorbell.
// For graphs that fit in the queue the yield never fires.  For oversized graphs the GPU drains
// earlier chunks while the CPU copies later ones, avoiding a deadlock.  Packet-0's header is
// committed last in the first chunk per the AQL protocol.
//
// Two ring-write paths, selected by |use_movdir64b| (device-memory ring + HW support +
// DEBUG_CLR_USE_MOVDIR64B):
//   * Non-temporal (default/baseline): bulk NT copy of packet bodies (headers held INVALID in
//     the flat data), one sfence, then scattered 4-byte valid-header release stores.
//   * MOVDIR64B: one sfence, then publish each packet as a single atomic 64B write (body +
//     signal + valid header).  Reserved slots already carry INVALID headers from the CP's
//     previous consumption, so publish order is irrelevant and no packet-0-last dance is
//     needed.  The metadata ring uses the same NT-vs-MOVDIR64B split.
void VirtualGPU::FlushPendingForkWait() {
  if (pending_fork_wait_ == nullptr) {
    return;
  }
  // The wait as 0009 issues it: a barrier without completion signal
  barrier_packet_.dep_signal[0] = pending_fork_wait_->signal_;
  constexpr bool kSkipSignal = true;
  constexpr bool kDepSignalsSet = true;
  dispatchBarrierPacket(kNopPacketHeader, kSkipSignal, hsa_signal_t{0}, kDepSignalsSet);
  ReleasePendingForkWait();
}

// ================================================================================================
void VirtualGPU::ReleasePendingForkWait() {
  pending_fork_wait_->release();
  pending_fork_wait_ = nullptr;
  pending_fork_anchor_ = nullptr;
}

// ================================================================================================
bool VirtualGPU::dispatchGraphForkWait(amd::Command* wait_cmd, amd::AccumulateCommand* anchor) {
  // The waited command's queue attaches a marker with a HW event if the command has none
  wait_cmd->notifyCmdQueue();
  amd::Event* event = (wait_cmd->NotifyEvent() != nullptr) ? wait_cmd->NotifyEvent() : wait_cmd;
  auto* hw_event = reinterpret_cast<ProfilingSignal*>(event->HwEvent());
  if (hw_event == nullptr) {
    // Nothing to wait for if it completed; otherwise the caller waits with a marker
    return wait_cmd->status() == CL_COMPLETE;
  }

  std::scoped_lock lock(execution());
  profilingBegin(*anchor);
  Barriers().AddExternalSignal(hw_event);
  device::VirtualDevice* wait_vdev =
      (wait_cmd->queue() != nullptr) ? wait_cmd->queue()->vdev() : nullptr;
  if ((wait_vdev != nullptr) && (wait_vdev != this) && wait_vdev->isFenceDirty()) {
    setFenceDirty(true);
  }
  // Like the fork marker's barrier, without its scopes, but with no completion signal: the
  // queue's first packet after it starts once the waits are met
  const auto& wait_signals = Barriers().WaitingSignal();
  // With the ext dispatch packet, a single wait on the waited command's own signal is left pending
  // for the segment's first packet, which carries it in its dep_signal if it is an ext dispatch
  if (dev().settings().ext_dispatch_packet_ &&
      (wait_signals.size() == 1) && (wait_signals[0].handle == hw_event->signal_.handle)) {
    // Two level-0 segments on this queue wait on the same command
    if (pending_fork_wait_ != hw_event) {
      FlushPendingForkWait();
      hw_event->retain();
      pending_fork_wait_ = hw_event;
      pending_fork_anchor_ = anchor;
    }
    profilingEnd();
    anchor->holdCommand(wait_cmd);
    return true;
  }
  constexpr size_t kDepSignals = 5;
  for (size_t i = 0; i < wait_signals.size(); i += kDepSignals) {
    for (size_t j = 0; (j < kDepSignals) && ((i + j) < wait_signals.size()); ++j) {
      barrier_packet_.dep_signal[j] = wait_signals[i + j];
    }
    constexpr bool kSkipSignal = true;
    constexpr bool kDepSignalsSet = true;
    dispatchBarrierPacket(kNopPacketHeader, kSkipSignal, hsa_signal_t{0}, kDepSignalsSet);
  }
  profilingEnd();
  anchor->holdCommand(wait_cmd);
  return true;
}

// ================================================================================================
bool VirtualGPU::dispatchAqlPacketBatchFlat(amd::AlignedVector64<uint8_t>& flatPacketData,
                                            const std::vector<uint32_t>& validFullHeaders,
                                            amd::AccumulateCommand* vcmd, bool attach_signal,
                                            bool pre_patched, bool blocking,
                                            const std::vector<uint8_t>* flatMetadataData,
                                            bool hasLaunchDescriptors) {
  // Both base and ext kernel dispatch packets place kernel_object at the same offset.
  static_assert(offsetof(hsa_kernel_dispatch_packet_t, kernel_object) ==
                    offsetof(hsa_amd_ext_kernel_dispatch_packet_t, kernel_object),
                "kernel_object offset mismatch between base and ext dispatch packets");
  if (vcmd == nullptr || flatPacketData.empty() || validFullHeaders.empty()) {
    return false;
  }

  const size_t numPackets = validFullHeaders.size();
  if (flatPacketData.size() != numPackets * 64) {
    return false;
  }

  static constexpr size_t kMetaPktSize =
      sizeof(hsa_amd_metadata_kernel_dispatch_packet_t);
  if (flatMetadataData != nullptr && !flatMetadataData->empty()) {
    if (flatMetadataData->size() != numPackets * kMetaPktSize) {
      return false;
    }
  }

  std::scoped_lock lock(execution());
  profilingBegin(*vcmd);
  dispatchBlockingWait(nullptr);

  const uint32_t queueSize = gpu_queue_->size;
  const uint32_t queueMask = queueSize - 1;
  static constexpr size_t kPacketSize = sizeof(hsa_kernel_dispatch_packet_t);

  // Unpack first/last headers; apply system-scope once for the whole batch.
  // validFullHeaders stores the AQL full_header dword: low 16 = header, high 16 = setup.
  uint16_t firstHeader = static_cast<uint16_t>(validFullHeaders[0]);
  uint16_t firstSetup  = static_cast<uint16_t>(validFullHeaders[0] >> 16);
  uint16_t lastHeader  = static_cast<uint16_t>(validFullHeaders[numPackets - 1]);
  const uint8_t firstPacketType =
      extractAqlBits(firstHeader, HSA_PACKET_HEADER_TYPE, HSA_PACKET_HEADER_WIDTH_TYPE);
  const bool firstPacketIsKernel =
      firstPacketType == HSA_PACKET_TYPE_KERNEL_DISPATCH ||
      (firstPacketType == HSA_PACKET_TYPE_VENDOR_SPECIFIC &&
       ((firstSetup & 0xFF) == HSA_AMD_PACKET_TYPE_EXT_KERNEL_DISPATCH ||
        (firstSetup & 0xFF) == HSA_AMD_PACKET_TYPE_EXT_KERNEL_DISPATCH_LD));
  const bool firstHeaderRequestedBarrier =
      firstPacketIsKernel && ((firstHeader & kBarrierBit) != 0);
  if (TestAndClearStateFlag(kAddSystemScope)) {
    firstHeader &= ~(HSA_FENCE_SCOPE_AGENT << HSA_PACKET_HEADER_SCACQUIRE_FENCE_SCOPE);
    firstHeader |= (HSA_FENCE_SCOPE_SYSTEM << HSA_PACKET_HEADER_SCACQUIRE_FENCE_SCOPE);
    lastHeader &= ~(HSA_FENCE_SCOPE_AGENT << HSA_PACKET_HEADER_SCRELEASE_FENCE_SCOPE);
    lastHeader |= (HSA_FENCE_SCOPE_SYSTEM << HSA_PACKET_HEADER_SCRELEASE_FENCE_SCOPE);
    // For a single-packet batch, firstHeader and lastHeader describe the same
    // packet, but only firstHeader is committed by packet_store_release().  Put
    // the system release fence on firstHeader too.
    if (numPackets == 1) {
      firstHeader &= ~(HSA_FENCE_SCOPE_AGENT << HSA_PACKET_HEADER_SCRELEASE_FENCE_SCOPE);
      firstHeader |= (HSA_FENCE_SCOPE_SYSTEM << HSA_PACKET_HEADER_SCRELEASE_FENCE_SCOPE);
    }
  }

  // A pending fork wait (DEBUG_CLR_GRAPH_FAST_LAUNCH) goes in the first packet's dep_signal if it
  // is an ext dispatch without one (a level-0 segment has no other dependency), else in a
  // barrier ahead of the batch
  hsa_signal_t fork_dep{0};
  bool forkWaitAhead = false;
  if (pending_fork_wait_ != nullptr) {
    const auto* first =
        reinterpret_cast<const hsa_amd_ext_kernel_dispatch_packet_t*>(flatPacketData.data());
    const bool first_is_ext = (firstPacketType == HSA_PACKET_TYPE_VENDOR_SPECIFIC) &&
                              ((firstSetup & 0xFF) == HSA_AMD_PACKET_TYPE_EXT_KERNEL_DISPATCH);
    if (first_is_ext && (first->dep_signal.handle == 0)) {
      // The anchor holds the waited command, so the signal is not rearmed before the wait
      fork_dep = pending_fork_wait_->signal_;
      ReleasePendingForkWait();
    } else {
      FlushPendingForkWait();
      forkWaitAhead = true;
    }
  }

  uint8_t* queueBase = static_cast<uint8_t*>(gpu_queue_->base_address);

  const bool use_movdir64b = use_movdir64b_;
  setFenceDirty(true);

  // Update cached fence state from the last packet's release scope.
  // Clear fence dirty if the last packet has system-scope release, matching
  // the single-dispatch path in dispatchGenericAqlPacket (set dirty on reserve,
  // then conditionally clear if system scope).
  auto expected_fence_state =
      extractAqlBits(lastHeader, HSA_PACKET_HEADER_SCRELEASE_FENCE_SCOPE,
                     HSA_PACKET_HEADER_WIDTH_SCRELEASE_FENCE_SCOPE);
  if (expected_fence_state == amd::Device::kCacheStateSystem) {
    setFenceDirty(false);
  }
  fence_state_ = static_cast<Device::CacheState>(expected_fence_state);

  // A chunk is reserved whole, so it can never exceed the ring capacity. Cap every chunk,
  // including one a remainder is merged into, at half the ring: a full-capacity chunk is
  // only grantable once read_dispatch_id has caught up exactly.
  const size_t kMaxChunk = queueSize / 2;
  const size_t kPeriod = std::min<size_t>(DEBUG_HIP_GRAPH_BATCH_SIZE, kMaxChunk);
  // A small first (lead) chunk rings the doorbell after copying only kLead packets, so the
  // GPU starts on them while the CPU copies the rest of the packet+metadata payload. It
  // only helps when the GPU would otherwise sit idle. When the queue already holds kLead
  // unconsumed packets, or the batch's first packet waits on another segment (a leading
  // barrier, or the dependency an ext kernel dispatch carries in dep_signal), the GPU
  // cannot start the batch sooner and the lead only adds a reservation, fence and doorbell.
  // Every chunk after the lead is a full kPeriod. A graph batch is one segment, a chain the
  // GPU runs in order, so the kLead packets take at least kLead dependent dispatches, which
  // covers copying the next kPeriod packets.
  // Profiling breaks that balance. A profiled launch gives each packet its own signal and
  // dispatch record, and an attached profiler tool scans and rewrites every packet from the
  // host when the doorbell rings. Either slows submitting a packet far more than it slows
  // running one, so the chunk size then doubles after the lead up to kPeriod, keeping the
  // GPU running one chunk while the next is submitted.
  // A remainder smaller than half the next chunk rides in the chunk before it instead of
  // costing its own doorbell.
  constexpr size_t kLead = 8;

  // A pre-patched packet already carries the completion signal ApplyHwEventPatches
  // wrote, so it never goes through ActiveSignal and nothing has registered it with
  // the Timestamp.  Index the command's HW events by HSA handle so the packet walk
  // below can register each one from its own packet, in dispatch order.
  std::unordered_map<uint64_t, ProfilingSignal*> prePatchedSignals;
  if (pre_patched && timestamp_ != nullptr) {
    for (const auto& [hw_device, hw_events] : vcmd->getHwEvents()) {
      for (void* hw_event : hw_events) {
        auto* signal = reinterpret_cast<ProfilingSignal*>(hw_event);
        prePatchedSignals.emplace(signal->signal_.handle, signal);
      }
    }
  }

  // Completion signal the batch's last packet is published with. Every source of it is a
  // host write (the flat buffer, or a signal attached below), so it is tracked here rather
  // than read back from the ring: reading a device-memory ring crosses the host link, which on
  // a PCIe host waits for the write-combined stores ahead of it and on A+A (write-back) leaves
  // the line in the CPU cache for the CP to probe.
  uint64_t lastSignalHandle = reinterpret_cast<const hsa_kernel_dispatch_packet_t*>(
      flatPacketData.data() + (numPackets - 1) * kPacketSize)->completion_signal.handle;
  // The signal setPacketSignal last put in a packet, whose event_id goes in its metadata
  ProfilingSignal* attachedSignal = nullptr;
  auto setPacketSignal = [&](hsa_kernel_dispatch_packet_t* pkt, ProfilingSignal* signal,
                             bool timestamps, bool isLast) {
    pkt->completion_signal = signal->PacketHandle(timestamps);
    attachedSignal = signal;
    if (isLast) {
      lastSignalHandle = pkt->completion_signal.handle;
    }
  };

  // Read the pre-patched completion signal from the host-side flat buffer, not from the ring
  // slot, which a PCIe host maps write-combining and cannot read back reliably, and which an
  // A+A host maps write-back, where the read leaves the line in the CPU cache for the CP to probe.
  auto prePatchedHandle = [&](size_t i) -> uint64_t {
    const auto* hostPkt = reinterpret_cast<const hsa_kernel_dispatch_packet_t*>(
        flatPacketData.data() + i * kPacketSize);
    return pre_patched ? hsa_amd_signal_set_hints(hostPkt->completion_signal, 0).handle : 0;
  };

  // Attach profiling / completion signals to one packet and return the signal
  // that times it when this is a kernel dispatch. Used by the MOVDIR64B path,
  // which assembles the full packet (body + signal + valid header) in a host
  // staging buffer before the atomic 64B store, so signals must be written into
  // |pkt| (staging) rather than patched into the ring slot after the body copy.
  // |isLast| marks the final packet of the whole batch.
  auto attachPacketSignal = [&](hsa_kernel_dispatch_packet_t* pkt, size_t i,
                                bool isLast) -> ProfilingSignal* {
    const uint16_t hdr = static_cast<uint16_t>(validFullHeaders[i]);
    const uint8_t pktType =
        extractAqlBits(hdr, HSA_PACKET_HEADER_TYPE, HSA_PACKET_HEADER_WIDTH_TYPE);
    const uint8_t amdFormat = static_cast<uint8_t>((validFullHeaders[i] >> 16) & 0xFF);
    const bool isBaseKernelDispatch = (pktType == HSA_PACKET_TYPE_KERNEL_DISPATCH);
    const bool isKernelDispatch =
        isBaseKernelDispatch ||
        (pktType == HSA_PACKET_TYPE_VENDOR_SPECIFIC &&
         (amdFormat == HSA_AMD_PACKET_TYPE_EXT_KERNEL_DISPATCH ||
          amdFormat == HSA_AMD_PACKET_TYPE_EXT_KERNEL_DISPATCH_LD));
    // A segmented graph's cross-stream dependencies are BARRIER_AND/OR or vendor
    // BARRIER_VALUE packets.  They carry the timing of the wait they perform,
    // so report them alongside the dispatches instead of dropping their signal.
    const bool isBarrier = (pktType == HSA_PACKET_TYPE_BARRIER_AND) ||
                           (pktType == HSA_PACKET_TYPE_BARRIER_OR) ||
                           (pktType == HSA_PACKET_TYPE_VENDOR_SPECIFIC &&
                            amdFormat == HSA_AMD_PACKET_TYPE_BARRIER_VALUE);
    if (timestamp_ != nullptr) {
      const uint64_t prePatched = prePatchedHandle(i);
      if (prePatched == 0) {
        // The last packet's signal also completes the batch when the caller attaches one
        const bool timing_only = !(isLast && (attach_signal || blocking));
        Barriers().ActiveSignal(kInitSignalValueOne, timestamp_, true, kInvalidAqlSlot, false,
                                timing_only);
        setPacketSignal(pkt, Barriers().GetLastSignal(), isKernelDispatch || BarrierTimestamps(),
                        isLast);
        if (isKernelDispatch || isBarrier) {
          if (isBaseKernelDispatch && amd::activity_prof::IsEnabled(OP_ID_DISPATCH)) {
            pkt->reserved2 = timestamp_->command().profilingInfo().correlation_id_;
          }
          ProfilingSignal* signal = Barriers().GetLastSignal();
          return signal;
        }
      } else {
        // Keep the completion_signal ApplyHwEventPatches already wrote (carried into
        // staging via the flat-buffer copy), and register it with the Timestamp from
        // here rather than in bulk at submit time.
        if (isBaseKernelDispatch && amd::activity_prof::IsEnabled(OP_ID_DISPATCH)) {
          pkt->reserved2 = timestamp_->command().profilingInfo().correlation_id_;
        }
        auto it = prePatchedSignals.find(prePatched);
        if (it != prePatchedSignals.end()) {
          // Disabling nodes can move the signal off the packet it was patched for, so the
          // timestamp hint follows the packet that carries it now
          setPacketSignal(pkt, it->second, isKernelDispatch || BarrierTimestamps(), isLast);
          timestamp_->AddProfilingSignal(it->second);
          return (isKernelDispatch || isBarrier) ? it->second : nullptr;
        }
      }
    } else if (isLast && (attach_signal || blocking)) {
      Barriers().ActiveSignal();
      setPacketSignal(pkt, Barriers().GetLastSignal(), false, isLast);
    }
    return nullptr;
  };

  // Every graph launch has a Timestamp, which tracks its submission batch. Only a timed launch,
  // one that is profiled or traced, records kernel names and barrier slots; LOG_KERN2/LOG_AQL log
  // packets either way.
  const bool profiled = timestamp_ != nullptr;
  const bool record_dispatches = BarrierTimestamps();
  const bool kLogBatch = IsLogEnabled(amd::LOG_DETAIL_DEBUG, amd::LOG_KERN2) ||
                         IsLogEnabled(amd::LOG_DETAIL_DEBUG, amd::LOG_AQL);

  // All packet fields are read from the host-side flat buffer (|flatPacketData|), never
  // from the ring slot: a PCIe host maps the device-resident ring write-combining, so reading
  // kernel_object back from it is unreliable, and on an A+A host (write-back) the read leaves
  // the line in the CPU cache for the CP to probe.  Kernel names are resolved from the device
  // KernelMap by kernel_object and, when activity tracing is on, recorded into the command
  // via addKernelDispatch(). The returned dispatch slot is stored on |packetSignal| so
  // timing extraction can fill the same record regardless of signal drain order. The
  // borrowed name stays valid until the command reports its activity:
  // __hipUnregisterFatBinary syncs every stream before removing a code object.
  // Format 4 (EXT_KERNEL_DISPATCH_LD) packets point at their launch descriptor inside the
  // metadata packet of the SAME ring slot. Captured packets cannot know that slot, so the
  // pointer is written into the flat buffer per replay, once the chunk's slots are reserved and
  // before the bodies are copied. Without a metadata ring the field stays as captured (NULL =
  // no launch descriptor).
  uint8_t* const metaRingBase =
      (flatMetadataData != nullptr && metadata_preloader_.HasMetadataQueue())
          ? static_cast<uint8_t*>(metadata_preloader_.GetQueueBase())
          : nullptr;
  uint8_t* const metaBaseForLd = hasLaunchDescriptors ? metaRingBase : nullptr;

  // Whether packet |i| gets its completion signal here rather than from ApplyHwEventPatches.
  // Its metadata says event_id 0 until that signal is known, so it is published after the signal
  // is attached, with the signal's event_id.
  auto signalAttachedHere = [&](size_t i) {
    if (profiled) {
      return prePatchedHandle(i) == 0;
    }
    return (i == numPackets - 1) && (attach_signal || blocking);
  };
  auto publishMetadata = [&](size_t i, uint64_t slotIdx, const uint32_t* event_id) {
    writeMetadataPacketToRing(metaRingBase + slotIdx * kMetaPktSize,
                              flatMetadataData->data() + i * kMetaPktSize, use_movdir64b,
                              event_id);
  };
  auto patchLaunchDescriptor = [&](hsa_kernel_dispatch_packet_t* pkt, size_t i, uint64_t slotIdx) {
    if (metaBaseForLd == nullptr) {
      return;
    }
    const uint16_t hdr = static_cast<uint16_t>(validFullHeaders[i]);
    const uint8_t amdFormat = static_cast<uint8_t>((validFullHeaders[i] >> 16) & 0xFF);
    if (extractAqlBits(hdr, HSA_PACKET_HEADER_TYPE, HSA_PACKET_HEADER_WIDTH_TYPE) !=
            HSA_PACKET_TYPE_VENDOR_SPECIFIC ||
        amdFormat != HSA_AMD_PACKET_TYPE_EXT_KERNEL_DISPATCH_LD) {
      return;
    }
    auto* meta = reinterpret_cast<hsa_amd_metadata_kernel_dispatch_packet_t*>(
        metaBaseForLd + slotIdx * kMetaPktSize);
    reinterpret_cast<hsa_amd_ext_kernel_dispatch_packet_t*>(pkt)->launch_descriptor =
        &meta->launch_descriptor;
  };

  // |written| is the packet body as written to the ring (header aside), so dispatch lines
  // show the signals and launch descriptor pointer the CP will see.
  auto reportBatchPacket = [&](size_t i, uint64_t slotIdx, ProfilingSignal* packetSignal,
                               const hsa_kernel_dispatch_packet_t* written) {
    const auto* hostPkt = reinterpret_cast<const hsa_kernel_dispatch_packet_t*>(
        flatPacketData.data() + i * kPacketSize);
    const uint16_t hdr =
        i == 0 ? firstHeader
               : (i == numPackets - 1 ? lastHeader : static_cast<uint16_t>(validFullHeaders[i]));
    const uint8_t pktType =
        extractAqlBits(hdr, HSA_PACKET_HEADER_TYPE, HSA_PACKET_HEADER_WIDTH_TYPE);
    const uint8_t amdFormat = static_cast<uint8_t>((validFullHeaders[i] >> 16) & 0xFF);
    const bool isBaseKernelDispatch = (pktType == HSA_PACKET_TYPE_KERNEL_DISPATCH);
    const bool isKernelDispatch =
        isBaseKernelDispatch ||
        (pktType == HSA_PACKET_TYPE_VENDOR_SPECIFIC &&
         (amdFormat == HSA_AMD_PACKET_TYPE_EXT_KERNEL_DISPATCH
          || amdFormat == HSA_AMD_PACKET_TYPE_EXT_KERNEL_DISPATCH_LD));
    if (record_dispatches && packetSignal != nullptr &&
        (pktType == HSA_PACKET_TYPE_BARRIER_AND || pktType == HSA_PACKET_TYPE_BARRIER_OR ||
         (pktType == HSA_PACKET_TYPE_VENDOR_SPECIFIC &&
          amdFormat == HSA_AMD_PACKET_TYPE_BARRIER_VALUE))) {
      // Cross-stream sync in a segmented graph arrives as a BARRIER_AND/OR or vendor
      // BARRIER_VALUE packet; without a slot of its own the wait never reaches the timeline.
      packetSignal->dispatch_slot_ = vcmd->addBarrierDispatch(index());
    }
    if (isKernelDispatch) {
      auto kit = dev().KernelMap().find(hostPkt->kernel_object);
      const char* kname = kit != dev().KernelMap().end()
                              ? kit->second.getDemangledName().c_str()
                              : "<unknown>";
      if (record_dispatches) {
        // index() is this vGPU's slot, i.e. the stream this batch was dispatched
        // on — a segmented graph spreads its packets over several of them.
        const uint32_t queue_index = index();
        const uint32_t dispatch_slot = vcmd->addKernelDispatch(kname, queue_index);
        if (packetSignal != nullptr) {
          packetSignal->dispatch_slot_ = dispatch_slot;
        }
      }
      if (kLogBatch) {
        ClPrint(amd::LOG_DETAIL_DEBUG, amd::LOG_KERN2,
                "Graph ShaderName : %s, device id : %u", kname, dev().index());
        if (isBaseKernelDispatch) {
          logAqlDispatchPacket(roc_device_, gpu_queue_, hdr, written, slotIdx, priority_);
        } else {
          // The format and setup travel in the header dword, which may not be armed yet.
          hsa_amd_ext_kernel_dispatch_packet_t logged =
              *reinterpret_cast<const hsa_amd_ext_kernel_dispatch_packet_t*>(written);
          logged.amd_format = static_cast<hsa_amd_packet_type8_t>(amdFormat);
          logged.setup = static_cast<uint8_t>(validFullHeaders[i] >> 24);
          logAqlDispatchPacketExtended(roc_device_, gpu_queue_, hdr, &logged, slotIdx,
                                       priority_);
        }
      }
    } else if (kLogBatch && pktType == HSA_PACKET_TYPE_VENDOR_SPECIFIC &&
               amdFormat == HSA_AMD_PACKET_TYPE_BARRIER_VALUE) {
      ClPrint(amd::LOG_DETAIL_DEBUG, amd::LOG_KERN2,
              "Graph ShaderName : [Graph vendor barrier value], device id : %u", dev().index());
      logAqlBarrierValuePacket(
          roc_device_, gpu_queue_, hdr,
          reinterpret_cast<const hsa_amd_barrier_value_packet_t*>(hostPkt), slotIdx, priority_);
    } else if (kLogBatch &&
               (pktType == HSA_PACKET_TYPE_BARRIER_AND || pktType == HSA_PACKET_TYPE_BARRIER_OR)) {
      // Inline barriers placed in the batch by BuildSyncPlan never go through
      // dispatchBarrierPacket, so log them here. Classify by patched fields:
      // dep_signal set -> cross-dep barrier, else completion_signal -> per-segment barrier.
      const auto* bpkt = reinterpret_cast<const hsa_barrier_and_packet_t*>(hostPkt);
      bool has_dep = false;
      for (int k = 0; k < 5 && !has_dep; ++k) {
        if (bpkt->dep_signal[k].handle != 0) has_dep = true;
      }
      const char* tag = has_dep
          ? " [Graph cross dep barrier]"
          : (bpkt->completion_signal.handle != 0 ? " [Graph completion barrier]"
                                                 : " [Graph batch barrier]");
      ClPrint(amd::LOG_DETAIL_DEBUG, amd::LOG_KERN2, "Graph ShaderName :%s, device id : %u", tag,
              dev().index());
      logAqlBarrierPacket(roc_device_, gpu_queue_, hdr, bpkt, slotIdx, priority_);
    }
  };

  // Slots are reserved one chunk at a time, and only once the ring can hold the whole chunk.
  // Reserving the full batch up front lets the write index lead the read index by a full
  // ring or more, which the CP cannot tell apart from an empty queue.
  uint64_t lastIndex = 0;
  bool useLead = numPackets > std::min(kLead, kPeriod);
  if (useLead) {
    // A batch that starts behind a wait gains nothing from the lead. The fork wait is not in
    // the flat buffer: it goes in the ring copy of the first packet (fork_dep), or in a barrier
    // just submitted ahead of the batch. Only format 3 has a dep_signal; format 4 keeps its
    // launch_descriptor in those dwords.
    const bool firstPacketWaits =
        (fork_dep.handle != 0) || forkWaitAhead ||
        (firstPacketIsKernel
             ? (firstPacketType == HSA_PACKET_TYPE_VENDOR_SPECIFIC &&
                (firstSetup & 0xFF) == HSA_AMD_PACKET_TYPE_EXT_KERNEL_DISPATCH &&
                reinterpret_cast<const hsa_amd_ext_kernel_dispatch_packet_t*>(
                    flatPacketData.data())->dep_signal.handle != 0)
             : (firstPacketType == HSA_PACKET_TYPE_BARRIER_AND ||
                firstPacketType == HSA_PACKET_TYPE_BARRIER_OR ||
                (firstPacketType == HSA_PACKET_TYPE_VENDOR_SPECIFIC &&
                 (firstSetup & 0xFF) == HSA_AMD_PACKET_TYPE_BARRIER_VALUE)));
    if (firstPacketWaits) {
      useLead = false;
    } else {
      // The indices live in the queue descriptor, which is in system memory even when the
      // ring is in device memory. Load the read index before the write index so the pair
      // never shows read > write.
      cached_read_dispatch_id_ = Hsa::queue_load_read_index_scacquire(gpu_queue_);
      const uint64_t writeIndex = Hsa::queue_load_write_index_relaxed(gpu_queue_);
      useLead = (writeIndex - cached_read_dispatch_id_) < kLead;
    }
  }
  const bool rampChunks =
      profiled || amd::activity_prof::tool_attached.load(std::memory_order_relaxed);
  size_t chunk_size = useLead ? std::min(kLead, kPeriod) : kPeriod;
  for (size_t chunkStart = 0; chunkStart < numPackets; ) {
    size_t chunkEnd = std::min(chunkStart + chunk_size, numPackets);
    const bool isLeadChunk = useLead && chunkStart == 0;
    const size_t nextChunkSize = rampChunks ? std::min(chunk_size * 2, kPeriod) : kPeriod;
    if (!isLeadChunk && (numPackets - chunkEnd) < nextChunkSize / 2 &&
        (numPackets - chunkStart) <= kMaxChunk) {
      chunkEnd = numPackets;
    }
    const size_t thisChunk = chunkEnd - chunkStart;
    const bool isFirstChunk = (chunkStart == 0);
    const bool isLastChunk  = (chunkEnd == numPackets);

    AqlSlotReservation reservation = ReserveAqlSlots(thisChunk);
    const uint64_t chunkFirstIndex = reservation.start_slot;
    const uint64_t chunkLastIndex = chunkFirstIndex + thisChunk - 1;
    if (isFirstChunk && firstHeaderRequestedBarrier) {
      OptimizeStreamOrderingBarrier(firstHeader, reservation);
    }
    CompleteAqlSubmission(reservation, /*regular_work=*/false);
    lastIndex = chunkLastIndex;

    const size_t chunkSlot = chunkFirstIndex & queueMask;

    // Launch-descriptor pointers of format-4 packets (slot-dependent), patched before copying.
    if (metaBaseForLd != nullptr) {
      for (size_t i = chunkStart; i < chunkEnd; ++i) {
        const uint64_t slotIdx = (chunkFirstIndex + (i - chunkStart)) & queueMask;
        patchLaunchDescriptor(
            reinterpret_cast<hsa_kernel_dispatch_packet_t*>(flatPacketData.data() +
                                                            i * kPacketSize),
            i, slotIdx);
      }
    }

    // Publish Bodies with invalid headers for NT store only. MOVDIR64B may not need this
    if (!use_movdir64b) {
      // Non-temporal path: copy this chunk's packet bodies to the ring using NT stores.
      // Headers within the flat data are invalid; real headers are armed via
      // packet_store_release below, after the sfence.
      const uint8_t* srcData = flatPacketData.data() + chunkStart * kPacketSize;
      if (chunkSlot + thisChunk <= queueSize) {
        amd::nontemporalMemcpy(queueBase + chunkSlot * kPacketSize, srcData,
                               thisChunk * kPacketSize);
      } else {
        const size_t firstCount = queueSize - chunkSlot;
        amd::nontemporalMemcpy(queueBase + chunkSlot * kPacketSize, srcData,
                               firstCount * kPacketSize);
        amd::nontemporalMemcpy(queueBase, srcData + firstCount * kPacketSize,
                               (thisChunk - firstCount) * kPacketSize);
      }
    }

    // Publish this chunk's metadata-prefetch packets. The captured flat buffer already
    // carries the armed header value for real slots and INVALID for barrier/empty slots;
    // each 64B segment is written with its header and body together (NT or MOVDIR64B).
    // A packet whose signal is attached below has its metadata published there.
    if (metaRingBase != nullptr) {
      for (size_t i = chunkStart; i < chunkEnd; ++i) {
        if (!signalAttachedHere(i)) {
          publishMetadata(i, (chunkFirstIndex + (i - chunkStart)) & queueMask, nullptr);
        }
      }
    }

    // Core path to publish headers
    if (!use_movdir64b) {
      // Non-temporal publish: signals patched in place, then armed headers
      // Attach signal to the last packet when requested (before per-packet logging).
      auto* lastSlotPtr = reinterpret_cast<hsa_kernel_dispatch_packet_t*>(
          queueBase + (chunkLastIndex & queueMask) * kPacketSize);
      if (isLastChunk && (attach_signal || blocking) && timestamp_ == nullptr) {
        Barriers().ActiveSignal();
        setPacketSignal(lastSlotPtr, Barriers().GetLastSignal(), false, true);
        if (metaRingBase != nullptr) {
          publishMetadata(numPackets - 1, chunkLastIndex & queueMask,
                          &attachedSignal->event_id_);
        }
      }
      if (isFirstChunk && (fork_dep.handle != 0)) {
        reinterpret_cast<hsa_amd_ext_kernel_dispatch_packet_t*>(queueBase +
                                                                chunkSlot * kPacketSize)
            ->dep_signal = fork_dep;
      }

      // Per-packet fixups: profiling signals, kernel-name printing, inline barrier logging.
      if (profiled || kLogBatch) {
        if (kLogBatch) {
          // Logging reads the bodies back from the ring. SFENCE does not order later loads,
          // so use a full fence.
          amd::streamingLoadFence();
        }
        for (size_t i = chunkStart; i < chunkEnd; ++i) {
          const uint64_t slotIdx = (chunkFirstIndex + (i - chunkStart)) & queueMask;
          auto* slot = reinterpret_cast<hsa_kernel_dispatch_packet_t*>(
              queueBase + slotIdx * kPacketSize);
          ProfilingSignal* packetSignal = nullptr;
          if (profiled) {
            const bool publish_metadata = metaRingBase != nullptr && signalAttachedHere(i);
            packetSignal = attachPacketSignal(slot, i, i == numPackets - 1);
            if (publish_metadata) {
              publishMetadata(i, slotIdx, &attachedSignal->event_id_);
            }
          }
          if (record_dispatches || kLogBatch) {
            reportBatchPacket(i, slotIdx, packetSignal, slot);
          }
        }
      }

      // Ordering point: drain all preceding NT body writes from the WC buffer
      // before writing any valid headers (diagram steps #6a, #7, #9).
      amd::nontemporalStoreFence();
      SerializeAqlHeaderPublishBegin(reservation);

      // Write valid headers. Hold global packet-0's header back in the first chunk so the
      // GPU sees a fully-committed batch before starting (AQL protocol). Subsequent chunks
      // write in forward order — packet 0 is already committed.
      for (size_t i = (isFirstChunk ? 1 : chunkStart); i < chunkEnd; ++i) {
        const uint64_t idx = chunkFirstIndex + (i - chunkStart);
        auto* aql_loc =
            reinterpret_cast<uint32_t*>(queueBase + (idx & queueMask) * kPacketSize);
        const uint32_t dword = validFullHeaders[i];
        const uint16_t hdr = (i == numPackets - 1) ? lastHeader : static_cast<uint16_t>(dword);
        packet_store_release(aql_loc, hdr, static_cast<uint16_t>(dword >> 16));
      }
      if (isFirstChunk) {
        auto* first_loc = reinterpret_cast<uint32_t*>(queueBase + chunkSlot * kPacketSize);
        packet_store_release(first_loc, firstHeader, firstSetup);
      }
    } else {
      // MOVDIR64B publish: full 64B atomic writes (body + signal + valid header).
      // sfence orders the preceding metadata MOVDIR64B writes (WC-ordered) so they
      // are globally visible before any dispatch packet becomes visible to the CP.
      // Every reserved slot already carries an INVALID header from the CP's previous
      // consumption (guaranteed by ReserveAqlSlots), so publish order is irrelevant —
      // the CP stalls on any not-yet-written slot — and no packet-0-last dance is needed.
      amd::nontemporalStoreFence();
      SerializeAqlHeaderPublishBegin(reservation);
      for (size_t i = chunkStart; i < chunkEnd; ++i) {
        const uint64_t slotIdx = (chunkFirstIndex + (i - chunkStart)) & queueMask;
        alignas(64) hsa_kernel_dispatch_packet_t stg;
        std::memcpy(&stg, flatPacketData.data() + i * kPacketSize, kPacketSize);
        const bool publish_metadata = metaRingBase != nullptr && signalAttachedHere(i);
        ProfilingSignal* packetSignal =
            attachPacketSignal(&stg, i, i == numPackets - 1);
        if (publish_metadata) {
          // Attached only now, so a fence orders its metadata ahead of the packet. Attaching the
          // whole chunk first instead could wait on a reused signal of an unpublished packet.
          publishMetadata(i, slotIdx, &attachedSignal->event_id_);
          amd::nontemporalStoreFence();
        }
        if ((i == 0) && (fork_dep.handle != 0)) {
          reinterpret_cast<hsa_amd_ext_kernel_dispatch_packet_t*>(&stg)->dep_signal = fork_dep;
        }
        const uint32_t dword = validFullHeaders[i];
        const uint16_t hdr = (i == 0)                 ? firstHeader
                             : (i == numPackets - 1)  ? lastHeader
                                                      : static_cast<uint16_t>(dword);
        const uint16_t setup = (i == 0) ? firstSetup : static_cast<uint16_t>(dword >> 16);
        *reinterpret_cast<uint32_t*>(&stg) = hdr | (static_cast<uint32_t>(setup) << 16);
        auto* dst = queueBase + slotIdx * kPacketSize;
        amd::movdir64b_copy64(dst, &stg);
        if (record_dispatches || kLogBatch) {
          reportBatchPacket(i, slotIdx, packetSignal, &stg);
        }
      }
    }

    SerializeAqlHeaderPublishEnd(reservation);

    if (doorbell_ptr_) {
      amd::ringDoorbell(doorbell_ptr_, chunkLastIndex);
    } else {
      Hsa::signal_store_screlease(gpu_queue_->doorbell_signal, chunkLastIndex);
    }

    chunkStart = chunkEnd;
    chunk_size = nextChunkSize;
  }

  SetStateFlag(kHasPendingDispatch);

  // Skip the pending dispatch only when both conditions are met: a completion
  // signal tracks the last packet and the fence is already clean (system scope).
  if (lastSignalHandle != 0 && !isFenceDirty()) {
    ClearStateFlag(kHasPendingDispatch);
  }

  graph_replay_ = true;
  TrackQueueProgress(hsa_signal_t{lastSignalHandle}, lastIndex, pre_patched);
  graph_replay_ = false;

  if (blocking) {
    LogInfo("Running serialized as blocking is requested");
    if (!Barriers().WaitCurrent()) {
      LogPrintfError("Failed blocking queue wait with signal [0x%lx]",
                     lastSignalHandle);
      profilingEnd();
      return false;
    }
  }

  profilingEnd();
  return true;
}

// ================================================================================================
bool VirtualGPU::dispatchCounterAqlPacket(hsa_ext_amd_aql_pm4_packet_t* packet,
                                          const uint32_t gfxVersion, bool blocking,
                                          const hsa_ven_amd_aqlprofile_1_00_pfn_t* extApi) {
  // PM4 IB packet submission is different between GFX8 and GFX9:
  //  In GFX8 the PM4 IB packet blob is writing directly to AQL queue
  //  In GFX9 the PM4 IB is submitting by AQL Vendor Specific packet and
  switch (gfxVersion) {
    case PerfCounter::ROC_GFX9:
    case PerfCounter::ROC_GFX10: {
      uint16_t hdr = HSA_PACKET_TYPE_VENDOR_SPECIFIC << HSA_PACKET_HEADER_TYPE;
      return dispatchGenericAqlPacket(packet, hdr, 0, blocking);
    } break;
  }

  return false;
}

// ================================================================================================
void VirtualGPU::WaitCompleteSignal(hsa_signal_t signal) {
  // Add the signal as a dynamic dependency so WaitingSignal() includes it
  // alongside any pending external signals in the barrier's dep_signal list.
  Barriers().AddDynamicQueueWait(signal);
  dispatchBarrierPacket(kBarrierPacketHeader, false);
}

// ================================================================================================
void VirtualGPU::dispatchBarrierPacket(uint16_t packetHeader, bool skipSignal,
                                       hsa_signal_t signal, bool depSignalsSet, bool skipTs) {
  const uint32_t queueSize = gpu_queue_->size;
  const uint32_t queueMask = queueSize - 1;

  if (!skipSignal && !depSignalsSet) {
    // Make sure the wait is issued before queue index reservation
    auto wait_signals = Barriers().WaitingSignal();
    for (uint32_t i = 0; i < wait_signals.size(); ++i) {
      uint32_t j = i % 5;
      barrier_packet_.dep_signal[j] = wait_signals[i];
      constexpr bool kSkipSignal = true;
      // If runtime reached the packet limit and signals left, then flush the barrier
      if ((j == 4) && ((i + 1) < wait_signals.size())) {
        dispatchBarrierPacket(kNopPacketHeader, kSkipSignal);
      }
    }
  }

  AqlSlotReservation reservation = ReserveAqlSlots(1);
  const uint64_t index = reservation.start_slot;
  OptimizeStreamOrderingBarrier(packetHeader, reservation);
  RecordAqlPacketHeader(reservation, 0, packetHeader);
  // Without a dependency the packet completes together with the earlier work
  CompleteAqlSubmission(reservation, barrier_packet_.dep_signal[0].handle != 0);

  setFenceDirty(true);
  auto cache_state = extractAqlBits(packetHeader, HSA_PACKET_HEADER_SCRELEASE_FENCE_SCOPE,
                                    HSA_PACKET_HEADER_WIDTH_SCRELEASE_FENCE_SCOPE);
  // Tracker-owned only when the signal comes from Barriers().ActiveSignal() below; an externally
  // provided signal (managed-buffer pool, IPC) is a different object, so it is not usable for idle
  // detection and must be treated like skip_signal.
  const bool external_signal = skipSignal || (signal.handle != 0);
  if (!external_signal) {
    // Get active signal for current dispatch if profiling is necessary
    Barriers().ActiveSignal(kInitSignalValueOne, skipTs ? nullptr : timestamp_, true, index,
                            (packetHeader & kBarrierBit) != 0);
    barrier_packet_.completion_signal =
        Barriers().GetLastSignal()->PacketHandle(!skipTs && BarrierTimestamps());
    metadata_preloader_.SetCompletionEventId(Barriers().GetLastSignal()->event_id_);
  } else {
    // Attach external signal to the packet
    barrier_packet_.completion_signal = signal;
  }

  TrackQueueProgress(barrier_packet_, index, external_signal);

  // Reset fence_dirty_ flag if we submit a barrier with system scopes
  if (cache_state == amd::Device::kCacheStateSystem) {
    setFenceDirty(false);
  }

  hsa_barrier_and_packet_t* aql_loc =
      &(reinterpret_cast<hsa_barrier_and_packet_t*>(gpu_queue_->base_address))[index & queueMask];
  writePacketToRingBuffer(aql_loc, &barrier_packet_, packetHeader, uint16_t{0}, queueMask, index,
                          reservation);
  ringQueueDoorbell(index);
  if (IsLogEnabled(amd::LOG_DETAIL_DEBUG, amd::LOG_AQL)) {
    logAqlBarrierPacket(roc_device_, gpu_queue_, packetHeader, &barrier_packet_, index, priority_);
  }

  // Clear dependent signals for the next packet
  barrier_packet_.dep_signal[0] = hsa_signal_t{};
  barrier_packet_.dep_signal[1] = hsa_signal_t{};
  barrier_packet_.dep_signal[2] = hsa_signal_t{};
  barrier_packet_.dep_signal[3] = hsa_signal_t{};
  barrier_packet_.dep_signal[4] = hsa_signal_t{};
}

// ================================================================================================
bool VirtualGPU::PlaceBarrierWaits(hsa_amd_barrier_value_packet_t& value_packet,
                                   hsa_barrier_and_packet_t& and_packet) {
  constexpr uint32_t kMaxBarrierDeps = 5;
  auto wait_signals = Barriers().WaitingSignal();
  // DEBUG_CLR_GRAPH_FAST_LAUNCH: 2 to 5 waits fit one barrier-AND with the same scopes
  // and completion signal, instead of a nop barrier-AND and the barrier-value
  if (DEBUG_CLR_GRAPH_FAST_LAUNCH && (wait_signals.size() >= 2) &&
      (wait_signals.size() <= kMaxBarrierDeps)) {
    for (uint32_t wait_idx = 0; wait_idx < wait_signals.size(); ++wait_idx) {
      and_packet.dep_signal[wait_idx] = wait_signals[wait_idx];
    }
    return true;
  }
  if (wait_signals.size() > 0) {
    value_packet.signal = wait_signals[0];
    value_packet.value = kInitSignalValueOne;
    value_packet.mask = std::numeric_limits<int64_t>::max();
    value_packet.cond = HSA_SIGNAL_CONDITION_LT;
    for (uint32_t wait_idx = 1; wait_idx < wait_signals.size(); ++wait_idx) {
      const uint32_t dep_slot = (wait_idx - 1) % kMaxBarrierDeps;
      barrier_packet_.dep_signal[dep_slot] = wait_signals[wait_idx];
      constexpr bool kSkipSignal = true;
      // If runtime reached the packet limit or the count limit, then flush the barrier
      if ((dep_slot == kMaxBarrierDeps - 1) || ((wait_idx + 1) == wait_signals.size())) {
        dispatchBarrierPacket(kNopPacketHeader, kSkipSignal);
      }
    }
  }
  return false;
}

// ================================================================================================
void VirtualGPU::dispatchBarrierValuePacket(uint16_t packetHeader, bool resolveDepSignal,
                                            hsa_signal_t signal, hsa_signal_value_t value,
                                            hsa_signal_value_t mask, hsa_signal_condition32_t cond,
                                            bool skipTs, hsa_signal_t completionSignal) {
  uint16_t rest = HSA_AMD_PACKET_TYPE_BARRIER_VALUE;
  const uint32_t queueSize = gpu_queue_->size;
  const uint32_t queueMask = queueSize - 1;

  barrier_value_packet_.signal = signal;
  barrier_value_packet_.value = value;
  barrier_value_packet_.mask = mask;
  barrier_value_packet_.cond = cond;

  // Dependent signal and external signal cant be true at the same time
  assert((resolveDepSignal && (signal.handle != 0)) == false);
  if (resolveDepSignal && PlaceBarrierWaits(barrier_value_packet_, barrier_packet_)) {
    constexpr bool kDepSignalsSet = true;
    dispatchBarrierPacket(BarrierAndHeader(packetHeader), false, completionSignal, kDepSignalsSet,
                          skipTs);
    barrier_value_packet_.signal = hsa_signal_t{};
    return;
  }

  setFenceDirty(true);
  auto cache_state = extractAqlBits(packetHeader, HSA_PACKET_HEADER_SCRELEASE_FENCE_SCOPE,
                                    HSA_PACKET_HEADER_WIDTH_SCRELEASE_FENCE_SCOPE);

  // Tracker-owned only when the signal comes from Barriers().ActiveSignal() below; an externally
  // provided completion signal is a different object, so it is not usable for idle detection and
  // must be treated like skip_signal.
  const bool external_signal = (completionSignal.handle != 0);
  AqlSlotReservation reservation = ReserveAqlSlots(1);
  const uint64_t index = reservation.start_slot;
  OptimizeStreamOrderingBarrier(packetHeader, reservation);
  RecordAqlPacketHeader(reservation, 0, packetHeader);
  // Without a dependency the packet completes together with the earlier work
  CompleteAqlSubmission(reservation, barrier_value_packet_.signal.handle != 0);

  if (!external_signal) {
    // Get active signal for current dispatch if profiling is necessary
    Barriers().ActiveSignal(kInitSignalValueOne, skipTs ? nullptr : timestamp_, true, index,
                            (packetHeader & kBarrierBit) != 0);
    barrier_value_packet_.completion_signal =
        Barriers().GetLastSignal()->PacketHandle(!skipTs && BarrierTimestamps());
    metadata_preloader_.SetCompletionEventId(Barriers().GetLastSignal()->event_id_);
  } else {
    // Attach external signal to the packet
    barrier_value_packet_.completion_signal = completionSignal;
  }

  // Reset fence_dirty_ flag if we submit a barrier
  if (cache_state == amd::Device::kCacheStateSystem) {
    setFenceDirty(false);
  }

  TrackQueueProgress(barrier_value_packet_, index, external_signal);

  hsa_amd_barrier_value_packet_t* aql_loc = &(reinterpret_cast<hsa_amd_barrier_value_packet_t*>(
      gpu_queue_->base_address))[index & queueMask];
  writePacketToRingBuffer(aql_loc, &barrier_value_packet_, packetHeader, rest, queueMask, index,
                          reservation);
  ringQueueDoorbell(index);

  if (IsLogEnabled(amd::LOG_DETAIL_DEBUG, amd::LOG_AQL)) {
    logAqlBarrierValuePacket(roc_device_, gpu_queue_, packetHeader, &barrier_value_packet_, index,
                             priority_);
  }
  // Clear dependent signals for the next packet
  barrier_value_packet_.signal = hsa_signal_t{};
}

// ================================================================================================
bool VirtualGPU::BarrierTimestamps() const {
  return (timestamp_ != nullptr) && timestamp_->command().profilingInfo().timed_;
}

// ================================================================================================
bool VirtualGPU::IsQueueIdle() const {
  if (gpu_queue_ == nullptr) {
    return true;
  }

  // Nothing has been submitted to this HW queue yet.
  if (last_write_index_ == kInvalidQueueIndex) {
    return true;
  }

  // The last packet must have carried the queue-owned completion signal; otherwise idleness
  // cannot be proven.
  if (last_packet_with_signal_index_ != last_write_index_) {
    return false;
  }

  // Read the tracker-owned completion signal instead of a cached handle. The tracker owns this
  // signal for the lifetime of the HW queue, so this never dereferences a recycled/destroyed
  // signal (unlike a copied hsa_signal_t handle, which was the source of the teardown segfault).
  const ProfilingSignal* signal = barriers_->GetLastSignal();
  return (signal == nullptr) || (Hsa::signal_load_relaxed(signal->signal_) == 0);
}

// ================================================================================================
void VirtualGPU::ResetQueueStates() {
  // Release all memory dependencies
  memoryDependency().clear();

  // Release the pool, since runtime just completed a barrier
  // @note: Runtime can reset kernel arg pool only if the barrier with L2 invalidation was issued
  resetKernArgPool();
}

// ================================================================================================
bool VirtualGPU::releaseGpuMemoryFence(bool skip_cpu_wait) {
  if (GetStateFlag(kHasPendingDispatch) || isFenceDirty() || !Barriers().IsExternalSignalListEmpty()) {
    // Dispatch barrier packet into the queue
    dispatchBarrierPacket(kBarrierPacketHeader);
    ClearStateFlag(kHasPendingDispatch);
    skippedDispatches_ = 0;
    ClearStateFlag(kRetainExternalSignals);
  }
  // Any fence/flush ends the coalescing window for event records.
  SetCoalesceWindow(0, nullptr);

  // Check if runtime could skip CPU wait
  if (!skip_cpu_wait) {
    Barriers().WaitCurrent();

    ResetQueueStates();
  }
  return true;
}

// ================================================================================================
VirtualGPU::VirtualGPU(Device& device, bool profiling, bool cooperative,
                       const std::vector<uint32_t>& cuMask, amd::CommandQueue::Priority priority,
                       bool dedicated_queue)
    : device::VirtualDevice(device),
      gpu_queue_(nullptr),
      roc_device_(device),
      virtualQueue_(nullptr),
      deviceQueueSize_(0),
      maskGroups_(0),
      schedulerThreads_(0),
      schedulerQueue_(nullptr),
      schedulerQueueThreadRunning_(false),
      barriers_(device.QueueDeviceSignals()
                    ? std::unique_ptr<HwQueueTracker>(new RetiringSignalTracker(*this))
                    : std::unique_ptr<HwQueueTracker>(new LegacySignalTracker(*this))),
      managed_buffer_(*this, kStagingPoolNumSignals * device.settings().stagedXferSize_,
                      kStagingPoolNumSignals),
      managed_kernarg_buffer_(*this, device.settings().kernargPoolSize_, kKernArgPoolNumSignals),
      cuMask_(cuMask),
      priority_(priority),
      dedicated_queue_(dedicated_queue),
      copy_command_type_(0),
      fence_state_(Device::CacheState::kCacheStateInvalid),
      fence_dirty_(false),
      hostcallBuffer_(nullptr) {
  index_ = device.numOfVgpus_++;
  gpu_device_ = device.getBackendDevice();
  printfdbg_ = nullptr;

  // Initialize the last signal and dispatch flags
  timestamp_ = nullptr;
  command_ = nullptr;
  // state_ initialized to 0 in member initializer
  if (profiling) SetStateFlag(kProfiling);
  if (cooperative) SetStateFlag(kCooperative);
  skippedDispatches_ = 0;

  // Initialize barrier and barrier value packets
  barrier_packet_.header = kInvalidAql;
  barrier_value_packet_.header.header = kInvalidAql;

  constexpr uint16_t kernelDispatchHBits =
      (HSA_PACKET_TYPE_KERNEL_DISPATCH << HSA_PACKET_HEADER_TYPE);
  constexpr uint16_t barrierHBits = (1 << HSA_PACKET_HEADER_BARRIER);
  constexpr uint16_t agentScopeHBits =
      (HSA_FENCE_SCOPE_AGENT << HSA_PACKET_HEADER_SCACQUIRE_FENCE_SCOPE) |
      (HSA_FENCE_SCOPE_AGENT << HSA_PACKET_HEADER_SCRELEASE_FENCE_SCOPE);
  constexpr uint16_t systemScopeHBits =
      (HSA_FENCE_SCOPE_SYSTEM << HSA_PACKET_HEADER_SCACQUIRE_FENCE_SCOPE) |
      (HSA_FENCE_SCOPE_SYSTEM << HSA_PACKET_HEADER_SCRELEASE_FENCE_SCOPE);
  // acquire=SYSTEM, release=AGENT (needed for GFX12)
  constexpr uint16_t sysAcquireAgentReleaseHBits =
      (HSA_FENCE_SCOPE_SYSTEM << HSA_PACKET_HEADER_SCACQUIRE_FENCE_SCOPE) |
      (HSA_FENCE_SCOPE_AGENT << HSA_PACKET_HEADER_SCRELEASE_FENCE_SCOPE);
  constexpr uint16_t vendorSpecificHBits = (HSA_PACKET_TYPE_VENDOR_SPECIFIC
                                            << HSA_PACKET_HEADER_TYPE);

  if (device.settings().fenceScopeAgent_) {
    const auto& isa = device.isa();
    const bool isGfx12 = (isa.versionMajor() == 12) && (isa.versionMinor() == 0) &&
                         (isa.versionStepping() == 0 || isa.versionStepping() == 1);

    dispatchPacketHeaderNoSync_ =
        ((device.settings().ext_dispatch_packet_ ? vendorSpecificHBits : kernelDispatchHBits) |
         (isGfx12 ? sysAcquireAgentReleaseHBits : agentScopeHBits));
    dispatchPacketHeader_ =
        ((device.settings().ext_dispatch_packet_ ? vendorSpecificHBits : kernelDispatchHBits) |
         barrierHBits | (isGfx12 ? sysAcquireAgentReleaseHBits : agentScopeHBits));
  } else {
    dispatchPacketHeaderNoSync_ =
        ((device.settings().ext_dispatch_packet_ ? vendorSpecificHBits : kernelDispatchHBits) |
         systemScopeHBits);
    dispatchPacketHeader_ =
        ((device.settings().ext_dispatch_packet_ ? vendorSpecificHBits : kernelDispatchHBits) |
         barrierHBits | systemScopeHBits);
  }

  aqlHeader_ = dispatchPacketHeader_;

  // Note: Virtual GPU device creation must be a thread safe operation
  roc_device_.vgpus_.resize(roc_device_.numOfVgpus_);
  roc_device_.vgpus_[index()] = this;
}

// ================================================================================================
VirtualGPU::~VirtualGPU() {
  // Release SDMA engine assignment for this VirtualGPU
  ReleaseSdmaEngines();

  delete blitMgr_;

  if (GetStateFlag(kTrackingCreated)) {
    std::scoped_lock l(execution());
    AcquireHwQueueIfNeeded();
    // Windows requires an interrupt in more cases than Linux for OS fence updates
    if (IS_WINDOWS) SetStateFlag(kForceIrq);
    // Force extra barrier to make sure OS gets an interrupt,
    // but avoid if the PM4 emulation, since PM4 path can deadlock during device destruction
    if (IS_WINDOWS && !dev().IsPm4Emulation()) {
      SetStateFlag(kHasPendingDispatch);
    }
    // Release the resources of signal
    releaseGpuMemoryFence();
  }

  // Release any retained coalescing-window signal not freed via releaseGpuMemoryFence.
  {
    std::scoped_lock l(execution());
    SetCoalesceWindow(0, nullptr);
  }

  if (timestamp_ != nullptr) {
    timestamp_->release();
    timestamp_ = nullptr;
    LogError("There was a timestamp that was not used; deleting.");
  }

  if (pending_fork_wait_ != nullptr) {
    ReleasePendingForkWait();
  }

  delete printfdbg_;

  if (nullptr != schedulerQueue_) {
#if defined(_WIN32)
    // Stop the monitor thread before destroying the queue
    if (schedulerQueueThread_.joinable()) {
      schedulerQueueThreadRunning_.store(false, std::memory_order_release);
      scheduler_cv_.notify_one();
      schedulerQueueThread_.join();
    }
#endif  // _WIN32
    Hsa::queue_destroy(schedulerQueue_);
    schedulerQueue_ = nullptr;
    schedulerDoorbell_ = nullptr;
  }

  if (nullptr != virtualQueue_) {
    virtualQueue_->release();
  }

  {
    // Lock the device to make the following thread safe
    std::scoped_lock lock(roc_device_.vgpusAccess());

    --roc_device_.numOfVgpus_;  // Virtual gpu unique index decrementing
    roc_device_.vgpus_.erase(roc_device_.vgpus_.begin() + index());
    for (uint idx = index(); idx < roc_device_.vgpus().size(); ++idx) {
      roc_device_.vgpus()[idx]->index_--;
    }
  }

  if (gpu_queue_ != nullptr) {
    if (regular_work_ != nullptr) regular_work_->RemoveStream(this);
    if (graph_stream_) roc_device_.AdjustGraphBindings(gpu_queue_, -1);
    roc_device_.releaseQueue(gpu_queue_, cuMask_, GetStateFlag(kCooperative));
  }

  if (hostcallBuffer_) {
    ClPrint(amd::LOG_DETAIL_DEBUG, amd::LOG_QUEUE, "Deleting hostcall buffer %p", hostcallBuffer_);
    amd::disableHostcalls(hostcallBuffer_);
    roc_device_.hostFree(hostcallBuffer_, hostcallBufferSize_);
  }
}

// ================================================================================================
bool VirtualGPU::create() {
  // Pick a reasonable queue size
  uint32_t queue_size = ROC_AQL_QUEUE_SIZE;
  SetGpuQueue(roc_device_.acquireQueue(queue_size, GetStateFlag(kCooperative), cuMask_, priority_, false,
                                       dedicated_queue_));
  if (!gpu_queue_) return false;

  metadata_preloader_.SetLaunchDescriptorVersion(AMD_LAUNCH_DESCRIPTOR_VERSION_GFX1250);

  if (!managed_kernarg_buffer_.Create(Device::MemorySegment::kKernArg)) {
    LogError("Couldn't allocate arguments/signals for the queue");
    return false;
  }

  device::BlitManager::Setup blitSetup;
  if (DEBUG_CLR_ENABLE_ABCE && roc_device_.abceEngineSet() != nullptr) {
    blitMgr_ = new AbceBlitManager(*this, blitSetup);
  } else {
    blitMgr_ = new KernelBlitManager(*this, blitSetup);
  }
  if ((nullptr == blitMgr_) || !blitMgr_->create(roc_device_)) {
    LogError("Could not create BlitManager!");
    return false;
  }

  // Create a object of PrintfDbg
  printfdbg_ = new PrintfDbg(roc_device_);
  if (nullptr == printfdbg_) {
    LogError("Could not create printfDbg Object!");
    return false;
  }

  // Initialize timestamp conversion factor
  if (Timestamp::getGpuTicksToTime() == 0) {
    uint64_t frequency;
    Hsa::system_get_info(HSA_SYSTEM_INFO_TIMESTAMP_FREQUENCY, &frequency);
    Timestamp::setGpuTicksToTime(1e9 / double(frequency));
  }

  if (!memoryDependency().create(GPU_NUM_MEM_DEPENDENCY)) {
    LogError("Could not create the array of memory objects!");
    return false;
  }

  // Allocate signal tracker for ROCr copy queue
  bool tracking_created = Barriers().Create();
  if (tracking_created) {
    SetStateFlag(kTrackingCreated);
  }
  if (!tracking_created) {
    LogError("Could not create signal for copy queue!");
    return false;
  }
  // Create managed buffer for staging copies
  if (!managed_buffer_.Create(Device::MemorySegment::kNoAtomics)) {
    LogError("Could not create managed buffer for this queue!");
    return false;
  }
  // Release HW queue until the first usage
  ReleaseHwQueue();
  return true;
}

// ================================================================================================
VirtualGPU::ManagedBuffer::~ManagedBuffer() {
  for (auto& it : pool_signal_) {
    if (it.handle != 0) {
      Hsa::signal_destroy(it);
    }
  }
  if (pool_base_ != nullptr) {
    gpu_.dev().hostFree(pool_base_, pool_size_);
  }
}

// ================================================================================================
bool VirtualGPU::ManagedBuffer::Create(Device::MemorySegment mem_segment) {
  pool_chunk_end_ = pool_size_ / num_chunk_signals_;
  active_chunk_ = 0;
  // Allocate memory for managed buffer
  if (mem_segment == Device::MemorySegment::kKernArg &&
      (gpu_.dev().settings().kernel_arg_impl_ != KernelArgImpl::HostKernelArgs) &&
      gpu_.dev().info().largeBar_) {
    amd::Device::AllocationFlags flags = {};
    flags.executable_ = true;
    pool_base_ = reinterpret_cast<address>(gpu_.dev().deviceLocalAlloc(pool_size_, flags, false));
    if (pool_base_ != nullptr) {
      // @note Workaround first access penalty.
      // KFD/TTM maps CPU PTEs lazily, and TTM prefaults 16 4KiB pages
      // from the faulting address.
      constexpr size_t kCpuPtePrefaultSpan = 64 * Ki;
      volatile unsigned char* ptr = pool_base_;
      for (size_t offset = 0; offset < pool_size_; offset += kCpuPtePrefaultSpan) {
        ptr[offset] = 0;
      }
    }
  } else {
    pool_base_ = reinterpret_cast<address>(gpu_.dev().hostAlloc(pool_size_, 0, mem_segment, nullptr, false));
  }
  if (pool_base_ == nullptr) {
    return false;
  }
  bool in_device_memory = false;
  if (!gpu_.dev().CreateSignals(num_chunk_signals_, 0, HSA_AMD_SIGNAL_AMD_GPU_ONLY,
                                /*batched=*/gpu_.dev().QueueDeviceSignals(),
                                gpu_.dev().QueueDeviceSignals(), pool_signal_.data(),
                                in_device_memory)) {
    std::fill(pool_signal_.begin(), pool_signal_.end(), hsa_signal_t{0});
    return false;
  }
  return true;
}

// ================================================================================================
address VirtualGPU::ManagedBuffer::Acquire(uint32_t size) {
  return Acquire(size, gpu_.dev().info().globalMemCacheLineSize_);
}

// ================================================================================================
address VirtualGPU::ManagedBuffer::Acquire(uint32_t size, uint32_t alignment) {
  assert(alignment != 0);
  address result = nullptr;
  result = amd::alignUp(pool_base_ + pool_cur_offset_, alignment);
  const size_t pool_new_usage = (result + size) - pool_base_;
  if (pool_new_usage <= pool_chunk_end_) {
    pool_cur_offset_ = pool_new_usage;
    return result;
  } else {
    // Reset the signal for the barrier packet
    const hsa_signal_t chunk_signal = pool_signal_[active_chunk_];
    if (gpu_.dev().QueueDeviceSignals()) {
      // A store through ROCr would read the signal back across the bus. A device-memory ring
      // receives the packet through the same BAR after the store, in order.
      reinterpret_cast<amd_signal_t*>(chunk_signal.handle)->value = kInitSignalValueOne;
      if (!gpu_.dev().AqlRingsInDeviceMemory()) {
        gpu_.dev().FlushSignalStores(chunk_signal, kInitSignalValueOne);
      }
    } else {
      Hsa::signal_silent_store_relaxed(chunk_signal, kInitSignalValueOne);
    }
    ClPrint(amd::LOG_DETAIL_DEBUG, amd::LOG_KERN, "Issue barrier to flush chunk %d",
            active_chunk_);
    // Currently don't skip wait signal check, because SDMA engine cna be used in staging copy
    constexpr bool kSkipSignal = false;
    // Dispatch a barrier packet into the queue
    gpu_.dispatchBarrierPacket(kBarrierPacketHeader, kSkipSignal, chunk_signal);
    // Get the next chunk
    active_chunk_ = (active_chunk_ + 1) % num_chunk_signals_;
    // Make sure the new active chunk is free
    [[maybe_unused]] bool test =
        WaitForSignal(pool_signal_[active_chunk_], gpu_.ActiveWait(), /*yield=*/false,
                      gpu_.dev().QueueDeviceSignals());
    assert(test && "Runtime can't fail a wait for chunk!");
    // Make sure the current offset matches the new chunk to avoid possible overlaps
    // between chunks and issues during recycle
    pool_cur_offset_ = (active_chunk_ == 0) ? 0 : pool_chunk_end_;
    pool_chunk_end_ = pool_cur_offset_ + pool_size_ / num_chunk_signals_;
    result = amd::alignUp(pool_base_ + pool_cur_offset_, alignment);
    pool_cur_offset_ = (result + size) - pool_base_;
  }

  return result;
}

// ================================================================================================
void VirtualGPU::ManagedBuffer::ResetPool() {
  pool_cur_offset_ = 0;
  pool_chunk_end_ = pool_size_ / num_chunk_signals_;
  active_chunk_ = 0;
}

// ================================================================================================
void* VirtualGPU::allocKernArg(size_t size, size_t alignment) {
  return managed_kernarg_buffer_.Acquire(size, alignment);
}

// ================================================================================================
size_t VirtualGPU::KernArgPoolChunkSize() const {
  return roc_device_.settings().kernargPoolSize_ / kKernArgPoolNumSignals;
}

// ================================================================================================
address VirtualGPU::allocKernelArguments(size_t size, size_t alignment) {
  if (ROC_SKIP_KERNEL_ARG_COPY) {
    // Make sure VirtualGPU has an exclusive access to the resources
    std::scoped_lock lock(execution());
    return reinterpret_cast<address>(allocKernArg(size, alignment));
  } else {
    return nullptr;
  }
}

// ================================================================================================
void VirtualGPU::ReleaseSdmaEngines() {
  // Release SDMA engine assignment when queue is idle
  // This allows the engine to be reassigned to other active streams
  if (hasAssignedSdmaEngine()) {
    dev().ReleaseSdmaEngine(this);
    ClearAssignedSdmaEngine();
  }
  if (auto* abce_engines = dev().abceEngineSet(); abce_engines != nullptr) {
    abce_engines->engine_allocator().Release(this);
  }
}

// ================================================================================================
void VirtualGPU::ReleaseAllHwQueues() {
  if (roc_device_.settings().dynamic_queues_) {
    // Check if any priority level exceeds max_hw_queues_
    bool should_release = false;
    for (uint qIdx = 0; qIdx < Device::QueuePriority::Total; ++qIdx) {
      if (roc_device_.NumQueues(qIdx) > roc_device_.settings().max_hw_queues_) {
        should_release = true;
        break;
      }
    }
    if (should_release) {
      // Lock the device to make the following thread safe
      std::scoped_lock lock(roc_device_.vgpusAccess());
      for (uint idx = 0; idx < roc_device_.vgpus().size(); ++idx) {
        roc_device_.vgpus()[idx]->ReleaseHwQueue();
      }
    }
  }
}

// ================================================================================================
void VirtualGPU::ReleaseHwQueue() {
  // Dedicated queues and pinned graph queues keep their HW queue
  if (dedicated_queue_ || queue_pinned_) {
    return;
  }

  // Skip a queue a thread is waiting on in CompleteCpuWait(), as try_lock() failed when that wait
  // held the execution() lock. Otherwise IsQueueIdle() reads the pending signal (in device memory
  // by default) while holding the lock the waiting thread needs next.
  if (cpu_waits_in_progress_.load(std::memory_order_relaxed) > 0) {
    return;
  }

  // Try to release queue to the pool of active queues.
  // Use tryLock() since this may be called from the HsaAmdSignalHandler
  // and blocking here could cause deadlock
  if (roc_device_.settings().dynamic_queues_ > 0 && !GetStateFlag(kCooperative) &&
      (cuMask_.size() == 0)) {
    // If tryLock fails, skip the release - the queue will be released
    // on next opportunity
    if (execution().try_lock()) {
      if (gpu_queue_ != nullptr) {
        if (IsQueueIdle()) {
          barriers_->NoteQueueDrained();
          last_hwq_ = gpu_queue_;
          if (roc_device_.ReleaseActiveQueue(gpu_queue_, priority_)) {
            SetGpuQueue(nullptr);
          }
        }
      }
      execution().unlock();
    }
  }
}

// ================================================================================================
// hsa_amd_profiling_async_copy_enable() is a process-global toggle shared by
// every agent/queue, so it cannot be scoped per-stream. Multiple VirtualGPUs
// (one per stream, potentially on different host threads) may want SDMA
// profiling enabled for their in-flight command at the same time. Guard the
// global with a process-wide refcount under a lock: enable on the 0->1
// transition, disable on the 1->0 transition, so it stays on exactly while at
// least one profiled command is outstanding and is never toggled off from
// under a concurrent profiled command on another stream.
namespace {
std::mutex g_sdmaProfilingLock;
uint32_t g_sdmaProfilingRefCount = 0;

void acquireSdmaProfiling() {
  std::lock_guard<std::mutex> lock(g_sdmaProfilingLock);
  if (g_sdmaProfilingRefCount++ == 0) {
    Hsa::profiling_async_copy_enable(true);
  }
}

void releaseSdmaProfiling() {
  std::lock_guard<std::mutex> lock(g_sdmaProfilingLock);
  assert(g_sdmaProfilingRefCount > 0 && "unbalanced SDMA profiling release");
  if (--g_sdmaProfilingRefCount == 0) {
    Hsa::profiling_async_copy_enable(false);
  }
}
}  // namespace

// ================================================================================================
/* profilingBegin, when profiling is enabled, creates a timestamp to save in
 * virtualgpu's timestamp_, saves the pointer timestamp_ to the command's data
 * and then calls start() to get the current host timestamp.
 */
void VirtualGPU::profilingBegin(amd::Command& command, bool sdmaProfiling) {
  // Dedicated queues keep their HW queue, never acquire from pool
  if (!dedicated_queue_ && gpu_queue_ == nullptr) {
    SetGpuQueue(roc_device_.AcquireActiveQueue(priority_));
  }
  // A pending fork wait orders only its own launch's segments: any other command gets it as a
  // barrier ahead of its packets
  if ((pending_fork_wait_ != nullptr) && (&command != pending_fork_anchor_)) {
    FlushPendingForkWait();
  }
  // Track the current command
  command_ = &command;

  // Any non-marker command is intervening work that ends the event coalescing window.
  if (!command.isMarkerCommand()) {
    SetCoalesceWindow(0, nullptr);
  }

  // Disable profiling when command is being captured to prevent memory leak from created timestamp_
  // which won't get freed, since the command is not being executed until graph launch
  if (!command.getPktCapturingState() && command.profilingInfo().enabled_) {
    if (timestamp_ != nullptr) {
      LogWarning(
          "Trying to create a second timestamp in VirtualGPU. \
                  This could have unintended consequences.");
      return;
    }

    // Without barrier profiling will wait for each individual signal
    timestamp_ = new Timestamp(this, command);
    command.data().emplace_back(timestamp_);
    timestamp_->start();
    // Enable SDMA profiling for this command only; disabled in profilingEnd().
    // The underlying HSA async-copy profiling flag is process-global, so use a
    // refcounted, locked acquire instead of a per-stream bool (which races
    // across concurrent streams and could disable profiling out from under
    // another stream's in-flight profiled copy).
    if (sdmaProfiling) {
      acquireSdmaProfiling();
      sdma_profiling_for_cmd_ = true;
    }
  }

  if (!GetStateFlag(kRetainExternalSignals)) {
    Barriers().ClearExternalSignals();
  }
  for (auto it = command.eventWaitList().begin(); it < command.eventWaitList().end(); ++it) {
    void* hw_event =
        ((*it)->NotifyEvent() != nullptr) ? (*it)->NotifyEvent()->HwEvent() : (*it)->HwEvent();
    if (hw_event != nullptr) {
      Barriers().AddExternalSignal(reinterpret_cast<ProfilingSignal*>(hw_event));
    } else if (static_cast<amd::Command*>(*it)->queue() != command.queue() &&
                ((*it)->status() != CL_COMPLETE)) {
      LogPrintfError("Waiting event(%p) doesn't have a HSA signal!\n", *it);
    } else {
      // Assume serialization on the same queue...
    }

    // Check if the waiting event's queue has a dirty fence and propagate it
    if (!isFenceDirty()) {
      amd::Command* wait_cmd = static_cast<amd::Command*>(*it);
      if (wait_cmd->queue() != nullptr && wait_cmd->queue() != command.queue()) {
        device::VirtualDevice* wait_vdev = wait_cmd->queue()->vdev();
        if (wait_vdev != nullptr && wait_vdev->isFenceDirty()) {
          setFenceDirty(true);
        }
      }
    }
  }
  for (auto it = command.getDepHwEvents().begin(); it < command.getDepHwEvents().end(); ++it) {
    ClPrint(amd::LOG_DEBUG, amd::LOG_SIG, "Adding dep hw event signal: 0x%lx",
            reinterpret_cast<ProfilingSignal*>(*it)->signal_.handle);
    Barriers().AddExternalSignal(reinterpret_cast<ProfilingSignal*>(*it));
  }
  command.clearDepHwEvents();
}

// ================================================================================================
/* profilingEnd, when profiling is enabled, checks to see if a signal was
 * created for whatever command we are running and calls end() to get the
 * current host timestamp if no signal is available.
 */
void VirtualGPU::profilingEnd(bool clearHwEvent) {
  if (!command_->getPktCapturingState() && command_->profilingInfo().enabled_) {
    if (timestamp_ != nullptr) {
      if (timestamp_->HwProfiling() == false) {
        timestamp_->end();
      }
      timestamp_ = nullptr;
    }
  }

  if (sdma_profiling_for_cmd_) {
    releaseSdmaProfiling();
    sdma_profiling_for_cmd_ = false;
  }

  // Certain commands like map/unmap memory may not need hw_events as its not a
  // queue operation. In such cases clear already set events which may have been for sync
  // before some memory map/unmap operation
  if (clearHwEvent) {
    if (command_->HwEvent() != nullptr) {
      reinterpret_cast<ProfilingSignal*>(command_->HwEvent())->release();
      command_->SetHwEvent(nullptr);
    }
  }

  // Clear the command tracking
  command_ = nullptr;
}

// ================================================================================================
void VirtualGPU::SetCoalesceWindow(uint64_t event_id, void* hw_event) {
  last_barrier_coalesce_event_ = event_id;
  if (hw_event != last_barrier_hw_event_) {
    if (hw_event != nullptr) {
      reinterpret_cast<ProfilingSignal*>(hw_event)->retain();
    }
    if (last_barrier_hw_event_ != nullptr) {
      reinterpret_cast<ProfilingSignal*>(last_barrier_hw_event_)->release();
    }
    last_barrier_hw_event_ = hw_event;
  }
}

// ================================================================================================
void VirtualGPU::AttachHwEvent(amd::Command* cmd, void* hw_event) {
  if (cmd == nullptr || hw_event == nullptr) {
    return;
  }
  if (cmd->HwEvent() != nullptr) {
    reinterpret_cast<ProfilingSignal*>(cmd->HwEvent())->release();
  }
  cmd->SetHwEvent(hw_event);
  reinterpret_cast<ProfilingSignal*>(hw_event)->retain();
}

// ================================================================================================
void VirtualGPU::updateCommandsState(amd::Command* list) const {
  Timestamp* ts = nullptr;

  amd::Command* current = list;
  amd::Command* next = nullptr;

  if (current == nullptr) {
    return;
  }

  uint64_t endTimeStamp = 0;
  uint64_t startTimeStamp = endTimeStamp;

  if (current->profilingInfo().enabled_) {
    // TODO: use GPU timestamp when available.
    endTimeStamp = amd::Os::timeNanos();
    startTimeStamp = endTimeStamp;

    // This block gets the first valid timestamp from the first command
    // that has one. This timestamp is used below to mark any command that
    // came before it to start and end with this first valid start time.
    current = list;
    while (current != nullptr) {
      if (!current->data().empty()) {
        ts = reinterpret_cast<Timestamp*>(current->data().back());
        ts->getTime(&startTimeStamp, &endTimeStamp);
        break;
      }
      current = current->getNext();
    }
  }

  // Iterate through the list of commands, and set timestamps as appropriate
  // Note, if a command does not have a timestamp, it does one of two things:
  // - if the command (without a timestamp), A, precedes another command, C,
  // that _does_ contain a valid timestamp, command A will set RUNNING and
  // COMPLETE with the RUNNING (start) timestamp from command C. This would
  // also be true for command B, which is between A and C. These timestamps
  // are actually retrieved in the block above (startTimeStamp, endTimeStamp).
  // - if the command (without a timestamp), C, follows another command, A,
  // that has a valid timestamp, command C will be set RUNNING and COMPLETE
  // with the COMPLETE (end) timestamp of the previous command, A. This is
  // also true for any command B, which falls between A and C.
  current = list;
  while (current != nullptr) {
    if (current->profilingInfo().enabled_) {
      if (!current->data().empty()) {
        for (size_t i = 0; i < current->data().size(); i++) {
          // Since this is a valid command to get a timestamp, we use the
          // timestamp provided by the runtime (saved in the data())
          ts = reinterpret_cast<Timestamp*>(current->data()[i]);
          ts->getTime(&startTimeStamp, &endTimeStamp);
          ts->release();
        }
        current->data().clear();
      } else {
        // If we don't have a command that contains a valid timestamp,
        // we simply use the end timestamp of the previous command.
        // Note, if this is a command before the first valid timestamp,
        // this will be equal to the start timestamp of the first valid
        // timestamp at this point.
        startTimeStamp = endTimeStamp;
      }
    }

    if (current->status() == CL_SUBMITTED) {
      current->setStatus(CL_RUNNING, startTimeStamp);
      current->setStatus(CL_COMPLETE, endTimeStamp);
    } else if (current->status() != CL_COMPLETE) {
      LogPrintfError("Unexpected command status - %d.", current->status());
    }

    next = current->getNext();
    current->release();
    current = next;
  }
}

// ================================================================================================

void VirtualGPU::submitReadMemory(amd::ReadMemoryCommand& cmd) {
  // Make sure VirtualGPU has an exclusive access to the resources
  std::scoped_lock lock(execution());

  profilingBegin(cmd, true);

  size_t offset = 0;
  // Find if virtual address is a CL allocation
  device::Memory* hostMemory = dev().findMemoryFromVA(cmd.destination(), &offset);

  Memory* devMem = dev().getRocMemory(&cmd.source());
  // Synchronize data with other memory instances if necessary
  devMem->syncCacheFromHost(*this);

  void* dst = cmd.destination();
  amd::Coord3D size = cmd.size();

  //! @todo: add multi-devices synchronization when supported.

  cl_command_type type = cmd.type();
  bool result = false;
  bool imageBuffer = false;

  // Force buffer read for IMAGE1D_BUFFER
  if ((type == CL_COMMAND_READ_IMAGE) && (cmd.source().getType() == CL_MEM_OBJECT_IMAGE1D_BUFFER)) {
    type = CL_COMMAND_READ_BUFFER;
    imageBuffer = true;
  }

  switch (type) {
    case CL_COMMAND_READ_BUFFER: {
      amd::Coord3D origin(cmd.origin()[0]);
      if (imageBuffer) {
        size_t elemSize = cmd.source().asImage()->getImageFormat().getElementSize();
        origin.c[0] *= elemSize;
        size.c[0] *= elemSize;
      }
      if (hostMemory != nullptr) {
        // Accelerated transfer without pinning
        amd::Coord3D dstOrigin(offset);
        result = blitMgr().copyBuffer(*devMem, *hostMemory, origin, dstOrigin, size,
                                      cmd.isEntireMemory(), cmd.copyMetadata());
      } else {
        result = blitMgr().readBuffer(*devMem, dst, origin, size, cmd.isEntireMemory(),
                                      cmd.copyMetadata());
      }
      break;
    }
    case CL_COMMAND_READ_BUFFER_RECT: {
      amd::BufferRect hostbufferRect;
      amd::Coord3D region(0);
      amd::Coord3D hostOrigin(cmd.hostRect().start_ + offset);
      hostbufferRect.create(hostOrigin.c, size.c, cmd.hostRect().rowPitch_,
                            cmd.hostRect().slicePitch_);
      if (hostMemory != nullptr) {
        result = blitMgr().copyBufferRect(*devMem, *hostMemory, cmd.bufRect(), hostbufferRect, size,
                                          cmd.isEntireMemory(), cmd.copyMetadata());
      } else {
        result = blitMgr().readBufferRect(*devMem, dst, cmd.bufRect(), cmd.hostRect(), size,
                                          cmd.isEntireMemory(), cmd.copyMetadata());
      }
      break;
    }
    case CL_COMMAND_READ_IMAGE: {
      if ((cmd.source().parent() != nullptr) &&
          (cmd.source().parent()->getType() == CL_MEM_OBJECT_BUFFER)) {
        Image* imageBuffer = static_cast<Image*>(devMem);
        // Check if synchronization has to be performed
        if (nullptr != imageBuffer->CopyImageBuffer()) {
          amd::Memory* memory = imageBuffer->CopyImageBuffer();
          devMem = dev().getGpuMemory(memory);
          Memory* buffer = dev().getGpuMemory(imageBuffer->owner()->parent());
          amd::Image* image = imageBuffer->owner()->asImage();
          amd::Coord3D offs(0);
          // Copy memory from the original image buffer into the backing store image
          result = blitMgr().copyBufferToImage(*buffer, *devMem, offs, offs, image->getRegion(),
                                               true, image->getRowPitch(), image->getSlicePitch());
        }
      }
      if (hostMemory != nullptr) {
        // Accelerated image to buffer transfer without pinning
        amd::Coord3D dstOrigin(offset);
        result = blitMgr().copyImageToBuffer(*devMem, *hostMemory, cmd.origin(), dstOrigin, size,
                                             cmd.isEntireMemory(), cmd.rowPitch(), cmd.slicePitch(),
                                             cmd.copyMetadata());
      } else {
        result = blitMgr().readImage(*devMem, dst, cmd.origin(), size, cmd.rowPitch(),
                                     cmd.slicePitch(), cmd.isEntireMemory(), cmd.copyMetadata());
      }
      break;
    }
    default:
      ShouldNotReachHere();
      break;
  }

  if (!result) {
    LogError("submitReadMemory failed!");
    cmd.setStatus(CL_OUT_OF_RESOURCES);
  }

  profilingEnd();
}

void VirtualGPU::submitWriteMemory(amd::WriteMemoryCommand& cmd) {
  // Make sure VirtualGPU has an exclusive access to the resources
  std::scoped_lock lock(execution());

  profilingBegin(cmd, true);

  size_t offset = 0;
  // Find if virtual address is a CL allocation
  device::Memory* hostMemory = dev().findMemoryFromVA(cmd.source(), &offset);

  Memory* devMem = dev().getRocMemory(&cmd.destination());

  // Synchronize memory from host if necessary
  device::Memory::SyncFlags syncFlags;
  syncFlags.skipEntire_ = cmd.isEntireMemory();
  devMem->syncCacheFromHost(*this, syncFlags);

  const char* src = static_cast<const char*>(cmd.source());
  amd::Coord3D size = cmd.size();

  //! @todo add multi-devices synchronization when supported.

  cl_command_type type = cmd.type();
  bool result = false;
  bool imageBuffer = false;

  // Force buffer write for IMAGE1D_BUFFER
  if ((type == CL_COMMAND_WRITE_IMAGE) &&
      (cmd.destination().getType() == CL_MEM_OBJECT_IMAGE1D_BUFFER)) {
    type = CL_COMMAND_WRITE_BUFFER;
    imageBuffer = true;
  }

  switch (type) {
    case CL_COMMAND_WRITE_BUFFER: {
      amd::Coord3D origin(cmd.origin()[0]);
      if (imageBuffer) {
        size_t elemSize = cmd.destination().asImage()->getImageFormat().getElementSize();
        origin.c[0] *= elemSize;
        size.c[0] *= elemSize;
      }
      if (hostMemory != nullptr) {
        // Accelerated transfer without pinning
        amd::Coord3D srcOrigin(offset);
        result = blitMgr().copyBuffer(*hostMemory, *devMem, srcOrigin, origin, size,
                                      cmd.isEntireMemory(), cmd.copyMetadata());
      } else {
        result = blitMgr().writeBuffer(src, *devMem, origin, size, cmd.isEntireMemory(),
                                       cmd.copyMetadata());
      }
      break;
    }
    case CL_COMMAND_WRITE_BUFFER_RECT: {
      amd::BufferRect hostbufferRect;
      amd::Coord3D region(0);
      amd::Coord3D hostOrigin(cmd.hostRect().start_ + offset);
      hostbufferRect.create(hostOrigin.c, size.c, cmd.hostRect().rowPitch_,
                            cmd.hostRect().slicePitch_);
      if (hostMemory != nullptr) {
        result = blitMgr().copyBufferRect(*hostMemory, *devMem, hostbufferRect, cmd.bufRect(), size,
                                          cmd.isEntireMemory(), cmd.copyMetadata());
      } else {
        result = blitMgr().writeBufferRect(src, *devMem, cmd.hostRect(), cmd.bufRect(), size,
                                           cmd.isEntireMemory(), cmd.copyMetadata());
      }
      break;
    }
    case CL_COMMAND_WRITE_IMAGE: {
      if (hostMemory != nullptr) {
        // Accelerated buffer to image transfer without pinning
        amd::Coord3D srcOrigin(offset);
        result = blitMgr().copyBufferToImage(*hostMemory, *devMem, srcOrigin, cmd.origin(), size,
                                             cmd.isEntireMemory(), cmd.rowPitch(), cmd.slicePitch(),
                                             cmd.copyMetadata());
      } else {
        result = blitMgr().writeImage(src, *devMem, cmd.origin(), size, cmd.rowPitch(),
                                      cmd.slicePitch(), cmd.isEntireMemory(), cmd.copyMetadata());
      }
      break;
    }
    default:
      ShouldNotReachHere();
      break;
  }

  if (!result) {
    LogError("submitWriteMemory failed!");
    cmd.setStatus(CL_OUT_OF_RESOURCES);
  } else {
    cmd.destination().signalWrite(&dev());
  }

  profilingEnd();
}

// ================================================================================================
void VirtualGPU::submitSvmFreeMemory(amd::SvmFreeMemoryCommand& cmd) {
  // Make sure VirtualGPU has an exclusive access to the resources
  std::scoped_lock lock(execution());

  // in-order semantics: previous commands need to be done before we start
  releaseGpuMemoryFence();

  profilingBegin(cmd);
  const std::vector<void*>& svmPointers = cmd.svmPointers();
  if (cmd.pfnFreeFunc() == nullptr) {
    // pointers allocated using clSVMAlloc
    for (uint32_t i = 0; i < svmPointers.size(); i++) {
      amd::SvmBuffer::free(cmd.context(), svmPointers[i]);
    }
  } else {
    cmd.pfnFreeFunc()(as_cl(cmd.queue()->asCommandQueue()), svmPointers.size(),
                      (void**)(&(svmPointers[0])), cmd.userData());
  }
  profilingEnd();
}

// ================================================================================================
void VirtualGPU::submitSvmPrefetchAsync(amd::SvmPrefetchAsyncCommand& cmd) {
  // Make sure VirtualGPU has an exclusive access to the resources
  std::scoped_lock lock(execution());
  profilingBegin(cmd);

  if (dev().info().hmmSupported_) {
    // ROCr orders the prefetch only by the wait signals, so a signal must cover all earlier
    // work in the queue
    releaseGpuMemoryFence(kSkipCpuWait);
    // Initialize signal for the barrier
    auto wait_events = Barriers().WaitingSignal(HwQueueEngine::Unknown);
    hsa_signal_t active = Barriers().ActiveSignal(kInitSignalValueOne, timestamp_);

    // Find the requested agent for the transfer
    hsa_agent_t agent =
        (cmd.cpu_access() || (dev().settings().hmmFlags_ & Settings::Hmm::EnableSystemMemory))
            ? dev().getCpuAgent(cmd.numa_id())
            : (static_cast<const roc::Device*>(cmd.device()))->getBackendDevice();

    // Initiate a prefetch command
    hsa_status_t status =
        Hsa::svm_prefetch_async(const_cast<void*>(cmd.dev_ptr()), cmd.count(), agent,
                                wait_events.size(), wait_events.data(), active);
    ClPrint(amd::LOG_DEBUG, amd::LOG_COPY,
            "HSA prefetch async dev_ptr=0x%zx, count=%d, wait_event=0x%zx, "
            "completion_signal=0x%zx",
            const_cast<void*>(cmd.dev_ptr()), cmd.count(),
            (wait_events.size() != 0) ? wait_events[0].handle : 0, active.handle);

    if ((status != HSA_STATUS_SUCCESS)) {
      Barriers().ResetCurrentSignal();
      LogError("hsa_amd_svm_prefetch_async failed");
      cmd.setStatus(CL_INVALID_OPERATION);
    }

    // Add system scope, since the prefetch scope is unclear
    addSystemScope();
  } else {
    LogWarning("hsa_amd_svm_prefetch_async is ignored, because no HMM support");
  }
  profilingEnd();
}

// ================================================================================================
void VirtualGPU::SubmitSvmPrefetchBatchAsync(amd::SvmPrefetchBatchAsyncCommand& command) {
  std::scoped_lock lock(execution());
  profilingBegin(command);

  // ROCr orders the prefetch only by the wait signals, so a signal must cover all earlier
  // work in the queue
  releaseGpuMemoryFence(kSkipCpuWait);
  auto wait_events = Barriers().WaitingSignal(HwQueueEngine::Unknown);
  hsa_signal_t active = Barriers().ActiveSignal(command.Count(), timestamp_);

  const bool enable_system_memory =
      (dev().settings().hmmFlags_ & Settings::Hmm::EnableSystemMemory) != 0;

  for (size_t idx = 0; idx < command.Count(); idx++) {
    void* dev_ptr = command.DevicePointers()[idx];
    size_t size = command.Sizes()[idx];
    const roc::Device* target_dev = static_cast<const roc::Device*>(command.TargetDevices()[idx]);
    bool cpu_access = target_dev == nullptr;

    hsa_agent_t agent = (cpu_access || enable_system_memory) ? dev().getCpuAgent(CpuDeviceId)
                                                             : target_dev->getBackendDevice();

    hsa_status_t status = Hsa::svm_prefetch_async(dev_ptr, size, agent, wait_events.size(),
                                                  wait_events.data(), active);
    ClPrint(amd::LOG_DEBUG, amd::LOG_COPY,
            "HSA prefetch batch async[%zu] dev_ptr=0x%zx, size=%zu, wait_event=0x%zx, "
            "completion_signal=0x%zx",
            idx, dev_ptr, size, wait_events.empty() ? 0 : wait_events[0].handle, active.handle);

    if (status != HSA_STATUS_SUCCESS) {
      // The prefetches already issued still decrement the signal; resetting the slot before they
      // finish would let them complete its next use early
      WaitForIssuedOps(active, command.Count() - idx);
      Barriers().ResetCurrentSignal();
      LogError("HSA prefetch batch async failed in batch operation");
      command.setStatus(CL_INVALID_OPERATION);
      profilingEnd();
      return;
    }
  }

  addSystemScope();
  profilingEnd();
}

// ================================================================================================
void VirtualGPU::SubmitSvmDiscardBatchAsync(amd::SvmDiscardBatchAsyncCommand& command) {
  std::scoped_lock lock(execution());
  profilingBegin(command);

  // ROCr orders the discard only by the wait signals, so a signal must cover all earlier
  // work in the queue
  releaseGpuMemoryFence(kSkipCpuWait);
  auto wait_events = Barriers().WaitingSignal(HwQueueEngine::Unknown);
  hsa_signal_t active = Barriers().ActiveSignal(kInitSignalValueOne, timestamp_);

  // Collect all pointers and sizes for batch operation
  std::vector<void*> dev_ptrs_vec;
  std::vector<size_t> sizes_vec;
  for (size_t idx = 0; idx < command.Count(); idx++) {
    dev_ptrs_vec.push_back(const_cast<void*>(command.DevicePointers()[idx]));
    sizes_vec.push_back(command.Sizes()[idx]);
  }

  hsa_status_t status = Hsa::svm_discard_batch_async(dev_ptrs_vec.data(), sizes_vec.data(),
                                                      command.Count(), wait_events.size(),
                                                      wait_events.data(), active);
  ClPrint(amd::LOG_DEBUG, amd::LOG_COPY,
          "HSA discard batch async count=%zu, wait_event=0x%zx, completion_signal=0x%zx",
          command.Count(), wait_events.empty() ? 0 : wait_events[0].handle, active.handle);

  if (status != HSA_STATUS_SUCCESS) {
    Barriers().ResetCurrentSignal();
    LogError("HSA discard batch async failed");
    command.setStatus(CL_INVALID_OPERATION);
    profilingEnd();
    return;
  }

  addSystemScope();
  profilingEnd();
}

// ================================================================================================
bool VirtualGPU::copyMemory(cl_command_type type, amd::Memory& srcMem, amd::Memory& dstMem,
                            bool entire, const amd::Coord3D& srcOrigin,
                            const amd::Coord3D& dstOrigin, const amd::Coord3D& size,
                            const amd::BufferRect& srcRect, const amd::BufferRect& dstRect,
                            amd::CopyMetadata copyMetadata) {
  Memory* srcDevMem = dev().getRocMemory(&srcMem);
  Memory* dstDevMem = dev().getRocMemory(&dstMem);
  if (srcDevMem == nullptr || dstDevMem == nullptr) {
    LogError("submitCopyMemory failed!");
    return false;
  }
  // Synchronize source and destination memory
  device::Memory::SyncFlags syncFlags;
  syncFlags.skipEntire_ = entire;
  dstDevMem->syncCacheFromHost(*this, syncFlags);
  srcDevMem->syncCacheFromHost(*this);

  bool result = false;
  amd::Memory* bufferFromImageSrc = nullptr;
  amd::Memory* bufferFromImageDst = nullptr;

  // Force buffer copy for IMAGE1D_BUFFER
  if (srcMem.getType() == CL_MEM_OBJECT_IMAGE1D_BUFFER) {
    bufferFromImageSrc = createBufferFromImage(srcMem);
    if (nullptr == bufferFromImageSrc) {
      LogError("We should not fail buffer creation from image_buffer!");
    } else {
      srcDevMem = dev().getRocMemory(bufferFromImageSrc);
    }
  }
  // Force buffer write for IMAGE1D_BUFFER
  if (dstMem.getType() == CL_MEM_OBJECT_IMAGE1D_BUFFER) {
    bufferFromImageDst = createBufferFromImage(dstMem);
    if (nullptr == bufferFromImageDst) {
      LogError("We should not fail buffer creation from image_buffer!");
    } else {
      dstDevMem = dev().getRocMemory(bufferFromImageDst);
    }
  }
  type = getCopyCommandType(type, srcMem.getType(), dstMem.getType());
  switch (type) {
    case CL_COMMAND_SVM_MEMCPY:
    case CL_COMMAND_COPY_BUFFER: {
      amd::Coord3D realSrcOrigin(srcOrigin[0]);
      amd::Coord3D realDstOrigin(dstOrigin[0]);
      amd::Coord3D realSize(size.c[0], size.c[1], size.c[2]);

      if (nullptr != bufferFromImageSrc) {
        const size_t elemSize = srcMem.asImage()->getImageFormat().getElementSize();
        realSrcOrigin.c[0] *= elemSize;
        if (nullptr != bufferFromImageDst) {
          realDstOrigin.c[0] *= elemSize;
        }
        realSize.c[0] *= elemSize;
      } else if (nullptr != bufferFromImageDst) {
        const size_t elemSize = dstMem.asImage()->getImageFormat().getElementSize();
        realDstOrigin.c[0] *= elemSize;
        realSize.c[0] *= elemSize;
      }

      result = blitMgr().copyBuffer(*srcDevMem, *dstDevMem, realSrcOrigin, realDstOrigin, realSize,
                                    entire, copyMetadata);
      break;
    }
    case CL_COMMAND_COPY_BUFFER_RECT: {
      result = blitMgr().copyBufferRect(*srcDevMem, *dstDevMem, srcRect, dstRect, size, entire,
                                        copyMetadata);
      break;
    }
    case CL_COMMAND_COPY_IMAGE: {
      result = blitMgr().copyImage(*srcDevMem, *dstDevMem, srcOrigin, dstOrigin, size, entire,
                                   copyMetadata);
      break;
    }
    case CL_COMMAND_COPY_IMAGE_TO_BUFFER: {
      amd::Coord3D realDstOrigin(dstOrigin);
      if (nullptr != bufferFromImageDst) {
        const size_t elemSize = dstMem.asImage()->getImageFormat().getElementSize();
        realDstOrigin.c[0] *= elemSize;
      }
      result = blitMgr().copyImageToBuffer(*srcDevMem, *dstDevMem, srcOrigin, realDstOrigin, size,
                                   entire, dstRect.rowPitch_, dstRect.slicePitch_, copyMetadata);
      break;
    }
    case CL_COMMAND_COPY_BUFFER_TO_IMAGE: {
      amd::Coord3D realSrcOrigin(srcOrigin);
      if (nullptr != bufferFromImageSrc) {
        const size_t elemSize = srcMem.asImage()->getImageFormat().getElementSize();
        realSrcOrigin.c[0] *= elemSize;
      }
      result = blitMgr().copyBufferToImage(*srcDevMem, *dstDevMem, realSrcOrigin, dstOrigin, size,
                                   entire, srcRect.rowPitch_, srcRect.slicePitch_, copyMetadata);
      break;
    }
    default:
      ShouldNotReachHere();
      break;
  }
  if (nullptr != bufferFromImageSrc) {
    bufferFromImageSrc->release();
  }
  if (nullptr != bufferFromImageDst) {
    bufferFromImageDst->release();
  }
  if (!result) {
    LogError("submitCopyMemory failed!");
    return false;
  }

  // Mark this as the most-recently written cache of the destination
  dstMem.signalWrite(&dev());
  return true;
}

// ================================================================================================
void VirtualGPU::submitCopyMemory(amd::CopyMemoryCommand& cmd) {
  // Make sure VirtualGPU has an exclusive access to the resources
  std::scoped_lock lock(execution());

  profilingBegin(cmd, true);

  cl_command_type type = cmd.type();
  bool entire = cmd.isEntireMemory();

  if (!copyMemory(type, cmd.source(), cmd.destination(), entire, cmd.srcOrigin(), cmd.dstOrigin(),
                  cmd.size(), cmd.srcRect(), cmd.dstRect(), cmd.copyMetadata())) {
    cmd.setStatus(CL_INVALID_OPERATION);
  }

  // Runtime may change the command type to report a more accurate info in ROC profiler
  if (copy_command_type_ != 0) {
    cmd.OverrrideCommandType(copy_command_type_);
    copy_command_type_ = 0;
  }
  profilingEnd();
}

// ================================================================================================
void VirtualGPU::submitSvmCopyMemory(amd::SvmCopyMemoryCommand& cmd) {
  // Make sure VirtualGPU has an exclusive access to the resources
  std::scoped_lock lock(execution());

  profilingBegin(cmd, true);
  // no op for FGS supported device
  if (!dev().isFineGrainedSystem(true)) {
    amd::Coord3D srcOrigin(0, 0, 0);
    amd::Coord3D dstOrigin(0, 0, 0);
    amd::Coord3D size(cmd.srcSize(), 1, 1);
    amd::BufferRect srcRect;
    amd::BufferRect dstRect;

    bool result = false;
    amd::Memory* srcMem = amd::MemObjMap::FindMemObj(cmd.src());
    amd::Memory* dstMem = amd::MemObjMap::FindMemObj(cmd.dst());

    device::Memory::SyncFlags syncFlags;
    if (nullptr != srcMem) {
      srcOrigin.c[0] =
          static_cast<const_address>(cmd.src()) - static_cast<address>(srcMem->getSvmPtr());
      if (!(srcMem->validateRegion(srcOrigin, size))) {
        cmd.setStatus(CL_INVALID_OPERATION);
        return;
      }
    }
    if (nullptr != dstMem) {
      dstOrigin.c[0] =
          static_cast<const_address>(cmd.dst()) - static_cast<address>(dstMem->getSvmPtr());
      if (!(dstMem->validateRegion(dstOrigin, size))) {
        cmd.setStatus(CL_INVALID_OPERATION);
        return;
      }
    }

    if ((nullptr == srcMem && nullptr == dstMem) ||  // both not in svm space
        (nullptr != srcMem && dev().forceFineGrain(srcMem)) ||
        (nullptr != dstMem && dev().forceFineGrain(dstMem))) {
      // Wait on a kernel if one is outstanding
      releaseGpuMemoryFence();

      // If these are from different contexts, then one of them could be in the device memory
      // This is fine, since spec doesn't allow for copies with pointers from different contexts
      std::memcpy(cmd.dst(), cmd.src(), cmd.srcSize());
      result = true;
    } else if (nullptr == srcMem && nullptr != dstMem) {  // src not in svm space
      Memory* memory = dev().getRocMemory(dstMem);
      // Synchronize source and destination memory
      syncFlags.skipEntire_ = dstMem->isEntirelyCovered(dstOrigin, size);
      memory->syncCacheFromHost(*this, syncFlags);

      result = blitMgr().writeBuffer(cmd.src(), *memory, dstOrigin, size,
                                     dstMem->isEntirelyCovered(dstOrigin, size));
      // Mark this as the most-recently written cache of the destination
      dstMem->signalWrite(&dev());
    } else if (nullptr != srcMem && nullptr == dstMem) {  // dst not in svm space
      Memory* memory = dev().getRocMemory(srcMem);
      // Synchronize source and destination memory
      memory->syncCacheFromHost(*this);

      result = blitMgr().readBuffer(*memory, cmd.dst(), srcOrigin, size,
                                    srcMem->isEntirelyCovered(srcOrigin, size));
    } else if (nullptr != srcMem && nullptr != dstMem) {  // both in svm space
      bool entire =
          srcMem->isEntirelyCovered(srcOrigin, size) && dstMem->isEntirelyCovered(dstOrigin, size);
      result = copyMemory(cmd.type(), *srcMem, *dstMem, entire, srcOrigin, dstOrigin, size, srcRect,
                          dstRect);
    }

    if (!result) {
      cmd.setStatus(CL_INVALID_OPERATION);
    }
  } else {
    // Stall GPU for CPU access to memory
    releaseGpuMemoryFence();
    // direct memcpy for FGS enabled system
    amd::SvmBuffer::memFill(cmd.dst(), cmd.src(), cmd.srcSize(), 1);
  }
  profilingEnd();
}

// ================================================================================================
void VirtualGPU::submitCopyMemoryP2P(amd::CopyMemoryP2PCommand& cmd) {
  // Make sure VirtualGPU has an exclusive access to the resources
  std::scoped_lock lock(execution());

  profilingBegin(cmd, true);

  Memory* srcDevMem = static_cast<roc::Memory*>(
      cmd.source().getDeviceMemory(*cmd.source().getContext().devices()[0]));
  Memory* dstDevMem = static_cast<roc::Memory*>(
      cmd.destination().getDeviceMemory(*cmd.destination().getContext().devices()[0]));

  bool p2pAllowed = false;
  // Loop through all available P2P devices for the destination buffer
  for (auto agent : dstDevMem->dev().p2pAgents()) {
    // Find the device, which is matching the current
    if (agent.handle == dev().getBackendDevice().handle) {
      p2pAllowed = true;
      break;
    }

    for (auto agent : srcDevMem->dev().p2pAgents()) {
      if (agent.handle == dev().getBackendDevice().handle) {
        p2pAllowed = true;
        break;
      }
    }
  }

  // Synchronize source and destination memory
  device::Memory::SyncFlags syncFlags;
  syncFlags.skipEntire_ = cmd.isEntireMemory();
  amd::Coord3D size = cmd.size();

  bool result = false;
  switch (cmd.type()) {
    case CL_COMMAND_COPY_BUFFER: {
      amd::Coord3D srcOrigin(cmd.srcOrigin()[0]);
      amd::Coord3D dstOrigin(cmd.dstOrigin()[0]);

      if (p2pAllowed) {
        result = blitMgr().copyBuffer(*srcDevMem, *dstDevMem, srcOrigin, dstOrigin, size,
                                      cmd.isEntireMemory(), cmd.copyMetadata());
      } else {
        // Sync the current queue, since P2P staging uses the device queues for transfer
        releaseGpuMemoryFence();

        std::scoped_lock lock(dev().P2PStageOps());
        Memory* dstStgMem = static_cast<Memory*>(
            dev().P2PStage()->getDeviceMemory(*cmd.source().getContext().devices()[0]));
        Memory* srcStgMem = static_cast<Memory*>(
            dev().P2PStage()->getDeviceMemory(*cmd.destination().getContext().devices()[0]));

        size_t copy_size = Device::kP2PStagingSize;
        size_t left_size = size[0];
        result = true;
        do {
          if (left_size <= copy_size) {
            copy_size = left_size;
          }
          left_size -= copy_size;
          amd::Coord3D stageOffset(0);
          amd::Coord3D cpSize(copy_size);

          // Perform 2 step transfer with staging buffer
          result &= srcDevMem->dev().xferMgr().copyBuffer(*srcDevMem, *dstStgMem, srcOrigin,
                                                          stageOffset, cpSize, false,
                                                          cmd.copyMetadata());
          srcOrigin.c[0] += copy_size;
          result &= dstDevMem->dev().xferMgr().copyBuffer(*srcStgMem, *dstDevMem, stageOffset,
                                                          dstOrigin, cpSize, false,
                                                          cmd.copyMetadata());
          dstOrigin.c[0] += copy_size;
        } while (left_size > 0);
      }
      break;
    }
    case CL_COMMAND_COPY_BUFFER_RECT: {
      if (p2pAllowed) {
        result = blitMgr().copyBufferRect(*srcDevMem, *dstDevMem, cmd.srcRect(), cmd.dstRect(),
                                          size, cmd.isEntireMemory(), cmd.copyMetadata());
      } else {
        // Sync the current queue, since P2P staging uses the device queues for transfer
        releaseGpuMemoryFence();

        std::scoped_lock lock(dev().P2PStageOps());
        Memory* dstStgMem = static_cast<Memory*>(
            dev().P2PStage()->getDeviceMemory(*cmd.source().getContext().devices()[0]));
        Memory* srcStgMem = static_cast<Memory*>(
            dev().P2PStage()->getDeviceMemory(*cmd.destination().getContext().devices()[0]));

        if ((cmd.srcRect().slicePitch_ * size[2]) <= Device::kP2PStagingSize) {
          result = true;
          // Perform 2 step transfer with staging buffer
          result &= srcDevMem->dev().xferMgr().copyBufferRect(*srcDevMem, *dstStgMem, cmd.srcRect(),
                                                              cmd.srcRect(), size, false,
                                                              cmd.copyMetadata());

          result &= dstDevMem->dev().xferMgr().copyBufferRect(*srcStgMem, *dstDevMem, cmd.srcRect(),
                                                              cmd.dstRect(), size, false,
                                                              cmd.copyMetadata());
        } else {
          size_t srcOffset;
          size_t dstOffset;
          result = true;

          for (size_t z = 0; z < size[2]; ++z) {
            for (size_t y = 0; y < size[1]; ++y) {
              srcOffset = cmd.srcRect().offset(0, y, z);
              dstOffset = cmd.dstRect().offset(0, y, z);

              amd::Coord3D srcOrigin(srcOffset);
              amd::Coord3D dstOrigin(dstOffset);
              size_t copy_size = Device::kP2PStagingSize;
              size_t left_size = size[0];
              amd::Coord3D stageOffset(0);
              do {
                if (left_size <= copy_size) {
                  copy_size = left_size;
                }
                left_size -= copy_size;

                // Perform 2 step transfer with staging buffer
                result &= srcDevMem->dev().xferMgr().copyBuffer(*srcDevMem, *dstStgMem, srcOrigin,
                                                                stageOffset, copy_size);

                result &= dstDevMem->dev().xferMgr().copyBuffer(*srcStgMem, *dstDevMem, stageOffset,
                                                                dstOrigin, copy_size);

                srcOrigin.c[0] += copy_size;
                dstOrigin.c[0] += copy_size;
              } while (left_size > 0);
            }
          }
        }
      }
      break;
    }
    case CL_COMMAND_COPY_IMAGE:
    case CL_COMMAND_COPY_IMAGE_TO_BUFFER:
    case CL_COMMAND_COPY_BUFFER_TO_IMAGE:
      LogError("Unsupported P2P type!");
      break;
    default:
      ShouldNotReachHere();
      break;
  }

  if (!result) {
    LogError("submitCopyMemoryP2P failed!");
    cmd.setStatus(CL_OUT_OF_RESOURCES);
  }

  cmd.destination().signalWrite(&dstDevMem->dev());

  profilingEnd();
}

// ================================================================================================

void VirtualGPU::submitBatchCopyMemory(amd::BatchCopyMemoryCommand& cmd) {
  // Make sure VirtualGPU has an exclusive access to the resources
  std::scoped_lock lock(execution());

  profilingBegin(cmd, true);

  auto& copyOps = cmd.copyOps();
  if (copyOps.empty()) {
    profilingEnd();
    return;
  }

  bool result = true;

  if (!amd::IS_HIP) {
    device::Memory::SyncFlags syncFlags;
    syncFlags.skipEntire_ = false;

    for (const auto& op : copyOps) {
      Memory* srcDevMem = dev().getRocMemory(op.srcMemory);
      Memory* dstDevMem = dev().getRocMemory(op.dstMemory);

      if (srcDevMem == nullptr || dstDevMem == nullptr) {
        LogError("submitBatchCopyMemory: Invalid memory objects!");
        cmd.setStatus(CL_INVALID_MEM_OBJECT);
        profilingEnd();
        return;
      }

      dstDevMem->syncCacheFromHost(*this, syncFlags);
      srcDevMem->syncCacheFromHost(*this);
    }
  }

  // KernelBlitManager::copyBufferBatch handles the D2D/D2H/H2D/P2P split:
  // D2D copies use copyBuffer (kernel blit), D2H/H2D/P2P use DMA batch
  if (!blitMgr().copyBufferBatch(copyOps)) {
    LogError("submitBatchCopyMemory: Batch copy failed!");
    result = false;
  }

  // copyBufferBatch records every completion signal it produced. The last one sits at
  // current_id_ and is attached to this command; any signals that are not implicitly
  // ordered behind it (mixed shader + SDMA paths, or multiple SDMA engine groups running
  // in parallel) are queued as external signals. Only then is a barrier needed, to join
  // them into a single completion signal for this command -- otherwise the next command's
  // profilingBegin() clears those external signals and the dependency is lost.
  //
  // When there are no extra signals (e.g. a pure P2P/D2D batch that collapses to one
  // engine-group op), the sole completion signal already represents the whole batch and
  // the next op waits on it through the engine switch, so the barrier is pure overhead.
  if (!Barriers().IsExternalSignalListEmpty()) {
    dispatchBarrierPacket(kNopPacketHeader);
  }
  if (!result) {
    LogError("submitBatchCopyMemory failed!");
    // The error status drops the command's pins before the GPU passes the waits
    Barriers().KeepUntilRetired(cmd.TakePinnedHwEvents());
    cmd.setStatus(CL_OUT_OF_RESOURCES);
  } else {
    // The barrier pinned the batch signals it waits on
    Barriers().ReleaseHeldSignals();
    if (!amd::IS_HIP) {
      for (const auto& op : copyOps) {
        op.dstMemory->signalWrite(&dev());
      }
    }
  }

  profilingEnd();
}

// ================================================================================================
void VirtualGPU::SubmitBatchCopyMemoryRect(amd::BatchCopyMemoryRectCommand& cmd) {
  std::scoped_lock lock(execution());

  profilingBegin(cmd, true);

  const std::vector<amd::BatchCopyRectOp>& copy_ops = cmd.CopyOps();

  device::Memory::SyncFlags sync_flags;
  sync_flags.skipEntire_ = false;
  for (const amd::BatchCopyRectOp& op : copy_ops) {
    Memory* src_dev_mem = dev().getRocMemory(op.src_memory);
    Memory* dst_dev_mem = dev().getRocMemory(op.dst_memory);
    if (src_dev_mem == nullptr || dst_dev_mem == nullptr) {
      LogError("SubmitBatchCopyMemoryRect: Invalid memory objects!");
      cmd.setStatus(CL_INVALID_MEM_OBJECT);
      profilingEnd();
      return;
    }
    dst_dev_mem->syncCacheFromHost(*this, sync_flags);
    src_dev_mem->syncCacheFromHost(*this);
  }

  if (!blitMgr().CopyBufferRectBatch(copy_ops)) {
    LogError("SubmitBatchCopyMemoryRect: Batch rect copy failed!");
    cmd.setStatus(CL_OUT_OF_RESOURCES);
    profilingEnd();
    return;
  }

  // Several SDMA engines each complete their own signal. The barrier joins those signals
  // into the one completion signal attached to this command.
  if (!Barriers().IsExternalSignalListEmpty()) {
    dispatchBarrierPacket(kNopPacketHeader);
  }

  for (const amd::BatchCopyRectOp& op : copy_ops) {
    op.dst_memory->signalWrite(&dev());
  }

  profilingEnd();
}

// ================================================================================================
void VirtualGPU::SchedulePinnedMemoryRelease(amd::HostQueue& queue,
                                             std::vector<amd::Memory*> pinned_memory) {
  if (pinned_memory.empty()) {
    return;
  }

  std::unique_ptr<std::vector<amd::Memory*>> pinned_memory_ptr =
      std::make_unique<std::vector<amd::Memory*>>(std::move(pinned_memory));

  amd::Command* marker = new amd::Marker(queue, false);
  if (marker == nullptr) {
    releaseGpuMemoryFence();
    for (amd::Memory* pinned : *pinned_memory_ptr) {
      pinned->release();
    }
    return;
  }

  marker->setCommandEntryScope(amd::Device::kCacheStateIgnore);
  constexpr bool kNonBlockingCallback = false;
  if (!marker->setCallback(CL_COMPLETE, ReleasePinnedMemoryCallback, pinned_memory_ptr.get(),
                           kNonBlockingCallback)) {
    marker->release();
    releaseGpuMemoryFence();
    for (amd::Memory* pinned : *pinned_memory_ptr) {
      pinned->release();
    }
    return;
  }

  marker->enqueue();
  marker->release();
  pinned_memory_ptr.release();
}

// ================================================================================================
void VirtualGPU::SubmitBatchWriteMemory(amd::BatchWriteMemoryCommand& cmd) {
  // Make sure VirtualGPU has an exclusive access to the resources
  std::scoped_lock lock(execution());

  profilingBegin(cmd, true);

  const std::vector<amd::BatchWriteMemoryOp>& write_ops = cmd.WriteOps();

  if (!amd::IS_HIP) {
    device::Memory::SyncFlags sync_flags;
    sync_flags.skipEntire_ = false;

    for (const amd::BatchWriteMemoryOp& op : write_ops) {
      dev().getRocMemory(op.dst_memory)->syncCacheFromHost(*this, sync_flags);
    }
  }

  if (!blitMgr().WriteBufferBatch(write_ops)) {
    LogError("SubmitBatchWriteMemory: Batch write failed!");
    cmd.setStatus(CL_OUT_OF_RESOURCES);
    profilingEnd();
    return;
  }

  if (!amd::IS_HIP) {
    for (const amd::BatchWriteMemoryOp& op : write_ops) {
      op.dst_memory->signalWrite(&dev());
    }
  }

  profilingEnd();
  SchedulePinnedMemoryRelease(*cmd.queue(), cmd.TakePinnedMemory());
}

// ================================================================================================
void VirtualGPU::SubmitBatchReadMemory(amd::BatchReadMemoryCommand& cmd) {
  // Make sure VirtualGPU has an exclusive access to the resources
  std::scoped_lock lock(execution());

  profilingBegin(cmd, true);

  const std::vector<amd::BatchReadMemoryOp>& read_ops = cmd.ReadOps();

  if (!amd::IS_HIP) {
    for (const amd::BatchReadMemoryOp& op : read_ops) {
      dev().getRocMemory(op.src_memory)->syncCacheFromHost(*this);
    }
  }

  if (!blitMgr().ReadBufferBatch(read_ops)) {
    LogError("SubmitBatchReadMemory: Batch read failed!");
    cmd.setStatus(CL_OUT_OF_RESOURCES);
    profilingEnd();
    return;
  }

  profilingEnd();
  SchedulePinnedMemoryRelease(*cmd.queue(), cmd.TakePinnedMemory());
}

// ================================================================================================
void VirtualGPU::submitSvmMapMemory(amd::SvmMapMemoryCommand& cmd) {
  // Make sure VirtualGPU has an exclusive access to the resources
  std::scoped_lock lock(execution());

  profilingBegin(cmd, true);

  // no op for FGS supported device
  if (!dev().isFineGrainedSystem(true) && !dev().forceFineGrain(cmd.getSvmMem())) {
    // Make sure we have memory for the command execution
    Memory* memory = dev().getRocMemory(cmd.getSvmMem());

    memory->saveMapInfo(cmd.svmPtr(), cmd.origin(), cmd.size(), cmd.mapFlags(),
                        cmd.isEntireMemory());

    if (memory->mapMemory() != nullptr) {
      if (cmd.mapFlags() & (CL_MAP_READ | CL_MAP_WRITE)) {
        Memory* hsaMapMemory = dev().getRocMemory(memory->mapMemory());

        if (!blitMgr().copyBuffer(*memory, *hsaMapMemory, cmd.origin(), cmd.origin(), cmd.size(),
                                  cmd.isEntireMemory())) {
          LogError("submitSVMMapMemory() - copy failed");
          cmd.setStatus(CL_MAP_FAILURE);
        }
        // Wait on a kernel if one is outstanding
        releaseGpuMemoryFence();
        const void* mappedPtr = hsaMapMemory->owner()->getHostMem();
        std::memcpy(cmd.svmPtr(), mappedPtr, cmd.size()[0]);
      }
    } else {
      LogError("Unhandled svm map!");
    }
  }

  profilingEnd();
}

// ================================================================================================
void VirtualGPU::submitSvmUnmapMemory(amd::SvmUnmapMemoryCommand& cmd) {
  // Make sure VirtualGPU has an exclusive access to the resources
  std::scoped_lock lock(execution());

  profilingBegin(cmd, true);

  // no op for FGS supported device
  if (!dev().isFineGrainedSystem(true) && !dev().forceFineGrain(cmd.getSvmMem())) {
    Memory* memory = dev().getRocMemory(cmd.getSvmMem());
    const device::Memory::WriteMapInfo* writeMapInfo = memory->writeMapInfo(cmd.svmPtr());

    if (memory->mapMemory() != nullptr) {
      if (writeMapInfo->isUnmapWrite()) {
        // Wait on a kernel if one is outstanding
        releaseGpuMemoryFence();
        amd::Coord3D srcOrigin(0, 0, 0);
        Memory* hsaMapMemory = dev().getRocMemory(memory->mapMemory());

        void* mappedPtr = hsaMapMemory->owner()->getHostMem();
        std::memcpy(mappedPtr, cmd.svmPtr(), writeMapInfo->region_[0]);
        // Target is a remote resource, so copy
        if (!blitMgr().copyBuffer(*hsaMapMemory, *memory, writeMapInfo->origin_,
                                  writeMapInfo->origin_, writeMapInfo->region_,
                                  writeMapInfo->isEntire())) {
          LogError("submitSvmUnmapMemory() - copy failed");
          cmd.setStatus(CL_OUT_OF_RESOURCES);
        }
      }
    } else {
      LogError("Unhandled svm map!");
    }

    memory->clearUnmapInfo(cmd.svmPtr());
  }

  profilingEnd();
}

// ================================================================================================
void VirtualGPU::submitMapMemory(amd::MapMemoryCommand& cmd) {
  // Make sure VirtualGPU has an exclusive access to the resources
  std::scoped_lock lock(execution());

  profilingBegin(cmd, true);

  //! @todo add multi-devices synchronization when supported.

  roc::Memory* devMemory =
      reinterpret_cast<roc::Memory*>(cmd.memory().getDeviceMemory(dev(), false));

  cl_command_type type = cmd.type();
  bool imageBuffer = (cmd.memory().getType() == CL_MEM_OBJECT_IMAGE1D_BUFFER);
  if (imageBuffer) {
    type = CL_COMMAND_MAP_BUFFER;
  }

  // Save map requirement.
  cl_map_flags mapFlag = cmd.mapFlags();

  // Treat no map flag as read-write.
  if (mapFlag == 0) {
    mapFlag = CL_MAP_READ | CL_MAP_WRITE;
  }

  devMemory->saveMapInfo(cmd.mapPtr(), cmd.origin(), cmd.size(), mapFlag, cmd.isEntireMemory());

  // Sync to the map target.
  // If we have host memory, use it
  if ((devMemory->owner()->getHostMem() != nullptr) &&
      (devMemory->owner()->getSvmPtr() == nullptr)) {
    // Target is the backing store, so just ensure that owner is up-to-date
    devMemory->owner()->cacheWriteBack(this);

    if (devMemory->isHostMemDirectAccess()) {
      // Add memory to VA cache, so rutnime can detect direct access to VA
      dev().addVACache(devMemory);
    }
  } else if (devMemory->IsPersistentDirectMap()) {
    // Persistent memory - NOP map
  } else if (mapFlag & (CL_MAP_READ | CL_MAP_WRITE)) {
    bool result = false;
    roc::Memory* hsaMemory = static_cast<roc::Memory*>(devMemory);

    amd::Memory* mapMemory = hsaMemory->mapMemory();
    void* hostPtr =
        mapMemory == nullptr ? hsaMemory->owner()->getHostMem() : mapMemory->getHostMem();

    if (type == CL_COMMAND_MAP_BUFFER) {
      amd::Coord3D origin(cmd.origin()[0]);
      amd::Coord3D size(cmd.size()[0]);
      amd::Coord3D dstOrigin(cmd.origin()[0], 0, 0);
      if (imageBuffer) {
        size_t elemSize = cmd.memory().asImage()->getImageFormat().getElementSize();
        origin.c[0] *= elemSize;
        size.c[0] *= elemSize;
      }

      if (mapMemory != nullptr) {
        roc::Memory* hsaMapMemory =
            static_cast<roc::Memory*>(mapMemory->getDeviceMemory(dev(), false));
        result = blitMgr().copyBuffer(*hsaMemory, *hsaMapMemory, origin, dstOrigin, size,
                                      cmd.isEntireMemory());
        void* svmPtr = devMemory->owner()->getSvmPtr();
        if ((svmPtr != nullptr) && (hostPtr != svmPtr)) {
          // Wait on a kernel if one is outstanding
          releaseGpuMemoryFence();
          std::memcpy(svmPtr, hostPtr, size[0]);
        }
      } else {
        result = blitMgr().readBuffer(*hsaMemory, static_cast<char*>(hostPtr) + origin[0], origin,
                                      size, cmd.isEntireMemory());
      }
    } else if (type == CL_COMMAND_MAP_IMAGE) {
      amd::Image* image = cmd.memory().asImage();
      if (mapMemory != nullptr) {
        roc::Memory* hsaMapMemory =
            static_cast<roc::Memory*>(mapMemory->getDeviceMemory(dev(), false));
        result =
            blitMgr().copyImageToBuffer(*hsaMemory, *hsaMapMemory, cmd.origin(),
                                        amd::Coord3D(0, 0, 0), cmd.size(), cmd.isEntireMemory());
      } else {
        result = blitMgr().readImage(*hsaMemory, hostPtr, amd::Coord3D(0), image->getRegion(),
                                     image->getRowPitch(), image->getSlicePitch(), true);
      }
    } else {
      ShouldNotReachHere();
    }

    if (!result) {
      LogError("submitMapMemory failed!");
      cmd.setStatus(CL_OUT_OF_RESOURCES);
    }
  }

  profilingEnd();
}

// ================================================================================================
void VirtualGPU::submitUnmapMemory(amd::UnmapMemoryCommand& cmd) {
  // Make sure VirtualGPU has an exclusive access to the resources
  std::scoped_lock lock(execution());

  roc::Memory* devMemory = static_cast<roc::Memory*>(cmd.memory().getDeviceMemory(dev(), false));

  const device::Memory::WriteMapInfo* mapInfo = devMemory->writeMapInfo(cmd.mapPtr());
  if (nullptr == mapInfo) {
    LogError("Unmap without map call");
    return;
  }

  profilingBegin(cmd, true);

  // Force buffer write for IMAGE1D_BUFFER
  bool imageBuffer = (cmd.memory().getType() == CL_MEM_OBJECT_IMAGE1D_BUFFER);

  // We used host memory
  if ((devMemory->owner()->getHostMem() != nullptr) &&
      (devMemory->owner()->getSvmPtr() == nullptr)) {
    if (mapInfo->isUnmapWrite()) {
      // Target is the backing store, so sync
      devMemory->owner()->signalWrite(nullptr);
      devMemory->syncCacheFromHost(*this);
    }
    if (devMemory->isHostMemDirectAccess()) {
      // Remove memory from VA cache
      dev().removeVACache(devMemory);
    }
  } else if (devMemory->IsPersistentDirectMap()) {
    // Persistent memory - NOP unmap
  } else if (mapInfo->isUnmapWrite()) {
    // Commit the changes made by the user.
    if (!devMemory->isHostMemDirectAccess()) {
      bool result = false;

      amd::Memory* mapMemory = devMemory->mapMemory();
      if (cmd.memory().asImage() && !imageBuffer) {
        amd::Image* image = cmd.memory().asImage();
        if (mapMemory != nullptr) {
          roc::Memory* hsaMapMemory =
              static_cast<roc::Memory*>(mapMemory->getDeviceMemory(dev(), false));
          result =
              blitMgr().copyBufferToImage(*hsaMapMemory, *devMemory, amd::Coord3D(0, 0, 0),
                                          mapInfo->origin_, mapInfo->region_, mapInfo->isEntire());
        } else {
          void* hostPtr = devMemory->owner()->getHostMem();

          result = blitMgr().writeImage(hostPtr, *devMemory, amd::Coord3D(0), image->getRegion(),
                                        image->getRowPitch(), image->getSlicePitch(), true);
        }
      } else {
        amd::Coord3D origin(mapInfo->origin_[0]);
        amd::Coord3D size(mapInfo->region_[0]);
        amd::Coord3D dstOrigin(mapInfo->origin_[0]);
        if (imageBuffer) {
          size_t elemSize = cmd.memory().asImage()->getImageFormat().getElementSize();
          origin.c[0] *= elemSize;
          size.c[0] *= elemSize;
        }
        if (mapMemory != nullptr) {
          roc::Memory* hsaMapMemory =
              static_cast<roc::Memory*>(mapMemory->getDeviceMemory(dev(), false));

          const void* svmPtr = devMemory->owner()->getSvmPtr();
          void* hostPtr = mapMemory->getHostMem();
          if ((svmPtr != nullptr) && (hostPtr != svmPtr)) {
            // Wait on a kernel if one is outstanding
            releaseGpuMemoryFence();
            std::memcpy(hostPtr, svmPtr, size[0]);
          }
          result = blitMgr().copyBuffer(*hsaMapMemory, *devMemory, origin, dstOrigin, size,
                                        mapInfo->isEntire());
        } else {
          result = blitMgr().writeBuffer(cmd.mapPtr(), *devMemory, origin, size);
        }
      }
      if (!result) {
        LogError("submitMapMemory failed!");
        cmd.setStatus(CL_OUT_OF_RESOURCES);
      }
    }

    cmd.memory().signalWrite(&dev());
  }

  devMemory->clearUnmapInfo(cmd.mapPtr());

  profilingEnd();
}

// ================================================================================================
bool VirtualGPU::fillMemory(cl_command_type type, amd::Memory* amdMemory, const void* pattern,
                            size_t patternSize, const amd::Coord3D& surface,
                            const amd::Coord3D& origin, const amd::Coord3D& size, bool forceBlit) {
  // Make sure VirtualGPU has an exclusive access to the resources
  std::scoped_lock lock(execution());

  Memory* memory = dev().getRocMemory(amdMemory);

  bool entire = amdMemory->isEntirelyCovered(origin, size);
  // Synchronize memory from host if necessary
  device::Memory::SyncFlags syncFlags;
  syncFlags.skipEntire_ = entire;
  memory->syncCacheFromHost(*this, syncFlags);

  bool result = false;
  bool imageBuffer = false;
  float fillValue[4];

  // Force fill buffer for IMAGE1D_BUFFER
  if ((type == CL_COMMAND_FILL_IMAGE) && (amdMemory->getType() == CL_MEM_OBJECT_IMAGE1D_BUFFER)) {
    type = CL_COMMAND_FILL_BUFFER;
    imageBuffer = true;
  }

  // Find the the right fill operation
  switch (type) {
    case CL_COMMAND_SVM_MEMFILL:
    case CL_COMMAND_FILL_BUFFER: {
      amd::Coord3D realSurf(surface[0], surface[1], surface[2]);
      amd::Coord3D realOrigin(origin[0], origin[1], origin[2]);
      amd::Coord3D realSize(size[0], size[1], size[2]);
      // Reprogram fill parameters if it's an IMAGE1D_BUFFER object
      if (imageBuffer) {
        size_t elemSize = amdMemory->asImage()->getImageFormat().getElementSize();
        realOrigin.c[0] *= elemSize;
        realSize.c[0] *= elemSize;
        memset(fillValue, 0, sizeof(fillValue));
        amdMemory->asImage()->getImageFormat().formatColor(pattern, fillValue);
        pattern = fillValue;
        patternSize = elemSize;
      }
      result = blitMgr().fillBuffer(*memory, pattern, patternSize, realSurf, realOrigin, realSize,
                                    entire, forceBlit);
      break;
    }
    case CL_COMMAND_FILL_IMAGE: {
      result = blitMgr().fillImage(*memory, pattern, origin, size, entire);
      break;
    }
    default:
      ShouldNotReachHere();
      break;
  }

  if (!result) {
    LogError("submitFillMemory failed!");
  }

  amdMemory->signalWrite(&dev());
  return result;
}

// ================================================================================================
void VirtualGPU::submitFillMemory(amd::FillMemoryCommand& cmd) {
  // Make sure VirtualGPU has an exclusive access to the resources
  std::scoped_lock lock(execution());

  profilingBegin(cmd);

  // HIP forces the blit path for memset. Under DTIF fast-copy, device allocations are
  // HostMemoryDirectAccess, so fillBuffer1D() may use the host fill instead, but only when
  // releaseGpuMemoryFence() has nothing to wait for. Otherwise the host fill would block the
  // caller on prior or cross-stream work and the memset would no longer be asynchronous.
  // The host fill is also 1D only and records no packet when captured into a graph.
  bool force_blit = amd::IS_HIP;
  if (force_blit && HSA_ENABLE_DTIF_FAST_COPY) {
    // IsQueueIdle() short-circuits to true when this HW queue has never been written, so check
    // the tracked completion signal separately: a barrier signal can still be outstanding.
    const ProfilingSignal* last_signal = Barriers().GetLastSignal();
    const bool signal_idle = last_signal == nullptr ||
                             Hsa::signal_load_relaxed(last_signal->signal_) == 0;
    const bool nothing_pending = IsQueueIdle() && signal_idle && !IsPendingDispatch() &&
                                 !isFenceDirty() && Barriers().IsExternalSignalListEmpty();
    const bool is_1d = cmd.size()[1] == 1 && cmd.size()[2] == 1;
    force_blit = !nothing_pending || !is_1d || cmd.getPktCapturingState();
  }

  if (!fillMemory(cmd.type(), &cmd.memory(), cmd.pattern(), cmd.patternSize(), cmd.surface(),
                  cmd.origin(), cmd.size(), force_blit)) {
    cmd.setStatus(CL_INVALID_OPERATION);
  }
  profilingEnd();
}

// ================================================================================================
void VirtualGPU::submitStreamOperation(amd::StreamOperationCommand& cmd) {
  // Make sure VirtualGPU has an exclusive access to the resources
  std::scoped_lock lock(execution());
  profilingBegin(cmd);

  const cl_command_type type = cmd.type();
  const uint64_t value = cmd.value();
  const uint64_t mask = cmd.mask();
  const unsigned int flags = cmd.flags();
  const size_t sizeBytes = cmd.sizeBytes();
  const size_t offset = cmd.offset();

  amd::Memory* amdMemory = &cmd.memory();
  Memory* memory = dev().getRocMemory(amdMemory);

  if (type == ROCCLR_COMMAND_STREAM_WAIT_VALUE) {
    if (GPU_STREAMOPS_CP_WAIT) {
      uint16_t header = kBarrierVendorPacketHeader;
      Buffer* buff = static_cast<Buffer*>(memory);
      hsa_signal_t signal = buff->getSignal();

      // mask is always applied on value at signal before performing
      // the comparision defiend by 'condition'
      switch (flags) {
        case ROCCLR_STREAM_WAIT_VALUE_GTE: {
          dispatchBarrierValuePacket(header, false, signal, value, mask, HSA_SIGNAL_CONDITION_GTE,
                                     true);
          break;
        }
        case ROCCLR_STREAM_WAIT_VALUE_EQ: {
          dispatchBarrierValuePacket(header, false, signal, value, mask, HSA_SIGNAL_CONDITION_EQ,
                                     true);
          break;
        }
        case ROCCLR_STREAM_WAIT_VALUE_AND: {
          dispatchBarrierValuePacket(header, false, signal, 0, (value & mask),
                                     HSA_SIGNAL_CONDITION_NE, true);
          break;
        }
        case ROCCLR_STREAM_WAIT_VALUE_NOR: {
          uint64_t norValue = ~value & mask;
          dispatchBarrierValuePacket(header, false, signal, norValue, norValue,
                                     HSA_SIGNAL_CONDITION_NE, true);
          break;
        }
        default:
          ShouldNotReachHere();
          break;
      }
    }
    // Use a blit kernel to perform the wait operation
    else {
      // Even though the blit kernel uses an atomic with system scope, we still need to add system scope on
      // the AQLPacket because atomics on kernels can bypass L2 cache on some hardware.
      addSystemScope();

      // mask is applied on value before performing
      // the comparision defined by 'condition'
      bool result = blitMgr().streamOpsWait(*memory, value, offset, sizeBytes, flags, mask);
      ClPrint(amd::LOG_DEBUG, amd::LOG_COPY,
              "Waiting for value: 0x%lx."
              " Flags: 0x%lx mask: 0x%lx",
              value, flags, mask);
      if (!result) {
        LogError("submitStreamOperation: Wait failed!");
      }
    }
  } else if (type == ROCCLR_COMMAND_STREAM_WRITE_VALUE) {
    // Even though the blit kernel uses system scope atomic, we still need to add system scope on
    // the AQLPacket because atomics on kernels can bypass L2 cache on some hardware.
    addSystemScope();

    bool result = false;
    switch (flags) {
      case ROCCLR_STREAM_WRITE_VALUE_DEFAULT: {
        result = blitMgr().streamOpsWrite(*memory, value, offset, sizeBytes);
        break;
      }
      case ROCCLR_STREAM_WRITE_VALUE_INCREMENT: {
        result = blitMgr().streamOpsIncrement(*memory, value, offset, sizeBytes);
        break;
      }
      case ROCCLR_STREAM_WRITE_VALUE_DECREMENT: {
        result = blitMgr().streamOpsDecrement(*memory, value, offset, sizeBytes);
        break;
      }
      default: {
        ShouldNotReachHere();
        break;
      }
    }

    if (!result) {
      LogError("submitStreamOperation: Write failed!");
    }
  } else {
    ShouldNotReachHere();
  }
  profilingEnd();
}

// ================================================================================================
void VirtualGPU::submitBatchMemoryOperation(amd::BatchMemoryOperationCommand& cmd) {
  // Make sure VirtualGPU has an exclusive access to the resources
  std::scoped_lock lock(execution());
  profilingBegin(cmd);

  // System scope is needed here to order this packet against writes made by EARLIER
  // packets on the same stream, not for the write performed by this one. The blit kernel
  // already stores the value with system scope, so the value itself reaches a peer agent
  // without any flush -- which is precisely the hazard: data left in this agent's L2 by a
  // preceding agent-scope dispatch (e.g. fillBuffer) has not drained yet, so the value
  // overtakes it. The system-scope acquire makes this agent's caches coherent before the
  // packet runs. Matches submitStreamOperation(), which does the same for its blit paths.
  addSystemScope();

  bool result = blitMgr().batchMemOps(cmd.getParamPtr(), cmd.paramSize(), cmd.count());
  if (!result) {
    LogError("submitBatchMemoryOperation failed!");
    cmd.setStatus(CL_INVALID_OPERATION);
  }
  profilingEnd();
}

// ================================================================================================
void VirtualGPU::submitVirtualMap(amd::VirtualMapCommand& vcmd) {
  // Make sure VirtualGPU has an exclusive access to the resources
  std::scoped_lock lock(execution());

  profilingBegin(vcmd);

  // Find the amd::Memory object for virtual ptr. vcmd.ptr() is vaddr.
  amd::Memory* vaddr_base_obj = amd::MemObjMap::FindVirtualMemObj(vcmd.ptr());
  if (vaddr_base_obj == nullptr || !(vaddr_base_obj->getMemFlags() & CL_MEM_VA_RANGE_AMD)) {
    profilingEnd();
    return;
  }

  void* va = const_cast<void*>(vcmd.ptr());
  cl_int status = CL_SUCCESS;
  // If Physical address is set, then it is map command. If not set, it is unmap command.
  if (vcmd.memory() != nullptr) {
    status = dev().MapPhysicalToVirtual(va, vcmd.size(), vcmd.memory(), vcmd.trackMapping());
  } else {
    dispatchBarrierPacket(kBarrierPacketHeader, false);
    Barriers().WaitCurrent();

    status = dev().UnmapVirtual(va, vcmd.size(), vcmd.trackMapping());
  }

  if (status != CL_SUCCESS) {
    vcmd.setStatus(status);
  }

  // Since this is a memory operation, the HW event set for barrier packet
  // may not encapsulate what the command wants to do. Hence clear the hw_event
  constexpr bool kClearHwEvent = true;
  profilingEnd(kClearHwEvent);
}

// ================================================================================================
void VirtualGPU::submitSvmFillMemory(amd::SvmFillMemoryCommand& cmd) {
  // Make sure VirtualGPU has an exclusive access to the resources
  std::scoped_lock lock(execution());

  profilingBegin(cmd);

  amd::Memory* dstMemory = amd::MemObjMap::FindMemObj(cmd.dst());

  if (!dev().isFineGrainedSystem(true) ||
      ((dstMemory != nullptr) && !dev().forceFineGrain(dstMemory))) {
    size_t patternSize = cmd.patternSize();
    size_t fillSize = patternSize * cmd.times();

    size_t offset = reinterpret_cast<uintptr_t>(cmd.dst()) -
                    reinterpret_cast<uintptr_t>(dstMemory->getSvmPtr());

    amd::Coord3D origin(offset, 0, 0);
    amd::Coord3D size(fillSize, 1, 1);

    assert((dstMemory->validateRegion(origin, size)) && "The incorrect fill size!");

    if (!fillMemory(cmd.type(), dstMemory, cmd.pattern(), cmd.patternSize(), size, origin, size,
                    true)) {
      cmd.setStatus(CL_INVALID_OPERATION);
    }
  } else {
    // Stall GPU for CPU access to memory
    releaseGpuMemoryFence();
    // for FGS capable device, fill CPU memory directly
    amd::SvmBuffer::memFill(cmd.dst(), cmd.pattern(), cmd.patternSize(), cmd.times());
  }

  profilingEnd();
}

// ================================================================================================
void VirtualGPU::submitMigrateMemObjects(amd::MigrateMemObjectsCommand& vcmd) {
  // Make sure VirtualGPU has an exclusive access to the resources
  std::scoped_lock lock(execution());

  profilingBegin(vcmd);

  for (auto itr : vcmd.memObjects()) {
    // Find device memory
    Memory* memory = dev().getRocMemory(&(*itr));

    if (vcmd.migrationFlags() & CL_MIGRATE_MEM_OBJECT_HOST) {
      if (!memory->isHostMemDirectAccess()) {
        // Make sure GPU finished operation before synchronization with the backing store
        releaseGpuMemoryFence();
      }
      memory->mgpuCacheWriteBack(*this);
    } else if (vcmd.migrationFlags() & CL_MIGRATE_MEM_OBJECT_CONTENT_UNDEFINED) {
      // Synchronize memory from host if necessary.
      // The sync function will perform memory migration from
      // another device if necessary
      device::Memory::SyncFlags syncFlags;
      memory->syncCacheFromHost(*this, syncFlags);
    } else {
      LogWarning("Unknown operation for memory migration!");
    }
  }

  profilingEnd();
}

// ================================================================================================
bool VirtualGPU::createSchedulerParam() {
  if (nullptr != schedulerQueue_) {
    return true;
  }

  while (true) {
    // The queue is written by multiple threads of the scheduler kernel
    if (HSA_STATUS_SUCCESS !=
        Hsa::queue_create(gpu_device(), 2048, HSA_QUEUE_TYPE_MULTI, callbackQueue, &roc_device_,
                          std::numeric_limits<uint>::max(), std::numeric_limits<uint>::max(),
                          &schedulerQueue_)) {
      break;
    }

    schedulerDoorbell_ = nullptr;
    if (DEBUG_CLR_DIRECT_DOORBELL) {
      uint64_t db_id = 0;
      if (hsa_amd_queue_get_info(schedulerQueue_, HSA_AMD_QUEUE_INFO_DOORBELL_ID, &db_id) ==
              HSA_STATUS_SUCCESS &&
          db_id != 0) {
        schedulerDoorbell_ = reinterpret_cast<volatile uint64_t*>(db_id);
      }
    }

#if defined(_WIN32)
  if (!isSchedulerQueueThreadRunning()) {
    std::call_once(scheduler_thread_init_, [this]() { startSchedulerQueueThread(); });
  }
#endif  // _WIN32
    return true;
  }

  if (nullptr != schedulerQueue_) {
    Hsa::queue_destroy(schedulerQueue_);
    schedulerQueue_ = nullptr;
  }

  return false;
}

void VirtualGPU::startSchedulerQueueThread() {
  schedulerQueueThreadRunning_.store(true, std::memory_order_release);

  schedulerQueueThread_ = std::thread([this]() {
    uint64_t updated_write_index = 0;
    while (isSchedulerQueueThreadRunning()) {

      // Wait until scheduler events are added or thread termination
      {
        std::unique_lock<std::mutex> lock(scheduler_mutex_);
        scheduler_cv_.wait(lock, [this]() {
          return !pendingSchedulerEvents_.empty() ||
                 !isSchedulerQueueThreadRunning();
        });
      }

      // Actively monitor the scheduler queue while any sync event is pending.
      bool has_active_events = true;
      while (has_active_events && isSchedulerQueueThreadRunning()) {
        uint64_t write_index = Hsa::queue_load_write_index_scacquire(schedulerQueue_);

        if (write_index > updated_write_index) {
          // New packets in the scheduler queue, ringing the doorbell
          if (schedulerDoorbell_) {
            amd::ringDoorbell(schedulerDoorbell_, write_index - 1);
          } else {
            Hsa::signal_store_screlease(schedulerQueue_->doorbell_signal, write_index - 1);
          }
          updated_write_index = write_index;
        } else {
          // Yield briefly before re-checking.
          amd::Os::yield();
        }
        // Check all scheduler completion signals, remove the completed ones
        {
          std::lock_guard<std::mutex> lock(scheduler_mutex_);
          pendingSchedulerEvents_.erase(
            std::remove_if(pendingSchedulerEvents_.begin(),
                           pendingSchedulerEvents_.end(),
                           [](hsa_signal_t signal) {
                             return (Hsa::signal_load_relaxed(signal) == 0);
                           }),
                    pendingSchedulerEvents_.end());
          has_active_events = !pendingSchedulerEvents_.empty();
        }
      }
      // All scheduler completion signals completed, go back to wait
    }
  });
}

// ================================================================================================
uint64_t VirtualGPU::getVQVirtualAddress() {
  Memory* vqMem = dev().getRocMemory(virtualQueue_);
  return reinterpret_cast<uint64_t>(vqMem->getDeviceMemory());
}

// ================================================================================================
bool VirtualGPU::createVirtualQueue(uint deviceQueueSize) {
  uint MinDeviceQueueSize = 16 * 1024;
  deviceQueueSize = std::max(deviceQueueSize, MinDeviceQueueSize);

  maskGroups_ = deviceQueueSize / (512 * Ki);
  maskGroups_ = (maskGroups_ == 0) ? 1 : maskGroups_;

  // Align the queue size for the multiple dispatch scheduler.
  // Each thread works with 32 entries * maskGroups
  uint extra = deviceQueueSize % (sizeof(AmdAqlWrap) * DeviceQueueMaskSize * maskGroups_);
  if (extra != 0) {
    deviceQueueSize += (sizeof(AmdAqlWrap) * DeviceQueueMaskSize * maskGroups_) - extra;
  }

  if (deviceQueueSize_ == deviceQueueSize) {
    return true;
  } else {
    if (0 != deviceQueueSize_) {
      virtualQueue_->release();
      virtualQueue_ = nullptr;
      deviceQueueSize_ = 0;
      schedulerThreads_ = 0;
    }
  }

  uint numSlots = deviceQueueSize / sizeof(AmdAqlWrap);
  uint allocSize = deviceQueueSize;

  // Add the virtual queue header
  allocSize += sizeof(AmdVQueueHeader);
  allocSize = amd::alignUp(allocSize, sizeof(AmdAqlWrap));

  uint argOffs = allocSize;

  // Add the kernel arguments and wait events
  uint singleArgSize = amd::alignUp(
      dev().info().maxParameterSize_ + 64 + dev().settings().numWaitEvents_ * sizeof(uint64_t),
      sizeof(AmdAqlWrap));
  allocSize += singleArgSize * numSlots;

  uint eventsOffs = allocSize;
  // Add the device events
  allocSize += dev().settings().numDeviceEvents_ * sizeof(AmdEvent);

  uint eventMaskOffs = allocSize;
  // Add mask array for events
  allocSize += amd::alignUp(dev().settings().numDeviceEvents_, DeviceQueueMaskSize) / 8;

  uint slotMaskOffs = allocSize;
  // Add mask array for AmdAqlWrap slots
  allocSize += amd::alignUp(numSlots, DeviceQueueMaskSize) / 8;

  // Align size to 64 bytes for more efficient fill operation
  allocSize = amd::alignUp(allocSize, 8 * sizeof(uint64_t));

  // CL_MEM_ALLOC_HOST_PTR/CL_MEM_READ_WRITE
  virtualQueue_ = new (dev().context()) amd::Buffer(dev().context(), CL_MEM_READ_WRITE, allocSize);

  if ((nullptr != virtualQueue_) && !virtualQueue_->create(nullptr)) {
    virtualQueue_->release();
    return false;
  }

  Memory* vqMem = dev().getRocMemory(virtualQueue_);

  if (nullptr == vqMem) {
    return false;
  }

  uint64_t vqVA = reinterpret_cast<uint64_t>(vqMem->getDeviceMemory());

  // Use shadow to prepare the data structure in host.
  auto shadow = std::make_unique<uint8_t[]>(allocSize);

  std::memset(&shadow[0], 0, allocSize);

  AmdVQueueHeader* header = reinterpret_cast<AmdVQueueHeader*>(&shadow[0]);
  // Initialize the virtual queue header
  header->aql_slot_num = numSlots;
  header->event_slot_num = dev().settings().numDeviceEvents_;
  header->event_slot_mask = vqVA + eventMaskOffs;
  header->event_slots = vqVA + eventsOffs;
  header->aql_slot_mask = vqVA + slotMaskOffs;
  header->wait_size = dev().settings().numWaitEvents_;
  header->arg_size = dev().info().maxParameterSize_ + 64;
  header->mask_groups = maskGroups_;

  // Go over all slots and perform initialization
  size_t offset = sizeof(AmdVQueueHeader);
  for (uint i = 0; i < numSlots; ++i) {
    AmdAqlWrap* slot = reinterpret_cast<AmdAqlWrap*>(&shadow[0] + offset);
    uint64_t argStart = vqVA + argOffs + i * singleArgSize;

    slot->aql.kernarg_address = reinterpret_cast<void*>(argStart);
    slot->wait_list = argStart + dev().info().maxParameterSize_ + 64;

    offset += sizeof(AmdAqlWrap);
  }

  amd::Coord3D origin(0, 0, 0);
  amd::Coord3D region(allocSize, 1, 1);

  // copy the data structure from host to GPU
  if (!dev().xferMgr().writeBuffer(&shadow[0], *vqMem, origin, region)) {
    return false;
  }

  deviceQueueSize_ = deviceQueueSize;
  schedulerThreads_ = numSlots / (DeviceQueueMaskSize * maskGroups_);

  return true;
}

void VirtualGPU::HiddenHeapInit() {
  // We don't really need its id, just want to ensure the queue is created.
  (void)getQueueID();
  const_cast<Device&>(dev()).HiddenHeapInit(*this);
}

// ================================================================================================
hsa_amd_packet_type8_t VirtualGPU::SelectExtDispatchAmdFormat(
    bool ext_dispatch_packet, const amd::NDRangeKernelCommand* vcmd) const {
  // Format 4 carries the launch descriptor by pointer into the metadata packet, so it is only
  // usable when this queue has a metadata ring to hold the descriptor.
  if (ext_dispatch_packet && vcmd != nullptr && vcmd->dynDataPrefetchConfig().isEnabled() &&
      metadata_preloader_.HasMetadataQueue()) {
    return HSA_AMD_PACKET_TYPE_EXT_KERNEL_DISPATCH_LD;
  }
  return HSA_AMD_PACKET_TYPE_EXT_KERNEL_DISPATCH;
}

// ================================================================================================
bool VirtualGPU::submitKernelInternal(const amd::NDRangeContainer& sizes, const amd::Kernel& kernel,
                                      const_address parameters, void* event_handle,
                                      uint32_t sharedMemBytes, amd::NDRangeKernelCommand* vcmd,
                                      hsa_kernel_dispatch_packet_t* aql_packet,
                                      bool attach_signal) {
  device::Kernel* devKernel = const_cast<device::Kernel*>(kernel.getDeviceKernel(dev()));
  Kernel& gpuKernel = static_cast<Kernel&>(*devKernel);
  size_t ldsUsage = gpuKernel.WorkgroupGroupSegmentByteSize();
  bool imageBufferWrtBack = false;                  // Image buffer write back is required
  std::vector<device::Memory*> wrtBackImageBuffer;  // Array of images for write back

  // Check memory dependency and SVM objects
  bool coopGroups = (vcmd != nullptr) ? vcmd->cooperativeGroups() : false;
  if (!processMemObjects(kernel, parameters, ldsUsage, coopGroups, imageBufferWrtBack,
                         wrtBackImageBuffer)) {
    LogError("Wrong memory objects!");
    return false;
  }

  // Init PrintfDbg object if printf is enabled.
  bool printfEnabled = (gpuKernel.printfInfo().size() > 0) ? true : false;
  if (!printfDbg()->init(printfEnabled)) {
    LogError("\nPrintfDbg object initialization failed!");
    return false;
  }

  const amd::KernelSignature& signature = kernel.signature();

  bool isGraphCapture = command_ != nullptr && command_->getPktCapturingState();

  ClPrint(amd::LOG_INFO, amd::LOG_KERN2, "ShaderName : %s", gpuKernel.getDemangledName().c_str());
  ClPrint(amd::LOG_DETAIL_DEBUG, amd::LOG_KERN,
          "argSize = %u, KernargSegmentByteSize = %u, KernargSegmentAlignment = %u",
          std::min(gpuKernel.KernargSegmentByteSize(), signature.paramsSize()),
          gpuKernel.KernargSegmentByteSize(), gpuKernel.KernargSegmentAlignment());

  amd::NDRange local_size(sizes.local());
  address hidden_arguments = const_cast<address>(parameters);
  // Calculate local size if it wasn't provided
  devKernel->FindLocalWorkSize(sizes.dimensions(), sizes.global(), local_size);

  uint16_t local[3] = {1, 1, 1};
  uint32_t global[3] = {1, 1, 1};
  for (uint i = 0; i < sizes.dimensions(); i++) {
    global[i] = static_cast<uint32_t>(sizes.global()[i]);
    local[i] = static_cast<uint16_t>(local_size[i]);
  }
  uint64_t spVA = 0;
  // Check if runtime has to setup hidden arguments
  for (uint32_t i = signature.numParameters(); i < signature.numParametersAll(); ++i) {
    const auto& it = signature.at(i);
    switch (it.info_.oclObject_) {
      case amd::KernelParameterDescriptor::HiddenNone:
        break;
      case amd::KernelParameterDescriptor::HiddenGlobalOffsetX: {
        WriteAqlArgAt(hidden_arguments, sizes.offset()[0], it.size_, it.offset_);
        break;
      }
      case amd::KernelParameterDescriptor::HiddenGlobalOffsetY: {
        if (sizes.dimensions() >= 2) {
          WriteAqlArgAt(hidden_arguments, sizes.offset()[1], it.size_, it.offset_);
        }
        break;
      }
      case amd::KernelParameterDescriptor::HiddenGlobalOffsetZ: {
        if (sizes.dimensions() >= 3) {
          WriteAqlArgAt(hidden_arguments, sizes.offset()[2], it.size_, it.offset_);
        }
        break;
      }
      case amd::KernelParameterDescriptor::HiddenPrintfBuffer: {
        uintptr_t bufferPtr = reinterpret_cast<uintptr_t>(printfDbg()->dbgBuffer());
        if (printfEnabled && bufferPtr) {
          WriteAqlArgAt(hidden_arguments, bufferPtr, it.size_, it.offset_);
        }
        break;
      }
      case amd::KernelParameterDescriptor::HiddenHostcallBuffer: {
        if (amd::IS_HIP) {
          if (dev().info().pcie_atomics_) {
            uintptr_t buffer = reinterpret_cast<uintptr_t>(getOrCreateHostcallBuffer());
            if (!buffer) {
              LogError("Kernel expects a hostcall buffer, but none found");
              return false;
            }
            WriteAqlArgAt(hidden_arguments, buffer, it.size_, it.offset_);
          } else {
            LogError("Pcie atomics not enabled, hostcall not supported");
            return false;
          }
        }
        break;
      }
      case amd::KernelParameterDescriptor::HiddenDefaultQueue: {
        uint64_t vqVA = 0;
        amd::DeviceQueue* defQueue = kernel.program().context().defDeviceQueue(dev());
        if (nullptr != defQueue && devKernel->dynamicParallelism()) {
          if (!createVirtualQueue(defQueue->size()) || !createSchedulerParam()) {
            return false;
          }
          vqVA = getVQVirtualAddress();
        }
        WriteAqlArgAt(hidden_arguments, vqVA, it.size_, it.offset_);
        break;
      }
      case amd::KernelParameterDescriptor::HiddenCompletionAction: {
        if (devKernel->dynamicParallelism()) {
          auto params = allocKernArg(sizeof(AmdAqlWrap), 64);
          AmdAqlWrap* wrap = reinterpret_cast<AmdAqlWrap*>(params);
          memset(wrap, 0, sizeof(AmdAqlWrap));
          wrap->state = AQL_WRAP_DONE;
          spVA = reinterpret_cast<uint64_t>(wrap);
        }
        WriteAqlArgAt(hidden_arguments, spVA, it.size_, it.offset_);
        break;
      }
      case amd::KernelParameterDescriptor::HiddenMultiGridSync: {
        bool multiGridSync = (vcmd != nullptr) ? vcmd->cooperativeMultiDeviceGroups() : false;
        bool singleGridSync = (vcmd != nullptr) ? vcmd->cooperativeGroups() : false;
        Device::MGSyncInfo* syncInfo = nullptr;
        if (multiGridSync) {
          // Find CPU pointer to the right sync info structure. It should be after MGSyncData
          syncInfo = reinterpret_cast<Device::MGSyncInfo*>(
              dev().MGSync() + Device::kMGInfoSizePerDevice * dev().index() +
              Device::kMGSyncDataSize);
          // Update sync data address. Use the offset adjustment to the right location
          syncInfo->mgs = reinterpret_cast<Device::MGSyncData*>(
              dev().MGSync() + Device::kMGInfoSizePerDevice * vcmd->firstDevice());
        } else if (singleGridSync) {
          syncInfo = reinterpret_cast<Device::MGSyncInfo*>(allocKernArg(Device::kSGInfoSize, 64));
          syncInfo->mgs = nullptr;
        }
        if (multiGridSync || singleGridSync) {
          // Update sync data address.
          syncInfo->sgs = {0};
          // Fill rest of sync info fields
          syncInfo->grid_id = vcmd->gridId();
          syncInfo->num_grids = vcmd->numGrids();
          syncInfo->prev_sum = vcmd->prevGridSum();
          syncInfo->all_sum = vcmd->allGridSum();
          syncInfo->num_wg = vcmd->numWorkgroups();
        }
        // Update GPU address for grid sync info. Use the offset adjustment for the right
        // location
        WriteAqlArgAt(hidden_arguments, reinterpret_cast<uint64_t>(syncInfo), it.size_, it.offset_);
        break;
      }
      case amd::KernelParameterDescriptor::HiddenHeap:
        // Allocate hidden heap for HIP applications only
        if ((amd::IS_HIP) && (dev().HeapBuffer() == nullptr)) {
          const_cast<Device&>(dev()).HiddenHeapAlloc(*this);
        }
        if (dev().HeapBuffer() != nullptr) {
          // Initialize hidden heap buffer
          if (!isGraphCapture) {
            const_cast<Device&>(dev()).HiddenHeapInit(*this);
            if (!heap_init_fence_emitted_) {
              addSystemScope();
              heap_init_fence_emitted_ = true;
            }
          }
          // Add heap pointer to the code
          size_t heap_ptr = static_cast<size_t>(dev().HeapBuffer()->virtualAddress());
          WriteAqlArgAt(hidden_arguments, heap_ptr, it.size_, it.offset_);
        }
        break;
      case amd::KernelParameterDescriptor::HiddenBlockCountX:
        WriteAqlArgAt(hidden_arguments, global[0] / local[0], it.size_, it.offset_);
        break;
      case amd::KernelParameterDescriptor::HiddenBlockCountY:
        WriteAqlArgAt(hidden_arguments, global[1] / local[1], it.size_, it.offset_);
        break;
      case amd::KernelParameterDescriptor::HiddenBlockCountZ:
        WriteAqlArgAt(hidden_arguments, global[2] / local[2], it.size_, it.offset_);
        break;
      case amd::KernelParameterDescriptor::HiddenGroupSizeX:
        WriteAqlArgAt(hidden_arguments, local[0], it.size_, it.offset_);
        break;
      case amd::KernelParameterDescriptor::HiddenGroupSizeY:
        WriteAqlArgAt(hidden_arguments, local[1], it.size_, it.offset_);
        break;
      case amd::KernelParameterDescriptor::HiddenGroupSizeZ:
        WriteAqlArgAt(hidden_arguments, local[2], it.size_, it.offset_);
        break;
      case amd::KernelParameterDescriptor::HiddenRemainderX:
        WriteAqlArgAt(hidden_arguments, static_cast<uint16_t>(global[0] % local[0]), it.size_,
                      it.offset_);
        break;
      case amd::KernelParameterDescriptor::HiddenRemainderY:
        if (sizes.dimensions() >= 2) {
          WriteAqlArgAt(hidden_arguments, static_cast<uint16_t>(global[1] % local[1]), it.size_,
                        it.offset_);
        }
        break;
      case amd::KernelParameterDescriptor::HiddenRemainderZ:
        if (sizes.dimensions() >= 3) {
          WriteAqlArgAt(hidden_arguments, static_cast<uint16_t>(global[2] % local[2]), it.size_,
                        it.offset_);
        }
        break;
      case amd::KernelParameterDescriptor::HiddenGridDims:
        WriteAqlArgAt(hidden_arguments, static_cast<uint16_t>(sizes.dimensions()), it.size_,
                      it.offset_);
        break;
      case amd::KernelParameterDescriptor::HiddenPrivateBase:
        WriteAqlArgAt(hidden_arguments,
                      reinterpret_cast<amd_queue_t*>(gpu_queue_)->private_segment_aperture_base_hi,
                      it.size_, it.offset_);
        break;
      case amd::KernelParameterDescriptor::HiddenSharedBase:
        WriteAqlArgAt(hidden_arguments,
                      reinterpret_cast<amd_queue_t*>(gpu_queue_)->group_segment_aperture_base_hi,
                      it.size_, it.offset_);
        break;
      case amd::KernelParameterDescriptor::HiddenQueuePtr:
        WriteAqlArgAt(hidden_arguments, gpu_queue_, it.size_, it.offset_);
        break;
      case amd::KernelParameterDescriptor::HiddenDynamicLdsSize:
        WriteAqlArgAt(hidden_arguments, sharedMemBytes, it.size_, it.offset_);
        break;
    }
  }
  address argBuffer = hidden_arguments;
  size_t argSize = std::min(gpuKernel.KernargSegmentByteSize(), signature.paramsSize());

  // Find all parameters for the current kernel
  if (!kernel.parameters().deviceKernelArgs() || gpuKernel.isInternalKernel()) {
    // Allocate buffer to hold kernel arguments
    if (isGraphCapture) {
      argBuffer = command_->getGraphKernArg(gpuKernel.KernargSegmentByteSize(),
                                            gpuKernel.KernargSegmentAlignment(), dev().index());
      // A kernel without arguments has a zero-size segment and legitimately gets no buffer
      if (argBuffer == nullptr && gpuKernel.KernargSegmentByteSize() != 0) {
        LogError("Couldn't allocate graph kernel arguments!");
        return false;
      }
      command_->SetKernelName(gpuKernel.getDemangledName());
    } else {
      argBuffer = reinterpret_cast<address>(
          allocKernArg(gpuKernel.KernargSegmentByteSize(), gpuKernel.KernargSegmentAlignment()));
    }

    amd::nontemporalMemcpy(argBuffer, parameters, argSize);
    // When the queue ring buffer is in device memory, kernarg NT stores and
    // the dispatch packet all travel to the same PCIe endpoint.  PCIe posted
    // write ordering guarantees the kernargs arrive before the dispatch
    // header, so no HDP flush or readback workaround is needed — the sfence
    // before packet_store_release is sufficient.
    if (roc_device_.info().largeBar_ && !isGraphCapture && !device_mem_ring_buf_) {
      // Settings choose the readback mode only when ROCr reports that host stores to device
      // memory need a flush (PcieStoresNeedFlush()); over coherent xGMI they don't
      const auto kernArgImpl = dev().settings().kernel_arg_impl_;
      if (kernArgImpl == KernelArgImpl::DeviceKernelArgsReadback && argSize != 0) {
#if defined(ATI_ARCH_X86)
        _mm_sfence();
#else
        __atomic_thread_fence(__ATOMIC_SEQ_CST);
#endif
        *(argBuffer + argSize - 1) = *(parameters + argSize - 1);
#if defined(ATI_ARCH_X86)
        _mm_mfence();
#else
        __atomic_thread_fence(__ATOMIC_SEQ_CST);
#endif
        [[maybe_unused]] auto kSentinel =
            *reinterpret_cast<volatile unsigned char*>(argBuffer + argSize - 1);
      }
    }
  }
  // Check for group memory overflow
  //! @todo Check should be in HSA - here we should have at most an assert
  assert(dev().info().localMemSizePerCU_ > 0);
  if (ldsUsage > dev().info().localMemSizePerCU_) {
    LogError("No local memory available\n");
    return false;
  }

      // Initialize the dispatch Packet
    static_assert(sizeof(hsa_kernel_dispatch_packet_t)
                  == sizeof(hsa_amd_ext_kernel_dispatch_packet_t));

    alignas(64) union {
      hsa_kernel_dispatch_packet_t kernelDispatch;
      hsa_amd_ext_kernel_dispatch_packet_t extKernelDispatch;
    } dispatchPacketUnion;

    auto& dispatchPacket = dispatchPacketUnion.kernelDispatch;
    memset(&dispatchPacket, 0, sizeof(dispatchPacket));

    uint32_t newGlobalSize[3] = {global[0], global[1], global[2]};

    dispatchPacket.header = kInvalidAql;
    dispatchPacket.kernel_object = gpuKernel.KernelCodeHandle();

    // dispatchPacket.header = aqlHeader_;
    // dispatchPacket.setup |= sizes.dimensions() << HSA_KERNEL_DISPATCH_PACKET_SETUP_DIMENSIONS;

    const bool clusters =
        (sizes.dimensions() > 0 && sizes.cluster()[0] > 1) ||
        (sizes.dimensions() > 1 && sizes.cluster()[1] > 1) ||
        (sizes.dimensions() > 2 && sizes.cluster()[2] > 1);
    bool extDispatchPacket = clusters || dev().settings().ext_dispatch_packet_;

    // Round up both divisions to support OpenCL 2.0 non-uniform workgroups where
    // newGlobalSize may not be a multiple of local or cluster size.
    const uint32_t clusterCountX = sizes.dimensions() > 0
        ? amd::divRoundUp(amd::divRoundUp(newGlobalSize[0], (uint32_t)local[0]), (uint32_t)sizes.cluster()[0]) : 1;
    const uint32_t clusterCountY = sizes.dimensions() > 1
        ? amd::divRoundUp(amd::divRoundUp(newGlobalSize[1], (uint32_t)local[1]), (uint32_t)sizes.cluster()[1]) : 1;
    const uint32_t clusterCountZ = sizes.dimensions() > 2
        ? amd::divRoundUp(amd::divRoundUp(newGlobalSize[2], (uint32_t)local[2]), (uint32_t)sizes.cluster()[2]) : 1;

    // The extended packet counts clusters in 16 bits along Y and Z, so a larger grid would wrap
    // (65536 work-groups become 0, an empty dispatch). The kernel dispatch packet counts work-items
    // in 32 bits and takes such a grid; only clusters need the extended packet.
    if (extDispatchPacket && ((clusterCountY > UINT16_MAX) || (clusterCountZ > UINT16_MAX))) {
      if (clusters) {
        LogPrintfError("Cluster count [%u, %u, %u] exceeds the extended dispatch packet for: %s",
                       clusterCountX, clusterCountY, clusterCountZ,
                       gpuKernel.getDemangledName().c_str());
        return false;
      }
      extDispatchPacket = false;
    }

    if (extDispatchPacket) {
      auto& dispatchPacketExt = dispatchPacketUnion.extKernelDispatch;

      dispatchPacketExt.cluster_size_x = sizes.dimensions() > 0 ? sizes.cluster()[0] : 1;
      dispatchPacketExt.cluster_size_y = sizes.dimensions() > 1 ? sizes.cluster()[1] : 1;
      dispatchPacketExt.cluster_size_z = sizes.dimensions() > 2 ? sizes.cluster()[2] : 1;

      dispatchPacketExt.cluster_count_x = clusterCountX;
      dispatchPacketExt.cluster_count_y = static_cast<uint16_t>(clusterCountY);
      dispatchPacketExt.cluster_count_z = static_cast<uint16_t>(clusterCountZ);

    } else {
      dispatchPacket.grid_size_x = sizes.dimensions() > 0 ? newGlobalSize[0] : 1;
      dispatchPacket.grid_size_y = sizes.dimensions() > 1 ? newGlobalSize[1] : 1;
      dispatchPacket.grid_size_z = sizes.dimensions() > 2 ? newGlobalSize[2] : 1;
    }

    // perf_hint exists only in the extended packet; in the kernel dispatch packet the same byte is
    // the top of grid_size_z
    if (extDispatchPacket && dev().settings().groupMemCarveout_) {
      const int requestedPercent = devKernel->workGroupInfo()->groupMemCarveout_;
      // -1 falls back to the device setting, which may also be -1 (no preference).
      int percent = requestedPercent >= 0 ? requestedPercent : dev().GetGroupMemCarveout();

      if (!devKernel->workGroupInfo()->hasFuncPreferredShmemCarveout_) {
        // hipFuncSetCacheConfig() has priority (regardless of being called before of after this
        // function), so only use the coarse carveout if the former was not called
        switch (devKernel->workGroupInfo()->coarseMemCarveout_) {
        case 0:
          // hipFuncCachePreferNone; the coarse setting is "off"
          break;
        case 1: // hipFuncCachePreferShared
          percent = 100;
          break;
        case 2: // hipFuncCachePreferL1
          percent = 0;
          break;
        case 3: // hipFuncCachePreferEqual
          percent = 50;
          break;
        default:
          assert(false && "Unexpected hipFuncCache_t value");
          percent = 0;
        }
      }

      auto& dispatchPacketExt = dispatchPacketUnion.extKernelDispatch;
      if (dev().isa().versionMajor() == 12 && dev().isa().versionMinor() == 5) {
        dispatchPacketExt.perf_hint.group_mem_carveout = 127;
      } else {
        dispatchPacketExt.perf_hint.group_mem_carveout = amd::encodeGroupMemCarveout(percent);
      }
    }

    dispatchPacket.workgroup_size_x = sizes.dimensions() > 0 ? local[0] : 1;
    dispatchPacket.workgroup_size_y = sizes.dimensions() > 1 ? local[1] : 1;
    dispatchPacket.workgroup_size_z = sizes.dimensions() > 2 ? local[2] : 1;

    dispatchPacket.kernarg_address = argBuffer;
    dispatchPacket.group_segment_size = ldsUsage + sharedMemBytes;
    dispatchPacket.private_segment_size = devKernel->workGroupInfo()->privateMemSize_;

    if ((devKernel->workGroupInfo()->usedStackSize_ & 0x1) == 0x1) {
      dispatchPacket.private_segment_size =
          std::max<uint64_t>(dev().StackSize(), dispatchPacket.private_segment_size);
      const size_t maxStackSize = dev().MaxStackSize();
      // we return an explicit error when we exceed the max stack size limit
      if (dispatchPacket.private_segment_size > maxStackSize) {
        LogPrintfError("Scratch size (%u) exceeds max allowed (%zu) for kernel : %s",
                       dispatchPacket.private_segment_size, maxStackSize,
                       gpuKernel.getDemangledName().c_str());
        return false;
      }
    }

    // aqlHeader_ has the queue's default packet type; this launch may take the other one
    constexpr uint16_t kTypeMask = ((1U << HSA_PACKET_HEADER_WIDTH_TYPE) - 1U)
                                   << HSA_PACKET_HEADER_TYPE;
    auto aqlHeaderWithOrder = static_cast<uint16_t>(
        (aqlHeader_ & ~kTypeMask) |
        ((extDispatchPacket ? HSA_PACKET_TYPE_VENDOR_SPECIFIC : HSA_PACKET_TYPE_KERNEL_DISPATCH)
         << HSA_PACKET_HEADER_TYPE));

  if (vcmd != nullptr) {
    if (vcmd->getAnyOrderLaunchFlag()) {
      constexpr uint32_t kAqlHeaderMask = ~(1 << HSA_PACKET_HEADER_BARRIER);
      aqlHeaderWithOrder &= kAqlHeaderMask;
    }
    if (vcmd->getCommandEntryScope() == amd::Device::kCacheStateSystem) {
      SetStateFlag(kAddSystemScope);
    }
  }

  const hsa_amd_packet_type8_t amd_format = SelectExtDispatchAmdFormat(extDispatchPacket, vcmd);

  // Copy scheduler's AQL packet for possible relaunch from the scheduler itself
    if (aql_packet != nullptr) {
      *aql_packet = dispatchPacket;
      if (extDispatchPacket) {
        aql_packet->header = (HSA_PACKET_TYPE_VENDOR_SPECIFIC << HSA_PACKET_HEADER_TYPE) |
                              (1 << HSA_PACKET_HEADER_BARRIER) |
                              (HSA_FENCE_SCOPE_SYSTEM << HSA_PACKET_HEADER_ACQUIRE_FENCE_SCOPE) |
                              (HSA_FENCE_SCOPE_SYSTEM << HSA_PACKET_HEADER_RELEASE_FENCE_SCOPE);
        // For an ext-dispatch vendor packet byte+2 is amd_format, not setup; set
        // amd_format and shift setup (dimensions) into byte+3.
        aql_packet->setup = static_cast<uint16_t>(amd_format
                              | ((sizes.dimensions()
                                  << HSA_KERNEL_DISPATCH_PACKET_SETUP_DIMENSIONS) << 8));
      } else {
        aql_packet->header = (HSA_PACKET_TYPE_KERNEL_DISPATCH << HSA_PACKET_HEADER_TYPE) |
                              (1 << HSA_PACKET_HEADER_BARRIER) |
                              (HSA_FENCE_SCOPE_SYSTEM << HSA_PACKET_HEADER_ACQUIRE_FENCE_SCOPE) |
                              (HSA_FENCE_SCOPE_SYSTEM << HSA_PACKET_HEADER_RELEASE_FENCE_SCOPE);
        aql_packet->setup = static_cast<uint16_t>(sizes.dimensions()
                              << HSA_KERNEL_DISPATCH_PACKET_SETUP_DIMENSIONS);
      }
    }


    uint16_t rest = 0;
    if (extDispatchPacket) {
      // When launching an AQL packet, the 32 bits has to be written atomically for CP to track,
      // on normal dispatch packet, first 32 bits are header & setup. In ext dispatch packet,
      // the first 32 bits are header, amd_format, setup. Update the "rest" of the 32 bits, so we
      // can commit it atomically in packet_store_release.
      rest = (amd_format | ((sizes.dimensions() << HSA_KERNEL_DISPATCH_PACKET_SETUP_DIMENSIONS) << 8));
    } else {
      rest = (sizes.dimensions() << HSA_KERNEL_DISPATCH_PACKET_SETUP_DIMENSIONS);
    }

    metadata_preloader_.PrepareDispatch(
        gpuKernel.MetadataKernelDescriptor(), gpuKernel.MetadataPreloadLength(),
        gpuKernel.MetadataPreloadOffset(), hidden_arguments, argSize);

    bool dispatched = extDispatchPacket
        ? dispatchAqlPacket(&dispatchPacketUnion.extKernelDispatch, aqlHeaderWithOrder, rest,
                            GPU_FLUSH_ON_EXECUTION, attach_signal)
        : dispatchAqlPacket(&dispatchPacket, aqlHeaderWithOrder, rest,
                            GPU_FLUSH_ON_EXECUTION, attach_signal);
    if (!dispatched) {
      return false;
    }

  // Output printf buffer
  if (!printfDbg()->output(*this, printfEnabled, gpuKernel.printfInfo())) {
    LogError("\nCould not print data from the printf buffer!");
    return false;
  }

  if (gpuKernel.dynamicParallelism()) {
    dispatchBarrierPacket(kBarrierPacketHeader, true);
    if (virtualQueue_ != nullptr) {
      static_cast<KernelBlitManager&>(blitMgr()).runScheduler(
          getVQVirtualAddress(), schedulerQueue_, schedulerThreads_, spVA);
    }
  }

  // Check if image buffer write back is required
  if (imageBufferWrtBack) {
    // Make sure the original kernel execution is done
    releaseGpuMemoryFence();
    for (const auto imageBuffer : wrtBackImageBuffer) {
      Memory* buffer = dev().getGpuMemory(imageBuffer->owner()->parent());
      amd::Image* image = imageBuffer->owner()->asImage();
      Image* devImage = static_cast<Image*>(dev().getGpuMemory(imageBuffer->owner()));
      Memory* cpyImage = dev().getGpuMemory(devImage->CopyImageBuffer());
      amd::Coord3D offs(0);
      // Copy memory from the the backing store image into original buffer
      (void)blitMgr().copyImageToBuffer(*cpyImage, *buffer, offs, offs, image->getRegion(), true,
                                        image->getRowPitch(), image->getSlicePitch());
    }
  }
  return true;
}

/**
 * @brief Api to dispatch a kernel for execution. The implementation
 * parses the input object, an instance of virtual command to obtain
 * the parameters of global size, work group size, offsets of work
 * items, enable/disable profiling, etc.
 *
 * It also parses the kernel arguments buffer to inject into Hsa Runtime
 * the list of kernel parameters.
 */
// ================================================================================================
void VirtualGPU::submitKernel(amd::NDRangeKernelCommand& vcmd) {
  if (vcmd.cooperativeGroups()) {
    {
      // Hold execution() across reacquire + fence: ReleaseHwQueue() nulls gpu_queue_ under the
      // same mutex, so an unlocked window could leave it null before dispatchBarrierPacket() derefs.
      std::scoped_lock lock(execution());

      // Dynamic queues may have reclaimed an idle stream's HW queue; reacquire before the fence.
      AcquireHwQueueIfNeeded();
      if (gpu_queue_ == nullptr) {
        vcmd.setStatus(CL_INVALID_OPERATION);
        return;
      }
      // Wait for the execution on the current queue, since the coop groups will use the device queue
      releaseGpuMemoryFence(kSkipCpuWait);
    }

    // Get device queue for exclusive GPU access
    VirtualGPU* queue = dev().coopQueue();
    if (!queue) {
      LogError("Runtime failed to acquire a cooperative queue!");
      vcmd.setStatus(CL_INVALID_OPERATION);
      return;
    }

    // Lock the queue, using the blit manager lock
    std::scoped_lock k(*(queue->blitMgr().lockXfer()));

    queue->profilingBegin(vcmd);

    // Add a dependency into the device queue on the current queue
    queue->Barriers().AddExternalSignal(Barriers().GetLastSignal());

    if (dev().settings().gwsInitSupported_ == true) {
      uint32_t workgroups = vcmd.numWorkgroups();
      static_cast<KernelBlitManager&>(queue->blitMgr()).RunGwsInit(workgroups - 1);
    }

    // Sync AQL packets
    queue->setAqlHeader(dispatchPacketHeader_);

    // Submit kernel to HW
    if (!queue->submitKernelInternal(vcmd.sizes(), vcmd.kernel(), vcmd.parameters(),
                                     static_cast<void*>(as_cl(&vcmd.event())),
                                     vcmd.sharedMemBytes(), &vcmd)) {
      LogError("AQL dispatch failed!");
      vcmd.setStatus(CL_INVALID_OPERATION);
    }
    // Wait for the execution on the device queue. Keep the current queue in-order
    queue->releaseGpuMemoryFence(kSkipCpuWait);

    // Add a dependency into the current queue on the coop queue
    Barriers().AddExternalSignal(queue->Barriers().GetLastSignal());
    SetStateFlag(kHasPendingDispatch);
    SetStateFlag(kRetainExternalSignals);

    queue->profilingEnd();
  } else {
    // Make sure VirtualGPU has an exclusive access to the resources
    std::scoped_lock lock(execution());

    profilingBegin(vcmd);

    if (vcmd.dynDataPrefetchConfig().isEnabled()) {
      metadata_preloader_.SetDynDataPrefetchRegions(vcmd.dynDataPrefetchConfig());
    }

    // Submit kernel to HW
    if (!submitKernelInternal(vcmd.sizes(), vcmd.kernel(), vcmd.parameters(),
                              static_cast<void*>(as_cl(&vcmd.event())), vcmd.sharedMemBytes(),
                              &vcmd)) {
      LogError("AQL dispatch failed!");
      vcmd.setStatus(CL_INVALID_OPERATION);
    }

    metadata_preloader_.ClearDynDataPrefetchConfig();

    profilingEnd();
  }
}

// ================================================================================================
void VirtualGPU::submitNativeFn(amd::NativeFnCommand& cmd) {}

// ================================================================================================
void VirtualGPU::submitMarker(amd::Marker& vcmd) {
  // Make sure VirtualGPU has an exclusive access to the resources
  std::scoped_lock lock(execution());
  if (vcmd.CpuWaitRequested()) {
    if (IS_WINDOWS) SetStateFlag(kForceIrq);
    AcquireHwQueueIfNeeded();
    // Make sure the last signal covers all submitted work, but don't wait for it here. The wait
    // would hold the execution() lock and block all other threads, which submit to this queue.
    // The caller waits for the attached signal and completes the batch in CompleteCpuWait().
    releaseGpuMemoryFence(kSkipCpuWait);
    AttachHwEvent(&vcmd, Barriers().GetLastSignal());
    SetCoalesceWindow(0, nullptr);
  } else {
    profilingBegin(vcmd);
    const Settings& settings = dev().settings();
    hsa_signal_t ipc_s{0};
    if (vcmd.ipcCompletionSignal() != nullptr) {
      ipc_s.handle = static_cast<uint64_t>(
          reinterpret_cast<uintptr_t>(vcmd.ipcCompletionSignal()->getHandle()));
    }

    if (vcmd.ipcDepSignal() != nullptr) {
      hsa_signal_t s;
      s.handle = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(
          vcmd.ipcDepSignal()->getHandle()));
      WaitCompleteSignal(s);
    } else if (timestamp_ != nullptr || vcmd.profilingInfo().signal_required_ ||
               ipc_s.handle != 0) {
      // Skip a redundant barrier when this marker records the same client event as
      // the previous barrier with no intervening work. IPC records always dispatch.
      if (ipc_s.handle == 0 && ShouldCoalesceMarker(vcmd)) {
        // Reuse the prior barrier's completion signal so hipEventQuery/Synchronize
        // observe correct readiness even though no new barrier was dispatched.
        AttachHwEvent(command_, last_barrier_hw_event_);
        profilingEnd();
        ClearStateFlag(kForceIrq);
        return;
      }
      // IPC event record: the IPC barrier must resolve pending SDMA/blit
      // dependency signals so that ipc_s fires only after all prior work
      // (including cross-engine copies) has completed. (ROCM-30067)
      if (ipc_s.handle != 0) {
        if (settings.barrier_value_packet_) {
          dispatchBarrierValuePacket(kBarrierVendorPacketNopScopeHeader, true, hsa_signal_t{0}, 0,
                                     0, HSA_SIGNAL_CONDITION_EQ, true, ipc_s);
        } else {
          dispatchBarrierPacket(kNopPacketHeader, false, ipc_s);
        }
      }

      int32_t releaseFlags = vcmd.getCommandEntryScope();
      if (releaseFlags == Device::CacheState::kCacheStateIgnore) {
        // A barrier-value packet carries one dependency; a Barrier-AND carries five, so
        // multi-event waits stay on Barrier-AND to remain a single packet.
        if (settings.barrier_value_packet_ &&
            (vcmd.profilingInfo().signal_required_ || vcmd.eventWaitList().size() <= 1)) {
          dispatchBarrierValuePacket(kBarrierVendorPacketNopScopeHeader, true);
        } else {
          dispatchBarrierPacket(kNopPacketHeader, false);
        }
      } else {
        // Submit a barrier with a cache flushes.
        if (IS_WINDOWS) SetStateFlag(kForceIrq);
        if (settings.barrier_value_packet_ && vcmd.profilingInfo().signal_required_) {
          dispatchBarrierValuePacket(kBarrierVendorPacketHeader, true);
        } else {
          dispatchBarrierPacket(kBarrierPacketHeader, false);
        }
        ClearStateFlag(kHasPendingDispatch);
      }
    }
    // A record sets the window to its own event and barrier signal; a wait/other
    // marker has a zero coalesceEvent() and so clears it, which a wait relies on.
    uint64_t ev = vcmd.coalesceEvent();
    SetCoalesceWindow(ev, ev != 0 ? command_->HwEvent() : nullptr);
    profilingEnd();
  }
  ClearStateFlag(kForceIrq);
}

// ================================================================================================
void VirtualGPU::CompleteCpuWait(amd::Command& cmd) {
  auto* signal = reinterpret_cast<ProfilingSignal*>(cmd.HwEvent());
  assert((signal != nullptr) && "Marker with CPU wait must have a HW event!");

  // ReleaseHwQueue() skips this queue until the batch is complete. Counted here rather than in
  // submitMarker(): without AMD_DIRECT_DISPATCH only submitMarker() runs
  cpu_waits_in_progress_.fetch_add(1, std::memory_order_relaxed);
  MAKE_SCOPE_GUARD(cpu_wait_mark,
                   [this]() { cpu_waits_in_progress_.fetch_sub(1, std::memory_order_relaxed); });

  // Wait without the execution() lock. The marker holds a reference to the signal,
  // so the tracker can't reuse it in the meantime
  const uint64_t completion = signal->use_completion_.load(std::memory_order_acquire);
  WaitForSignal(signal->signal_, ActiveWait(), /*yield=*/false, signal->in_device_memory_);

  // The wait returns early, with the signal not completed normally, if the device is in an error
  // state (HIP_SKIP_ABORT_ON_GPU_ERROR). The signal timing and the queue states can't be used then,
  // since the GPU may still run. The batch is completed anyway, as before, because otherwise the
  // threads waiting for its commands would hang. The state is checked directly: a signal in device
  // memory costs a PCIe read.
  if (!(HIP_SKIP_ABORT_ON_GPU_ERROR && amd::Device::IsGPUInError())) {
    // Lets the tracker leave this use out of later waits without reading the signal
    signal->MarkUseComplete(completion);
    std::scoped_lock lock(execution());
    Barriers().ProcessSignalTiming(signal);
    // Kernel arguments and memory dependencies can be released only if the wait covered all
    // submitted work, otherwise newer submissions may still use them
    if ((Barriers().GetLastSignal() == signal) && !IsPendingDispatch()) {
      ResetQueueStates();
    }
  }
  // Complete the batch without the lock: it belongs to the marker only, and the user callbacks
  // it runs must not block the other threads submitting to this queue. It uses no VirtualGPU or
  // tracker state, and the commands' Timestamps serialize with the tracker the same way as in
  // HsaAmdSignalHandler
  updateCommandsState(cmd.GetBatchHead());
}

// ================================================================================================
ProfilingSignal* VirtualGPU::dispatchSplitEndMarker() {
  alignas(64) hsa_amd_barrier_value_packet_t wait_value_packet{};
  alignas(64) hsa_barrier_and_packet_t wait_and_packet{};
  wait_value_packet.header.header = kInvalidAql;
  wait_and_packet.header = kInvalidAql;
  const bool waits_on_barrier_and = PlaceBarrierWaits(wait_value_packet, wait_and_packet);
  uint16_t wait_header = waits_on_barrier_and
                             ? BarrierAndHeader(kBarrierVendorPacketNopScopeHeader)
                             : kBarrierVendorPacketNopScopeHeader;
  alignas(64) hsa_barrier_and_packet_t nop_packet{};
  nop_packet.header = kInvalidAql;
  // Keeps its barrier bit: the interrupt signal must not complete before the waits resolve
  const uint16_t nop_header = kNopPacketHeader;

  AqlSlotReservation reservation = ReserveAqlSlots(2);
  const uint64_t wait_index = reservation.start_slot;
  const uint64_t nop_index = wait_index + 1;
  OptimizeStreamOrderingBarrier(wait_header, reservation);
  RecordAqlPacketHeader(reservation, 0, wait_header);
  RecordAqlPacketHeader(reservation, 1, nop_header);
  CompleteAqlSubmission(reservation);
  setFenceDirty(true);

  Barriers().ActiveSignal(kInitSignalValueOne, nullptr, true, wait_index,
                          (wait_header & kBarrierBit) != 0);
  ProfilingSignal* waits_resolved = Barriers().GetLastSignal();
  const hsa_signal_t wait_completion = waits_resolved->PacketHandle(false);
  Barriers().ActiveSignal(kInitSignalValueOne, timestamp_, true, nop_index, true);
  ProfilingSignal* nop_signal = Barriers().GetLastSignal();
  nop_packet.completion_signal = nop_signal->PacketHandle(BarrierTimestamps());
  TrackQueueProgress(nop_packet.completion_signal, nop_index);

  const uint32_t queue_mask = gpu_queue_->size - 1;
  metadata_preloader_.SetCompletionEventId(waits_resolved->event_id_);
  if (waits_on_barrier_and) {
    wait_and_packet.completion_signal = wait_completion;
    auto* wait_slot = &reinterpret_cast<hsa_barrier_and_packet_t*>(
        gpu_queue_->base_address)[wait_index & queue_mask];
    writePacketToRingBuffer(wait_slot, &wait_and_packet, wait_header, uint16_t{0}, queue_mask,
                            wait_index, reservation);
  } else {
    wait_value_packet.completion_signal = wait_completion;
    auto* wait_slot = &reinterpret_cast<hsa_amd_barrier_value_packet_t*>(
        gpu_queue_->base_address)[wait_index & queue_mask];
    writePacketToRingBuffer(wait_slot, &wait_value_packet, wait_header,
                            uint16_t{HSA_AMD_PACKET_TYPE_BARRIER_VALUE}, queue_mask, wait_index,
                            reservation);
  }
  metadata_preloader_.SetCompletionEventId(nop_signal->event_id_);
  auto* nop_slot =
      &reinterpret_cast<hsa_barrier_and_packet_t*>(gpu_queue_->base_address)[nop_index & queue_mask];
  writePacketToRingBuffer(nop_slot, &nop_packet, nop_header, uint16_t{0}, queue_mask, nop_index,
                          reservation);
  ringQueueDoorbell(nop_index);

  if (IsLogEnabled(amd::LOG_DETAIL_DEBUG, amd::LOG_AQL)) {
    if (waits_on_barrier_and) {
      logAqlBarrierPacket(roc_device_, gpu_queue_, wait_header, &wait_and_packet, wait_index,
                          priority_);
    } else {
      logAqlBarrierValuePacket(roc_device_, gpu_queue_, wait_header, &wait_value_packet,
                               wait_index, priority_);
    }
    logAqlBarrierPacket(roc_device_, gpu_queue_, nop_header, &nop_packet, nop_index, priority_);
  }
  return waits_resolved;
}

// ================================================================================================
void VirtualGPU::submitAccumulate(amd::AccumulateCommand& vcmd) {
  // Make sure VirtualGPU has an exclusive access to the resources
  std::scoped_lock lock(execution());
  profilingBegin(vcmd);

  // The end marker of a graph launch
  graph_replay_ = true;

  const Settings& settings = dev().settings();
  // DEBUG_CLR_GRAPH_FAST_LAUNCH: the end marker of a graph launch carries the batch, so its
  // completion signal is an interrupt signal, and the next launch's side queues wait on it. The
  // waits are resolved on a first packet instead, whose tracker signal has no interrupt and is the
  // command's HW event for the waiters on other queues; the interrupt signal goes on a nop barrier
  // after it, which no GPU waiter reads
  // Only a launch with segments on other queues has such waiters; a single-stream launch keeps
  // the single packet
  const bool split_end_marker =
      DEBUG_CLR_GRAPH_FAST_LAUNCH && vcmd.multiStream() && settings.split_end_marker_ &&
      dev().ActiveWait() && (timestamp_ != nullptr) &&
      ((vcmd.Callback() != nullptr) || (vcmd.GetBatchHead() != nullptr)) &&
      !vcmd.CpuWaitRequested();
  if (split_end_marker) {
    AttachHwEvent(&vcmd, dispatchSplitEndMarker());
  } else if (settings.barrier_value_packet_) {
    dispatchBarrierValuePacket(kBarrierVendorPacketNopScopeHeader, true);
  } else {
    dispatchBarrierPacket(kNopPacketHeader, false);
  }
  graph_replay_ = false;

  profilingEnd();
}

// ================================================================================================
void VirtualGPU::submitExternalSemaphoreCmd(amd::ExternalSemaphoreCmd& cmd) {
  // Serialize queue access like the other submit* paths.
  std::scoped_lock lock(execution());

  // Unwrap the CLR-visible handle; null guard for holder/queue.
  const auto* holder =
      static_cast<const hsa_amd_external_semaphore_t*>(cmd.sem_ptr());
  if (holder == nullptr || gpu_queue_ == nullptr) {
    cmd.setStatus(CL_INVALID_OPERATION);
    return;
  }

  // A failed HSA call is logged but does not fail the command: some KMDs reject
  // GPU-side waits even when signal works, and higher-level sync gates the data
  // dependency. The barriers reproduce the needed cross-engine ordering.
  if (cmd.semaphoreCmd() == amd::ExternalSemaphoreCmd::COMMAND_SIGNAL_EXTSEMAPHORE) {
    // Leading barrier: drain prior work (incl. async SDMA via dep_signal[])
    // before the signal so external observers see it last.
    dispatchBarrierPacket(kBarrierPacketHeader);

    hsa_status_t s =
        hsa_amd_queue_signal_external_semaphore(gpu_queue_, *holder, cmd.fence());
    if (s != HSA_STATUS_SUCCESS) {
      LogError("Failed to signal external semaphore");
    }
  } else {
    hsa_status_t s =
        hsa_amd_queue_wait_external_semaphore(gpu_queue_, *holder, cmd.fence());
    if (s != HSA_STATUS_SUCCESS) {
      LogError("Failed to wait on external semaphore");
    } else {
      // Trailing acquire barrier (successful wait only): orders later
      // cross-engine deps after the wait and makes producer writes visible.
      dispatchBarrierPacket(kBarrierPacketAcquireHeader);
    }
  }
}

// ================================================================================================
void VirtualGPU::submitAcquireExtObjects(amd::AcquireExtObjectsCommand& vcmd) {
  // Make sure VirtualGPU has an exclusive access to the resources
  std::scoped_lock lock(execution());

  profilingBegin(vcmd);
  addSystemScope();

  for (auto& mem : vcmd.getMemList()) {
    amd::InteropObject* interop = mem->getInteropObj();
    if (!interop) continue;
    // Copy data from the original D3D resource to the shared intermediate resource
    // (no-op for GL and for resources that are already directly shared). A failure here
    // means the staged surface still holds stale or uninitialised pixels, so report it
    // rather than letting the kernel read them.
    if (!interop->copyOrigToShared()) {
      LogError("copyOrigToShared() failed; the shared surface was not updated");
      vcmd.setStatus(CL_INVALID_OPERATION);
    }
  }

  profilingEnd();
}

// ================================================================================================
void VirtualGPU::submitReleaseExtObjects(amd::ReleaseExtObjectsCommand& vcmd) {
  // Make sure VirtualGPU has an exclusive access to the resources
  std::scoped_lock lock(execution());
  profilingBegin(vcmd);
  bool fenced = false;
  for (auto& mem : vcmd.getMemList()) {
    amd::InteropObject* interop = mem->getInteropObj();
    if (!interop) continue;
    if (!fenced) {
      // wait for the GPU to finish any operations before copying back to
      // the original resource. Once is enough.
      releaseGpuMemoryFence();
      fenced = true;
    }
    // Copy data from the shared intermediate resource back to the original D3D resource
    interop->copySharedToOrig();
  }

  profilingEnd();
}

// ================================================================================================
void VirtualGPU::flush(amd::Command* list, bool wait) {
  // If barrier is requested, then wait for everything, otherwise
  // a per disaptch wait will occur later in updateCommandsState()
  releaseGpuMemoryFence();
  updateCommandsState(list);
}

// ================================================================================================
void VirtualGPU::addPinnedMem(amd::Memory* mem) {
  // Optimize pinning path for Linux only(KFD has special tracking for pinned memory) or OpenCL,
  // since OpenCL always waits for completion on CPU
  if ((command_ != nullptr) && (IS_LINUX || !amd::IS_HIP)) {
    command_->AddPinnedMemory(mem);
  } else {
    //! @note: ROCr backend doesn't have per resource busy tracking, hence runtime has to wait
    //!        unconditionally, before it can release pinned memory
    releaseGpuMemoryFence();
    mem->release();
  }
}

// ================================================================================================
void VirtualGPU::enableSyncBlit() const { blitMgr_->enableSynchronization(); }

// ================================================================================================
void VirtualGPU::submitPerfCounter(amd::PerfCounterCommand& vcmd) {
  // Make sure VirtualGPU has an exclusive access to the resources
  std::scoped_lock lock(execution());

  const amd::PerfCounterCommand::PerfCounterList counters = vcmd.getCounters();

  if (vcmd.getState() == amd::PerfCounterCommand::Begin) {
    // Create a profile for the profiling AQL packet
    PerfCounterProfile* profileRef = new PerfCounterProfile(roc_device_);
    if (profileRef == nullptr || !profileRef->Create()) {
      LogError("Failed to create performance counter profile");
      vcmd.setStatus(CL_INVALID_OPERATION);
      return;
    }

    // Make sure all performance counter objects to use the same profile
    PerfCounter* counter = nullptr;
    for (uint i = 0; i < vcmd.getNumCounters(); ++i) {
      amd::PerfCounter* amdCounter = static_cast<amd::PerfCounter*>(counters[i]);
      counter = static_cast<PerfCounter*>(amdCounter->getDeviceCounter());

      if (nullptr == counter) {
        amd::PerfCounter::Properties prop = amdCounter->properties();
        PerfCounter* rocCounter = new PerfCounter(roc_device_, prop[CL_PERFCOUNTER_GPU_BLOCK_INDEX],
                                                  prop[CL_PERFCOUNTER_GPU_COUNTER_INDEX],
                                                  prop[CL_PERFCOUNTER_GPU_EVENT_INDEX]);

        if (nullptr == rocCounter || rocCounter->gfxVersion() == PerfCounter::ROC_UNSUPPORTED) {
          LogError("Failed to create the performance counter");
          vcmd.setStatus(CL_INVALID_OPERATION);
          delete rocCounter;
          return;
        }

        amdCounter->setDeviceCounter(rocCounter);
        counter = rocCounter;
      }

      counter->setProfile(profileRef);
    }

    if (!profileRef->initialize()) {
      LogError("Failed to initialize performance counter");
      vcmd.setStatus(CL_INVALID_OPERATION);
    } else if (profileRef->createStartPacket() == nullptr) {
      LogError("Failed to create AQL packet for start profiling");
      vcmd.setStatus(CL_INVALID_OPERATION);
    } else {
      dispatchCounterAqlPacket(profileRef->prePacket(), counter->gfxVersion(), false,
                               profileRef->api());
    }

    profileRef->release();
  } else if (vcmd.getState() == amd::PerfCounterCommand::End) {
    // Since all performance counters should use the same profile, use the 1st
    // one to get the profile object
    amd::PerfCounter* amdCounter = static_cast<amd::PerfCounter*>(counters[0]);
    PerfCounter* counter = static_cast<PerfCounter*>(amdCounter->getDeviceCounter());
    if (counter == nullptr) {
      LogError("Invalid Performance Counter");
      vcmd.setStatus(CL_INVALID_OPERATION);
      return;
    }
    PerfCounterProfile* profileRef = counter->profileRef();

    // create the AQL packet for stop profiling
    if (profileRef->createStopPacket() == nullptr) {
      LogError("Failed to create AQL packet for stop profiling");
      vcmd.setStatus(CL_INVALID_OPERATION);
    }
    dispatchCounterAqlPacket(profileRef->postPacket(), counter->gfxVersion(), true,
                             profileRef->api());
  } else {
    LogError("Unsupported performance counter state");
    vcmd.setStatus(CL_INVALID_OPERATION);
  }
}

// ================================================================================================
void *VirtualGPU::getOrCreateHostcallBuffer() {
  if (hostcallBuffer_ != nullptr) {
    return hostcallBuffer_;
  }

  // The number of packets required in each buffer is at least equal to the
  // maximum number of waves supported by the device.
  auto wavesPerCu =
      dev().info().maxThreadsPerCU_ / dev().info().wavefrontWidth_;
  auto numPackets = dev().info().maxComputeUnits_ * wavesPerCu;

  auto size = amd::getHostcallBufferSize(numPackets);
  auto align = amd::getHostcallBufferAlignment();

  hostcallBuffer_ = dev().hostAlloc(
      size, align, Device::MemorySegment::kAtomics, nullptr, false);
  if (!hostcallBuffer_) {
    ClPrint(amd::LOG_ERROR, amd::LOG_QUEUE, "Failed to create hostcall buffer");
    return nullptr;
  }
  hostcallBufferSize_ = size;

#ifdef USE_NEW_HOSTCALL_IMPL
  uint32_t occupiedWords = (numPackets + 31) / 32;
  size_t occupiedSize = occupiedWords * sizeof(uint32_t);
  amd::Buffer* occupiedBuf =
      new (dev().context()) amd::Buffer(dev().context(), CL_MEM_READ_WRITE, occupiedSize, nullptr);
  if (occupiedBuf == nullptr || !occupiedBuf->create()) {
    ClPrint(amd::LOG_ERROR, amd::LOG_QUEUE,
            "Failed to allocate occupied bitfield for hostcall buffer");
    if (occupiedBuf != nullptr) {
      occupiedBuf->release();
    }
    dev().hostFree(hostcallBuffer_, hostcallBufferSize_);
    hostcallBuffer_ = nullptr;
    hostcallBufferSize_ = 0;
    return nullptr;
  }

  device::Memory* occupiedMem = occupiedBuf->getDeviceMemory(dev());
  if (occupiedMem == nullptr || occupiedMem->virtualAddress() == 0) {
    ClPrint(amd::LOG_ERROR, amd::LOG_QUEUE,
            "Failed to get device memory for hostcall occupied bitfield");
    occupiedBuf->release();
    dev().hostFree(hostcallBuffer_, hostcallBufferSize_);
    hostcallBuffer_ = nullptr;
    hostcallBufferSize_ = 0;
    return nullptr;
  }

  uint32_t zero = 0;
  // xferMgr() is synchronous, so the fill completes before any kernel reads it.
  if (!dev().xferMgr().fillBuffer(*occupiedMem, &zero, sizeof(zero), amd::Coord3D(occupiedSize, 1, 1),
                                  amd::Coord3D(0, 0, 0), amd::Coord3D(occupiedSize, 1, 1), true)) {
    ClPrint(amd::LOG_ERROR, amd::LOG_QUEUE,
            "Failed to zero-initialize hostcall occupied bitfield");
    occupiedBuf->release();
    dev().hostFree(hostcallBuffer_, hostcallBufferSize_);
    hostcallBuffer_ = nullptr;
    hostcallBufferSize_ = 0;
    return nullptr;
  }

#endif  // USE_NEW_HOSTCALL_IMPL
  ClPrint(amd::LOG_INFO, amd::LOG_QUEUE,
          "Created hostcall buffer %p (numPackets == %d, size == %d, align == "
          "%d) for virtual "
          "queue %p\n",
          hostcallBuffer_, numPackets, size, align, this);

#ifdef USE_NEW_HOSTCALL_IMPL
  if (!amd::enableHostcalls(dev(), hostcallBuffer_, numPackets, occupiedBuf)) {
    ClPrint(amd::LOG_ERROR, amd::LOG_QUEUE,
            "Failed to register hostcall buffer %p with listener",
            hostcallBuffer_);
    occupiedBuf->release();
    dev().hostFree(hostcallBuffer_, hostcallBufferSize_);
    hostcallBuffer_ = nullptr;
    hostcallBufferSize_ = 0;
    return nullptr;
  }
#else  // !USE_NEW_HOSTCALL_IMPL
  if (!amd::enableHostcalls(dev(), hostcallBuffer_, numPackets)) {
    ClPrint(amd::LOG_ERROR, amd::LOG_QUEUE,
            "Failed to register hostcall buffer %p with listener",
            hostcallBuffer_);
    dev().hostFree(hostcallBuffer_, hostcallBufferSize_);
    hostcallBuffer_ = nullptr;
    hostcallBufferSize_ = 0;
    return nullptr;
  }
#endif  // USE_NEW_HOSTCALL_IMPL
  return hostcallBuffer_;
}

// ================================================================================================
static void convertDynDataPrefetchToHsa(const amd::DynDataPrefetchRegion* regions,
                                        uint8_t hints,
                                        amd_data_prefetch_t* hw,
                                        uint32_t numRegions) {
  for (uint32_t i = 0; i < numRegions && i < amd::kDynDataPrefetchMaxRegions; ++i) {
    const auto& r = regions[i];

    uintptr_t addr = reinterpret_cast<uintptr_t>(r.baseAddress);
    // addr_lo is VA[31:8] (256B aligned), addr_hi is VA[56:32]
    hw[i].addr_lo = static_cast<uint32_t>((addr >> 8) & 0xFFFFFFu);
    hw[i].addr_hi = static_cast<uint32_t>((addr >> 32) & 0x1FFFFFFu);
    // 256B is the hardware prefetch engine request unit
    hw[i].burst_size = static_cast<uint32_t>((r.burstSize / 256u) - 1u);
    hw[i].num_burst = r.numBursts - 1u;
    hw[i].stride = static_cast<uint32_t>(r.stride / 256u);
    hw[i].cooperative = 1;
    hw[i].temporal = hints & 0x3u;
    hw[i].scope = 2; // DEVICE
    hw[i].mode = 1; // ABSOLUTE_VA
  }
}

// ================================================================================================
// Fill the body (all fields except the 4 header dwords) of a kernel-dispatch
// metadata packet from |aql| and the staged descriptor/preload state, returning
// the header dword the caller must publish into header0..header3.  Pure field
// assembly with no ring-buffer transfer or fences — callers (SetPacket for the
// queue write, CaptureMetadata for graph capture) handle the destination.
uint32_t VirtualGPU::MetaDataPreloader::FillKernelDispatchMetadata(
    hsa_kernel_dispatch_packet_t* aql, uint16_t header,
    hsa_amd_metadata_kernel_dispatch_packet_t* m, bool target_is_zeroed) {
  assert(pending_descriptor_ != nullptr);
  {
    // Headers must remain HSA_PACKET_TYPE_INVALID until we publish valid metadata headers
    // at the end. Only clear fields that could otherwise contain stale required-zero data.
    // When staging, the stack-local is already zero-initialized so these are unnecessary.
    if (!target_is_zeroed) {
      std::memset(m->reserved0, 0, sizeof(m->reserved0));
      std::memset(&m->launch_descriptor, 0, sizeof(m->launch_descriptor));
    }

    if (dyn_data_prefetch_enabled_ && dyn_data_prefetch_num_regions_ > 0) {
      m->launch_descriptor.version = launch_descriptor_version_;
      convertDynDataPrefetchToHsa(
          dyn_data_prefetch_regions_,
          dyn_data_prefetch_hints_,
          m->launch_descriptor.prefetch,
          dyn_data_prefetch_num_regions_);
    }

    // Non-interrupt signals have event_id == 0
    m->event_id = 0;
    if (aql->completion_signal.handle != 0) {
      m->event_id = completion_event_id_ >= 0
                        ? static_cast<uint32_t>(completion_event_id_)
                        : amd_signal_from_handle(aql->completion_signal.handle)->event_id;
    }

    // Fill hsa_amd_metadata_kernel_dispatch_packet->kernel_descriptor fields.
    // The metadata packet kernel descriptor fields are a subset of
    // kernel_descriptor_t (Code Object V3 Kernel Descriptor) from the AQL packet, from bytes
    // llvm::amdhsa::KERNEL_CODE_ENTRY_BYTE_OFFSET_OFFSET(16) to sizeof(kernel_descriptor_t).
    // See include/llvm/Support/AMDHSAKernelDescriptor.h.
    std::memcpy(&m->kernel_descriptor, pending_descriptor_,
                sizeof(m->kernel_descriptor));

    // Fill hsa_amd_metadata_kernel_dispatch_packet->kernarg_preload_* fields
    constexpr uint16_t kPreload_limit =
        (sizeof(m->kernarg_preload_0_14) +
         sizeof(m->kernarg_preload_15_29) +
         sizeof(m->kernarg_preload_30_31)) / sizeof(uint32_t);

    uint16_t preload_length = pending_preload_length_;
    if (preload_length > kPreload_limit) {
      m->kernel_descriptor.kernarg_preload.length = kPreload_limit;
      preload_length = kPreload_limit;
    }

    if (preload_length > 0) {
      // Read the preload values from the host copy of the kernel arguments. Reading the device
      // copy would cross the link and leave its lines in the CPU cache, where the kernel's
      // argument loads would have to probe them. Bytes past the host copy preload as zero.
      uint32_t preload_words[kPreload_limit] = {};
      // Kernarg preload offset is in DWORDs
      const size_t preload_begin = pending_preload_offset_ * sizeof(uint32_t);
      if (preload_begin < pending_kernarg_bytes_) {
        std::memcpy(preload_words, pending_kernargs_ + preload_begin,
                    std::min<size_t>(pending_kernarg_bytes_ - preload_begin,
                                     preload_length * sizeof(uint32_t)));
      }
      const uint8_t* src = reinterpret_cast<const uint8_t*>(preload_words);
      uint16_t remain = preload_length;

      constexpr uint16_t kSec0 = sizeof(m->kernarg_preload_0_14) / sizeof(uint32_t);
      constexpr uint16_t kSec1 = sizeof(m->kernarg_preload_15_29) / sizeof(uint32_t);
      constexpr uint16_t kSec2 = sizeof(m->kernarg_preload_30_31) / sizeof(uint32_t);

      // Copy the prefix first, then zero only the tail — avoids double-writing
      // the prefix that a memset(whole)+memcpy(prefix) pattern caused. When
      // target_is_zeroed (staging buffer is already zero-initialized), skip the
      // tail zeroing entirely.
      uint16_t n = std::min<uint16_t>(remain, kSec0);
      std::memcpy(m->kernarg_preload_0_14, src, n * sizeof(uint32_t));
      if (!target_is_zeroed && n < kSec0) {
        std::memset(&m->kernarg_preload_0_14[n], 0, (kSec0 - n) * sizeof(uint32_t));
      }
      remain -= n;

      if (remain > 0) {
        src += n * sizeof(uint32_t);
        n = std::min<uint16_t>(remain, kSec1);
        std::memcpy(m->kernarg_preload_15_29, src, n * sizeof(uint32_t));
        if (!target_is_zeroed && n < kSec1) {
          std::memset(&m->kernarg_preload_15_29[n], 0, (kSec1 - n) * sizeof(uint32_t));
        }
        remain -= n;

        if (remain > 0) {
          src += n * sizeof(uint32_t);
          n = std::min<uint16_t>(remain, kSec2);
          std::memcpy(m->kernarg_preload_30_31, src, n * sizeof(uint32_t));
          if (!target_is_zeroed && n < kSec2) {
            std::memset(&m->kernarg_preload_30_31[n], 0, (kSec2 - n) * sizeof(uint32_t));
          }
        }
      }
    }

    return GetType(header) | metadata_version_header_;
  }
}

// ================================================================================================
// Unified metadata write for kernel dispatch packets.  Body assembly is shared
// via FillKernelDispatchMetadata; only the final transfer to the ring buffer
// differs:
//
// (A) Device memory: stage locally, then copy 4 x 64B
//     segments via MOVDIR64B (if available) or NT stores.  Each segment's
//     body + header are in the same atomic/NT copy — no sfence between them.
//     Avoids dozens of scattered stores over the bus: a PCIe host maps the ring
//     WC, and an A+A host maps it WB, where plain stores would leave the lines in
//     the CPU cache for the CP to probe.
//
// (B) System memory (WB): write fields directly into the ring buffer (all
//     stores hit L1 cache).  SFENCE between body and headers because the
//     CP's prefetcher may observe WB memory via a non-cached path.
//
// The ROCR allocator guarantees the metadata ring buffer is 4KiB-aligned with
// 256B packets, so every slot is naturally 64B-aligned.
void VirtualGPU::MetaDataPreloader::SetPacket(
    hsa_kernel_dispatch_packet_t* aql,  uint16_t header,
    hsa_amd_metadata_kernel_dispatch_packet_t* metadata,
    bool use_movdir64b, bool device_mem_ring_buf) {
  assert(pending_descriptor_ != nullptr);

  // Staging is only needed for device-memory ring buffers, see (A).  For
  // system-memory (WB) queues, direct writes hit L1 cache and are fast — no
  // staging overhead needed.
  const bool use_staging = device_mem_ring_buf;

  if (use_staging) {
    alignas(64) hsa_amd_metadata_kernel_dispatch_packet_t stg = {};
    uint32_t metadata_header = FillKernelDispatchMetadata(aql, header, &stg, true);

    // Write headers into the staging buffer before copying out.
    stg.header0 = metadata_header;
    stg.header1 = metadata_header;
    stg.header2 = metadata_header;
    stg.header3 = metadata_header;

    assert(reinterpret_cast<uintptr_t>(metadata) % 64 == 0 &&
           "metadata ring buffer slot must be 64-byte aligned");
    static_assert(sizeof(stg) % 64 == 0);
    auto* s = reinterpret_cast<const char*>(&stg);
    auto* d = reinterpret_cast<char*>(metadata);

    if (use_movdir64b) {
      for (size_t off = 0; off < sizeof(stg); off += 64) {
        amd::movdir64b_copy64(d + off, s + off);
      }
    } else {
      for (size_t off = 0; off < sizeof(stg); off += 64) {
        amd::nontemporalMemcpy(d + off, s + off, 64);
      }
    }
  } else {
    uint32_t metadata_header = FillKernelDispatchMetadata(aql, header, metadata, false);

    // Write headers last — arms the metadata packet for the CP.
    // SFENCE between body and headers: this branch only writes system-memory
    // rings (see (B)), and the CP's prefetcher reads them independently, so valid
    // headers must not become visible before the body, or the prefetcher reads
    // garbage. This fence ensures all body writes are ordered before the header
    // writes (ordering point #7).
    amd::nontemporalStoreFence();
    metadata->header3 = metadata_header;
    metadata->header2 = metadata_header;
    metadata->header1 = metadata_header;
    metadata->header0 = metadata_header;
  }
}
}  // End of roc namespace
