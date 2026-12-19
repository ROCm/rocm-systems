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

// AMD specific HSA backend.

#ifndef HSA_RUNTIME_CORE_INC_AMD_GPU_AGENT_H_
#define HSA_RUNTIME_CORE_INC_AMD_GPU_AGENT_H_

#include <array>
#include <atomic>
#include <condition_variable>
#include <mutex>
#include <thread>
#include <vector>
#include <deque>
#include <list>
#include <map>

#include "hsakmt/hsakmt.h"

#include "core/inc/agent.h"
#include "core/inc/blit.h"
#include "core/inc/cache.h"
#include "core/inc/driver.h"
#include "core/inc/runtime.h"
#include "core/inc/scratch_cache.h"
#include "core/inc/signal.h"
#include "core/util/lazy_ptr.h"
#include "core/util/locks.h"
#include "core/util/os.h"
#include "core/util/small_heap.h"
#include "pcs/pcs_runtime.h"
#include "core/inc/counted_queue_manager.h"

namespace rocr {
namespace AMD {
class MemoryRegion;
class BlitSdmaBase;

typedef ScratchCache::ScratchInfo ScratchInfo;

// @brief Interface to represent a GPU agent.
class GpuAgentInt : public core::Agent {
 public:
  // @brief Constructor
  // @param [in] node_id Node id.
  // @param [in] driver_type Driver type. Default is KFD.
  GpuAgentInt(uint32_t node_id, core::DriverType driver_type)
      : core::Agent(core::Runtime::runtime_singleton_->AgentDriver(driver_type), node_id,
      core::Agent::DeviceType::kAmdGpuDevice) {}

   // @brief Ensure blits are ready (performance hint).
   virtual void PreloadBlits() {}

   // @brief Initialization hook invoked after tools library has loaded,
   // to allow tools interception of interface functions.
   //
   // @retval HSA_STATUS_SUCCESS if initialization is successful.
   virtual hsa_status_t PostToolsInit() = 0;

   virtual void ReleaseResources() = 0;

   // @brief Carve scratch memory for main from scratch pool.
   //
   // @param [in,out] scratch Structure to be populated with the carved memory
   // information.
   virtual void AcquireQueueMainScratch(ScratchInfo &scratch) = 0;

   // @brief Carve scratch memory for alt from scratch pool.
   //
   // @param [in,out] scratch Structure to be populated with the carved memory
   // information.
   virtual void AcquireQueueAltScratch(ScratchInfo &scratch) = 0;

   // @brief Release scratch memory from main back to scratch pool.
   //
   // @param [in,out] scratch Scratch memory previously acquired with call to
   // ::AcquireQueueMainScratch.
   virtual void ReleaseQueueMainScratch(ScratchInfo &base) = 0;

   // @brief Release scratch memory back from alternate to scratch pool.
   //
   // @param [in,out] scratch Scratch memory  previously acquired with call to
   // ::AcquireQueueAltScratch.
   virtual void ReleaseQueueAltScratch(ScratchInfo &base) = 0;

   // @brief Translate the kernel start and end dispatch timestamp from agent
   // domain to host domain.
   //
   // @param [in] signal Pointer to signal that provides the dispatch timing.
   // @param [out] time Structure to be populated with the host domain value.
   virtual void TranslateTime(core::Signal *signal,
                              hsa_amd_profiling_dispatch_time_t &time) = 0;

   // @brief Translate the async copy start and end timestamp from agent
   // domain to host domain.
   //
   // @param [in] signal Pointer to signal that provides the async copy timing.
   // @param [out] time Structure to be populated with the host domain value.
   virtual void TranslateTime(core::Signal *signal,
                              hsa_amd_profiling_async_copy_time_t &time) = 0;

   // @brief Translate timestamp agent domain to host domain.
   //
   // @param [out] time Timestamp in agent domain.
   virtual uint64_t TranslateTime(uint64_t tick) = 0;

   // @brief Invalidate caches on the agent which may hold code object data.
   virtual void InvalidateCodeCaches(void *ptr, size_t size) = 0;

   // @brief Sets the coherency type of this agent.
   //
   // @param [in] type New coherency type.
   //
   // @retval true The new coherency type is set successfuly.
   virtual bool current_coherency_type(hsa_amd_coherency_type_t type) = 0;

   // @brief Returns the current coherency type of this agent.
   //
   // @retval Coherency type.
   virtual hsa_amd_coherency_type_t current_coherency_type() const = 0;

   virtual void RegisterGangPeer(core::Agent &gang_peer,
                                 unsigned int bandwidth_factor) = 0;

   virtual void RegisterRecSdmaEngIdMaskPeer(core::Agent &gang_peer,
                                             uint32_t rec_sdma_eng_id_mask) = 0;

   virtual void SetRecSdmaEngOverride(bool flag) = 0;

   // @brief Query the agent HSA profile.
   //
   // @retval HSA profile.
   virtual hsa_profile_t profile() const = 0;

   // @brief Query the agent memory bus width in bit.
   //
   // @retval Bus width in bit.
   virtual uint32_t memory_bus_width() const = 0;

   // @brief Query the agent memory maximum frequency in MHz.
   //
   // @retval Bus width in MHz.
   virtual uint32_t memory_max_frequency() const = 0;

   // @brief Whether agent supports asynchronous scratch reclaim. Depends on CP
   // FW
   virtual bool AsyncScratchReclaimEnabled() const = 0;

   // @brief Update the agent's scratch use-once threshold.
   // Only valid when async scratch reclaim is supported
   // @retval HSA_STATUS_SUCCESS if successful
   virtual hsa_status_t SetAsyncScratchThresholds(size_t use_once_limit) = 0;

   // @brief Iterate through supported PC Sampling configurations
   // @retval HSA_STATUS_SUCCESS if successful
   virtual hsa_status_t
   PcSamplingIterateConfig(hsa_ven_amd_pcs_iterate_configuration_callback_t cb,
                           void *cb_data) = 0;

   virtual hsa_status_t
   PcSamplingCreate(pcs::PcsRuntime::PcSamplingSession &session) = 0;

   virtual hsa_status_t
   PcSamplingCreateFromId(HsaPcSamplingTraceId pcsId,
                          pcs::PcsRuntime::PcSamplingSession &session) = 0;

   virtual hsa_status_t
   PcSamplingDestroy(pcs::PcsRuntime::PcSamplingSession &session) = 0;

   virtual hsa_status_t
   PcSamplingStart(pcs::PcsRuntime::PcSamplingSession &session) = 0;

   virtual hsa_status_t
   PcSamplingStop(pcs::PcsRuntime::PcSamplingSession &session) = 0;

   virtual hsa_status_t
   PcSamplingFlush(pcs::PcsRuntime::PcSamplingSession &session) = 0;
};

class GpuAgent : public GpuAgentInt {
 public:
  // @brief GPU agent constructor.
  //
  // @param [in] node Node id. Each CPU in different socket will get distinct
  // id.
  // @param [in] node_props Node property.
  // @param [in] xnack_mode XNACK mode of device.
  // @param [in] index Index of the GPU device.
  // @param [in] driver_type Driver type. Default is KFD.
  GpuAgent(HSAuint32 node, const HsaNodeProperties& node_props, bool xnack_mode, uint32_t index,
           core::DriverType driver_type = core::DriverType::KFD);

  // @brief GPU agent destructor.
  ~GpuAgent();

  // @brief Release allocated resources and disables agent
  void ReleaseResources() override;

  // @brief Ensure blits are ready (performance hint).
  void PreloadBlits() override;

  // @brief Override from core::Agent.
  hsa_status_t PostToolsInit() override;

  uint16_t GetMicrocodeVersion() const;

  // @brief Assembles SP3 shader source into ISA or AQL code object.
  //
  // @param [in] src_sp3 SP3 shader source text representation.
  // @param [in] func_name Name of the SP3 function to assemble.
  // @param [in] assemble_target ISA or AQL assembly target.
  // @param [out] code_buf Code object buffer.
  // @param [out] code_buf_size Size of code object buffer in bytes.
  enum class AssembleTarget { ISA, AQL };

  void AssembleShader(const char* func_name, AssembleTarget assemble_target, void*& code_buf,
                      size_t& code_buf_size) const;

  // @brief Whether a precompiled shader named func_name exists for this agent's ISA.
  // @param [in] func_name Name of the shader, as passed to AssembleShader.
  bool IsShaderAvailable(const char* func_name) const;

  // @brief Frees code object created by AssembleShader.
  //
  // @param [in] code_buf Code object buffer.
  // @param [in] code_buf_size Size of code object buffer in bytes.
  void ReleaseShader(void* code_buf, size_t code_buf_size) const;

  // @brief Override from core::Agent.
  hsa_status_t VisitRegion(bool include_peer,
                           hsa_status_t (*callback)(hsa_region_t region,
                                                    void* data),
                           void* data) const override;

  // @brief Override from core::Agent.
  hsa_status_t IterateRegion(hsa_status_t (*callback)(hsa_region_t region,
                                                      void* data),
                             void* data) const override;

  hsa_status_t IterateSupportedIsas(
                    hsa_status_t (*callback)(hsa_isa_t isa, void* data),
                                                  void* data) const override;

  // @brief Override from core::Agent.
  hsa_status_t IterateCache(hsa_status_t (*callback)(hsa_cache_t cache, void* data),
                            void* value) const override;

  // @brief Override from core::Agent.
  hsa_status_t DmaCopy(void* dst, const void* src, size_t size) override;

  // @brief Override from core::Agent.
  hsa_status_t DmaCopy(void* dst, core::Agent& dst_agent, const void* src,
                       core::Agent& src_agent, size_t size,
                       std::vector<core::Signal*>& dep_signals,
                       core::Signal& out_signal) override;

  // @brief Override from core::Agent.
  hsa_status_t DmaCopyOnEngine(void* dst, core::Agent& dst_agent, const void* src,
                       core::Agent& src_agent, size_t size,
                       std::vector<core::Signal*>& dep_signals,
                       core::Signal& out_signal, int engine_offset,
                       bool force_copy_on_sdma) override;

  // @brief Override from core::Agent.
  hsa_status_t DmaCopyStatus(core::Agent& dst_agent, core::Agent& src_agent,
                             uint32_t *engine_ids_mask) override;

  // @brief Override from core::Agent.
  hsa_status_t DmaPreferredEngine(core::Agent& dst_agent, core::Agent& src_agent,
                                  uint32_t* recommended_ids_mask) override;

  // @brief Override from core::Agent.
  hsa_status_t QueryPreferredEngine(core::Agent& dst_agent, core::Agent& src_agent,
                                    uint32_t* recommended_ids_mask) override;

  // @brief Pick the k-th engine (wrapping) from a preferred-engine mask.
  // Returns a blit object index (1-indexed, suitable for GetBlitObject), or 0
  // if mask is empty. Rotation is driven by the caller-supplied index (e.g. the
  // per-entry index of a fan-out copy), so engine assignment stays *within* a
  // single copy and is deterministic per call -- it does not march across
  // successive API calls.
  inline uint32_t NthSdmaEngine(uint32_t engine_mask, uint32_t k) {
    if (!engine_mask) return 0;
    const int count = rocr::os::Popcount(engine_mask);
    uint32_t m = engine_mask;
    for (uint32_t i = 0, pick = k % count; i < pick; ++i)
      m &= m - 1;
    return rocr::os::Ffs(m);
  }

  // @brief First idle engine in a preferred-engine mask, else 0.
  inline uint32_t FirstFreeSdmaEngine(uint32_t engine_mask) {
    for (uint32_t m = engine_mask; m; m &= m - 1) {
      const uint32_t idx = rocr::os::Ffs(m);
      if (DmaEngineIsFree(idx)) return idx;
    }
    return 0;
  }

  // @brief Override from core::Agent.
  hsa_status_t DmaCopyBatch(const hsa_amd_memory_copy_op_t* ops,
                            uint32_t num_ops,
                            std::vector<core::Signal*>& dep_signals) override;

  // @brief Override from core::Agent.
  hsa_status_t PlanDmaCopyBatch(const hsa_amd_memory_copy_op_t* ops, uint32_t num_ops,
                                std::vector<core::Signal*>& dep_signals) override;

  // @brief Override from core::Agent.
  // @p peer_agent, if not null, is the GPU every rect is copied to; a copy with a peer in the
  // same hive runs on the SDMA engine recommended for that peer, as DmaCopy does.
  hsa_status_t DmaCopyRect(const hsa_amd_memory_copy_rect_ptr_t* srcs,
                           const hsa_amd_memory_copy_rect_ptr_t* dsts, const hsa_dim3_t* ranges,
                           uint16_t num_rects, hsa_amd_copy_direction_t dir,
                           std::vector<core::Signal*>& dep_signals, core::Signal& out_signal,
                           core::Agent* peer_agent = nullptr);

  // @brief Override from core::Agent.
  hsa_status_t DmaFill(void* ptr, uint32_t value, size_t count) override;

  // @brief Override from core::Agent.
  hsa_status_t GetInfo(hsa_agent_info_t attribute, void* value) const override;

  // @brief Override from core::Agent.
  hsa_status_t QueueCreate(size_t size, hsa_queue_type32_t queue_type, uint64_t flags,
                           core::HsaEventCallback event_callback, void* data,
                           uint32_t private_segment_size, uint32_t group_segment_size,
                           bool metadata_queue, core::Queue** queue) override;

  hsa_status_t SetAgentAttribute(hsa_agent_info_t attribute, void* value);
  // @brief Decrement GWS ref count.
  void GWSRelease();

  // @brief Override from AMD::GpuAgentInt.
  void AcquireQueueMainScratch(ScratchInfo& scratch) override;
  void ReleaseQueueMainScratch(ScratchInfo& scratch) override;

  void AcquireQueueAltScratch(ScratchInfo& scratch) override;
  void ReleaseQueueAltScratch(ScratchInfo& scratch) override;

  // @brief Create a pool of shared queues for multiple user applications within a max limit
  hsa_status_t AcquireCountedQueue(hsa_queue_type_t type,
                                   HSA::hsa_amd_queue_priority_internal_t priority,
                                   void (*callback)(hsa_status_t, hsa_queue_t*, void*),
                                   void* data, uint64_t flags,
                                   hsa_queue_t** out_queue);

  // @brief Release a queue earlier used by application
  hsa_status_t ReleaseCountedQueue(hsa_queue_t* queue);

  // @brief Override from AMD::GpuAgentInt.
  void TranslateTime(core::Signal* signal, hsa_amd_profiling_dispatch_time_t& time) override;

  // @brief Override from AMD::GpuAgentInt.
  void TranslateTime(core::Signal* signal, hsa_amd_profiling_async_copy_time_t& time) override;

  // @brief Override from AMD::GpuAgentInt.
  uint64_t TranslateTime(uint64_t tick) override;

  // @brief Override from AMD::GpuAgentInt.
  void InvalidateCodeCaches(void* ptr, size_t size) override;

  // @brief Override from AMD::GpuAgentInt.
  bool current_coherency_type(hsa_amd_coherency_type_t type) override;

  hsa_amd_coherency_type_t current_coherency_type() const override {
    return current_coherency_type_;
  }

  hsa_status_t Preload(uint64_t flags);

  core::Agent* GetNearestCpuAgent() const override;

  void RegisterGangPeer(core::Agent& gang_peer, unsigned int bandwidth_factor) override;

  void RegisterRecSdmaEngIdMaskPeer(core::Agent& gang_peer, uint32_t rec_sdma_eng_id_mask) override;

  // Getter & setters.

  // @brief Returns Hive ID
  __forceinline uint64_t HiveId() const override { return  properties_.HiveID; }

  // @brief Returns KFD's GPU id which is a hash used internally.
  __forceinline uint64_t KfdGpuID() const { return properties_.KFDGpuID; }

  // @brief Returns node property.
  __forceinline const HsaNodeProperties& properties() const {
    return properties_;
  }

  // @brief True when this node supports the native SDMA user queue AND it is enabled.
  __forceinline bool sdma_native() const { return sdma_native_; }

  // @brief set rec_sdma_eng_override_
  __forceinline void SetRecSdmaEngOverride(bool flag) override { rec_sdma_eng_override_ = flag; }

  // @brief Returns number of data caches.
  __forceinline size_t num_cache() const { return cache_props_.size(); }

  // @brief Returns data cache property.
  //
  // @param [in] idx Cache level.
  __forceinline const HsaCacheProperties& cache_prop(int idx) const {
    return cache_props_[idx];
  }

  // @brief Override from core::Agent.
  const std::vector<std::shared_ptr<const core::MemoryRegion>>& regions() const override {
    return regions_;
  }

  const std::vector<const core::Isa *>& supported_isas() const override {
                                                      return supported_isas_;}

  // @brief Override from AMD::GpuAgentInt.
  __forceinline hsa_profile_t profile() const override { return profile_; }

  // @brief Override from AMD::GpuAgentInt.
  __forceinline uint32_t memory_bus_width() const override {
    return memory_bus_width_;
  }

  // @brief Override from AMD::GpuAgentInt.
  __forceinline uint32_t memory_max_frequency() const override {
    return memory_max_frequency_;
  }

  // @brief Order the device is surfaced in hsa_iterate_agents counting only
  // GPU devices.
  __forceinline uint32_t enumeration_index() const { return enum_index_; }

  // @brief returns true if agent uses MES scheduler
  __forceinline const bool isMES() const { return (supported_isas()[0]->GetMajorVersion() >= 11) ? true : false; };

  // @brief returns true for gfx12.5+ parts (used by the PC sampling drain path)
  __forceinline bool is_gfx1250() const {
    return supported_isas()[0]->GetMajorVersion() == 12 && supported_isas()[0]->GetMinorVersion() >= 5;
  }

  // @brief returns the libdrm device handle
  __forceinline amdgpu_device_handle libDrmDev() const { return ldrm_dev_; }
  __forceinline HsaAMDGPUDeviceHandle libThunkDev() const { return libthunk_dev_; }

  __forceinline void CheckClockTicks() {
    // If we did not update t1 since agent initialization, force a SyncClock. Otherwise computing
    // the SystemClockCounter to GPUClockCounter ratio in TranslateTime(tick) results to a division
    // by 0.
    if (t0_.GPUClockCounter == t1_.GPUClockCounter) SyncClocks();
  }

  /// @brief Override from AMD::GpuAgentInt.
  __forceinline bool is_xgmi_cpu_gpu() const { return xgmi_cpu_gpu_; }
  /// @brief This GPU's memory is reached over PCIe, so stores to it pass through HDP and need
  /// a flush.
  __forceinline bool PcieStoresNeedFlush() const { return !xgmi_cpu_gpu_; }
  /// @brief Host atomics on this GPU's memory are atomic with respect to the GPU.
  __forceinline bool HostAtomicsSupported() const { return xgmi_cpu_gpu_; }
  /// @brief The CP firmware consumes completion signal handle hints.
  bool SignalHintsSupported() const;
  /// @brief The agent executes hsa_amd_ext_kernel_dispatch_packet_t: natively (gfx12.5), or
  /// with CP firmware that reports AMD_QUEUE_CAPS_CP_EXT_KERNEL_DISPATCH.
  bool ExtendedAqlDispatchSupported() const;
  /// @brief Is large BAR support enabled for this GPU.
  __forceinline bool LargeBarEnabled() const { return large_bar_enabled_; }

  /// @brief Total number of SDMA engines (regular + XGMI) addressable via the
  /// HSA_QUEUE_SDMA_BY_ENG_ID engine-id space.
  uint32_t NumSdmaEnginesTotal() const;

  /// @brief Whether the kernel driver supports creating a queue on a specific
  /// SDMA engine (HSA_QUEUE_SDMA_BY_ENG_ID).
  bool SupportsSdmaQueueByEngineId() const;

  /// @brief Returns the next SDMA engine id for a user-created SDMA queue that
  /// did not request a specific engine, rotating round-robin across all engines.
  uint32_t NextSdmaUserQueueEngineId();

  /// @brief Force a WC flush on PCIe devices by doing a write and then read-back
  __forceinline void PcieWcFlush(void *ptr, size_t size) const {
    if (!xgmi_cpu_gpu_) {
      store_fence();
      *((uint8_t*)ptr + size - 1) = *((uint8_t*)ptr + size - 1);
      memory_fence();
      auto readback = *(reinterpret_cast<volatile uint8_t*>(ptr) + size - 1);
      UNUSED(readback);
    }
  }

  const size_t MAX_SCRATCH_APERTURE_PER_XCC = (1ULL << 32); // 4GB
  const size_t MAX_SCRATCH_APERTURE_PER_XCC_GFX12 = (2ULL << 32); // 8GB
  __forceinline size_t MaxScratchDevice() const {
    return properties_.NumXcc *
          (supported_isas()[0]->GetMajorVersion() >= 12 ? MAX_SCRATCH_APERTURE_PER_XCC_GFX12 :
                                                           MAX_SCRATCH_APERTURE_PER_XCC);
  }

  void ReserveScratch();

  // @brief If agent supports it, release scratch memory for all AQL queues on this agent.
  void AsyncReclaimScratchQueues();

  // @brief Returns true if scratch reclaim is enabled
  __forceinline bool AsyncScratchReclaimEnabled() const override {
    const uint32_t GFX94X_MIN_CP_FW_VERSION_REQUIRED = 177;
    const uint32_t GFX95X_MIN_CP_FW_VERSION_REQUIRED = 24;

    if (!core::Runtime::runtime_singleton_->flag().enable_scratch_async_reclaim())
      return false;

    switch (supported_isas()[0]->GetMajorVersion()) {
      case 9:
        switch (supported_isas()[0]->GetMinorVersion()) {
          case 4:
            return (properties_.uCodeEngineVersions.uCodeCompute >=
                    GFX94X_MIN_CP_FW_VERSION_REQUIRED);
          case 5:
            return (properties_.uCodeEngineVersions.uCodeCompute >=
                    GFX95X_MIN_CP_FW_VERSION_REQUIRED);
          default:
            break;
        }
        break;
      case 12:
        return (supported_isas()[0]->GetMinorVersion() >= 5);
      default:
        break;
    }

    return false;
  };

  hsa_status_t SetAsyncScratchThresholds(size_t use_once_limit) override;

  __forceinline size_t ScratchSingleLimitAsyncThreshold() const {
    return scratch_limit_async_threshold_;
  }

  void Trim() override;

  const std::function<void*(size_t size, size_t align, core::MemoryRegion::AllocateFlags flags)>&
  system_allocator() const {
    return system_allocator_;
  }

  const std::function<void(void*)>& system_deallocator() const { return system_deallocator_; }

  const std::function<void*(size_t size, core::MemoryRegion::AllocateFlags flags)>&
  finegrain_allocator() const {
    return finegrain_allocator_;
  }

  const std::function<void(void*)>& finegrain_deallocator() const { return finegrain_deallocator_; }

  /// @brief Allocate coarse grain device memory on this GPU agent.
  const std::function<void*(size_t size, core::MemoryRegion::AllocateFlags flags)>&
  coarsegrain_allocator() const {
    return coarsegrain_allocator_;
  }

  /// @brief Deallocate memory allocated from the coarsegrain_allocator
  /// on this GPU agent.
  const std::function<void(void*)>& coarsegrain_deallocator() const {
    return coarsegrain_deallocator_;
  }

  /// @brief Get scratch memory base address and size for core dump filtering
  void GetScratchAperture(void** base, size_t* size) const {
    *base = scratch_pool_.base();
    *size = scratch_pool_.size();
  }

  /// @brief Get a snapshot of AQL queues for core dump filtering.
  /// Returns a copy to avoid iterator invalidation from concurrent queue destruction.
  std::vector<core::Queue*> GetAqlQueues() const {
    std::lock_guard<std::mutex> lock(aql_queues_lock_);
    return aql_queues_;
  }

  /// @brief Remove a destroyed AQL queue from agent-owned tracking.
  void UnregisterAqlQueue(core::Queue* queue);

  /// @brief Warn once per agent that no second-level trap handler is bound.
  /// Called from queue creation, not from agent init.
  void WarnIfNoSecondLevelTrapHandler();

  /// @brief Check if the accelerator is ready to be used.
  /// @return HSA_STATUS_SUCCESS if the accelerator is ready, HSA_STATUS_ERROR_RESOURCE_NOT_READY otherwise.
  hsa_status_t CheckAcceleratorReadiness();

 protected:
  // Sizes are in packets.
  const uint32_t minAqlSize_ = 0x40;     // 4KB min
  const uint32_t maxAqlSize_ = 0x20000;  // 8MB max

  // @brief Create an internal queue allowing tools to be notified.
  core::Queue* CreateInterceptibleQueue(bool metadata_prefetch, const uint32_t size = 0) {
    return CreateInterceptibleQueue(core::Queue::DefaultErrorHandler, nullptr, metadata_prefetch, size);
  }

  // @brief Create an internal queue, with a custom error handler, allowing tools to be
  // notified.
  core::Queue* CreateInterceptibleQueue(void (*callback)(hsa_status_t status, hsa_queue_t* source, void* data),
                                        void* data, bool metadata_prefetch, const uint32_t size);

  // @brief Return queues_[QueuePCSampling] to its uncreated state, destroying the queue
  // if one exists and rearming the lazy constructor so the next PM4 drain recreates an
  // identical max-priority queue. Used both to arm the slot at init and to release it
  // when the last PC sampling session is destroyed.
  void ResetPcSamplingQueue();

  // @brief Rearm pcs_blit_'s lazy constructor to build a fresh blit kernel on
  // queues_[QueuePCSampling] on next use. Used both to arm the slot at init and to
  // rebuild it after ResetPcSamplingQueue() replaces the underlying queue.
  void ResetPcsBlit();

  // @brief Release the dedicated PC sampling queue and blit when neither sampling
  // method still has an xcc_data array allocated. Called from both PcSamplingDestroy
  // and the PcSamplingCreateFromId failure path, since a failed create can leave a
  // method's xcc_data cleared without Destroy ever running.
  void ReleasePcsSamplingQueueIfIdle();

  // @brief Create SDMA blit object.
  //
  // @retval NULL if SDMA blit creation and initialization failed.
  core::Blit* CreateBlitSdma(bool use_xgmi, int rec_eng);

  // @brief Create Kernel blit object using provided compute queue.
  //
  // @retval NULL if Kernel blit creation and initialization failed.
  core::Blit* CreateBlitKernel(core::Queue* queue);

  // @brief Invoke the user provided callback for every region in @p regions.
  //
  // @param [in] regions Array of region object.
  // @param [in] callback User provided callback function.
  // @param [in] data User provided pointer as input for @p callback.
  //
  // @retval ::HSA_STATUS_SUCCESS if the callback function for each traversed
  // region returns ::HSA_STATUS_SUCCESS.
  hsa_status_t VisitRegion(
      const std::vector<std::shared_ptr<const core::MemoryRegion>>& regions,
      hsa_status_t (*callback)(hsa_region_t region, void* data),
      void* data) const;

  // @brief Update ::t1_ tick count.
  void SyncClocks();

  // @brief True if a packet's raw start/end ticks are set and do not predate t0_,
  // after removing any packet-clock epoch offset.
  bool RawTsValid(uint64_t start, uint64_t end);

  // @brief Return the packet-clock epoch offset, asking the driver to establish it
  // from @p raw_tick if not yet latched.  Acquires t1_lock_.
  int64_t ClockEpochOffset(uint64_t raw_tick);

  // @brief Body of ClockEpochOffset; the caller must already hold t1_lock_.  Also
  // called from the scalar TranslateTime path (which holds the lock) so scalar
  // conversions establish the offset too.
  int64_t ClockEpochOffsetLocked(uint64_t raw_tick);

  // @brief Packet-clock epoch offset to subtract from @p tick before
  // interpolation, resolving it from the platform's detection path.  Assumes
  // ::t1_lock_ is held.
  int64_t EpochOffsetForTickLocked(uint64_t tick);

  // @brief Re-synchronize the correlated clock pair if @p tick lies beyond the
  // bound within which extrapolation from that pair stays accurate.  At most
  // one re-synchronization is performed: if the tick is still out of bounds
  // afterwards the GPU tick itself disagrees with the CPU clock, and further
  // syncing cannot bring it into range.  Assumes ::t1_lock_ is held.
  void SyncClocksForTick(uint64_t tick);

  // @brief Translate a GPU tick to a system tick using the current correlated
  // clock pair, without re-synchronizing it.  Assumes ::t1_lock_ is held and
  // that any packet-clock epoch offset has already been removed from @p tick.
  // Keeping the pair fixed is what lets two ticks translated back to back share
  // one calibration, so an interval measured across them cannot invert.
  uint64_t TranslateTimeLocked(uint64_t tick);

  // @brief Translate a start/end GPU tick pair against a single correlated
  // clock pair, under one hold of ::t1_lock_.
  void TranslateTimePair(uint64_t start_tick, uint64_t end_tick, uint64_t& start_out,
                         uint64_t& end_out);

  // @brief Binds the second-level trap handler to this node.
  void BindTrapHandler();

  // @brief Override from core::Agent.
  hsa_status_t EnableDmaProfiling(bool enable) override;

  hsa_status_t PcSamplingIterateConfig(hsa_ven_amd_pcs_iterate_configuration_callback_t cb,
                                       void* cb_data) override;
  hsa_status_t PcSamplingCreate(pcs::PcsRuntime::PcSamplingSession& session) override;
  hsa_status_t PcSamplingCreateFromId(HsaPcSamplingTraceId pcsId,
                            pcs::PcsRuntime::PcSamplingSession& session) override;
  hsa_status_t PcSamplingDestroy(pcs::PcsRuntime::PcSamplingSession& session) override;
  hsa_status_t PcSamplingStart(pcs::PcsRuntime::PcSamplingSession& session) override;
  hsa_status_t PcSamplingStop(pcs::PcsRuntime::PcSamplingSession& session) override;
  hsa_status_t PcSamplingFlush(pcs::PcsRuntime::PcSamplingSession& session) override;
  // @brief Node properties.
  const HsaNodeProperties properties_;

  // @brief Current coherency type.
  hsa_amd_coherency_type_t current_coherency_type_;

  // @brief Maximum number of queues that can be created.
  uint32_t max_queues_;

  // @brief Object to manage scratch memory.
  SmallHeap scratch_pool_;

  // @brief Current short duration scratch memory size.
  size_t scratch_used_large_;

  struct HsaSignalLess {
    bool operator()(const hsa_signal_t& lhs, const hsa_signal_t& rhs) const {
      return lhs.handle < rhs.handle;
    }
  };

  // @brief Notifications for scratch release.
  std::map<hsa_signal_t, hsa_signal_value_t, HsaSignalLess> scratch_notifiers_;

  // @brief Default scratch size per queue.
  size_t queue_scratch_len_;

  // @brief Default scratch size per work item.
  size_t scratch_per_thread_;

  // @brief Blit interfaces for each data path.
  enum BlitEnum { BlitDevToDev, BlitHostToDev, BlitDevToHost, DefaultBlitCount };

  // Blit objects managed by an instance of GpuAgent
  std::vector<lazy_ptr<core::Blit>> blits_;

  // List of agents connected via xGMI
  std::vector<const core::Agent*> xgmi_peer_list_;

  // Protects xgmi_peer_list_
  std::mutex xgmi_peer_list_lock_;

  // @brief Number of H2D/D2H engines
  // On systems with more than 2 SDMA engines, this is capped at 2.
  size_t num_h2d_d2h_engines_;

  // @brief Number of P2P engines
  // P2P engines are used for P2P copies between two GPUs.
  // On platforms with xGMI, these are the xGMI engines.
  // On platforms with more than 2 SDMA engines, these are the SDMA engines.
  size_t num_p2p_engines_;


  // @brief AQL queues for cache management and blit compute usage.
  enum QueueEnum {
    QueueUtility,     // Cache management and device to {host,device} blit compute
    QueueBlitOnly,    // Host to device blit
    QueuePCSampling,  // Dedicated high priority queue for PC Sampling
    QueueCount
  };

  lazy_ptr<core::Queue> queues_[QueueCount];

  // @brief Blit kernel on queues_[QueuePCSampling], used for PC sampling setup copies.
  // Teardown order is enforced by ReleaseResources(), which calls pcs_blit_->Destroy()
  // before resetting queues_. The declaration order below is a second line of defence:
  // members are destroyed in reverse declaration order, so declaring pcs_blit_ after
  // queues_ tears it down first if ReleaseResources() was never reached.
  lazy_ptr<core::Blit> pcs_blit_;

  // @brief The CP firmware's capabilities, read from the utility queue's caps once, on first
  // query.
  uint32_t CpFirmwareCaps() const;
  mutable std::once_flag cp_caps_once_;
  mutable uint32_t cp_caps_ = 0;

  // @brief Mutex to protect the update to coherency type.
  std::mutex coherency_lock_;

  // @brief Mutex to protect access to scratch pool.
  std::mutex scratch_lock_;

  // @brief Mutex to protect access to ::t1_.
  std::mutex t1_lock_;

  // @brief Mutex to protect sdma gang submissions.
  std::mutex sdma_gang_lock_;

  // @brief Internal batch wait/signal chain signals, last one is the SDMA retire fence.
  std::mutex ws_retire_lock_;
  std::deque<std::array<core::Signal*, 3>> ws_retire_;

  // @brief GPU tick on initialization.  Set once at construction and never
  // modified afterwards, so lock-free reads (e.g. in RawTsValid) are safe.
  HsaClockCounters t0_;

  HsaClockCounters t1_;

  double historical_clock_ratio_;

  // @brief Offset (in GPU ticks) between the packet timestamp clock and the
  // GPUClockCounter from GetClockCounters.  Non-zero on Windows and WSL (DXG),
  // where the two GPU clock domains share frequency but differ in epoch (AQL
  // ahead of the calibration on Windows, behind it on WSL).  Detected from the
  // first translated timestamp that proves a mismatch (on Linux builds, by
  // Driver::GetTimestampEpochOffset); zero on native Linux / KFD (clocks match).
  // Sign follows the mismatch direction: positive on Windows (AQL leads the
  // calibration), negative on WSL/DXG (AQL lags it).
  int64_t gpu_clock_offset_;

  // @brief s_memrealtime nominal clock frequency
  uint64_t wallclock_frequency_;

  // @brief Array of GPU cache property.
  std::vector<HsaCacheProperties> cache_props_;

  // @brief Array of HSA cache objects.
  std::vector<std::unique_ptr<core::Cache>> caches_;

  // @brief Array of regions owned by this agent.
  std::vector<std::shared_ptr<const core::MemoryRegion>> regions_;

  // @brief HSA profile.
  hsa_profile_t profile_;

  // @brief Pool of shared queues owned by this agent
  rocr::core::CountedQueuePoolManager queue_pool_;

  // @brief /// Cached derived CUID for this GPU agent (16 bytes, zeroed if unavailable).
  uint8_t derived_cuid_[16] = {};

  void* trap_code_buf_;

  size_t trap_code_buf_size_;

  // @brief Set by BindTrapHandler when no trap handler could be bound because the
  // driver does not report support for exception debugging.
  bool trap_handler_unavailable_ = false;

  // @brief Limits WarnIfNoSecondLevelTrapHandler to one message per agent.
  std::atomic<bool> queue_exception_warned_{false};

  // @brief Mappings from doorbell index to queue, for trap handler.
  // Correlates with output of s_sendmsg(MSG_GET_DOORBELL) for queue identification.
  amd_queue_v2_t** doorbell_queue_map_;

  // @brief The GPU memory bus width in bit.
  uint32_t memory_bus_width_;

  // @brief The GPU memory maximum frequency in MHz.
  uint32_t memory_max_frequency_;

  // @brief Enumeration index
  uint32_t enum_index_;

  // @brief HDP flush registers
  hsa_amd_hdp_flush_t HDP_flush_ = {nullptr, nullptr};

 private:
  // @brief Query the driver to get the region list owned by this agent.
  void InitRegionList();

  // @brief Reserve memory for scratch pool to be used by AQL queue of this
  // agent.
  void InitScratchPool();

  // @brief Query the driver to get the cache properties.
  void InitCacheList();

  // @brief Get the maximum persisting L2 cache size supported by this GPU.
  // @return Maximum size in bytes, or 0 if not supported.
  size_t GetMaxPersistingL2CacheSize() const;

  // @brief Create internal queues and blits.
  void InitDma();

  // @brief Setup GWS accessing queue.
  void InitGWS();

  // @brief Set-up memory allocators
  void InitAllocators();

  // @brief Initialize scratch handler thresholds
  void InitAsyncScratchThresholds();

  // @brief Initialize Secondary CUID for GPU device that
  // this agent is running on.
  void InitDerivedCuid() override;

  // @brief Register signal for notification when scratch may become available.
  // @p signal is notified by OR'ing with @p value.
  bool AddScratchNotifier(hsa_signal_t signal, hsa_signal_value_t value) {
    if (signal.handle == 0) return false;
    scratch_notifiers_[signal] = value;
    return true;
  }

  // @brief Deregister scratch notification signals.
  void ClearScratchNotifiers() { scratch_notifiers_.clear(); }

  // @brief Releases scratch back to the driver.
  // caller must hold scratch_lock_.
  void ReleaseScratch(void* base, size_t size, bool large);

  // Whether blit creation would place this agent's copies on an SDMA engine.
  // Extracted from the blit-creation lambda so a capability query can answer
  // the same question without instantiating a blit.
  bool PrefersSdmaBlit() const;

  // Destination ceiling reported by HSA_AMD_AGENT_INFO_MAX_BROADCAST_DESTINATIONS.
  uint32_t MaxBroadcastDestinations() const;

  // Broadcast copy: copies op.src to each destination in op.dst_list.
  // Uses HW broadcast for transfers < 1 MB when supported; otherwise falls
  // back to prologue/body/epilogue fan-out across available SDMA engines.
  hsa_status_t DmaCopyBroadcast(
      const hsa_amd_memory_copy_op_t& op,
      std::vector<core::Signal*>& dep_signals);

  // Multi-linear copy: LINEAR op with num_entries > 0, independent copies
  // (different src/dst/size per entry) sharing a single completion signal.
  // Uses prologue/body/epilogue fan-out across available SDMA engines.
  hsa_status_t DmaCopyMulti(
      const hsa_amd_memory_copy_op_t& op,
      std::vector<core::Signal*>& dep_signals);

  // Frees batch wait/signal chains whose retire fence has fired, or all of them.
  void RetireWaitSignalChains(bool all);

  // Validates engine_offset for this copy and redirects same-GPU copies to the shader blit.
  hsa_status_t ResolveDmaEngine(core::Agent& dst_agent, core::Agent& src_agent,
                                bool force_copy_on_sdma, int* engine_offset);

  // True when DmaCopyBatch serves @p op through DmaCopyBatchFallback.
  bool BatchOpUsesShaderFallback(const hsa_amd_memory_copy_op_t& op);

  // True when a swap op with SDMA enabled is still served by the swap shader blit.
  bool SwapUsesShaderBlit();

  // Plans the swap shader blit of @p op behind @p num_deps dependency signals.
  hsa_status_t PlanSwapShaderBlit(const hsa_amd_memory_copy_op_t& op, size_t num_deps);

  // Derives the direction and single-peer agent a RECT op would use, the same way
  // DmaCopyBatch does for the RECT case.
  void RectOpRoute(const hsa_amd_memory_copy_op_t& op, hsa_amd_copy_direction_t* dir,
                   core::Agent** peer);

  // Picks the engine DmaCopyRect would use for @p dir / @p peer_agent, creating it if needed.
  // Called during planning so a blit that falls back to a kernel blit is built before any
  // op of the batch is reserved.
  lazy_ptr<core::Blit>& RectBlit(hsa_amd_copy_direction_t dir, core::Agent* peer_agent);

  // Plans DmaCopyBatchFallback for @p op on the engaged blit queue budget. Waits for
  // @p dep_signals on the host for a LINEAR op, as the fallback does.
  hsa_status_t PlanDmaCopyBatchFallback(const hsa_amd_memory_copy_op_t& op,
                                        std::vector<core::Signal*>& dep_signals);

  // SDMA-disabled shader-blit fallback for a single DmaCopyBatch op.  LINEAR,
  // swap and broadcast use their own blit shaders; indirect/rect have no shader
  // equivalent and are rejected.
  hsa_status_t DmaCopyBatchFallback(
      const hsa_amd_memory_copy_op_t& op,
      std::vector<core::Signal*>& dep_signals);

  // Linear swap: exchanges the contents of src and dst buffers.  Uses the SDMA
  // swap sub-op where the engine has one, else the swap shader blit.
  hsa_status_t DmaCopySwap(
      const hsa_amd_memory_copy_op_t& op,
      std::vector<core::Signal*>& dep_signals);

  // Indirect copy: src and/or dst is a pointer-to-pointer slot that the SDMA
  // engine dereferences just before performing the transfer.  Whatever fills
  // the slot (e.g. a kernel or a host-side write) is expected to synchronize
  // with this op through `dep_signals`: `dep_signals[0]` maps to the packet's
  // hardware WAIT field and the remaining entries are emitted as 64-bit poll
  // commands ahead of the copy.  The runtime itself therefore does not need
  // to know how, or by whom, the slot gets populated.
  hsa_status_t DmaCopyIndirect(
      const hsa_amd_memory_copy_op_t& op,
      std::vector<core::Signal*>& dep_signals);

  // Common fan-out implementation shared by DmaCopyBroadcast, DmaCopyBatch,
  // swap and indirect operations.  Submits prologue, per-entry bodies
  // (selected by @p op), and epilogue with one signal.
  // @p op is the hsa_amd_memory_copy_op_type_t from the public API;
  // currently supported values are HSA_AMD_MEMORY_COPY_OP_LINEAR,
  // HSA_AMD_MEMORY_COPY_OP_LINEAR_SWAP and
  // HSA_AMD_MEMORY_COPY_OP_LINEAR_INDIRECT_{SRC,DST,SRCDST}.
  hsa_status_t DmaCopyFanOutOp(
      hsa_amd_memory_copy_op_type_t op,
      core::Signal& out_signal,
      std::vector<core::Signal*>& dep_signals,
      uint16_t num_entries,
      const void* const* src_list,
      void* const* dst_list,
      const hsa_agent_t* dst_agent_list,
      const size_t* size_list,
      uint32_t coord_engine = 0,
      uint32_t max_engines = 0,
      // Optional per-entry dst-side swap sizes (null = symmetric).
      const size_t* dst_size_list = nullptr);

  // Engine one DmaCopyFanOutOp entry, or its coordinator, submits to.
  struct FanOutEngine {
    BlitSdmaBase* blit;
    uint32_t idx;
  };

  // Picks, creating them if needed, the coordinator and per-entry engines DmaCopyFanOutOp uses
  // for these arguments. INVALID_ARGUMENT when the coordinator is not an SDMA blit.
  hsa_status_t ResolveFanOutEngines(uint16_t num_entries, const hsa_agent_t* dst_agent_list,
                                    const size_t* size_list, uint32_t coord_engine,
                                    uint32_t max_engines, FanOutEngine* coord,
                                    std::vector<FanOutEngine>* engines);

  // Broadcast and multi-entry linear routing thresholds, shared by submission and planning.
  static constexpr size_t kBcastMulticastMaxSize = 256 * 1024;
  static constexpr size_t kLinearB2BMinSize = 16 * 1024;
  static constexpr size_t kLinearB2BMaxSize = 64 * 1024;

  // True when every entry of a multi-entry LINEAR op runs linearB2B on BlitHostToDev alone.
  static bool LinearEntriesUseB2B(const hsa_amd_memory_copy_op_t& op);

  // True when DmaCopyBroadcast can send @p op to per-entry fan-out.
  bool BroadcastMayFanOut(const hsa_amd_memory_copy_op_t& op);

  // Creates every engine an SDMA-served batch op can submit to that planning has not already
  // created. @p index is the op's position in its agent's batch.
  void PrepareBatchOpEngines(const hsa_amd_memory_copy_op_t& op, uint32_t index);

  // Bind index of peer device that is connected via xGMI links
  lazy_ptr<core::Blit>& GetXgmiBlit(const core::Agent& peer_agent);

  // Bind the Blit object that will drive the copy operation
  // across PCIe links (H2D or D2H) or is within same device D2D
  lazy_ptr<core::Blit>& GetPcieBlit(const core::Agent& dst_agent, const core::Agent& src_agent);

  // Bind the Blit object that will drive the copy operation
  lazy_ptr<core::Blit>& GetBlitObject(const core::Agent& dst_agent, const core::Agent& src_agent,
                                      const size_t size);

  // Bind the Blit object that will drive the copy operation by engine ID
  lazy_ptr<core::Blit>& GetBlitObject(uint32_t engine_id);

  // @brief initialize libdrm handle
  void InitLibDrm();

  void GetInfoMemoryProperties(uint8_t value[8]) const;

  // @brief Fill HSA_AMD_AGENT_INFO_MEMORY_COPY_PROPERTIES.
  void GetInfoMemoryCopyProperties(uint8_t value[8]) const;

  void GetAqlInfoProperties(uint8_t value[8]) const;

  // @brief Alternative aperture base address. Only on KV.
  uintptr_t ape1_base_;

  // @brief Queue with GWS access.
  struct {
    lazy_ptr<core::Queue> queue_;
    int ref_ct_;
    std::mutex lock_;
  } gws_queue_;

  // @brief list of AQL queues owned by this agent. Indexed by queue pointer
  std::vector<core::Queue*> aql_queues_;

  // @brief Protects aql_queues_ from concurrent modification/iteration.
  mutable std::mutex aql_queues_lock_;

  // Tracks what SDMA blits have been used since initialization.
  std::atomic<uint32_t> sdma_blit_used_mask_;

  // Scratch limit thresholds when async scratch is enabled.
  uint64_t scratch_limit_async_threshold_;

  ScratchCache scratch_cache_;

  /// @brief System memory allocator in the nearest NUMA node.
  std::function<void*(size_t size, size_t align, core::MemoryRegion::AllocateFlags flags)>
      system_allocator_;
  /// @brief System memory deallocator in the nearest NUMA node.
  std::function<void(void*)> system_deallocator_;
  /// @brief Fine-grain allocator on this GPU.
  std::function<void*(size_t size, core::MemoryRegion::AllocateFlags flags)> finegrain_allocator_;
  /// @brief Fine-grain deallocator on this GPU.
  std::function<void(void*)> finegrain_deallocator_;
  /// @brief Coarse-grain allocator on this GPU.
  std::function<void*(size_t size, core::MemoryRegion::AllocateFlags flags)> coarsegrain_allocator_;
  /// @brief Coarse-grain deallocator on this GPU.
  std::function<void(void*)> coarsegrain_deallocator_;

  void* trap_handler_tma_region_;

  /* PC Sampling fields - begin */
  /* 2nd level Trap handler code is based on the offsets within this structure.
   * Buffers start at offset 0x40, so the header must be exactly 64 bytes. */
  typedef struct {
    uint64_t buf_write_val;      // [0x00] Atomic entry counter (bit 63 = buffer select)
    uint32_t buf_size;           // [0x08] Maximum samples per buffer
    uint32_t reserved0;          // [0x0C] Reserved
    uint32_t buf_written_val0;   // [0x10] Samples written to buffer 0
    uint32_t buf_watermark0;     // [0x14] Trigger threshold for buffer 0
    hsa_signal_t done_sig0;      // [0x18] Host notification signal for buffer 0
    uint32_t buf_written_val1;   // [0x20] Samples written to buffer 1
    uint32_t buf_watermark1;     // [0x24] Trigger threshold for buffer 1
    hsa_signal_t done_sig1;      // [0x28] Host notification signal for buffer 1
    uint8_t reserved1[16];       // [0x30] Reserved (padding to 0x40)
    /* pc_sample_t buffer0[buf_size]; starts at [0x40] */
    /* pc_sample_t buffer1[buf_size]; */
  } pcs_sampling_data_t;

  /* TMA2 structure - second-level trap handler entry point */
  typedef struct {
    pcs_sampling_data_t* host_trap_buffers;        // [0x00] Base of host trap buffer array
    pcs_sampling_data_t* stochastic_trap_buffers;  // [0x08] Base of stochastic trap buffer array
    uint64_t per_xcc_size;                         // [0x10] Per-XCC stride (multi-XCC GPUs only)
    uint64_t reserved_pad;                         // [0x18] Alignment padding
  } pcs_tma2_t;

  // Static asserts to ensure struct layouts match trap handler expectations.
  // Trap handler code reads these offsets directly - any mismatch causes silent corruption.
  static_assert(sizeof(pcs_sampling_data_t) == 0x40,
                "pcs_sampling_data_t must be 64 bytes; trap handler expects buffers at offset 0x40");
  static_assert(offsetof(pcs_sampling_data_t, buf_write_val) == 0x00, "buf_write_val offset mismatch");
  static_assert(offsetof(pcs_sampling_data_t, buf_size) == 0x08, "buf_size offset mismatch");
  static_assert(offsetof(pcs_sampling_data_t, buf_written_val0) == 0x10, "buf_written_val0 offset mismatch");
  static_assert(offsetof(pcs_sampling_data_t, done_sig0) == 0x18, "done_sig0 offset mismatch");
  static_assert(offsetof(pcs_sampling_data_t, buf_written_val1) == 0x20, "buf_written_val1 offset mismatch");
  static_assert(offsetof(pcs_sampling_data_t, done_sig1) == 0x28, "done_sig1 offset mismatch");
  static_assert(offsetof(pcs_tma2_t, host_trap_buffers) == 0x00, "host_trap_buffers offset mismatch");
  static_assert(offsetof(pcs_tma2_t, stochastic_trap_buffers) == 0x08, "stochastic_trap_buffers offset mismatch");
  static_assert(offsetof(pcs_tma2_t, per_xcc_size) == 0x10, "per_xcc_size offset mismatch");
  static_assert(sizeof(pcs_tma2_t) == 0x20, "pcs_tma2_t must be 32 bytes for trap handler compatibility");

  // Per-XCC sampling data - cache-line aligned (64 bytes) to prevent false sharing.
  // Each XCC accesses only its own struct, avoiding cross-XCC cache line contention.
  // The alignas(64) ensures the struct starts at a cache line boundary, and the
  // compiler will pad the struct size to a multiple of 64 bytes automatically.
  //
  // Threading model:
  //   - Each XCC has one dedicated thread that flushes device->host buffers
  //   - Per-XCC mutex serializes XCC thread vs consumer thread for each XCC's buffer
  //   - Consumer thread aggregates data and delivers callbacks when SUM(pending) >= buffer_size
  //   - Callbacks contain data from whichever XCCs have pending samples at threshold time
  struct alignas(64) per_xcc_pcs_data_t {
    pcs_sampling_data_t* device_data;         // This XCC's device buffer region
    os::Thread thread;                        // Thread handle for this XCC's flush thread
    std::atomic<uint32_t> which_buffer{0};    // Current buffer selector (0 or 1)
    hsa_signal_t done_sig0;                   // Signal for buffer 0 completion
    hsa_signal_t done_sig1;                   // Signal for buffer 1 completion
    uint64_t host_write_offset;               // Write offset into host buffer (mutex-protected)
    uint64_t host_read_offset;                // Read offset from host buffer (mutex-protected)
    std::mutex host_buffer_mutex;             // Serializes XCC thread vs PcSamplingFlush()
    uint8_t* host_buffer_begin;               // Cached: start of this XCC's host buffer partition
    std::atomic<size_t> lost_sample_count;    // Per-XCC lost sample counter (atomic for lock-free access)

    /* PM4 drain resources (per-XCC to avoid races when multiple XCC threads submit concurrently) */
    uint64_t* old_val;                        // Staging area for PM4 atomic return value
    uint32_t* cmd_data;                       // PM4 command buffer
    size_t cmd_data_sz;                       // PM4 command buffer size
    hsa_signal_t exec_pm4_signal;             // Signal for PM4 completion
  };

  typedef struct {
    /* Per-XCC architecture for reduced atomic contention */
    uint32_t num_xcc;                       // Number of XCCs on this device
    pcs_sampling_data_t* device_data_base;  // Base of contiguous allocation
    size_t per_xcc_device_stride;           // Device memory stride per XCC (for trap handler)

    /* Host buffers - total size = 2 * session.buffer_size() */
    uint8_t* host_buffer;
    size_t host_buffer_size;
    size_t per_xcc_host_buffer_size;  // Cached: host_buffer_size / num_xcc
    size_t samples_per_trap_buffer;   // Cached: trap buffer capacity in samples (from device init)

    /* Staging buffer for combined callback delivery */
    uint8_t* staging_buffer;          // Buffer to combine data from all XCCs before callback
    size_t staging_buffer_size;       // Size = session.buffer_size() (delivery threshold)
    size_t staging_offset;            // Current write position (protected by delivery_mutex)

    /* Per-XCC data array - cache-line aligned AoS for optimal cache behavior */
    per_xcc_pcs_data_t* xcc_data;  // Array of per-XCC structs (size = num_xcc)

    /* PM4 fallback flag (resources are per-XCC in per_xcc_pcs_data_t) */
    bool use_pm4_fallback;           // true if large-BAR not available

    /* Consumer thread for aggregated callback delivery */
    std::thread consumer_thread;            // Aggregates data and delivers callbacks
    std::mutex consumer_mutex;              // Protects consumer_cv, pending_flush_count, consumer_exit (for notify)
    std::condition_variable consumer_cv;    // Wakes consumer when XCC threads have new data
    std::atomic<bool> consumer_exit;        // Signal consumer thread to exit (atomic for lockless loop check)
    uint32_t pending_flush_count;           // How many XCCs have notified consumer (protected by consumer_mutex)
    std::mutex delivery_mutex;              // Serializes callback delivery (consumer vs Flush)

    pcs::PcsRuntime::PcSamplingSession* session;
  } pcs_data_t;
  /* PC Sampling fields - end */

  hsa_status_t UpdateTrapHandlerWithPCS(pcs_sampling_data_t* pcs_hosttrap_buffers,
                                        pcs_sampling_data_t* pcs_stochastic_buffers,
                                        uint32_t per_xcc_size);

  // @brief Per-XCC thread function (flushes device->host only, notifies consumer)
  void PcSamplingThreadPerXCC(pcs_data_t& pcs_data, uint32_t xcc_id, const char* thread_name);

  // @brief Consumer thread function (aggregates data and delivers callbacks)
  void PcSamplingConsumerThread(pcs_data_t& pcs_data);

  // @brief Deliver aggregated samples when threshold reached
  void PcSamplingDeliverAggregatedSamples(pcs_data_t& pcs_data,
                                          pcs::PcsRuntime::PcSamplingSession& session);

  // @brief Flush device buffers for per-XCC PC sampling architecture (CPU atomic path)
  hsa_status_t PcSamplingFlushDeviceBuffersPerXCC(pcs_data_t* pcs_data,
                                                  pcs::PcsRuntime::PcSamplingSession& session,
                                                  uint32_t xcc_id);

  // @brief Flush device buffers using PM4 commands on the command processor (fallback for non-large-BAR systems)
  hsa_status_t PcSamplingFlushDeviceBuffersPerXCC_PM4(pcs_data_t* pcs_data,
                                                      pcs::PcsRuntime::PcSamplingSession& session,
                                                      uint32_t xcc_id);

  // @brief device handle
  amdgpu_device_handle ldrm_dev_;
  HsaAMDGPUDeviceHandle libthunk_dev_;

  // Check if SDMA engine by ID is free
  bool DmaEngineIsFree(uint32_t engine_id);

  std::map<uint64_t,unsigned int> gang_peers_info_;

  std::map<uint64_t, uint32_t> rec_sdma_eng_id_peers_info_;

  bool uses_rec_sdma_eng_id_mask_;
  bool rec_sdma_eng_override_;

  //!< True when SDMA copies go through the native WDDM SDMA user queue.
  bool sdma_native_;

  // Round-robin index for assigning engines to user-created SDMA queues
  // (hsa_amd_queue_create) that request automatic engine selection.
  std::atomic<uint32_t> sdma_user_queue_rr_index_{0};

  // structure for host trap sampling
  pcs_data_t pcs_hosttrap_data_;

  // structure for stochastic sampling
  pcs_data_t pcs_stochastic_data_;

  // Serializes PM4 submit-and-wait sequences on queues_[QueuePCSampling].
  // AqlQueue::ExecutePM4 stages commands in a single per-queue indirect buffer that it
  // reuses as soon as it returns, so only one asynchronous PM4 submission may be in
  // flight on that queue at a time. The per-XCC flush threads and PcSamplingFlush all
  // share the queue, as do the hosttrap and stochastic sessions.
  // Lock order: host_buffer_mutex -> pcs_pm4_mutex_.
  std::mutex pcs_pm4_mutex_;

  /// @brief XGMI CPU<->GPU
  bool xgmi_cpu_gpu_;
  /// @brief Is PCIe large BAR enabled.
  bool large_bar_enabled_;

  // Native support (gfx12.5), set at construction and never written later. CP firmware support
  // comes from CpFirmwareCaps(); ExtendedAqlDispatchSupported() combines the two.
  bool extended_aql_dispatch_supported_;

  /* Workgroup Cluster Parameters */
  bool workgroup_clusters_supported_;
  hsa_amd_dim3_t kern_cluster_max_dim_;
  hsa_amd_dim3_t cluster_max_dim_;

  size_t max_wave_scratch_;

  size_t persisting_l2_cache_size_;

  std::atomic<bool> accelerator_ready_{false};

  DISALLOW_COPY_AND_ASSIGN(GpuAgent);
};

}  // namespace amd
}  // namespace rocr

#endif  // header guard
