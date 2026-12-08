////////////////////////////////////////////////////////////////////////////////
//
// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: NCSA
//
////////////////////////////////////////////////////////////////////////////////

#ifndef HSA_RUNTIME_CORE_INC_AMD_DRM_DRIVER_H_
#define HSA_RUNTIME_CORE_INC_AMD_DRM_DRIVER_H_

#include <mutex>
#include <unordered_map>
#include <vector>

#include <amdgpu.h>
#include <hsakmt/drm/amdgpu_drm.h>

#include "core/inc/amd_kfd_driver.h"
#include "core/inc/runtime.h"

namespace rocr {

namespace core {

class Queue;

}

namespace AMD {
  class GpuAgent;

  // Type definitions for doorbell

  // Max number of doorbell per process
  constexpr uint32_t DOORBELL_PER_PROCESS = 1024;

  // Doorbell memory size
  constexpr uint32_t DOORBELL_SIZE = 8 * DOORBELL_PER_PROCESS;

  // Number of doorbells per page
  constexpr uint32_t DOORBELL_PER_PAGE = 4096 / 8;

  // Size in bits of each element in bitmap
  constexpr uint32_t DOORBELL_BITMAP_BIT_SIZE = 8 * sizeof(uint64_t);

  // Number of elements in doorbell bitmap
  constexpr uint32_t DOORBELL_BITMAP_COUNT = DOORBELL_PER_PROCESS / DOORBELL_BITMAP_BIT_SIZE;

  // Maximum number of doorbell ranges per queue type
  constexpr uint32_t MAX_RANGES_PER_QUEUE_TYPE = 2;

/// @brief AMD Kernel Fusion Driver (KFD) for AMD GPU and CPU agents.
///
/// @details The user-mode driver into the Linux KFD for AMD GPU and CPU HSA
/// agents. Provides APIs for the ROCr core to discover the topology produced
/// by the KFD, allocate memory out of the KFD, manage DMA bufs, allocate queues,
/// and more.
class DrmDriver final : public KfdDriver {
public:
  typedef enum {
    AQL_QUEUE = 0,
    SDMA_QUEUE = 1,
    MAX_QUEUE_TYPE
  } queue_type;

  typedef struct doorbell_info_s {
    // Doorbell BO handle - to manage doorbell memory
    amdgpu_bo_handle doorbell_bo_handle;
    // Doorbell handle to pass to libdrm for queue creation
    __u32 doorbell_handle;
    // CPU virtual pointer for doorbell memory
    uint64_t *doorbellCpuPtr;
    // Bitmap for doorbell offset allocation
    uint64_t doorbell_bitmap[DOORBELL_BITMAP_COUNT];

    struct {
      uint32_t start;
      uint32_t end;
    } ranges[MAX_QUEUE_TYPE][MAX_RANGES_PER_QUEUE_TYPE];
  } doorbell_info_t;


  // Class containing queue creation input parameters for DRM interface
  class CreateQueueInParams {
  public:
    GpuAgent  &gpu_agent;
    queue_type type;
    void      *ring_buf;
    uint32_t   ring_buf_size;
    uint64_t  rptr_addr;
    uint64_t  wptr_addr;
    uint64_t  extra_va;      // Compute: EOP va, SDMA: CSA va
    uint64_t  cwsr_va;       // Compute: CWSR buffer va
    uint32_t  cwsr_size;     // Compute: CWSR buffer size

    CreateQueueInParams(GpuAgent &gpu_agent, queue_type type, void *ring_buf, uint32_t ring_buf_size, uint64_t rptr_addr, uint64_t wptr_addr, uint64_t extra_va, uint64_t cwsr_va = 0, uint32_t cwsr_size = 0) : gpu_agent(gpu_agent), type(type), ring_buf(ring_buf), ring_buf_size(ring_buf_size), rptr_addr(rptr_addr), wptr_addr(wptr_addr), extra_va(extra_va), cwsr_va(cwsr_va), cwsr_size(cwsr_size) { }
  };

  // Class containing queue creation output parameters for DRM interface
  class CreateQueueOutParams {
  public:
    uint32_t  queue_id;
    uint32_t  doorbell_offset;
    uint64_t *doorbell_ptr;
    CreateQueueOutParams() : queue_id(0), doorbell_offset(0), doorbell_ptr(nullptr) { }
  };

  // Class containing queue destruction input parameters for DRM interface
  class DestroyQueueInParams {
  public:
    GpuAgent &gpu_agent;
    uint32_t  queue_id;
    uint32_t  doorbell_offset;
    DestroyQueueInParams(GpuAgent &gpu_agent, uint32_t queue_id, uint32_t doorbell_offset) : gpu_agent(gpu_agent), queue_id(queue_id), doorbell_offset(doorbell_offset) { }
  };

  // Class containing queue modification input parameters for DRM interface
  class ModifyQueueInParams {
  public:
    GpuAgent  &gpu_agent;
    uint32_t   queue_id;
    queue_type type;
    void      *ring_buf;
    uint32_t   ring_buf_size;
    uint64_t   rptr_addr;
    uint64_t   wptr_addr;
    uint64_t   extra_va;  // Compute: EOP va

    // Optional modification parameters (use nullptr/0 to skip)
    uint32_t  *cu_mask;
    uint32_t   cu_mask_count;
    uint32_t   queue_percentage;
    uint32_t   hqd_queue_priority;
    uint32_t   pm4_target_xcc;

    ModifyQueueInParams(GpuAgent &gpu_agent, uint32_t queue_id,
                        queue_type type, void *ring_buf,
                        uint32_t ring_buf_size, uint64_t rptr_addr,
                        uint64_t wptr_addr, uint64_t extra_va)
      : gpu_agent(gpu_agent), queue_id(queue_id), type(type),
        ring_buf(ring_buf), ring_buf_size(ring_buf_size),
        rptr_addr(rptr_addr), wptr_addr(wptr_addr),
        extra_va(extra_va), cu_mask(nullptr), cu_mask_count(0),
        // queue_percentage defaults to 100 (fully scheduled). A MODIFY that
        // leaves this at 0 tells MES the queue is 0%-scheduled, i.e. suspended,
        // which silently stops dispatch. Callers that intend to suspend set it
        // to 0 explicitly (see AqlQueue suspend/resume).
        queue_percentage(100), hqd_queue_priority(0),
        pm4_target_xcc(0) { }
  };

  DrmDriver(std::string devnode_name);

  /// @brief Determine if should use DRM driver interface.
  ///
  /// @param[out] Driver object for the DRM interface.
  /// @return HSA_STATUS_SUCCESS if driver found and opened.
  /// @return HSA_STATUS_ERROR if unable to find or open DRM driver.
  static hsa_status_t DiscoverDriver(std::unique_ptr<core::Driver>& driver);

  hsa_status_t Init() override;

  hsa_status_t CreateQueue(const CreateQueueInParams *queueIn, CreateQueueOutParams *queueOut);
  hsa_status_t DestroyQueue(const DestroyQueueInParams *queueIn);
  hsa_status_t ModifyQueue(const ModifyQueueInParams *queueIn);
  hsa_status_t UpdateQueue(HSA_QUEUEID queue_id, uint32_t queue_pct,
                           HSA::hsa_amd_queue_priority_internal_t priority, void* queue_addr,
                           uint64_t queue_size_bytes, HsaEvent* event) const override;
  hsa_status_t SetQueueCUMask(HSA_QUEUEID queue_id, uint32_t cu_mask_count,
                              uint32_t* queue_cu_mask) const override;
  hsa_status_t AllocQueueGWS(HSA_QUEUEID queue_id, uint32_t num_gws,
                             uint32_t* first_gws) const override;
  hsa_status_t SetTrapHandler(uint32_t node_id, const void* base, uint64_t base_size,
                              const void* buffer_base, uint64_t buffer_base_size) const override;

  hsa_status_t QueryPointerInfo(const void* ptr, const core::MemoryRegion* region,
                                core::MemoryRegion::AllocateFlags alloc_flags,
                                const core::DriverMemoryHandle* handle,
                                HsaPointerInfo* info) const override;

  hsa_status_t MakeMemoryResident(const void* mem, size_t size, uint64_t* alternate_va,
                                  const HsaMemFlags* mem_flags = nullptr,
                                  uint32_t num_nodes = 0,
                                  const uint32_t* nodes = nullptr) const override;
  hsa_status_t MakeMemoryUnresident(const void* mem) const override;

  // Legacy DestroyQueue signature for backward compatibility
  hsa_status_t DestroyQueue(HSA_QUEUEID queue_id) const override;

  void ReleaseResources(core::Agent &agent) override;

  /// @brief Get hardware-specific parameters for user queue.
  ///
  /// @param [in] agent  The agent doing the request.
  /// @param [in] type   The type of queue for the request.
  /// @param[out] info   A non-NULL pointer where the information requested will be stored.
  hsa_status_t GetUserQueueMetadata(core::Agent &agent, queue_type type, struct drm_amdgpu_info_uq_metadata *info);

  /// @brief Query CWSR (compute wave save/restore) sizing for an agent.
  /// @param[in]  agent  The GPU agent to query.
  /// @param[out] info   A non-NULL pointer where the CWSR sizing will be stored.
  hsa_status_t QueryCwsrInfo(core::Agent &agent, struct drm_amdgpu_info_cwsr *info);

  /// @brief Map HSA queue priority to hardware queue priority
  ///
  /// @param hsa_priority HSA priority value (range: -3 to +3)
  /// @return Hardware queue priority value (range: 0-15)
  ///
  /// @details Maps HSA_QUEUE_PRIORITY to hqd_queue_priority.
  /// Uses shared mapping from libhsakmt (hsaKmtMapPriorityToHw).
  /// HSA priorities: MINIMUM=-3, LOW=-2, BELOW_NORMAL=-1,
  ///                 NORMAL=0, ABOVE_NORMAL=+1, HIGH=+2,
  ///                 MAXIMUM=+3
  /// HW priorities: 0-15, higher values = higher priority
  static uint32_t MapHsaPriorityToHqd(
      HSA_QUEUE_PRIORITY hsa_priority);

  /// @brief DRM ("one svm one gpu") SVM backend overrides.
  hsa_status_t SvmSetAttr(void* base, size_t size,
                          const hsa_amd_svm_attribute_pair_t* attribs, size_t count) override;
  hsa_status_t SvmGetAttr(void* base, size_t size,
                          hsa_amd_svm_attribute_pair_t* attribs, size_t count) override;
  hsa_status_t SvmPrefetch(const core::Agent& dstAgent, void* base, size_t size) override;

  /// @brief Compute CWSR (Context Save/Restore) size when DRM ioctl fails.
  ///
  /// @param [in] gpu_agent The GPU agent for which to compute CWSR size.
  /// @param [out] cwsr_info Computed CWSR size information.
  /// @return HSA_STATUS_SUCCESS on success, error code on failure.
  ///
  /// @details Fallback calculation when amdgpu_query_cwsr_info fails.
  /// Uses GPU properties (CU count, SIMD count, etc.) to compute required
  /// context save area size. Matches thunk's update_ctx_save_restore_size logic.
  hsa_status_t ComputeCwsrSizeFallback(const GpuAgent& gpu_agent,
                                       struct drm_amdgpu_info_cwsr* cwsr_info) const;

  private:
  /// @brief Allocate (if needed) doorbell memory
  ///
  /// @param [in] agent  The agent doing the request.
  /// @return HSA_STATUS_SUCCESS on success, error code on failure.
  ///
  hsa_status_t AllocateDoorbellMemory(core::Agent &agent);

  ///
  /// @brief Free doorbell resources
  ///
  /// @param [in] agent  The agent doing the request.
  ///
  void FreeDoorbellMemory(core::Agent &agent);

  ///
  /// @brief Allocate doorbell offset
  ///
  /// @param [ in] agent            The agent doing the request.
  /// @param [ in] type             The type of queue that will use the doorbell.
  /// @param [out] doorbell_handle  Doorbell handle to pass to libdrm userq API.
  /// @param [out] doorbell_offset  Offset of doorbell within doorbell memory.
  /// @param [out] cpuPtr           CPU pointer to doorbell allocated for queue.
  ///
  /// @return HSA_STATUS_SUCCESS on success, error code on failure.
  ///
  /// @details
  ///    Note: This function will allocate doorbell memory if not already allocated.
  ///       @see AllocateDoorbellMemory
  ///
  hsa_status_t AllocateDoorbellOffset(core::Agent &agent, queue_type type, __u32 *doorbell_handle, uint32_t *offset, uint64_t **cpuPtr);

  ///
  /// @brief Free doorbell offset.
  ///
  /// @param [in] agent  The agent doing the request.
  /// @param [in] offset The doorbell offset to be released.
  ///
  /// @details Offset can be re-used by a new queue once this function is called.
  ///
  void FreeDoorbellOffset(core::Agent &agent, uint32_t offset);

  hsa_status_t AllocateMemory(const core::MemoryRegion& mem_region,
                              core::MemoryRegion::AllocateFlags alloc_flags, size_t size,
                              uint32_t agent_node_id,
                              core::DriverMemoryHandle* handle) override;

  hsa_status_t FreeMemory(const core::DriverMemoryHandle& handle) override;

  hsa_status_t RegisterMemory(void* ptr, uint64_t size,
                               HsaMemFlags mem_flags) const override;
  hsa_status_t DeregisterMemory(void* ptr) const override;

  /// @brief Store doorbell info state per agent.
  std::unordered_map<core::Agent *, doorbell_info_t *> db_info_by_agent;

  /// @brief Render-VM-mapped TMA buffer supplied to the CWSR L2 trap handler,
  /// per agent. Allocated lazily by SetTrapHandler when the runtime hands it a
  /// NULL TMA (exception-debugging path); freed in ReleaseResources. Mutable so
  /// the const SetTrapHandler override can cache it.
  ///
  /// Thread-safety: no lock needed. Every caller that reaches the null-TMA
  /// branch (the only branch that touches this map) is serialized:
  ///   - BindTrapHandler: called once per agent in the serial PostToolsInit
  ///     loop during single-threaded runtime init.
  ///   - UpdateTrapHandlerWithPCS (PCS enable/disable): always called under
  ///     PcsRuntime::pc_sampling_lock_, which serializes all PCS operations
  ///     globally — including across multiple agents. This holds for both the
  ///     current KFD path and when PCS support is added to the DRM path.
  ///   - ReleaseResources: called during single-threaded teardown.
  mutable std::unordered_map<core::Agent *, void *> trap_tma_by_agent_;

  // Cached at Init() time — true when HSA_DRM_DRIVER_ENABLED=1.
  // Avoids repeated flag().enable_drm_interface() lookups.
  bool drm_interface_enabled_ = false;

  struct DrmBoInfo {
    amdgpu_bo_handle bo;
    size_t size;
    HsaMemFlags flags;
    bool is_userptr = false;
    uint32_t registration_count = 0;
    uint64_t aligned_addr = 0;
    uint64_t aligned_size = 0;
    // Per-GPU state for mapped userptr BOs: node_id → imported BO handle.
    // The BO is exported as dmabuf from the creating device and imported on
    // each target device before VA mapping.
    std::unordered_map<uint32_t, amdgpu_bo_handle> mapped_gpu_bos;
  };

  /// @brief Maps allocation key → BO info for DRM allocations.
  /// For mapped allocations the key is the virtual address (fragment allocator
  /// convention: handle.handle == vaddr). For memory-only (NoAddress)
  /// allocations the key is the amdgpu_bo_handle pointer cast to uint64_t.
  /// Protected by vaddr_to_bo_mutex_.
  mutable std::unordered_map<uint64_t, DrmBoInfo> vaddr_to_bo_;
  mutable std::mutex vaddr_to_bo_mutex_;

};

} // namespace AMD
} // namespace rocr

#endif // header guard
