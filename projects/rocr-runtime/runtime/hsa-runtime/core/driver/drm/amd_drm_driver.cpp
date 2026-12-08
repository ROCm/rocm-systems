////////////////////////////////////////////////////////////////////////////////
//
// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: NCSA
//
////////////////////////////////////////////////////////////////////////////////

#include <cerrno>
#include <cstring>
#include <unistd.h>
#include <algorithm>
#include <sys/mman.h>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include <xf86drm.h>

#include "core/inc/amd_drm_driver.h"
#include "core/inc/amd_aql_queue.h"
#include "core/inc/amd_gpu_agent.h"
#include "core/inc/amd_memory_region.h"
#include "core/inc/exceptions.h"

namespace rocr {
namespace AMD {

namespace {

// Raw DRM-ioctl replacements for the UKI libdrm wrapper functions. Per the UKI
// direction ROCr no longer adds wrappers to libdrm; it issues the ioctls itself
// against its own kernel-mirrored UAPI (hsakmt/drm/amdgpu_drm.h). The DRM fd
// comes from libdrm's upstream amdgpu_device_get_fd().

uint64_t UserqMqdSize(uint32_t ip_type) {
  switch (ip_type) {
    case AMDGPU_HW_IP_GFX:     return sizeof(struct drm_amdgpu_userq_mqd_gfx11);
    case AMDGPU_HW_IP_DMA:     return sizeof(struct drm_amdgpu_userq_mqd_sdma_gfx11);
    case AMDGPU_HW_IP_COMPUTE: return sizeof(struct drm_amdgpu_userq_mqd_compute_gfx11);
    default:                   return 0;
  }
}

int DrmUserqCreate(amdgpu_device_handle dev, uint32_t ip_type,
                   uint32_t doorbell_handle, uint32_t doorbell_offset,
                   uint64_t queue_va, uint64_t queue_size,
                   uint64_t wptr_va, uint64_t rptr_va,
                   void* mqd_in, uint32_t flags, uint32_t* queue_id) {
  if (dev == nullptr) return -EINVAL;
  const uint64_t mqd_size = UserqMqdSize(ip_type);
  if (mqd_size == 0) return -EINVAL;

  union drm_amdgpu_userq userq;
  memset(&userq, 0, sizeof(userq));
  userq.in.op = AMDGPU_USERQ_OP_CREATE;
  userq.in.ip_type = ip_type;
  userq.in.doorbell_handle = doorbell_handle;
  userq.in.doorbell_offset = doorbell_offset;
  userq.in.queue_va = queue_va;
  userq.in.queue_size = queue_size;
  userq.in.wptr_va = wptr_va;
  userq.in.rptr_va = rptr_va;
  userq.in.mqd = reinterpret_cast<uint64_t>(mqd_in);
  userq.in.mqd_size = mqd_size;
  userq.in.flags = flags;

  int ret = drmCommandWriteRead(amdgpu_device_get_fd(dev), DRM_AMDGPU_USERQ,
                                &userq, sizeof(userq));
  if (ret == 0) *queue_id = userq.out.queue_id;
  return ret;
}

int DrmUserqModify(amdgpu_device_handle dev, uint32_t ip_type, uint32_t queue_id,
                   uint64_t queue_va, uint64_t queue_size,
                   uint64_t wptr_va, uint64_t rptr_va, void* mqd_in) {
  if (dev == nullptr) return -EINVAL;
  const uint64_t mqd_size = UserqMqdSize(ip_type);
  if (mqd_size == 0) return -EINVAL;

  union drm_amdgpu_userq userq;
  memset(&userq, 0, sizeof(userq));
  userq.in.op = AMDGPU_USERQ_OP_MODIFY;
  userq.in.ip_type = ip_type;
  userq.in.queue_id = queue_id;
  userq.in.queue_va = queue_va;
  userq.in.queue_size = queue_size;
  userq.in.wptr_va = wptr_va;
  userq.in.rptr_va = rptr_va;
  userq.in.mqd = reinterpret_cast<uint64_t>(mqd_in);
  userq.in.mqd_size = mqd_size;

  return drmCommandWriteRead(amdgpu_device_get_fd(dev), DRM_AMDGPU_USERQ,
                             &userq, sizeof(userq));
}

int DrmUserqFree(amdgpu_device_handle dev, uint32_t queue_id) {
  union drm_amdgpu_userq userq;
  memset(&userq, 0, sizeof(userq));
  userq.in.op = AMDGPU_USERQ_OP_FREE;
  userq.in.queue_id = queue_id;
  return drmCommandWriteRead(amdgpu_device_get_fd(dev), DRM_AMDGPU_USERQ,
                             &userq, sizeof(userq));
}

// Returns 0 on success, or -1 with errno set (drmIoctl semantics), so callers
// can distinguish EOPNOTSUPP (CWSR L2 trap optional) from a hard failure.
int DrmCwsrSetL2Trap(amdgpu_device_handle dev, uint64_t tba_va, uint32_t tba_sz,
                     uint64_t tma_va, uint32_t tma_sz) {
  union drm_amdgpu_cwsr args;
  memset(&args, 0, sizeof(args));
  args.in.op = AMDGPU_CWSR_OP_SET_L2_TRAP;
  args.in.l2trap.tba_va = tba_va;
  args.in.l2trap.tba_sz = tba_sz;
  args.in.l2trap.tma_va = tma_va;
  args.in.l2trap.tma_sz = tma_sz;
  return drmIoctl(amdgpu_device_get_fd(dev), DRM_IOCTL_AMDGPU_CWSR, &args);
}

int DrmQueryInfo(amdgpu_device_handle dev, uint32_t query, uint32_t hw_ip_type,
                 uint32_t ip_instance, void* out, uint32_t out_size) {
  struct drm_amdgpu_info request;
  memset(&request, 0, sizeof(request));
  request.return_pointer = reinterpret_cast<uintptr_t>(out);
  request.return_size = out_size;
  request.query = query;
  request.query_hw_ip.type = hw_ip_type;
  request.query_hw_ip.ip_instance = ip_instance;
  return drmCommandWrite(amdgpu_device_get_fd(dev), DRM_AMDGPU_INFO,
                         &request, sizeof(request));
}

// Mirrors amdgpu_svm_{set,get,reset}_attr: page-align check + GEM_SVM ioctl,
// with the GET-path PREFERRED/PREFETCH location post-processing (SYSMEM->0).
int DrmSvmOp(amdgpu_device_handle dev, uint32_t op, uint64_t start, uint64_t size,
             uint32_t nattr, struct drm_amdgpu_svm_attribute* attrs) {
  const long page_size = sysconf(_SC_PAGESIZE);
  if (start == 0 || size == 0) return -EINVAL;
  if ((start & (page_size - 1)) || (size & (page_size - 1))) return -EINVAL;

  struct drm_amdgpu_gem_svm args;
  memset(&args, 0, sizeof(args));
  args.start_addr = start;
  args.size = size;
  args.operation = op;
  args.nattr = nattr;
  args.attrs_ptr = reinterpret_cast<uint64_t>(attrs);

  int r = drmCommandWriteRead(amdgpu_device_get_fd(dev), DRM_AMDGPU_GEM_SVM,
                              &args, sizeof(args));
  if (r) return r;

  if (op == AMDGPU_SVM_OP_GET_ATTR) {
    for (uint32_t i = 0; i < nattr; ++i) {
      if (attrs[i].type != AMDGPU_SVM_ATTR_PREFERRED_LOC &&
          attrs[i].type != AMDGPU_SVM_ATTR_PREFETCH_LOC)
        continue;
      if (attrs[i].value == AMDGPU_SVM_LOCATION_SYSMEM)
        attrs[i].value = 0;
      // UNDEFINED and GPU-id values pass through unchanged.
    }
  }
  return 0;
}

}  // namespace

DrmDriver::DrmDriver(std::string devnode_name)
    : KfdDriver(core::DriverType::DRM, std::move(devnode_name)) {}

hsa_status_t DrmDriver::Init() {
  hsa_status_t ret = KfdDriver::Init();
  if (ret != HSA_STATUS_SUCCESS)
    return ret;

  drm_interface_enabled_ =
      core::Runtime::runtime_singleton_->flag().enable_drm_interface();

  return HSA_STATUS_SUCCESS;
}

hsa_status_t DrmDriver::DiscoverDriver(std::unique_ptr<core::Driver>& driver) {
  auto tmp_driver = std::unique_ptr<core::Driver>(new DrmDriver("/dev/kfd"));

  if (core::Runtime::runtime_singleton_->flag().enable_drm()) {
    if (tmp_driver->Open() == HSA_STATUS_SUCCESS) {
      driver = std::move(tmp_driver);
      return HSA_STATUS_SUCCESS;
    }
  }

  return HSA_STATUS_ERROR;
}

hsa_status_t DrmDriver::CreateQueue(const CreateQueueInParams *queueIn, CreateQueueOutParams *queueOut) {
  if (!queueIn || !queueOut) {
    debug_print("queueIn or queueOut is NULL!\n");
    return HSA_STATUS_ERROR_INVALID_ARGUMENT;
  }

  auto * drmQueueIn = static_cast<const DrmDriver::CreateQueueInParams *>(queueIn);
  auto * drmQueueOut = static_cast<DrmDriver::CreateQueueOutParams *>(queueOut);

  GpuAgent & gpu_agent = const_cast<GpuAgent&>(drmQueueIn->gpu_agent);
  const queue_type type = drmQueueIn->type;

  void *mqd_in = NULL;
  uint32_t ip_type = 0;

  __u32 doorbell_handle = 0;
  __u32 doorbell_offset = 0;
  uint64_t *queueDoorbellPtr = NULL;
  __u32 queue_id = 0;
  __u32 flags = 0;

  assert(drmQueueIn);
  assert(drmQueueOut);

  // Struct used to pass some parameters for the queue
  struct drm_amdgpu_userq_mqd_compute_gfx11 compute_mqd = { 0 };
  struct drm_amdgpu_userq_mqd_sdma_gfx11 sdma_mqd = { 0 };

  if (type == AQL_QUEUE) {
    // For compute queues, CWSR size might need fallback calculation if not provided
    uint32_t cwsr_size = drmQueueIn->cwsr_size;
    uint64_t cwsr_va = drmQueueIn->cwsr_va;

    // If CWSR size is 0, it means the caller couldn't get it from kernel ioctl
    // Try fallback calculation
    if (cwsr_size == 0 && cwsr_va != 0) {
      struct drm_amdgpu_info_cwsr cwsr_info = {0};
      if (ComputeCwsrSizeFallback(gpu_agent, &cwsr_info) == HSA_STATUS_SUCCESS) {
        cwsr_size = cwsr_info.min_save_area_size;
      } else {
        debug_print("Failed to compute CWSR size fallback\n");
        return HSA_STATUS_ERROR_OUT_OF_RESOURCES;
      }
    }

    compute_mqd.eop_va = drmQueueIn->extra_va;
    compute_mqd.ctx_save_area_va = cwsr_va;
    compute_mqd.ctx_save_area_size = cwsr_size;
    // queue_percentage=0 means suspended (AMDGPU_USERQ_IS_ACTIVE checks > 0);
    // default to fully scheduled, matching ModifyQueueInParams.
    compute_mqd.queue_percentage = AMDGPU_USERQ_MAX_QUEUE_PERCENTAGE;
    mqd_in = &compute_mqd;
    // This is an HSA AQL queue — tell the kernel/MES to configure it in AQL mode.
    // Previously set SECURE (1<<2) which made MES treat it as a non-AQL (PM4) TMZ
    // queue; AQL packets then never executed → dispatch hang. AQL_COMPUTE is 1<<3.
    flags = AMDGPU_USERQ_CREATE_FLAGS_QUEUE_AQL_COMPUTE;
    ip_type = AMDGPU_HW_IP_COMPUTE;
  } else if (type == SDMA_QUEUE) {
    sdma_mqd.csa_va = drmQueueIn->extra_va;
    mqd_in = &sdma_mqd;
    flags = 0;
    ip_type = AMDGPU_HW_IP_DMA;
  } else {
    debug_print("Invalid queue type! (type: %u)\n", type);
    return HSA_STATUS_ERROR_INVALID_ARGUMENT;
  }
  if (AllocateDoorbellOffset(gpu_agent, type, &doorbell_handle, &doorbell_offset, &queueDoorbellPtr) != HSA_STATUS_SUCCESS) {
    debug_print("Failed to allocate doorbell offset!\n");
    return HSA_STATUS_ERROR_OUT_OF_RESOURCES;
  }

  int result = DrmUserqCreate(gpu_agent.libDrmDev(),
                              ip_type,
                              doorbell_handle,
                              doorbell_offset,
                              (uint64_t) drmQueueIn->ring_buf,
                              drmQueueIn->ring_buf_size,
                              drmQueueIn->wptr_addr,
                              drmQueueIn->rptr_addr,
                              mqd_in,
                              flags,
                              &queue_id);

  if (result != 0) {
    debug_print("Failed to create user queue! Error code: %d (%s)\n", result, strerror(-result));
    FreeDoorbellOffset(gpu_agent, doorbell_offset);
    return HSA_STATUS_ERROR;
  }

  // Success, fill out result paramaters
  drmQueueOut->queue_id = queue_id;
  drmQueueOut->doorbell_ptr = queueDoorbellPtr;
  drmQueueOut->doorbell_offset = doorbell_offset;

  return HSA_STATUS_SUCCESS;
}

hsa_status_t DrmDriver::DestroyQueue(const DestroyQueueInParams *queueIn) {
  if (!queueIn) {
    debug_print("queueIn is NULL!\n");
    return HSA_STATUS_ERROR_INVALID_ARGUMENT;
  }

  auto * drmQueueIn = static_cast<const DrmDriver::DestroyQueueInParams *>(queueIn);

  FreeDoorbellOffset(drmQueueIn->gpu_agent, drmQueueIn->doorbell_offset);

  if (DrmUserqFree(drmQueueIn->gpu_agent.libDrmDev(), drmQueueIn->queue_id) != 0) {
    debug_print("Failed to free userqueue!\n");
    return HSA_STATUS_ERROR;
  }

  return HSA_STATUS_SUCCESS;
}

hsa_status_t DrmDriver::ModifyQueue(const ModifyQueueInParams *queueIn) {
  if (!queueIn) {
    debug_print("DrmDriver::ModifyQueue(); queueIn is NULL!\n");
    return HSA_STATUS_ERROR_INVALID_ARGUMENT;
  }

  auto * drmQueueIn = static_cast<const DrmDriver::ModifyQueueInParams *>(queueIn);

  GpuAgent & gpu_agent = const_cast<GpuAgent&>(drmQueueIn->gpu_agent);
  const queue_type type = drmQueueIn->type;

  void *mqd_in = NULL;
  uint32_t ip_type = 0;

  // Struct used to pass modification parameters for the queue
  struct drm_amdgpu_userq_mqd_compute_gfx11 compute_mqd = { 0 };

  if (type != AQL_QUEUE) {
    debug_print("Only AQL queues can be modified (type: %u)\n", type);
    return HSA_STATUS_ERROR_INVALID_ARGUMENT;
  }

  compute_mqd.eop_va = drmQueueIn->extra_va;

  // Set optional modification parameters if provided
  if (drmQueueIn->cu_mask && drmQueueIn->cu_mask_count > 0) {
    compute_mqd.cu_mask_ptr = (uint64_t)drmQueueIn->cu_mask;
    compute_mqd.cu_mask_count = drmQueueIn->cu_mask_count;
  }

  compute_mqd.queue_percentage = drmQueueIn->queue_percentage;
  compute_mqd.hqd_queue_priority = drmQueueIn->hqd_queue_priority;
  compute_mqd.pm4_target_xcc = drmQueueIn->pm4_target_xcc;

  mqd_in = &compute_mqd;
  ip_type = AMDGPU_HW_IP_COMPUTE;

  int result = DrmUserqModify(gpu_agent.libDrmDev(),
                              ip_type,
                              drmQueueIn->queue_id,
                              (uint64_t)drmQueueIn->ring_buf,
                              drmQueueIn->ring_buf_size,
                              drmQueueIn->wptr_addr,
                              drmQueueIn->rptr_addr,
                              mqd_in);

  if (result != 0) {
    debug_print("Failed to modify user queue!\n");
    return HSA_STATUS_ERROR;
  }

  return HSA_STATUS_SUCCESS;
}

void DrmDriver::ReleaseResources(core::Agent &agent) {
  FreeDoorbellMemory(agent);

  auto it = trap_tma_by_agent_.find(&agent);
  if (it != trap_tma_by_agent_.end()) {
    if (it->second != nullptr)
      static_cast<GpuAgent&>(agent).system_deallocator()(it->second);
    trap_tma_by_agent_.erase(it);
  }
}

hsa_status_t DrmDriver::AllocateDoorbellMemory(core::Agent &agent) {
  auto &gpu_agent = static_cast<GpuAgent &>(agent);

  /*
   * Doorbell memory is allocated per process.
   *
   * Allocation is done with a lazy approach, it will be done only when first queue is created.
   *
   */
  if (!db_info_by_agent[&agent]) {
    struct amdgpu_bo_alloc_request req = {0};
    amdgpu_bo_handle buf_bo_handle = { 0 };
    __u32 buf_handle = 0;
    uint64_t *cpuPtr = NULL;

    // Numbers are hardcoded for now, this will be replaced with INFO ioctl once it is available.
    const uint32_t first_non_cp = 0x100;
    const uint32_t last_non_cp = 0x190;
    const uint32_t first_sdma = 0x100;
    const uint32_t last_sdma = 0x100 + 10 * 2 - 1;

    req.alloc_size = DOORBELL_SIZE;
    req.preferred_heap =  AMDGPU_GEM_DOMAIN_DOORBELL;

    if (amdgpu_bo_alloc(gpu_agent.libDrmDev(), &req, &buf_bo_handle) != 0)
    {
      debug_print("Failed to allocate doorbell memory!\n");
      return HSA_STATUS_ERROR;
    }

    if (amdgpu_bo_cpu_map(buf_bo_handle, (void **) &cpuPtr) != 0)
    {
      debug_print("Failed to cpu map doorbell memory!\n");
      amdgpu_bo_free(buf_bo_handle);
      return HSA_STATUS_ERROR;
    }

    if (amdgpu_bo_export(buf_bo_handle, amdgpu_bo_handle_type_kms, &buf_handle) != 0)
    {
      debug_print("amdgpu_bo_export failed!\n");

      amdgpu_bo_cpu_unmap(buf_bo_handle);
      amdgpu_bo_free(buf_bo_handle);
      return HSA_STATUS_ERROR;
    }

    // success, create object and setup all fields.
    doorbell_info_t *db_info = new doorbell_info_t;
    memset(db_info, 0, sizeof(*db_info));
    db_info->doorbell_bo_handle = buf_bo_handle;
    db_info->doorbell_handle = buf_handle;
    db_info->doorbellCpuPtr = cpuPtr;
    db_info_by_agent[&agent] = db_info;

    db_info->ranges[AQL_QUEUE][0] = { 0, first_non_cp - 1 };
    db_info->ranges[AQL_QUEUE][1] = { last_non_cp + 1, DOORBELL_PER_PAGE - 1};
    db_info->ranges[SDMA_QUEUE][0] = { first_sdma, last_sdma };
    db_info->ranges[SDMA_QUEUE][1] = { 1, 0 };  // using (start > end) to indicate empty range

  }

  return HSA_STATUS_SUCCESS;
}

void DrmDriver::FreeDoorbellMemory(core::Agent &agent) {
  doorbell_info_t *db_info = db_info_by_agent[&agent];

  if (db_info) {
    if (db_info->doorbellCpuPtr) {
      amdgpu_bo_cpu_unmap(db_info->doorbell_bo_handle);
      db_info->doorbellCpuPtr = NULL;
    }

    if (db_info->doorbell_handle)
    {
      amdgpu_bo_free(db_info->doorbell_bo_handle);
      db_info->doorbell_handle = 0;
    }

    db_info_by_agent.erase(&agent);
    delete db_info;
  }
}

hsa_status_t DrmDriver::AllocateDoorbellOffset(core::Agent &agent, queue_type type, __u32 *doorbell_handle, uint32_t *offset, uint64_t **cpuPtr) {
  doorbell_info_t *db_info = db_info_by_agent[&agent];

  if (!db_info) {
    hsa_status_t ret = AllocateDoorbellMemory(agent);
    if (ret == HSA_STATUS_SUCCESS) {
      db_info = db_info_by_agent[&agent];
    } else {
      return ret;
    }
  }

  assert(db_info);
  assert(db_info->doorbell_handle);
  assert(db_info->doorbellCpuPtr);
  assert((type == AQL_QUEUE) || (type == SDMA_QUEUE));

  /*
   * Each page has a range reserved for SDMA and other non-CP engines.
   * The range is the same on each page.
   * We currently have only 2 pages of doorbell per process, code is however written
   * to be general and to work if number of pages is increased.
   *
   */
  for (uint32_t page = 0; page < (DOORBELL_PER_PROCESS / DOORBELL_PER_PAGE); page++) {
    for (uint32_t r = 0; r < MAX_RANGES_PER_QUEUE_TYPE; r++) {
      const uint32_t start = db_info->ranges[type][r].start + page * DOORBELL_PER_PAGE;
      const uint32_t end = db_info->ranges[type][r].end + page * DOORBELL_PER_PAGE;

      assert(start < DOORBELL_PER_PROCESS);
      assert(end < DOORBELL_PER_PROCESS);

      for (int i = start; i < end; i++) {
        if ((db_info->doorbell_bitmap[i / DOORBELL_BITMAP_BIT_SIZE] & (1 << (i % DOORBELL_BITMAP_BIT_SIZE))) == 0) {
          db_info->doorbell_bitmap[i / DOORBELL_BITMAP_BIT_SIZE] |= (1 << (i % DOORBELL_BITMAP_BIT_SIZE));

          *doorbell_handle = db_info->doorbell_handle;
          *offset = i;
          *cpuPtr = &db_info->doorbellCpuPtr[i];
          return HSA_STATUS_SUCCESS;
        }
      }
    }
  }

  debug_warning("Exceeded available doorbells for process!\n");
  return HSA_STATUS_ERROR_OUT_OF_RESOURCES;
}

void DrmDriver::FreeDoorbellOffset(core::Agent &agent, uint32_t offset) {
  doorbell_info_t *db_info = db_info_by_agent[&agent];

  if (offset < DOORBELL_PER_PROCESS)
    db_info->doorbell_bitmap[offset / DOORBELL_BITMAP_BIT_SIZE] &= ~(1 << (offset % DOORBELL_BITMAP_BIT_SIZE));
  else
    assert(false && "Invalid offset");
}

hsa_status_t DrmDriver::GetUserQueueMetadata(core::Agent &agent, queue_type type, struct drm_amdgpu_info_uq_metadata *info) {
  if (!info)
    return HSA_STATUS_ERROR_INVALID_ARGUMENT;

  GpuAgent &gpu_agent = static_cast<GpuAgent &>(agent);
  uint32_t ip_type = 0;

  if (type == AQL_QUEUE) {
    ip_type = AMDGPU_HW_IP_COMPUTE;
  } else if (type == SDMA_QUEUE) {
    ip_type = AMDGPU_HW_IP_DMA;
  } else {
    debug_print("Invalid queue type! (type: %u)\n", type);
    return HSA_STATUS_ERROR_INVALID_ARGUMENT;
  }

  int result = DrmQueryInfo(gpu_agent.libDrmDev(), AMDGPU_INFO_UQ_FW_AREAS, ip_type, 0,
                            info, sizeof(*info));

  return (result == 0) ? HSA_STATUS_SUCCESS : HSA_STATUS_ERROR;
}

hsa_status_t DrmDriver::QueryCwsrInfo(core::Agent &agent, struct drm_amdgpu_info_cwsr *info) {
  if (!info)
    return HSA_STATUS_ERROR_INVALID_ARGUMENT;

  GpuAgent &gpu_agent = static_cast<GpuAgent &>(agent);
  int result = DrmQueryInfo(gpu_agent.libDrmDev(), AMDGPU_INFO_CWSR, 0, 0, info, sizeof(*info));

  return (result == 0) ? HSA_STATUS_SUCCESS : HSA_STATUS_ERROR;
}

uint32_t DrmDriver::MapHsaPriorityToHqd(HSA_QUEUE_PRIORITY hsa_priority) {
  // Use the shared priority mapping from libhsakmt
  // Maps HSA_QUEUE_PRIORITY (-3 to +3) to hardware priority (0-15)
  // Mapping: -3→0, -2→3, -1→5, 0→7, +1→9, +2→11, +3→15
  return hsaKmtMapPriorityToHw(hsa_priority);
}

// KFD fallback implementations - used when DRM queue creation falls back to KFD.
hsa_status_t DrmDriver::UpdateQueue(HSA_QUEUEID queue_id, uint32_t queue_pct,
                                    HSA::hsa_amd_queue_priority_internal_t priority, void* queue_addr,
                                    uint64_t queue_size_bytes, HsaEvent* event) const {
  // Delegate to KFD for queues created via KFD fallback when DRM is unsupported on this GPU.
  if (HSAKMT_CALL(hsaKmtUpdateQueue(queue_id, queue_pct, (HSA_QUEUE_PRIORITY)priority,
                                    queue_addr, queue_size_bytes, event)) != HSAKMT_STATUS_SUCCESS) {
    return HSA_STATUS_ERROR;
  }
  return HSA_STATUS_SUCCESS;
}

hsa_status_t DrmDriver::SetQueueCUMask(HSA_QUEUEID queue_id, uint32_t cu_mask_count,
                                       uint32_t* queue_cu_mask) const {
  // Delegate to KFD for queues created via KFD fallback when DRM is unsupported on this GPU.
  if (HSAKMT_CALL(hsaKmtSetQueueCUMask(queue_id, cu_mask_count, queue_cu_mask)) != HSAKMT_STATUS_SUCCESS) {
    return HSA_STATUS_ERROR;
  }
  return HSA_STATUS_SUCCESS;
}

hsa_status_t DrmDriver::AllocQueueGWS(HSA_QUEUEID queue_id, uint32_t num_gws,
                                      uint32_t* first_gws) const {
  // Stub: GWS (Global Wave Sync) allocation not yet supported in DRM mode
  // May require new kernel ioctl support
  return HSA_STATUS_ERROR_INVALID_ARGUMENT;
}

hsa_status_t DrmDriver::SetTrapHandler(uint32_t node_id, const void* base, uint64_t base_size,
                                       const void* buffer_base, uint64_t buffer_base_size) const {
  // On the DRM/UKI path the kernel installs the first-level CWSR trap handler
  // itself at KMS open; userspace only installs the level-2 handler via the CWSR
  // ioctl. Route to libdrm instead of the KFD path inherited from KfdDriver.
  //
  // The kernel validates that both the trap-handler code (TBA) and the trap
  // memory buffer (TMA) are GPU virtual addresses mapped in this device's render
  // VM. The TBA (trap_code_buf_) already satisfies this: it is allocated
  // executable and is therefore GPU-resident with a render-VM bo_va mapping.
  // The TMA is the problem on the exception-debugging path, where the generic
  // code passes a NULL TMA (the KFD path lets the kernel manage that buffer
  // internally, but the DRM path requires userspace to supply one). Substitute a
  // zeroed, render-VM-mapped TMA. Plain kernarg memory does not get a render-VM
  // bo_va mapping, so allocate from the executable system pool (same property
  // that makes the TBA valid).
  core::Agent* agent = core::Runtime::runtime_singleton_->agent_by_nodeid(node_id);
  if (agent == nullptr || agent->device_type() != core::Agent::kAmdGpuDevice) {
    return HSA_STATUS_ERROR_INVALID_AGENT;
  }

  GpuAgent* gpuAgent = static_cast<GpuAgent*>(agent);
  amdgpu_device_handle dev = gpuAgent->libDrmDev();

  uint64_t tma_va = reinterpret_cast<uint64_t>(buffer_base);
  uint64_t tma_size = buffer_base_size;
  if (buffer_base == nullptr || buffer_base_size == 0) {
    constexpr size_t kDrmTrapTmaSize = 0x1000;
    void*& tma = trap_tma_by_agent_[agent];
    if (tma == nullptr) {
      tma = gpuAgent->system_allocator()(kDrmTrapTmaSize, 0x1000,
                      core::MemoryRegion::AllocateExecutable |
                      core::MemoryRegion::AllocateExecutableBlitKernelObject);
      if (tma == nullptr) {
        trap_tma_by_agent_.erase(agent);
        debug_print(
              "DrmDriver::SetTrapHandler: render-VM TMA allocation failed\n");
        return HSA_STATUS_ERROR_OUT_OF_RESOURCES;
      }
      memset(tma, 0, kDrmTrapTmaSize);
    }
    tma_va = reinterpret_cast<uint64_t>(tma);
    tma_size = kDrmTrapTmaSize;
  }

  int result = DrmCwsrSetL2Trap(
                                            dev,
                                            reinterpret_cast<uint64_t>(base),
                                            static_cast<uint32_t>(base_size),
                                            tma_va, static_cast<uint32_t>(tma_size));
  if (result == 0)
    return HSA_STATUS_SUCCESS;

  const int err = errno;
  // The level-2 trap handler is genuinely optional only when the kernel has no
  // per-file CWSR object (user queues disabled): the kernel installs the
  // first-level handler itself and reports EOPNOTSUPP. Treat that as non-fatal.
  //
  // Do NOT swallow EINVAL. On this ioctl EINVAL means the kernel's
  // amdgpu_cwsr_validate_user_addr() could not find the TBA/TMA in this
  // process's DRM render VM (amdgpu_vm_bo_lookup_mapping failed) -- i.e. the
  // trap buffer is not mapped where the kernel expects. That is a real
  // VM-mapping bug, not a "feature absent" condition, so surface it.
  if (err == EOPNOTSUPP) {
    debug_print("DrmDriver::SetTrapHandler: CWSR L2 trap handler unavailable "
                "(EOPNOTSUPP); continuing without it\n");
    return HSA_STATUS_SUCCESS;
  }
  debug_print("DrmCwsrSetL2Trap failed: %d (errno %d)\n", result, err);
  return HSA_STATUS_ERROR;
}

// Legacy DestroyQueue: used for KFD-created queues when DRM queue creation falls back to KFD.
hsa_status_t DrmDriver::DestroyQueue(HSA_QUEUEID queue_id) const {
  if (HSAKMT_CALL(hsaKmtDestroyQueue(queue_id)) != HSAKMT_STATUS_SUCCESS) {
    return HSA_STATUS_ERROR;
  }
  return HSA_STATUS_SUCCESS;
}

namespace {

// Boolean DRM SVM attributes occupy the contiguous enum range
// [AMDGPU_SVM_ATTR_HOST_ACCESS, AMDGPU_SVM_ATTR_GPU_READ_MOSTLY]. Their enum
// values double as bit positions in the set/clear masks used below.
constexpr uint32_t kFirstDrmBoolAttr = AMDGPU_SVM_ATTR_HOST_ACCESS;
constexpr uint32_t kLastDrmBoolAttr = AMDGPU_SVM_ATTR_GPU_READ_MOSTLY;

// Guard against UB if DRM enum grows past 31 (shift would overflow uint32_t).
static_assert(kLastDrmBoolAttr < 32,
              "DRM boolean attributes exceed 32; DrmFlagBit would overflow");

constexpr uint32_t DrmFlagBit(uint32_t drm_attr) { return 1u << drm_attr; }

// Boolean DRM SVM attributes that SvmGetAttr can read back. AMDGPU_SVM_ATTR_GPU_EXEC
// is settable but not reported, so it is intentionally omitted.
constexpr uint32_t kReportedDrmFlags[] = {
    AMDGPU_SVM_ATTR_HOST_ACCESS,  AMDGPU_SVM_ATTR_COHERENT,
    AMDGPU_SVM_ATTR_EXT_COHERENT, AMDGPU_SVM_ATTR_HIVE_LOCAL,
    AMDGPU_SVM_ATTR_GPU_RO,       AMDGPU_SVM_ATTR_GPU_READ_MOSTLY,
};

// SVM location value meaning "this GPU/VRAM". The kernel's SVM model is one
// context per device, so it only distinguishes SYSMEM(0), UNDEFINED(0xffffffff),
// and "any other value => the device that received the ioctl".
constexpr uint32_t kSvmLocationThisGpu = 1u;

}  // namespace

hsa_status_t DrmDriver::SvmSetAttr(void* base, size_t size,
                                   const hsa_amd_svm_attribute_pair_t* attribs, size_t count) {
  const auto& gpu_agents = core::Runtime::runtime_singleton_->gpu_agents();

  if (gpu_agents.empty())
    return HSA_STATUS_ERROR;

  // if count is 0, reset all attributes to default values
  if (count == 0) {
    for (core::Agent* agent : gpu_agents) {
      amdgpu_device_handle dev = static_cast<GpuAgent*>(agent)->libDrmDev();
      if (dev == nullptr)
        continue;
      if (DrmSvmOp(dev, AMDGPU_SVM_OP_RESET_ATTR, reinterpret_cast<uint64_t>(base), size, 0,
                   nullptr))
        return HSA_STATUS_ERROR;
    }
    return HSA_STATUS_SUCCESS;
  }

  std::vector<drm_amdgpu_svm_attribute> common;
  std::unordered_map<core::Agent*, std::vector<drm_amdgpu_svm_attribute>> per_device;
  // Bitmasks of boolean DRM attributes to set (=1) or clear (=0), indexed by
  // the DRM attribute enum value (see DrmFlagBit).
  uint32_t set_mask = 0, clr_mask = 0;

  SvmAttrParser parser("DrmDriver::SvmSetAttr");

  // Route an access policy for a specific agent to that GPU's context.
  auto PushAccess = [&](core::Agent* agent, uint32_t policy) {
    per_device[agent].push_back({AMDGPU_SVM_ATTR_ACCESS, policy});
  };

  for (size_t i = 0; i < count; ++i) {
    const auto attrib = attribs[i].attribute;
    const auto value = attribs[i].value;

    switch (attrib) {
      case HSA_AMD_SVM_ATTRIB_GLOBAL_FLAG: {
        parser.CheckOnce(attrib);
        switch (value) {
          case HSA_AMD_SVM_GLOBAL_FLAG_FINE_GRAINED:
            set_mask |= DrmFlagBit(AMDGPU_SVM_ATTR_COHERENT);
            break;
          case HSA_AMD_SVM_GLOBAL_FLAG_COARSE_GRAINED:
            clr_mask |= DrmFlagBit(AMDGPU_SVM_ATTR_COHERENT);
            break;
          default:
            throw hsa_exception(HSA_STATUS_ERROR_INVALID_ARGUMENT,
                                "Invalid HSA_AMD_SVM_ATTRIB_GLOBAL_FLAG value.");
        }
        break;
      }
      case HSA_AMD_SVM_ATTRIB_READ_ONLY:
        parser.CheckOnce(attrib);
        (value ? set_mask : clr_mask) |= DrmFlagBit(AMDGPU_SVM_ATTR_GPU_RO);
        break;
      case HSA_AMD_SVM_ATTRIB_HIVE_LOCAL:
        parser.CheckOnce(attrib);
        (value ? set_mask : clr_mask) |= DrmFlagBit(AMDGPU_SVM_ATTR_HIVE_LOCAL);
        break;
      case HSA_AMD_SVM_ATTRIB_READ_MOSTLY:
        parser.CheckOnce(attrib);
        (value ? set_mask : clr_mask) |= DrmFlagBit(AMDGPU_SVM_ATTR_GPU_READ_MOSTLY);
        break;
      case HSA_AMD_SVM_ATTRIB_GPU_EXEC:
        parser.CheckOnce(attrib);
        (value ? set_mask : clr_mask) |= DrmFlagBit(AMDGPU_SVM_ATTR_GPU_EXEC);
        break;
      case HSA_AMD_SVM_ATTRIB_MIGRATION_GRANULARITY: {
        parser.CheckOnce(attrib);
        uint32_t granularity = value;
        // Max migration size is 1GB.
        if (granularity > 18) granularity = 18;
        common.push_back({AMDGPU_SVM_ATTR_GRANULARITY, granularity});
        break;
      }
      case HSA_AMD_SVM_ATTRIB_PREFERRED_LOCATION: {
        parser.CheckOnce(attrib);
        core::Agent* agent = parser.ConvertAllowNull(value);
        if (agent == nullptr)
          common.push_back({AMDGPU_SVM_ATTR_PREFERRED_LOC, AMDGPU_SVM_LOCATION_UNDEFINED});
        else if (agent->device_type() == core::Agent::kAmdGpuDevice)
          per_device[agent].push_back(
              {AMDGPU_SVM_ATTR_PREFERRED_LOC, kSvmLocationThisGpu});
        else
          common.push_back({AMDGPU_SVM_ATTR_PREFERRED_LOC, AMDGPU_SVM_LOCATION_SYSMEM});
        break;
      }
      case HSA_AMD_SVM_ATTRIB_AGENT_ACCESSIBLE: {
        core::Agent* agent = parser.Convert(value);
        parser.ConfirmNew(agent);
        if (agent->device_type() == core::Agent::kAmdCpuDevice)
          set_mask |= DrmFlagBit(AMDGPU_SVM_ATTR_HOST_ACCESS);
        else
          PushAccess(agent, AMDGPU_SVM_ACCESS_ALLOW_MIGRATE);
        break;
      }
      case HSA_AMD_SVM_ATTRIB_AGENT_ACCESSIBLE_IN_PLACE: {
        core::Agent* agent = parser.Convert(value);
        parser.ConfirmNew(agent);
        if (agent->device_type() == core::Agent::kAmdCpuDevice)
          set_mask |= DrmFlagBit(AMDGPU_SVM_ATTR_HOST_ACCESS);
        else
          PushAccess(agent, AMDGPU_SVM_ACCESS_IN_PLACE);
        break;
      }
      case HSA_AMD_SVM_ATTRIB_AGENT_NO_ACCESS: {
        core::Agent* agent = parser.Convert(value);
        parser.ConfirmNew(agent);
        if (agent->device_type() == core::Agent::kAmdCpuDevice)
          clr_mask |= DrmFlagBit(AMDGPU_SVM_ATTR_HOST_ACCESS);
        else
          PushAccess(agent, AMDGPU_SVM_ACCESS_INACCESSIBLE);
        break;
      }
      default:
        throw hsa_exception(HSA_STATUS_ERROR_INVALID_ARGUMENT,
                            "Illegal or invalid attribute in DrmDriver::SvmSetAttr");
    }
  }

  // Merge CPU access properties - grant access if any CPU needs access.
  if (set_mask & DrmFlagBit(AMDGPU_SVM_ATTR_HOST_ACCESS))
    clr_mask &= ~DrmFlagBit(AMDGPU_SVM_ATTR_HOST_ACCESS);

  for (uint32_t attr = kFirstDrmBoolAttr; attr <= kLastDrmBoolAttr; ++attr) {
    if (set_mask & DrmFlagBit(attr))
      common.push_back({attr, 1});
    else if (clr_mask & DrmFlagBit(attr))
      common.push_back({attr, 0});
  }

  // Issue one ioctl per GPU with the shared entries plus that GPU's own ones.
  for (core::Agent* agent : gpu_agents) {
    amdgpu_device_handle dev = static_cast<GpuAgent*>(agent)->libDrmDev();
    if (dev == nullptr)
      continue;

    std::vector<drm_amdgpu_svm_attribute> attrs = common;
    auto it = per_device.find(agent);
    if (it != per_device.end())
      attrs.insert(attrs.end(), it->second.begin(), it->second.end());

    if (attrs.empty())
      continue;

    /* TODO: Handle partial failure.
     * If amdgpu_svm_set_attr succeeds for some devices but fails for a later
     * one, SVM attributes are left inconsistent across GPUs.
     * Two possible recovery strategies:
     *   1. Retry: On transient errors (e.g. EBUSY), retry the ioctl for the
     *      failing device with exponential back-off before giving up.
     *   2. Rollback: On unrecoverable errors, re-issue amdgpu_svm_set_attr
     *      with the original values on already-updated devices to restore a
     *      consistent state before returning an error.
     */
    if (DrmSvmOp(dev, AMDGPU_SVM_OP_SET_ATTR, reinterpret_cast<uint64_t>(base), size,
                 static_cast<uint32_t>(attrs.size()), attrs.data()) != 0)
      return HSA_STATUS_ERROR;
  }

  return HSA_STATUS_SUCCESS;
}

hsa_status_t DrmDriver::SvmGetAttr(void* base, size_t size,
                                   hsa_amd_svm_attribute_pair_t* attribs, size_t count) {
  const auto& gpu_agents = core::Runtime::runtime_singleton_->gpu_agents();
  if (gpu_agents.empty())
    return HSA_STATUS_ERROR;

  SvmAttrParser parser("DrmDriver::SvmGetAttr");

  // Boolean flags and migration granularity are range properties shared
  // across devices, so they are read from a representative device (gpu_agents[0]);
  // preferred/prefetch locations must be scanned across all GPUs; per-agent
  // access is read from that agent's device. A first pass determines what is
  // needed, then a single batched amdgpu_svm_get_attr per device collects it.
  bool need_flags = false;
  bool need_gran = false;
  bool need_pref = false;
  bool need_prefetch = false;
  std::unordered_set<core::Agent*> access_agents;

  for (size_t i = 0; i < count; ++i) {
    switch (attribs[i].attribute) {
      case HSA_AMD_SVM_ATTRIB_GLOBAL_FLAG:
      case HSA_AMD_SVM_ATTRIB_READ_ONLY:
      case HSA_AMD_SVM_ATTRIB_HIVE_LOCAL:
      case HSA_AMD_SVM_ATTRIB_READ_MOSTLY:
        need_flags = true;
        break;
      case HSA_AMD_SVM_ATTRIB_MIGRATION_GRANULARITY:
        need_gran = true;
        break;
      case HSA_AMD_SVM_ATTRIB_PREFERRED_LOCATION:
        need_pref = true;
        break;
      case HSA_AMD_SVM_ATTRIB_PREFETCH_LOCATION:
        need_prefetch = true;
        break;
      case HSA_AMD_SVM_ATTRIB_ACCESS_QUERY: {
        core::Agent* agent = parser.Convert(attribs[i].value);
        if (agent->device_type() == core::Agent::kAmdCpuDevice)
          need_flags = true;
        else
          access_agents.insert(agent);
        break;
      }
      default:
        throw hsa_exception(HSA_STATUS_ERROR_INVALID_ARGUMENT,
                            "Illegal or invalid attribute in DrmDriver::SvmGetAttr.");
    }
  }

  // agent -> (DRM attribute type -> value), populated only for successful reads.
  std::unordered_map<core::Agent*, std::unordered_map<uint32_t, uint32_t>> node_vals;

  for (core::Agent* agent : gpu_agents) {
    std::vector<drm_amdgpu_svm_attribute> req;
    if (agent == gpu_agents[0]) {
      if (need_flags)
        for (uint32_t drm_attr : kReportedDrmFlags)
          req.push_back({drm_attr, 0});
      if (need_gran)
        req.push_back({AMDGPU_SVM_ATTR_GRANULARITY, 0});
    }
    if (need_pref)
      req.push_back({AMDGPU_SVM_ATTR_PREFERRED_LOC, 0});
    if (need_prefetch)
      req.push_back({AMDGPU_SVM_ATTR_PREFETCH_LOC, 0});
    if (access_agents.count(agent))
      req.push_back({AMDGPU_SVM_ATTR_ACCESS, 0});

    if (req.empty())
      continue;

    amdgpu_device_handle dev = static_cast<GpuAgent*>(agent)->libDrmDev();
    if (dev == nullptr)
      continue;

    if (DrmSvmOp(dev, AMDGPU_SVM_OP_GET_ATTR, reinterpret_cast<uint64_t>(base), size,
                 static_cast<uint32_t>(req.size()), req.data()) != 0)
      continue;

    auto& vals = node_vals[agent];
    for (const auto& a : req)
      vals[a.type] = a.value;
  }

  // Look up a cached attribute value for an agent. Returns false if the agent
  // was not queried successfully or did not report the attribute.
  auto node_val = [&](core::Agent* agent, uint32_t drm_attr, uint32_t& out) -> bool {
    auto nit = node_vals.find(agent);
    if (nit == node_vals.end())
      return false;
    auto vit = nit->second.find(drm_attr);
    if (vit == nit->second.end())
      return false;
    out = vit->second;
    return true;
  };

  // Reconstruct the boolean-flag bitmask (indexed by DRM attribute enum value,
  // see DrmFlagBit) from the representative device's cached values.
  auto flags = [&]() -> uint32_t {
    uint32_t f = 0;
    uint32_t v = 0;
    for (uint32_t drm_attr : kReportedDrmFlags)
      if (node_val(gpu_agents[0], drm_attr, v) && v)
        f |= DrmFlagBit(drm_attr);
    return f;
  };

  // Resolve a preferred/prefetch location to a public agent handle (handle 0
  // when the range has no or a mixed destination), scanning cached per-agent
  // values.
  auto location_handle = [&](uint32_t drm_type) -> uint64_t {
    core::Agent* result = nullptr;
    bool sysmem_seen = false;
    for (core::Agent* agent : gpu_agents) {
      uint32_t v = 0;
      if (!node_val(agent, drm_type, v))
        continue;
      if (v == AMDGPU_SVM_LOCATION_UNDEFINED) continue;
      if (v == AMDGPU_SVM_LOCATION_SYSMEM) {
        sysmem_seen = true;
        continue;
      }
      // Not sysmem and not undefined => the range lives on this GPU.
      result = agent;
      break;
    }
    // No GPU claims the range but some device reported sysmem => resolve to the
    // system-memory (CPU) agent at node 0.
    if (result == nullptr && sysmem_seen)
      result = core::Runtime::runtime_singleton_->agent_by_nodeid(0);

    return core::Agent::Convert(result).handle;
  };

  for (size_t i = 0; i < count; ++i) {
    auto& attrib = attribs[i].attribute;
    auto& value = attribs[i].value;

    switch (attrib) {
      case HSA_AMD_SVM_ATTRIB_GLOBAL_FLAG: {
        value = (flags() & DrmFlagBit(AMDGPU_SVM_ATTR_COHERENT))
                    ? HSA_AMD_SVM_GLOBAL_FLAG_FINE_GRAINED
                    : HSA_AMD_SVM_GLOBAL_FLAG_COARSE_GRAINED;
        break;
      }
      case HSA_AMD_SVM_ATTRIB_READ_ONLY: {
        value = (flags() & DrmFlagBit(AMDGPU_SVM_ATTR_GPU_RO)) ? 1 : 0;
        break;
      }
      case HSA_AMD_SVM_ATTRIB_HIVE_LOCAL: {
        value = (flags() & DrmFlagBit(AMDGPU_SVM_ATTR_HIVE_LOCAL)) ? 1 : 0;
        break;
      }
      case HSA_AMD_SVM_ATTRIB_READ_MOSTLY: {
        value = (flags() & DrmFlagBit(AMDGPU_SVM_ATTR_GPU_READ_MOSTLY)) ? 1 : 0;
        break;
      }
      case HSA_AMD_SVM_ATTRIB_MIGRATION_GRANULARITY: {
        uint32_t v = 0;
        if (node_val(gpu_agents[0], AMDGPU_SVM_ATTR_GRANULARITY, v))
          value = v;
        break;
      }
      case HSA_AMD_SVM_ATTRIB_PREFERRED_LOCATION: {
        value = location_handle(AMDGPU_SVM_ATTR_PREFERRED_LOC);
        break;
      }
      case HSA_AMD_SVM_ATTRIB_PREFETCH_LOCATION: {
        value = location_handle(AMDGPU_SVM_ATTR_PREFETCH_LOC);
        break;
      }
      case HSA_AMD_SVM_ATTRIB_ACCESS_QUERY: {
        core::Agent* agent = parser.Convert(value);
        if (agent->device_type() == core::Agent::kAmdCpuDevice) {
          attrib = (flags() & DrmFlagBit(AMDGPU_SVM_ATTR_HOST_ACCESS))
                       ? HSA_AMD_SVM_ATTRIB_AGENT_ACCESSIBLE
                       : HSA_AMD_SVM_ATTRIB_AGENT_NO_ACCESS;
          break;
        }
        uint32_t v = 0;
        if (node_val(agent, AMDGPU_SVM_ATTR_ACCESS, v)) {
          switch (v) {
            case AMDGPU_SVM_ACCESS_IN_PLACE:
              attrib = HSA_AMD_SVM_ATTRIB_AGENT_ACCESSIBLE_IN_PLACE;
              break;
            case AMDGPU_SVM_ACCESS_INACCESSIBLE:
              attrib = HSA_AMD_SVM_ATTRIB_AGENT_NO_ACCESS;
              break;
            case AMDGPU_SVM_ACCESS_ALLOW_MIGRATE:
            default:
              attrib = HSA_AMD_SVM_ATTRIB_AGENT_ACCESSIBLE;
              break;
          }
        }
        break;
      }
      default:
        throw hsa_exception(HSA_STATUS_ERROR_INVALID_ARGUMENT,
                            "Illegal or invalid attribute in DrmDriver::SvmGetAttr.");
    }
  }

  return HSA_STATUS_SUCCESS;
}

hsa_status_t DrmDriver::SvmPrefetch(const core::Agent& dstAgent, void* base, size_t size) {
  if (dstAgent.device_type() == core::Agent::kAmdGpuDevice) {
    // Migrate to a specific GPU: prefetch on that GPU's fd only.
    amdgpu_device_handle dev = static_cast<const GpuAgent&>(dstAgent).libDrmDev();
    if (dev == nullptr)
      return HSA_STATUS_ERROR;

    drm_amdgpu_svm_attribute attr{AMDGPU_SVM_ATTR_PREFETCH_LOC, kSvmLocationThisGpu};
    if (DrmSvmOp(dev, AMDGPU_SVM_OP_SET_ATTR, reinterpret_cast<uint64_t>(base), size, 1, &attr) != 0)
      return HSA_STATUS_ERROR;

    return HSA_STATUS_SUCCESS;
  }

  const auto& gpu_agents = core::Runtime::runtime_singleton_->gpu_agents();
  if (gpu_agents.empty())
    return HSA_STATUS_ERROR;

  // Prefetch to system memory: every GPU's independent SVM context must be
  // updated, so issue the ioctl on each device's fd.
  /* TODO: NUMA awareness - the AMDGPU_SVM_ATTR_PREFETCH_LOC value for system
   * memory should reflect the NUMA node, rather than always using a fixed
   * SYSMEM location. This requires selecting the appropriate CPU agent (i.e.
   * the one whose NUMA node is nearest to the current GPU agent) and encoding
   * its NUMA node ID into the prefetch location attribute. Without this,
   * prefetched pages may land on a remote NUMA node, incurring higher memory
   * latency for the GPU.
   */
  drm_amdgpu_svm_attribute attr{AMDGPU_SVM_ATTR_PREFETCH_LOC, AMDGPU_SVM_LOCATION_SYSMEM};

  for (core::Agent* agent : gpu_agents) {
    amdgpu_device_handle dev = static_cast<GpuAgent*>(agent)->libDrmDev();
    if (dev == nullptr)
      continue;

    DrmSvmOp(dev, AMDGPU_SVM_OP_SET_ATTR, reinterpret_cast<uint64_t>(base), size, 1, &attr);
  }
  return HSA_STATUS_SUCCESS;
}

hsa_status_t DrmDriver::ComputeCwsrSizeFallback(const GpuAgent& gpu_agent,
                                                 struct drm_amdgpu_info_cwsr* cwsr_info) const {
  const HsaNodeProperties& properties_ = gpu_agent.properties();

  // GFX version encoding: (Major << 16) | (Minor << 8) | Stepping
  const uint32_t gfxv = (properties_.EngineId.ui32.Major << 16) |
                         (properties_.EngineId.ui32.Minor << 8) |
                          properties_.EngineId.ui32.Stepping;

  // GFX version constants for GFX12+ (only versions supported by DRM fallback)
  constexpr uint32_t GFX_VERSION_GFX1200     = 0x0C0000;  // GFX12.0.0
  constexpr uint32_t GFX_VERSION_GFX1201     = 0x0C0001;  // GFX12.0.1
  constexpr uint32_t GFX_VERSION_GFX1250     = 0x0C0500;  // GFX12.5.0

  // If KFD topology already provides CWSR size, use it
  if (properties_.CwsrSize > 0) {
    cwsr_info->ctl_stack_size = properties_.CtlStackSize;
    cwsr_info->min_save_area_size = properties_.CwsrSize;
    cwsr_info->dbg_mem_size = 0;
    return HSA_STATUS_SUCCESS;
  }

  // Validate minimum requirements for fallback calculation
  // Only support GFX12 and later for DRM fallback path
  if (gfxv < GFX_VERSION_GFX1200 ||
      properties_.NumFComputeCores == 0 ||
      properties_.NumSIMDPerCU == 0 ||
      properties_.MaxWavesPerSIMD == 0)
    return HSA_STATUS_ERROR;

  const uint32_t num_xcc = properties_.NumXcc ? properties_.NumXcc : 1;
  const uint32_t cu_num = properties_.NumFComputeCores / properties_.NumSIMDPerCU / num_xcc;

  // Calculate number of waves per GPU (GFX12+ uses GFX10+ formula)
  const uint32_t wave_num = cu_num * properties_.NumSIMDPerCU * properties_.MaxWavesPerSIMD;

  // Sanity check
  if (wave_num == 0 || cu_num == 0) {
    debug_warning("CWSR fallback: computed wave_num or cu_num is zero");
    return HSA_STATUS_ERROR;
  }

  // GFX12+ uses 12 bytes per wave (GFX10+ value)
  const uint32_t cntl_bytes_per_wave = 12;
  const uint32_t ctx_header_size = 40;
  const uint32_t page_size = 4096;

  // Control stack size calculation
  uint32_t ctl_stack_size = wave_num * cntl_bytes_per_wave + 8;
  ctl_stack_size = (ctx_header_size + ctl_stack_size + page_size - 1) & ~(page_size - 1);

  // GFX10 family has HW limit of 0x7000 for control stack (not applicable to GFX12+)

  // VGPR size per CU for GFX12+ (matches hsakmt_get_vgpr_size_per_cu in thunk)
  uint32_t vgpr_size;
  if      (gfxv <= GFX_VERSION_GFX1201)    vgpr_size = 0x60000;  // GFX12.0.0-12.0.1
  else if (gfxv <= GFX_VERSION_GFX1250)    vgpr_size = 0x80000;  // GFX12.5.0
  else                                      vgpr_size = 0x80000;  // Future GFX12+ default

  // SGPR size per CU (matches hsakmt_get_sgpr_size_per_cu in thunk)
  const uint32_t sgpr_size = (gfxv >= GFX_VERSION_GFX1250) ? 0x8000 : 0x4000;

  // HWREG size per CU (matches get_hwreg_size_per_cu in thunk)
  uint32_t hwreg_size;
  if (gfxv >= GFX_VERSION_GFX1250)
    hwreg_size = properties_.MaxWavesPerSIMD * properties_.NumSIMDPerCU * 512;
  else
    hwreg_size = 0x1000;  // GFX12.0.x default

  // Workgroup context data size
  const uint32_t lds_size = properties_.LDSSizeInKB << 10;
  uint32_t wg_data_size = cu_num * (vgpr_size + sgpr_size + lds_size + hwreg_size);
  wg_data_size = (wg_data_size + page_size - 1) & ~(page_size - 1);

  // Debug memory size (64-byte aligned)
  const uint32_t debug_mem = (wave_num * 32 + 63) & ~63u;

  // Final sizes (scaled by XCC count for multi-XCC GPUs)
  cwsr_info->ctl_stack_size = ctl_stack_size * num_xcc;
  cwsr_info->dbg_mem_size = debug_mem * num_xcc;
  cwsr_info->min_save_area_size = (ctl_stack_size + wg_data_size + debug_mem) * num_xcc;

  // Sanity check final result
  if (cwsr_info->min_save_area_size == 0) {
    debug_warning("CWSR fallback: computed min_save_area_size is zero!");
    return HSA_STATUS_ERROR;
  }

  return HSA_STATUS_SUCCESS;
}


hsa_status_t DrmDriver::AllocateMemory(const core::MemoryRegion& mem_region,
                                       core::MemoryRegion::AllocateFlags alloc_flags, size_t size,
                                       uint32_t agent_node_id,
                                       core::DriverMemoryHandle* handle) {
  if (!drm_interface_enabled_) {
    return KfdDriver::AllocateMemory(mem_region, alloc_flags, size, agent_node_id, handle);
  }

  const MemoryRegion& m_region(static_cast<const MemoryRegion&>(mem_region));
  HsaMemFlags mem_flags = m_region.mem_flags();
  void* mem = nullptr;

  // Resolve the GPU device handle for the DRM ioctl.
  // Local-memory regions are owned by a GpuAgent, so owner()->libDrmDev() is
  // valid. System-memory regions are owned by the CpuAgent — casting to
  // GpuAgent would be UB. For system allocations, use agent_node_id if the
  // caller provided one, otherwise fall back to the first GPU agent.
  GpuAgent* gpu_agent_ptr = nullptr;
  if (m_region.owner()->device_type() == core::Agent::kAmdGpuDevice) {
    gpu_agent_ptr = static_cast<GpuAgent*>(m_region.owner());
  } else {
    // System memory — pick a GPU for the DRM ioctl.
    if (agent_node_id != 0) {
      core::Agent* agent = core::Runtime::runtime_singleton_->agent_by_nodeid(agent_node_id);
      if (agent && agent->device_type() == core::Agent::kAmdGpuDevice)
        gpu_agent_ptr = static_cast<GpuAgent*>(agent);
    }
    if (!gpu_agent_ptr) {
      const auto& gpus = core::Runtime::runtime_singleton_->gpu_agents();
      if (gpus.empty()) {
        return HSA_STATUS_ERROR_INVALID_AGENT;
      }
      gpu_agent_ptr = static_cast<GpuAgent*>(gpus[0]);
    }
  }
  amdgpu_device_handle dev = gpu_agent_ptr->libDrmDev();

  auto populate_handle = [&]() {
    handle->handle = reinterpret_cast<uint64_t>(mem);
    handle->vaddr = mem;
    handle->size = size;
    handle->owner = this;
    handle->owns_allocation = true;
  };

  if (alloc_flags & core::MemoryRegion::AllocateAsan) {
    debug_print("DrmDriver::AllocateMemory: AllocateAsan not supported on DRM path\n");
    return HSA_STATUS_ERROR_INVALID_ARGUMENT;
  }

  // --- Flag translation (mirrors KfdDriver::AllocateMemory) ---

  bool is_executable = !!(alloc_flags & core::MemoryRegion::AllocateExecutable);
  bool is_executable_blit = !!(alloc_flags & core::MemoryRegion::AllocateExecutableBlitKernelObject);

  if (alloc_flags & core::MemoryRegion::AllocatePCIeRW)
    mem_flags.ui32.CoarseGrain = 0;

  if (alloc_flags & core::MemoryRegion::AllocatePinned)
    mem_flags.ui32.NoSubstitute = 1;

  if (alloc_flags & core::MemoryRegion::AllocateGTTAccess)
    mem_flags.ui32.GTTAccess = 1;

  if (alloc_flags & core::MemoryRegion::AllocateUncached) {
    mem_flags.ui32.Uncached = 1;
    mem_flags.ui32.CoarseGrain = 0;
    mem_flags.ui32.ExtendedCoherent = 0;
  }

  if (m_region.IsSystem() && (alloc_flags & core::MemoryRegion::AllocateNonPaged))
    mem_flags.ui32.NonPaged = 1;

  // --- Fragment suballocation (reuses driver-agnostic fragment allocator) ---

  bool no_address = !!(alloc_flags & core::MemoryRegion::AllocateMemoryOnly);

  if (!no_address) {
    bool subAllocEnabled =
        !core::Runtime::runtime_singleton_->flag().disable_fragment_alloc();
    bool useSubAlloc = subAllocEnabled;
    useSubAlloc &= ((alloc_flags & (~core::MemoryRegion::AllocateRestrict)) == 0);

    if (useSubAlloc) {
      mem = m_region.fragment_alloc(size);
      if (m_region.IsSystem()) {
        memset(mem, 0, size);
      }
      populate_handle();
      return HSA_STATUS_SUCCESS;
    }
  }

  // --- GEM domain and flags ---

  uint32_t gem_domain = 0;
  uint64_t gem_flags = 0;

  if (m_region.IsLocalMemory()) {
    gem_domain = AMDGPU_GEM_DOMAIN_VRAM;
    if (mem_flags.ui32.HostAccess)
      gem_flags |= AMDGPU_GEM_CREATE_CPU_ACCESS_REQUIRED;
    if (alloc_flags & core::MemoryRegion::AllocateContiguous)
      gem_flags |= AMDGPU_GEM_CREATE_VRAM_CONTIGUOUS;
  } else if (m_region.IsSystem()) {
    gem_domain = AMDGPU_GEM_DOMAIN_GTT;
    if (mem_flags.ui32.GTTAccess)
      gem_flags |= AMDGPU_GEM_CREATE_CPU_GTT_USWC;
  } else {
    return HSA_STATUS_ERROR_INVALID_ALLOCATION;
  }

  // Coherence flags (replicates fmm.c:2454-2459)
  if (!mem_flags.ui32.CoarseGrain)
    gem_flags |= AMDGPU_GEM_CREATE_COHERENT;
  if (mem_flags.ui32.ExtendedCoherent)
    gem_flags |= AMDGPU_GEM_CREATE_EXT_COHERENT;
  if (mem_flags.ui32.Uncached)
    gem_flags |= AMDGPU_GEM_CREATE_UNCACHED;

  assert(mem_flags.ui32.CoarseGrain || (gem_flags & AMDGPU_GEM_CREATE_COHERENT));
  assert(!mem_flags.ui32.CoarseGrain || mem_flags.ui32.Uncached ||
         !(gem_flags & AMDGPU_GEM_CREATE_COHERENT));

  // --- GEM_CREATE ---

  struct amdgpu_bo_alloc_request req = {};
  amdgpu_bo_handle bo_handle = nullptr;

  req.alloc_size = size;
  req.phys_alignment = 0;
  req.preferred_heap = gem_domain;
  req.flags = gem_flags;

  if (amdgpu_bo_alloc(dev, &req, &bo_handle) != 0) {
    return HSA_STATUS_ERROR_OUT_OF_RESOURCES;
  }

  if (no_address) {
    // Memory-only handle (no virtual address needed)
    mem = reinterpret_cast<void*>(static_cast<uintptr_t>(0));
    populate_handle();
    handle->handle = reinterpret_cast<uint64_t>(bo_handle);
    {
      std::lock_guard<std::mutex> lock(vaddr_to_bo_mutex_);
      vaddr_to_bo_[handle->handle] = {bo_handle, size, mem_flags};
    }
    return HSA_STATUS_SUCCESS;
  }

  // --- Reserve VA + CPU mmap ---

  // Reserve VA space
  void* va = mmap(nullptr, size, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
  if (va == MAP_FAILED) {
    amdgpu_bo_free(bo_handle);
    return HSA_STATUS_ERROR_OUT_OF_RESOURCES;
  }

  // Get mmap offset via GEM_MMAP ioctl
  uint32_t kms_handle = 0;
  if (amdgpu_bo_export(bo_handle, amdgpu_bo_handle_type_kms, &kms_handle) != 0) {
    munmap(va, size);
    amdgpu_bo_free(bo_handle);
    return HSA_STATUS_ERROR_OUT_OF_RESOURCES;
  }

  union drm_amdgpu_gem_mmap mmap_arg = {};
  mmap_arg.in.handle = kms_handle;
  int drm_fd = amdgpu_device_get_fd(dev);
  if (drmIoctl(drm_fd, DRM_IOCTL_AMDGPU_GEM_MMAP, &mmap_arg) != 0) {
    munmap(va, size);
    amdgpu_bo_free(bo_handle);
    return HSA_STATUS_ERROR_OUT_OF_RESOURCES;
  }

  // Map the BO over the reserved VA
  bool host_access = mem_flags.ui32.HostAccess || m_region.IsSystem();
  int prot = host_access ? (PROT_READ | PROT_WRITE) : PROT_NONE;
  void* mapped = mmap(va, size, prot, MAP_SHARED | MAP_FIXED, drm_fd,
                      mmap_arg.out.addr_ptr);
  if (mapped == MAP_FAILED) {
    munmap(va, size);
    amdgpu_bo_free(bo_handle);
    return HSA_STATUS_ERROR_OUT_OF_RESOURCES;
  }

  madvise(mapped, size, MADV_DONTFORK);

  mem = mapped;

  // GPU VA mapping — make the BO visible to the GPU at this CPU VA.
  // Local memory is mapped to the owning GPU. System memory is mapped so
  // that the GPU can access it. The EXECUTABLE flag is required for code
  // objects (trap handlers, ISA, blit kernels).
  uint64_t va_flags = AMDGPU_VM_PAGE_READABLE | AMDGPU_VM_PAGE_WRITEABLE;
  if (is_executable || is_executable_blit)
    va_flags |= AMDGPU_VM_PAGE_EXECUTABLE;

  if (amdgpu_bo_va_op(bo_handle, 0, size, reinterpret_cast<uint64_t>(mem),
                       va_flags, AMDGPU_VA_OP_MAP) != 0) {
    munmap(mem, size);
    amdgpu_bo_free(bo_handle);
    return HSA_STATUS_ERROR_OUT_OF_RESOURCES;
  }

  populate_handle();

  // Track vaddr → BO handle for FreeMemory and GPU VA unmap
  {
    std::lock_guard<std::mutex> lock(vaddr_to_bo_mutex_);
    vaddr_to_bo_[reinterpret_cast<uint64_t>(mem)] = {bo_handle, size, mem_flags};
  }

  return HSA_STATUS_SUCCESS;
}

hsa_status_t DrmDriver::FreeMemory(const core::DriverMemoryHandle& handle) {
  if (!drm_interface_enabled_) {
    return KfdDriver::FreeMemory(handle);
  }

  amdgpu_bo_handle bo_handle = nullptr;
  {
    std::lock_guard<std::mutex> lock(vaddr_to_bo_mutex_);
    auto it = vaddr_to_bo_.find(handle.handle);
    if (it == vaddr_to_bo_.end()) {
      debug_print("DrmDriver::FreeMemory: vaddr 0x%lx size=%zu not in DRM map, "
                  "delegating to KFD\n", handle.handle, handle.size);
      return KfdDriver::FreeMemory(handle);
    }
    bo_handle = it->second.bo;
    vaddr_to_bo_.erase(it);
  }

  // BlockAllocator::free builds a handle with handle.handle = vaddr but
  // leaves handle.vaddr = nullptr and handle.size = 0. Fall back to
  // handle.handle as the mapping address and query the BO for the size.
  void* unmap_addr = handle.vaddr;
  size_t unmap_size = handle.size;

  if (!unmap_addr && handle.handle) {
    unmap_addr = reinterpret_cast<void*>(handle.handle);
    struct amdgpu_bo_info bo_info = {};
    if (amdgpu_bo_query_info(bo_handle, &bo_info) == 0)
      unmap_size = bo_info.alloc_size;
  }

  if (unmap_addr && unmap_size > 0) {
    amdgpu_bo_va_op(bo_handle, 0, unmap_size,
                    reinterpret_cast<uint64_t>(unmap_addr),
                    0, AMDGPU_VA_OP_UNMAP);
    munmap(unmap_addr, unmap_size);
  }

  if (amdgpu_bo_free(bo_handle) != 0) {
    debug_print("DrmDriver::FreeMemory: amdgpu_bo_free failed\n");
    return HSA_STATUS_ERROR;
  }

  return HSA_STATUS_SUCCESS;
}

hsa_status_t DrmDriver::RegisterMemory(void* ptr, uint64_t size,
                                        HsaMemFlags mem_flags) const {
  if (!drm_interface_enabled_) {
    return KfdDriver::RegisterMemory(ptr, size, mem_flags);
  }

  assert(ptr);
  assert(size > 0);

  debug_print("DrmDriver::RegisterMemory: ptr=%p size=%lu CoarseGrain=%u "
              "ExtCoherent=%u\n", ptr, size,
              mem_flags.ui32.CoarseGrain, mem_flags.ui32.ExtendedCoherent);

  uint64_t key = reinterpret_cast<uint64_t>(ptr);

  {
    std::lock_guard<std::mutex> lock(vaddr_to_bo_mutex_);
    auto it = vaddr_to_bo_.find(key);
    if (it != vaddr_to_bo_.end() && it->second.is_userptr) {
      ++it->second.registration_count;
      debug_print("DrmDriver::RegisterMemory: re-registration ptr=%p "
                  "count=%u\n", ptr, it->second.registration_count);
      return HSA_STATUS_SUCCESS;
    }
  }

  const long page_size = sysconf(_SC_PAGESIZE);
  uint64_t page_offset = reinterpret_cast<uintptr_t>(ptr) & (page_size - 1);
  uint64_t aligned_addr = reinterpret_cast<uintptr_t>(ptr) - page_offset;
  uint64_t aligned_size = (page_offset + size + page_size - 1) & ~(page_size - 1);

  const auto& gpus = core::Runtime::runtime_singleton_->gpu_agents();
  if (gpus.empty())
    return HSA_STATUS_ERROR_INVALID_AGENT;

  GpuAgent* gpu = static_cast<GpuAgent*>(gpus[0]);
  amdgpu_device_handle dev = gpu->libDrmDev();

  amdgpu_bo_handle bo_handle = nullptr;
  if (amdgpu_create_bo_from_user_mem(dev,
          reinterpret_cast<void*>(aligned_addr),
          aligned_size, &bo_handle) != 0) {
    debug_print("DrmDriver::RegisterMemory: amdgpu_create_bo_from_user_mem "
                "failed for ptr=%p size=%lu\n", ptr, size);
    return HSA_STATUS_ERROR;
  }

  debug_print("DrmDriver::RegisterMemory: success ptr=%p aligned=0x%lx "
              "aligned_size=0x%lx bo=%p\n", ptr, aligned_addr, aligned_size,
              bo_handle);

  {
    std::lock_guard<std::mutex> lock(vaddr_to_bo_mutex_);
    vaddr_to_bo_[key] = {
      bo_handle, size, mem_flags, true, 1, aligned_addr, aligned_size, {}
    };
  }

  return HSA_STATUS_SUCCESS;
}

hsa_status_t DrmDriver::DeregisterMemory(void* ptr) const {
  if (!drm_interface_enabled_) {
    return KfdDriver::DeregisterMemory(ptr);
  }

  debug_print("DrmDriver::DeregisterMemory: ptr=%p\n", ptr);

  amdgpu_bo_handle bo_handle = nullptr;
  {
    std::lock_guard<std::mutex> lock(vaddr_to_bo_mutex_);
    auto it = vaddr_to_bo_.find(reinterpret_cast<uint64_t>(ptr));
    if (it == vaddr_to_bo_.end()) {
      return KfdDriver::DeregisterMemory(ptr);
    }
    if (!it->second.is_userptr) {
      debug_print("DrmDriver::DeregisterMemory: ptr=%p is not a userptr BO\n", ptr);
      return HSA_STATUS_ERROR;
    }
    if (it->second.registration_count > 1) {
      --it->second.registration_count;
      debug_print("DrmDriver::DeregisterMemory: decremented ptr=%p count=%u\n",
                  ptr, it->second.registration_count);
      return HSA_STATUS_SUCCESS;
    }
    bo_handle = it->second.bo;
    vaddr_to_bo_.erase(it);
  }

  if (amdgpu_bo_free(bo_handle) != 0) {
    debug_print("DrmDriver::DeregisterMemory: amdgpu_bo_free failed\n");
    return HSA_STATUS_ERROR;
  }

  debug_print("DrmDriver::DeregisterMemory: success ptr=%p (freed)\n", ptr);
  return HSA_STATUS_SUCCESS;
}

hsa_status_t DrmDriver::QueryPointerInfo(const void* ptr,
                                         const core::MemoryRegion* region,
                                         core::MemoryRegion::AllocateFlags alloc_flags,
                                         const core::DriverMemoryHandle* handle,
                                         HsaPointerInfo* info) const {
  if (!drm_interface_enabled_) {
    return KfdDriver::QueryPointerInfo(ptr, region, alloc_flags, handle, info);
  }

  uint64_t addr = reinterpret_cast<uint64_t>(ptr);

  // Look up the BO that contains this address. The map is keyed by block base
  // address, and suballocated pointers are offsets within a block.
  std::lock_guard<std::mutex> lock(vaddr_to_bo_mutex_);
  for (const auto& entry : vaddr_to_bo_) {
    uint64_t base = entry.first;
    const DrmBoInfo& bo_info = entry.second;
    if (addr >= base && addr < base + bo_info.size) {
      memset(info, 0, sizeof(*info));
      info->Type = bo_info.is_userptr ? HSA_POINTER_REGISTERED_USER
                                       : HSA_POINTER_ALLOCATED;
      info->CPUAddress = reinterpret_cast<void*>(base);
      info->GPUAddress = base;
      info->SizeInBytes = bo_info.size;
      info->MemFlags = bo_info.flags;
      info->NMappedNodes = 0;
      info->MappedNodes = nullptr;
      debug_print("DrmDriver::QueryPointerInfo: ptr=%p type=%s base=0x%lx "
                  "size=%lu\n", ptr,
                  bo_info.is_userptr ? "REGISTERED_USER" : "ALLOCATED",
                  base, bo_info.size);
      return HSA_STATUS_SUCCESS;
    }
  }

  // Not found in DRM map — delegate to KFD for thunk-managed memory (scratch).
  return KfdDriver::QueryPointerInfo(ptr, region, alloc_flags, handle, info);
}

hsa_status_t DrmDriver::MakeMemoryResident(const void* mem, size_t size,
                                           uint64_t* alternate_va,
                                           const HsaMemFlags* mem_flags,
                                           uint32_t num_nodes,
                                           const uint32_t* nodes) const {
  if (!drm_interface_enabled_) {
    return KfdDriver::MakeMemoryResident(mem, size, alternate_va, mem_flags,
                                         num_nodes, nodes);
  }

  uint64_t addr = reinterpret_cast<uint64_t>(mem);

  {
    std::lock_guard<std::mutex> lock(vaddr_to_bo_mutex_);
    auto it = vaddr_to_bo_.find(addr);
    if (it != vaddr_to_bo_.end() && it->second.is_userptr) {
      DrmBoInfo& bo_info = it->second;
      uint64_t va_flags = AMDGPU_VM_PAGE_READABLE | AMDGPU_VM_PAGE_WRITEABLE;

      debug_print("DrmDriver::MakeMemoryResident: userptr ptr=%p "
                  "num_nodes=%u\n", mem, num_nodes);

      std::vector<GpuAgent*> targets;
      if (num_nodes > 0 && nodes != nullptr) {
        for (uint32_t i = 0; i < num_nodes; ++i) {
          core::Agent* agent = core::Runtime::runtime_singleton_->agent_by_nodeid(nodes[i]);
          if (agent && agent->device_type() == core::Agent::kAmdGpuDevice)
            targets.push_back(static_cast<GpuAgent*>(agent));
        }
      } else {
        for (core::Agent* agent : core::Runtime::runtime_singleton_->gpu_agents())
          targets.push_back(static_cast<GpuAgent*>(agent));
      }

      for (size_t i = 0; i < targets.size(); ++i) {
        amdgpu_device_handle dev = targets[i]->libDrmDev();
        if (!dev) continue;
        uint32_t node_id = targets[i]->node_id();

        // Create a userptr BO on each target GPU's device handle, all
        // pointing to the same user pages. Userptr BOs can't be exported
        // as dmabuf, so each GPU needs its own GEM_USERPTR.
        amdgpu_bo_handle per_gpu_bo = nullptr;
        debug_print("DrmDriver::MakeMemoryResident: creating userptr BO on "
                    "node %u for addr=0x%lx size=0x%lx\n",
                    node_id, bo_info.aligned_addr, bo_info.aligned_size);
        if (amdgpu_create_bo_from_user_mem(dev,
                reinterpret_cast<void*>(bo_info.aligned_addr),
                bo_info.aligned_size, &per_gpu_bo) != 0) {
          debug_print("DrmDriver::MakeMemoryResident: userptr BO creation "
                      "failed for node %u ptr=%p\n", node_id, mem);
          goto rollback;
        }

        if (amdgpu_bo_va_op_raw(dev, per_gpu_bo, 0,
                                 bo_info.aligned_size, bo_info.aligned_addr,
                                 va_flags, AMDGPU_VA_OP_MAP) != 0) {
          debug_print("DrmDriver::MakeMemoryResident: VA map failed for "
                      "node %u ptr=%p\n", node_id, mem);
          amdgpu_bo_free(per_gpu_bo);
          goto rollback;
        }

        bo_info.mapped_gpu_bos[node_id] = per_gpu_bo;
        debug_print("DrmDriver::MakeMemoryResident: mapped node %u "
                    "addr=0x%lx bo=%p\n", node_id, bo_info.aligned_addr,
                    per_gpu_bo);
        continue;

      rollback:
        for (auto& [rid, rbo] : bo_info.mapped_gpu_bos) {
          core::Agent* ragent = core::Runtime::runtime_singleton_->agent_by_nodeid(rid);
          if (ragent && ragent->device_type() == core::Agent::kAmdGpuDevice) {
            amdgpu_device_handle rdev = static_cast<GpuAgent*>(ragent)->libDrmDev();
            if (rdev)
              amdgpu_bo_va_op_raw(rdev, rbo, 0, bo_info.aligned_size,
                                   bo_info.aligned_addr, 0, AMDGPU_VA_OP_UNMAP);
          }
          amdgpu_bo_free(rbo);
        }
        bo_info.mapped_gpu_bos.clear();
        return HSA_STATUS_ERROR;
      }

      if (alternate_va)
        *alternate_va = reinterpret_cast<uint64_t>(mem);
      return HSA_STATUS_SUCCESS;
    }
  }

  // Non-userptr BOs allocated by DrmDriver::AllocateMemory are already mapped
  // into the render VM via amdgpu_bo_va_op(MAP).
  if (alternate_va)
    *alternate_va = reinterpret_cast<uint64_t>(mem);
  return HSA_STATUS_SUCCESS;
}

hsa_status_t DrmDriver::MakeMemoryUnresident(const void* mem) const {
  if (!drm_interface_enabled_) {
    return KfdDriver::MakeMemoryUnresident(mem);
  }

  uint64_t addr = reinterpret_cast<uint64_t>(mem);

  {
    std::lock_guard<std::mutex> lock(vaddr_to_bo_mutex_);
    auto it = vaddr_to_bo_.find(addr);
    if (it != vaddr_to_bo_.end() && it->second.is_userptr) {
      DrmBoInfo& bo_info = it->second;

      debug_print("DrmDriver::MakeMemoryUnresident: userptr ptr=%p "
                  "unmapping %zu nodes\n", mem, bo_info.mapped_gpu_bos.size());

      for (auto& [node_id, imported_bo] : bo_info.mapped_gpu_bos) {
        core::Agent* agent = core::Runtime::runtime_singleton_->agent_by_nodeid(node_id);
        if (agent && agent->device_type() == core::Agent::kAmdGpuDevice) {
          amdgpu_device_handle dev = static_cast<GpuAgent*>(agent)->libDrmDev();
          if (dev) {
            amdgpu_bo_va_op_raw(dev, imported_bo, 0, bo_info.aligned_size,
                                 bo_info.aligned_addr, 0, AMDGPU_VA_OP_UNMAP);
            debug_print("DrmDriver::MakeMemoryUnresident: unmapped node %u "
                        "addr=0x%lx\n", node_id, bo_info.aligned_addr);
          }
        }
        amdgpu_bo_free(imported_bo);
      }
      bo_info.mapped_gpu_bos.clear();
    }
  }

  // Non-userptr BOs: VA mappings are managed by AllocateMemory/FreeMemory.
  return HSA_STATUS_SUCCESS;
}

} // namespace AMD
} // namespace rocr
