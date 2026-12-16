/*
 * Copyright 2025 Advanced Micro Devices, Inc.
 *
 * Permission is hereby granted, free of charge, to any person obtaining a
 * copy of this software and associated documentation files (the "Software"),
 * to deal in the Software without restriction, including without limitation
 * the rights to use, copy, modify, merge, publish, distribute, sublicense,
 * and/or sell copies of the Software, and to permit persons to whom the
 * Software is furnished to do so, subject to the following conditions:
 *
 * The above copyright notice and this permission notice shall be included in
 * all copies or substantial portions of the Software.
 *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
 * IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
 * FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT.  IN NO EVENT SHALL
 * THE COPYRIGHT HOLDER(S) OR AUTHOR(S) BE LIABLE FOR ANY CLAIM, DAMAGES OR
 * OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE,
 * ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR
 * OTHER DEALINGS IN THE SOFTWARE.
 */

#include "hsakmt/hsakmt_virtio.h"
#include "hsakmt_virtio_device.h"
#include <limits.h>
#include <stddef.h>
#include <unistd.h>
#include <xf86drm.h>

#define VHSA_GL_METADATA_MAX_SIZE (0x50)

/* Parameters for the SVM/userptr blob registration path. */
struct vhsakmt_svm_map_params {
  void* addr;
  size_t size;
  bool use_svm;
  bool read_only;
  HsaMemFlags mem_flags;
};

vhsakmt_bo_handle vhsakmt_entry_to_bo_handle(bo_entry e) { return (vhsakmt_bo_handle)e; }
bo_entry vhsakmt_bo_handle_to_entry(vhsakmt_bo_handle bo) { return &bo->rbtn; }
static inline bool vhsakmt_is_mem_bo(vhsakmt_bo_handle bo) { return (!bo->queue_id && !bo->event); }

static bool vhsakmt_mappable(HsaMemFlags flags) {
  if (flags.ui32.Scratch || flags.ui32.NoAddress) return false;

  return flags.ui32.HostAccess;
}

void vhsakmt_insert_bo(vhsakmt_device_handle dev, vhsakmt_bo_handle bo, void* addr, uint64_t size) {
  bo->rbtn.key.addr = (unsigned long)addr;
  bo->rbtn.key.size = (unsigned long)size;

  pthread_mutex_lock(&dev->bo_handles_mutex);
  hsakmt_rbtree_insert(&dev->bo_rbt, &bo->rbtn);
  pthread_mutex_unlock(&dev->bo_handles_mutex);
}

static void vhsakmt_remove_entry(vhsakmt_device_handle dev, bo_entry entry) {
  if (!entry) return;

  pthread_mutex_lock(&dev->bo_handles_mutex);
  hsakmt_rbtree_delete(&dev->bo_rbt, entry);
  pthread_mutex_unlock(&dev->bo_handles_mutex);
}

void vhsakmt_remove_bo(vhsakmt_device_handle dev, vhsakmt_bo_handle bo) {
  bo_entry entry = vhsakmt_bo_handle_to_entry(bo);
  if (entry->key.addr == 0 && entry->key.size == 0) return;

  vhsakmt_remove_entry(dev, entry);
}

static bo_entry vhsakmt_rbt_search(vhsakmt_device_handle dev, void* addr) {
  vhsakmt_bo_handle bo;

  rbtree_key_t key = rbtree_key((uint64_t)addr, 0);
  pthread_mutex_lock(&dev->bo_handles_mutex);
  bo_entry n = rbtree_lookup_nearest(&dev->bo_rbt, &key, LKP_ADDR, RIGHT);
  pthread_mutex_unlock(&dev->bo_handles_mutex);
  if (n) {
    bo = vhsakmt_entry_to_bo_handle(n);
    if (bo->cpu_addr != addr) return NULL;
    return n;
  }

  return NULL;
}

static bo_entry vhsakmt_find_entry_by_addr(vhsakmt_device_handle dev, void* addr) {
  return vhsakmt_rbt_search(dev, addr);
}

vhsakmt_bo_handle vhsakmt_find_bo_by_addr(vhsakmt_device_handle dev, void* addr) {
  bo_entry entry = vhsakmt_find_entry_by_addr(dev, addr);

  if (entry) {
    vhsakmt_bo_handle bo = vhsakmt_entry_to_bo_handle(entry);
    if (!vhsakmt_is_mem_bo(bo)) return NULL;

    return bo;
  }

  return NULL;
}

static void vhsakmt_insert_userptr(vhsakmt_device_handle dev, vhsakmt_bo_handle userptr) {
  if (!(userptr->bo_type & VHSA_BO_USERPTR)) return;

  interval_tree_node_init(&userptr->itn, (unsigned long)userptr->cpu_addr,
                          (unsigned long)userptr->cpu_addr + userptr->size - 1UL);

  pthread_mutex_lock(&dev->bo_handles_mutex);
  hsakmt_interval_tree_insert(&dev->userptr_tree, &userptr->itn);
  userptr->in_itree = true;
  pthread_mutex_unlock(&dev->bo_handles_mutex);
}

/* Freeing a BO that is still linked here leaves a dangling node and the next
 * tree walk spins forever. */
static void vhsakmt_unlink_userptr(vhsakmt_device_handle dev, vhsakmt_bo_handle bo) {
  pthread_mutex_lock(&dev->bo_handles_mutex);
  if (bo->in_itree) {
    hsakmt_interval_tree_remove(&dev->userptr_tree, &bo->itn);
    bo->in_itree = false;
  }
  pthread_mutex_unlock(&dev->bo_handles_mutex);
}

static vhsakmt_bo_handle vhsakmt_find_userptr(vhsakmt_device_handle dev, unsigned long addr,
                                              unsigned long last) {
  interval_tree_node_t* n;

  pthread_mutex_lock(&dev->bo_handles_mutex);

  n = hsakmt_interval_tree_iter_first(&dev->userptr_tree, addr, last);

  while (n) {
    vhsakmt_bo_handle bo = (vhsakmt_bo_handle)((char*)n - offsetof(struct vhsakmt_bo, itn));
    if ((unsigned long)bo->cpu_addr <= addr &&
        ((unsigned long)bo->cpu_addr + bo->size - 1UL) >= last) {
      pthread_mutex_unlock(&dev->bo_handles_mutex);
      return bo;
    }
    n = hsakmt_interval_tree_iter_next(&dev->userptr_tree, n, addr, last);
  }

  pthread_mutex_unlock(&dev->bo_handles_mutex);

  return NULL;
}

static void vhsakmt_destroy_userptr(vhsakmt_device_handle dev, vhsakmt_bo_handle bo) {
  if (__atomic_load_n(&dev->vgdev->transport_error, __ATOMIC_ACQUIRE)) return;
  vhsakmt_unlink_userptr(dev, bo);
  vhsakmt_remove_bo(dev, bo);
  pthread_mutex_destroy(&bo->map_mutex);
  pthread_mutex_destroy(&bo->amdgpu_bo.lock);

  struct drm_gem_close drm_req = {
      .handle = bo->real.handle,
  };
  drmIoctl(dev->vgdev->fd, DRM_IOCTL_GEM_CLOSE, &drm_req);
  free(bo);
}

void* vhsakmt_gpu_va(vhsakmt_device_handle dev, void* va) {
  if (!vhsakmt_is_userptr(dev, va)) return va;

  bo_entry entry = vhsakmt_find_entry_by_addr(dev, va);

  if (entry) return vhsakmt_entry_to_bo_handle(entry)->host_addr;

  /* Registered userptrs live in the interval tree, not the rbtree. */
  vhsakmt_bo_handle bo = vhsakmt_find_userptr(dev, (unsigned long)va, (unsigned long)va);
  if (bo) return (char*)bo->host_addr + ((char*)va - (char*)bo->cpu_addr);

  return NULL;
}

int vhsakmt_bo_cpu_map(vhsakmt_bo_handle bo, void** cpu, void* fixed_cpu) {
  int r;

  pthread_mutex_lock(&bo->map_mutex);

  if (!bo->cpu_addr) {
    r = virtio_gpu_map_handle(bo->dev->vgdev, bo->real.handle, bo->size, cpu, fixed_cpu);
    if (r) {
      pthread_mutex_unlock(&bo->map_mutex);
      return r;
    }
    bo->cpu_addr = *cpu;
    atomic_fetch_add(&bo->real.map_count, 1);
  }
  pthread_mutex_unlock(&bo->map_mutex);

  return *cpu == MAP_FAILED;
}

int vhsakmt_bo_cpu_unmap(vhsakmt_bo_handle bo) {
  int r = __atomic_load_n(&bo->dev->vgdev->transport_error, __ATOMIC_ACQUIRE);
  if (r) return r;

  pthread_mutex_lock(&bo->map_mutex);

  if (!bo->cpu_addr || bo->real.map_count == 0) {
    pthread_mutex_unlock(&bo->map_mutex);
    return 0;
  }

  if (vhsakmt_atomic_dec_return(&bo->real.map_count) <= 0) {
    if (bo->bo_type & VHSA_BO_KFD_MEM) {
      virtio_gpu_unmap(bo->cpu_addr, bo->size);
      vhsakmt_reserve_va(VHSA_VPTR_TO_UINT64(bo->cpu_addr), bo->size);
      bo->cpu_addr = NULL;
    }
  }

  pthread_mutex_unlock(&bo->map_mutex);
  return r;
}

static int vhsakmt_destroy_handle(vhsakmt_device_handle dev, vhsakmt_bo_handle bo) {
  int r = virtio_gpu_destroy_handle(dev->vgdev, bo->real.handle);
  free(bo);

  return r;
}

int vhsakmt_init_host_blob(vhsakmt_device_handle dev, size_t size, uint32_t blob_type,
                           uint32_t blob_flag, uint32_t blob_id, uint32_t bo_type, void* va_handle,
                           vhsakmt_bo_handle* bo_handle) {
  int r;
  vhsakmt_bo_handle bo;
  struct drm_virtgpu_resource_create_blob args = {
      .blob_mem = blob_type,
      .size = size,
      .blob_id = blob_id,
      .blob_flags = blob_flag,
  };

  r = virtio_gpu_create_blob(dev->vgdev, &args);
  if (r) return -EINVAL;

  bo = calloc(1, sizeof(struct vhsakmt_bo));
  if (!bo) {
    virtio_gpu_destroy_handle(dev->vgdev, args.bo_handle);
    return -ENOMEM;
  }

  bo->dev = dev;
  bo->size = size;
  bo->real.alloc_size = size;
  bo->bo_type = bo_type;
  bo->host_addr = va_handle;
  pthread_mutex_init(&bo->map_mutex, NULL);
  pthread_mutex_init(&bo->amdgpu_bo.lock, NULL);
  atomic_store(&bo->real.map_count, 0);
  atomic_store(&bo->refcount, 1);
  bo->real.handle = args.bo_handle;

  virtio_gpu_res_id(dev->vgdev, bo->real.handle, &bo->real.res_id);

  *bo_handle = bo;
  return 0;
}

static int vhsakmt_init_userptr_blob(vhsakmt_device_handle dev,
                                     const struct vhsakmt_svm_map_params* p,
                                     void* addr, size_t size,
                                     vhsakmt_bo_handle* bo_handle, uint64_t* offset) {
  int r;
  if (p->read_only && !dev->vgdev->blob_readonly)
    return -EOPNOTSUPP;

  struct drm_virtgpu_resource_create_blob args = {
      .blob_mem = VIRTGPU_BLOB_MEM_GUEST,
      .blob_flags = p->read_only ? VIRTGPU_BLOB_FLAG_USE_READONLY : 0,
      .size = size,
      .userptr = (uint64_t)addr,
  };

  r = virtio_gpu_create_blob(dev->vgdev, &args);
  if (r < 0) return r;

  vhsakmt_bo_handle userptr = calloc(1, sizeof(struct vhsakmt_bo));
  if (!userptr) {
    virtio_gpu_destroy_handle(dev->vgdev, args.bo_handle);
    return -ENOMEM;
  }

  userptr->dev = dev;
  userptr->size = size;
  userptr->real.alloc_size = size;
  userptr->bo_type = VHSA_BO_USERPTR;
  userptr->cpu_addr = addr;
  userptr->flags = p->mem_flags;
  pthread_mutex_init(&userptr->map_mutex, NULL);
  pthread_mutex_init(&userptr->amdgpu_bo.lock, NULL);
  atomic_store(&userptr->real.map_count, 0);
  atomic_store(&userptr->refcount, 1);
  userptr->real.handle = args.bo_handle;

  virtio_gpu_res_id(dev->vgdev, userptr->real.handle, &userptr->real.res_id);

  *bo_handle = userptr;
  *offset = 0;
  return r;
}

int vhsakmt_create_mappable_blob_bo(vhsakmt_device_handle dev, size_t size, uint32_t blob_id,
                                    uint32_t bo_type, void* va_handle,
                                    vhsakmt_bo_handle* bo_handle) {
  int r;

  r = vhsakmt_init_host_blob(dev, size, VIRTGPU_BLOB_MEM_HOST3D, VIRTGPU_BLOB_FLAG_USE_MAPPABLE,
                             blob_id, bo_type, va_handle, bo_handle);
  if (r) return r;

  r = vhsakmt_bo_cpu_map(*bo_handle, &((*bo_handle)->cpu_addr), va_handle);
  if (r) {
    free(*bo_handle);
    *bo_handle = NULL;
    return -EINVAL;
  }

  if (va_handle && (va_handle != (*bo_handle)->cpu_addr))
    vhsa_warn("%s: target map: %p != real map: %p\n", __FUNCTION__, va_handle,
              (*bo_handle)->cpu_addr);

  vhsakmt_insert_bo(dev, *bo_handle, (*bo_handle)->cpu_addr, (*bo_handle)->size);
  return r;
}

HSAKMT_STATUS HSAKMTAPI vhsaKmtAllocMemoryAlign(HSAuint32 PreferredNode, HSAuint64 SizeInBytes,
                                                HSAuint64 Alignment, HsaMemFlags MemFlags,
                                                void** MemoryAddress) {
  CHECK_VIRTIO_KFD_OPEN();
  vhsakmt_device_handle dev = vhsakmt_dev();
  struct vhsakmt_ccmd_memory_rsp* rsp;
  vhsakmt_bo_handle bo;
  int r;
  struct vhsakmt_ccmd_memory_req req = {
      .hdr = VHSAKMT_CCMD(MEMORY, sizeof(struct vhsakmt_ccmd_memory_req)),
      .type = VHSAKMT_CCMD_MEMORY_ALLOC,
      .blob_id = vhsakmt_atomic_inc_return(&dev->next_blob_id),
      .alloc_args =
          {
              .PreferredNode = PreferredNode,
              .SizeInBytes = SizeInBytes,
              .MemFlags = MemFlags,
              .Alignment = Alignment,
          },
  };

  rsp = vhsakmt_alloc_rsp(dev, &req.hdr, sizeof(struct vhsakmt_ccmd_memory_rsp));
  if (!rsp) return -ENOMEM;

  vhsakmt_execbuf_cpu(dev, &req.hdr, __FUNCTION__);
  if (rsp->ret) return rsp->ret;

  if (!rsp->memory_handle) return -ENOMEM;

  r = vhsakmt_init_host_blob(dev, SizeInBytes, VIRTGPU_BLOB_MEM_HOST3D,
                             (vhsakmt_mappable(MemFlags) || MemFlags.ui32.NoAddress)
                                 ? VIRTGPU_BLOB_FLAG_USE_MAPPABLE : 0,
                             req.blob_id, VHSA_BO_KFD_MEM, (void*)rsp->memory_handle, &bo);
  if (r) return r;
  bo->flags = MemFlags;

  if (!vhsakmt_mappable(MemFlags)) {
    bo->cpu_addr = bo->host_addr;
    if (MemFlags.ui32.Scratch) {
      vhsakmt_set_scratch_area(dev, PreferredNode, (uint64_t)bo->cpu_addr, SizeInBytes);
      bo->bo_type |= VHSA_BO_SCRATCH;
    }
  } else {
    r = vhsakmt_bo_cpu_map(bo, &bo->cpu_addr, bo->host_addr);
    if (r) {
      free(bo);
      return -ENOMEM;
    }
  }

  if (!MemFlags.ui32.Scratch) vhsakmt_insert_bo(dev, bo, bo->cpu_addr, bo->size);

  *MemoryAddress = bo->cpu_addr;

  vhsa_debug("alloc mem addr: %p, host addr: %p, size: %lx, res-id: %d, handble: %d\n",
             *MemoryAddress, bo->host_addr, SizeInBytes, bo->real.res_id, bo->real.handle);

  return rsp->ret;
}

HSAKMT_STATUS HSAKMTAPI vhsaKmtAllocMemory(HSAuint32 PreferredNode, HSAuint64 SizeInBytes,
                                           HsaMemFlags MemFlags, void** MemoryAddress) {
  return vhsaKmtAllocMemoryAlign(PreferredNode, SizeInBytes, 0, MemFlags, MemoryAddress);
}

/* VMM (hsa_amd_vmem_*) support over virtio-gpu.
 *
 * A physical memory handle (HsaMemFlags.NoAddress) is created as a mappable host
 * blob (USE_MAPPABLE) but is not CPU-mapped at allocation time because it has no
 * VA yet. When ROCr later maps the handle into a reserved VA (via the virtio
 * driver Map()), vhsaKmtVirtioMapHandleToVA() blob-maps the owning allocation at
 * that VA (MAP_FIXED) so CPU accesses to the VMM-mapped range resolve, mirroring
 * the GPU-side amdgpu VA mapping. MemoryHandle is the physical vhsakmt_bo (the
 * value stored in core::DriverMemoryHandle::handle). */
HSAKMT_STATUS HSAKMTAPI vhsaKmtVirtioMapHandleToVA(void* MemoryHandle, void* Va, HSAuint64 Size) {
  CHECK_VIRTIO_KFD_OPEN();

  vhsakmt_bo_handle bo = (vhsakmt_bo_handle)MemoryHandle;
  if (!bo) return HSAKMT_STATUS_INVALID_HANDLE;

  void* cpu = Va;
  int r = virtio_gpu_map_handle(bo->dev->vgdev, bo->real.handle, Size, &cpu, Va);
  if (r || cpu != Va) {
    vhsa_err("%s: blob map failed va=%p size=%lx handle=%u r=%d cpu=%p\n", __FUNCTION__, Va, Size,
             bo->real.handle, r, cpu);
    return HSAKMT_STATUS_ERROR;
  }

  vhsa_debug("%s: mapped blob handle=%u at va=%p size=%lx\n", __FUNCTION__, bo->real.handle, Va,
             Size);
  return HSAKMT_STATUS_SUCCESS;
}

HSAKMT_STATUS HSAKMTAPI vhsaKmtVirtioUnmapHandleFromVA(void* Va, HSAuint64 Size) {
  CHECK_VIRTIO_KFD_OPEN();

  if (__atomic_load_n(&vhsakmt_dev()->vgdev->transport_error, __ATOMIC_ACQUIRE))
    return HSAKMT_STATUS_ERROR;
  virtio_gpu_unmap(Va, Size);
  return HSAKMT_STATUS_SUCCESS;
}

int vhsakmt_bo_free(vhsakmt_device_handle dev, vhsakmt_bo_handle bo) {
  bo_entry entry;
  int r;

  r = __atomic_load_n(&dev->vgdev->transport_error, __ATOMIC_ACQUIRE);
  if (r) return r;
  if (vhsakmt_atomic_dec_return(&bo->refcount) > 0) return 0;

  entry = vhsakmt_bo_handle_to_entry(bo);
  if (entry->key.addr == 0 && entry->key.size == 0) return -EINVAL;

  /* do not free BOs of queue, let them be freed with queue */
  if (bo->bo_type & VHSA_BO_QUEUE_DOORBELL) {
    vhsa_err("%s: Try to free VHSA_BO_QUEUE_DOORBELL memory: %p\n", __FUNCTION__, bo->cpu_addr);
    return 0;
  }

  vhsakmt_remove_bo(dev, bo);

  if (bo->cpu_addr) vhsakmt_bo_cpu_unmap(bo);

  if (bo->event) free(bo->event);

  if (bo->amdgpu_bo.gl_meta_data) free(bo->amdgpu_bo.gl_meta_data);

  pthread_mutex_destroy(&bo->map_mutex);
  pthread_mutex_destroy(&bo->amdgpu_bo.lock);

  r = vhsakmt_destroy_handle(dev, bo);

  return r;
}

static void vhsakmt_remove_userptr_bo(vhsakmt_device_handle dev, vhsakmt_bo_handle bo) {
  if (__atomic_load_n(&dev->vgdev->transport_error, __ATOMIC_ACQUIRE)) return;
  vhsakmt_unlink_userptr(dev, bo);
  vhsakmt_remove_bo(dev, bo);
  free(bo);
}

static void vhsakmt_discard_userptr(vhsakmt_device_handle dev, vhsakmt_bo_handle bo) {
  if (__atomic_load_n(&dev->vgdev->transport_error, __ATOMIC_ACQUIRE)) return;
  vhsakmt_unlink_userptr(dev, bo);
  virtio_gpu_destroy_handle(dev->vgdev, bo->real.handle);
  pthread_mutex_destroy(&bo->map_mutex);
  pthread_mutex_destroy(&bo->amdgpu_bo.lock);
  free(bo);
}

HSAKMT_STATUS HSAKMTAPI vhsaKmtFreeMemory(void* MemoryAddress, HSAuint64 SizeInBytes) {
  CHECK_VIRTIO_KFD_OPEN();

  vhsakmt_device_handle dev = vhsakmt_dev();
  vhsakmt_bo_handle bo = vhsakmt_find_bo_by_addr(dev, MemoryAddress);
  if (!bo) return HSAKMT_STATUS_SUCCESS;

  vhsa_debug("%s: addr: %p, size: %lx, res_id: %d\n", __FUNCTION__, MemoryAddress, SizeInBytes,
             bo->real.res_id);

  return vhsakmt_bo_free(dev, bo);
}

HSAKMT_STATUS HSAKMTAPI vhsaKmtMapMemoryToGPUNodes(void* MemoryAddress, HSAuint64 MemorySizeInBytes,
                                                   HSAuint64* AlternateVAGPU,
                                                   HsaMemFlags MemFlags,
                                                   HSAuint64 NumberOfNodes, HSAuint32* NodeArray) {
  CHECK_VIRTIO_KFD_OPEN();

  vhsakmt_device_handle dev = vhsakmt_dev();
  size_t req_len =
      VHSA_ALIGN_UP(sizeof(struct vhsakmt_ccmd_memory_req) + NumberOfNodes * sizeof(*NodeArray), 8);
  struct vhsakmt_ccmd_memory_req* req;
  struct vhsakmt_ccmd_memory_rsp* rsp;
  vhsakmt_bo_handle bo;
  uint64_t addr_offset = 0;

  req = (void*)calloc(1, req_len);
  if (!req) return -ENOMEM;
  req->hdr = VHSAKMT_CCMD(MEMORY, req_len);
  req->type = VHSAKMT_CCMD_MEMORY_MAP_TO_GPU_NODES;
  req->map_to_GPU_nodes_args.MemorySizeInBytes = MemorySizeInBytes;
  req->map_to_GPU_nodes_args.NumberOfNodes = NumberOfNodes;

  bo = vhsakmt_find_bo_by_addr(dev, MemoryAddress);
  if (bo) {
    req->map_to_GPU_nodes_args.MemoryAddress = (uint64_t)bo->host_addr;
    if (bo->bo_type & VHSA_BO_USERPTR) vhsakmt_remove_userptr_bo(dev, bo);
  } else if (!dev->use_svm) {
    bo = vhsakmt_find_userptr(dev, (uint64_t)MemoryAddress,
                              (uint64_t)MemoryAddress + MemorySizeInBytes - 1UL);
    if (bo) {
      req->res_id = bo->real.res_id;
      req->map_to_GPU_nodes_args.MemoryAddress = (uint64_t)bo->host_addr;
      req->map_to_GPU_nodes_args.MemorySizeInBytes = (uint64_t)bo->size;
      addr_offset = (uint64_t)MemoryAddress - (uint64_t)bo->cpu_addr;
    }

  }

  if (!bo) {
    free(req);
    return HSAKMT_STATUS_INVALID_HANDLE;
  }

  memcpy(req->payload, NodeArray, NumberOfNodes * sizeof(*NodeArray));

  rsp = vhsakmt_alloc_rsp(dev, &req->hdr, sizeof(struct vhsakmt_ccmd_memory_rsp));
  if (!rsp) {
    free(req);
    return -ENOMEM;
  }

  vhsakmt_execbuf_cpu(dev, &req->hdr, __FUNCTION__);
  if (rsp->ret) {
    free(req);
    return rsp->ret;
  }

  if (!dev->use_svm)
    rsp->alternate_vagpu += addr_offset;

  *AlternateVAGPU = rsp->alternate_vagpu;

  vhsa_debug("%s: gva: %p, hva: 0x%lx, size: %lx, AlternateVAGPU: %lx, ret: %d\n", __FUNCTION__,
             MemoryAddress, req->map_to_GPU_nodes_args.MemoryAddress, MemorySizeInBytes,
             *AlternateVAGPU, rsp->ret);

  free(req);
  return rsp->ret;
}

HSAKMT_STATUS HSAKMTAPI vhsaKmtUnmapMemoryToGPU(void* MemoryAddress) {
  CHECK_VIRTIO_KFD_OPEN();

  vhsakmt_device_handle dev = vhsakmt_dev();
  vhsakmt_bo_handle bo = vhsakmt_find_bo_by_addr(dev, MemoryAddress);
  if (!bo) return HSAKMT_STATUS_SUCCESS;

  struct vhsakmt_ccmd_memory_rsp* rsp;
  struct vhsakmt_ccmd_memory_req req = {
      .hdr = VHSAKMT_CCMD(MEMORY, sizeof(struct vhsakmt_ccmd_memory_req)),
      .type = VHSAKMT_CCMD_MEMORY_UNMAP_TO_GPU,
      .MemoryAddress = (uint64_t)bo->host_addr,
  };

  rsp = vhsakmt_alloc_rsp(dev, &req.hdr, sizeof(struct vhsakmt_ccmd_memory_rsp));
  if (!rsp) return -ENOMEM;

  vhsakmt_execbuf_cpu(dev, &req.hdr, __FUNCTION__);

  vhsa_debug("%s: gva: %p, hva: 0x%lx\n", __FUNCTION__, MemoryAddress, req.MemoryAddress);

  return rsp->ret;
}

HSAKMT_STATUS HSAKMTAPI vhsaKmtAvailableMemory(HSAuint32 Node, HSAuint64* AvailableBytes) {
  CHECK_VIRTIO_KFD_OPEN();

  vhsakmt_device_handle dev = vhsakmt_dev();
  struct vhsakmt_ccmd_memory_rsp* rsp;
  struct vhsakmt_ccmd_memory_req req = {
      .hdr = VHSAKMT_CCMD(MEMORY, sizeof(struct vhsakmt_ccmd_memory_req)),
      .type = VHSAKMT_CCMD_MEMORY_AVAIL_MEM,
      .Node = Node,
  };

  rsp = vhsakmt_alloc_rsp(dev, &req.hdr, sizeof(struct vhsakmt_ccmd_memory_rsp));
  if (!rsp) return -ENOMEM;

  vhsakmt_execbuf_cpu(dev, &req.hdr, __FUNCTION__);
  *AvailableBytes = rsp->available_bytes;

  return rsp->ret;
}

static int vhsakmt_create_scratch_map_memory(vhsakmt_device_handle dev, void* MemoryAddress,
                                             HSAuint64 MemorySizeInBytes,
                                             HSAuint64* AlternateVAGPU) {
  vhsakmt_bo_handle out;
  int r;
  struct vhsakmt_ccmd_memory_req req = {
      .hdr = VHSAKMT_CCMD(MEMORY, sizeof(struct vhsakmt_ccmd_memory_req)),
      .type = VHSAKMT_CCMD_MEMORY_MAP_MEM_TO_GPU,
      .blob_id = vhsakmt_atomic_inc_return(&dev->next_blob_id),
      .map_to_GPU_args =
          {
              .MemoryAddress = (uint64_t)MemoryAddress,
              .MemorySizeInBytes = MemorySizeInBytes,
              .need_create_bo = true,
          },
  };

  struct vhsakmt_ccmd_memory_rsp* rsp =
      vhsakmt_alloc_rsp(dev, &req.hdr, sizeof(struct vhsakmt_ccmd_memory_rsp));
  if (!rsp) return -ENOMEM;

  vhsakmt_execbuf_cpu(dev, &req.hdr, __FUNCTION__);

  if (rsp->ret) return rsp->ret;

  r = vhsakmt_init_host_blob(dev, MemorySizeInBytes, VIRTGPU_BLOB_MEM_HOST3D, 0, req.blob_id,
                             VHSA_BO_SCRATCH_MAP, NULL, &out);
  if (r) return r;

  // TODO: insert scratch bo into rbtree, or insert it in dev nodes.

  out->flags.ui32.Scratch = 1;
  out->cpu_addr = MemoryAddress;
  out->host_addr = (void*)rsp->memory_handle;
  *AlternateVAGPU = rsp->alternate_vagpu;

  vhsa_debug(
      "%s: create scratch memory, gva: %p, memory_handle: 0x%p, alternate_vagpu: %p, size: %lx\n",
      __FUNCTION__, MemoryAddress, (void*)rsp->memory_handle, (void*)rsp->alternate_vagpu,
      MemorySizeInBytes);

  return rsp->ret;
}

HSAKMT_STATUS HSAKMTAPI vhsaKmtMapMemoryToGPU(void* MemoryAddress, HSAuint64 MemorySizeInBytes,
                                              HSAuint64* AlternateVAGPU) {
  CHECK_VIRTIO_KFD_OPEN();

  vhsakmt_device_handle dev = vhsakmt_dev();
  struct vhsakmt_ccmd_memory_rsp* rsp;
  vhsakmt_bo_handle bo = vhsakmt_find_bo_by_addr(dev, MemoryAddress);
  if (!bo && vhsakmt_is_scratch_mem(dev, MemoryAddress))
    return vhsakmt_create_scratch_map_memory(dev, MemoryAddress, MemorySizeInBytes, AlternateVAGPU);

  struct vhsakmt_ccmd_memory_req req = {
      .hdr = VHSAKMT_CCMD(MEMORY, sizeof(struct vhsakmt_ccmd_memory_req)),
      .type = VHSAKMT_CCMD_MEMORY_MAP_MEM_TO_GPU,
      .map_to_GPU_args =
          {
              .MemoryAddress = bo ? (uint64_t)bo->host_addr : (uint64_t)MemoryAddress,
              .MemorySizeInBytes = MemorySizeInBytes,
          },
  };

  if (bo && (bo->bo_type & VHSA_BO_USERPTR)) {
    vhsakmt_remove_userptr_bo(dev, bo);
  } else if (!bo) {
    bo = vhsakmt_find_userptr(dev, (uint64_t)MemoryAddress,
                              (uint64_t)MemoryAddress + MemorySizeInBytes - 1UL);
    if (bo)
      req.map_to_GPU_args.MemoryAddress =
          (uint64_t)bo->host_addr + ((char*)MemoryAddress - (char*)bo->cpu_addr);
  }

  if (!bo) return HSAKMT_STATUS_INVALID_HANDLE;

  rsp = vhsakmt_alloc_rsp(dev, &req.hdr, sizeof(struct vhsakmt_ccmd_memory_rsp));
  if (!rsp) return -ENOMEM;

  vhsakmt_execbuf_cpu(dev, &req.hdr, __FUNCTION__);

  vhsa_debug("%s: gva: %p, hva: 0x%lx, size: %lx\n", __FUNCTION__, MemoryAddress, req.MemoryAddress,
             MemorySizeInBytes);

  *AlternateVAGPU = rsp->alternate_vagpu;

  return rsp->ret;
}

static int vhsakmt_map_userptr(vhsakmt_device_handle dev, void* addr, size_t size, uint32_t res_id,
                               uint64_t* userptr_handle) {
  struct vhsakmt_ccmd_memory_req req = {
      .hdr = VHSAKMT_CCMD(MEMORY, sizeof(struct vhsakmt_ccmd_memory_req)),
      .type = VHSAKMT_CCMD_MEMORY_MAP_USERPTR,
      .res_id = res_id,
  };
  struct vhsakmt_ccmd_memory_rsp* rsp =
      vhsakmt_alloc_rsp(dev, &req.hdr, sizeof(struct vhsakmt_ccmd_memory_rsp));
  if (!rsp) return -ENOMEM;

  rsp->map_userptr_rsp.userptr_handle = 0;
  vhsakmt_execbuf_cpu(dev, &req.hdr, __FUNCTION__);

  *userptr_handle = rsp->map_userptr_rsp.userptr_handle;
  return rsp->ret;
}

static vhsakmt_bo_handle vhsakmt_map_to_gpu(const struct vhsakmt_svm_map_params* p) {
  vhsakmt_device_handle dev = vhsakmt_dev();
  void* addr = p->addr;
  size_t size = p->size;
  size_t page_size = getpagesize();
  size_t addr_offset = (uint64_t)addr % page_size;
  void* blob_addr;
  size_t blob_size;
  uint64_t userptr_offset = 0, userptr_handle = 0;
  vhsakmt_bo_handle userptr;
  int r_init;
  int r;

  /* The kernel rejects a userptr whose base or size is not page aligned. */
  blob_addr = (void*)((uint64_t)addr - addr_offset);
  blob_size = VHSA_ALIGN_UP(size + addr_offset, page_size);

  vhsa_debug("%s: addr: %p, size: 0x%lx, offset: 0x%lx, blob_addr: %p, blob_size: 0x%lx\n",
             __FUNCTION__, addr, size, addr_offset, blob_addr, blob_size);

  r_init = vhsakmt_init_userptr_blob(dev, p, blob_addr, blob_size, &userptr, &userptr_offset);
  if (r_init < 0) {
    vhsa_debug("%s: userptr create failed at address: %p, ret = %d\n", __FUNCTION__, addr, r_init);
    return NULL;
  }

  r = vhsakmt_map_userptr(dev, addr, size, userptr->real.res_id, &userptr_handle);
  if (r || !userptr_handle) {
    vhsa_debug("%s: map userptr failed at address: %p, ret = %d\n", __FUNCTION__, addr, r);
    vhsakmt_discard_userptr(dev, userptr);
    return NULL;
  }

  userptr->host_addr =
      VHSA_UINT64_TO_VPTR(VHSA_VPTR_TO_UINT64(userptr_handle) + addr_offset);

  if (r_init > 0) {
    vhsa_debug("%s: userptr: %p already registered, offset: %lx\n", __FUNCTION__, addr,
               userptr_offset);
    userptr->host_addr =
        VHSA_UINT64_TO_VPTR(VHSA_VPTR_TO_UINT64(userptr->host_addr) + userptr_offset);
  }

  vhsakmt_insert_userptr(dev, userptr);

  vhsa_debug("%s: gva: %p, cpu_addr: %p, hva: %p, size: %lx, offset: %lx, blob_size: 0x%lx\n",
             __FUNCTION__, addr, userptr->cpu_addr, userptr->host_addr, size, addr_offset,
             blob_size);
  return userptr;
}

HSAKMT_STATUS HSAKMTAPI vhsaKmtRegisterMemoryWithFlags(void* MemoryAddress,
                                                       HSAuint64 MemorySizeInBytes,
                                                       HsaMemFlags MemFlags) {
  CHECK_VIRTIO_KFD_OPEN();

  vhsakmt_device_handle dev = vhsakmt_dev();
  struct vhsakmt_ccmd_memory_rsp* rsp;
  vhsakmt_bo_handle userptr;
  struct vhsakmt_ccmd_memory_req req = {
      .hdr = VHSAKMT_CCMD(MEMORY, sizeof(struct vhsakmt_ccmd_memory_req)),
      .type = VHSAKMT_CCMD_MEMORY_REG_MEM_WITH_FLAG,
      .reg_mem_with_flag =
          {
              .MemorySizeInBytes = MemorySizeInBytes,
              .MemFlags = MemFlags,
          },
  };

  /* no need to register memory from lihsakmt / not a userptr */
  if (!vhsakmt_is_userptr(dev, MemoryAddress)) return HSAKMT_STATUS_SUCCESS;

  /* Reject before the ioctl: the kernel would otherwise pin every page and
   * round-trip to the host before anything could decline. */
  if (!dev->userptr_enabled) return HSAKMT_STATUS_ERROR;
  int ret = vhsakmt_require_wire_features(dev, VHSAKMT_WIRE_FEATURE_USERPTR_LIFETIME);
  if (ret)
    return ret == -EOPNOTSUPP ? HSAKMT_STATUS_NOT_SUPPORTED : HSAKMT_STATUS_ERROR;
  if (MemFlags.ui32.ReadOnly && !dev->vgdev->blob_readonly)
    return HSAKMT_STATUS_NOT_SUPPORTED;

  {
    vhsakmt_bo_handle bo = vhsakmt_find_userptr(dev, (uint64_t)MemoryAddress,
                                                (uint64_t)MemoryAddress + MemorySizeInBytes - 1UL);
    if (bo) {
      if (bo->flags.ui32.ReadOnly != MemFlags.ui32.ReadOnly)
        return HSAKMT_STATUS_MEMORY_ALREADY_REGISTERED;
      vhsa_debug(
          "%s: memory already registered, MemoryAddress:%p, bo address: %p, size: %x, "
          "res_id: %d, count: %d\n",
          __FUNCTION__, MemoryAddress, bo->cpu_addr, bo->size, bo->real.res_id, bo->refcount);
      (void)vhsakmt_atomic_inc_return(&bo->refcount);
      return HSAKMT_STATUS_SUCCESS;
    }
  }

  struct vhsakmt_svm_map_params map_params = {
      .addr = MemoryAddress,
      .size = MemorySizeInBytes,
      .use_svm = dev->use_svm,
      .read_only = MemFlags.ui32.ReadOnly,
      .mem_flags = MemFlags,
  };
  userptr = vhsakmt_map_to_gpu(&map_params);

  if (!userptr) {
    vhsa_debug(
        "%s: register memory failed at address: %p, size: %lx (vhsakmt_map_to_gpu returned %p)\n",
        __FUNCTION__, MemoryAddress, MemorySizeInBytes, userptr);
    return HSAKMT_STATUS_ERROR;
  }

  req.reg_mem_with_flag.MemoryAddress = (uint64_t)userptr->host_addr;
  req.res_id = userptr->real.res_id;

  rsp = vhsakmt_alloc_rsp(dev, &req.hdr, sizeof(struct vhsakmt_ccmd_memory_rsp));
  if (!rsp) {
    vhsakmt_discard_userptr(dev, userptr);
    return HSAKMT_STATUS_NO_MEMORY;
  }

  vhsakmt_execbuf_cpu(dev, &req.hdr, __FUNCTION__);
  HSAKMT_STATUS status = rsp->ret;
  if (status != HSAKMT_STATUS_SUCCESS)
    vhsakmt_discard_userptr(dev, userptr);
  return status;
}

HSAKMT_STATUS HSAKMTAPI vhsaKmtRegisterMemory(void* MemoryAddress, HSAuint64 MemorySizeInBytes) {
  CHECK_VIRTIO_KFD_OPEN();

  HsaMemFlags flags = {0};
  flags.ui32.CoarseGrain = 1;
  flags.ui32.ExtendedCoherent = 0;

  return vhsaKmtRegisterMemoryWithFlags(MemoryAddress, MemorySizeInBytes, flags);
}

HSAKMT_STATUS HSAKMTAPI vhsaKmtRegisterMemoryToNodes(void* MemoryAddress,
                                                     HSAuint64 MemorySizeInBytes,
                                                     HSAuint32 NumberOfNodes,
                                                     HSAuint32* NodeArray) {
  CHECK_VIRTIO_KFD_OPEN();

  // Not used in ROCR so no implementation is performed here.
  return HSAKMT_STATUS_NOT_IMPLEMENTED;
}

static int vhsakmt_remove_clgl_bo(vhsakmt_device_handle dev, vhsakmt_bo_handle bo) {
  struct vhsakmt_ccmd_memory_rsp* rsp;
  struct vhsakmt_ccmd_memory_req req = {
      .hdr = VHSAKMT_CCMD(MEMORY, sizeof(struct vhsakmt_ccmd_memory_req)),
      .type = VHSAKMT_CCMD_MEMORY_DEREG_MEM,
      .res_id = bo->real.res_id,
      .MemoryAddress = (uint64_t)bo->cpu_addr,
  };

  rsp = vhsakmt_alloc_rsp(dev, &req.hdr, sizeof(struct vhsakmt_ccmd_memory_rsp));
  if (!rsp) return -ENOMEM;

  int ret = vhsakmt_execbuf_cpu(dev, &req.hdr, __FUNCTION__);
  if (!ret) ret = rsp->ret;
  if (ret) {
    vhsa_err("%s: deregister failed clgl memory gva: %p\n", __FUNCTION__, bo->cpu_addr);
    return ret;
  }

  vhsa_debug("%s: deregister clgl memory gva: %p\n", __FUNCTION__, bo->cpu_addr);
  return vhsakmt_bo_free(dev, bo);
}

static int vhsakmt_deregister_userptr(vhsakmt_device_handle dev, void* MemoryAddress) {
  int ret = __atomic_load_n(&dev->vgdev->transport_error, __ATOMIC_ACQUIRE);
  if (ret) return ret;
  size_t page_size = getpagesize();
  unsigned long aligned_addr = ((uint64_t)MemoryAddress / page_size) * page_size;
  vhsakmt_bo_handle to_free = NULL;
  interval_tree_node_t* n;

  pthread_mutex_lock(&dev->bo_handles_mutex);

  /* Registration bumps the refcount of the bo CONTAINING the range, so match
   * the same bo here rather than requiring an exact base address. */
  n = hsakmt_interval_tree_iter_first(&dev->userptr_tree, aligned_addr, aligned_addr);
  while (n) {
    vhsakmt_bo_handle bo = (vhsakmt_bo_handle)((char*)n - offsetof(struct vhsakmt_bo, itn));
    if ((unsigned long)bo->cpu_addr <= aligned_addr &&
        (unsigned long)bo->cpu_addr + bo->size - 1UL >= aligned_addr) {
      vhsa_debug("%s: found userptr: %p, size: %x, res_id: %d, count: %d\n", __FUNCTION__,
                 bo->cpu_addr, bo->size, bo->real.res_id, bo->refcount);

      if (vhsakmt_atomic_dec_return(&bo->refcount) <= 0) {
        vhsa_debug("%s: destroying userptr: %p, size: %x, res_id: %d\n", __FUNCTION__,
                   bo->cpu_addr, bo->size, bo->real.res_id);

        hsakmt_interval_tree_remove(&dev->userptr_tree, &bo->itn);
        bo->in_itree = false;
        to_free = bo;
      }
      break;
    }
    n = hsakmt_interval_tree_iter_next(&dev->userptr_tree, n, aligned_addr, aligned_addr);
  }

  pthread_mutex_unlock(&dev->bo_handles_mutex);

  if (to_free) vhsakmt_destroy_userptr(dev, to_free);

  return 0;
}

HSAKMT_STATUS HSAKMTAPI vhsaKmtDeregisterMemory(void* MemoryAddress) {
  CHECK_VIRTIO_KFD_OPEN();

  vhsakmt_device_handle dev = vhsakmt_dev();
  vhsakmt_bo_handle bo = vhsakmt_find_bo_by_addr(dev, MemoryAddress);

  if (bo && (bo->bo_type & VHSA_BO_AMDGPU)) return vhsakmt_remove_clgl_bo(dev, bo);

  return vhsakmt_deregister_userptr(dev, MemoryAddress);
}

static vhsakmt_bo_handle vhsakmt_pointer_info_bo_locked(vhsakmt_device_handle dev,
                                                      uintptr_t address, uint64_t* offset) {
  rbtree_key_t key = rbtree_key(address, 0);
  bo_entry entry = rbtree_lookup_nearest(&dev->bo_rbt, &key, LKP_ADDR, LEFT);
  vhsakmt_bo_handle bo = entry ? vhsakmt_entry_to_bo_handle(entry) : NULL;
  if (bo && vhsakmt_is_mem_bo(bo) && address >= entry->key.addr &&
      address - entry->key.addr < bo->size) {
    *offset = address - entry->key.addr;
    return bo;
  }

  for (entry = rbtree_min_max(&dev->bo_rbt, LEFT); entry;
       entry = hsakmt_rbtree_next(&dev->bo_rbt, entry)) {
    bo = vhsakmt_entry_to_bo_handle(entry);
    if (vhsakmt_is_mem_bo(bo) && bo->host_addr && address >= (uintptr_t)bo->host_addr &&
        address - (uintptr_t)bo->host_addr < bo->size) {
      *offset = address - (uintptr_t)bo->host_addr;
      return bo;
    }
  }

  interval_tree_node_t* node = hsakmt_interval_tree_iter_first(&dev->userptr_tree, 0, ULONG_MAX);
  while (node) {
    bo = (vhsakmt_bo_handle)((char*)node - offsetof(struct vhsakmt_bo, itn));
    uintptr_t base = (uintptr_t)bo->cpu_addr;
    if (address < base || address - base >= bo->size) base = (uintptr_t)bo->host_addr;
    if (base && address >= base && address - base < bo->size) {
      *offset = address - base;
      return bo;
    }
    node = hsakmt_interval_tree_iter_next(&dev->userptr_tree, node, 0, ULONG_MAX);
  }
  return NULL;
}

HSAKMT_STATUS HSAKMTAPI vhsaKmtQueryPointerInfo(const void* Pointer, HsaPointerInfo* PointerInfo) {
  CHECK_VIRTIO_KFD_OPEN();

  if (!PointerInfo) return HSAKMT_STATUS_INVALID_PARAMETER;
  memset(PointerInfo, 0, sizeof(*PointerInfo));
  if (!Pointer) return HSAKMT_STATUS_INVALID_PARAMETER;
  vhsakmt_device_handle dev = vhsakmt_dev();
  int ret = vhsakmt_require_wire_pointers(dev);
  if (ret) return ret;
  uint64_t offset = 0;
  pthread_mutex_lock(&dev->bo_handles_mutex);
  vhsakmt_bo_handle bo = vhsakmt_pointer_info_bo_locked(dev, (uintptr_t)Pointer, &offset);
  if (!bo || !bo->host_addr || offset > UINT64_MAX - (uintptr_t)bo->host_addr) {
    pthread_mutex_unlock(&dev->bo_handles_mutex);
    return HSAKMT_STATUS_INVALID_HANDLE;
  }
  uint64_t address = (uintptr_t)bo->host_addr + offset;
  uint32_t res_id = bo->real.res_id;
  pthread_mutex_unlock(&dev->bo_handles_mutex);
  struct vhsakmt_ccmd_query_info_rsp* rsp;
  struct vhsakmt_ccmd_query_info_req req = {
      .hdr = VHSAKMT_CCMD(QUERY_INFO, sizeof(struct vhsakmt_ccmd_query_info_req)),
      .type = VHSAKMT_CCMD_QUERY_POINTER_INFO_V2,
      .pointer_info_args = {
          .address = address,
          .res_id = res_id,
      },
  };

  rsp = vhsakmt_alloc_rsp(dev, &req.hdr,
                          sizeof(struct vhsakmt_ccmd_query_info_rsp) +
                              2 * VHSAKMT_MEMORY_MAX_NODES * sizeof(uint32_t));
  if (!rsp) return -ENOMEM;

  rsp->ret = -EOPNOTSUPP;
  ret = vhsakmt_execbuf_cpu(dev, &req.hdr, __FUNCTION__);
  if (ret) return ret;
  if (rsp->ret) return rsp->ret;
  if (rsp->hdr.len < sizeof(*rsp)) return -EIO;
  HsaPointerInfo info = rsp->ptr_info;
  if (info.NRegisteredNodes > VHSAKMT_MEMORY_MAX_NODES ||
      info.NMappedNodes > VHSAKMT_MEMORY_MAX_NODES)
    return -EOVERFLOW;
  uint32_t count = info.NRegisteredNodes + info.NMappedNodes;
  if (rsp->hdr.len < sizeof(*rsp) + count * sizeof(uint32_t)) return -EIO;

  pthread_mutex_lock(&dev->bo_handles_mutex);
  bo = vhsakmt_pointer_info_bo_locked(dev, (uintptr_t)Pointer, &offset);
  if (!bo || bo->real.res_id != res_id || !bo->host_addr ||
      offset > UINT64_MAX - (uintptr_t)bo->host_addr ||
      (uintptr_t)bo->host_addr + offset != address) {
    pthread_mutex_unlock(&dev->bo_handles_mutex);
    return HSAKMT_STATUS_INVALID_HANDLE;
  }
  if (info.NRegisteredNodes)
    memcpy(bo->registered_nodes, rsp->payload, info.NRegisteredNodes * sizeof(uint32_t));
  if (info.NMappedNodes)
    memcpy(bo->mapped_nodes, rsp->payload + info.NRegisteredNodes * sizeof(uint32_t),
           info.NMappedNodes * sizeof(uint32_t));
  info.RegisteredNodes = info.NRegisteredNodes ? bo->registered_nodes : NULL;
  info.MappedNodes = info.NMappedNodes ? bo->mapped_nodes : NULL;
  info.CPUAddress = NULL;
  if (info.Type == HSA_POINTER_ALLOCATED || info.Type == HSA_POINTER_REGISTERED_USER) {
    info.CPUAddress = bo->cpu_addr;
  }
  info.UserData = bo->user_data;
  *PointerInfo = info;
  pthread_mutex_unlock(&dev->bo_handles_mutex);
  return HSAKMT_STATUS_SUCCESS;
}

HSAKMT_STATUS HSAKMTAPI vhsaKmtGetTileConfig(HSAuint32 NodeId, HsaGpuTileConfig* config) {
  CHECK_VIRTIO_KFD_OPEN();

  vhsakmt_device_handle dev = vhsakmt_dev();
  uint8_t* config_cpy_addr = NULL;
  struct vhsakmt_ccmd_query_info_rsp* rsp;
  unsigned req_len = sizeof(struct vhsakmt_ccmd_query_info_req);
  unsigned rsp_len = sizeof(struct vhsakmt_ccmd_query_info_rsp) +
      config->NumTileConfigs * sizeof(HSAuint32) + config->NumMacroTileConfigs * sizeof(HSAuint32);

  struct vhsakmt_ccmd_query_info_req req = {
      .hdr = VHSAKMT_CCMD(QUERY_INFO, req_len),
      .type = VHSAKMT_CCMD_QUERY_TILE_CONFIG,
      .tile_config_args.NodeId = NodeId,
      .tile_config_args.config = *config,
  };

  rsp = vhsakmt_alloc_rsp(dev, &req.hdr, rsp_len);
  if (!rsp) return -ENOMEM;

  vhsakmt_execbuf_cpu(dev, &req.hdr, __FUNCTION__);

  memcpy(config, &rsp->tile_config_rsp, sizeof(HsaGpuTileConfig));
  config_cpy_addr = ((uint8_t*)rsp->payload);
  memcpy(config->TileConfig, config_cpy_addr, config->NumTileConfigs * sizeof(HSAuint32));
  config_cpy_addr += config->NumTileConfigs * sizeof(HSAuint32);
  memcpy(config->MacroTileConfig, config_cpy_addr, config->NumMacroTileConfigs * sizeof(HSAuint32));

  return rsp->ret;
}

static int vhsakmt_create_amdgpu_bo(vhsakmt_device_handle dev, void* addr, size_t size,
                                    uint32_t res_id, uint32_t bo_handle, void* meta_data) {
  vhsakmt_bo_handle out = calloc(1, sizeof(struct vhsakmt_bo));
  if (!out) return -ENOMEM;

  out->dev = dev;
  out->size = size;
  pthread_mutex_init(&out->amdgpu_bo.lock, NULL);
  atomic_store(&out->real.map_count, 0);
  atomic_store(&out->refcount, 1);

#ifdef CLGL_EXPORT_RESID
  out->real.res_id = GraphicsResourceHandle;
#else
  out->real.res_id = res_id;
#endif

  /* GL bo handle from GL context*/
  out->real.handle = bo_handle;
  out->bo_type |= VHSA_BO_AMDGPU;
  if (meta_data) out->amdgpu_bo.gl_meta_data = meta_data;

  out->host_addr = addr;

  vhsakmt_insert_bo(dev, out, addr, out->size);

  return 0;
}

int vhsakmt_handle_to_resid(vhsakmt_device_handle dev, uint32_t handle,
                            uint32_t* res_id, uint32_t* bo_handle) {
  int r = drmPrimeFDToHandle(dev->vgdev->fd, handle, bo_handle);
  if (r) {
    vhsa_err("%s: drmPrimeFDToHandle failed for handle: %u\n", __FUNCTION__, handle);
    return r;
  }

  virtio_gpu_res_id(dev->vgdev, *bo_handle, res_id);

  vhsa_debug("%s: drm handle: %d, bo_handle: %d, res_id: %d\n", __FUNCTION__,
             handle, *bo_handle, *res_id);

  return 0;
}

HSAKMT_STATUS HSAKMTAPI vhsaKmtRegisterGraphicsHandleToNodesExt(
    HSAuint64 GraphicsResourceHandle, HsaGraphicsResourceInfo* GraphicsResourceInfo,
    HSAuint64 NumberOfNodes, HSAuint32* NodeArray, HSA_REGISTER_MEM_FLAGS RegisterFlags) {
  CHECK_VIRTIO_KFD_OPEN();

  if (!GraphicsResourceInfo || NumberOfNodes > VHSAKMT_MEMORY_MAX_NODES ||
      (NumberOfNodes && !NodeArray))
    return HSAKMT_STATUS_INVALID_PARAMETER;

  vhsakmt_device_handle dev = vhsakmt_dev();
  uint32_t bo_handle = 0, res_id = GraphicsResourceHandle;
  uint64_t meta_data_size = VHSA_GL_METADATA_MAX_SIZE;
  unsigned req_len =
      VHSA_ALIGN_UP(sizeof(struct vhsakmt_ccmd_gl_inter_req) + NumberOfNodes * sizeof(*NodeArray), 8);
  struct vhsakmt_ccmd_gl_inter_req* req;
  struct vhsakmt_ccmd_gl_inter_rsp* rsp;
  int r;

  req = calloc(1, req_len);
  if (!req) return -ENOMEM;

  req->hdr = VHSAKMT_CCMD(GL_INTER, req_len);
  req->type = VHSAKMT_CCMD_GL_REG_GHD_TO_NODES;
  req->reg_ghd_to_nodes.NumberOfNodes = NumberOfNodes;
  req->reg_ghd_to_nodes.res_handle = GraphicsResourceHandle;

#ifdef CLGL_EXPORT_RESID
  req->reg_ghd_to_nodes.GraphicsResourceHandle = GraphicsResourceHandle;
#else
  r = vhsakmt_handle_to_resid(dev, GraphicsResourceHandle, &res_id, &bo_handle);
  if (r) {
    free(req);
    return r;
  }

  req->reg_ghd_to_nodes.GraphicsResourceHandle = bo_handle;
  req->reg_ghd_to_nodes.res_handle = res_id;
#endif

  req->reg_ghd_to_nodes.flag = RegisterFlags.Value;

  if (NumberOfNodes)
    memcpy(req->payload, NodeArray, NumberOfNodes * sizeof(*NodeArray));

  rsp =
      vhsakmt_alloc_rsp(dev, &req->hdr, sizeof(struct vhsakmt_ccmd_gl_inter_rsp) + meta_data_size);
  if (!rsp) {
    r = -ENOMEM;
    goto free_out;
  }

  r = vhsakmt_execbuf_cpu(dev, &req->hdr, __FUNCTION__);
  if (!r) r = rsp->ret;
  if (r) {
    free(req);
    return r;
  }
  if (rsp->hdr.len < sizeof(*rsp) || rsp->info.MetadataSizeInBytes > meta_data_size ||
      rsp->info.MetadataSizeInBytes > rsp->hdr.len - sizeof(*rsp)) {
    r = -EPROTO;
    goto free_out;
  }

  memcpy(GraphicsResourceInfo, &rsp->info, sizeof(HsaGraphicsResourceInfo));
  if (rsp->info.MetadataSizeInBytes) {
    GraphicsResourceInfo->Metadata = calloc(1, GraphicsResourceInfo->MetadataSizeInBytes);
    if (!GraphicsResourceInfo->Metadata) {
      r = -ENOMEM;
      goto free_out;
    }

    memcpy(VHSA_UINT64_TO_VPTR(GraphicsResourceInfo->Metadata), rsp->payload,
           GraphicsResourceInfo->MetadataSizeInBytes);
  } else
    GraphicsResourceInfo->Metadata = NULL;

  vhsa_debug("%s: register graphics handle: handle: %ld hva: %p, size: %lx\n", __FUNCTION__,
             GraphicsResourceHandle, GraphicsResourceInfo->MemoryAddress,
             GraphicsResourceInfo->SizeInBytes);

  r = vhsakmt_create_amdgpu_bo(dev, GraphicsResourceInfo->MemoryAddress,
                               GraphicsResourceInfo->SizeInBytes, res_id, bo_handle,
                               VHSA_UINT64_TO_VPTR(GraphicsResourceInfo->Metadata));
  if (r) goto free_out;

  r = rsp->ret;

free_out:
  /* close exported FD after register or close it when deregistre. Close after register here. */
  close(GraphicsResourceHandle);
  free(req);
  return r;
}

HSAKMT_STATUS HSAKMTAPI vhsaKmtRegisterGraphicsHandleToNodes(
    HSAuint64 GraphicsResourceHandle, HsaGraphicsResourceInfo* GraphicsResourceInfo,
    HSAuint64 NumberOfNodes, HSAuint32* NodeArray) {
  CHECK_VIRTIO_KFD_OPEN();

  HSA_REGISTER_MEM_FLAGS flags = {0};

  return vhsaKmtRegisterGraphicsHandleToNodesExt(GraphicsResourceHandle, GraphicsResourceInfo,
                                                 NumberOfNodes, NodeArray, flags);
}

static int vhsakmt_export_dmabuf(vhsakmt_device_handle dev, uint32_t bo_handle, int* dmabuf_fd) {
  return drmPrimeHandleToFD(dev->vgdev->fd, bo_handle, DRM_CLOEXEC | DRM_RDWR, dmabuf_fd);
}

HSAKMT_STATUS HSAKMTAPI vhsaKmtMapGraphicHandle(HSAuint32 NodeId, HSAuint64 GraphicDeviceHandle,
                                                HSAuint64 GraphicResourceHandle,
                                                HSAuint64 GraphicResourceOffset,
                                                HSAuint64 GraphicResourceSize,
                                                HSAuint64* FlatMemoryAddress) {
  CHECK_VIRTIO_KFD_OPEN();
  // Not implemented in baremetal so keep the stub here.
  return HSAKMT_STATUS_NOT_IMPLEMENTED;
}

HSAKMT_STATUS HSAKMTAPI vhsaKmtUnmapGraphicHandle(HSAuint32 NodeId, HSAuint64 FlatMemoryAddress,
                                                  HSAuint64 SizeInBytes) {
  return vhsaKmtUnmapMemoryToGPU(VHSA_UINT64_TO_VPTR(FlatMemoryAddress));
}

HSAKMT_STATUS HSAKMTAPI vhsaKmtExportDMABufHandle(void* MemoryAddress, HSAuint64 MemorySizeInBytes,
                                                  int* DMABufFd, HSAuint64* Offset) {
  CHECK_VIRTIO_KFD_OPEN();

  vhsakmt_device_handle dev = vhsakmt_dev();
  vhsakmt_bo_handle bo =  vhsakmt_find_bo_by_addr(dev, MemoryAddress);
  if (!bo) return HSAKMT_STATUS_INVALID_HANDLE;
  int r;

  r = vhsakmt_export_dmabuf(dev, bo->real.handle, DMABufFd);
  if (r) {
    vhsa_err("%s: export dmabuf failed for handle: %d\n",
              __FUNCTION__, bo->real.handle);
    return -HSAKMT_STATUS_ERROR;
  }

  struct vhsakmt_ccmd_memory_rsp* rsp;
  struct vhsakmt_ccmd_memory_req req = {
      .hdr = VHSAKMT_CCMD(MEMORY, sizeof(struct vhsakmt_ccmd_memory_req)),
      .type = VHSAKMT_CCMD_MEMORY_EXPORT_DMABUF,
      .export_dmabuf_args =
          {
              .MemoryAddress = (uint64_t)MemoryAddress,
              .MemorySizeInBytes = MemorySizeInBytes,
          },
      .res_id = bo->real.res_id,
  };

  rsp = vhsakmt_alloc_rsp(dev, &req.hdr, sizeof(struct vhsakmt_ccmd_memory_rsp));
  if (!rsp) return -ENOMEM;

  vhsakmt_execbuf_cpu(dev, &req.hdr, __FUNCTION__);
  if (rsp->ret) return rsp->ret;

  *Offset = rsp->export_dmabuf_rsp.offset;

  vhsa_debug("%s: gva: %p, size: %lx, dmabuf_fd: %d, offset: %lx, resid: %x \n", __FUNCTION__,
             MemoryAddress, MemorySizeInBytes, *DMABufFd, *Offset, bo->real.res_id);

  return r;
}

HSAKMT_STATUS HSAKMTAPI vhsaKmtShareMemory(void* MemoryAddress, HSAuint64 SizeInBytes,
                                           HsaSharedMemoryHandle* SharedMemoryHandle) {
  CHECK_VIRTIO_KFD_OPEN();

  vhsakmt_device_handle dev = vhsakmt_dev();
  vhsakmt_bo_handle bo;
  struct vhsakmt_ccmd_memory_rsp* rsp;
  struct vhsakmt_ccmd_memory_req req = {
      .hdr = VHSAKMT_CCMD(MEMORY, sizeof(struct vhsakmt_ccmd_memory_req)),
      .type = VHSAKMT_CCMD_MEMORY_SHARE_MEMORY,
      .share_memory_args =
          {
              .MemoryAddress = (uint64_t)MemoryAddress,
              .MemorySizeInBytes = SizeInBytes,
          },
  };

  bo = vhsakmt_find_bo_by_addr(dev, MemoryAddress);
  if (!bo) return HSAKMT_STATUS_INVALID_PARAMETER;

  req.res_id = bo->real.res_id;

  rsp = vhsakmt_alloc_rsp(dev, &req.hdr, sizeof(struct vhsakmt_ccmd_memory_rsp));
  if (!rsp) return -ENOMEM;

  vhsakmt_execbuf_cpu(dev, &req.hdr, __FUNCTION__);
  if (rsp->ret) return rsp->ret;

  memcpy(SharedMemoryHandle, &rsp->share_memory_rsp.SharedMemoryHandle,
         sizeof(HsaSharedMemoryHandle));

  return rsp->ret;
}

HSAKMT_STATUS HSAKMTAPI vhsaKmtRegisterSharedHandleToNodes(
    const HsaSharedMemoryHandle* SharedMemoryHandle, void** MemoryAddress, HSAuint64* SizeInBytes,
    HSAuint64 NumberOfNodes, HSAuint32* NodeArray) {
  CHECK_VIRTIO_KFD_OPEN();
  if (!SharedMemoryHandle || !MemoryAddress || !SizeInBytes ||
      NumberOfNodes > VHSAKMT_MEMORY_MAX_NODES || (NumberOfNodes && !NodeArray))
    return -EINVAL;

  vhsakmt_device_handle dev = vhsakmt_dev();
  vhsakmt_bo_handle bo;
  struct vhsakmt_ccmd_memory_rsp* rsp;
  _Alignas(struct vhsakmt_ccmd_memory_req)
  uint8_t reqbuf[VHSA_ALIGN_UP(sizeof(struct vhsakmt_ccmd_memory_req) +
                               VHSAKMT_MEMORY_MAX_NODES * sizeof(*NodeArray), 8)] = {0};
  struct vhsakmt_ccmd_memory_req* req = (struct vhsakmt_ccmd_memory_req*)reqbuf;
  *req = (struct vhsakmt_ccmd_memory_req){
      .hdr = VHSAKMT_CCMD(
          MEMORY, VHSA_ALIGN_UP(sizeof(*req) + NumberOfNodes * sizeof(*NodeArray), 8)),
      .type = VHSAKMT_CCMD_MEMORY_REGISTER_SHARED_HANDLE,
      .blob_id = vhsakmt_atomic_inc_return(&dev->next_blob_id),
      .register_shared_handle_args = {
          .NumberOfNodes = NumberOfNodes,
      }};
  int r;

  rsp = vhsakmt_alloc_rsp(dev, &req->hdr, sizeof(struct vhsakmt_ccmd_memory_rsp));
  if (!rsp) return -ENOMEM;

  if (NumberOfNodes)
    memcpy(req->payload, NodeArray, NumberOfNodes * sizeof(*NodeArray));
  memcpy(&req->register_shared_handle_args.SharedMemoryHandle, SharedMemoryHandle,
         sizeof(HsaSharedMemoryHandle));

  r = vhsakmt_execbuf_cpu(dev, &req->hdr, __FUNCTION__);
  if (r) return r;
  if (rsp->ret) return rsp->ret;

  if (!rsp->register_shared_handle_rsp.memory_handle || !rsp->register_shared_handle_rsp.size)
    return -ENOMEM;

  // treat as VHSA_BO_KFD_MEM for shared handle memory
  r = vhsakmt_init_host_blob(dev, rsp->register_shared_handle_rsp.size, VIRTGPU_BLOB_MEM_HOST3D,
                             VIRTGPU_BLOB_FLAG_USE_MAPPABLE, req->blob_id, VHSA_BO_KFD_MEM,
                             (void*)rsp->register_shared_handle_rsp.memory_handle, &bo);
  if (r) return r;

  r = vhsakmt_bo_cpu_map(bo, &bo->cpu_addr, bo->host_addr);
  if (r) {
    free(bo);
    return -ENOMEM;
  }

  *MemoryAddress = bo->cpu_addr;
  *SizeInBytes = rsp->register_shared_handle_rsp.size;

  return rsp->ret;
}

HSAKMT_STATUS HSAKMTAPI vhsaKmtRegisterSharedHandle(const HsaSharedMemoryHandle* SharedMemoryHandle,
                                                    void** MemoryAddress, HSAuint64* SizeInBytes) {
  return vhsaKmtRegisterSharedHandleToNodes(SharedMemoryHandle, MemoryAddress, SizeInBytes, 0,
                                            NULL);
}

HSAKMT_STATUS HSAKMTAPI vhsaKmtSetMemoryPolicy(HSAuint32 Node, HSAuint32 DefaultPolicy,
                                               HSAuint32 AlternatePolicy,
                                               void* MemoryAddressAlternate,
                                               HSAuint64 MemorySizeInBytes) {
  CHECK_VIRTIO_KFD_OPEN();
  vhsakmt_device_handle dev = vhsakmt_dev();
  struct vhsakmt_ccmd_memory_rsp* rsp;
  struct vhsakmt_ccmd_memory_req req = {
      .hdr = VHSAKMT_CCMD(MEMORY, sizeof(struct vhsakmt_ccmd_memory_req)),
      .type = VHSAKMT_CCMD_MEMORY_SET_MEM_POLICY,
      .set_mem_policy_args = {
          .Node = Node,
          .DefaultPolicy = DefaultPolicy,
          .AlternatePolicy = AlternatePolicy,
          .MemoryAddressAlternate = (uint64_t)MemoryAddressAlternate,
          .MemorySizeInBytes = MemorySizeInBytes,
      }};

  rsp = vhsakmt_alloc_rsp(dev, &req.hdr, sizeof(struct vhsakmt_ccmd_memory_rsp));
  if (!rsp) return -ENOMEM;

  vhsakmt_execbuf_cpu(dev, &req.hdr, __FUNCTION__);

  return rsp->ret;
}

HSAKMT_STATUS HSAKMTAPI vhsaKmtSetMemoryUserData(const void* Pointer, void* UserData) {
  CHECK_VIRTIO_KFD_OPEN();
  vhsakmt_device_handle dev = vhsakmt_dev();
  vhsakmt_bo_handle bo = vhsakmt_find_bo_by_addr(dev, VHSA_UINT64_TO_VPTR(Pointer));
  if (!bo) return HSAKMT_STATUS_INVALID_HANDLE;

  pthread_mutex_lock(&dev->bo_handles_mutex);
  bo->user_data = UserData;
  pthread_mutex_unlock(&dev->bo_handles_mutex);

  return HSAKMT_STATUS_SUCCESS;
}

HSAKMT_STATUS HSAKMTAPI vhsaKmtSVMGetAttr(void* start_addr, HSAuint64 size, unsigned int nattr,
                                          HSA_SVM_ATTRIBUTE* attrs) {
  CHECK_VIRTIO_KFD_OPEN();
  if (nattr > VHSAKMT_MEMORY_MAX_NATTR || (nattr && !attrs)) return -EINVAL;

  vhsakmt_device_handle dev = vhsakmt_dev();
  struct vhsakmt_ccmd_memory_rsp* rsp;
  vhsakmt_bo_handle bo;
  size_t req_len = sizeof(struct vhsakmt_ccmd_memory_req) + nattr * sizeof(HSA_SVM_ATTRIBUTE);
  size_t rsp_len = sizeof(struct vhsakmt_ccmd_memory_rsp) + nattr * sizeof(HSA_SVM_ATTRIBUTE);
  _Alignas(struct vhsakmt_ccmd_memory_req)
  uint8_t reqbuf[sizeof(struct vhsakmt_ccmd_memory_req) +
                 VHSAKMT_MEMORY_MAX_NATTR * sizeof(*attrs)] = {0};
  struct vhsakmt_ccmd_memory_req* req = (struct vhsakmt_ccmd_memory_req*)reqbuf;
  *req = (struct vhsakmt_ccmd_memory_req){
      .hdr = VHSAKMT_CCMD(MEMORY, req_len),
      .type = VHSAKMT_CCMD_MEMORY_SVM_GET_ATTR,
      .svm_attr_args =
          {
              .start_addr = (uint64_t)start_addr,
              .size = size,
              .nattr = nattr,
          },
  };

  bo = vhsakmt_find_bo_by_addr(dev, start_addr);
  if (!bo) return HSAKMT_STATUS_INVALID_HANDLE;
  req->res_id = bo->real.res_id;

  if (nattr) memcpy(req->payload, attrs, nattr * sizeof(*attrs));
  rsp = vhsakmt_alloc_rsp(dev, &req->hdr, rsp_len);
  if (!rsp) return -ENOMEM;

  int ret = vhsakmt_execbuf_cpu(dev, &req->hdr, __FUNCTION__);
  if (ret) return ret;
  if (rsp->ret) return rsp->ret;

  if (rsp->hdr.len < rsp_len) return -EPROTO;
  if (nattr) memcpy(attrs, rsp->payload, nattr * sizeof(*attrs));

  return rsp->ret;
}

HSAKMT_STATUS HSAKMTAPI vhsaKmtSVMSetAttr(void* start_addr, HSAuint64 size, unsigned int nattr,
                                          HSA_SVM_ATTRIBUTE* attrs) {
  CHECK_VIRTIO_KFD_OPEN();
  if (nattr > VHSAKMT_MEMORY_MAX_NATTR || (nattr && !attrs)) return -EINVAL;
  vhsakmt_device_handle dev = vhsakmt_dev();
  vhsakmt_bo_handle bo;
  struct vhsakmt_ccmd_memory_rsp* rsp;
  size_t req_len = sizeof(struct vhsakmt_ccmd_memory_req) + nattr * sizeof(HSA_SVM_ATTRIBUTE);
  _Alignas(struct vhsakmt_ccmd_memory_req)
  uint8_t reqbuf[sizeof(struct vhsakmt_ccmd_memory_req) +
                 VHSAKMT_MEMORY_MAX_NATTR * sizeof(*attrs)] = {0};
  struct vhsakmt_ccmd_memory_req* req = (struct vhsakmt_ccmd_memory_req*)reqbuf;
  *req = (struct vhsakmt_ccmd_memory_req){
      .hdr = VHSAKMT_CCMD(MEMORY, req_len),
      .type = VHSAKMT_CCMD_MEMORY_SVM_SET_ATTR,
      .svm_attr_args =
          {
              .start_addr = (uint64_t)start_addr,
              .size = size,
              .nattr = nattr,
          },
  };

  bo = vhsakmt_find_bo_by_addr(dev, start_addr);
  if (!bo) return HSAKMT_STATUS_INVALID_HANDLE;
  req->res_id = bo->real.res_id;

  if (nattr) memcpy(req->payload, attrs, nattr * sizeof(*attrs));

  rsp = vhsakmt_alloc_rsp(dev, &req->hdr, sizeof(struct vhsakmt_ccmd_memory_rsp));
  if (!rsp) return -ENOMEM;

  int ret = vhsakmt_execbuf_cpu(dev, &req->hdr, __FUNCTION__);
  if (ret) return ret;
  if (rsp->ret) return rsp->ret;

  return rsp->ret;
}

HSAKMT_STATUS HSAKMTAPI vhsaKmtReplaceAsanHeaderPage(void* addr) {
  CHECK_VIRTIO_KFD_OPEN();
  // Not implemented so keep the stub here.
  return HSAKMT_STATUS_NOT_IMPLEMENTED;
}

HSAKMT_STATUS HSAKMTAPI vhsaKmtReturnAsanHeaderPage(void* addr) {
  CHECK_VIRTIO_KFD_OPEN();
  // Not implemented so keep the stub here.
  return HSAKMT_STATUS_NOT_IMPLEMENTED;
}

HSAKMT_STATUS HSAKMTAPI vhsaKmtAisReadWriteFile(void* MemoryAddress, HSAuint64 MemorySizeInBytes,
                                                HSAint32 fd, HSAint64 file_offset,
                                                HsaAisFlags AisFlags, HSAuint64* SizeCopiedInBytes,
                                                HSAint32* status) {
  CHECK_VIRTIO_KFD_OPEN();
  // Not implemented so keep the stub here.
  return HSAKMT_STATUS_NOT_IMPLEMENTED;
}

HSAKMT_STATUS HSAKMTAPI vhsaKmtProcessVMRead(HSAuint32 Pid, HsaMemoryRange* LocalMemoryArray,
                                             HSAuint64 LocalMemoryArrayCount,
                                             HsaMemoryRange* RemoteMemoryArray,
                                             HSAuint64 RemoteMemoryArrayCount,
                                             HSAuint64* SizeCopied) {
  CHECK_VIRTIO_KFD_OPEN();
  // Not implemented in baremetal so keep the stub here.
  return HSAKMT_STATUS_NOT_IMPLEMENTED;
}

HSAKMT_STATUS HSAKMTAPI vhsaKmtProcessVMWrite(HSAuint32 Pid, HsaMemoryRange* LocalMemoryArray,
                                              HSAuint64 LocalMemoryArrayCount,
                                              HsaMemoryRange* RemoteMemoryArray,
                                              HSAuint64 RemoteMemoryArrayCount,
                                              HSAuint64* SizeCopied) {
  CHECK_VIRTIO_KFD_OPEN();
  // Not implemented in baremetal so keep the stub here.
  return HSAKMT_STATUS_NOT_IMPLEMENTED;
}
