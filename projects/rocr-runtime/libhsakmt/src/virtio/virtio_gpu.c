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

#include <errno.h>
#include <libsync.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdio.h>
#include <stdlib.h>
#include <sched.h>
#include <sys/mman.h>
#include <time.h>
#include <fcntl.h>

#include "virtio_gpu.h"
#include "libhsakmt.h"

#define SHMEM_SZ (80 * 0x1000)

static int transport_failure;

static int set_context(int fd) {
  struct drm_virtgpu_context_set_param params[] = {
      {VIRTGPU_CONTEXT_PARAM_CAPSET_ID, VIRGL_RENDERER_CAPSET_HSAKMT},
      {VIRTGPU_CONTEXT_PARAM_NUM_RINGS, 64},
  };
  struct drm_virtgpu_context_init args = {
      .num_params = ARRAY_SIZE(params),
      .ctx_set_params = (uintptr_t)(params),
  };

  return virtio_gpu_ioctl(fd, VIRTGPU_CONTEXT_INIT, &args);
}

int virtio_gpu_map_handle(struct virtio_gpu_device* vgdev, uint32_t handle, uint64_t size,
                          void** addr, void* fixed_map) {
  int error = __atomic_load_n(&vgdev->transport_error, __ATOMIC_ACQUIRE);
  if (error) return error;
  struct drm_virtgpu_map args = {
      .handle = handle,
  };
  int r;

  r = virtio_gpu_ioctl(vgdev->fd, VIRTGPU_MAP, &args);
  if (r) return r;

  *addr = mmap(fixed_map, size, PROT_READ | PROT_WRITE, MAP_SHARED | (fixed_map ? MAP_FIXED : 0),
               vgdev->fd, args.offset);

  if (*addr == MAP_FAILED) return -EINVAL;

  return 0;
}

void virtio_gpu_unmap(void* addr, uint64_t size) { munmap(addr, size); }

static void virtio_gpu_bo_close(struct virtio_gpu_device* vgdev, uint32_t handle) {
  struct drm_gem_close args = {
      .handle = handle,
  };

  virtio_gpu_ioctl(vgdev->fd, GEM_CLOSE, &args);
}

static int virtio_gpu_shmem_init(struct virtio_gpu_device* vgdev, size_t size) {
  struct drm_virtgpu_resource_create_blob args = {
      .blob_mem = VIRTGPU_BLOB_MEM_HOST3D,
      .blob_flags = VIRTGPU_BLOB_FLAG_USE_MAPPABLE,
      .size = size,
      .blob_id = 0,
  };

  int r = virtio_gpu_ioctl(vgdev->fd, VIRTGPU_RESOURCE_CREATE_BLOB, &args);
  if (r) return r;

  r = virtio_gpu_map_handle(vgdev, args.bo_handle, size, (void**)&vgdev->shmem, NULL);
  if (r) {
    virtio_gpu_bo_close(vgdev, args.bo_handle);
    return r;
  }

  vgdev->shmem_handle = args.bo_handle;

  uint32_t offset = vgdev->shmem->base.rsp_mem_offset;
  if (offset < sizeof(*vgdev->shmem) || offset >= size || offset % 8) {
    virtio_gpu_unmap(vgdev->shmem, size);
    virtio_gpu_bo_close(vgdev, args.bo_handle);
    return -EPROTO;
  }
  vgdev->rsp_mem_len = size - offset;
  vgdev->rsp_mem = &((uint8_t*)vgdev->shmem)[offset];

  return 0;
}

struct virtio_gpu_device* virtio_gpu_init(int fd, uint32_t context_id) {
  struct virtio_gpu_device* vgdev;
  int r;

  if (__atomic_load_n(&transport_failure, __ATOMIC_ACQUIRE)) return NULL;
  r = set_context(fd);

  if (r) return NULL;

  vgdev = calloc(1, sizeof(*vgdev));
  if (!vgdev) return NULL;

  vgdev->fd = fd;
  vgdev->retained_fence = -1;

  int readonly = 0;
  struct drm_virtgpu_getparam param = {
      .param = VIRTGPU_PARAM_BLOB_READONLY,
      .value = (uintptr_t)&readonly,
  };
  if (!virtio_gpu_ioctl(fd, VIRTGPU_GETPARAM, &param))
    vgdev->blob_readonly = readonly != 0;

  vgdev->reqbuf = calloc(1, SHMEM_SZ);
  if (!vgdev->reqbuf) {
    free(vgdev);
    return NULL;
  }

  r = virtio_gpu_shmem_init(vgdev, SHMEM_SZ);
  if (r) {
    free(vgdev->reqbuf);
    free(vgdev);
    return NULL;
  }

  pthread_mutex_init(&vgdev->rsp_lock, NULL);
  pthread_mutex_init(&vgdev->eb_lock, NULL);

  return vgdev;
}

void virtio_gpu_close(struct virtio_gpu_device* vgdev) {
  if (__atomic_load_n(&vgdev->transport_error, __ATOMIC_ACQUIRE)) return;
  virtio_gpu_unmap(vgdev->shmem, SHMEM_SZ);
  virtio_gpu_bo_close(vgdev, vgdev->shmem_handle);

  pthread_mutex_destroy(&vgdev->rsp_lock);
  pthread_mutex_destroy(&vgdev->eb_lock);

  close(vgdev->fd);
  free(vgdev->reqbuf);
  free(vgdev);
}

void* virtio_gpu_alloc_rsp(struct virtio_gpu_device* vgdev, struct virtio_gpu_ccmd_req* req,
                           uint32_t size, struct virtio_gpu_rsp_slot* slot) {
  uint32_t off = 0;
  if (size < sizeof(struct virtio_gpu_ccmd_rsp) || size > UINT32_MAX - 7) return NULL;
  if (__atomic_load_n(&vgdev->transport_error, __ATOMIC_ACQUIRE)) return NULL;
  size = VHSA_ALIGN_UP(size, 8);
  pthread_mutex_lock(&vgdev->rsp_lock);
  struct virtio_gpu_rsp_slot** link = &vgdev->active_rsps;
  while (*link && size > (*link)->offset - off) {
    off = (*link)->offset + (*link)->size;
    link = &(*link)->next;
  }
  /* A caller can issue nested RPCs while still reading an outer response. */
  if (size > vgdev->rsp_mem_len - off) {
    pthread_mutex_unlock(&vgdev->rsp_lock);
    return NULL;
  }
  *slot = (struct virtio_gpu_rsp_slot){.gpu = vgdev, .next = *link, .offset = off, .size = size};
  *link = slot;
  pthread_mutex_unlock(&vgdev->rsp_lock);

  req->rsp_off = off;
  struct virtio_gpu_ccmd_rsp* rsp = (void*)&vgdev->rsp_mem[off];
  rsp->len = size;

  return rsp;
}

void virtio_gpu_release_rsp(struct virtio_gpu_rsp_slot* slot) {
  struct virtio_gpu_device* gpu = slot->gpu;
  if (!gpu) return;

  pthread_mutex_lock(&gpu->rsp_lock);
  struct virtio_gpu_rsp_slot** link = &gpu->active_rsps;
  while (*link != slot) link = &(*link)->next;
  *link = slot->next;
  pthread_mutex_unlock(&gpu->rsp_lock);
}

static int virtio_gpu_execbuffer_locked(struct virtio_gpu_device* vgdev, void* cmd,
                                        uint32_t cmd_size, uint32_t* handles, uint32_t num_handles,
                                        int* fence_fd, int ring_idx, uint32_t num_in_syncobjs,
                                        uint32_t num_out_syncobjs,
                                        struct drm_virtgpu_execbuffer_syncobj* in_syncobjs,
                                        struct drm_virtgpu_execbuffer_syncobj* out_syncobjs,
                                        bool in_fence, bool out_fence) {
  struct drm_virtgpu_execbuffer eb = {
      .flags = (out_fence ? VIRTGPU_EXECBUF_FENCE_FD_OUT : 0) |
          (in_fence ? VIRTGPU_EXECBUF_FENCE_FD_IN : 0) | VIRTGPU_EXECBUF_RING_IDX,
      .size = cmd_size,
      .command = (uintptr_t)cmd,
      .bo_handles = (uintptr_t)handles,
      .num_bo_handles = num_handles,
      .fence_fd = fence_fd ? *fence_fd : -1,
      .ring_idx = ring_idx,
      .syncobj_stride = sizeof(struct drm_virtgpu_execbuffer_syncobj),
      .num_in_syncobjs = num_in_syncobjs,
      .num_out_syncobjs = num_out_syncobjs,
      .in_syncobjs = (uintptr_t)in_syncobjs,
      .out_syncobjs = (uintptr_t)out_syncobjs,
  };
  int r = virtio_gpu_ioctl(vgdev->fd, VIRTGPU_EXECBUFFER, &eb);
  if (r) return r;

  if (out_fence) *fence_fd = eb.fence_fd;

  return 0;
}

static int virtio_gpu_flush_locked(struct virtio_gpu_device* vgdev, int* fence) {
  int r;

  if (!vgdev->reqbuf_len) return 0;

  r = virtio_gpu_execbuffer_locked(vgdev, vgdev->reqbuf, vgdev->reqbuf_len, NULL, 0, fence, 0, 0, 0,
                                   NULL, NULL, false, !!fence);
  /* A rejected command must never be replayed with a later caller's batch. */
  vgdev->reqbuf_len = 0;
  vgdev->reqbuf_cnt = 0;

  return r ? -errno : 0;
}

static int virtio_gpu_add_cmd(struct virtio_gpu_device* vgdev, struct virtio_gpu_ccmd_req* req) {
  req->seqno = ++vgdev->next_seqno;
  int r;

  if (req->len < sizeof(*req) || req->len > SHMEM_SZ) return -EINVAL;
  if (vgdev->reqbuf_len > SHMEM_SZ || req->len > SHMEM_SZ - vgdev->reqbuf_len) {
    r = virtio_gpu_flush_locked(vgdev, NULL);
    if (r) return r;
  }

  memcpy(&vgdev->reqbuf[vgdev->reqbuf_len], req, req->len);
  vgdev->reqbuf_len += req->len;
  vgdev->reqbuf_cnt++;

  return 0;
}

static inline bool fence_before(uint32_t a, uint32_t b) { return (int32_t)(a - b) < 0; }

static int virtio_gpu_wait_seqno(struct virtio_gpu_device* vgdev, uint32_t seqno) {
  struct timespec deadline;

  if (clock_gettime(CLOCK_MONOTONIC, &deadline)) return -errno;
  deadline.tv_sec += 1;
  while (fence_before(__atomic_load_n(&vgdev->shmem->base.seqno, __ATOMIC_ACQUIRE), seqno)) {
    struct timespec now;
    if (clock_gettime(CLOCK_MONOTONIC, &now)) return -errno;
    if ((now.tv_sec - deadline.tv_sec) * 1000000000LL + now.tv_nsec - deadline.tv_nsec >= 0)
      return -ETIMEDOUT;
    sched_yield();
  }
  return 0;
}

int virtio_gpu_exec_cmd(struct virtio_gpu_device* vgdev, struct virtio_gpu_ccmd_req* req,
                        bool sync) {
  int r = 0;
  int fence = -1;

  if (!sync) return -EOPNOTSUPP;
  if (!req || req->len < sizeof(*req) || req->len > SHMEM_SZ) return -EINVAL;

  pthread_mutex_lock(&vgdev->eb_lock);
  r = __atomic_load_n(&vgdev->transport_error, __ATOMIC_ACQUIRE);
  if (r) goto out;

  r = virtio_gpu_add_cmd(vgdev, req);
  if (!r) r = virtio_gpu_flush_locked(vgdev, &fence);
  if (r) {
    /* DRM can fail copying the out-fence back after submission. Other
     * rejected requests leave a harmless gap in the sequence numbers. */
    if (r == -EFAULT) goto failed;
    goto out;
  }
  if (fence < 0) {
    r = -EPROTO;
    goto failed;
  }

  /* The fence wait does not touch the request buffer; do not serialize other RPCs behind it. */
  pthread_mutex_unlock(&vgdev->eb_lock);
  do {
    r = sync_wait(fence, -1);
  } while (r < 0 && (errno == EINTR || errno == EAGAIN));
  if (r < 0) {
    r = errno ? -errno : -EIO;
  }
  close(fence);
  fence = -1;
  if (!r) r = virtio_gpu_wait_seqno(vgdev, req->seqno);
  pthread_mutex_lock(&vgdev->eb_lock);
  if (r) goto failed;
  r = __atomic_load_n(&vgdev->transport_error, __ATOMIC_ACQUIRE);
  goto out;

failed:
  vgdev->retained_fence = fence;
  __atomic_store_n(&vgdev->transport_error, r, __ATOMIC_RELEASE);
  __atomic_store_n(&transport_failure, r, __ATOMIC_RELEASE);
  fprintf(stderr, "virtio ROCm: completion failed (%d); transport retained until process exit\n", r);
out:
  pthread_mutex_unlock(&vgdev->eb_lock);
  return r;
}

int virtio_gpu_create_blob(struct virtio_gpu_device* vgdev,
                           struct drm_virtgpu_resource_create_blob* args) {
  int error = __atomic_load_n(&vgdev->transport_error, __ATOMIC_ACQUIRE);
  if (error) return error;
  return virtio_gpu_ioctl(vgdev->fd, VIRTGPU_RESOURCE_CREATE_BLOB, args);
}

int virtio_gpu_destroy_handle(struct virtio_gpu_device* vgdev, uint32_t bo_handle) {
  int error = __atomic_load_n(&vgdev->transport_error, __ATOMIC_ACQUIRE);
  if (error) return error;
  struct drm_gem_close args = {
      .handle = bo_handle,
  };

  return virtio_gpu_ioctl(vgdev->fd, GEM_CLOSE, &args);
}

int virtio_gpu_res_id(struct virtio_gpu_device* vgdev, uint32_t handle, uint32_t* res_id) {
  int error = __atomic_load_n(&vgdev->transport_error, __ATOMIC_ACQUIRE);
  if (error) return error;
  struct drm_virtgpu_resource_info args = {
      .bo_handle = handle,
  };
  int r = virtio_gpu_ioctl(vgdev->fd, VIRTGPU_RESOURCE_INFO, &args);
  if (r) return r;

  *res_id = args.res_handle;
  return 0;
}

static int virtio_gpu_get_capset(int fd, struct virgl_renderer_capset_hsakmt* caps) {
  struct drm_virtgpu_get_caps args = {
      .cap_set_id = VIRGL_RENDERER_CAPSET_HSAKMT,
      .cap_set_ver = 0,
      .addr = (uintptr_t)caps,
      .size = sizeof(*caps),
  };

  memset(caps, 0, sizeof(*caps));

  return virtio_gpu_ioctl(fd, VIRTGPU_GET_CAPS, &args);
}

int virtio_gpu_kfd_open(void) {
  drmDevicePtr devices[VHSA_MAX_DEVICES];
  int num_devices = 0;
  int i, fd, ret;

  ret = __atomic_load_n(&transport_failure, __ATOMIC_ACQUIRE);
  if (ret) return ret;
  num_devices = drmGetDevices2(0, devices, ARRAY_SIZE(devices));
  if (num_devices <= 0) return -1;

  for (i = 0; i < num_devices; i++) {
    fd = hsakmt_open(devices[i]->nodes[DRM_NODE_RENDER], O_RDWR | O_CLOEXEC);
    if (fd < 0) continue;

    struct virgl_renderer_capset_hsakmt caps;
    ret = virtio_gpu_get_capset(fd, &caps);
    if (ret || caps.context_type != VIRTGPU_DRM_CONTEXT_AMDGPU) {
      close(fd);
      fd = -1;
      continue;
    }

    goto out;
  }

out:
  drmFreeDevices(devices, num_devices);
  return fd;
}
