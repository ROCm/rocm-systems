/*
 * Copyright © 2014 Advanced Micro Devices, Inc.
 *
 * Permission is hereby granted, free of charge, to any person
 * obtaining a copy of this software and associated documentation
 * files (the "Software"), to deal in the Software without
 * restriction, including without limitation the rights to use, copy,
 * modify, merge, publish, distribute, sublicense, and/or sell copies
 * of the Software, and to permit persons to whom the Software is
 * furnished to do so, subject to the following conditions:
 *
 * The above copyright notice and this permission notice (including
 * the next paragraph) shall be included in all copies or substantial
 * portions of the Software.
 *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND,
 * EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF
 * MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND
 * NONINFRINGEMENT.  IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT
 * HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY,
 * WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
 * OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER
 * DEALINGS IN THE SOFTWARE.
 */

#define _GNU_SOURCE
#include "libhsakmt.h"
#include "fmm.h"
#include "hsakmt/hsakmtmodel.h"
#include "kfd_ioctl.h"
#include <stdlib.h>
#include <stdio.h>
#include <string.h>
#include <errno.h>
#include <fcntl.h>
#include <unistd.h>
#include <inttypes.h>
#include <sys/mman.h>
#include <sys/time.h>
#include <assert.h>
#include <linux/ioctl.h>
#include <sys/ioctl.h>
#include <stdatomic.h>

#include <numa.h>
#include <numaif.h>
#include "rbtree.h"
#include <amdgpu.h>
#include "xf86drm.h"
#include "hsakmt/drm/amdgpu_drm.h"

#include <sys/ioctl.h>
#include <sys/stat.h>
#include "hsakmt/linux/udmabuf.h"

#ifndef MPOL_F_STATIC_NODES
/* Bug in numaif.h, this should be defined in there. Definition copied
 * from linux/mempolicy.h.
 */
#define MPOL_F_STATIC_NODES     (1 << 15)
#endif

#ifndef MPOL_F_RELATIVE_NODES
#define MPOL_F_RELATIVE_NODES   (1 << 14)
#endif

#define NON_VALID_GPU_ID 0

static bool hsakmt_drm_supports_vm_timeline(uint32_t major, uint32_t minor)
{
	return major > 3 || (major == 3 && minor >= 64);
}

#define INIT_MANAGEABLE_APERTURE(base_value, limit_value) {	\
	.base = (void *) base_value,				\
	.limit = (void *) limit_value,				\
	.align = 0,						\
	.guard_pages = 1,					\
	.vm_ranges = NULL,					\
	.fmm_mutex = PTHREAD_MUTEX_INITIALIZER,			\
	.is_cpu_accessible = false,				\
	.ops = &reserved_aperture_ops				\
	}

#define container_of(ptr, type, member) ({			\
		char *__mptr = (void *)(ptr);			\
		((type *)(__mptr - offsetof(type, member))); })

#define rb_entry(ptr, type, member)				\
		container_of(ptr, type, member)

#define vm_object_entry(n, is_userptr) ({			\
		(is_userptr) == 0 ?				\
		rb_entry(n, vm_object_t, node) :		\
		rb_entry(n, vm_object_t, user_node); })

#define vm_object_tree(app, is_userptr)				\
		((is_userptr) ? &(app)->user_tree : &(app)->tree)

/*
 * support up to 57bit VA and 48bit VA
 */
#define START_NON_CANONICAL_ADDR (1ULL << 56)
#define END_NON_CANONICAL_ADDR (~0ULL - (1ULL << 56))

typedef enum {
	ALLOC_DOMAIN_INVALID = 0,
	ALLOC_DOMAIN_VRAM,
	ALLOC_DOMAIN_SYSTEM,
	ALLOC_DOMAIN_USERMEM,
	ALLOC_DOMAIN_DOORBELL,
	ALLOC_DOMAIN_SCRATCH,
	ALLOC_DOMAIN_SCRATCH_HOST,
	ALLOC_DOMAIN_MMIO
} alloc_domain_t;

typedef struct {
    alloc_domain_t domain;
    HsaMemFlags mflags;
} alloc_flags_t;

typedef union {
	uint64_t kfd;		/* KFD handles */
	amdgpu_bo_handle drm;   /* DRM handles - used for unified interface */
} bo_handle_t;

static const bo_handle_t NULL_BO_HANDLE;  /* To use when creating vm_object_t without a handle. */

struct vm_object {
	void *start;
	void *userptr;
	uint64_t userptr_size;
	uint64_t size; /* size allocated on GPU. When the user requests a random
			* size, Thunk aligns it to page size and allocates this
			* aligned size on GPU
			*/
	uint32_t node_id;
	rbtree_node_t node;
	rbtree_node_t user_node;

	alloc_flags_t alloc_flags; /* memory allocation flags */
	/* Registered nodes to map on SVM mGPU */
	uint32_t *registered_device_id_array;
	uint32_t registered_device_id_array_size;
	uint32_t *registered_node_id_array;
	uint32_t registration_count; /* the same memory region can be registered multiple times */
	/* Nodes that mapped already */
	uint32_t *mapped_device_id_array;
	uint32_t mapped_device_id_array_size;
	uint32_t *mapped_node_id_array;
	uint32_t mapping_count;
	/* Metadata of imported graphics buffers */
	void *metadata;
	/* User data associated with the memory */
	void *user_data;
	/* Flag to indicate imported KFD buffer */
	bool is_imported_kfd_bo;
	/* UKI DRM-mode MEMORY_AVAIL accounting: true if this object's VRAM bytes
	 * were added to the owning gpu_mem's drm_vram_used counter at alloc time,
	 * so they are subtracted again on release. */
	bool drm_vram_counted;
	uint32_t drm_vram_gpu_id;  /* gpu_id to credit when drm_vram_counted */
	/* Paged host memory backed by SVM, no BO behind it */
	bool is_svm_paged;
	/* Per-device BO handles created for cross-device DRM VA mapping.
	 * Indexed by drm_index (render_minor - DRM_FIRST_RENDER_NODE).
	 * NULL entries mean this device uses the original handles[]. */
	amdgpu_bo_handle *cross_dev_bos; /* heap-allocated, lazily */
	uint32_t cross_dev_bos_count;    /* allocated array size */
#ifdef SANITIZER_AMDGPU
	int mmap_flags;
	int mmap_fd;
	off_t mmap_offset;
#endif
	uint32_t handle_num;    /* number of handles */
	bo_handle_t handles[];  /* handles array */
};
typedef struct vm_object vm_object_t;

struct vm_area {
	void *start;
	void *end;
	struct vm_area *next;
	struct vm_area *prev;
};
typedef struct vm_area vm_area_t;

/* Memory manager for an aperture */
typedef struct manageable_aperture manageable_aperture_t;

/* Aperture management function pointers to allow different management
 * schemes.
 */
typedef struct {
	void *(*allocate_area_aligned)(manageable_aperture_t *aper, void *addr,
				       uint64_t size, uint64_t align);
	void (*release_area)(manageable_aperture_t *aper,
			     void *addr, uint64_t size);
} manageable_aperture_ops_t;

/* Reserved aperture type managed by its own address allocator */
static void *reserved_aperture_allocate_aligned(manageable_aperture_t *aper,
						void *addr,
						uint64_t size, uint64_t align);
static void reserved_aperture_release(manageable_aperture_t *aper,
				      void *addr, uint64_t size);

static int bind_mem_to_numa(uint32_t node_id, void *mem,
			    uint64_t SizeInBytes, HsaMemFlags mflags);

static const manageable_aperture_ops_t reserved_aperture_ops = {
	reserved_aperture_allocate_aligned,
	reserved_aperture_release
};

/* Unreserved aperture type using mmap to allocate virtual address space */
static void *mmap_aperture_allocate_aligned(manageable_aperture_t *aper,
					    void *addr,
					    uint64_t size, uint64_t align);
static void mmap_aperture_release(manageable_aperture_t *aper,
				  void *addr, uint64_t size);
static const manageable_aperture_ops_t mmap_aperture_ops = {
	mmap_aperture_allocate_aligned,
	mmap_aperture_release
};

struct manageable_aperture {
	void *base;
	void *limit;
	uint64_t align;
	uint32_t guard_pages;
	vm_area_t *vm_ranges;
	rbtree_t tree;
	rbtree_t user_tree;
	/* Largest page-rounded userptr extent. Bounds the leftward scan in
	 * fmm_retire_stale_userptrs. Grows on insert and resets when user_tree
	 * is empty.
	 */
	uint64_t userptr_max_extent;
	pthread_mutex_t fmm_mutex;
	bool is_cpu_accessible;
	const manageable_aperture_ops_t *ops;
};

typedef struct {
	void *base;
	void *limit;
} aperture_t;

typedef struct {
	uint32_t gpu_id;
	uint32_t device_id;
	uint32_t node_id;
	uint64_t local_mem_size;
	HSA_ENGINE_ID EngineId;
	aperture_t lds_aperture;
	aperture_t scratch_aperture;
	aperture_t mmio_aperture;
	manageable_aperture_t scratch_physical; /* For dGPU, scratch physical is allocated from
						 * dgpu_aperture. When requested by RT, each
						 * GPU will get a differnt range
						 */
	manageable_aperture_t gpuvm_aperture;   /* used for GPUVM on APU, outside the canonical address range */
	aperture_t gpuvm_range;                 /* raw gpuvm base/limit from kernel, always valid */
	int drm_render_fd;
	uint32_t usable_peer_id_num;
	uint32_t *usable_peer_id_array;
	int drm_render_minor;
	uint32_t drm_vm_timeline_syncobj;   /* per GPU global timeline syncobj */
	uint64_t drm_vm_timeline_seqnum;    /* per GPU global sequence number */
	/* UKI DRM mode: bytes of VRAM allocated via the DRM BO path on this GPU.
	 * KFD's AVAILABLE_MEMORY ioctl does not see these, so it is subtracted in
	 * hsaKmtAvailableMemoryCtx() to keep HSA_AMD_AGENT_INFO_MEMORY_AVAIL correct
	 * across DRM alloc/free. Updated atomically (concurrent alloc/free). */
	uint64_t drm_vram_used;
	bool use_drm;
	bool stall_on_retry_fault;          /* node runs in recoverable-fault mode */
} gpu_mem_t;

enum svm_aperture_type {
	SVM_DEFAULT = 0,
	SVM_COHERENT,
	SVM_APERTURE_NUM
};

/* The main structure for dGPU Shared Virtual Memory Management */
typedef struct {
	/* Two apertures can have different MTypes (for coherency) */
	manageable_aperture_t apertures[SVM_APERTURE_NUM];

	/* Pointers to apertures, may point to the same aperture on
	 * GFXv9 and later, where MType is not based on apertures
	 */
	manageable_aperture_t *dgpu_aperture;
	manageable_aperture_t *dgpu_alt_aperture;

	/* whether to use userptr for paged memory */
	bool userptr_for_paged_mem;
	bool svm_for_paged_mem;

	/* whether to check userptrs on registration */
	bool check_userptr;

	/* whether to check reserve svm on registration */
	bool reserve_svm;

	/* whether all memory is coherent (GPU cache disabled) */
	bool disable_cache;

	/* specifies the alignment size as PAGE_SIZE * 2^alignment_order */
	uint32_t alignment_order;

	/* Whether to perform the SVM host unregister. Decided once, while the
	 * apertures are initialised: hsaKmtGetXNACKModeCtx() first, then
	 * HSA_SVM_HOST_UNREGISTER_DEBUG if the user set it. Forced off when the
	 * kernel's KFD ioctl version is older than 1.24, the first ABI that
	 * unmaps an SVM range on NO_ACCESS. When it is on, the NO_ACCESS revoke
	 * is queued on a worker thread instead of issued on the deregistering
	 * thread.
	 */
	bool svm_host_unregister;
} svm_t;

/*
 * Tracks host memory ranges registered with KFD through the SVM API. The
 * reference is taken by fmm_register_mem_svm_api() alone; the map that follows
 * grants access but holds no reference. These registrations only set
 * SVM attributes on the VA range and do not create a vm_object, so there is no
 * way to discover the range size at deregistration time. We keep the aligned
 * base and size here, refcounted to mirror the registration_count handling of
 * regular userptr vm_objects, so that deregistration can issue the inverse SVM
 * SET_ATTR (NO_ACCESS + clear coherency flags) instead of being a silent no-op.
 *
 * Keyed by the exact user pointer, not by the page-aligned base. Distinct
 * sub-page buffers routinely share a page-aligned base and round to different
 * spans, and register/deregister both carry the user pointer, so it is the only
 * key that identifies one registration. Keying by base instead conflates those
 * registrations and forces one shared extent, which then has to cover the
 * largest of them - so deregistering a small buffer revokes GPU access across a
 * span it never owned.
 */
struct svm_api_range {
	void *start;			/* page-aligned base, rounded out */
	uint64_t size;			/* page-aligned size, rounded out */
	void *revoke_start;		/* pages this registration owns outright */
	uint64_t revoke_size;		/* 0 if it fills no whole page */
	uint32_t refcount;		/* registrations of this same user pointer */
	/* GPUs this range was actually mapped to, as a bitmask of indices into
	 * all_gpu_id_array. Only these are revoked, since only these were ever
	 * granted. gpu_all covers the case of more GPUs than the mask holds.
	 */
	uint64_t gpu_mask;
	bool gpu_all;
	rbtree_node_t node;		/* svm_api_range_tree, key user VA (size field 0) */
};

#define SVM_API_GPU_MASK_BITS (sizeof(uint64_t) * 8)
typedef struct svm_api_range svm_api_range_t;

/*
 * One deferred NO_ACCESS. The deregistering thread computes the ranges and the
 * GPUs exactly as the synchronous path does and queues them here; the worker
 * issues the ioctls.
 *
 * Ordering against a later grant for the same pages is what makes this safe.
 * The synchronous path gets that from holding svm_api_mutex across both, which
 * a worker cannot do without serializing everything again, so instead the
 * queue is part of the ordering: before a register or a map touches a range,
 * svm_revoke_sync_locked() cancels any queued revoke the new registration
 * fully covers, and waits out anything else that overlaps. A revoke can
 * therefore never land on pages a live registration has since been granted.
 */
struct svm_revoke_work {
	struct svm_revoke_work *next;
	void *addr;
	uint64_t size;
	uint64_t gpu_mask;
	bool gpu_all;
};

struct hsa_kfd_fmm_context
{
	/* The other apertures are specific to each GPU. gpu_mem_t manages GPU
	 * specific memory apertures.
	 */
	gpu_mem_t *gpu_mem;
	unsigned int gpu_mem_count;
	gpu_mem_t *first_gpu_mem;

	/* GPU node array for default mappings */
	uint32_t all_gpu_id_array_size;
	uint32_t *all_gpu_id_array;

	void *dgpu_shared_aperture_base;
	void *dgpu_shared_aperture_limit;

	svm_t svm;

	/* RB tree of host ranges registered via the SVM API (see svm_api_range).
	 * Protected by svm_api_mutex. Keys use the user VA only (LKP_ADDR).
	 * svm_api_max_extent is the largest tracked extent, used to bound the leftward
	 * scan for registrations that overlap a range being revoked.
	 */
	rbtree_t svm_api_range_tree;
	pthread_mutex_t svm_api_mutex;
	uint64_t svm_api_max_extent;

	/* Deferred revoke queue, also under svm_api_mutex. svm_revoke_inflight
	 * is the item whose ioctl is running with the mutex dropped, so it
	 * still counts as pending for overlap purposes.
	 */
	struct svm_revoke_work *svm_revoke_head;
	struct svm_revoke_work *svm_revoke_tail;
	struct svm_revoke_work *svm_revoke_inflight;
	pthread_cond_t svm_revoke_queued;	/* work arrived, or stop asked */
	pthread_cond_t svm_revoke_retired;	/* an item finished */
	pthread_t svm_revoke_thread;
	bool svm_revoke_running;
	bool svm_revoke_stop;

	/* On APU, for memory allocated on the system memory that GPU doesn't
	 * access via GPU driver, they are not managed by GPUVM. cpuvm_aperture
	 * keeps track of this part of memory.
	 * Each context has its own tracking.
	 */
	manageable_aperture_t cpuvm_aperture;

	/* mem_handle_aperture is used to generate memory handles for allocations
	 * that don't have a valid virtual address. its size is 47bits.
	 * Each context has its own handle space.
	 */
	manageable_aperture_t mem_handle_aperture;

#define DRM_FIRST_RENDER_NODE 128
#define DRM_LAST_RENDER_NODE 255

	/* The VMs from DRM render nodes are used by KFD for the lifetime of
	 * the process. Therefore we have to keep using the same FDs for the
	 * lifetime of the process, even when we close and reopen KFD. There
	 * are up to 128 render nodes that we cache in this array.
	 */
	int drm_render_fds[DRM_LAST_RENDER_NODE + 1 - DRM_FIRST_RENDER_NODE];

	/* amdgpu device handle for each gpu that libdrm uses */
	struct amdgpu_device *amdgpu_handle[DRM_LAST_RENDER_NODE + 1 - DRM_FIRST_RENDER_NODE];
} fmm_kfd_context_t;

int hsakmt_kfdcontext_init_fmm_context(HsaKFDContext *ctx)
{
	CHECK_CTX(ctx, -1);

	if (ctx->fmm_context)
		return 0;

	ctx->fmm_context = calloc(1, sizeof(struct hsa_kfd_fmm_context));
	if (!ctx->fmm_context) {
		pr_err("Alloc memory failed for struct hsa_kfd_fmm_context size %zu\n",
				 sizeof(struct hsa_kfd_fmm_context));
		return -1;
	}

	/* Initialize svm members */
	manageable_aperture_t init_aperture = INIT_MANAGEABLE_APERTURE(0, 0);
	manageable_aperture_t mem_handle_init =
		INIT_MANAGEABLE_APERTURE(START_NON_CANONICAL_ADDR, (START_NON_CANONICAL_ADDR + (1ULL << 47)));

	ctx->fmm_context->svm.apertures[SVM_DEFAULT] = init_aperture;
	ctx->fmm_context->svm.apertures[SVM_COHERENT] = init_aperture;
	ctx->fmm_context->svm.dgpu_aperture = NULL;
	ctx->fmm_context->svm.dgpu_alt_aperture = NULL;
	ctx->fmm_context->svm.userptr_for_paged_mem = false;
	ctx->fmm_context->svm.svm_for_paged_mem = true;
	ctx->fmm_context->svm.check_userptr = false;
	ctx->fmm_context->svm.reserve_svm = false;
	ctx->fmm_context->svm.disable_cache = false;
	ctx->fmm_context->svm.alignment_order = 0;
	ctx->fmm_context->svm.svm_host_unregister = false;

	rbtree_init(&ctx->fmm_context->svm_api_range_tree);
	pthread_mutex_init(&ctx->fmm_context->svm_api_mutex, NULL);
	ctx->fmm_context->svm_api_max_extent = 0;

	ctx->fmm_context->svm_revoke_head = NULL;
	ctx->fmm_context->svm_revoke_tail = NULL;
	ctx->fmm_context->svm_revoke_inflight = NULL;
	ctx->fmm_context->svm_revoke_running = false;
	ctx->fmm_context->svm_revoke_stop = false;
	pthread_cond_init(&ctx->fmm_context->svm_revoke_queued, NULL);
	pthread_cond_init(&ctx->fmm_context->svm_revoke_retired, NULL);

	/* Initialize cpuvm_aperture */
	ctx->fmm_context->cpuvm_aperture = init_aperture;

	/* Initialize mem_handle_aperture */
	ctx->fmm_context->mem_handle_aperture = mem_handle_init;

	return 0;
}

/* IPC structures and helper functions */
typedef enum _HSA_APERTURE {
	HSA_APERTURE_UNSUPPORTED = 0,
	HSA_APERTURE_DGPU,
	HSA_APERTURE_DGPU_ALT,
	HSA_APERTURE_GPUVM,
	HSA_APERTURE_CPUVM,
	HSA_APERTURE_MEMHANDLE
} HSA_APERTURE;

typedef struct _HsaApertureInfo {
	HSA_APERTURE	type;		// Aperture type
	HSAuint32	idx;		// Aperture index
} HsaApertureInfo;

typedef struct _HsaSharedMemoryStruct {
	HSAuint32	ShareHandle[4];
	HsaApertureInfo	ApeInfo;
	HSAuint32	SizeInPages;
	HSAuint32	ExportGpuId;
} HsaSharedMemoryStruct;

static inline const HsaSharedMemoryStruct *to_const_hsa_shared_memory_struct(
			const HsaSharedMemoryHandle *SharedMemoryHandle)
{
	return (const HsaSharedMemoryStruct *)SharedMemoryHandle;
}

static inline HsaSharedMemoryStruct *to_hsa_shared_memory_struct(
			HsaSharedMemoryHandle *SharedMemoryHandle)
{
	return (HsaSharedMemoryStruct *)SharedMemoryHandle;
}

__attribute__((unused))
static inline HsaSharedMemoryHandle *to_hsa_shared_memory_handle(
			HsaSharedMemoryStruct *SharedMemoryStruct)
{
	return (HsaSharedMemoryHandle *)SharedMemoryStruct;
}

static int __fmm_release(HsaKFDContext *ctx, vm_object_t *object, manageable_aperture_t *aperture);
static int __fmm_release_locked(HsaKFDContext *ctx, vm_object_t *object,
				manageable_aperture_t *aperture);
static int _fmm_unmap_from_gpu(HsaKFDContext *ctx, manageable_aperture_t *aperture,
			       void *address, uint32_t *device_ids_array,
			       uint32_t device_ids_array_size, vm_object_t *obj);
static int _fmm_unmap_from_gpu_scratch(HsaKFDContext *ctx, uint32_t gpu_id,
				       manageable_aperture_t *aperture, void *address);
static amdgpu_device_handle fmm_get_amdgpu_device_handle(struct hsa_kfd_fmm_context *fmm_ctx, uint32_t gpu_id);
static int32_t fmm_get_drm_index(struct hsa_kfd_fmm_context *fmm_ctx, uint32_t gpu_id);
static uint32_t fmm_translate_hsa_to_ioc_flags(HsaMemFlags flags);
static void print_device_id_array(uint32_t *device_id_array, uint32_t device_id_array_size);
static void print_alloc_flags(alloc_flags_t alloc_flags) __attribute__((unused));;

static vm_area_t *vm_create_and_init_area(void *start, void *end)
{
	vm_area_t *area = (vm_area_t *) malloc(sizeof(vm_area_t));

	if (area) {
		area->start = start;
		area->end = end;
		area->next = area->prev = NULL;
	}

	return area;
}

/* One huge page smaller than 512GB system buffer limit,
 * because 512GB allocation will cause TTM failure.
 */
#define BIGGEST_SINGLE_BUF_SIZE ((1ULL << 39) - GPU_HUGE_PAGE_SIZE)

static vm_object_t *vm_create_and_init_object(void *start, uint64_t size,
					      bo_handle_t handle, HsaMemFlags mflags)
{
	vm_object_t *object;
	uint64_t handle_array_size = (size + BIGGEST_SINGLE_BUF_SIZE - 1) /
				     BIGGEST_SINGLE_BUF_SIZE;

	object = (vm_object_t *) malloc(sizeof(vm_object_t) +
		 handle_array_size * sizeof(uint64_t));

	if (object) {
		object->start = start;
		object->userptr = NULL;
		object->userptr_size = 0;
		object->size = size;
		object->handles[0] = handle;
		object->handle_num = 1;
		object->registered_device_id_array_size = 0;
		object->mapped_device_id_array_size = 0;
		object->registered_device_id_array = NULL;
		object->mapped_device_id_array = NULL;
		object->registered_node_id_array = NULL;
		object->mapped_node_id_array = NULL;
		object->registration_count = 0;
		object->mapping_count = 0;
		object->alloc_flags.domain = ALLOC_DOMAIN_INVALID;
		object->alloc_flags.mflags = mflags;
		object->metadata = NULL;
		object->user_data = NULL;
		object->is_imported_kfd_bo = false;
		object->drm_vram_counted = false;
		object->drm_vram_gpu_id = 0;
		object->is_svm_paged = false;
		object->cross_dev_bos = NULL;
		object->cross_dev_bos_count = 0;
		object->node.key = rbtree_key((unsigned long)start, size);
		object->user_node.key = rbtree_key(0, 0);
#ifdef SANITIZER_AMDGPU
		object->mmap_fd = 0;
#endif
	}

	return object;
}


static void vm_remove_area(manageable_aperture_t *app, vm_area_t *area)
{
	vm_area_t *next;
	vm_area_t *prev;

	next = area->next;
	prev = area->prev;

	if (!prev) /* The first element */
		app->vm_ranges = next;
	else
		prev->next = next;

	if (next) /* If not the last element */
		next->prev = prev;

	free(area);
}

/* Page-rounded span of a userptr registration. */
static uint64_t userptr_page_extent(const vm_object_t *obj)
{
	uint64_t ustart = (uint64_t)obj->userptr & ~(uint64_t)(PAGE_SIZE - 1);
	uint64_t uend = PAGE_ALIGN_UP((uint64_t)obj->userptr + obj->userptr_size);

	return uend - ustart;
}

static void vm_remove_object(manageable_aperture_t *app, vm_object_t *object)
{
	/* Free allocations inside the object */
	if (object->registered_device_id_array)
		free(object->registered_device_id_array);

	if (object->mapped_device_id_array)
		free(object->mapped_device_id_array);

	if (object->metadata)
		free(object->metadata);

	if (object->registered_node_id_array)
		free(object->registered_node_id_array);
	if (object->mapped_node_id_array)
		free(object->mapped_node_id_array);

	hsakmt_rbtree_delete(&app->tree, &object->node);
	if (object->userptr) {
		hsakmt_rbtree_delete(&app->user_tree, &object->user_node);
		/* A stale bound only widens later scans. Drop it once nothing
		 * is tracked so one large registration does not keep widening
		 * them for the life of the process.
		 */
		if (app->user_tree.root == &app->user_tree.sentinel)
			app->userptr_max_extent = 0;
	}

	free(object);
}

static void vm_add_area_after(vm_area_t *after_this, vm_area_t *new_area)
{
	vm_area_t *next = after_this->next;

	after_this->next = new_area;
	new_area->next = next;

	new_area->prev = after_this;
	if (next)
		next->prev = new_area;
}

static void vm_split_area(manageable_aperture_t *app, vm_area_t *area,
				void *address, uint64_t MemorySizeInBytes)
{
	/*
	 * The existing area is split to: [area->start, address - 1]
	 * and [address + MemorySizeInBytes, area->end]
	 */
	vm_area_t *new_area = vm_create_and_init_area(
				VOID_PTR_ADD(address, MemorySizeInBytes),
				area->end);

	if (new_area == NULL) {
		pr_err("[%s] Failed to create new area during split.", __func__);
		return;
	}
	/* Shrink the existing area */
	area->end = VOID_PTR_SUB(address, 1);

	vm_add_area_after(area, new_area);
}

static vm_object_t *vm_find_object_by_address_userptr(manageable_aperture_t *app,
					const void *address, uint64_t size, int is_userptr)
{
	vm_object_t *cur = NULL;

	rbtree_t *tree = vm_object_tree(app, is_userptr);
	rbtree_key_t key = rbtree_key((unsigned long)address, size);
	void *start;
	uint64_t s;

	/* rbtree_lookup_nearest(,,,RIGHT) will return a node with
	 * its size >= key.size and its address >= key.address
	 * if there are two nodes with format(address, size),
	 * (0x100, 16) and (0x110, 8). the key is (0x100, 0),
	 * then node (0x100, 16) will be returned.
	 */
	rbtree_node_t *n = rbtree_lookup_nearest(tree, &key, LKP_ALL, RIGHT);

	if (n) {
		cur = vm_object_entry(n, is_userptr);
		if (is_userptr == 0) {
			start = cur->start;
			s = cur->size;
		} else {
			start = cur->userptr;
			s = cur->userptr_size;
		}

		if (start != address)
			return NULL;

		if (size)
			return size == s ? cur : NULL;

		/* size is 0, make sure there is only one node whose address == key.address*/
		key = rbtree_key((unsigned long)address, (unsigned long)-1);
		rbtree_node_t *rn = rbtree_lookup_nearest(tree, &key, LKP_ALL, LEFT);

		if (rn != n)
			return NULL;
	}

	return cur; /* NULL if not found */
}


static vm_object_t *vm_find_object_by_address_userptr_range(manageable_aperture_t *app,
						    const void *address, int is_userptr)
{
	vm_object_t *cur = NULL;
	rbtree_t *tree = vm_object_tree(app, is_userptr);
	rbtree_key_t key = rbtree_key((unsigned long)address, 0);
	rbtree_node_t *rn = rbtree_lookup_nearest(tree, &key, LKP_ALL, RIGHT);
	rbtree_node_t *ln;
	void *start;
	uint64_t size;

	/* all nodes might sit on left side of *address*, in this case rn is NULL.
	 * So pick up the rightest one as rn.
	 */
	if (!rn)
		rn = rbtree_min_max(tree, RIGHT);

	if (is_userptr) {
		/* userptr might overlap. Need walk through the tree from right to left as only left nodes
		 * can obtain the *address*
		 */
		ln = rbtree_min_max(tree, LEFT);
	} else {
		/* if key->size is -1, it match the node with start <= address.
		 * if key->size is 0, it match the node with start < address.
		 */
		key = rbtree_key((unsigned long)address, -1);
		ln = rbtree_lookup_nearest(tree, &key, LKP_ALL, LEFT);
	}
	if (!ln)
		return NULL;

	while (rn) {
		cur = vm_object_entry(rn, is_userptr);
		if (is_userptr == 0) {
			start = cur->start;
			size = cur->size;
		} else {
			start = cur->userptr;
			size = cur->userptr_size;
		}

		if (address >= start &&
				(uint64_t)address < ((uint64_t)start + size))
			break;

		cur = NULL;

		if (ln == rn)
			break;

		rn = hsakmt_rbtree_prev(tree, rn);
	}

	return cur; /* NULL if not found */
}

static vm_object_t *vm_find_object_by_address(manageable_aperture_t *app,
					const void *address, uint64_t size)
{
	return vm_find_object_by_address_userptr(app, address, size, 0);
}

static vm_object_t *vm_find_object_by_address_range(manageable_aperture_t *app,
						    const void *address)
{
	return vm_find_object_by_address_userptr_range(app, address, 0);
}

static vm_object_t *vm_find_object_by_userptr(manageable_aperture_t *app,
					const void *address, HSAuint64 size)
{
	return vm_find_object_by_address_userptr(app, address, size, 1);
}

static vm_object_t *vm_find_object_by_userptr_range(manageable_aperture_t *app,
						const void *address)
{
	return vm_find_object_by_address_userptr_range(app, address, 1);
}

static vm_area_t *vm_find(manageable_aperture_t *app, void *address)
{
	vm_area_t *cur = app->vm_ranges;

	/* Look up the appropriate address range containing the given address */
	while (cur) {
		if (cur->start <= address && cur->end >= address)
			break;
		cur = cur->next;
	};

	return cur; /* NULL if not found */
}

static bool aperture_is_valid(void *app_base, void *app_limit)
{
	if (app_base && app_limit && app_base < app_limit)
		return true;
	return false;
}

/* Align size of a VM area
 *
 * Leave at least one guard page after every object to catch
 * out-of-bounds accesses with VM faults.
 */
static uint64_t vm_align_area_size(manageable_aperture_t *app, uint64_t size)
{
	return size + (uint64_t)app->guard_pages * PAGE_SIZE;
}

/*
 * Assumes that fmm_mutex is locked on entry.
 */
static void reserved_aperture_release(manageable_aperture_t *app,
				      void *address,
				      uint64_t MemorySizeInBytes)
{
	vm_area_t *area;
	uint64_t SizeOfRegion;

	MemorySizeInBytes = vm_align_area_size(app, MemorySizeInBytes);

	area = vm_find(app, address);
	if (!area)
		return;

	SizeOfRegion = VOID_PTRS_SUB(area->end, area->start) + 1;

	/* check if block is whole region or part of it */
	if (SizeOfRegion == MemorySizeInBytes) {
		vm_remove_area(app, area);
	} else if (SizeOfRegion > MemorySizeInBytes) {
		/* shrink from the start */
		if (area->start == address)
			area->start =
				VOID_PTR_ADD(area->start, MemorySizeInBytes);
		/* shrink from the end */
		else if (VOID_PTRS_SUB(area->end, address) + 1 ==
				MemorySizeInBytes)
			area->end = VOID_PTR_SUB(area->end, MemorySizeInBytes);
		/* split the area */
		else
			vm_split_area(app, area, address, MemorySizeInBytes);
	}

	if (app->is_cpu_accessible) {
		void *mmap_ret;

		/* Reset NUMA policy */
		mbind(address, MemorySizeInBytes, MPOL_DEFAULT, NULL, 0, 0);

		/*
		 * Atomically replace the CPU mapping with a PROT_NONE
		 * reservation. MAP_FIXED over the existing range drops the
		 * shmem pages (for MAP_SHARED allocations) and re-reserves the
		 * VA in a single syscall, leaving no unmapped window that a
		 * concurrent glibc mmap on another thread could claim
		 * (fmm_mutex does not serialize glibc's own mmaps).
		 */
		mmap_ret = mmap(address, MemorySizeInBytes, PROT_NONE,
			MAP_ANONYMOUS | MAP_NORESERVE | MAP_PRIVATE | MAP_FIXED,
			-1, 0);
		if (mmap_ret == MAP_FAILED)
			pr_err("Failed to reserve VA range %p: %s\n", address, strerror(errno));
	}
}

/*
 * returns allocated address or NULL. Assumes, that fmm_mutex is locked
 * on entry.
 */
static void *reserved_aperture_allocate_aligned(manageable_aperture_t *app,
						void *address,
						uint64_t MemorySizeInBytes,
						uint64_t align)
{
	uint64_t offset = 0, orig_align = align;
	vm_area_t *cur, *next;
	void *start;

	if (align < app->align)
		align = app->align;

	/* Align big buffers to the next power-of-2 up to huge page
	 * size for flexible fragment size TLB optimizations
	 */
	while (align < GPU_HUGE_PAGE_SIZE && MemorySizeInBytes >= (align << 1))
		align <<= 1;

	/* If no specific alignment was requested, align the end of
	 * buffers instead of the start. For fragment optimizations,
	 * aligning the start or the end achieves the same effective
	 * optimization. End alignment to the TLB cache line size is
	 * needed as a workaround for TLB issues on some older GPUs.
	 */
	if (orig_align <= (uint64_t)PAGE_SIZE)
		offset = align - (MemorySizeInBytes & (align - 1));

	MemorySizeInBytes = vm_align_area_size(app, MemorySizeInBytes);

	/* Find a big enough "hole" in the address space */
	cur = NULL;
	next = app->vm_ranges;
	start = address ? address :
		(void *)(ALIGN_UP((uint64_t)app->base, align) + offset);
	while (next) {
		if (next->start > start &&
		    VOID_PTRS_SUB(next->start, start) >= MemorySizeInBytes)
			break;

		cur = next;
		next = next->next;
		if (!address)
			start = (void *)(ALIGN_UP((uint64_t)cur->end + 1, align) + offset);
	}
	if (!next && VOID_PTRS_SUB(app->limit, start) + 1 < MemorySizeInBytes)
		/* No hole found and not enough space after the last area */
		return NULL;

	if (cur && address && address < (void *)ALIGN_UP((uint64_t)cur->end + 1, align))
		/* Required address is not free or overlaps */
		return NULL;

	if (cur && VOID_PTR_ADD(cur->end, 1) == start) {
		/* extend existing area */
		cur->end = VOID_PTR_ADD(start, MemorySizeInBytes-1);
	} else {
		vm_area_t *new_area;
		/* create a new area between cur and next */
		new_area = vm_create_and_init_area(start,
				VOID_PTR_ADD(start, (MemorySizeInBytes - 1)));
		if (!new_area)
			return NULL;
		new_area->next = next;
		new_area->prev = cur;
		if (cur)
			cur->next = new_area;
		else
			app->vm_ranges = new_area;
		if (next)
			next->prev = new_area;
	}

	return start;
}

void *hsakmt_mmap_allocate_aligned(int prot, int flags, uint64_t size, uint64_t align,
			    uint64_t guard_size, void *aper_base, void *aper_limit, int fd)
{
	void *addr, *aligned_addr, *aligned_end, *mapping_end;
	uint64_t aligned_padded_size;

	aligned_padded_size = size + guard_size * 2 + (align - PAGE_SIZE);

	/* Map memory PROT_NONE to alloc address space only */
	addr = mmap(0, aligned_padded_size, PROT_NONE, flags | MAP_ANONYMOUS, -1, 0);
	if (addr == MAP_FAILED) {
		pr_err("mmap failed: %s\n", strerror(errno));
		return NULL;
	}

	/* Adjust for alignment and guard pages */
	aligned_addr = (void *)ALIGN_UP((uint64_t)addr + guard_size, align);
	if (aligned_addr < aper_base ||
	    VOID_PTR_ADD(aligned_addr, size - 1) > aper_limit) {
		pr_err("mmap returned %p, out of range %p-%p\n", aligned_addr,
		       aper_base, aper_limit);
		munmap(addr, aligned_padded_size);
		return NULL;
	}

	/* Unmap padding and guard pages */
	if (aligned_addr > addr)
		munmap(addr, VOID_PTRS_SUB(aligned_addr, addr));

	aligned_end = VOID_PTR_ADD(aligned_addr, size);
	mapping_end = VOID_PTR_ADD(addr, aligned_padded_size);
	if (mapping_end > aligned_end)
		munmap(aligned_end, VOID_PTRS_SUB(mapping_end, aligned_end));

	if (prot == PROT_NONE)
		return aligned_addr;

	/*  MAP_FIXED to the aligned address with required prot */
	addr = mmap(aligned_addr, size, prot, flags | MAP_FIXED, fd, 0);
	if (addr == MAP_FAILED) {
		pr_err("mmap failed: %s\n", strerror(errno));
		return NULL;
	}

	return addr;
}

static void *mmap_aperture_allocate_aligned(manageable_aperture_t *aper,
					    void *address,
					    uint64_t size, uint64_t align)
{
	uint64_t guard_size;
	svm_t *svm = container_of(aper, svm_t, apertures);
	uint64_t alignment_size = PAGE_SIZE << svm->alignment_order;

	if (!aper->is_cpu_accessible) {
		pr_err("MMap Aperture must be CPU accessible\n");
		return NULL;
	}

	if (address) {
		void *addr;

#ifdef MAP_FIXED_NOREPLACE
		addr = mmap(address, size, PROT_NONE,
			MAP_ANONYMOUS | MAP_NORESERVE | MAP_PRIVATE | MAP_FIXED_NOREPLACE,
			-1, 0);
#else
		addr = mmap(address, size, PROT_NONE,
			MAP_ANONYMOUS | MAP_NORESERVE | MAP_PRIVATE,
			-1, 0);
#endif
		if (addr == MAP_FAILED) {
			pr_err("mmap failed: %s\n", strerror(errno));
			return NULL;
		}

#ifndef MAP_FIXED_NOREPLACE
		if (address != addr) {
			pr_err("mmap failed to return addr asked\n");
			munmap(addr, size);
			return NULL;
		}
#endif
		return addr;
	}

	/* Align big buffers to the next power-of-2. By default, the max alignment
	 * size is set to 2MB. This can be modified by the env variable
	 * HSA_MAX_VA_ALIGN. This variable sets the order of the alignment size as
	 * PAGE_SIZE * 2^HSA_MAX_VA_ALIGN. Setting HSA_MAX_VA_ALIGN = 18 (1GB),
	 * improves the time for memory allocation and mapping. But it might lose
	 * performance when GFX access it, specially for big allocations (>3GB).
	 */
	while (align < alignment_size && size >= (align << 1))
		align <<= 1;

	/* Add padding to guarantee proper alignment and leave guard
	 * pages on both sides
	 */
	guard_size = (uint64_t)aper->guard_pages * PAGE_SIZE;

	return hsakmt_mmap_allocate_aligned(PROT_NONE, MAP_ANONYMOUS | MAP_NORESERVE | MAP_PRIVATE,
				     size, align, guard_size, aper->base, aper->limit, -1);
}

static void mmap_aperture_release(manageable_aperture_t *aper,
				  void *addr, uint64_t size)
{
	if (!aper->is_cpu_accessible) {
		pr_err("MMap Aperture must be CPU accessible\n");
		return;
	}

	/* Reset NUMA policy */
	mbind(addr, size, MPOL_DEFAULT, NULL, 0, 0);

	/* Unmap memory */
	munmap(addr, size);
}

/* Wrapper functions to call aperture-specific VA management functions */
static void *aperture_allocate_area_aligned(manageable_aperture_t *app,
					    void *address,
					    uint64_t MemorySizeInBytes,
					    uint64_t align)
{
	return app->ops->allocate_area_aligned(app, address, MemorySizeInBytes, align ? align : app->align);
}
static void *aperture_allocate_area(manageable_aperture_t *app, void *address,
				    uint64_t MemorySizeInBytes)
{
	return app->ops->allocate_area_aligned(app, address, MemorySizeInBytes, app->align);
}
static void aperture_release_area(manageable_aperture_t *app, void *address,
				  uint64_t MemorySizeInBytes)
{
	app->ops->release_area(app, address, MemorySizeInBytes);
}

/*
 * mmap apertures reserve with MAP_FIXED_NOREPLACE or a kernel-chosen address,
 * so a successful reservation proves no CPU mapping existed in [mem, mem+size).
 * A userptr registration with a page in that range pins host pages that are
 * gone, and since userptrs are looked up first in mmap apertures it would
 * shadow the new object. Unmap and release such registrations, all
 * references at once, before the caller publishes its object.
 * Any registration that can reach the range has its key at or after
 * start - userptr_max_extent, so the walk starts there instead of at the
 * leftmost node. Caller holds app->fmm_mutex.
 */
static int fmm_retire_stale_userptrs(HsaKFDContext *ctx,
				     manageable_aperture_t *app,
				     void *mem, uint64_t size)
{
	uint64_t start = (uint64_t)mem;
	uint64_t end = PAGE_ALIGN_UP(start + size);
	/* Size 0 selects the first in-order node at that address. LKP_ADDR
	 * would stop on a larger duplicate and skip the smaller one to its left.
	 */
	uint64_t scan = start > app->userptr_max_extent ?
			start - app->userptr_max_extent : 0;
	rbtree_key_t key = rbtree_key(scan, 0);
	rbtree_node_t *n = rbtree_lookup_nearest(&app->user_tree, &key,
						 LKP_ALL, RIGHT);
	int ret;

	while (n) {
		vm_object_t *obj = vm_object_entry(n, 1);
		uint64_t ustart = (uint64_t)obj->userptr & ~(uint64_t)(PAGE_SIZE - 1);
		uint64_t uend = PAGE_ALIGN_UP((uint64_t)obj->userptr + obj->userptr_size);

		/* user_tree is ordered by userptr; fetch next before removal */
		n = hsakmt_rbtree_next(&app->user_tree, n);
		if (ustart >= end)
			break;
		if (uend <= start)
			continue;

		if (obj->mapped_device_id_array_size > 0) {
			obj->mapping_count = 1;
			ret = _fmm_unmap_from_gpu(ctx, app, obj->start, NULL, 0, obj);
			if (ret)
				return ret;
		}
		obj->registration_count = 1;
		ret = __fmm_release_locked(ctx, obj, app);
		if (ret)
			return ret;
	}

	return 0;
}

/* Reserve VA for a new object. Caller holds app->fmm_mutex. */
static void *aperture_reserve_area(HsaKFDContext *ctx, manageable_aperture_t *app,
				   void *address, uint64_t size, uint64_t align)
{
	void *mem = aperture_allocate_area_aligned(app, address, size, align);

	if (mem && app->ops == &mmap_aperture_ops &&
	    fmm_retire_stale_userptrs(ctx, app, mem, size)) {
		pr_err("Failed to retire stale userptr overlapping %p\n", mem);
		aperture_release_area(app, mem, size);
		return NULL;
	}

	return mem;
}

/* returns 0 on success. Assumes, that fmm_mutex is locked on entry */
static vm_object_t *aperture_allocate_object(manageable_aperture_t *app,
					     void *new_address,
					     bo_handle_t handle,
					     uint64_t MemorySizeInBytes,
					     HsaMemFlags mflags)
{
	vm_object_t *new_object;

	/* Allocate new object */
	new_object = vm_create_and_init_object(new_address,
					       MemorySizeInBytes,
					       handle, mflags);
	if (!new_object)
		return NULL;

	hsakmt_rbtree_insert(&app->tree, &new_object->node);

	return new_object;
}

static int32_t gpu_mem_find_by_gpu_id(struct hsa_kfd_fmm_context *fmm_ctx, uint32_t gpu_id)
{
	uint32_t i;

	for (i = 0 ; i < fmm_ctx->gpu_mem_count ; i++)
		if (fmm_ctx->gpu_mem[i].gpu_id == gpu_id)
			return i;

	return -1;
}

/* UKI DRM-mode MEMORY_AVAIL accounting: adjust the per-GPU count of VRAM bytes
 * allocated via the DRM BO path (positive delta on alloc, negative on release).
 * KFD's AVAILABLE_MEMORY ioctl is blind to these, so hsaKmtAvailableMemoryCtx()
 * subtracts the count to keep the reported availability accurate. */
static void fmm_drm_vram_account(struct hsa_kfd_fmm_context *fmm_ctx,
				 uint32_t gpu_id, int64_t delta)
{
	int32_t id = gpu_mem_find_by_gpu_id(fmm_ctx, gpu_id);

	if (id < 0)
		return;

	__atomic_add_fetch(&fmm_ctx->gpu_mem[id].drm_vram_used,
			   (uint64_t)delta, __ATOMIC_RELAXED);
}

HSAKMT_STATUS hsakmt_fmm_get_drm_vram_used(HsaKFDContext *ctx, uint32_t gpu_id,
					   uint64_t *bytes)
{
	struct hsa_kfd_fmm_context *fmm_ctx;
	int32_t id;

	if (!ctx || !bytes)
		return HSAKMT_STATUS_ERROR;

	fmm_ctx = ctx->fmm_context;
	if (!fmm_ctx)
		return HSAKMT_STATUS_ERROR;

	id = gpu_mem_find_by_gpu_id(fmm_ctx, gpu_id);
	if (id < 0)
		return HSAKMT_STATUS_ERROR;

	*bytes = __atomic_load_n(&fmm_ctx->gpu_mem[id].drm_vram_used,
				 __ATOMIC_RELAXED);
	return HSAKMT_STATUS_SUCCESS;
}

static int32_t gpu_mem_find_by_node_id(struct hsa_kfd_fmm_context *fmm_ctx, uint32_t node_id)
{
	uint32_t i;

	for (i = 0 ; i < fmm_ctx->gpu_mem_count ; i++)
		if (fmm_ctx->gpu_mem[i].node_id == node_id)
			return i;

	return -1;
}

static manageable_aperture_t *fmm_get_aperture(struct hsa_kfd_fmm_context *fmm_ctx, HsaApertureInfo info)
{
	switch (info.type) {
	case HSA_APERTURE_DGPU:
		return fmm_ctx->svm.dgpu_aperture;
	case HSA_APERTURE_DGPU_ALT:
		return fmm_ctx->svm.dgpu_alt_aperture;
	case HSA_APERTURE_GPUVM:
		return &fmm_ctx->gpu_mem[info.idx].gpuvm_aperture;
	case HSA_APERTURE_CPUVM:
		return &fmm_ctx->cpuvm_aperture;
	case HSA_APERTURE_MEMHANDLE:
		return &fmm_ctx->mem_handle_aperture;
	default:
		return NULL;
	}
}

static gpu_mem_t *fmm_is_scratch_aperture(struct hsa_kfd_fmm_context *fmm_ctx, const void *address)
{
	uint32_t i;

	for (i = 0; i < fmm_ctx->gpu_mem_count; i++) {
		if (fmm_ctx->gpu_mem[i].gpu_id == NON_VALID_GPU_ID)
			continue;

		if ((address >= fmm_ctx->gpu_mem[i].scratch_physical.base) &&
			(address <= fmm_ctx->gpu_mem[i].scratch_physical.limit))
			return &fmm_ctx->gpu_mem[i];

	}
	return NULL;
}

static manageable_aperture_t *fmm_find_aperture(struct hsa_kfd_fmm_context *fmm_ctx,
						const void *address,
						HsaApertureInfo *info)
{
	manageable_aperture_t *aperture = NULL;
	uint32_t i;
	HsaApertureInfo _info = { .type = HSA_APERTURE_UNSUPPORTED, .idx = 0};
	gpu_mem_t *gpu_mem_ptr = NULL;

	if ((address >= fmm_ctx->mem_handle_aperture.base) &&
		(address <= fmm_ctx->mem_handle_aperture.limit)){

		aperture = &fmm_ctx->mem_handle_aperture;
		_info.type = HSA_APERTURE_MEMHANDLE;

	} else if (hsakmt_is_dgpu) {
		if (address >= fmm_ctx->svm.dgpu_aperture->base &&
			address <= fmm_ctx->svm.dgpu_aperture->limit) {

			gpu_mem_ptr = fmm_is_scratch_aperture(fmm_ctx, address);
			if (gpu_mem_ptr) {
				aperture = &gpu_mem_ptr->scratch_physical;
			} else {
				aperture = fmm_ctx->svm.dgpu_aperture;
				_info.type = HSA_APERTURE_DGPU;
			}
		} else if (address >= fmm_ctx->svm.dgpu_alt_aperture->base &&
			address <= fmm_ctx->svm.dgpu_alt_aperture->limit) {
			aperture = fmm_ctx->svm.dgpu_alt_aperture;
			_info.type = HSA_APERTURE_DGPU_ALT;
		} else {
			/* Not in SVM, it can be system memory registered by userptr */
			aperture = fmm_ctx->svm.dgpu_aperture;
			_info.type = HSA_APERTURE_DGPU;
		}
	} else { /* APU */
		if (address >= fmm_ctx->svm.dgpu_aperture->base && address <= fmm_ctx->svm.dgpu_aperture->limit) {
			aperture = fmm_ctx->svm.dgpu_aperture;
			_info.type = HSA_APERTURE_DGPU;
		} else {
			/* gpuvm_aperture */
			for (i = 0; i < fmm_ctx->gpu_mem_count; i++) {
				if ((address >= fmm_ctx->gpu_mem[i].gpuvm_aperture.base) &&
					(address <= fmm_ctx->gpu_mem[i].gpuvm_aperture.limit)) {
					aperture = &fmm_ctx->gpu_mem[i].gpuvm_aperture;
					_info.type = HSA_APERTURE_GPUVM;
					_info.idx = i;
				}
			}
		}
		if (!aperture) {
			/* Not in GPUVM */
			aperture = &fmm_ctx->cpuvm_aperture;
			_info.type = HSA_APERTURE_CPUVM;
		}
	}

	if (info)
		*info = _info;

	return aperture;
}

static HsaMemFlags fmm_translate_ioc_to_hsa_flags(uint32_t ioc_flags)
{
	HsaMemFlags mflags = {0};

	if (!(ioc_flags & KFD_IOC_ALLOC_MEM_FLAGS_WRITABLE))
		mflags.ui32.ReadOnly = 1;
	if (!(ioc_flags & KFD_IOC_ALLOC_MEM_FLAGS_COHERENT))
		mflags.ui32.CoarseGrain = 1;
	if (ioc_flags & KFD_IOC_ALLOC_MEM_FLAGS_EXT_COHERENT)
		mflags.ui32.ExtendedCoherent = 1;
	if (ioc_flags & KFD_IOC_ALLOC_MEM_FLAGS_PUBLIC)
		mflags.ui32.HostAccess = 1;
	return mflags;
}

/*
 * SVM-API range tracking helpers. These mirror the registration_count handling
 * of regular userptr vm_objects so that SVM-API registrations can be torn down
 * symmetrically on deregistration.
 *
 * Every helper here runs with svm_api_mutex held, and the callers keep it held
 * across the SET_ATTR ioctl that grants or revokes access. The tree update and
 * the ioctl it implies must be one critical section: otherwise a NO_ACCESS
 * decided when a refcount reached zero can reach the kernel after a later
 * ACCESS_IN_PLACE grant for the same pages, which strands a live registration
 * without GPU access and faults whatever copy is in flight on it.
 */
static svm_api_range_t *svm_api_range_find(struct hsa_kfd_fmm_context *fmm_ctx,
					   void *user_addr)
{
	rbtree_key_t key = rbtree_key((unsigned long)user_addr, 0);
	rbtree_node_t *n = rbtree_lookup(&fmm_ctx->svm_api_range_tree, &key, LKP_ADDR);

	if (!n)
		return NULL;
	return rb_entry(n, svm_api_range_t, node);
}

/*
 * Track one SVM-API registration of @user_addr covering the page-rounded range
 * [@aligned_addr, @aligned_addr + @aligned_size).
 *
 * Each registration keeps its own extent, so buffers that merely share a page
 * no longer share a revoke extent. Repeat registrations of the same pointer are
 * refcounted, and only there can the extent grow to the largest span seen - an
 * allocator cannot hand out the same address twice while the first registration
 * is still live, so in practice that is the same buffer being re-registered.
 * Sub-ranges still owned by another registration are preserved by the interval
 * subtraction in svm_api_range_put_locked.
 *
 * Called before the grant ioctl so a concurrent deregister of a neighbor sees
 * this range and leaves the pages it covers alone. Returns whether the range is
 * now tracked, so a failed grant can drop the reference again.
 */
static bool svm_api_range_get_locked(struct hsa_kfd_fmm_context *fmm_ctx,
				     void *user_addr, void *aligned_addr,
				     uint64_t aligned_size, uint64_t user_size)
{
	svm_api_range_t *r;
	/* Register rounds out to map whole pages, revoke rounds in. The bytes
	 * past either end belong to whatever else shares those pages.
	 */
	HSAuint64 in_start = PAGE_ALIGN_UP((HSAuint64)user_addr);
	HSAuint64 in_end = ((HSAuint64)user_addr + user_size) & ~(HSAuint64)(PAGE_SIZE - 1);
	HSAuint64 in_size = in_end > in_start ? in_end - in_start : 0;

	r = svm_api_range_find(fmm_ctx, user_addr);
	if (r) {
		++r->refcount;
		if (aligned_size > r->size)
			r->size = aligned_size;
		if (in_size > r->revoke_size) {
			r->revoke_start = (void *)in_start;
			r->revoke_size = in_size;
		}
		if (r->size > fmm_ctx->svm_api_max_extent)
			fmm_ctx->svm_api_max_extent = r->size;
		return true;
	}

	r = calloc(1, sizeof(*r));
	if (!r) {
		/* Tracking is best-effort; failure only means deregistration
		 * falls back to the previous no-op behavior for this range.
		 */
		pr_warn("Failed to track SVM-API range %p, deregister will be a no-op\n",
			user_addr);
		return false;
	}
	r->start = aligned_addr;
	r->size = aligned_size;
	r->revoke_start = (void *)in_start;
	r->revoke_size = in_size;
	r->refcount = 1;
	r->node.key = rbtree_key((unsigned long)user_addr, 0);
	hsakmt_rbtree_insert(&fmm_ctx->svm_api_range_tree, &r->node);
	if (aligned_size > fmm_ctx->svm_api_max_extent)
		fmm_ctx->svm_api_max_extent = aligned_size;
	return true;
}

/*
 * Find the tracked range whose page-rounded extent covers @addr, for callers
 * that hand back an address inside a registered buffer rather than the pointer
 * it was registered with. Scans from base - svm_api_max_extent for the same
 * reason svm_api_range_put_locked does: a longer range further left can still
 * reach @addr.
 */
static svm_api_range_t *svm_api_range_find_containing(struct hsa_kfd_fmm_context *fmm_ctx,
						      void *addr)
{
	HSAuint64 a = (HSAuint64)addr;
	HSAuint64 scan = a > fmm_ctx->svm_api_max_extent ? a - fmm_ctx->svm_api_max_extent : 0;
	rbtree_key_t key = rbtree_key(scan, 0);
	rbtree_node_t *node = rbtree_lookup_nearest(&fmm_ctx->svm_api_range_tree, &key,
						    LKP_ADDR, RIGHT);

	while (node) {
		svm_api_range_t *r = rb_entry(node, svm_api_range_t, node);
		HSAuint64 start = (HSAuint64)r->start;

		if (start > a)
			break;
		if (a < start + r->size)
			return r;
		node = hsakmt_rbtree_next(&fmm_ctx->svm_api_range_tree, node);
	}
	return NULL;
}

/*
 * Record the GPUs a range was just mapped to, so deregistration revokes only
 * those. The grant happens in fmm_map_mem_svm_api(), which is the only place
 * that knows which GPUs the caller asked for; register sees no node list at
 * all. Repeated maps of the same pointer accumulate, so the revoke covers
 * every GPU that was ever granted.
 *
 * A map can arrive for a range that is not tracked under @user_addr:
 * hsa_amd_agents_allow_access() maps without registering first and may pass an
 * address inside the buffer, and tracking at register time is best-effort and
 * skipped if it could not allocate. The containing-range lookup handles the
 * first case. If nothing tracked covers the address there is nothing to attach
 * the GPUs to, so the grant is simply left in place - the same direction as a
 * range that fills no whole page, and it cannot produce the stale NO_ACCESS
 * this path exists to avoid.
 */
static void svm_api_range_add_gpus_locked(struct hsa_kfd_fmm_context *fmm_ctx,
					  void *user_addr, const uint32_t *gpu_ids,
					  uint32_t num_gpu_ids)
{
	uint32_t num_gpus = fmm_ctx->all_gpu_id_array_size / sizeof(uint32_t);
	svm_api_range_t *r = svm_api_range_find(fmm_ctx, user_addr);
	uint32_t i, j;

	if (!r)
		r = svm_api_range_find_containing(fmm_ctx, user_addr);
	if (!r)
		return;

	for (i = 0; i < num_gpu_ids; i++) {
		for (j = 0; j < num_gpus; j++) {
			if (fmm_ctx->all_gpu_id_array[j] != gpu_ids[i])
				continue;
			if (j < SVM_API_GPU_MASK_BITS)
				r->gpu_mask |= 1ULL << j;
			else
				r->gpu_all = true;
			break;
		}
	}
}

/*
 * Undo one svm_api_range_get_locked() whose grant then failed. Nothing reached
 * the kernel, so unlike svm_api_range_put_locked there is no revoke to work out
 * and this stays allocation-free on an error path that may itself be an
 * out-of-memory one.
 */
static void svm_api_range_unget_locked(struct hsa_kfd_fmm_context *fmm_ctx,
				       void *user_addr)
{
	svm_api_range_t *r = svm_api_range_find(fmm_ctx, user_addr);

	if (!r || --r->refcount > 0)
		return;

	hsakmt_rbtree_delete(&fmm_ctx->svm_api_range_tree, &r->node);
	free(r);

	/* Kept in step with svm_api_range_put_locked: a stale bound only
	 * widens later scans, but there is no reason to leave one behind.
	 */
	if (fmm_ctx->svm_api_range_tree.root == &fmm_ctx->svm_api_range_tree.sentinel)
		fmm_ctx->svm_api_max_extent = 0;
}

/* A page range whose GPU access must be revoked on deregister. */
struct svm_revoke_range {
	void *addr;
	uint64_t size;
};

/* Append [a, b) to a growable array. Best-effort: on OOM returns false and the
 * caller stops collecting (the unrevoked tail just keeps its GPU mapping). */
static bool svm_revoke_add(struct svm_revoke_range **arr, int *n, int *cap,
			   HSAuint64 a, HSAuint64 b)
{
	if (a >= b)
		return true;
	if (*n == *cap) {
		int nc = *cap ? *cap * 2 : 4;
		struct svm_revoke_range *t = realloc(*arr, nc * sizeof(**arr));

		if (!t)
			return false;
		*arr = t;
		*cap = nc;
	}
	(*arr)[*n].addr = (void *)a;
	(*arr)[*n].size = b - a;
	(*n)++;
	return true;
}

/*
 * Drop a reference on the SVM-API registration of @addr. If this was the last
 * reference, remove it and compute which sub-ranges of [base, base+size) no
 * *other* surviving registration still covers - those are the only ranges whose
 * GPU access must be revoked. Overlapping or page-rounded-neighbor
 * registrations keep coverage of the parts they still own, so a shared region
 * survives until its last owner is dropped.
 *
 * On return *out points to a malloc'd array of ranges (caller frees) and the
 * function returns the count (0 if nothing to revoke). The caller issues
 * NO_ACCESS per range while still holding svm_api_mutex.
 */
static int svm_api_range_put_locked(struct hsa_kfd_fmm_context *fmm_ctx, void *addr,
				    struct svm_revoke_range **out,
				    uint64_t *gpu_mask, bool *gpu_all)
{
	struct svm_revoke_range *ranges = NULL;
	int n = 0, cap = 0;
	HSAuint64 base, end, cur, scan;
	rbtree_key_t key;
	rbtree_node_t *node;
	svm_api_range_t *r;

	*out = NULL;
	*gpu_mask = 0;
	*gpu_all = false;

	r = svm_api_range_find(fmm_ctx, addr);
	if (!r || --r->refcount > 0)
		return 0;

	base = (HSAuint64)r->revoke_start;
	end = base + r->revoke_size;
	*gpu_mask = r->gpu_mask;
	*gpu_all = r->gpu_all;
	hsakmt_rbtree_delete(&fmm_ctx->svm_api_range_tree, &r->node);
	free(r);

	/* Never mapped, so nothing was ever granted to revoke. */
	if (!*gpu_mask && !*gpu_all)
		return 0;

	/* Fills no whole page, so nothing here is ours alone. */
	if (end <= base)
		return 0;

	/* Emit the gaps in [base, end) not covered by any surviving registration.
	 *
	 * Any registration that can reach into [base, end) must start after
	 * base - svm_api_max_extent, so the sweep starts at the first range from
	 * there on. Starting at the immediate predecessor of base is not enough:
	 * a longer range further left still covers base, and skipping it revokes
	 * GPU access to memory that registration still owns.
	 */
	cur = base;
	scan = base > fmm_ctx->svm_api_max_extent ? base - fmm_ctx->svm_api_max_extent : 0;
	key = rbtree_key(scan, 0);
	node = rbtree_lookup_nearest(&fmm_ctx->svm_api_range_tree, &key, LKP_ADDR, RIGHT);

	while (node && cur < end) {
		svm_api_range_t *o = rb_entry(node, svm_api_range_t, node);
		HSAuint64 ostart = (HSAuint64)o->start;
		HSAuint64 oend = ostart + o->size;

		if (oend <= cur) {		/* entirely before cur */
			node = hsakmt_rbtree_next(&fmm_ctx->svm_api_range_tree, node);
			continue;
		}
		if (ostart >= end)		/* past our range */
			break;
		if (ostart > cur) {		/* uncovered gap [cur, ostart) */
			if (!svm_revoke_add(&ranges, &n, &cap, cur,
					    ostart < end ? ostart : end))
				break;
			cur = ostart < end ? ostart : end;
		}
		if (oend > cur)			/* covered up to oend */
			cur = oend < end ? oend : end;
		node = hsakmt_rbtree_next(&fmm_ctx->svm_api_range_tree, node);
	}
	if (cur < end)				/* uncovered tail */
		svm_revoke_add(&ranges, &n, &cap, cur, end);

	/* svm_api_max_extent only ever grows, which just widens the scan above.
	 * Reset it once nothing is tracked so a single large registration does
	 * not keep widening every later scan for the life of the process.
	 */
	if (fmm_ctx->svm_api_range_tree.root == &fmm_ctx->svm_api_range_tree.sentinel)
		fmm_ctx->svm_api_max_extent = 0;

	*out = ranges;
	return n;
}

/*
 * Inverse of fmm_map_mem_svm_api(): revoke GPU access to the range. Only the
 * GPUs in @gpu_mask (indices into all_gpu_id_array) are revoked, or all of them
 * when @gpu_all is set, because only those were ever granted. Called with
 * svm_api_mutex held, when the last SVM-API registration of a range is removed.
 */
static HSAKMT_STATUS fmm_unregister_mem_svm_api(HsaKFDContext *ctx,
						void *aligned_addr,
						uint64_t aligned_size,
						uint64_t gpu_mask, bool gpu_all)
{
	struct hsa_kfd_fmm_context *fmm_ctx = ctx->fmm_context;
	uint32_t num_gpus = fmm_ctx->all_gpu_id_array_size / sizeof(uint32_t);
	struct kfd_ioctl_svm_args *args;
	size_t s_attr;
	uint32_t nattr, i;
	HSAKMT_STATUS ret = HSAKMT_STATUS_SUCCESS;

	if (!fmm_ctx->first_gpu_mem)
		return HSAKMT_STATUS_ERROR;

	/* NO_ACCESS only. The coherency flags are page granular and COHERENT is
	 * the kernel default, so clearing them drops whatever else shares those
	 * pages below default; on gfx942/950 that also turns a live mapping
	 * cached. NO_ACCESS is what the unmap and eviction skip key off.
	 */
	/* @gpu_all deliberately over-revokes: the mask holds one bit per GPU
	 * and anything beyond it sets @gpu_all instead, which then revokes
	 * every GPU rather than tracking which. NO_ACCESS for a GPU that was
	 * never granted is a no-op, and the ranges reaching here are only the
	 * ones no surviving registration covers, so it costs attributes and
	 * nothing else.
	 */
	nattr = 0;
	for (i = 0; i < num_gpus; i++)
		if (gpu_all || (i < SVM_API_GPU_MASK_BITS && (gpu_mask & (1ULL << i))))
			nattr++;
	if (!nattr)
		return HSAKMT_STATUS_SUCCESS;

	if (sizeof(*args) + nattr * sizeof(struct kfd_ioctl_svm_attribute) >
	    ((1UL << _IOC_SIZEBITS) - 1))
		return HSAKMT_STATUS_INVALID_PARAMETER;

	s_attr = nattr * sizeof(struct kfd_ioctl_svm_attribute);
	args = malloc(sizeof(*args) + s_attr);
	if (!args)
		return HSAKMT_STATUS_NO_MEMORY;

	args->start_addr = (HSAuint64)aligned_addr;
	args->size = aligned_size;
	args->op = KFD_IOCTL_SVM_OP_SET_ATTR;
	args->nattr = nattr;
	nattr = 0;
	for (i = 0; i < num_gpus; i++) {
		if (!gpu_all && (i >= SVM_API_GPU_MASK_BITS || !(gpu_mask & (1ULL << i))))
			continue;
		args->attrs[nattr].type = HSA_SVM_ATTR_NO_ACCESS;
		args->attrs[nattr].value = fmm_ctx->all_gpu_id_array[i];
		nattr++;
	}

	pr_debug("Deregistering from SVM %p size: %" PRIu64 "\n", aligned_addr,
		 aligned_size);
	/* Driver does one copy_from_user, with extra attrs size */
	if (hsakmt_ioctl(ctx->fd, AMDKFD_IOC_SVM + (s_attr << _IOC_SIZESHIFT), args)) {
		/* The VA may already be gone (e.g. the application unmapped it
		 * before deregistering); the kernel reclaims the SVM range via
		 * its MMU notifier in that case, so this is not fatal.
		 */
		pr_debug("op clear range attrs failed %s\n", strerror(errno));
		ret = HSAKMT_STATUS_ERROR;
	}

	free(args);
	return ret;
}

static bool svm_ranges_overlap(void *a_start, uint64_t a_size,
			       void *b_start, uint64_t b_size)
{
	HSAuint64 a = (HSAuint64)a_start, b = (HSAuint64)b_start;

	return a < b + b_size && b < a + a_size;
}

static bool svm_range_covers(void *outer_start, uint64_t outer_size,
			     void *inner_start, uint64_t inner_size)
{
	HSAuint64 o = (HSAuint64)outer_start, i = (HSAuint64)inner_start;

	return i >= o && i + inner_size <= o + outer_size;
}

/*
 * Make the deferred queue safe for a registration or a grant of
 * [address, address + size): cancel the queued revokes it fully covers, since
 * the range is live again and the pages would only have been re-granted, and
 * wait out anything else that overlaps rather than letting it land afterwards.
 *
 * Called with svm_api_mutex held; the wait drops it.
 */
static void svm_revoke_sync_locked(struct hsa_kfd_fmm_context *fmm_ctx,
				   void *address, uint64_t size)
{
	struct svm_revoke_work *prev, *w, *next;
	bool wait;

	if (!fmm_ctx->svm_revoke_head && !fmm_ctx->svm_revoke_inflight)
		return;

	do {
		wait = false;

		prev = NULL;
		w = fmm_ctx->svm_revoke_head;
		while (w) {
			next = w->next;

			if (!svm_ranges_overlap(address, size, w->addr, w->size)) {
				prev = w;
				w = next;
				continue;
			}
			if (!svm_range_covers(address, size, w->addr, w->size)) {
				/* Partial overlap: trimming it would be exact
				 * but this is rare, so let the worker finish
				 * it first instead.
				 */
				wait = true;
				break;
			}

			if (prev)
				prev->next = next;
			else
				fmm_ctx->svm_revoke_head = next;
			if (fmm_ctx->svm_revoke_tail == w)
				fmm_ctx->svm_revoke_tail = prev;
			free(w);
			w = next;
		}

		if (fmm_ctx->svm_revoke_inflight &&
		    svm_ranges_overlap(address, size,
				       fmm_ctx->svm_revoke_inflight->addr,
				       fmm_ctx->svm_revoke_inflight->size))
			wait = true;

		if (wait)
			pthread_cond_wait(&fmm_ctx->svm_revoke_retired,
					  &fmm_ctx->svm_api_mutex);
	} while (wait);
}

static void *svm_revoke_worker(void *arg)
{
	HsaKFDContext *ctx = arg;
	struct hsa_kfd_fmm_context *fmm_ctx = ctx->fmm_context;
	struct svm_revoke_work *w;

	pthread_mutex_lock(&fmm_ctx->svm_api_mutex);
	while (true) {
		while (!fmm_ctx->svm_revoke_head && !fmm_ctx->svm_revoke_stop)
			pthread_cond_wait(&fmm_ctx->svm_revoke_queued,
					  &fmm_ctx->svm_api_mutex);

		w = fmm_ctx->svm_revoke_head;
		if (!w) {
			if (fmm_ctx->svm_revoke_stop)
				break;
			continue;
		}

		fmm_ctx->svm_revoke_head = w->next;
		if (!fmm_ctx->svm_revoke_head)
			fmm_ctx->svm_revoke_tail = NULL;
		fmm_ctx->svm_revoke_inflight = w;

		/* The ioctl runs without the mutex so registrations of other
		 * ranges are not blocked behind it; overlapping ones wait in
		 * svm_revoke_sync_locked() on svm_revoke_inflight.
		 */
		pthread_mutex_unlock(&fmm_ctx->svm_api_mutex);
		fmm_unregister_mem_svm_api(ctx, w->addr, w->size,
					   w->gpu_mask, w->gpu_all);
		pthread_mutex_lock(&fmm_ctx->svm_api_mutex);

		fmm_ctx->svm_revoke_inflight = NULL;
		free(w);
		pthread_cond_broadcast(&fmm_ctx->svm_revoke_retired);
	}
	pthread_mutex_unlock(&fmm_ctx->svm_api_mutex);

	return NULL;
}

/* Called with svm_api_mutex held. Returns false if the caller should just
 * issue the revoke itself.
 */
static bool svm_revoke_enqueue_locked(HsaKFDContext *ctx, void *addr, uint64_t size,
				      uint64_t gpu_mask, bool gpu_all)
{
	struct hsa_kfd_fmm_context *fmm_ctx = ctx->fmm_context;
	struct svm_revoke_work *w;

	if (!fmm_ctx->svm_revoke_running) {
		if (pthread_create(&fmm_ctx->svm_revoke_thread, NULL,
				   svm_revoke_worker, ctx)) {
			pr_debug("failed to start the SVM revoke worker: %s\n",
				 strerror(errno));
			return false;
		}
		fmm_ctx->svm_revoke_running = true;
	}

	w = malloc(sizeof(*w));
	if (!w)
		return false;

	w->next = NULL;
	w->addr = addr;
	w->size = size;
	w->gpu_mask = gpu_mask;
	w->gpu_all = gpu_all;

	if (fmm_ctx->svm_revoke_tail)
		fmm_ctx->svm_revoke_tail->next = w;
	else
		fmm_ctx->svm_revoke_head = w;
	fmm_ctx->svm_revoke_tail = w;

	pthread_cond_signal(&fmm_ctx->svm_revoke_queued);

	return true;
}

/* Drain the queue and stop the worker. Safe to call when it never started. */
static void svm_revoke_worker_stop(HsaKFDContext *ctx)
{
	struct hsa_kfd_fmm_context *fmm_ctx = ctx->fmm_context;
	pthread_t thread;

	pthread_mutex_lock(&fmm_ctx->svm_api_mutex);
	if (!fmm_ctx->svm_revoke_running) {
		pthread_mutex_unlock(&fmm_ctx->svm_api_mutex);
		return;
	}
	fmm_ctx->svm_revoke_stop = true;
	thread = fmm_ctx->svm_revoke_thread;
	pthread_cond_broadcast(&fmm_ctx->svm_revoke_queued);
	pthread_mutex_unlock(&fmm_ctx->svm_api_mutex);

	pthread_join(thread, NULL);

	pthread_mutex_lock(&fmm_ctx->svm_api_mutex);
	fmm_ctx->svm_revoke_running = false;
	fmm_ctx->svm_revoke_stop = false;
	pthread_mutex_unlock(&fmm_ctx->svm_api_mutex);
}

/* Join the worker, if it is still running, and destroy the conds it waits on.
 * The context outlives hsakmt_fmm_destroy_process_apertures(), which can be
 * followed by another init of the apertures, so the conds stay until the
 * context itself is freed.
 */
void hsakmt_kfdcontext_fini_fmm_context(HsaKFDContext *ctx)
{
	struct hsa_kfd_fmm_context *fmm_ctx = ctx->fmm_context;

	svm_revoke_worker_stop(ctx);
	pthread_cond_destroy(&fmm_ctx->svm_revoke_queued);
	pthread_cond_destroy(&fmm_ctx->svm_revoke_retired);
}

/* After fork the worker does not exist in the child, so drop the queue it
 * would have drained instead of trying to join a thread that is gone.
 */
static void svm_revoke_worker_reset(struct hsa_kfd_fmm_context *fmm_ctx)
{
	struct svm_revoke_work *w, *next;

	for (w = fmm_ctx->svm_revoke_head; w; w = next) {
		next = w->next;
		free(w);
	}
	free(fmm_ctx->svm_revoke_inflight);

	fmm_ctx->svm_revoke_head = NULL;
	fmm_ctx->svm_revoke_tail = NULL;
	fmm_ctx->svm_revoke_inflight = NULL;
	fmm_ctx->svm_revoke_running = false;
	fmm_ctx->svm_revoke_stop = false;
}

static HSAKMT_STATUS fmm_register_mem_svm_api(HsaKFDContext *ctx,
						  void *address,
					      uint64_t size, HsaMemFlags flags)
{
	struct kfd_ioctl_svm_args *args;
	size_t s_attr;
	HSAuint32 page_offset = (HSAuint64)address & (PAGE_SIZE-1);
	HSAuint64 aligned_addr = (HSAuint64)address - page_offset;
	HSAuint64 aligned_size = PAGE_ALIGN_UP(page_offset + size);
	struct hsa_kfd_fmm_context *fmm_ctx = ctx->fmm_context;
	bool tracked = false;
	HSAKMT_STATUS ret;

	if (!fmm_ctx->first_gpu_mem)
		return HSAKMT_STATUS_ERROR;

	/* s_attr is a compile-time constant (16 bytes); no overflow possible */
	s_attr = 2 * sizeof(struct kfd_ioctl_svm_attribute);
	args = malloc(sizeof(*args) + s_attr);
	if (!args)
		return HSAKMT_STATUS_NO_MEMORY;

	args->start_addr = aligned_addr;
	args->size = aligned_size;
	args->op = KFD_IOCTL_SVM_OP_SET_ATTR;
	args->nattr = 2;
	args->attrs[0].type = flags.ui32.CoarseGrain ?
			      HSA_SVM_ATTR_CLR_FLAGS : HSA_SVM_ATTR_SET_FLAGS;
	args->attrs[0].value = HSA_SVM_FLAG_COHERENT;
	args->attrs[1].type = flags.ui32.ExtendedCoherent ?
							HSA_SVM_ATTR_SET_FLAGS : HSA_SVM_ATTR_CLR_FLAGS;
	args->attrs[1].value = HSA_SVM_FLAG_EXT_COHERENT;
	pr_debug("Registering to SVM %p size: %ld\n", (void*)aligned_addr,
		 aligned_size);

	/* Start tracking before the ioctl so a concurrent deregister of a
	 * neighbor already sees this range and spares the pages it covers.
	 *
	 * No ACCESS_IN_PLACE here: register carries no node list, so granting
	 * from here could only mean every GPU in the system. The map that
	 * follows knows the caller's GPUs and grants exactly those, which is
	 * also what clears any NO_ACCESS a previous deregister left behind on a
	 * reused VA. The coherency-flag attributes below never conflict with a
	 * concurrent NO_ACCESS, so the mutex does not span this ioctl.
	 */
	if (fmm_ctx->svm.svm_host_unregister) {
		pthread_mutex_lock(&fmm_ctx->svm_api_mutex);
		svm_revoke_sync_locked(fmm_ctx, (void *)aligned_addr, aligned_size);
		tracked = svm_api_range_get_locked(fmm_ctx, address, (void *)aligned_addr,
						   aligned_size, size);
		pthread_mutex_unlock(&fmm_ctx->svm_api_mutex);
	}

	/* Driver does one copy_from_user, with extra attrs size */
	if (hsakmt_ioctl(ctx->fd, AMDKFD_IOC_SVM + (s_attr << _IOC_SIZESHIFT), args)) {
		pr_debug("op set range attrs failed %s\n", strerror(errno));
		if (tracked) {
			/* Give the reference back; nothing was granted. */
			pthread_mutex_lock(&fmm_ctx->svm_api_mutex);
			svm_api_range_unget_locked(fmm_ctx, address);
			pthread_mutex_unlock(&fmm_ctx->svm_api_mutex);
		}
		ret = HSAKMT_STATUS_ERROR;
		goto out;
	}

	ret = HSAKMT_STATUS_SUCCESS;

out:
	free(args);
	return ret;
}

static HSAKMT_STATUS fmm_map_mem_svm_api(HsaKFDContext *ctx,
					      void *address,
					      uint64_t size,
					      uint32_t *nodes_to_map,
					      uint32_t nodes_array_size)
{
	struct kfd_ioctl_svm_args *args;
	size_t s_attr;
	uint32_t i, nattr;
	struct hsa_kfd_fmm_context *fmm_ctx = ctx->fmm_context;
	HSAKMT_STATUS ret;

	if (!fmm_ctx->first_gpu_mem)
		return HSAKMT_STATUS_ERROR;

	nattr = nodes_array_size;

	/* Check ioctl size-field limit (14 bits = 16383 bytes max, ~2044 attrs) */
	if (sizeof(*args) + nattr * sizeof(struct kfd_ioctl_svm_attribute) > ((1UL << _IOC_SIZEBITS) - 1))
		return HSAKMT_STATUS_INVALID_PARAMETER;

	s_attr = sizeof(struct kfd_ioctl_svm_attribute) * nattr;
	args = malloc(sizeof(*args) + s_attr);
	if (!args)
		return HSAKMT_STATUS_NO_MEMORY;

	args->start_addr = (uint64_t)address;
	args->size = size;
	args->op = KFD_IOCTL_SVM_OP_SET_ATTR;
	args->nattr = nattr;
	for (i = 0; i < nodes_array_size; i++) {
		args->attrs[i].type = HSA_SVM_ATTR_ACCESS_IN_PLACE;
		args->attrs[i].value = nodes_to_map[i];
	}
	/* Driver does one copy_from_user, with extra attrs size */
	if (hsakmt_ioctl(ctx->fd, AMDKFD_IOC_SVM + (s_attr << _IOC_SIZESHIFT), args)) {
		pr_debug("op set range attrs failed %s\n", strerror(errno));
		ret = HSAKMT_STATUS_ERROR;
		goto out;
	}

	ret = HSAKMT_STATUS_SUCCESS;

out:
	free(args);
	return ret;
}

/* Test if allocation type should be done with DRM or KFD (used for testing/debugging when transitioning to DRM) */
static bool is_supported_on_drm(alloc_flags_t alloc_flags) {
	/* ALLOC_DOMAIN_SYSTEM is routed through the DRM BO path so host (GTT/
	 * userptr) memory is mapped into the DRM VM and visible to DRM user queues.
	 * Earlier UKI kernels rejected anonymous GTT/userptr DRM BO allocs, so
	 * system memory was excluded and fell back to the KFD path — leaving it in
	 * the KFD VM, invisible to DRM user queues, which caused compute/CPF page
	 * faults when a user-queue kernel touched host buffers (e.g. async copy
	 * source/dest). Re-verified working on drm 3.64 (6.19.0-kfd): anonymous GTT
	 * alloc, userptr, and GPU VA map all succeed. fmm_allocate_memory_object_drm
	 * already handles ALLOC_DOMAIN_SYSTEM (userptr or GTT heap). */
	return (alloc_flags.domain == ALLOC_DOMAIN_VRAM) ||
               (alloc_flags.domain == ALLOC_DOMAIN_SYSTEM) ||
               (alloc_flags.domain == ALLOC_DOMAIN_USERMEM);
}

static uint32_t fmm_translate_alloc_to_kfd_ioc_flags(
									struct hsa_kfd_fmm_context *fmm_ctx,
												alloc_flags_t alloc_flags) {
	uint32_t ioc_flags = 0;
	const alloc_domain_t domain = alloc_flags.domain;
	const HsaMemFlags mflags = alloc_flags.mflags;

	if (domain == ALLOC_DOMAIN_VRAM) {
		ioc_flags = KFD_IOC_ALLOC_MEM_FLAGS_VRAM;
		ioc_flags |= fmm_translate_hsa_to_ioc_flags(mflags);

		if (mflags.ui32.HostAccess)
			ioc_flags |= KFD_IOC_ALLOC_MEM_FLAGS_PUBLIC;

		if (!mflags.ui32.CoarseGrain || fmm_ctx->svm.disable_cache)
			ioc_flags |= KFD_IOC_ALLOC_MEM_FLAGS_COHERENT;

		if (mflags.ui32.Uncached || fmm_ctx->svm.disable_cache)
			ioc_flags |= KFD_IOC_ALLOC_MEM_FLAGS_UNCACHED;

		if (mflags.ui32.ExtendedCoherent)
			ioc_flags |= KFD_IOC_ALLOC_MEM_FLAGS_EXT_COHERENT;

		if (mflags.ui32.Contiguous)
			ioc_flags |= KFD_IOC_ALLOC_MEM_FLAGS_CONTIGUOUS_BEST_EFFORT;

	} else if (domain == ALLOC_DOMAIN_SYSTEM) {
		ioc_flags = fmm_translate_hsa_to_ioc_flags(mflags);

		if (!mflags.ui32.CoarseGrain || fmm_ctx->svm.disable_cache)
			ioc_flags |= KFD_IOC_ALLOC_MEM_FLAGS_COHERENT;

		if (mflags.ui32.Uncached || fmm_ctx->svm.disable_cache)
			ioc_flags |= KFD_IOC_ALLOC_MEM_FLAGS_UNCACHED;

		if (!mflags.ui32.NonPaged && fmm_ctx->svm.userptr_for_paged_mem)
			ioc_flags |= KFD_IOC_ALLOC_MEM_FLAGS_USERPTR;
		else
			ioc_flags |= KFD_IOC_ALLOC_MEM_FLAGS_GTT;

	} else if (domain == ALLOC_DOMAIN_USERMEM) {
		ioc_flags = KFD_IOC_ALLOC_MEM_FLAGS_USERPTR |
			KFD_IOC_ALLOC_MEM_FLAGS_WRITABLE |
			KFD_IOC_ALLOC_MEM_FLAGS_EXECUTABLE;

		if (!mflags.ui32.CoarseGrain)
			ioc_flags |= KFD_IOC_ALLOC_MEM_FLAGS_COHERENT;

		if (mflags.ui32.ExtendedCoherent)
			ioc_flags |= KFD_IOC_ALLOC_MEM_FLAGS_EXT_COHERENT;

	} else if (domain == ALLOC_DOMAIN_DOORBELL) {
		ioc_flags = KFD_IOC_ALLOC_MEM_FLAGS_DOORBELL |
			KFD_IOC_ALLOC_MEM_FLAGS_WRITABLE |
			KFD_IOC_ALLOC_MEM_FLAGS_COHERENT;

	} else if ((domain == ALLOC_DOMAIN_SCRATCH) ||
		   (domain == ALLOC_DOMAIN_SCRATCH_HOST)) {
		ioc_flags = (domain == ALLOC_DOMAIN_SCRATCH_HOST) ? KFD_IOC_ALLOC_MEM_FLAGS_GTT : KFD_IOC_ALLOC_MEM_FLAGS_VRAM;
		ioc_flags |= KFD_IOC_ALLOC_MEM_FLAGS_WRITABLE;

	} else if (domain == ALLOC_DOMAIN_MMIO) {
		ioc_flags = KFD_IOC_ALLOC_MEM_FLAGS_MMIO_REMAP |
			KFD_IOC_ALLOC_MEM_FLAGS_WRITABLE |
			KFD_IOC_ALLOC_MEM_FLAGS_COHERENT;

	} else {
		assert(false && "Invalid alloc domain!");
	}

	return ioc_flags;
}

static HSAKMT_STATUS fmm_unmap_mem_svm_api(HsaKFDContext *ctx,
					   void *address,
					   uint64_t size,
					   uint32_t *nodes_to_unmap,
					   uint32_t num_of_nodes)
{
	struct kfd_ioctl_svm_args *args;
	size_t s_attr;
	uint32_t i;
	struct hsa_kfd_fmm_context *fmm_ctx = ctx->fmm_context;
	HSAKMT_STATUS ret;

	if (!fmm_ctx->first_gpu_mem)
		return HSAKMT_STATUS_ERROR;

	/* Check ioctl size-field limit (14 bits = 16383 bytes max, ~2044 attrs) */
	if (sizeof(*args) + num_of_nodes * sizeof(struct kfd_ioctl_svm_attribute) > ((1UL << _IOC_SIZEBITS) - 1))
		return HSAKMT_STATUS_INVALID_PARAMETER;

	s_attr = sizeof(struct kfd_ioctl_svm_attribute) * num_of_nodes;
	args = malloc(sizeof(*args) + s_attr);
	if (!args)
		return HSAKMT_STATUS_NO_MEMORY;

	args->start_addr = (uint64_t)address;
	args->size = size;
	args->op = KFD_IOCTL_SVM_OP_SET_ATTR;
	args->nattr = num_of_nodes;
	for (i = 0; i < num_of_nodes; i++) {
		args->attrs[i].type = HSA_SVM_ATTR_NO_ACCESS;
		args->attrs[i].value = nodes_to_unmap[i];
	}
	/* Driver does one copy_from_user, with extra attrs size */
	if (hsakmt_ioctl(ctx->fd, AMDKFD_IOC_SVM + (s_attr << _IOC_SIZESHIFT), args)) {
		pr_debug("op set range attrs failed %s\n", strerror(errno));
		ret = HSAKMT_STATUS_ERROR;
		goto out;
	}

	ret = HSAKMT_STATUS_SUCCESS;
out:
	free(args);
	return ret;
}

/* After allocating the memory, return the vm_object created for this memory.
 * Return NULL if any failure.
 */
static vm_object_t *fmm_allocate_memory_object_kfd(HsaKFDContext *ctx,
						uint32_t gpu_id, void *mem,

						uint64_t MemorySizeInBytes,
						manageable_aperture_t *aperture,
						uint64_t *mmap_offset,
						alloc_flags_t alloc_flags)
{
	struct kfd_ioctl_alloc_memory_of_gpu_args args = {0};
	struct kfd_ioctl_free_memory_of_gpu_args free_args = {0};
	vm_object_t *vm_obj = NULL;
	uint32_t ioc_flags;
	HsaMemFlags mflags;
	uint64_t offset = 0, total_size, size;
	struct hsa_kfd_fmm_context *fmm_ctx = ctx->fmm_context;

	if (!mem)
		return NULL;

	ioc_flags = fmm_translate_alloc_to_kfd_ioc_flags(fmm_ctx, alloc_flags);

	/* Allocate memory from amdkfd */
	args.gpu_id = gpu_id;

	args.flags = ioc_flags |
		KFD_IOC_ALLOC_MEM_FLAGS_NO_SUBSTITUTE;
	args.va_addr = (uint64_t)mem;
	if (!hsakmt_is_dgpu &&
	    (ioc_flags & KFD_IOC_ALLOC_MEM_FLAGS_VRAM))
		args.va_addr = VOID_PTRS_SUB(mem, aperture->base);

	/* if allocate vram-only, use an invalid VA */
	if (aperture == &fmm_ctx->mem_handle_aperture)
		args.va_addr = 0;

	total_size = 0;
	/* Split to multiple buffers, if size is too big */
	if (ioc_flags & KFD_IOC_ALLOC_MEM_FLAGS_USERPTR) {
		size = MemorySizeInBytes < BIGGEST_SINGLE_BUF_SIZE ?
			MemorySizeInBytes : BIGGEST_SINGLE_BUF_SIZE;
		offset = *mmap_offset;
		args.mmap_offset = *mmap_offset;
	} else {
		size = MemorySizeInBytes;
	}

	mflags = fmm_translate_ioc_to_hsa_flags(ioc_flags);

	do {
		bo_handle_t handle;

		args.size = size;

		if (hsakmt_ioctl(ctx->fd, AMDKFD_IOC_ALLOC_MEMORY_OF_GPU, &args))
			goto err_hsakmt_ioctl_failed;

		handle.kfd = args.handle;

		/* Allocate object */
		if (!vm_obj) {
			pthread_mutex_lock(&aperture->fmm_mutex);
			vm_obj = aperture_allocate_object(aperture, mem, handle,
					MemorySizeInBytes, mflags);

			pthread_mutex_unlock(&aperture->fmm_mutex);
			if (!vm_obj)
				goto err_object_allocation_failed;

			if (mmap_offset)
				*mmap_offset = args.mmap_offset;
		} else {
			vm_obj->handles[vm_obj->handle_num++] = handle;
		}

		args.va_addr += size;
		offset += size;

		if (ioc_flags & KFD_IOC_ALLOC_MEM_FLAGS_USERPTR)
			args.mmap_offset = offset;

		total_size += size;
		if (total_size + BIGGEST_SINGLE_BUF_SIZE > MemorySizeInBytes)
			size = MemorySizeInBytes - total_size;
		else
			size = BIGGEST_SINGLE_BUF_SIZE;
	} while (total_size < MemorySizeInBytes);

	return vm_obj;

err_object_allocation_failed:
	free_args.handle = args.handle;
	if (hsakmt_ioctl(ctx->fd, AMDKFD_IOC_FREE_MEMORY_OF_GPU, &free_args)) {
		pr_err("Failed to free GPU memory with handle: 0x%llx\n", free_args.handle);
	}
err_hsakmt_ioctl_failed:
	if (vm_obj) {
		do {
			free_args.handle = vm_obj->handles[--vm_obj->handle_num].kfd;
			if (hsakmt_ioctl(ctx->fd, AMDKFD_IOC_FREE_MEMORY_OF_GPU, &free_args))
				pr_err("Failed to free GPU memory with handle: 0x%llx\n", free_args.handle);
		} while (vm_obj->handle_num);
		pthread_mutex_lock(&aperture->fmm_mutex);
		vm_remove_object(aperture, vm_obj);
		pthread_mutex_unlock(&aperture->fmm_mutex);
	}
	return NULL;
}

/* DRM: fetch a BO's mmap offset via a raw GEM_MMAP ioctl. Replaces the libdrm
 * amdgpu_bo_get_mmap_offset() wrapper, which UKI no longer adds to libdrm. */
static int fmm_drm_bo_mmap_offset(amdgpu_device_handle dev, amdgpu_bo_handle bo,
				  uint64_t *mmap_offset)
{
	union drm_amdgpu_gem_mmap mmap_arg = {0};
	uint32_t kms_handle = 0;
	int drm_fd = hsakmt_amdgpu_device_get_fd(dev);

	if (drm_fd < 0 ||
	    hsakmt_amdgpu_bo_export(bo, amdgpu_bo_handle_type_kms, &kms_handle) != 0)
		return -1;

	mmap_arg.in.handle = kms_handle;
	if (hsakmt_ioctl(drm_fd, DRM_IOCTL_AMDGPU_GEM_MMAP, &mmap_arg) != 0)
		return -1;

	*mmap_offset = mmap_arg.out.addr_ptr;
	return 0;
}

static vm_object_t *fmm_allocate_memory_object_drm(
												struct hsa_kfd_fmm_context *ffm_ctx,
												uint32_t gpu_id, void *mem,
												uint64_t MemorySizeInBytes,
												manageable_aperture_t *aperture,
												uint64_t *mmap_offset,
												alloc_flags_t alloc_flags)
{
	vm_object_t *vm_obj = NULL;
	bo_handle_t handle;
	amdgpu_device_handle device_handle;

	if (!mem)
		return NULL;

	device_handle = fmm_get_amdgpu_device_handle(ffm_ctx, gpu_id);
	if (!device_handle) {
		pr_err("Failed to get device_handle for gpu_id %u\n", gpu_id);
		return NULL;
	}

	if ((alloc_flags.domain == ALLOC_DOMAIN_USERMEM) ||
		((alloc_flags.domain == ALLOC_DOMAIN_SYSTEM) &&
		 (!alloc_flags.mflags.ui32.NonPaged &&
										ffm_ctx->svm.userptr_for_paged_mem))) {
		uint64_t bo_addr;
		uint64_t size_remaining = MemorySizeInBytes;

		if (!mmap_offset) {
			pr_err("mmap_offset is NULL!\n");
			return NULL;
		}
		bo_addr = *mmap_offset;
		while (size_remaining > 0) {
				/* Split to multiple buffers, if size is too big */
				uint64_t bo_size = size_remaining < BIGGEST_SINGLE_BUF_SIZE ? size_remaining : BIGGEST_SINGLE_BUF_SIZE;

				if (amdgpu_create_bo_from_user_mem(device_handle,
														(void *) bo_addr,
														bo_size,
														&handle.drm) != 0) {
						pr_err("Failed to create BO from user mem!\n");
						goto err_create_usermem_bo_failed;
				}
				if (!vm_obj) {
					pthread_mutex_lock(&aperture->fmm_mutex);
					vm_obj = aperture_allocate_object(aperture, mem, handle,
													MemorySizeInBytes, alloc_flags.mflags);
					pthread_mutex_unlock(&aperture->fmm_mutex);
					if (!vm_obj)
							goto err_object_allocation_failed;
					vm_obj->alloc_flags.domain = alloc_flags.domain;
				} else {
						vm_obj->handles[vm_obj->handle_num++] = handle;
				}
				bo_addr += bo_size;
				size_remaining -= bo_size;
			}
	} else {
		struct amdgpu_bo_alloc_request req = { 0 };
		uint32_t gem_domain = 0;
		uint64_t gem_flags = 0;

		if (alloc_flags.domain == ALLOC_DOMAIN_VRAM) {
			gem_domain = AMDGPU_GEM_DOMAIN_VRAM;

			if (alloc_flags.mflags.ui32.HostAccess) {
				gem_flags |= AMDGPU_GEM_CREATE_CPU_ACCESS_REQUIRED;
			}
			if (alloc_flags.mflags.ui32.Contiguous) {
					gem_flags |= AMDGPU_GEM_CREATE_VRAM_CONTIGUOUS;
			}
			} else if (alloc_flags.domain == ALLOC_DOMAIN_SYSTEM) {
					gem_domain = AMDGPU_GEM_DOMAIN_GTT;
			} else {
					pr_err("Unsupported allocation domain! (domain: %u)\n", alloc_flags.domain);
					return NULL;
			}
			/* Flags settings common to all domains */
			if (!alloc_flags.mflags.ui32.CoarseGrain || ffm_ctx->svm.disable_cache)
					gem_flags |= AMDGPU_GEM_CREATE_COHERENT;
			if (alloc_flags.mflags.ui32.ExtendedCoherent)
					gem_flags |= AMDGPU_GEM_CREATE_EXT_COHERENT;
			if (alloc_flags.mflags.ui32.Uncached || ffm_ctx->svm.disable_cache)
					gem_flags |= AMDGPU_GEM_CREATE_UNCACHED;

			/* Create and allocate the BO */
			req.alloc_size = MemorySizeInBytes;
			req.phys_alignment = 0;
			req.preferred_heap = gem_domain;
			req.flags = gem_flags;

			if (amdgpu_bo_alloc(device_handle, &req, &handle.drm) != 0) {
					pr_err("Failed to allocate BO!\n");
					return NULL;
			}

			if (mmap_offset) {
					if (fmm_drm_bo_mmap_offset(device_handle, handle.drm, mmap_offset) != 0) {
							pr_err("Failed to mmap BO!\n");
							goto err_get_mmap_offset_failed;
					}
			}

			pthread_mutex_lock(&aperture->fmm_mutex);
			vm_obj = aperture_allocate_object(aperture, mem, handle,
											MemorySizeInBytes, alloc_flags.mflags);
			pthread_mutex_unlock(&aperture->fmm_mutex);
			if (!vm_obj)
					goto err_object_allocation_failed;
			vm_obj->alloc_flags.domain = alloc_flags.domain;

			/* UKI: KFD's AVAILABLE_MEMORY ioctl does not see DRM-BO VRAM
			 * allocations. Track them per-GPU so MEMORY_AVAIL reflects both
			 * this allocation and its later release. Only VRAM is charged;
			 * GTT/system is not device memory, and contiguous VRAM never
			 * reaches this path (it is routed through KFD). */
			if (alloc_flags.domain == ALLOC_DOMAIN_VRAM) {
					vm_obj->drm_vram_counted = true;
					vm_obj->drm_vram_gpu_id = gpu_id;
					fmm_drm_vram_account(ffm_ctx, gpu_id,
							     (int64_t)MemorySizeInBytes);
			}
		}
		return vm_obj;

err_get_mmap_offset_failed:
err_object_allocation_failed:
		{
				amdgpu_bo_handle bo_handle = handle.drm;
				if (amdgpu_bo_free(bo_handle) != 0)
						pr_err("Failed to free GPU memory with handle: %p\n",
																	bo_handle);
		}
		return NULL;

err_create_usermem_bo_failed:
		if (vm_obj) {
				do {
					amdgpu_bo_handle bo_handle =
								vm_obj->handles[--vm_obj->handle_num].drm;
					if (amdgpu_bo_free(bo_handle) != 0)
							pr_err("Failed to free GPU memory with handle: %p\n",
																	  bo_handle);
				} while (vm_obj->handle_num);
				pthread_mutex_lock(&aperture->fmm_mutex);
				vm_remove_object(aperture, vm_obj);
				pthread_mutex_unlock(&aperture->fmm_mutex);
		}
		return NULL;

}

static vm_object_t *fmm_allocate_memory_object(HsaKFDContext *ctx,
					uint32_t gpu_id, void *mem,
					uint64_t MemorySizeInBytes,
					manageable_aperture_t *aperture,
					uint64_t *mmap_offset,
					alloc_flags_t alloc_flags)
{
	struct hsa_kfd_fmm_context *fmm_ctx = ctx->fmm_context;

	/* AMDGPU_GEM_CREATE_VRAM_CONTIGUOUS is not in SETTABLE_MASK so the kernel
	 * rejects it from userspace DRM BOs. Fall back to the KFD path which has
	 * its own KFD_IOC_ALLOC_MEM_FLAGS_CONTIGUOUS_BEST_EFFORT mechanism. */
	if (hsakmt_enable_drm && is_supported_on_drm(alloc_flags) &&
	    !alloc_flags.mflags.ui32.Contiguous) {
		return fmm_allocate_memory_object_drm(fmm_ctx, gpu_id, mem,
						MemorySizeInBytes, aperture, mmap_offset, alloc_flags);
	} else {
		return fmm_allocate_memory_object_kfd(ctx, gpu_id, mem,
						MemorySizeInBytes, aperture, mmap_offset, alloc_flags);
	}
}

#ifdef DEBUG_PRINT_APERTURE
static void aperture_print(aperture_t *app)
{
	pr_info("\t Base: %p\n", app->base);
	pr_info("\t Limit: %p\n", app->limit);
}

static void manageable_aperture_print(manageable_aperture_t *app)
{
	vm_area_t *cur = app->vm_ranges;
	rbtree_node_t *n = rbtree_node_any(&app->tree, LEFT);
	vm_object_t *object;

	pr_info("\t Base: %p\n", app->base);
	pr_info("\t Limit: %p\n", app->limit);
	pr_info("\t Ranges:\n");
	while (cur) {
		pr_info("\t\t Range [%p - %p]\n", cur->start, cur->end);
		cur = cur->next;
	};
	pr_info("\t Objects:\n");
	while (n) {
		object = vm_object_entry(n, 0);
		pr_info("\t\t Object [%p - %" PRIu64 "]\n",
				object->start, object->size);
		n = hsakmt_rbtree_next(&app->tree, n);
	}
}

void hsakmt_fmm_print(HsaKFDContext *ctx, uint32_t gpu_id)
{
	struct hsa_kfd_fmm_context *fmm_ctx = ctx->fmm_context;
	int32_t gpu_mem_id = gpu_mem_find_by_gpu_id(fmm_ctx, gpu_id);

	if (gpu_mem_id >= 0) { /* Found */
		pr_info("LDS aperture:\n");
		aperture_print(&fmm_ctx->gpu_mem[gpu_mem_id].lds_aperture);
		pr_info("GPUVM aperture:\n");
		manageable_aperture_print(&fmm_ctx->gpu_mem[gpu_mem_id].gpuvm_aperture);
		pr_info("Scratch aperture:\n");
		aperture_print(&fmm_ctx->gpu_mem[gpu_mem_id].scratch_aperture);
		pr_info("Scratch backing memory:\n");
		manageable_aperture_print(&fmm_ctx->gpu_mem[gpu_mem_id].scratch_physical);
	}

	pr_info("dGPU aperture:\n");
	manageable_aperture_print(fmm_ctx->svm.dgpu_aperture);
	pr_info("dGPU alt aperture:\n");
	if (fmm_ctx->svm.dgpu_aperture == fmm_ctx->svm.dgpu_alt_aperture)
		pr_info("\t Alias of dGPU aperture\n");
	else
		manageable_aperture_print(fmm_ctx->svm.dgpu_alt_aperture);
}
#else
void hsakmt_fmm_print(HsaKFDContext *ctx, uint32_t gpu_id)
{
}
#endif

/* vm_find_object - Find a VM object in any aperture
 *
 * @addr: VM address of the object
 * @size: size of the object, 0 means "don't care",
 *        UINT64_MAX means addr can match any address within the object
 * @out_aper: Aperture where the object was found
 *
 * Returns a pointer to the object if found, NULL otherwise. If an
 * object is found, this function returns with the
 * (*out_aper)->fmm_mutex locked.
 */
static vm_object_t *vm_find_object(struct hsa_kfd_fmm_context *fmm_ctx,
				   const void *addr, uint64_t size,
				   manageable_aperture_t **out_aper)
{
	manageable_aperture_t *aper = NULL;
	bool range = (size == UINT64_MAX);
	bool userptr = false;
	vm_object_t *obj = NULL;
	uint32_t i;

	for (i = 0; i < fmm_ctx->gpu_mem_count; i++)
		if (fmm_ctx->gpu_mem[i].gpu_id != NON_VALID_GPU_ID &&
		    addr >= fmm_ctx->gpu_mem[i].gpuvm_aperture.base &&
		    addr <= fmm_ctx->gpu_mem[i].gpuvm_aperture.limit) {
			aper = &fmm_ctx->gpu_mem[i].gpuvm_aperture;
			break;
		}

	if (!aper) {
		if ((addr >= fmm_ctx->mem_handle_aperture.base) &&
			 (addr <= fmm_ctx->mem_handle_aperture.limit)){
			 aper = &fmm_ctx->mem_handle_aperture;
		}
	}

	if (!aper) {
		if (!fmm_ctx->svm.dgpu_aperture)
			goto no_svm;

		if ((addr >= fmm_ctx->svm.dgpu_aperture->base) &&
		    (addr <= fmm_ctx->svm.dgpu_aperture->limit))
			aper = fmm_ctx->svm.dgpu_aperture;
		else if ((addr >= fmm_ctx->svm.dgpu_alt_aperture->base) &&
			 (addr <= fmm_ctx->svm.dgpu_alt_aperture->limit))
			aper = fmm_ctx->svm.dgpu_alt_aperture;
		else {
			aper = fmm_ctx->svm.dgpu_aperture;
			userptr = true;
		}
	}

	pthread_mutex_lock(&aper->fmm_mutex);
	if (range) {
		/* mmap_apertures can have userptrs in them. Try to
		 * look up addresses as userptrs first to sort out any
		 * ambiguity of multiple overlapping mappings at
		 * different GPU addresses.
		 */
		if (userptr || aper->ops == &mmap_aperture_ops)
			obj = vm_find_object_by_userptr_range(aper, addr);
		if (!obj && !userptr)
			obj = vm_find_object_by_address_range(aper, addr);
	} else {
		if (userptr || aper->ops == &mmap_aperture_ops)
			obj = vm_find_object_by_userptr(aper, addr, size);
		if (!obj && !userptr) {
			long page_offset = (long)addr & (PAGE_SIZE-1);
			const void *page_addr = (const uint8_t *)addr - page_offset;

			obj = vm_find_object_by_address(aper, page_addr, 0);
			/* If we find a userptr here, it's a match on
			 * the aligned GPU address. Make sure that the
			 * page offset and size match too.
			 */
			if (obj && obj->userptr &&
			    (((long)obj->userptr & (PAGE_SIZE - 1)) != page_offset ||
			     (size && size != obj->userptr_size)))
				obj = NULL;
		}
	}

no_svm:
	if (!obj && !hsakmt_is_dgpu) {
		/* On APUs try finding it in the CPUVM aperture */
		if (aper)
			pthread_mutex_unlock(&aper->fmm_mutex);

		aper = &fmm_ctx->cpuvm_aperture;

		pthread_mutex_lock(&aper->fmm_mutex);
		if (range)
			obj = vm_find_object_by_address_range(aper, addr);
		else
			obj = vm_find_object_by_address(aper, addr, 0);
	}

	if (obj) {
		*out_aper = aper;
		return obj;
	}

	if (aper)
		pthread_mutex_unlock(&aper->fmm_mutex);
	return NULL;
}

static HSAuint8 fmm_check_user_memory(const void *addr, HSAuint64 size)
{
	volatile const HSAuint8 *ptr = addr;
	volatile const HSAuint8 *end = ptr + size;
	HSAuint8 sum = 0;

	/* Access every page in the buffer to make sure the mapping is
	 * valid. If it's not, it will die with a segfault that's easy
	 * to debug.
	 */
	for (; ptr < end; ptr = (void *)PAGE_ALIGN_UP(ptr + 1))
		sum += *ptr;

	return sum;
}

static void fmm_release_scratch(HsaKFDContext *ctx, uint32_t gpu_id)
{
	int32_t gpu_mem_id;
	uint64_t size;
	vm_object_t *obj;
	manageable_aperture_t *aperture;
	rbtree_node_t *n;
	struct hsa_kfd_fmm_context *fmm_ctx = ctx->fmm_context;

	gpu_mem_id = gpu_mem_find_by_gpu_id(fmm_ctx, gpu_id);
	if (gpu_mem_id < 0)
		return;

	aperture = &fmm_ctx->gpu_mem[gpu_mem_id].scratch_physical;

	size = VOID_PTRS_SUB(aperture->limit, aperture->base) + 1;

	if (hsakmt_is_dgpu) {
		/* unmap and remove all remaining objects */
		pthread_mutex_lock(&aperture->fmm_mutex);
		while ((n = rbtree_node_any(&aperture->tree, MID))) {
			obj = vm_object_entry(n, 0);

			void *obj_addr = obj->start;

			pthread_mutex_unlock(&aperture->fmm_mutex);

			_fmm_unmap_from_gpu_scratch(ctx, gpu_id, aperture, obj_addr);

			pthread_mutex_lock(&aperture->fmm_mutex);
		}
		pthread_mutex_unlock(&aperture->fmm_mutex);

		/* release address space */
		pthread_mutex_lock(&fmm_ctx->svm.dgpu_aperture->fmm_mutex);
		aperture_release_area(fmm_ctx->svm.dgpu_aperture,
				      fmm_ctx->gpu_mem[gpu_mem_id].scratch_physical.base,
				      size);
		pthread_mutex_unlock(&fmm_ctx->svm.dgpu_aperture->fmm_mutex);
	} else
		/* release address space */
		munmap(fmm_ctx->gpu_mem[gpu_mem_id].scratch_physical.base, size);

	/* invalidate scratch backing aperture */
	fmm_ctx->gpu_mem[gpu_mem_id].scratch_physical.base = NULL;
	fmm_ctx->gpu_mem[gpu_mem_id].scratch_physical.limit = NULL;
}

static uint32_t fmm_translate_hsa_to_ioc_flags(HsaMemFlags flags)
{
	uint32_t ioc_flags = 0;

	if (flags.ui32.AQLQueueMemory)
		ioc_flags |= (KFD_IOC_ALLOC_MEM_FLAGS_AQL_QUEUE_MEM |
			      KFD_IOC_ALLOC_MEM_FLAGS_UNCACHED);
	if (!flags.ui32.ReadOnly)
		ioc_flags |= KFD_IOC_ALLOC_MEM_FLAGS_WRITABLE;
	if (flags.ui32.ExecuteAccess)
		ioc_flags |= KFD_IOC_ALLOC_MEM_FLAGS_EXECUTABLE;
	return ioc_flags;
}

#define SCRATCH_ALIGN 0x10000
void *hsakmt_fmm_allocate_scratch(HsaKFDContext *ctx,
			uint32_t gpu_id, void *address, uint64_t MemorySizeInBytes)
{
	manageable_aperture_t *aperture_phy;
	struct kfd_ioctl_set_scratch_backing_va_args args = {0};
	int32_t gpu_mem_id;
	void *mem = NULL;
	uint64_t aligned_size = ALIGN_UP(MemorySizeInBytes, SCRATCH_ALIGN);
	struct hsa_kfd_fmm_context *fmm_ctx = ctx->fmm_context;

	/* Retrieve gpu_mem id according to gpu_id */
	gpu_mem_id = gpu_mem_find_by_gpu_id(fmm_ctx, gpu_id);
	if (gpu_mem_id < 0)
		return NULL;

	aperture_phy = &fmm_ctx->gpu_mem[gpu_mem_id].scratch_physical;
	if (aperture_phy->base || aperture_phy->limit)
		/* Scratch was already allocated for this GPU */
		return NULL;

	/* Allocate address space for scratch backing, 64KB aligned */
	if (hsakmt_is_dgpu) {
		pthread_mutex_lock(&fmm_ctx->svm.dgpu_aperture->fmm_mutex);
		mem = aperture_reserve_area(ctx,
			fmm_ctx->svm.dgpu_aperture, address,
			aligned_size, SCRATCH_ALIGN);
		pthread_mutex_unlock(&fmm_ctx->svm.dgpu_aperture->fmm_mutex);
	} else {
		if (address)
			return NULL;

		mem = hsakmt_mmap_allocate_aligned(PROT_READ | PROT_WRITE,
					    MAP_PRIVATE | MAP_ANONYMOUS,
					    aligned_size, SCRATCH_ALIGN, 0,
					    0, (void *)LONG_MAX, -1);
	}

	/* A partially initialized aperture (base NULL, limit derived from the
	 * requested size) would claim every low VA in the process, so leave the
	 * aperture untouched and let the caller see the failure instead.
	 */
	if (!mem)
		return NULL;

	/* Remember scratch backing aperture for later */
	aperture_phy->base = mem;
	aperture_phy->limit = VOID_PTR_ADD(mem, aligned_size-1);
	aperture_phy->is_cpu_accessible = true;

	/* Program SH_HIDDEN_PRIVATE_BASE */
	args.gpu_id = gpu_id;
	args.va_addr = ((uint64_t)mem) >> 16;

	if (hsakmt_ioctl(ctx->fd, AMDKFD_IOC_SET_SCRATCH_BACKING_VA, &args)) {
		fmm_release_scratch(ctx, gpu_id);
		return NULL;
	}

	return mem;
}

static void *__fmm_allocate_device(HsaKFDContext *ctx,
		uint32_t gpu_id, void *address, uint64_t MemorySizeInBytes,
		manageable_aperture_t *aperture, uint64_t *mmap_offset,
		alloc_flags_t alloc_flags, uint64_t alignment, vm_object_t **vm_obj)
{
	void *mem = NULL;
	vm_object_t *obj;

	/* Check that aperture is properly initialized/supported */
	if (!aperture_is_valid(aperture->base, aperture->limit))
		return NULL;

	/* Allocate address space */
	pthread_mutex_lock(&aperture->fmm_mutex);
	mem = aperture_reserve_area(ctx, aperture, address, MemorySizeInBytes, alignment);
	pthread_mutex_unlock(&aperture->fmm_mutex);

	if (!mem)
		return NULL;
	/*
	 * Now that we have the area reserved, allocate memory in the device
	 * itself
	 */
	obj = fmm_allocate_memory_object(ctx, gpu_id, mem,
			MemorySizeInBytes, aperture, mmap_offset, alloc_flags);
	if (!obj) {
		/*
		 * allocation of memory in device failed.
		 * Release region in aperture
		 */
		pthread_mutex_lock(&aperture->fmm_mutex);
		aperture_release_area(aperture, mem, MemorySizeInBytes);
		pthread_mutex_unlock(&aperture->fmm_mutex);

		/* Assign NULL to mem to indicate failure to calling function */
		mem = NULL;
	}
	if (vm_obj)
		*vm_obj = obj;

	return mem;
}

static void *fmm_map_to_cpu(void *mem, uint64_t size, bool host_access,
			    int fd, uint64_t mmap_offset) {
	int flag = MAP_SHARED | MAP_FIXED;
	int prot = host_access ? PROT_READ | PROT_WRITE : PROT_NONE;
	void *ret = mmap(mem, size, prot, flag, fd, mmap_offset);

	if (ret != MAP_FAILED)
		/* This madvise() call is needed to avoid additional references
		 * to mapped BOs in child processes that can prevent freeing
		 * memory in the parent process and lead to out-of-memory
		 * conditions.
		 */
		madvise(mem, size, MADV_DONTFORK);

	return ret;
}

static void *fmm_allocate_va(HsaKFDContext *ctx, uint32_t gpu_id, void *address, uint64_t size,
			manageable_aperture_t *aperture, uint64_t alignment, HsaMemFlags mflags)
{
	void *mem = NULL;
	vm_object_t *vm_obj = NULL;

	/* Check aperture is properly initialized/supported */
	if (!aperture_is_valid(aperture->base, aperture->limit))
		return NULL;

	/* Allocate address space */
	pthread_mutex_lock(&aperture->fmm_mutex);
	mem = aperture_reserve_area(ctx, aperture, address, size, alignment);

	if (mem) {
		/* Assign handle 0 to vm_obj since no memory allocated yet */
		vm_obj = aperture_allocate_object(aperture, mem, NULL_BO_HANDLE, size, mflags);
		if (!vm_obj) {
			aperture_release_area(aperture, mem, size);
			mem = NULL;
		}
		/* Set node_id to 0 for OnlyAddress */
		vm_obj->node_id = 0;
	}

	pthread_mutex_unlock(&aperture->fmm_mutex);

	return mem;
}

/* use udmabuf driver to allocate buf */
static void* udmabuf_allocation(HsaKFDContext *ctx,
                               uint32_t gpu_id, uint32_t node_id, uint64_t size,
                               manageable_aperture_t *aperture, uint64_t alignment,
                               HsaMemFlags mflags, vm_object_t** vm_obj)
{
	struct kfd_ioctl_import_dmabuf_args importArgs = {0};
	int memfd, dmabuf_fd;
	long long node_size, free_size;
	struct udmabuf_create create;
	uint64_t alignment_size;
	uint32_t numa_node_id;
	uint64_t guard_size;
	void *mem;
	int ret;
	struct hsa_kfd_fmm_context *fmm_ctx = ctx->fmm_context;

	dmabuf_fd = -1;
	memfd = -1;

	*vm_obj = NULL;

	memfd = memfd_create("thunk_memfd", MFD_ALLOW_SEALING);
	if (memfd == -1) {
		pr_debug("running kernel does not support memfd\n");
		return NULL;
	}

	if (ftruncate(memfd, size) == -1) {
		pr_debug("ftruncate fail\n");
		goto error_release_memfd;
	}
	pr_debug("PID: %jd; fd: %d; /proc/%jd/fd/%d\n",
               (intmax_t) getpid(), memfd, (intmax_t) getpid(), memfd);

	if (fcntl(memfd, F_ADD_SEALS, F_SEAL_SHRINK | F_SEAL_GROW) < 0) {
		pr_debug("fcntl fail %s\n", strerror(errno));
		goto error_release_memfd;
	}

	alignment_size = PAGE_SIZE << fmm_ctx->svm.alignment_order;
	alignment = alignment ? alignment : aperture->align;
	while (alignment < alignment_size && size >= (alignment << 1))
		alignment <<= 1;

	guard_size = (uint64_t)aperture->guard_pages * PAGE_SIZE;

	mem = hsakmt_mmap_allocate_aligned(PROT_WRITE | PROT_READ, MAP_NORESERVE | MAP_SHARED,
					  size, alignment, guard_size, aperture->base, aperture->limit, memfd);
	if (!mem)
		goto error_release_memfd;

	/* set madvise flags to HUGEPAGE if allocate more than 2MB */
	if (size >= (2 * 1024 * 1024))
		madvise(mem, size, MADV_HUGEPAGE);

	/* always bind to numa node */
	mflags.ui32.NoSubstitute = 1;
	/* Bind to NUMA node */
	/* node_id is gpu id, get closed numa id */
	numa_node_id = hsakmt_get_direct_link_cpu(ctx, node_id);
	if (bind_mem_to_numa(numa_node_id, mem, size, mflags))
		goto error_release_aperture;

	node_size = numa_node_size64(numa_node_id, &free_size);
	pr_debug("udmabuf_allocation: numa_node_id %d, node_size %lld, free_size %lld\n",
		numa_node_id, node_size, free_size);
	/* compare free size at numa_node_id with size */
	if ((uint64_t)free_size < size) {
		pr_debug("udmabuf_allocation: has no enough ram on numa_node_id %d, node_size %lld, free_size %lld\n",
			numa_node_id, node_size, free_size);
		goto error_release_aperture;
	}

	create.memfd = memfd;
	create.flags = UDMABUF_FLAGS_CLOEXEC;
	create.offset = 0;
	create.size = size;
	dmabuf_fd = ioctl(hsakmt_udmabuf_dev_fd, UDMABUF_CREATE, &create);

	if (dmabuf_fd < 0) {
		pr_debug("ioctl UDMABUF_CREATE failed\n");
		goto error_release_aperture;
	}

	importArgs.va_addr = (uint64_t)mem;
	importArgs.gpu_id = gpu_id;
	importArgs.dmabuf_fd = dmabuf_fd;

	ret = hsakmt_ioctl(ctx->fd, AMDKFD_IOC_IMPORT_DMABUF, (void *)&importArgs);
	if (ret) {
		pr_debug("ioctl AMDKFD_IOC_IMPORT_DMABUF failed\n, ret 0x%x", ret);
		goto error_release_dmabuf;
	}

	/* Allocate object */
	pthread_mutex_lock(&aperture->fmm_mutex);
	bo_handle_t handle = { .kfd = importArgs.handle };
	*vm_obj = aperture_allocate_object(aperture, mem, handle,
                                          size, mflags);
	pthread_mutex_unlock(&aperture->fmm_mutex);

	if (*vm_obj == NULL)
		goto error_release_dmabuf;

	/* after import udmabuf into kfd driver close dmabuf_fd
	 * as kfd driver holds the dmabuf
	 */
	close(dmabuf_fd);
	close(memfd);

	return mem;

error_release_dmabuf:
	close(dmabuf_fd);
error_release_aperture:
	aperture_release_area(aperture, mem, size);
error_release_memfd:
	close(memfd);

	return NULL;
}

void *hsakmt_fmm_allocate_device(HsaKFDContext *ctx,
			  uint32_t gpu_id, uint32_t node_id, void *address,
			  uint64_t MemorySizeInBytes, uint64_t alignment, HsaMemFlags mflags)
{
	manageable_aperture_t *aperture;
	int32_t gpu_mem_id;
	uint64_t size, mmap_offset;
	void *mem = NULL;
	vm_object_t *vm_obj = NULL;
	struct hsa_kfd_fmm_context *fmm_ctx = ctx->fmm_context;
	alloc_flags_t alloc_flags = { .domain = ALLOC_DOMAIN_VRAM, .mflags = mflags };

	/* Retrieve gpu_mem id according to gpu_id */
	gpu_mem_id = gpu_mem_find_by_gpu_id(fmm_ctx, gpu_id);
	if (gpu_mem_id < 0)
		return NULL;

	size = MemorySizeInBytes;

	if (hsakmt_topology_is_svm_needed(fmm_ctx->gpu_mem[gpu_mem_id].EngineId)) {
		aperture = fmm_ctx->svm.dgpu_aperture;
		if (mflags.ui32.AQLQueueMemory)
			size = MemorySizeInBytes * 2;
	} else {
		aperture = &fmm_ctx->gpu_mem[gpu_mem_id].gpuvm_aperture;
	}

	/* special case for va allocation without vram alloc */
	if (mflags.ui32.OnlyAddress)
		return fmm_allocate_va(ctx, gpu_id, address, size, aperture, alignment, mflags);

	/* special case for vram allocation without addr */
	if(mflags.ui32.NoAddress)
		aperture = &fmm_ctx->mem_handle_aperture;

	/* Allocate device memory */
	mem = NULL;
	if (hsakmt_udmabuf_dev_fd > 0 && aperture == fmm_ctx->svm.dgpu_aperture
		 && hsakmt_device_is_apu_by_node_id(ctx, node_id)
		 && aperture->ops == &mmap_aperture_ops) {

		mem  = udmabuf_allocation(ctx, gpu_id, node_id, size, aperture, alignment,
                                        mflags, &vm_obj);
		pr_debug("udmabuf_allocation mem %p\n", mem);
		if (!mem) {
			pr_err("udmabuf_allocation allocation fail size %lu\n", size);
			return NULL;
		}
	}

	/* env HSA_USE_UDMABUF not set, or not apu, or cannot use udmabuf,
	 * fall back to use device driver to allocate memory
	 */
	if (!mem) {
		mem = __fmm_allocate_device(ctx,
					   gpu_id, address, size, aperture, &mmap_offset,
					   alloc_flags, alignment, &vm_obj);

		/* if alloc vram-only not mmap to cpu vm since no va */
		if (mem && !mflags.ui32.NoAddress) {
			void *ret = fmm_map_to_cpu(mem, MemorySizeInBytes,
					   mflags.ui32.HostAccess,
					   fmm_ctx->gpu_mem[gpu_mem_id].drm_render_fd,
					   mmap_offset);

			if (ret == MAP_FAILED) {
				__fmm_release(ctx, vm_obj, aperture);
				return NULL;
			}
#ifdef SANITIZER_AMDGPU
			if (vm_obj) {
				vm_obj->mmap_flags = mflags.ui32.HostAccess ? PROT_READ | PROT_WRITE : PROT_NONE;
				vm_obj->mmap_fd = fmm_ctx->gpu_mem[gpu_mem_id].drm_render_fd;
				vm_obj->mmap_offset = mmap_offset;
			}
#endif
		}
	}

	if (mem && vm_obj) {
		pthread_mutex_lock(&aperture->fmm_mutex);
		/* Store memory allocation flags, not ioc flags */
		 vm_obj->alloc_flags.mflags = mflags;
		 hsakmt_gpuid_to_nodeid(ctx, gpu_id, &vm_obj->node_id);
		 pthread_mutex_unlock(&aperture->fmm_mutex);

	}

	return mem;
}

void *hsakmt_fmm_allocate_doorbell(HsaKFDContext *ctx,
				uint32_t gpu_id, uint64_t MemorySizeInBytes,
			    uint64_t doorbell_mmap_offset)
{
	manageable_aperture_t *aperture;
	int32_t gpu_mem_id;
	void *mem;
	vm_object_t *vm_obj = NULL;
	struct hsa_kfd_fmm_context *fmm_ctx = ctx->fmm_context;
	alloc_flags_t alloc_flags = { .domain = ALLOC_DOMAIN_DOORBELL, .mflags = {{{0}}} };

	/* Retrieve gpu_mem id according to gpu_id */
	gpu_mem_id = gpu_mem_find_by_gpu_id(fmm_ctx, gpu_id);
	if (gpu_mem_id < 0)
		return NULL;

	/* Use fine-grained aperture */
	aperture = fmm_ctx->svm.dgpu_alt_aperture;
	mem = __fmm_allocate_device(ctx, gpu_id, NULL, MemorySizeInBytes,
						aperture, NULL, alloc_flags, 0, &vm_obj);

	if (mem && vm_obj) {
		HsaMemFlags mflags;

		/* Cook up some flags for storing in the VM object */
		mflags.Value = 0;
		mflags.ui32.NonPaged = 1;
		mflags.ui32.HostAccess = 1;

		pthread_mutex_lock(&aperture->fmm_mutex);
		vm_obj->alloc_flags.mflags = mflags;
		hsakmt_gpuid_to_nodeid(ctx, gpu_id, &vm_obj->node_id);
		pthread_mutex_unlock(&aperture->fmm_mutex);
	}

	if (mem) {
		void *ret = mmap(mem, MemorySizeInBytes,
				 PROT_READ | PROT_WRITE,
				 MAP_SHARED | MAP_FIXED, ctx->fd,
				 doorbell_mmap_offset);
		if (ret == MAP_FAILED) {
			__fmm_release(ctx, vm_obj, aperture);
			return NULL;
		}
	}

	return mem;
}

static void *fmm_allocate_host_cpu(HsaKFDContext *ctx, void *address, uint64_t MemorySizeInBytes,
				HsaMemFlags mflags)
{
	void *mem = NULL;
	vm_object_t *vm_obj;
	int mmap_prot = PROT_READ;
	struct hsa_kfd_fmm_context *fmm_ctx = ctx->fmm_context;

	if (address)
		return NULL;

	if (mflags.ui32.ExecuteAccess)
		mmap_prot |= PROT_EXEC;

	if (!mflags.ui32.ReadOnly)
		mmap_prot |= PROT_WRITE;

	/* mmap will return a pointer with alignment equal to
	 * sysconf(_SC_PAGESIZE).
	 */
	mem = mmap(NULL, MemorySizeInBytes, mmap_prot,
			MAP_ANONYMOUS | MAP_PRIVATE, -1, 0);

	if (mem == MAP_FAILED)
		return NULL;

	pthread_mutex_lock(&fmm_ctx->cpuvm_aperture.fmm_mutex);
	vm_obj = aperture_allocate_object(&fmm_ctx->cpuvm_aperture, mem, NULL_BO_HANDLE,
				      MemorySizeInBytes, mflags);
	if (vm_obj)
		vm_obj->node_id = 0; /* APU systems only have one CPU node */
	pthread_mutex_unlock(&fmm_ctx->cpuvm_aperture.fmm_mutex);

	return mem;
}

/* Returns true if the calling thread has an explicit NUMA memory policy
 * (e.g. via numactl -m / set_mempolicy). Linux mempolicy is per-thread;
 * numactl sets it before exec so every thread inherits it, which covers the
 * common case. When set, ROCr should not override it with a per-agent mbind;
 * the policy governs host placement.
 */
static bool thread_has_explicit_mempolicy(void)
{
	int mode = MPOL_DEFAULT;

	/* flags=0, addr=NULL => returns the calling thread's default policy. */
	if (get_mempolicy(&mode, NULL, 0, NULL, 0) != 0)
		return false;

	mode &= ~(MPOL_F_STATIC_NODES | MPOL_F_RELATIVE_NODES);
	return mode != MPOL_DEFAULT;
}

static int bind_mem_to_numa(uint32_t numa_node_id, void *mem,
			    uint64_t SizeInBytes, HsaMemFlags mflags)
{
	int mode = MPOL_F_STATIC_NODES;
	struct bitmask *node_mask;
	int num_node;
	long r;

	pr_debug("%s mem %p flags 0x%x size 0x%lx node_id %d\n", __func__,
		mem, mflags.Value, SizeInBytes, numa_node_id);

	if (mflags.ui32.NoNUMABind || numa_available() == -1) {
		/* but need bind to a numa node */
		if (mflags.ui32.NoSubstitute)
			return -EFAULT;
		else
			return 0;
	}

	/* Honor an explicit memory policy (e.g. numactl -m) for substitutable
	 * host allocations: leave placement to that policy instead of forcing the
	 * per-agent node. Strict (NoSubstitute) allocations - e.g. the udmabuf APU
	 * path - keep their hard per-agent bind and error handling below.
	 * HSA_FORCE_MBIND=1 restores the legacy per-agent binding.
	 */
	if (!hsakmt_force_mbind && !mflags.ui32.NoSubstitute &&
	    thread_has_explicit_mempolicy())
		return 0;

	num_node = numa_max_node() + 1;

	/* Single NUMA node: bind is a no-op; don't fail NoSubstitute (udmabuf). */
	if (num_node <= 1)
		return 0;

	/* Ignore binding requests to invalid nodes IDs */
	if (numa_node_id >= (unsigned)num_node || numa_node_id == INVALID_NODEID) {
		pr_warn("numa_node_id is out range: numa_node_id %d, num_node %d\n", numa_node_id, num_node);
		if (mflags.ui32.NoSubstitute)
			return -EFAULT;
		else
			return 0;
	}

	node_mask = numa_bitmask_alloc(num_node);
	if (!node_mask)
		return -ENOMEM;

#ifdef __PPC64__
	numa_bitmask_setbit(node_mask, numa_node_id * 8);
#else
	numa_bitmask_setbit(node_mask, numa_node_id);
#endif

	mode |= mflags.ui32.NoSubstitute ? MPOL_BIND : MPOL_PREFERRED;
	r = mbind(mem, SizeInBytes, mode, node_mask->maskp, num_node + 1, 0);
	numa_bitmask_free(node_mask);

	if (r) {
		/* If applcation is running inside docker, still return
		 * ok because docker seccomp blocks mbind by default,
		 * otherwise application cannot allocate system memory.
		 */
		if (errno == EPERM) {
			pr_err_once("mbind is blocked by seccomp\n");

			return 0;
		}

		/* Ignore mbind failure if no memory available on node */
		if (!mflags.ui32.NoSubstitute)
			return 0;

		pr_warn_once("Failed to set NUMA policy for %p: %s\n", mem,
			     strerror(errno));

		return -EFAULT;
	}

	return 0;
}

static void *fmm_allocate_host_gpu(HsaKFDContext *ctx,
				   uint32_t gpu_id, uint32_t node_id, void *address,
				   uint64_t MemorySizeInBytes,
				   uint64_t alignment, HsaMemFlags mflags)
{
	manageable_aperture_t *aperture;
	vm_object_t *vm_obj = NULL;
	uint64_t mmap_offset;
	int32_t gpu_drm_fd;
	uint32_t preferred_gpu_id;
	int gpu_mem_id = 0; /* default to first_gpu_mem */
	uint64_t size;
	void *mem;
	alloc_flags_t alloc_flags = { .domain = ALLOC_DOMAIN_SYSTEM, .mflags = mflags };

	struct hsa_kfd_fmm_context *fmm_ctx = ctx->fmm_context;
	if (!fmm_ctx->first_gpu_mem)
		return NULL;

	if (gpu_id) {
		gpu_mem_id = gpu_mem_find_by_gpu_id(fmm_ctx, gpu_id);
		if (gpu_mem_id < 0)
			return NULL;
	}

	preferred_gpu_id = fmm_ctx->gpu_mem[gpu_mem_id].gpu_id;
	gpu_drm_fd = fmm_ctx->gpu_mem[gpu_mem_id].drm_render_fd;

	size = MemorySizeInBytes;

	if (mflags.ui32.CoarseGrain)
		aperture = fmm_ctx->svm.dgpu_aperture;
	else
		aperture = fmm_ctx->svm.dgpu_alt_aperture; /* always coherent */

	if (mflags.ui32.AQLQueueMemory)
		size = MemorySizeInBytes * 2;

	/* special case for va allocation without real memory alloc */
	if (mflags.ui32.OnlyAddress)
		return fmm_allocate_va(ctx, gpu_id, address, size, aperture, alignment, mflags);

	/* KFD refuses userptr on a node in recoverable-fault mode: evicting a
	 * userptr BO invalidates its PTEs instead of preempting the queues,
	 * which the mmu-notifier path cannot do for a stalled wave.
	 */
	bool use_userptr = fmm_ctx->svm.userptr_for_paged_mem &&
			   !fmm_ctx->gpu_mem[gpu_mem_id].stall_on_retry_fault;

	/* Paged memory is allocated as a userptr mapping, non-paged
	 * memory is allocated from KFD
	 */
	if (!mflags.ui32.NonPaged &&
	    (use_userptr ||
	     (fmm_ctx->svm.svm_for_paged_mem && ctx->hsakmt_is_svm_api_supported))) {
		int advice = MADV_NORMAL;

		/* set madvise flags to HUGEPAGE always for 2MB pages */
		if (MemorySizeInBytes >= (2 * 1024 * 1024))
			advice = MADV_HUGEPAGE;

		/* Allocate address space */
		pthread_mutex_lock(&aperture->fmm_mutex);
		mem = aperture_reserve_area(ctx, aperture, address, size, alignment);
		pthread_mutex_unlock(&aperture->fmm_mutex);
		if (!mem)
			return NULL;

		/* Map anonymous pages */
		if (mmap(mem, MemorySizeInBytes, PROT_READ | PROT_WRITE,
			 MAP_ANONYMOUS | MAP_SHARED | MAP_FIXED, -1, 0)
		    == MAP_FAILED)
			goto out_release_area;

		/* Bind to NUMA node */
		if (bind_mem_to_numa(node_id, mem, MemorySizeInBytes, mflags))
			goto out_release_area;

		madvise(mem, MemorySizeInBytes, advice);

		if (!use_userptr) {
			/* No BO. The pages are served by SVM, but keep the
			 * object so map, unmap and release still find the range.
			 */
			pthread_mutex_lock(&aperture->fmm_mutex);
			vm_obj = aperture_allocate_object(aperture, mem, NULL_BO_HANDLE, size, mflags);
			if (vm_obj)
				vm_obj->is_svm_paged = true;
			pthread_mutex_unlock(&aperture->fmm_mutex);

			if (vm_obj &&
			    fmm_register_mem_svm_api(ctx, mem, size, mflags)
					!= HSAKMT_STATUS_SUCCESS) {
				pthread_mutex_lock(&aperture->fmm_mutex);
				vm_remove_object(aperture, vm_obj);
				pthread_mutex_unlock(&aperture->fmm_mutex);
				vm_obj = NULL;
			}
			if (!vm_obj)
				goto out_release_area;
		} else {
			/* Create userptr BO. UKI's fmm_allocate_memory_object
			 * takes alloc_flags_t and derives the USERPTR ioc flag
			 * from ALLOC_DOMAIN_SYSTEM + userptr_for_paged_mem. */
			mmap_offset = (uint64_t)mem;
			vm_obj = fmm_allocate_memory_object(ctx, preferred_gpu_id, mem, size,
							       aperture, &mmap_offset,
							       alloc_flags);
			if (!vm_obj)
				goto out_release_area;
		}
	} else {
		mem =  __fmm_allocate_device(ctx, preferred_gpu_id, address, size, aperture,
					     &mmap_offset, alloc_flags, alignment, &vm_obj);

		if (mflags.ui32.NoAddress) {
			aperture = &fmm_ctx->mem_handle_aperture;
		}

		if (mem && mflags.ui32.HostAccess) {
			/* GTT system memory from mem_handle_aperture has no VA, so skip CPU mapping */
			if (!mflags.ui32.NoAddress) {
				void *ret = fmm_map_to_cpu(mem, MemorySizeInBytes,
							   mflags.ui32.HostAccess,
							   gpu_drm_fd, mmap_offset);

				if (ret == MAP_FAILED) {
					__fmm_release(ctx, vm_obj, aperture);
					return NULL;
				}
			}
		}
    }

#ifdef SANITIZER_AMDGPU
		if (mem && vm_obj) {
			vm_obj->mmap_flags = mflags.ui32.HostAccess ? PROT_READ | PROT_WRITE : PROT_NONE;
			vm_obj->mmap_fd = gpu_drm_fd;
			vm_obj->mmap_offset = mmap_offset;
		}
#endif

	if (mem && vm_obj) {
		/* Store memory allocation flags, not ioc flags */
		pthread_mutex_lock(&aperture->fmm_mutex);
		vm_obj->alloc_flags.mflags = mflags;
		vm_obj->node_id = node_id;
		pthread_mutex_unlock(&aperture->fmm_mutex);
	}

	return mem;

out_release_area:
	/* Release address space */
	pthread_mutex_lock(&aperture->fmm_mutex);
	if (mem) {
		aperture_release_area(aperture, mem, size);
	}
	pthread_mutex_unlock(&aperture->fmm_mutex);

	return NULL;
}

void *hsakmt_fmm_allocate_host(HsaKFDContext *ctx,
			uint32_t gpu_id, uint32_t node_id, void *address,
			uint64_t MemorySizeInBytes, uint64_t alignment, HsaMemFlags mflags)
{
	if (hsakmt_is_dgpu)
		return fmm_allocate_host_gpu(ctx, gpu_id, node_id, address, MemorySizeInBytes, alignment, mflags);

	if (alignment) {//Alignment not supported on non-dgpu
		pr_err("Non-default alignment not supported on non-dgpu\n");
		return NULL;
	}

	return fmm_allocate_host_cpu(ctx, address, MemorySizeInBytes, mflags);
}

/* Caller holds aperture->fmm_mutex. */
static int __fmm_release_locked(HsaKFDContext *ctx,
			vm_object_t *object, manageable_aperture_t *aperture)
{
	struct kfd_ioctl_free_memory_of_gpu_args args = {0};
	int ret = 0;
	uint32_t i;

	if (!object)
		return -EINVAL;

	if (object->userptr) {
		object->registration_count--;
		if (object->registration_count > 0)
			return 0;
	}

	/* If memory is user memory and it's still GPU mapped, munmap
	 * would cause an eviction. If the restore happens quickly
	 * enough, restore would also fail with an error message. So
	 * free the BO before unmapping the pages.
	 */
	for (i = 0; i < object->handle_num; i++) {
		if (hsakmt_enable_drm && is_supported_on_drm(object->alloc_flags)) {
			amdgpu_bo_handle handle = object->handles[i].drm;
			int tmp_ret;
			if (handle) {
				tmp_ret = amdgpu_bo_free(handle);
				if (!ret)
					ret = tmp_ret;
			}
		} else {
			args.handle = object->handles[i].kfd;
			if (args.handle == 0)
				continue;
			if (hsakmt_ioctl(ctx->fd, AMDKFD_IOC_FREE_MEMORY_OF_GPU, &args))
				if (!ret)
					ret = -errno;
		}
	}

	if (ret)
		return ret;

	if (object->is_svm_paged) {
		/* Paged host memory backed by SVM is registered through
		 * fmm_register_mem_svm_api() when it is allocated, which takes
		 * a reference on the tracking range. Nothing deregisters it -
		 * the object is released, not deregistered - so drop that
		 * reference here, or the range outlives the VA and a later
		 * registration that reuses it inherits the stale entry.
		 */
		if (ctx->fmm_context->svm.svm_host_unregister) {
			struct hsa_kfd_fmm_context *fmm_ctx = ctx->fmm_context;
			struct svm_revoke_range *rr = NULL;
			uint64_t gpu_mask;
			bool gpu_all;
			int nr, j;

			pthread_mutex_lock(&fmm_ctx->svm_api_mutex);
			nr = svm_api_range_put_locked(fmm_ctx, object->start, &rr,
						      &gpu_mask, &gpu_all);
			for (j = 0; j < nr; j++)
				fmm_unregister_mem_svm_api(ctx, rr[j].addr, rr[j].size,
							   gpu_mask, gpu_all);
			pthread_mutex_unlock(&fmm_ctx->svm_api_mutex);
			free(rr);
		}
	}

	/* UKI: credit back DRM-BO VRAM bytes charged at alloc time (see
	 * fmm_allocate_memory_object_drm) so MEMORY_AVAIL recovers on free. */
	if (object->drm_vram_counted) {
		fmm_drm_vram_account(ctx->fmm_context, object->drm_vram_gpu_id,
				     -(int64_t)object->size);
		object->drm_vram_counted = false;
	}

	if (object->cross_dev_bos) {
		for (i = 0; i < object->cross_dev_bos_count; i++) {
			if (object->cross_dev_bos[i]) {
				amdgpu_bo_free(object->cross_dev_bos[i]);
				object->cross_dev_bos[i] = NULL;
			}
		}
		free(object->cross_dev_bos);
		object->cross_dev_bos = NULL;
	}

	aperture_release_area(aperture, object->start, object->size);
	vm_remove_object(aperture, object);

	return 0;
}

static int __fmm_release(HsaKFDContext *ctx,
			vm_object_t *object, manageable_aperture_t *aperture)
{
	int ret;

	pthread_mutex_lock(&aperture->fmm_mutex);
	ret = __fmm_release_locked(ctx, object, aperture);
	pthread_mutex_unlock(&aperture->fmm_mutex);
	return ret;
}

HSAKMT_STATUS hsakmt_fmm_release(HsaKFDContext *ctx, void *address)
{
	manageable_aperture_t *aperture = NULL;
	vm_object_t *object = NULL;
	gpu_mem_t *gpu_mem_ptr = NULL;
	struct hsa_kfd_fmm_context *fmm_ctx = ctx->fmm_context;

	/* Special handling for scratch memory */
	gpu_mem_ptr = fmm_is_scratch_aperture(fmm_ctx, address);
	if (gpu_mem_ptr) {
		fmm_release_scratch(ctx, gpu_mem_ptr->gpu_id);
		return HSAKMT_STATUS_SUCCESS;
	}

	object = vm_find_object(fmm_ctx, address, 0, &aperture);

	if (!object)
		return ctx->hsakmt_is_svm_api_supported ?
			HSAKMT_STATUS_SUCCESS :
			HSAKMT_STATUS_MEMORY_NOT_REGISTERED;

	if (aperture == &fmm_ctx->cpuvm_aperture) {
		/* APU system memory */
		uint64_t size = 0;

		size = object->size;
		vm_remove_object(&fmm_ctx->cpuvm_aperture, object);
		pthread_mutex_unlock(&aperture->fmm_mutex);
		munmap(address, size);
	} else {
		pthread_mutex_unlock(&aperture->fmm_mutex);

		if (__fmm_release(ctx, object, aperture))
			return HSAKMT_STATUS_ERROR;
	}

	return HSAKMT_STATUS_SUCCESS;
}

static int fmm_set_memory_policy(HsaKFDContext *ctx,
				 uint32_t gpu_id, int default_policy, int alt_policy,
				 uintptr_t alt_base, uint64_t alt_size,
				 uint32_t misc_process_flags)
{
	struct kfd_ioctl_set_memory_policy_args args = {0};

	args.gpu_id = gpu_id;
	args.default_policy = default_policy;
	args.alternate_policy = alt_policy;
	args.alternate_aperture_base = alt_base;
	args.alternate_aperture_size = alt_size;
	args.misc_process_flag = misc_process_flags;

	return hsakmt_ioctl(ctx->fd, AMDKFD_IOC_SET_MEMORY_POLICY, &args);
}

static uint32_t get_vm_alignment(uint32_t device_id)
{
	int page_size = 0;

	if (device_id >= 0x6920 && device_id <= 0x6939) /* Tonga */
		page_size = TONGA_PAGE_SIZE;
	else if (device_id >= 0x9870 && device_id <= 0x9877) /* Carrizo */
		page_size = TONGA_PAGE_SIZE;

	return MAX(PAGE_SIZE, page_size);
}

static HSAKMT_STATUS get_drm_device_info(int drm_fd,
								struct drm_amdgpu_info_device *info) {
	struct drm_amdgpu_info args = {0};
	int ret;

	assert(info != NULL);

	args.query = AMDGPU_INFO_DEV_INFO;
	args.return_pointer = (uintptr_t)info;
	args.return_size    = sizeof(*info);

	ret = hsakmt_ioctl(drm_fd, DRM_IOCTL_AMDGPU_INFO, &args);
	if (ret) {
			pr_err("Failed to get device info: %s\n", strerror(errno));
			return HSAKMT_STATUS_ERROR;
	}

	return HSAKMT_STATUS_SUCCESS;
}

static HSAKMT_STATUS get_drm_process_apertures(HsaKFDContext *ctx,
												device_apertures_t *apertures) {
	HSAKMT_STATUS ret;
	struct drm_amdgpu_info_device info;
	uint32_t dev_cnt = 0;
	uint32_t i;

	assert(apertures != NULL);

	for (i = 0; i < apertures->num_devices_; i++) {
		HsaNodeProperties props;

		ret = hsakmt_topology_get_node_props(ctx, i, &props);
		if (ret != HSAKMT_STATUS_SUCCESS) {
			return ret;
		}

		/* Skip non-GPU nodes */
		if (!props.KFDGpuID) {
			continue;
		}

		int fd = hsakmt_open_drm_render_device(ctx, props.DrmRenderMinor);
		if (fd <= 0) {
			return HSAKMT_STATUS_ERROR;
		}

		(void)memset(&info, 0, sizeof(info));
		ret = get_drm_device_info(fd, &info);
		if (ret != HSAKMT_STATUS_SUCCESS) {
			return ret;
		}

		apertures->device_aperture_info[dev_cnt].lds_base = info.lds_base;
		apertures->device_aperture_info[dev_cnt].lds_limit = info.lds_limit;
		apertures->device_aperture_info[dev_cnt].scratch_base =
															info.scratch_base;
		apertures->device_aperture_info[dev_cnt].scratch_limit =
														   info.scratch_limit;
		apertures->device_aperture_info[dev_cnt].gpuvm_base = info.virtual_address_offset;
		// Below, the "- 1" is to match KFD representation of the value.
		apertures->device_aperture_info[dev_cnt].gpuvm_limit = info.virtual_address_max - 1;

		apertures->device_aperture_info[dev_cnt].gpu_id = props.KFDGpuID;
		++dev_cnt;
	}
	apertures->num_devices_ = dev_cnt;

	return HSAKMT_STATUS_SUCCESS;

}

static HSAKMT_STATUS get_kfd_process_apertures(HsaKFDContext *ctx,
												device_apertures_t *apertures) {
	HSAKMT_STATUS ret = HSAKMT_STATUS_SUCCESS;
	struct kfd_ioctl_get_process_apertures_new_args args_new = {0};
	struct kfd_ioctl_get_process_apertures_args args_old;
	struct kfd_process_device_apertures *kfd_process_apertures;

	assert(apertures != NULL);

	kfd_process_apertures = calloc(apertures->num_devices_,
						sizeof(struct kfd_process_device_apertures));
	if (!kfd_process_apertures) {
		ret = HSAKMT_STATUS_NO_MEMORY;
		goto kfd_alloc_failed;
	}

	args_new.kfd_process_device_apertures_ptr = (uintptr_t)kfd_process_apertures;
	args_new.num_of_nodes = apertures->num_devices_;
	if (!hsakmt_ioctl(ctx->fd, AMDKFD_IOC_GET_PROCESS_APERTURES_NEW,
		      (void *)&args_new)) {
		apertures->num_devices_ = args_new.num_of_nodes;
	} else {
		/* New IOCTL failed, try the old one in case we're running on
		* a really old kernel */
		memset(&args_old, 0, sizeof(args_old));

		if (hsakmt_ioctl(ctx->fd, AMDKFD_IOC_GET_PROCESS_APERTURES,
														(void *)&args_old)) {
			pr_err("Failed to get process apertures from kfd ioctl: %s\n",
															strerror(errno));
			ret = HSAKMT_STATUS_ERROR;
			goto kfd_ioctl_fail;
		}
		if (args_old.num_of_nodes < apertures->num_devices_) {
			apertures->num_devices_ = args_old.num_of_nodes;
		}
	}

	// Copy to generic structure
	for (uint32_t i = 0; i < apertures->num_devices_; i++) {
		apertures->device_aperture_info[i].lds_base =
									kfd_process_apertures[i].lds_base;
		apertures->device_aperture_info[i].lds_limit =
									kfd_process_apertures[i].lds_limit;
		apertures->device_aperture_info[i].scratch_base =
								kfd_process_apertures[i].scratch_base;
		apertures->device_aperture_info[i].scratch_limit =
								kfd_process_apertures[i].scratch_limit;
		apertures->device_aperture_info[i].gpuvm_base =
								kfd_process_apertures[i].gpuvm_base;
		apertures->device_aperture_info[i].gpuvm_limit =
								kfd_process_apertures[i].gpuvm_limit;
		apertures->device_aperture_info[i].gpu_id =
									kfd_process_apertures[i].gpu_id;
	}
kfd_alloc_failed:
kfd_ioctl_fail:
	free(kfd_process_apertures);
	return ret;
}

// Caller must free apertures->device_aperture_info
static HSAKMT_STATUS get_process_apertures(HsaKFDContext *ctx,
											device_apertures_t *apertures) {
	HSAKMT_STATUS ret = HSAKMT_STATUS_SUCCESS;

	assert(apertures != NULL);

	apertures->num_devices_ = hsakmt_get_num_sysfs_nodes(ctx);
	apertures->device_aperture_info = NULL;

	if (apertures->num_devices_ == 0) {
		pr_err("No devices found in sysfs\n");
		return HSAKMT_STATUS_SUCCESS;
	}
	apertures->device_aperture_info = calloc(apertures->num_devices_,
													sizeof(aperture_info_t));
	if (!apertures->device_aperture_info) {
		pr_err("Failed to allocate memory for device apertures\n");
		return HSAKMT_STATUS_NO_MEMORY;
	}

	if (hsakmt_enable_drm) {
		bool drm_valid = false;

		ret = get_drm_process_apertures(ctx, apertures);
		if (ret == HSAKMT_STATUS_SUCCESS) {
			/* Check if DRM provided valid GPU VM apertures.
			 * gpuvm_limit = virtual_address_max - 1, so if virtual_address_max was 0
			 * then gpuvm_limit = UINT64_MAX, which is invalid. Check gpuvm_base
			 * AND that gpuvm_limit is not the underflowed sentinel value. */
			for (uint32_t i = 0; i < apertures->num_devices_; i++) {
				uint64_t base = apertures->device_aperture_info[i].gpuvm_base;
				uint64_t limit = apertures->device_aperture_info[i].gpuvm_limit;
				if (base > 0 && limit > base) {
					drm_valid = true;
					break;
				}
			}
		}

		if (!drm_valid) {
			/* DRM apertures unavailable or invalid (e.g. gfx9 returns zeros).
			 * Fall back to KFD aperture query which works on all hardware. */
			pr_info("DRM apertures not available, falling back to KFD\n");
			ret = get_kfd_process_apertures(ctx, apertures);
			if (ret != HSAKMT_STATUS_SUCCESS)
				pr_err("Failed to get kfd process apertures: %d\n", ret);
		}
	} else {
		ret = get_kfd_process_apertures(ctx, apertures);
		if (ret != HSAKMT_STATUS_SUCCESS) {
			pr_err("Failed to get kfd process apertures: %d\n", ret);
		} else {
			return HSAKMT_STATUS_SUCCESS;
		}
	}

	return ret;
}

/* The VMs from DRM render nodes are used by KFD for the lifetime of
 * the process. Therefore we have to keep using the same FDs for the
 * lifetime of the process, even when we close and reopen KFD. There
 * are up to 128 render nodes that we cache in this array.
 */
#define DRM_FIRST_RENDER_NODE 128
#define DRM_LAST_RENDER_NODE 255
#define DRM_RENDER_NODE_MAX_COUNT (DRM_LAST_RENDER_NODE + 1 - DRM_FIRST_RENDER_NODE)
static int drm_render_fds[DRM_RENDER_NODE_MAX_COUNT];

/* timeline syncobj and current value for point in timeline, used for page table update synchronization */
typedef struct {
       uint32_t handle;
       _Atomic uint64_t point;
} syncobj_point_t;

syncobj_point_t drm_ptu_syncobj[DRM_RENDER_NODE_MAX_COUNT];


/* Return next point value to use for page table update operations. */
static uint64_t get_next_ptu_sync_point(syncobj_point_t *ptu_syncobj) {
       return atomic_fetch_add(&ptu_syncobj->point, 1) + 1;
}

/*
 * Wait for page table updates to complete.
 * Use this function after update page tables with unified (DRM) interface.
 * This maintains KFD behaviour (where KFD waits for page tables to complete).
 */
static HSAKMT_STATUS sync_ptu_updates(struct hsa_kfd_fmm_context *fmm_ctx, uint32_t *device_ids, uint32_t device_ids_count) {
		HSAKMT_STATUS ret = HSAKMT_STATUS_SUCCESS;
		/* On error, we report error and try to continue with remaining GPUs */
		for (uint32_t i = 0; i < device_ids_count; i++) {
				int32_t drm_index = fmm_get_drm_index(fmm_ctx, device_ids[i]);
				if (drm_index >= 0) {
						amdgpu_device_handle amdgpu_device = fmm_ctx->amdgpu_handle[drm_index];
						syncobj_point_t *ptu_syncobj = &(drm_ptu_syncobj[drm_index]);
						if (amdgpu_device) {
								uint64_t point = ptu_syncobj->point;
								if (amdgpu_cs_syncobj_timeline_wait(amdgpu_device, &(ptu_syncobj->handle),
																		&point, 1, INT64_MAX,
																		DRM_SYNCOBJ_WAIT_FLAGS_WAIT_ALL |
																		DRM_SYNCOBJ_WAIT_FLAGS_WAIT_FOR_SUBMIT,
																		NULL) != 0) {
										pr_err("Failed to wait for PTU to complete for gpu_id: %u!\n", device_ids[i]);
										ret = HSAKMT_STATUS_ERROR;
								}
						} else {
								pr_err("Failed to get device handle for gpu_id: %u!\n", device_ids[i]);
								ret = HSAKMT_STATUS_ERROR;
						}
				} else {
						pr_err("Invalid gpu id: %u\n", device_ids[i]);
						ret = HSAKMT_STATUS_ERROR;
				}
		}

		return ret;
}
int hsakmt_open_drm_render_device(HsaKFDContext *ctx, int minor) {
	char path[128];
	int index, fd, dev_init_ret;
	uint32_t major_drm, minor_drm;
	struct amdgpu_device **device_handle;
	struct hsa_kfd_fmm_context *fmm_ctx = ctx->fmm_context;

	if (minor < DRM_FIRST_RENDER_NODE || minor > DRM_LAST_RENDER_NODE) {
		pr_err("DRM render minor %d out of range [%d, %d]\n", minor,
		       DRM_FIRST_RENDER_NODE, DRM_LAST_RENDER_NODE);
		return -EINVAL;
	}
	index = minor - DRM_FIRST_RENDER_NODE;

	/* If the render node was already opened, keep using the same FD */
	if (fmm_ctx->drm_render_fds[index])
		return fmm_ctx->drm_render_fds[index];

	fd = hsakmt_drm_open_render(minor);
	if (fd < 0) {
		if (errno != ENOENT && errno != EPERM) {
			pr_err("Failed to open render node %d: %s\n", minor, strerror(errno));
			if (errno == EACCES)
				pr_info("Check user is in \"video\" group\n");
		}
		return -errno;
	}
	fmm_ctx->drm_render_fds[index] = fd;

	device_handle = &fmm_ctx->amdgpu_handle[index];
	/* -Primary context: amdgpu_device_initialize()
	 *    Enables device deduplication for some resources sharing.
	 * -Secondary context: amdgpu_device_initialize2(fd, false, ...)
	 *    Disables device deduplication.
	 *    The goal is to get a different drm_file for each application
	 *    inside the guest so we get inter-application implicit synchronisation
	 *    handled for us by the kernel.
	 *    This also makes the application completely separate (e.g.: each one gets
	 *    its own VM space).
	*/
	if (ctx->hsakmt_is_primary_ctx) {
		dev_init_ret = hsakmt_amdgpu_device_initialize(fd, &major_drm, &minor_drm, device_handle);
	} else if (hsakmt_fn_amdgpu_device_initialize2) {
		dev_init_ret = hsakmt_fn_amdgpu_device_initialize2(fd, false, &major_drm, &minor_drm,
						    (HsaAMDGPUDeviceHandle *)device_handle);
	} else {
		pr_err("Secondary context amdgpu device init failed: libdrm version < 2.4.121\n");
		dev_init_ret = -1;
		*device_handle = 0;
	}

	if (!dev_init_ret) {
		/* if amdgpu_device_get_fd available query render fd that libdrm uses,
		 * then close drm_render_fds above, replace it by fd libdrm uses.
		 */
		int libdrm_fd = hsakmt_amdgpu_device_get_fd(*device_handle);
		if (libdrm_fd > 0) {
			close(fmm_ctx->drm_render_fds[index]);
			fmm_ctx->drm_render_fds[index] = libdrm_fd;
			fd = libdrm_fd;
		} else {
			pr_err("amdgpu_device_get_fd failed: %d\n", libdrm_fd);
			hsakmt_amdgpu_device_deinitialize(*device_handle);
			*device_handle = 0;
		}

		if (*device_handle) {
				int ret = amdgpu_cs_create_syncobj(*device_handle, &drm_ptu_syncobj[index].handle);
				if (ret != 0) {
						pr_err("Failed to create syncobj!\n");
						return -errno;
				}
		}
	}

	return fd;
}

static HSAKMT_STATUS acquire_vm(HsaKFDContext *ctx, uint32_t gpu_id, int fd)
{
	struct kfd_ioctl_acquire_vm_args args;

	args.gpu_id = gpu_id;
	args.drm_fd = fd;
	pr_info("acquiring VM for %x using %d\n", gpu_id, fd);
	if (hsakmt_ioctl(ctx->fd, AMDKFD_IOC_ACQUIRE_VM, (void *)&args)) {
		pr_err("AMDKFD_IOC_ACQUIRE_VM failed\n");
		return HSAKMT_STATUS_ERROR;
	}

	return HSAKMT_STATUS_SUCCESS;
}

static HSAKMT_STATUS init_mmap_apertures(svm_t *svm,
					 HSAuint64 base, HSAuint64 limit,
					 HSAuint32 align, HSAuint32 guard_pages)
{
	void *addr;

	if (align > (HSAuint32)PAGE_SIZE) {
		/* This should never happen. Alignment constraints
		 * only apply to old GPUs that don't support 48-bit
		 * virtual addresses.
		 */
		pr_info("Falling back to reserved SVM apertures due to alignment constraints.\n");
		return HSAKMT_STATUS_ERROR;
	}

	/* Set up one SVM aperture */
	svm->apertures[SVM_DEFAULT].base  = (void *)base;
	svm->apertures[SVM_DEFAULT].limit = (void *)limit;
	svm->apertures[SVM_DEFAULT].align = align;
	svm->apertures[SVM_DEFAULT].guard_pages = guard_pages;
	svm->apertures[SVM_DEFAULT].is_cpu_accessible = true;
	svm->apertures[SVM_DEFAULT].ops = &mmap_aperture_ops;

	svm->apertures[SVM_COHERENT].base = svm->apertures[SVM_COHERENT].limit =
		NULL;

	/* Try to allocate one page. If it fails, we'll fall back to
	 * managing our own reserved address range.
	 */
	addr = aperture_allocate_area(&svm->apertures[SVM_DEFAULT], NULL, PAGE_SIZE);
	if (addr) {
		aperture_release_area(&svm->apertures[SVM_DEFAULT], addr,
				      PAGE_SIZE);

		svm->dgpu_aperture = svm->dgpu_alt_aperture =
			&svm->apertures[SVM_DEFAULT];
		pr_info("Initialized unreserved SVM apertures: %p - %p\n",
			svm->apertures[SVM_DEFAULT].base,
			svm->apertures[SVM_DEFAULT].limit);
	} else {
		pr_info("Failed to allocate unreserved SVM address space.\n");
		pr_info("Falling back to reserved SVM apertures.\n");
	}

	return addr ? HSAKMT_STATUS_SUCCESS : HSAKMT_STATUS_ERROR;
}

static void *reserve_address(void *addr, unsigned long long int len)
{
	void *ret_addr;

	if (len <= 0)
		return NULL;

	ret_addr = mmap(addr, len, PROT_NONE,
				 MAP_ANONYMOUS | MAP_NORESERVE | MAP_PRIVATE, -1, 0);
	if (ret_addr == MAP_FAILED)
		return NULL;

	return ret_addr;
}

/* Managed SVM aperture limits: only reserve up to 40 bits (1TB, what
 * GFX8 supports). Need to find at least 4GB of usable address space.
 */
#define SVM_RESERVATION_LIMIT ((1ULL << 40) - 1)
#define SVM_MIN_VM_SIZE (4ULL << 30)

/*
 * Support up to 57bit VA, 56bit user space and 48bit VA, 47bit user space
 */
#define CANONICAL_ADDRESS_LIMIT	((1ULL << 56) - 1)
#define IS_CANONICAL_ADDR(a)	((a) <= CANONICAL_ADDRESS_LIMIT)

static HSAKMT_STATUS init_svm_apertures(struct hsa_kfd_fmm_context *fmm_ctx,
					HSAuint64 base, HSAuint64 limit,
					HSAuint32 align, HSAuint32 guard_pages)
{
	const HSAuint64 ADDR_INC = GPU_HUGE_PAGE_SIZE;
	HSAuint64 len, map_size, alt_base, alt_size;
	bool found = false;
	void *addr, *ret_addr = NULL;
	svm_t *svm = &fmm_ctx->svm;

	/* If we already have an SVM aperture initialized (from a
	 * parent process), keep using it
	 */
	if (fmm_ctx->dgpu_shared_aperture_limit)
		return HSAKMT_STATUS_SUCCESS;

	/* Align base and limit to huge page size */
	base = ALIGN_UP(base, GPU_HUGE_PAGE_SIZE);
	limit = ((limit + 1) & ~(HSAuint64)(GPU_HUGE_PAGE_SIZE - 1)) - 1;

	/* If the limit is greater or equal 47-bits of address space,
	 * it means we have GFXv9 or later GPUs only. We don't need
	 * apertures to determine the MTYPE and the virtual address
	 * space of the GPUs covers the full CPU address range (on
	 * x86_64) or at least mmap is unlikely to run out of
	 * addresses the GPUs can handle.
	 */
	if (limit >= (1ULL << 47) - 1 && !svm->reserve_svm) {
		HSAKMT_STATUS status = init_mmap_apertures(svm, base, limit, align,
							   guard_pages);

		if (status == HSAKMT_STATUS_SUCCESS)
			return status;
		/* fall through: fall back to reserved address space */
	}

	if (limit > SVM_RESERVATION_LIMIT)
		limit = SVM_RESERVATION_LIMIT;
	if (base >= limit) {
		pr_err("No SVM range compatible with all GPU and software constraints\n");
		return HSAKMT_STATUS_ERROR;
	}

	/* Try to reserve address space for SVM.
	 *
	 * Inner loop: try start addresses in huge-page increments up
	 * to half the VM size we're trying to reserve
	 *
	 * Outer loop: reduce size of the allocation by factor 2 at a
	 * time and print a warning for every reduction
	 */
	for (len = limit - base + 1; !found && len >= SVM_MIN_VM_SIZE;
	     len = (len + 1) >> 1) {
		for (addr = (void *)base; (HSAuint64)addr + ((len + 1) >> 1) - 1 <= limit;
		     addr = (void *)((HSAuint64)addr + ADDR_INC)) {
			HSAuint64 top = MIN((HSAuint64)addr + len, limit+1);

			map_size = (top - (HSAuint64)addr) &
				~(HSAuint64)(PAGE_SIZE - 1);
			if (map_size < SVM_MIN_VM_SIZE)
				break;

			ret_addr = reserve_address(addr, map_size);
			if (!ret_addr)
				break;
			if ((HSAuint64)ret_addr + ((len + 1) >> 1) - 1 <= limit)
				/* At least half the returned address
				 * space is GPU addressable, we'll
				 * take it
				 */
				break;
			munmap(ret_addr, map_size);
			ret_addr = NULL;
		}
		if (!ret_addr) {
			pr_warn("Failed to reserve %uGB for SVM ...\n",
				(unsigned int)(len >> 30));
			continue;
		}
		if ((HSAuint64)ret_addr + SVM_MIN_VM_SIZE - 1 > limit) {
			/* addressable size is less than the minimum */
			pr_warn("Got %uGB for SVM at %p with only %dGB usable ...\n",
				(unsigned int)(map_size >> 30), ret_addr,
				(int)((limit - (HSAint64)ret_addr) >> 30));
			munmap(ret_addr, map_size);
			ret_addr = NULL;
			continue;
		} else {
			found = true;
			break;
		}
	}

	if (!found) {
		pr_err("Failed to reserve SVM address range. Giving up.\n");
		return HSAKMT_STATUS_ERROR;
	}

	base = (HSAuint64)ret_addr;
	if (base + map_size - 1 > limit)
		/* trim the tail that's not GPU-addressable */
		munmap((void *)(limit + 1), base + map_size - 1 - limit);
	else
		limit = base + map_size - 1;

	/* init two apertures for non-coherent and coherent memory */
	svm->apertures[SVM_DEFAULT].base = fmm_ctx->dgpu_shared_aperture_base = ret_addr;
	svm->apertures[SVM_DEFAULT].limit = fmm_ctx->dgpu_shared_aperture_limit = (void *)limit;
	svm->apertures[SVM_DEFAULT].align = align;
	svm->apertures[SVM_DEFAULT].guard_pages = guard_pages;
	svm->apertures[SVM_DEFAULT].is_cpu_accessible = true;
	svm->apertures[SVM_DEFAULT].ops = &reserved_aperture_ops;

	/* Use the first 1/4 of the dGPU aperture as
	 * alternate aperture for coherent access.
	 * Base and size must be 64KB aligned.
	 */
	alt_base = (HSAuint64)svm->apertures[SVM_DEFAULT].base;
	alt_size = (VOID_PTRS_SUB(svm->apertures[SVM_DEFAULT].limit,
				  svm->apertures[SVM_DEFAULT].base) + 1) >> 2;
	alt_base = (alt_base + 0xffff) & ~0xffffULL;
	alt_size = (alt_size + 0xffff) & ~0xffffULL;
	svm->apertures[SVM_COHERENT].base = (void *)alt_base;
	svm->apertures[SVM_COHERENT].limit = (void *)(alt_base + alt_size - 1);
	svm->apertures[SVM_COHERENT].align = align;
	svm->apertures[SVM_COHERENT].guard_pages = guard_pages;
	svm->apertures[SVM_COHERENT].is_cpu_accessible = true;
	svm->apertures[SVM_COHERENT].ops = &reserved_aperture_ops;

	svm->apertures[SVM_DEFAULT].base = VOID_PTR_ADD(svm->apertures[SVM_COHERENT].limit, 1);

	pr_info("SVM alt (coherent): %12p - %12p\n",
		svm->apertures[SVM_COHERENT].base, svm->apertures[SVM_COHERENT].limit);
	pr_info("SVM (non-coherent): %12p - %12p\n",
		svm->apertures[SVM_DEFAULT].base, svm->apertures[SVM_DEFAULT].limit);

	svm->dgpu_aperture = &svm->apertures[SVM_DEFAULT];
	svm->dgpu_alt_aperture = &svm->apertures[SVM_COHERENT];

	return HSAKMT_STATUS_SUCCESS;
}

static void fmm_init_rbtree(struct hsa_kfd_fmm_context *fmm_ctx)
{
	int i = fmm_ctx->gpu_mem_count;

	rbtree_init(&fmm_ctx->mem_handle_aperture.tree);
	rbtree_init(&fmm_ctx->mem_handle_aperture.user_tree);
	rbtree_init(&fmm_ctx->cpuvm_aperture.tree);
	rbtree_init(&fmm_ctx->cpuvm_aperture.user_tree);
	rbtree_init(&fmm_ctx->svm.apertures[SVM_DEFAULT].tree);
	rbtree_init(&fmm_ctx->svm.apertures[SVM_DEFAULT].user_tree);
	rbtree_init(&fmm_ctx->svm.apertures[SVM_COHERENT].tree);
	rbtree_init(&fmm_ctx->svm.apertures[SVM_COHERENT].user_tree);

	while (i--) {
		rbtree_init(&fmm_ctx->gpu_mem[i].scratch_physical.tree);
		rbtree_init(&fmm_ctx->gpu_mem[i].scratch_physical.user_tree);
		rbtree_init(&fmm_ctx->gpu_mem[i].gpuvm_aperture.tree);
		rbtree_init(&fmm_ctx->gpu_mem[i].gpuvm_aperture.user_tree);
	}
}

static void *map_mmio(HsaKFDContext *ctx,
				uint32_t node_id, uint32_t gpu_id, int mmap_fd)
{
	void *mem;
	struct hsa_kfd_fmm_context *fmm_ctx = ctx->fmm_context;
	manageable_aperture_t *aperture = fmm_ctx->svm.dgpu_alt_aperture;
	vm_object_t *vm_obj = NULL;
	HsaMemFlags mflags;
	void *ret;
	uint64_t mmap_offset;
	alloc_flags_t alloc_flags = { .domain = ALLOC_DOMAIN_MMIO, .mflags = {{{0}}} };

	/* DRM user-queue mode: the MMIO_REMAP page is a kernel-internal global BO
	 * (kernel commit "Drop MMIO_REMAP domain bit and keep it Internal"). It is
	 * no longer allocatable via a GEM domain; instead open the kernel's global
	 * MMIO_REMAP BO with AMDGPU_GEM_OP_OPEN_GLOBAL and mmap it for HDP flush
	 * register access. This uses the DRM render node only (no KFD). */
	if (hsakmt_enable_drm) {
		amdgpu_device_handle dev;
		struct drm_amdgpu_gem_op gem_op = {0};
		union drm_amdgpu_gem_mmap mmap_arg = {0};
		int drm_fd;
		void *cpu;

		dev = fmm_get_amdgpu_device_handle(fmm_ctx, gpu_id);
		if (!dev) {
			pr_err("map_mmio(drm): no amdgpu device handle for gpu_id 0x%x\n", gpu_id);
			return NULL;
		}
		drm_fd = hsakmt_amdgpu_device_get_fd(dev);
		if (drm_fd < 0) {
			pr_err("map_mmio(drm): amdgpu_device_get_fd failed: %d\n", drm_fd);
			return NULL;
		}

		/* Open the kernel's global MMIO_REMAP BO -> per-file GEM handle. */
		gem_op.handle = AMDGPU_GEM_GLOBAL_MMIO_REMAP;
		gem_op.op = AMDGPU_GEM_OP_OPEN_GLOBAL;
		gem_op.value = 0;
		if (hsakmt_ioctl(drm_fd, DRM_IOCTL_AMDGPU_GEM_OP, &gem_op)) {
			pr_err("map_mmio(drm): GEM_OP_OPEN_GLOBAL(MMIO_REMAP) failed: %s\n",
			       strerror(errno));
			return NULL;
		}

		/* Query the mmap offset and map the page for CPU (HDP flush) access. */
		mmap_arg.in.handle = gem_op.handle;
		if (hsakmt_ioctl(drm_fd, DRM_IOCTL_AMDGPU_GEM_MMAP, &mmap_arg)) {
			pr_err("map_mmio(drm): GEM_MMAP failed: %s\n", strerror(errno));
			goto drm_close;
		}
		cpu = mmap(NULL, PAGE_SIZE, PROT_READ | PROT_WRITE, MAP_SHARED,
			   drm_fd, mmap_arg.out.addr_ptr);
		if (cpu == MAP_FAILED) {
			pr_err("map_mmio(drm): mmap MMIO_REMAP failed: %s\n", strerror(errno));
			goto drm_close;
		}

		/* mmap() holds its own reference to the BO, so the per-file GEM handle
		 * is no longer needed; close it now rather than holding it for the
		 * process lifetime (the mapping stays valid). */
		{
			struct drm_gem_close gem_close = {0};

			gem_close.handle = gem_op.handle;
			hsakmt_ioctl(drm_fd, DRM_IOCTL_GEM_CLOSE, &gem_close);
		}
		return cpu;

drm_close:
		{
			struct drm_gem_close gem_close = {0};

			gem_close.handle = gem_op.handle;
			hsakmt_ioctl(drm_fd, DRM_IOCTL_GEM_CLOSE, &gem_close);
		}
		return NULL;
	}

	/* Allocate physical memory and vm object*/
	mem = __fmm_allocate_device(ctx,
			gpu_id, NULL, PAGE_SIZE, aperture,
			&mmap_offset, alloc_flags, 0, &vm_obj);

	if (!mem || !vm_obj)
		return NULL;

	mflags.Value = 0;
	mflags.ui32.NonPaged = 1;
	mflags.ui32.HostAccess = 1;
	pthread_mutex_lock(&aperture->fmm_mutex);
	vm_obj->alloc_flags.mflags = mflags;
	vm_obj->node_id = node_id;
	pthread_mutex_unlock(&aperture->fmm_mutex);

	if (hsakmt_use_model) {
		// this will make sure the HDP-flush-control page is backed by memory (essentially the flush
		// would be a no-op, FFM store and potential launches afterwards happen in same host thread,
		// not even a memory barrier is needed to simulate it)
		ret = mmap(mem, PAGE_SIZE,
				 PROT_READ | PROT_WRITE,
				 MAP_PRIVATE | MAP_ANONYMOUS | MAP_FIXED,
				 -1, 0);
		if (ret == MAP_FAILED) {
			__fmm_release(ctx, vm_obj, aperture);
			return NULL;
		}
		return mem;
	}

	/* Map for CPU access*/
	ret = mmap(mem, PAGE_SIZE,
			 PROT_READ | PROT_WRITE,
			 MAP_SHARED | MAP_FIXED, mmap_fd,
			 mmap_offset);
	if (ret == MAP_FAILED) {
		__fmm_release(ctx, vm_obj, aperture);
		return NULL;
	}

	/* Map for GPU access*/
	if (hsakmt_fmm_map_to_gpu(ctx, mem, PAGE_SIZE, NULL)) {
		__fmm_release(ctx, vm_obj, aperture);
		return NULL;
	}

	return mem;
}

static void release_mmio(HsaKFDContext *ctx)
{
	uint32_t gpu_mem_id;
	struct hsa_kfd_fmm_context *fmm_ctx = ctx->fmm_context;

	for (gpu_mem_id = 0; gpu_mem_id < fmm_ctx->gpu_mem_count; gpu_mem_id++) {
		if (!fmm_ctx->gpu_mem[gpu_mem_id].mmio_aperture.base)
			continue;
		/* DRM mode: the MMIO_REMAP page is a plain mmap of the kernel's global
		 * BO (opened via GEM_OP_OPEN_GLOBAL, not tracked in an SVM aperture),
		 * so just unmap it. The per-file GEM handle was already closed in
		 * map_mmio once the mapping was established. */
		if (hsakmt_enable_drm) {
			munmap(fmm_ctx->gpu_mem[gpu_mem_id].mmio_aperture.base, PAGE_SIZE);
			continue;
		}
		hsakmt_fmm_unmap_from_gpu(ctx, fmm_ctx->gpu_mem[gpu_mem_id].mmio_aperture.base);
		munmap(fmm_ctx->gpu_mem[gpu_mem_id].mmio_aperture.base, PAGE_SIZE);
		hsakmt_fmm_release(ctx, fmm_ctx->gpu_mem[gpu_mem_id].mmio_aperture.base);
	}
}

HSAKMT_STATUS hsakmt_fmm_get_amdgpu_device_handle(HsaKFDContext *ctx,
						uint32_t node_id,
						HsaAMDGPUDeviceHandle *DeviceHandle)
{
	struct hsa_kfd_fmm_context *fmm_ctx = ctx->fmm_context;
	int32_t i = gpu_mem_find_by_node_id(fmm_ctx, node_id);
	int index;

	if (i < 0)
		return HSAKMT_STATUS_INVALID_NODE_UNIT;

	if (hsakmt_use_model) {
		*DeviceHandle = NULL;
		return HSAKMT_STATUS_SUCCESS;
	}

	index = fmm_ctx->gpu_mem[i].drm_render_minor - DRM_FIRST_RENDER_NODE;
	if (!fmm_ctx->amdgpu_handle[index])
		return HSAKMT_STATUS_INVALID_HANDLE;

	*DeviceHandle = fmm_ctx->amdgpu_handle[index];
	return HSAKMT_STATUS_SUCCESS;
}

static amdgpu_device_handle fmm_get_amdgpu_device_handle(struct hsa_kfd_fmm_context *fmm_ctx, uint32_t gpu_id)
{
	int32_t i = gpu_mem_find_by_gpu_id(fmm_ctx, gpu_id);
	int index;

	if (i < 0)
		return NULL;

	index = fmm_ctx->gpu_mem[i].drm_render_minor - DRM_FIRST_RENDER_NODE;
	/* Use the per-context amdgpu_handle populated by hsakmt_open_drm_render_device */
	return fmm_ctx->amdgpu_handle[index];
}

static int32_t fmm_get_drm_index(struct hsa_kfd_fmm_context *fmm_ctx, uint32_t gpu_id) {
		int32_t i = gpu_mem_find_by_gpu_id(fmm_ctx, gpu_id);
		if (i < 0)
				return -1;
		return fmm_ctx->gpu_mem[i].drm_render_minor - DRM_FIRST_RENDER_NODE;
}

bool hsakmt_fmm_use_drm_by_gpu_id(struct hsa_kfd_fmm_context *fmm_ctx, uint32_t gpu_id)
{
		int32_t i = gpu_mem_find_by_gpu_id(fmm_ctx, gpu_id);
		assert (i >= 0 && "Invalid gpu_id");
		return (i < 0) ? false : fmm_ctx->gpu_mem[i].use_drm;
}

bool hsakmt_fmm_use_drm_by_node_id(struct hsa_kfd_fmm_context *fmm_ctx, uint32_t node_id)
{
		int32_t i = gpu_mem_find_by_node_id(fmm_ctx, node_id);
		assert (i >= 0 && "Invalid node_id");
		return (i < 0) ? false : fmm_ctx->gpu_mem[i].use_drm;
}

static bool two_apertures_overlap(void *start_1, void *limit_1, void *start_2, void *limit_2)
{
    return (start_1 >= start_2 && start_1 <= limit_2) || (start_2 >= start_1 && start_2 <= limit_1);
}

static bool init_mem_handle_aperture(struct hsa_kfd_fmm_context *fmm_ctx, HSAuint32 align, HSAuint32 guard_pages)
{
	bool found;
	uint32_t i;
	manageable_aperture_t *mem_handle_aper = &fmm_ctx->mem_handle_aperture;
	/* init mem_handle_aperture for buffer handler management */
	mem_handle_aper->align = align;
	mem_handle_aper->guard_pages = guard_pages;
	mem_handle_aper->is_cpu_accessible = false;
	mem_handle_aper->ops = &reserved_aperture_ops;

	while (PORT_VPTR_TO_UINT64(mem_handle_aper->base) < END_NON_CANONICAL_ADDR - 1) {

		found = true;
		for (i = 0; i < fmm_ctx->gpu_mem_count; i++) {

			if (fmm_ctx->gpu_mem[i].lds_aperture.base &&
				two_apertures_overlap(fmm_ctx->gpu_mem[i].lds_aperture.base, fmm_ctx->gpu_mem[i].lds_aperture.limit,
									mem_handle_aper->base, mem_handle_aper->limit)) {
					found = false;
					break;
			}

			if (fmm_ctx->gpu_mem[i].scratch_aperture.base &&
				two_apertures_overlap(fmm_ctx->gpu_mem[i].scratch_aperture.base, fmm_ctx->gpu_mem[i].scratch_aperture.limit,
									mem_handle_aper->base, mem_handle_aper->limit)){
					found = false;
					break;
			}

			if (fmm_ctx->gpu_mem[i].gpuvm_aperture.base &&
			   two_apertures_overlap(fmm_ctx->gpu_mem[i].gpuvm_aperture.base, fmm_ctx->gpu_mem[i].gpuvm_aperture.limit,
									mem_handle_aper->base, mem_handle_aper->limit)){
					found = false;
					break;
			}
		}

		if (found) {
			pr_info("mem_handle_aperture start %p, mem_handle_aperture limit %p\n",
					mem_handle_aper->base, mem_handle_aper->limit);
			return true;
		} else {
			/* increase base by 1UL<<56 to check next hole */
			mem_handle_aper->base =  VOID_PTR_ADD(mem_handle_aper->base, (1ULL << 56));
			mem_handle_aper->limit = VOID_PTR_ADD(mem_handle_aper->base, (1ULL << 56));
		}
	}

	/* set invalid aperture if fail locating a hole for it */
	mem_handle_aper->base =  0;
	mem_handle_aper->limit = 0;

	return false;
}

/* First KFD ioctl ABI that unmaps an SVM range when NO_ACCESS is applied.
 * Older kernels leave the GPU mapping in place.
 */
#define KFD_IOCTL_MINOR_SVM_NO_ACCESS 24

static bool kfd_supports_svm_no_access(void)
{
	const HsaVersionInfo *v = &hsakmt_kfd_version_info;

	return v->KernelInterfaceMajorVersion > 1 ||
	       (v->KernelInterfaceMajorVersion == 1 &&
		v->KernelInterfaceMinorVersion >= KFD_IOCTL_MINOR_SVM_NO_ACCESS);
}

HSAKMT_STATUS hsakmt_fmm_init_process_apertures(HsaKFDContext *ctx,
				unsigned int NumNodes)
{
	uint32_t i;
	uint32_t gpu_mem_count = 0;
	int32_t gpu_mem_id = 0;
	gpu_mem_t *gpu_mem = NULL;
	device_apertures_t apertures;
	uint32_t num_of_sysfs_nodes;
	HSAKMT_STATUS ret = HSAKMT_STATUS_SUCCESS;
	char *disableCache, *pagedUserptr, *pagedSvm, *checkUserptr, *guardPagesStr, *reserveSvm;
	char *maxVaAlignStr, *mfmaHighPrecisionModeStr, *svmHostUnregisterStr;
	unsigned int guardPages = 1;
	uint64_t svm_base = 0, svm_limit = 0;
	uint32_t svm_alignment = 0, mfma_high_precision_mode = 0;
	HSAint32 xnack = 1;
	struct hsa_kfd_fmm_context *fmm_ctx = ctx->fmm_context;

	/* If HSA_DISABLE_CACHE is set to a non-0 value, disable caching */
	disableCache = getenv("HSA_DISABLE_CACHE");
	fmm_ctx->svm.disable_cache = (disableCache && strcmp(disableCache, "0"));

	/* If HSA_USERPTR_FOR_PAGED_MEM is not set or set to a non-0
	 * value, enable userptr for all paged memory allocations
	 */
	pagedUserptr = getenv("HSA_USERPTR_FOR_PAGED_MEM");
	fmm_ctx->svm.userptr_for_paged_mem = (!pagedUserptr || strcmp(pagedUserptr, "0"));

	/* Back paged memory with SVM when userptr is off. GTT is capped well
	 * below system memory, so keep it for NonPaged allocations only.
	 */
	pagedSvm = getenv("HSA_SVM_FOR_PAGED_MEM");
	fmm_ctx->svm.svm_for_paged_mem = (!pagedSvm || strcmp(pagedSvm, "0"));

	if (hsakmt_use_model || !ctx->hsakmt_is_primary_ctx)
		fmm_ctx->svm.userptr_for_paged_mem = false;

	/* DRM user-queue mode: route paged system memory through the GTT BO path
	 * instead of userptr. amdgpu_create_bo_from_user_mem returns EPERM on the
	 * reserved aperture VAs ROCr uses under DRM user queues, whereas a GTT BO
	 * alloc + map works. Without this, executable/system allocations (e.g. the
	 * AssembleShader code buffer) fail and abort runtime init in DRM mode. */
	if (hsakmt_enable_drm)
		fmm_ctx->svm.userptr_for_paged_mem = false;

	/* If HSA_CHECK_USERPTR is set to a non-0 value, check all userptrs
	 * when they are registered
	 */
	checkUserptr = getenv("HSA_CHECK_USERPTR");
	fmm_ctx->svm.check_userptr = (checkUserptr && strcmp(checkUserptr, "0"));

	/* If HSA_RESERVE_SVM is set to a non-0 value,
	 * enable packet capture and replay mode.
	 */
	reserveSvm = getenv("HSA_RESERVE_SVM");
	fmm_ctx->svm.reserve_svm = (reserveSvm && strcmp(reserveSvm, "0"));

	/* Specify number of guard pages for SVM apertures, default is 1 */
	guardPagesStr = getenv("HSA_SVM_GUARD_PAGES");
	if (!guardPagesStr || sscanf(guardPagesStr, "%u", &guardPages) != 1)
		guardPages = 1;

	/* XNACK is already bound. With retry faults on, a revoked range is
	 * faulted back in, so the teardown is overhead. With XNACK off there is
	 * no fault to recover from, so a grant that is never revoked stays
	 * mapped for the life of the process. An unreadable mode is treated as
	 * XNACK on, which leaves the path off. The debug variable, checked
	 * after the query, overrides that. Kernels older than KFD ioctl 1.24
	 * cannot unmap on NO_ACCESS, so the path stays off there; that is
	 * silent unless the user set HSA_SVM_HOST_UNREGISTER_DEBUG.
	 */
	xnack = 1;
	if (hsaKmtGetXNACKModeCtx(ctx, &xnack) != HSAKMT_STATUS_SUCCESS)
		xnack = 1;

	svmHostUnregisterStr = getenv("HSA_SVM_HOST_UNREGISTER_DEBUG");
	if (!kfd_supports_svm_no_access()) {
		fmm_ctx->svm.svm_host_unregister = false;
		if (svmHostUnregisterStr)
			pr_warn("HSA_SVM_HOST_UNREGISTER_DEBUG ignored: KFD ioctl %u.%u "
				"is older than 1.%u\n",
				hsakmt_kfd_version_info.KernelInterfaceMajorVersion,
				hsakmt_kfd_version_info.KernelInterfaceMinorVersion,
				KFD_IOCTL_MINOR_SVM_NO_ACCESS);
	} else if (svmHostUnregisterStr) {
		fmm_ctx->svm.svm_host_unregister = !!strcmp(svmHostUnregisterStr, "0");
	} else {
		fmm_ctx->svm.svm_host_unregister = !xnack;
	}
	pr_debug("SVM host unregister %s (XNACK %s)\n",
		 fmm_ctx->svm.svm_host_unregister ? "on" : "off",
		 xnack ? "on" : "off");

	mfmaHighPrecisionModeStr = getenv("HSA_HIGH_PRECISION_MODE");
	mfma_high_precision_mode = (mfmaHighPrecisionModeStr &&
				    strcmp(mfmaHighPrecisionModeStr, "0"));
	mfma_high_precision_mode = mfma_high_precision_mode ?
					KFD_PROC_FLAG_MFMA_HIGH_PRECISION : 0;
	/* Sets the max VA alignment order size during mapping. By default the order
	 * size is set to 18(1G) for GFX950 to reduce TLB hits. If any non-gfx950
	 * ASIC is found in the system, set back to 9(2MB).
	 */
	maxVaAlignStr = getenv("HSA_MAX_VA_ALIGN");
	if (!maxVaAlignStr || sscanf(maxVaAlignStr, "%u", &fmm_ctx->svm.alignment_order) != 1) {
		fmm_ctx->svm.alignment_order = 18;

		for (i = 0; i < NumNodes; i++) {
			if (hsakmt_get_gfxv_by_node_id(ctx, i) != GFX_VERSION_GFX950) {
				fmm_ctx->svm.alignment_order = 9;
				break;
			}
		}
	}
	pr_info("SVM alignment default order is %d.", fmm_ctx->svm.alignment_order);

	/* Trade off - NumNodes includes GPU nodes + CPU Node. So in
	 * systems with CPU node, slightly more memory is allocated than
	 * necessary
	 */
	gpu_mem = (gpu_mem_t *)calloc(NumNodes, sizeof(gpu_mem_t));
	if (!gpu_mem)
		return HSAKMT_STATUS_NO_MEMORY;

	/* Initialize gpu_mem[] from sysfs topology. Rest of the members are
	 * set to 0 by calloc. This is necessary because this function
	 * gets called before hsaKmtAcquireSystemProperties() is called.
	 */

	hsakmt_is_dgpu = false;

	for (i = 0; i < NumNodes; i++) {
		HsaNodeProperties props;

		ret = hsakmt_topology_get_node_props(ctx, i, &props);
		if (ret != HSAKMT_STATUS_SUCCESS)
			goto gpu_mem_init_failed;

		hsakmt_topology_setup_is_dgpu_param(&props);

		/* Skip non-GPU nodes */
		if (props.KFDGpuID) {
			int fd = hsakmt_open_drm_render_device(ctx, props.DrmRenderMinor);
			if (fd <= 0) {
				ret = HSAKMT_STATUS_ERROR;
				goto gpu_mem_init_failed;
			}

			gpu_mem[gpu_mem_count].drm_render_minor = props.DrmRenderMinor;
			gpu_mem[gpu_mem_count].usable_peer_id_array =
				calloc(NumNodes, sizeof(uint32_t));
			if (!gpu_mem[gpu_mem_count].usable_peer_id_array) {
				ret = HSAKMT_STATUS_NO_MEMORY;
				goto gpu_mem_init_failed;
			}
			gpu_mem[gpu_mem_count].usable_peer_id_array[0] = props.KFDGpuID;
			gpu_mem[gpu_mem_count].usable_peer_id_num = 1;

			gpu_mem[gpu_mem_count].EngineId.ui32.Major = props.EngineId.ui32.Major;
			gpu_mem[gpu_mem_count].EngineId.ui32.Minor = props.EngineId.ui32.Minor;
			gpu_mem[gpu_mem_count].EngineId.ui32.Stepping = props.EngineId.ui32.Stepping;

			gpu_mem[gpu_mem_count].drm_render_fd = fd;
			gpu_mem[gpu_mem_count].gpu_id = props.KFDGpuID;
			gpu_mem[gpu_mem_count].local_mem_size = props.LocalMemSize;
			gpu_mem[gpu_mem_count].device_id = props.DeviceId;
			gpu_mem[gpu_mem_count].node_id = i;
			gpu_mem[gpu_mem_count].stall_on_retry_fault =
				props.Capability2.ui32.StallOnRetryFault;
			ctx->hsakmt_is_svm_api_supported &= props.Capability.ui32.SVMAPISupported;

			gpu_mem[gpu_mem_count].scratch_physical.align = PAGE_SIZE;
			gpu_mem[gpu_mem_count].scratch_physical.ops = &reserved_aperture_ops;
			pthread_mutex_init(
					&gpu_mem[gpu_mem_count].scratch_physical.fmm_mutex, NULL);

			gpu_mem[gpu_mem_count].gpuvm_aperture.align =
				get_vm_alignment(props.DeviceId);
			gpu_mem[gpu_mem_count].gpuvm_aperture.guard_pages = guardPages;
			gpu_mem[gpu_mem_count].gpuvm_aperture.ops = &reserved_aperture_ops;
			pthread_mutex_init(
					&gpu_mem[gpu_mem_count].gpuvm_aperture.fmm_mutex, NULL);

			/* Using global debug flag for now, need to update code to set it per-GPU based on feature support. */
			gpu_mem[gpu_mem_count].use_drm = hsakmt_enable_drm;


			/* VM timeline output was added in amdgpu DRM 3.64. */
			gpu_mem[gpu_mem_count].drm_vm_timeline_syncobj = 0;
			gpu_mem[gpu_mem_count].drm_vm_timeline_seqnum = 0;
			drmVersionPtr version = drmGetVersion(fd);
			if (!version) {
				pr_warn("Failed to get DRM version for GPU 0x%x\n",
					props.KFDGpuID);
			} else {
				if (hsakmt_drm_supports_vm_timeline(
					    version->version_major,
					    version->version_minor) &&
				    drmSyncobjCreate(fd, 0,
					    &gpu_mem[gpu_mem_count].drm_vm_timeline_syncobj))
					pr_warn("Failed to create VM timeline syncobj for GPU 0x%x\n",
						props.KFDGpuID);
				drmFreeVersion(version);
			}

			gpu_mem_count++;
		}
	}

	fmm_ctx->gpu_mem = gpu_mem;
	fmm_ctx->gpu_mem_count = gpu_mem_count;
	fmm_ctx->first_gpu_mem = gpu_mem;

	/* The ioctl will also return Number of Nodes if
	 * args.kfd_process_device_apertures_ptr is set to NULL. This is not
	 * required since Number of nodes is already known. Kernel will fill in
	 * the apertures in kfd_process_device_apertures_ptr
	 */
	num_of_sysfs_nodes = hsakmt_get_num_sysfs_nodes(ctx);
	if (num_of_sysfs_nodes < gpu_mem_count) {
		ret = HSAKMT_STATUS_ERROR;
		goto sysfs_parse_failed;
	}

	ret = get_process_apertures(ctx, &apertures);
	if (ret != HSAKMT_STATUS_SUCCESS) {
		goto sysfs_parse_failed;
	}

#ifdef DBG_APERTURE_DRM_INFO
	/* Print aperture values in hex */
	pr_info("Device apertures (num_devices=%u):\n", apertures.num_devices_);
	for (uint32_t dev_idx = 0; dev_idx < apertures.num_devices_; dev_idx++) {
		pr_info("  Device %u (GPU ID 0x%lx):\n", dev_idx, apertures.device_aperture_info[dev_idx].gpu_id);
		pr_info("    LDS: base=0x%016lx, limit=0x%016lx\n",
			apertures.device_aperture_info[dev_idx].lds_base,
			apertures.device_aperture_info[dev_idx].lds_limit);
		pr_info("    Scratch: base=0x%016lx, limit=0x%016lx\n",
			apertures.device_aperture_info[dev_idx].scratch_base,
			apertures.device_aperture_info[dev_idx].scratch_limit);
		pr_info("    GPUVM: base=0x%016lx, limit=0x%016lx\n",
			apertures.device_aperture_info[dev_idx].gpuvm_base,
			apertures.device_aperture_info[dev_idx].gpuvm_limit);
	}
#endif

	/* GPU Resource management can disable some of the GPU nodes.
	 * The Kernel driver could be not aware of this.
	 * Get from Kernel driver information of all the nodes and then filter it.
	 */
	assert(fmm_ctx->all_gpu_id_array_size == 0);
	assert(fmm_ctx->all_gpu_id_array == NULL);

	fmm_ctx->all_gpu_id_array_size = 0;
	fmm_ctx->all_gpu_id_array = NULL;
	if (apertures.num_devices_ > 0) {
		fmm_ctx->all_gpu_id_array = malloc(sizeof(uint32_t) * gpu_mem_count);
		if (!fmm_ctx->all_gpu_id_array) {
			ret = HSAKMT_STATUS_NO_MEMORY;
			goto get_aperture_ioctl_failed;
		}
	}

	for (i = 0 ; i < apertures.num_devices_ ; i++) {
		HsaNodeProperties nodeProps;
		HsaIoLinkProperties linkProps[NumNodes];
		uint32_t nodeId;
		uint32_t j;

		/* Map Kernel process device data node i <--> gpu_mem_id which
		 * indexes into gpu_mem[] based on gpu_id
		 */
		gpu_mem_id = gpu_mem_find_by_gpu_id(fmm_ctx,
									apertures.device_aperture_info[i].gpu_id);
		if (gpu_mem_id < 0)
			continue;

		if (fmm_ctx->all_gpu_id_array_size == gpu_mem_count) {
			ret = HSAKMT_STATUS_ERROR;
			goto aperture_init_failed;
		}
		fmm_ctx->all_gpu_id_array[fmm_ctx->all_gpu_id_array_size++] = apertures.device_aperture_info[i].gpu_id;

		/* Add this GPU to the usable_peer_id_arrays of all GPUs that
		 * this GPU has an IO link to. This GPU can map memory
		 * allocated on those GPUs.
		 */
		nodeId = gpu_mem[gpu_mem_id].node_id;
		ret = hsakmt_topology_get_node_props(ctx, nodeId, &nodeProps);
		if (ret != HSAKMT_STATUS_SUCCESS)
			goto aperture_init_failed;
		assert(nodeProps.NumIOLinks <= NumNodes);
		ret = hsakmt_topology_get_iolink_props(ctx, nodeId, nodeProps.NumIOLinks,
						linkProps);
		if (ret != HSAKMT_STATUS_SUCCESS)
			goto aperture_init_failed;
		for (j = 0; j < nodeProps.NumIOLinks; j++) {
			int32_t to_gpu_mem_id =
				gpu_mem_find_by_node_id(fmm_ctx, linkProps[j].NodeTo);
			uint32_t peer;

			if (to_gpu_mem_id < 0)
				continue;

			assert(gpu_mem[to_gpu_mem_id].usable_peer_id_num < NumNodes);
			peer = gpu_mem[to_gpu_mem_id].usable_peer_id_num++;
			gpu_mem[to_gpu_mem_id].usable_peer_id_array[peer] =
				gpu_mem[gpu_mem_id].gpu_id;
		}

		gpu_mem[gpu_mem_id].lds_aperture.base =
			PORT_UINT64_TO_VPTR(apertures.device_aperture_info[i].lds_base);
		gpu_mem[gpu_mem_id].lds_aperture.limit =
			PORT_UINT64_TO_VPTR(apertures.device_aperture_info[i].lds_limit);

		gpu_mem[gpu_mem_id].scratch_aperture.base =
			PORT_UINT64_TO_VPTR(apertures.device_aperture_info[i].scratch_base);
		gpu_mem[gpu_mem_id].scratch_aperture.limit =
			PORT_UINT64_TO_VPTR(apertures.device_aperture_info[i].scratch_limit);

		gpu_mem[gpu_mem_id].gpuvm_range.base =
			PORT_UINT64_TO_VPTR(apertures.device_aperture_info[i].gpuvm_base);
		gpu_mem[gpu_mem_id].gpuvm_range.limit =
			PORT_UINT64_TO_VPTR(apertures.device_aperture_info[i].gpuvm_limit);

		if (IS_CANONICAL_ADDR(apertures.device_aperture_info[i].gpuvm_limit)) {
			uint64_t vm_alignment = get_vm_alignment(
				gpu_mem[gpu_mem_id].device_id);

			/* Set proper alignment for scratch backing aperture */
			gpu_mem[gpu_mem_id].scratch_physical.align = vm_alignment;

			/* Non-canonical per-ASIC GPUVM aperture does
			 * not exist on dGPUs in GPUVM64 address mode
			 */
			gpu_mem[gpu_mem_id].gpuvm_aperture.base = NULL;
			gpu_mem[gpu_mem_id].gpuvm_aperture.limit = NULL;

			/* Update SVM aperture limits and alignment */
			if (apertures.device_aperture_info[i].gpuvm_base > svm_base)
				svm_base = apertures.device_aperture_info[i].gpuvm_base;
			if (apertures.device_aperture_info[i].gpuvm_limit < svm_limit ||
			    svm_limit == 0)
				svm_limit = apertures.device_aperture_info[i].gpuvm_limit;
			if (vm_alignment > svm_alignment)
				svm_alignment = vm_alignment;
		} else {
			gpu_mem[gpu_mem_id].gpuvm_aperture.base =
				PORT_UINT64_TO_VPTR(apertures.device_aperture_info[i].gpuvm_base);
			gpu_mem[gpu_mem_id].gpuvm_aperture.limit =
				PORT_UINT64_TO_VPTR(apertures.device_aperture_info[i].gpuvm_limit);
			/* Reserve space at the start of the
			 * aperture. After subtracting the base, we
			 * don't want valid pointers to become NULL.
			 */
			aperture_allocate_area(
				&gpu_mem[gpu_mem_id].gpuvm_aperture,
				NULL,
				gpu_mem[gpu_mem_id].gpuvm_aperture.align);
		}

		/* Acquire the VM from the DRM render node for KFD use */
		ret = acquire_vm(ctx,
				 gpu_mem[gpu_mem_id].gpu_id,
				 gpu_mem[gpu_mem_id].drm_render_fd);
		if (ret != HSAKMT_STATUS_SUCCESS)
			goto aperture_init_failed;
	}
	fmm_ctx->all_gpu_id_array_size *= sizeof(uint32_t);

	if (svm_limit) {
		/* At least one GPU uses GPUVM in canonical address
		 * space. Set up SVM apertures shared by all such GPUs
		 */
		ret = init_svm_apertures(fmm_ctx, svm_base, svm_limit, svm_alignment,
					 guardPages);
		if (ret != HSAKMT_STATUS_SUCCESS)
			goto init_svm_failed;

		for (i = 0 ; i < apertures.num_devices_ ; i++) {
			uintptr_t alt_base;
			uint64_t alt_size;
			int err;

			if (!IS_CANONICAL_ADDR(apertures.device_aperture_info[i].gpuvm_limit))
				continue;

			/* Set memory policy to match the SVM apertures */
			alt_base = (uintptr_t)fmm_ctx->svm.dgpu_alt_aperture->base;
			alt_size = VOID_PTRS_SUB(fmm_ctx->svm.dgpu_alt_aperture->limit,
				fmm_ctx->svm.dgpu_alt_aperture->base) + 1;
			err = fmm_set_memory_policy(ctx,
							apertures.device_aperture_info[i].gpu_id,
						    fmm_ctx->svm.disable_cache ?
						    KFD_IOC_CACHE_POLICY_COHERENT :
						    KFD_IOC_CACHE_POLICY_NONCOHERENT,
						    KFD_IOC_CACHE_POLICY_COHERENT,
						    alt_base, alt_size,
						    hsakmt_get_gfxv_by_node_id(ctx, i) == GFX_VERSION_GFX950 ?
						    mfma_high_precision_mode : 0);
			if (err) {
				pr_err("Failed to set mem policy for GPU [0x%lx]\n",
				       apertures.device_aperture_info[i].gpu_id);
				ret = HSAKMT_STATUS_ERROR;
				goto set_memory_policy_failed;
			}
		}
	}

	fmm_ctx->cpuvm_aperture.align = PAGE_SIZE;
	fmm_ctx->cpuvm_aperture.limit = (void *)CANONICAL_ADDRESS_LIMIT;

	fmm_init_rbtree(fmm_ctx);

	if (!init_mem_handle_aperture(fmm_ctx, PAGE_SIZE, guardPages))
		pr_err("Failed to init mem_handle_aperture\n");

	for (gpu_mem_id = 0; (uint32_t)gpu_mem_id < gpu_mem_count; gpu_mem_id++) {
		if (!hsakmt_topology_is_svm_needed(gpu_mem[gpu_mem_id].EngineId))
			continue;
		gpu_mem[gpu_mem_id].mmio_aperture.base = map_mmio(ctx,
				gpu_mem[gpu_mem_id].node_id,
				gpu_mem[gpu_mem_id].gpu_id,
				ctx->fd);
		if (gpu_mem[gpu_mem_id].mmio_aperture.base)
			gpu_mem[gpu_mem_id].mmio_aperture.limit = (void *)
			((char *)gpu_mem[gpu_mem_id].mmio_aperture.base +
			 PAGE_SIZE - 1);
		else
			pr_err("Failed to map remapped mmio page on gpu_mem %d\n",
					gpu_mem_id);
	}

	if (apertures.device_aperture_info) {
		free(apertures.device_aperture_info);
	}
	return ret;

aperture_init_failed:
init_svm_failed:
set_memory_policy_failed:
	free(fmm_ctx->all_gpu_id_array);
	fmm_ctx->all_gpu_id_array = NULL;
get_aperture_ioctl_failed:
sysfs_parse_failed:
gpu_mem_init_failed:
	if (apertures.device_aperture_info) {
		free(apertures.device_aperture_info);
	}
	hsakmt_fmm_destroy_process_apertures(ctx);
	return ret;
}

void hsakmt_fmm_destroy_process_apertures(HsaKFDContext *ctx)
{
	struct hsa_kfd_fmm_context *fmm_ctx = ctx->fmm_context;
	svm_api_range_t *r;
	rbtree_node_t *n;

	release_mmio(ctx);

	/* Let the deferred revokes drain before the tracking they came from
	 * goes away.
	 */
	svm_revoke_worker_stop(ctx);

	/* Free any SVM-API ranges that were never explicitly deregistered.
	 * The kernel reclaims the underlying SVM ranges on process teardown,
	 * so we only release our bookkeeping here.
	 */
	pthread_mutex_lock(&fmm_ctx->svm_api_mutex);
	while (fmm_ctx->svm_api_range_tree.root != &fmm_ctx->svm_api_range_tree.sentinel) {
		n = rbtree_min(fmm_ctx->svm_api_range_tree.root,
			       &fmm_ctx->svm_api_range_tree.sentinel);
		r = rb_entry(n, svm_api_range_t, node);
		hsakmt_rbtree_delete(&fmm_ctx->svm_api_range_tree, n);
		free(r);
	}
	fmm_ctx->svm_api_max_extent = 0;
	pthread_mutex_unlock(&fmm_ctx->svm_api_mutex);

	if (fmm_ctx->all_gpu_id_array) {
		free(fmm_ctx->all_gpu_id_array);
		fmm_ctx->all_gpu_id_array = NULL;
	}
	fmm_ctx->all_gpu_id_array_size = 0;

	if (fmm_ctx->gpu_mem) {
		while (fmm_ctx->gpu_mem_count-- > 0) {
			/* Destroy timeline syncobj for this GPU */
			if (fmm_ctx->gpu_mem[fmm_ctx->gpu_mem_count].drm_vm_timeline_syncobj)
                drmSyncobjDestroy(
                    fmm_ctx->gpu_mem[fmm_ctx->gpu_mem_count].drm_render_fd,
                    fmm_ctx->gpu_mem[fmm_ctx->gpu_mem_count].drm_vm_timeline_syncobj);

			free(fmm_ctx->gpu_mem[fmm_ctx->gpu_mem_count].usable_peer_id_array);
		}
		free(fmm_ctx->gpu_mem);
		fmm_ctx->gpu_mem = NULL;
		fmm_ctx->first_gpu_mem = NULL;
	}
	fmm_ctx->gpu_mem_count = 0;
}

HSAKMT_STATUS hsakmt_fmm_advance_vm_timeline(HsaKFDContext *ctx,
			HSAuint32 node_id, int *drm_render_fd,
			uint32_t *vm_timeline_syncobj, uint64_t *vm_timeline_point)
{
	struct hsa_kfd_fmm_context *fmm_ctx = ctx->fmm_context;
	int32_t index = gpu_mem_find_by_node_id(fmm_ctx, node_id);

	if (index < 0)
		return HSAKMT_STATUS_INVALID_PARAMETER;

	if (drm_render_fd)
		*drm_render_fd = fmm_ctx->gpu_mem[index].drm_render_fd;

	uint32_t syncobj = fmm_ctx->gpu_mem[index].drm_vm_timeline_syncobj;
	if (vm_timeline_syncobj)
		*vm_timeline_syncobj = syncobj;

	if (vm_timeline_point)
		*vm_timeline_point = syncobj ?
			__atomic_add_fetch(
				&fmm_ctx->gpu_mem[index].drm_vm_timeline_seqnum, 1,
				__ATOMIC_SEQ_CST) : 0;

	return HSAKMT_STATUS_SUCCESS;
}

int hsakmt_fmm_get_drm_render_fd(HsaKFDContext *ctx, HSAuint32 node_id)
{
	struct hsa_kfd_fmm_context *fmm_ctx = ctx->fmm_context;
	int32_t index = gpu_mem_find_by_node_id(fmm_ctx, node_id);

	if (index < 0)
		return -1;

	return fmm_ctx->gpu_mem[index].drm_render_fd;
}

HSAKMT_STATUS hsakmt_fmm_get_aperture_base_and_limit(HsaKFDContext *ctx,
			aperture_type_e aperture_type, HSAuint32 gpu_id,
			HSAuint64 *aperture_base, HSAuint64 *aperture_limit)
{
	HSAKMT_STATUS err = HSAKMT_STATUS_ERROR;
	struct hsa_kfd_fmm_context *fmm_ctx = ctx->fmm_context;
	int32_t slot = gpu_mem_find_by_gpu_id(fmm_ctx, gpu_id);

	if (slot < 0)
		return HSAKMT_STATUS_INVALID_PARAMETER;

	switch (aperture_type) {
	case FMM_GPUVM:
		if (aperture_is_valid(fmm_ctx->gpu_mem[slot].gpuvm_range.base,
			fmm_ctx->gpu_mem[slot].gpuvm_range.limit)) {
			*aperture_base = PORT_VPTR_TO_UINT64(fmm_ctx->gpu_mem[slot].gpuvm_range.base);
			*aperture_limit = PORT_VPTR_TO_UINT64(fmm_ctx->gpu_mem[slot].gpuvm_range.limit);
			err = HSAKMT_STATUS_SUCCESS;
		}
		break;

	case FMM_SCRATCH:
		if (aperture_is_valid(fmm_ctx->gpu_mem[slot].scratch_aperture.base,
			fmm_ctx->gpu_mem[slot].scratch_aperture.limit)) {
			*aperture_base = PORT_VPTR_TO_UINT64(fmm_ctx->gpu_mem[slot].scratch_aperture.base);
			*aperture_limit = PORT_VPTR_TO_UINT64(fmm_ctx->gpu_mem[slot].scratch_aperture.limit);
			err = HSAKMT_STATUS_SUCCESS;
		}
		break;

	case FMM_LDS:
		if (aperture_is_valid(fmm_ctx->gpu_mem[slot].lds_aperture.base,
			fmm_ctx->gpu_mem[slot].lds_aperture.limit)) {
			*aperture_base = PORT_VPTR_TO_UINT64(fmm_ctx->gpu_mem[slot].lds_aperture.base);
			*aperture_limit = PORT_VPTR_TO_UINT64(fmm_ctx->gpu_mem[slot].lds_aperture.limit);
			err = HSAKMT_STATUS_SUCCESS;
		}
		break;

	case FMM_SVM:
		/* Report single SVM aperture, starting at base of
		 * fine-grained, ending at limit of coarse-grained
		 */
		if (aperture_is_valid(fmm_ctx->svm.dgpu_alt_aperture->base,
				      fmm_ctx->svm.dgpu_aperture->limit)) {
			*aperture_base = PORT_VPTR_TO_UINT64(fmm_ctx->svm.dgpu_alt_aperture->base);
			*aperture_limit = PORT_VPTR_TO_UINT64(fmm_ctx->svm.dgpu_aperture->limit);
			err = HSAKMT_STATUS_SUCCESS;
		}
		break;

	case FMM_MMIO:
		if (aperture_is_valid(fmm_ctx->gpu_mem[slot].mmio_aperture.base,
			fmm_ctx->gpu_mem[slot].mmio_aperture.limit)) {
			*aperture_base = PORT_VPTR_TO_UINT64(fmm_ctx->gpu_mem[slot].mmio_aperture.base);
			*aperture_limit = PORT_VPTR_TO_UINT64(fmm_ctx->gpu_mem[slot].mmio_aperture.limit);
			err = HSAKMT_STATUS_SUCCESS;
		}
		break;

	default:
		break;
	}

	return err;
}

static bool id_in_array(uint32_t id, uint32_t *ids_array,
		uint32_t ids_array_size)
{
	uint32_t i;

	for (i = 0; i < ids_array_size/sizeof(uint32_t); i++) {
		if (id == ids_array[i])
			return true;
	}
	return false;
}

/* Helper function to remove ids_array from
 * obj->mapped_device_id_array
 */
static void remove_device_ids_from_mapped_array(vm_object_t *obj,
		uint32_t *ids_array, uint32_t ids_array_size)
{
	uint32_t i = 0, j = 0;

	if (obj->mapped_device_id_array == ids_array)
		goto set_size_and_free;

	for (i = 0; i < obj->mapped_device_id_array_size/
			sizeof(uint32_t); i++) {
		if (!id_in_array(obj->mapped_device_id_array[i],
					ids_array, ids_array_size))
			obj->mapped_device_id_array[j++] =
				obj->mapped_device_id_array[i];
	}

set_size_and_free:
	obj->mapped_device_id_array_size = j*sizeof(uint32_t);
	if (!j) {
		if (obj->mapped_device_id_array)
			free(obj->mapped_device_id_array);

		obj->mapped_device_id_array = NULL;
	}
}

/* Helper function to add ids_array to
 * obj->mapped_device_id_array
 */
static void add_device_ids_to_mapped_array(vm_object_t *obj,
		uint32_t *ids_array, uint32_t ids_array_size)
{
	uint32_t new_array_size;

	/* Remove any potential duplicated ids */
	remove_device_ids_from_mapped_array(obj, ids_array, ids_array_size);
	new_array_size = obj->mapped_device_id_array_size
		+ ids_array_size;

	obj->mapped_device_id_array = (uint32_t *)realloc(
			obj->mapped_device_id_array, new_array_size);
	if (!obj->mapped_device_id_array) {
		 pr_err("Failed to allocate memory for mapped device ID array.\n");
		 return;
	}

	memcpy(&obj->mapped_device_id_array
			[obj->mapped_device_id_array_size/sizeof(uint32_t)],
			ids_array, ids_array_size);

	obj->mapped_device_id_array_size = new_array_size;
}


static HSAKMT_STATUS _fmm_map_to_gpu_kfd(HsaKFDContext *ctx, manageable_aperture_t *aperture,
					void *address, uint64_t size, vm_object_t *object,
					uint32_t *device_ids, uint32_t device_ids_count, uint32_t *success_count)
{
	struct kfd_ioctl_map_memory_to_gpu_args args = {0};
	HSAKMT_STATUS ret = HSAKMT_STATUS_SUCCESS;
	int ret_ioctl;
	uint32_t i;

	args.device_ids_array_ptr = (uint64_t) device_ids;
	args.n_devices = device_ids_count;

	for (i = 0; i < object->handle_num; i++) {
		args.n_success = 0;
		args.handle = object->handles[i].kfd;

		ret_ioctl = hsakmt_ioctl(ctx->fd, AMDKFD_IOC_MAP_MEMORY_TO_GPU, &args);
		if (success_count)
			*success_count = args.n_success;
		if (ret_ioctl) {
			pr_err("GPU mapping failed (%d) for obj at %p, userptr %p, size %lu",
				ret_ioctl, object->start, object->userptr, object->size);
			ret = HSAKMT_STATUS_ERROR;
			goto err_map_failed;
		}
	}

err_map_failed:
	while (ret && i--) {
		args.handle = object->handles[i].kfd;
		hsakmt_ioctl(ctx->fd, AMDKFD_IOC_UNMAP_MEMORY_FROM_GPU, &args);
	}
exit_ok:
	return ret;
}

static HSAKMT_STATUS _fmm_map_to_gpu_drm(struct hsa_kfd_fmm_context *fmm_ctx, manageable_aperture_t *aperture,
					void *address, uint64_t size, vm_object_t *object,
					uint32_t *device_ids, uint32_t device_ids_count, uint32_t *success_count)
{
		HSAKMT_STATUS ret = HSAKMT_STATUS_SUCCESS;
		HSAKMT_STATUS ret_sync = HSAKMT_STATUS_SUCCESS;
		alloc_flags_t alloc_flags = object->alloc_flags;
		uint32_t map_flags = AMDGPU_VM_PAGE_READABLE;
		int is_userptr = (alloc_flags.domain == ALLOC_DOMAIN_USERMEM) ||
				 ((alloc_flags.domain == ALLOC_DOMAIN_SYSTEM) &&
				  !alloc_flags.mflags.ui32.NonPaged &&
				  fmm_ctx->svm.userptr_for_paged_mem);
		int32_t owner_drm_index = fmm_ctx->first_gpu_mem ?
			fmm_get_drm_index(fmm_ctx, fmm_ctx->first_gpu_mem->gpu_id) : -1;
		/* Max drm_index slots for cross-device BO tracking */
		uint32_t max_drm_idx = DRM_LAST_RENDER_NODE + 1 - DRM_FIRST_RENDER_NODE;

		if (!alloc_flags.mflags.ui32.ReadOnly)
			map_flags |= AMDGPU_VM_PAGE_WRITEABLE;

		if (alloc_flags.mflags.ui32.ExecuteAccess)
			map_flags |= AMDGPU_VM_PAGE_EXECUTABLE;

		*success_count = 0;
		for (uint32_t i = 0; i < device_ids_count; i++) {
				int32_t drm_index = fmm_get_drm_index(fmm_ctx, device_ids[i]);
				if (drm_index >= 0) {
						amdgpu_device_handle device_handle = fmm_ctx->amdgpu_handle[drm_index];
						syncobj_point_t *ptu_syncobj = &(drm_ptu_syncobj[drm_index]);

						if (device_handle) {
								uint64_t va_addr = (uint64_t) address;
								uint64_t va_size_leftover = object->size % BIGGEST_SINGLE_BUF_SIZE;

								int is_cross = (drm_index != owner_drm_index);
								amdgpu_bo_handle local_bo = NULL;

								/* For cross-device: get a device-local BO. */
								if (is_cross) {
									if (is_userptr) {
										if (amdgpu_create_bo_from_user_mem(device_handle,
												address, object->size, &local_bo) != 0) {
											pr_err("Cross-dev userptr BO failed gpu_id %u\n", device_ids[i]);
											sync_ptu_updates(fmm_ctx, device_ids, device_ids_count);
											return HSAKMT_STATUS_ERROR;
										}
									} else {
										uint32_t dmabuf_fd = 0;
										struct amdgpu_bo_import_result imp = {};
										if (amdgpu_bo_export(object->handles[0].drm,
												amdgpu_bo_handle_type_dma_buf_fd, &dmabuf_fd) != 0) {
											pr_err("dmabuf export failed gpu_id %u\n", device_ids[i]);
											sync_ptu_updates(fmm_ctx, device_ids, device_ids_count);
											return HSAKMT_STATUS_ERROR;
										}
										if (amdgpu_bo_import(device_handle,
												amdgpu_bo_handle_type_dma_buf_fd,
												dmabuf_fd, &imp) != 0) {
											pr_err("dmabuf import failed gpu_id %u\n", device_ids[i]);
											close(dmabuf_fd);
											sync_ptu_updates(fmm_ctx, device_ids, device_ids_count);
											return HSAKMT_STATUS_ERROR;
										}
										close(dmabuf_fd);
										local_bo = imp.buf_handle;
									}
									/* Track for unmap/cleanup */
									if (!object->cross_dev_bos) {
										object->cross_dev_bos = calloc(max_drm_idx, sizeof(amdgpu_bo_handle));
										object->cross_dev_bos_count = max_drm_idx;
									}
									if (object->cross_dev_bos)
										object->cross_dev_bos[drm_index] = local_bo;
								}

								for (uint32_t j = 0; j < object->handle_num; j++) {
										amdgpu_bo_handle bo_handle = is_cross ? local_bo : object->handles[j].drm;
										uint64_t va_size = BIGGEST_SINGLE_BUF_SIZE;

										// adjust size in last iteration if not a multiple of BIGGEST_SINGLE_BUF_SIZE
										if ((j == (object->handle_num - 1)) && (va_size_leftover > 0))
												va_size = va_size_leftover;

										if (amdgpu_bo_va_op_raw2(device_handle,
																		bo_handle,
																		0,
																		va_size,
																		va_addr,
																		map_flags,
																		AMDGPU_VA_OP_MAP,
																		ptu_syncobj->handle,
																		get_next_ptu_sync_point(ptu_syncobj),
																		0,
																		0) != 0) {
												pr_err("Failed to map memory!\n");
												if (local_bo)
													amdgpu_bo_free(local_bo);
												if (object->cross_dev_bos)
													object->cross_dev_bos[drm_index] = NULL;
												sync_ptu_updates(fmm_ctx, device_ids, device_ids_count);
												return HSAKMT_STATUS_ERROR;
										}
										va_addr += va_size;
								}
								(*success_count)++;
						} else {
								pr_err("Failed to get device handle for gpu_id %u!\n", device_ids[i]);
								ret = HSAKMT_STATUS_ERROR;
								break;
						}
				} else {
						pr_err("Failed to get drm node for gpu_id %u!\n", device_ids[i]);
						ret = HSAKMT_STATUS_ERROR;
						break;
				}
		}
		ret_sync = sync_ptu_updates(fmm_ctx, device_ids, device_ids_count);
		if (ret_sync != HSAKMT_STATUS_SUCCESS)
			ret = ret_sync;

		return ret;
}

/* If nodes_to_map is not NULL, map the nodes specified; otherwise map all. */
static HSAKMT_STATUS _fmm_map_to_gpu(HsaKFDContext *ctx,
			manageable_aperture_t *aperture,
			void *address, uint64_t size, vm_object_t *obj,
			uint32_t *nodes_to_map, uint32_t nodes_array_size)
{
	vm_object_t *object;
	HSAKMT_STATUS ret = HSAKMT_STATUS_SUCCESS;
	int ret_ioctl;
	uint32_t i;
	struct hsa_kfd_fmm_context *fmm_ctx = ctx->fmm_context;
	uint32_t *device_ids;        /* final list of gpu_ids to map */
	uint32_t device_ids_count;  /* number of gpu_ids to map     */
	uint32_t success_count = 0;

	if (!obj)
		pthread_mutex_lock(&aperture->fmm_mutex);

	object = obj;
	if (!object) {
		/* Find the object to retrieve the handle */
		object = vm_find_object_by_address(aperture, address, 0);
		if (!object) {
			ret = HSAKMT_STATUS_INVALID_HANDLE;
			goto err_object_not_found;
		}
	}

	/* For a memory region that is registered by user pointer, changing
	 * mapping nodes is not allowed, so we don't need to check the mapping
	 * nodes or map if it's already mapped. Just increase the reference.
	 */
	if (object->userptr && object->mapping_count) {
		++object->mapping_count;
		goto exit_ok;
	}
	if (nodes_to_map) {
	/* If specified, map the requested */
		device_ids = nodes_to_map;
		device_ids_count = nodes_array_size / sizeof(uint32_t);
	} else if (object->registered_device_id_array_size > 0) {
	/* otherwise map all registered */
		device_ids = object->registered_device_id_array;
		device_ids_count = object->registered_device_id_array_size / sizeof(uint32_t);
	} else {
	/* not specified, not registered: map all GPUs */
		int32_t gpu_mem_id = gpu_mem_find_by_node_id(fmm_ctx, object->node_id);
		if (!object->userptr && hsakmt_get_device_id_by_node_id(ctx, object->node_id) &&
		    gpu_mem_id >= 0) {
			device_ids = fmm_ctx->gpu_mem[gpu_mem_id].usable_peer_id_array;
			device_ids_count = fmm_ctx->gpu_mem[gpu_mem_id].usable_peer_id_num;
		} else {
			device_ids = (uint32_t *)fmm_ctx->all_gpu_id_array;
			device_ids_count = fmm_ctx->all_gpu_id_array_size / sizeof(uint32_t);
		}
	}

	if (hsakmt_enable_drm && is_supported_on_drm(object->alloc_flags))
		ret = _fmm_map_to_gpu_drm(fmm_ctx, aperture, address, size, object, device_ids, device_ids_count, &success_count);
	else
		ret = _fmm_map_to_gpu_kfd(ctx, aperture, address, size, object, device_ids, device_ids_count, &success_count);

	if (!ret) {
		add_device_ids_to_mapped_array(object,
					device_ids,
					success_count * sizeof(uint32_t));
		print_device_id_array((uint32_t *)object->mapped_device_id_array,
				object->mapped_device_id_array_size);

		object->mapping_count = 1;
		/* Mapping changed and lifecycle of object->mapped_node_id_array
		 * terminates here. Free it and allocate on next query
		 */
		if (object->mapped_node_id_array) {
			free(object->mapped_node_id_array);
			object->mapped_node_id_array = NULL;
		}
	}

exit_ok:
err_object_not_found:
	if (!obj)
		pthread_mutex_unlock(&aperture->fmm_mutex);
	return ret;
}

static HSAKMT_STATUS _fmm_map_to_gpu_scratch(HsaKFDContext *ctx,
				   uint32_t gpu_id, manageable_aperture_t *aperture,
				   void *address, uint64_t size)
{
	int32_t gpu_mem_id;
	HSAKMT_STATUS ret = HSAKMT_STATUS_SUCCESS;
	bool is_debugger = 0;
	void *mmap_ret = NULL;
	uint64_t mmap_offset = 0;
	vm_object_t *obj;
	struct hsa_kfd_fmm_context *fmm_ctx = ctx->fmm_context;
	alloc_flags_t alloc_flags;

	/* Retrieve gpu_mem id according to gpu_id */
	gpu_mem_id = gpu_mem_find_by_gpu_id(fmm_ctx, gpu_id);
	if (gpu_mem_id < 0)
		return HSAKMT_STATUS_INVALID_PARAMETER;

	if (!hsakmt_is_dgpu)
		return HSAKMT_STATUS_SUCCESS; /* Nothing to do on APU */

	/* sanity check the address */
	if (address < aperture->base ||
	    VOID_PTR_ADD(address, size - 1) > aperture->limit)
		return HSAKMT_STATUS_INVALID_PARAMETER;

	is_debugger = hsakmt_debug_get_reg_status(ctx, fmm_ctx->gpu_mem[gpu_mem_id].node_id);
	/* allocate object within the scratch backing aperture */
	alloc_flags.domain = is_debugger ?
		ALLOC_DOMAIN_SCRATCH_HOST : ALLOC_DOMAIN_SCRATCH;
	alloc_flags.mflags.Value = 0;
	obj = fmm_allocate_memory_object(ctx,
					 gpu_id, address, size,
					 aperture, &mmap_offset, alloc_flags);
	if (!obj)
		return HSAKMT_STATUS_INVALID_HANDLE;
	/* Create a CPU mapping for the debugger */
	mmap_ret = fmm_map_to_cpu(address, size, is_debugger,
				  fmm_ctx->gpu_mem[gpu_mem_id].drm_render_fd,
				  mmap_offset);
	if (mmap_ret == MAP_FAILED) {
		__fmm_release(ctx, obj, aperture);
		return HSAKMT_STATUS_ERROR;
	}

	/* map to GPU */
	ret = _fmm_map_to_gpu(ctx, aperture, address, size, NULL, &gpu_id, sizeof(uint32_t));
	if (ret != HSAKMT_STATUS_SUCCESS)
		__fmm_release(ctx, obj, aperture);

	return ret;
}

static HSAKMT_STATUS _fmm_map_to_gpu_userptr(HsaKFDContext *ctx,
					     void *addr, uint64_t size,
					     uint64_t *gpuvm_addr, vm_object_t *object,
					     uint32_t *nodes_to_map, uint32_t nodes_array_size)
{
	manageable_aperture_t *aperture;
	void *svm_addr;
	HSAuint32 page_offset = (HSAuint64)addr & (PAGE_SIZE-1);
	HSAKMT_STATUS ret = HSAKMT_STATUS_SUCCESS;
	struct hsa_kfd_fmm_context *fmm_ctx = ctx->fmm_context;

	aperture = fmm_ctx->svm.dgpu_aperture;

	/* Map and return the GPUVM address adjusted by the offset
	 * from the start of the page
	 */
	if ((!object || object->is_svm_paged) && ctx->hsakmt_is_svm_api_supported) {
		svm_addr = (void*)((HSAuint64)addr - page_offset);
		if (!nodes_to_map) {
			nodes_to_map = fmm_ctx->all_gpu_id_array;
			nodes_array_size = fmm_ctx->all_gpu_id_array_size;
		}
		pr_debug("%s Mapping Address %p size aligned: %ld offset: %x\n",
			__func__, svm_addr, PAGE_ALIGN_UP(page_offset + size), page_offset);
		if (fmm_ctx->svm.svm_host_unregister) {
			/* This grant is what a concurrent deregister's NO_ACCESS
			 * races with, so the two are serialized on svm_api_mutex
			 * and the GPUs granted here are recorded for the revoke.
			 */
			pthread_mutex_lock(&fmm_ctx->svm_api_mutex);
			svm_revoke_sync_locked(fmm_ctx, svm_addr,
					       PAGE_ALIGN_UP(page_offset + size));
			ret = fmm_map_mem_svm_api(ctx, svm_addr,
						  PAGE_ALIGN_UP(page_offset + size),
						  nodes_to_map,
						  nodes_array_size / sizeof(uint32_t));
			if (ret == HSAKMT_STATUS_SUCCESS)
				svm_api_range_add_gpus_locked(fmm_ctx, addr, nodes_to_map,
							      nodes_array_size / sizeof(uint32_t));
			pthread_mutex_unlock(&fmm_ctx->svm_api_mutex);
		} else {
			ret = fmm_map_mem_svm_api(ctx, svm_addr,
						  PAGE_ALIGN_UP(page_offset + size),
						  nodes_to_map,
						  nodes_array_size / sizeof(uint32_t));
		}

	} else if (object) {
		svm_addr = object->start;
		ret = _fmm_map_to_gpu(ctx, aperture, svm_addr, object->size, object, NULL, 0);
	} else {
		pr_err("Object is null and SVM API is not supported.\n");
		return HSAKMT_STATUS_ERROR;
	}
	if (ret == HSAKMT_STATUS_SUCCESS && gpuvm_addr)
		*gpuvm_addr = (uint64_t)svm_addr + page_offset;

	return ret;
}

HSAKMT_STATUS hsakmt_fmm_map_to_gpu(HsaKFDContext *ctx,
				void *address, uint64_t size, uint64_t *gpuvm_address)
{
	manageable_aperture_t *aperture = NULL;
	vm_object_t *object;
	HSAKMT_STATUS ret = HSAKMT_STATUS_SUCCESS;
	gpu_mem_t *gpu_mem_ptr = NULL;
	struct hsa_kfd_fmm_context *fmm_ctx = ctx->fmm_context;

	/* Special handling for scratch memory */
	gpu_mem_ptr = fmm_is_scratch_aperture(fmm_ctx, address);
	if (gpu_mem_ptr) {
		return _fmm_map_to_gpu_scratch(ctx, gpu_mem_ptr->gpu_id,
							&gpu_mem_ptr->scratch_physical,
							address, size);
	}

	object = vm_find_object(fmm_ctx, address, size, &aperture);
	if (!object && !ctx->hsakmt_is_svm_api_supported) {
		if (!hsakmt_is_dgpu) {
			/* Prefetch memory on APUs with dummy-reads */
			fmm_check_user_memory(address, size);
			return HSAKMT_STATUS_SUCCESS;
		}
		pr_err("Object not found at %p\n", address);
		return HSAKMT_STATUS_INVALID_PARAMETER;
	}
	/* Successful vm_find_object returns with the aperture locked */

	/* allocate VA only */
	if (object && object->handles[0].kfd == 0 && !object->is_svm_paged) {
		pthread_mutex_unlock(&aperture->fmm_mutex);
		return HSAKMT_STATUS_INVALID_PARAMETER;
	}

	/* allocate buffer only, should be mapped by GEM API */
        if (aperture && (aperture == &fmm_ctx->mem_handle_aperture)) {
		pthread_mutex_unlock(&aperture->fmm_mutex);
		return HSAKMT_STATUS_INVALID_PARAMETER;
	}

	if (aperture && (aperture == &fmm_ctx->cpuvm_aperture)) {
		/* Prefetch memory on APUs with dummy-reads */
		fmm_check_user_memory(address, size);
		ret = HSAKMT_STATUS_SUCCESS;
	} else if (hsakmt_enable_drm && object && aperture &&
		   object->handles[0].drm &&
		   is_supported_on_drm(object->alloc_flags)) {
		/* DRM mode: objects with a DRM BO handle must be mapped via
		 * bo_va_op_raw2 so the mapping lands in the DRM render VM,
		 * which the kernel validates during userq create. */
		ret = _fmm_map_to_gpu(ctx, aperture, address, size, object, NULL, 0);
	} else if ((ctx->hsakmt_is_svm_api_supported && !object) ||
		   (object && (object->userptr || object->is_svm_paged))) {
		ret = _fmm_map_to_gpu_userptr(ctx, address, size, gpuvm_address, object, NULL, 0);
	} else if (aperture) {
		ret = _fmm_map_to_gpu(ctx, aperture, address, size, object, NULL, 0);
		/* Update alternate GPUVM address only for
		 * CPU-invisible apertures on old APUs
		 */
		if (ret == HSAKMT_STATUS_SUCCESS && gpuvm_address && !aperture->is_cpu_accessible)
			*gpuvm_address = VOID_PTRS_SUB(object->start, aperture->base);
	}

	if (object)
		pthread_mutex_unlock(&aperture->fmm_mutex);
	return ret;
}

static void print_device_id_array(uint32_t *device_id_array, uint32_t device_id_array_size)
{
#ifdef DEBUG_PRINT_APERTURE
	device_id_array_size /= sizeof(uint32_t);

	pr_info("device id array size %d\n", device_id_array_size);

	for (uint32_t i = 0 ; i < device_id_array_size; i++)
		pr_info("%d . 0x%x\n", (i+1), device_id_array[i]);
#endif
}

/* A supplied obj requires the caller to hold aperture->fmm_mutex.
 * With obj == NULL, this helper acquires and releases the mutex.
 */
static int _fmm_unmap_from_gpu(HsaKFDContext *ctx,
		manageable_aperture_t *aperture, void *address,
		uint32_t *device_ids_array, uint32_t device_ids_array_size,
		vm_object_t *obj)
{
	vm_object_t *object;
	int ret = 0, tmp_ret;
	uint32_t i, j;
	struct kfd_ioctl_unmap_memory_from_gpu_args args = {0};
	struct hsa_kfd_fmm_context *fmm_ctx = ctx->fmm_context;
	HSAuint32 page_offset = (HSAint64)address & (PAGE_SIZE - 1);

	if (!obj)
		pthread_mutex_lock(&aperture->fmm_mutex);

	/* Find the object to retrieve the handle */
	object = obj;
	if (!object) {
		object = vm_find_object_by_address(aperture,
					VOID_PTR_SUB(address, page_offset), 0);
		if (!object) {
			ret = -1;
			goto out;
		}
	}

	if (object->userptr && object->mapping_count > 1) {
		--object->mapping_count;
		goto out;
	}

	if (device_ids_array && device_ids_array_size > 0) {
		args.device_ids_array_ptr = (uint64_t)device_ids_array;
		args.n_devices = device_ids_array_size / sizeof(uint32_t);
	} else if (object->mapped_device_id_array_size > 0) {
		args.device_ids_array_ptr = (uint64_t)object->mapped_device_id_array;
		args.n_devices = object->mapped_device_id_array_size /
			sizeof(uint32_t);
	} else {
		/*
		 * When unmap exits here it should return failing error code as the user tried to
		 * unmap already unmapped buffer. Currently we returns success as KFDTEST and RT
		 * need to deploy the change on there side before thunk fails on this case.
		 */
		ret = 0;
		goto out;
	}

	print_device_id_array((void *)args.device_ids_array_ptr,
			      args.n_devices * sizeof(uint32_t));

	if (hsakmt_enable_drm && is_supported_on_drm(object->alloc_flags)) {
			// For DRM, need to iterate over all devices in array as ioctl
			// call maps only one at a time.
			uint32_t *device_ids = (uint32_t *) args.device_ids_array_ptr;
			for (i = 0; i < args.n_devices; i++) {
						int32_t drm_index = fmm_get_drm_index(fmm_ctx, device_ids[i]);
						if (drm_index >= 0) {
								amdgpu_device_handle device_handle = fmm_ctx->amdgpu_handle[drm_index];
								syncobj_point_t *ptu_syncobj = &(drm_ptu_syncobj[drm_index]);

								if (device_handle) {
										/* Use cross-device BO if one was
										 * created during map */
										amdgpu_bo_handle xdev_bo = NULL;
										if (object->cross_dev_bos &&
										    (uint32_t)drm_index < object->cross_dev_bos_count)
											xdev_bo = object->cross_dev_bos[drm_index];

										for (j = 0; j < object->handle_num; j++) {
												uint64_t va_addr = ((uint64_t) address) + j * BIGGEST_SINGLE_BUF_SIZE;
												uint64_t va_size = BIGGEST_SINGLE_BUF_SIZE;

												// adjust size in last iteration if not a multiple of BIGGEST_SINGLE_BUF_SIZE
												if (j == (object->handle_num - 1)) {
														uint64_t va_size_leftover = object->size % BIGGEST_SINGLE_BUF_SIZE;
														if (va_size_leftover > 0)
																va_size = va_size_leftover;
												}

												amdgpu_bo_handle unmap_bo = xdev_bo ? xdev_bo : object->handles[j].drm;
												tmp_ret = amdgpu_bo_va_op_raw2(device_handle, unmap_bo,
																		0, va_size, va_addr, 0, AMDGPU_VA_OP_UNMAP,
																		ptu_syncobj->handle, get_next_ptu_sync_point(ptu_syncobj), 0, 0);
												if (tmp_ret)
														ret = tmp_ret;
										}
										/* Free the cross-device BO */
										if (xdev_bo) {
											amdgpu_bo_free(xdev_bo);
											object->cross_dev_bos[drm_index] = NULL;
										}
								} else {
										pr_err("Failed to get device handle for gpu_id %u!\n", device_ids[i]);
										ret = -1;
								}
						} else {
								pr_err("Failed to get drm node for gpu_id %u!\n", device_ids[i]);
								ret = -1;
						}
				}

				if (sync_ptu_updates(fmm_ctx, device_ids, args.n_devices) != HSAKMT_STATUS_SUCCESS)
					ret = -1;

	} else {
		for (i = 0; i < object->handle_num; i++) {
			args.handle = object->handles[i].kfd;
			args.n_success = 0;

			tmp_ret = hsakmt_ioctl(ctx->fd, AMDKFD_IOC_UNMAP_MEMORY_FROM_GPU, &args);
			if (tmp_ret)
				ret = tmp_ret;
		}
	}

	if (!ret) {
		remove_device_ids_from_mapped_array(object,
				(uint32_t *)args.device_ids_array_ptr,
				args.n_success * sizeof(uint32_t));

		if (object->mapped_node_id_array)
			free(object->mapped_node_id_array);
		object->mapped_node_id_array = NULL;
		object->mapping_count = 0;
	}
out:
	if (!obj)
		pthread_mutex_unlock(&aperture->fmm_mutex);
	return ret;
}

static int _fmm_unmap_from_gpu_scratch(HsaKFDContext *ctx,
				       uint32_t gpu_id,
				       manageable_aperture_t *aperture,
				       void *address)
{
	int32_t gpu_mem_id;
	vm_object_t *object;
	struct kfd_ioctl_unmap_memory_from_gpu_args args = {0};
	int ret;
	struct hsa_kfd_fmm_context *fmm_ctx = ctx->fmm_context;

	/* Retrieve gpu_mem id according to gpu_id */
	gpu_mem_id = gpu_mem_find_by_gpu_id(fmm_ctx, gpu_id);
	if (gpu_mem_id < 0)
		return -1;

	if (!hsakmt_is_dgpu)
		return 0; /* Nothing to do on APU */

	pthread_mutex_lock(&aperture->fmm_mutex);

	/* Find the object to retrieve the handle and size */
	object = vm_find_object_by_address(aperture, address, 0);
	if (!object) {
		ret = -EINVAL;
		goto err;
	}

	if (!object->mapped_device_id_array ||
			object->mapped_device_id_array_size == 0) {
		pthread_mutex_unlock(&aperture->fmm_mutex);
		return 0;
	}

	/* unmap from GPU */
	args.handle = object->handles[0].kfd;
	args.device_ids_array_ptr = (uint64_t)object->mapped_device_id_array;
	args.n_devices = object->mapped_device_id_array_size / sizeof(uint32_t);
	args.n_success = 0;
	ret = hsakmt_ioctl(ctx->fd, AMDKFD_IOC_UNMAP_MEMORY_FROM_GPU, &args);

	/* unmap from CPU while keeping the address space reserved */
	mmap(address, object->size, PROT_NONE,
	     MAP_ANONYMOUS | MAP_NORESERVE | MAP_PRIVATE | MAP_FIXED,
	     -1, 0);

	remove_device_ids_from_mapped_array(object,
			(uint32_t *)args.device_ids_array_ptr,
			args.n_success * sizeof(uint32_t));

	if (object->mapped_node_id_array)
		free(object->mapped_node_id_array);
	object->mapped_node_id_array = NULL;

	if (ret)
		goto err;

	pthread_mutex_unlock(&aperture->fmm_mutex);

	/* free object in scratch backing aperture */
	return __fmm_release(ctx, object, aperture);

err:
	pthread_mutex_unlock(&aperture->fmm_mutex);
	return ret;
}

int hsakmt_fmm_unmap_from_gpu(HsaKFDContext *ctx, void *address)
{
	manageable_aperture_t *aperture;
	vm_object_t *object;
	int ret;
	gpu_mem_t *gpu_mem_ptr = NULL;
	struct hsa_kfd_fmm_context *fmm_ctx = ctx->fmm_context;

	/* Special handling for scratch memory */
	gpu_mem_ptr = fmm_is_scratch_aperture(fmm_ctx, address);
	if (gpu_mem_ptr) {
		return _fmm_unmap_from_gpu_scratch(ctx,
					    gpu_mem_ptr->gpu_id,
					    &gpu_mem_ptr->scratch_physical,
					    address);
	}

	object = vm_find_object(fmm_ctx, address, 0, &aperture);
	if (!object)
		/* On APUs GPU unmapping of system memory is a no-op */
		return (!hsakmt_is_dgpu || ctx->hsakmt_is_svm_api_supported) ? 0 : -EINVAL;
	/* Successful vm_find_object returns with the aperture locked */

	if (aperture == &fmm_ctx->cpuvm_aperture)
		/* On APUs GPU unmapping of system memory is a no-op */
		ret = 0;
	else if (object->is_svm_paged)
		ret = fmm_unmap_mem_svm_api(ctx, object->start, object->size,
					    fmm_ctx->all_gpu_id_array,
					    fmm_ctx->all_gpu_id_array_size / sizeof(uint32_t))
			== HSAKMT_STATUS_SUCCESS ? 0 : -EINVAL;
	else
		ret = _fmm_unmap_from_gpu(ctx, aperture, address, NULL, 0, object);

	pthread_mutex_unlock(&aperture->fmm_mutex);

	return ret;
}

/*
 * Get memory @handle [OUT] for a given @address [IN]
 *  @size_offset [IN/OUT] If specified, then address can in fact be a range.
 *  And size_offset [IN] is provided to validate that [offset of address] +
 *  @size_offset [IN] is within the range of the object. If within range,
 *  then @size_offset [OUT] is set to the offset of the address from the
 *  base of the object.
 *
 * Returns true if the handle is found, false otherwise.
 */
bool hsakmt_fmm_get_handle(HsaKFDContext *ctx,
						 void *address, uint64_t *handle, uint64_t *size_offset)
{
	uint32_t i;
	manageable_aperture_t *aperture = NULL;
	vm_object_t *object;
	bool found = false;
	struct hsa_kfd_fmm_context *fmm_ctx = ctx->fmm_context;

	/* Find the aperture the requested address belongs to */
	for (i = 0; i < fmm_ctx->gpu_mem_count; i++) {
		if (fmm_ctx->gpu_mem[i].gpu_id == NON_VALID_GPU_ID)
			continue;

		if ((address >= fmm_ctx->gpu_mem[i].gpuvm_aperture.base) &&
			(address <= fmm_ctx->gpu_mem[i].gpuvm_aperture.limit)) {
			aperture = &fmm_ctx->gpu_mem[i].gpuvm_aperture;
			break;
		}
	}

	if (!aperture) {
		if ((address >= fmm_ctx->svm.dgpu_aperture->base) &&
			(address <= fmm_ctx->svm.dgpu_aperture->limit)) {
			aperture = fmm_ctx->svm.dgpu_aperture;
		} else if ((address >= fmm_ctx->svm.dgpu_alt_aperture->base) &&
			(address <= fmm_ctx->svm.dgpu_alt_aperture->limit)) {
			aperture = fmm_ctx->svm.dgpu_alt_aperture;
		}
	}

	if (!aperture)
		return false;

	pthread_mutex_lock(&aperture->fmm_mutex);
	/* Find the object to retrieve the handle */
	if (!size_offset)
		object = vm_find_object_by_address(aperture, address, 0);
	else
		object = vm_find_object_by_address_range(aperture, address);
	if (object && handle) {
		*handle = object->handles[0].kfd;
		found = true;
		if (size_offset) {
			/* If size_offset is set, then validate if address + size
			 * is within range. If within range then return offset
			 * of the address from base */
			HSAuint64 offset = VOID_PTRS_SUB(address, object->start);

			if (offset + *size_offset > object->size)
				found = false;
			else
				*size_offset = offset;

		}
	}
	pthread_mutex_unlock(&aperture->fmm_mutex);


	return found;
}

static HSAKMT_STATUS fmm_register_user_memory(HsaKFDContext *ctx,
						void *addr,
						HSAuint64 size,
						vm_object_t **obj_ret,
						HsaMemFlags flags)
{
	HSAuint32 page_offset = (HSAuint64)addr & (PAGE_SIZE-1);
	HSAuint64 aligned_addr = (HSAuint64)addr - page_offset;
	HSAuint64 aligned_size = PAGE_ALIGN_UP(page_offset + size);
	void *svm_addr;
	HSAuint32 gpu_id;
	vm_object_t *obj, *exist_obj;
	alloc_flags_t alloc_flags = { .domain = ALLOC_DOMAIN_USERMEM, .mflags = {{{0}}} };
	struct hsa_kfd_fmm_context *fmm_ctx = ctx->fmm_context;
	manageable_aperture_t *aperture = fmm_ctx->svm.dgpu_aperture;
	/* Find first GPU for creating the userptr BO */
	if (!fmm_ctx->first_gpu_mem)
		return HSAKMT_STATUS_ERROR;

	gpu_id = fmm_ctx->first_gpu_mem->gpu_id;

	/* Optionally check that the CPU mapping is valid */
	if (fmm_ctx->svm.check_userptr)
		fmm_check_user_memory(addr, size);

	/* Allocate BO, userptr address is passed in mmap_offset */
	alloc_flags.mflags.ui32.CoarseGrain = flags.ui32.CoarseGrain;
	alloc_flags.mflags.ui32.ExtendedCoherent = flags.ui32.ExtendedCoherent;
	svm_addr = __fmm_allocate_device(ctx, gpu_id, NULL, aligned_size, aperture,
					&aligned_addr, alloc_flags,
					0,
					&obj);
	if (!svm_addr)
		return HSAKMT_STATUS_ERROR;

	if (!obj)
		return HSAKMT_STATUS_ERROR;

	pthread_mutex_lock(&aperture->fmm_mutex);

	/* catch the race condition where some other thread added the userptr
	 * object already after the vm_find_object.
	 */
	exist_obj = vm_find_object_by_userptr(aperture, addr, size);
	if (exist_obj) {
		++exist_obj->registration_count;
	} else {
		uint64_t extent;

		obj->userptr = addr;
		hsakmt_gpuid_to_nodeid(ctx, gpu_id, &obj->node_id);
		obj->userptr_size = size;
		obj->registration_count = 1;
		obj->user_node.key = rbtree_key((unsigned long)addr, size);
		hsakmt_rbtree_insert(&aperture->user_tree, &obj->user_node);
		extent = userptr_page_extent(obj);
		if (extent > aperture->userptr_max_extent)
			aperture->userptr_max_extent = extent;
	}
	pthread_mutex_unlock(&aperture->fmm_mutex);

	if (exist_obj)
		__fmm_release(ctx, obj, aperture);

	if (obj_ret)
		*obj_ret = exist_obj ? exist_obj : obj;
	return HSAKMT_STATUS_SUCCESS;
}

HSAKMT_STATUS hsakmt_fmm_register_memory(HsaKFDContext *ctx,
				  void *address, uint64_t size_in_bytes,
				  uint32_t *gpu_id_array,
				  uint32_t gpu_id_array_size,
				  HsaMemFlags flags)
{
	manageable_aperture_t *aperture = NULL;
	vm_object_t *object = NULL;
	HSAKMT_STATUS ret;
	struct hsa_kfd_fmm_context *fmm_ctx = ctx->fmm_context;

	if (gpu_id_array_size > 0 && !gpu_id_array)
		return HSAKMT_STATUS_INVALID_PARAMETER;

	if (flags.ui32.CoarseGrain && flags.ui32.ExtendedCoherent)
		return HSAKMT_STATUS_INVALID_PARAMETER;

	object = vm_find_object(fmm_ctx, address, size_in_bytes, &aperture);
	if (!object) {
		if (!hsakmt_is_dgpu)
			/* System memory registration on APUs is a no-op */
			return HSAKMT_STATUS_SUCCESS;

		/* Register a new user ptr */
		if (ctx->hsakmt_is_svm_api_supported) {
			ret = fmm_register_mem_svm_api(ctx, address, size_in_bytes, flags);
			if (ret == HSAKMT_STATUS_SUCCESS)
				return ret;
			pr_debug("SVM failed, falling back to old registration\n");
		}
		ret = fmm_register_user_memory(ctx, address, size_in_bytes, &object, flags);

		if (ret != HSAKMT_STATUS_SUCCESS)
			return ret;
		if (gpu_id_array_size == 0)
			return HSAKMT_STATUS_SUCCESS;
		aperture = fmm_ctx->svm.dgpu_aperture;
		pthread_mutex_lock(&aperture->fmm_mutex);
		/* fall through for registered device ID array setup */
	} else if (object->userptr) {
		/* Update an existing userptr */
		++object->registration_count;
	} else {
		/* Not a userptr when we are expecting one */
		pthread_mutex_unlock(&aperture->fmm_mutex);
		return HSAKMT_STATUS_INVALID_HANDLE;
	}
	/* Successful vm_find_object returns with aperture locked */

	if (object->registered_device_id_array_size > 0) {
		/* Multiple registration is allowed, but not changing nodes */
		if ((gpu_id_array_size != object->registered_device_id_array_size)
			|| memcmp(object->registered_device_id_array,
					gpu_id_array, gpu_id_array_size)) {
			pr_err("Cannot change nodes in a registered addr.\n");
			pthread_mutex_unlock(&aperture->fmm_mutex);
			return HSAKMT_STATUS_MEMORY_ALREADY_REGISTERED;
		} else {
			/* Delete the new array, keep the existing one. */
			if (gpu_id_array)
				free(gpu_id_array);

			pthread_mutex_unlock(&aperture->fmm_mutex);
			return HSAKMT_STATUS_SUCCESS;
		}
	}

	if (gpu_id_array_size > 0) {
		object->registered_device_id_array = gpu_id_array;
		object->registered_device_id_array_size = gpu_id_array_size;
		/* Registration of object changed. Lifecycle of object->
		 * registered_node_id_array terminates here. Free old one
		 * and re-allocate on next query
		 */
		if (object->registered_node_id_array) {
			free(object->registered_node_id_array);
			object->registered_node_id_array = NULL;
		}
	}

	pthread_mutex_unlock(&aperture->fmm_mutex);
	return HSAKMT_STATUS_SUCCESS;
}

#define GRAPHICS_METADATA_DEFAULT_SIZE 64
HSAKMT_STATUS hsakmt_fmm_register_graphics_handle(HsaKFDContext *ctx,
					   HSAuint64 GraphicsResourceHandle,
					   HsaGraphicsResourceInfo *GraphicsResourceInfo,
					   uint32_t *gpu_id_array,
					   uint32_t gpu_id_array_size,
					   HSA_REGISTER_MEM_FLAGS RegisterFlags)
{
	struct kfd_ioctl_get_dmabuf_info_args infoArgs = {0};
	struct kfd_ioctl_import_dmabuf_args importArgs = {0};
	struct kfd_ioctl_free_memory_of_gpu_args freeArgs = {0};
	manageable_aperture_t *aperture;
	HsaMemFlags mflags;
	bo_handle_t handle;
	vm_object_t *obj;
	void *metadata;
	void *mem = NULL, *aperture_base = NULL;
	int32_t gpu_mem_id;
	int r;
	HSAKMT_STATUS status = HSAKMT_STATUS_ERROR;
	static const uint64_t IMAGE_ALIGN = 256*1024;
	struct hsa_kfd_fmm_context *fmm_ctx = ctx->fmm_context;

	if (gpu_id_array_size > 0 && !gpu_id_array)
		return HSAKMT_STATUS_INVALID_PARAMETER;

	/* DRM import path: use hsaKmtHandleImport instead of KFD ioctls */
	if (hsakmt_enable_drm) {
		HsaHandleImportDesc import_desc = {0};
		HsaHandleImportResult import_res = {0};
		HsaHandleImportFlags import_flags = {0};
		amdgpu_device_handle dev;
		uint32_t gpu_id;

		/* Resolve the GPU and device handle first */
		gpu_id = fmm_ctx->first_gpu_mem ? fmm_ctx->first_gpu_mem->gpu_id : 0;
		if (gpu_id_array && gpu_id_array_size > 0)
			gpu_id = gpu_id_array[0];

		gpu_mem_id = gpu_mem_find_by_gpu_id(fmm_ctx, gpu_id);
		if (gpu_mem_id < 0)
			return HSAKMT_STATUS_ERROR;

		dev = fmm_get_amdgpu_device_handle(fmm_ctx, gpu_id);
		if (!dev) {
			pr_err("DRM import: no device handle for gpu_id 0x%x\n", gpu_id);
			return HSAKMT_STATUS_ERROR;
		}

		/* Import the dmabuf using hsaKmtHandleImport */
		import_desc.type = HSA_EXTERNAL_HANDLE_DMA_BUF;
		import_desc.dmabuf_fd = (int)GraphicsResourceHandle;
		import_desc.device_handle = dev;

		status = hsaKmtHandleImport(&import_desc, &import_res, &import_flags);
		if (status != HSAKMT_STATUS_SUCCESS) {
			pr_err("DRM dmabuf import failed: %d\n", status);
			return status;
		}

		/* Cast buf_handle back to amdgpu_bo_handle for DRM operations */
		amdgpu_bo_handle bo_handle = (amdgpu_bo_handle)import_res.buf_handle;

		/* Query BO info to get memory attributes (coherency flags, etc.) */
		struct amdgpu_bo_info bo_info = {0};
		r = amdgpu_bo_query_info(bo_handle, &bo_info);
		if (r) {
			pr_err("DRM bo_query_info failed: %d\n", r);
			amdgpu_bo_free(bo_handle);
			return HSAKMT_STATUS_ERROR;
		}

		/* Choose aperture */
		if (!gpu_id_array && gpu_id_array_size == 0 && !RegisterFlags.ui32.requiresVAddr) {
			aperture = &fmm_ctx->mem_handle_aperture;
		} else if (hsakmt_topology_is_svm_needed(fmm_ctx->gpu_mem[gpu_mem_id].EngineId)) {
			aperture = fmm_ctx->svm.dgpu_aperture;
		} else {
			aperture = &fmm_ctx->gpu_mem[gpu_mem_id].gpuvm_aperture;
			aperture_base = aperture->base;
		}
		if (!aperture_is_valid(aperture->base, aperture->limit)) {
			amdgpu_bo_free(bo_handle);
			return HSAKMT_STATUS_ERROR;
		}

		/* Allocate VA range */
		pthread_mutex_lock(&aperture->fmm_mutex);
		mem = aperture_allocate_area_aligned(aperture, NULL,
						     import_res.alloc_size, IMAGE_ALIGN);
		if (!mem) {
			pthread_mutex_unlock(&aperture->fmm_mutex);
			amdgpu_bo_free(bo_handle);
			return HSAKMT_STATUS_NO_MEMORY;
		}

		/* Track the imported BO
		 * Note: We do NOT map the BO here. Mapping will be done later via
		 * MakeMemoryResident -> hsaKmtMapMemoryToGPUNodes -> _fmm_map_to_gpu_drm,
		 * matching the KFD path behavior where AMDKFD_IOC_IMPORT_DMABUF only
		 * imports without mapping.
		 */
		mflags.Value = 0;
		/* Derive coherency from DRM BO flags (similar to fmm_translate_ioc_to_hsa_flags).
		 * AMDGPU_GEM_CREATE_COHERENT (bit 13) means fine-grain coherent.
		 * If not set, the BO is non-coherent (coarse-grain).
		 * AMDGPU_GEM_CREATE_UNCACHED (bit 14) is also coherent.
		 * AMDGPU_GEM_CREATE_EXT_COHERENT (bit 15) means extended coherent.
		 */
		if (!(bo_info.alloc_flags & AMDGPU_GEM_CREATE_COHERENT) &&
		    !(bo_info.alloc_flags & AMDGPU_GEM_CREATE_UNCACHED))
			mflags.ui32.CoarseGrain = 1;
		if (bo_info.alloc_flags & AMDGPU_GEM_CREATE_EXT_COHERENT)
			mflags.ui32.ExtendedCoherent = 1;

		/* Derive domain from BO preferred heap for is_supported_on_drm check */
		alloc_flags_t alloc_flags = {0};
		alloc_flags.mflags = mflags;
		if (bo_info.preferred_heap & AMDGPU_GEM_DOMAIN_VRAM)
			alloc_flags.domain = ALLOC_DOMAIN_VRAM;
		else if (bo_info.preferred_heap & AMDGPU_GEM_DOMAIN_GTT)
			alloc_flags.domain = ALLOC_DOMAIN_SYSTEM;
		else
			alloc_flags.domain = ALLOC_DOMAIN_SYSTEM; /* Default to system */

		handle.drm = bo_handle;
		obj = aperture_allocate_object(aperture, mem, handle,
					       import_res.alloc_size, mflags);
		if (!obj) {
			pthread_mutex_unlock(&aperture->fmm_mutex);
			aperture_release_area(aperture, mem, import_res.alloc_size);
			amdgpu_bo_free(bo_handle);
			return HSAKMT_STATUS_NO_MEMORY;
		}
		/* Set the domain so is_supported_on_drm() returns true for mapping */
		obj->alloc_flags = alloc_flags;
		obj->registered_device_id_array = gpu_id_array;
		obj->registered_device_id_array_size = gpu_id_array_size;
		hsakmt_gpuid_to_nodeid(ctx, gpu_id, &obj->node_id);
		pthread_mutex_unlock(&aperture->fmm_mutex);

		GraphicsResourceInfo->MemoryAddress = mem;
		GraphicsResourceInfo->SizeInBytes = import_res.alloc_size;
		GraphicsResourceInfo->Metadata = NULL;
		GraphicsResourceInfo->MetadataSizeInBytes = 0;
		hsakmt_gpuid_to_nodeid(ctx, gpu_id, &GraphicsResourceInfo->NodeId);

		return HSAKMT_STATUS_SUCCESS;
	}

	/* KFD import path (original) */
	infoArgs.dmabuf_fd = GraphicsResourceHandle;
	infoArgs.metadata_size = GRAPHICS_METADATA_DEFAULT_SIZE;
	metadata = calloc(infoArgs.metadata_size, 1);
	if (!metadata)
		return HSAKMT_STATUS_NO_MEMORY;
	infoArgs.metadata_ptr = (uint64_t)metadata;
	r = hsakmt_ioctl(ctx->fd, AMDKFD_IOC_GET_DMABUF_INFO, (void *)&infoArgs);
	if (r && infoArgs.metadata_size > GRAPHICS_METADATA_DEFAULT_SIZE) {
		/* Try again with bigger metadata */
		free(metadata);
		metadata = calloc(infoArgs.metadata_size, 1);
		if (!metadata)
			return HSAKMT_STATUS_NO_MEMORY;
		infoArgs.metadata_ptr = (uint64_t)metadata;
		r = hsakmt_ioctl(ctx->fd, AMDKFD_IOC_GET_DMABUF_INFO, (void *)&infoArgs);
	}

	if (r)
		goto error_free_metadata;

	/* Choose aperture based on GPU and allocate virtual address */
	gpu_mem_id = gpu_mem_find_by_gpu_id(fmm_ctx, infoArgs.gpu_id);
	if (gpu_mem_id < 0)
		goto error_free_metadata;

	/* import DMA buffer without VA assigned */
	if (!gpu_id_array && gpu_id_array_size == 0 && !RegisterFlags.ui32.requiresVAddr) {
		aperture = &fmm_ctx->mem_handle_aperture;
	} else if (hsakmt_topology_is_svm_needed(fmm_ctx->gpu_mem[gpu_mem_id].EngineId)) {
		aperture = fmm_ctx->svm.dgpu_aperture;
	} else {
		aperture = &fmm_ctx->gpu_mem[gpu_mem_id].gpuvm_aperture;
		aperture_base = aperture->base;
	}
	if (!aperture_is_valid(aperture->base, aperture->limit))
		goto error_free_metadata;
	pthread_mutex_lock(&aperture->fmm_mutex);
	mem = aperture_reserve_area(ctx, aperture, NULL, infoArgs.size,
					     IMAGE_ALIGN);
	if (!mem) {
		pthread_mutex_unlock(&aperture->fmm_mutex);
		goto error_free_metadata;
	}

	/* Import DMA buffer */
	if (aperture == &fmm_ctx->mem_handle_aperture)
		importArgs.va_addr = 0;
	else
		importArgs.va_addr = VOID_PTRS_SUB(mem, aperture_base);

	importArgs.gpu_id = infoArgs.gpu_id;
	importArgs.dmabuf_fd = GraphicsResourceHandle;
	r = hsakmt_ioctl(ctx->fd, AMDKFD_IOC_IMPORT_DMABUF, (void *)&importArgs);
	if (r) {
		pthread_mutex_unlock(&aperture->fmm_mutex);
		goto error_release_aperture;
	}

	/* Atomically update and register the object */
	mflags = fmm_translate_ioc_to_hsa_flags(infoArgs.flags);
	mflags.ui32.CoarseGrain = 1;
	handle.kfd = importArgs.handle;
	obj = aperture_allocate_object(aperture, mem, handle,
				       infoArgs.size, mflags);
	if (obj) {
		obj->metadata = metadata;
		obj->registered_device_id_array = gpu_id_array;
		obj->registered_device_id_array_size = gpu_id_array_size;
		hsakmt_gpuid_to_nodeid(ctx, infoArgs.gpu_id, &obj->node_id);
	}
	pthread_mutex_unlock(&aperture->fmm_mutex);
	if (!obj)
		goto error_release_buffer;

	GraphicsResourceInfo->MemoryAddress = mem;
	GraphicsResourceInfo->SizeInBytes = infoArgs.size;
	GraphicsResourceInfo->Metadata = (void *)(unsigned long)infoArgs.metadata_ptr;
	GraphicsResourceInfo->MetadataSizeInBytes = infoArgs.metadata_size;
	hsakmt_gpuid_to_nodeid(ctx, infoArgs.gpu_id, &GraphicsResourceInfo->NodeId);

	return HSAKMT_STATUS_SUCCESS;

error_release_buffer:
	freeArgs.handle = importArgs.handle;
	if (hsakmt_ioctl(ctx->fd, AMDKFD_IOC_FREE_MEMORY_OF_GPU, &freeArgs) != 0) {
		/* Handle error if memory is not freed properly */
		pr_err("Failed to free GPU memory\n");
	}
error_release_aperture:
	aperture_release_area(aperture, mem, infoArgs.size);
error_free_metadata:
	free(metadata);

	return status;
}

HSAKMT_STATUS hsakmt_fmm_export_dma_buf_fd(HsaKFDContext *ctx,
				    void *MemoryAddress,
				    HSAuint64 MemorySizeInBytes,
				    int *DMABufFd,
				    HSAuint64 *Offset)
{
	struct kfd_ioctl_export_dmabuf_args exportArgs = {0};
	manageable_aperture_t *aperture;
	HsaApertureInfo ApeInfo;
	vm_object_t *obj;
	HSAuint64 offset;
	bool export_use_drm = false;
	amdgpu_bo_handle export_drm_bo = NULL;
	int r;
	struct hsa_kfd_fmm_context *fmm_ctx = ctx->fmm_context;

	aperture = fmm_find_aperture(fmm_ctx, MemoryAddress, &ApeInfo);
	if (!aperture)
		return HSAKMT_STATUS_INVALID_PARAMETER;

	pthread_mutex_lock(&aperture->fmm_mutex);
	obj = vm_find_object_by_address_range(aperture, MemoryAddress);
	if (obj) {
		offset = VOID_PTRS_SUB(MemoryAddress, obj->start);
		if (offset + MemorySizeInBytes <= obj->size) {
			/* DRM-allocated BOs have no valid KFD handle for the KFD
			 * export ioctl; export them through libdrm instead so the
			 * unified interface (hsakmt_enable_drm) works. Guard on a
			 * non-NULL DRM handle: some VRAM-domain BOs fall back to the
			 * KFD alloc path (e.g. contiguous VRAM, which the kernel
			 * rejects from userspace DRM BOs) and thus have no DRM handle;
			 * those must use the KFD export ioctl below to avoid passing
			 * NULL to amdgpu_bo_export().
			 */
			if (hsakmt_enable_drm &&
			    is_supported_on_drm(obj->alloc_flags) &&
			    obj->handles[0].drm) {
				export_use_drm = true;
				export_drm_bo = obj->handles[0].drm;
			} else {
				exportArgs.handle = obj->handles[0].kfd;
				exportArgs.flags = O_CLOEXEC;
				exportArgs.dmabuf_fd = 0;
			}
		} else {
			obj = NULL;
		}
	}
	pthread_mutex_unlock(&aperture->fmm_mutex);
	if (!obj)
		return HSAKMT_STATUS_INVALID_PARAMETER;

	if (export_use_drm) {
		uint32_t drm_dmabuf_fd = 0;

		if (amdgpu_bo_export(export_drm_bo,
				     amdgpu_bo_handle_type_dma_buf_fd,
				     &drm_dmabuf_fd) != 0)
			return HSAKMT_STATUS_ERROR;

		*DMABufFd = (int)drm_dmabuf_fd;
		*Offset = offset;
		return HSAKMT_STATUS_SUCCESS;
	}

	r = hsakmt_ioctl(ctx->fd, AMDKFD_IOC_EXPORT_DMABUF, (void *)&exportArgs);
	if (r)
		return HSAKMT_STATUS_ERROR;

	*DMABufFd = exportArgs.dmabuf_fd;
	*Offset = offset;

	return HSAKMT_STATUS_SUCCESS;
}

HSAKMT_STATUS hsakmt_fmm_share_memory(HsaKFDContext *ctx,
				void *MemoryAddress,
				HSAuint64 SizeInBytes,
				HsaSharedMemoryHandle *SharedMemoryHandle)
{
	int r = 0;
	HSAuint32 gpu_id = 0;
	vm_object_t *obj = NULL;
	manageable_aperture_t *aperture = NULL;
	struct kfd_ioctl_ipc_export_handle_args exportArgs = {0};
	HsaApertureInfo ApeInfo;
	HsaSharedMemoryStruct *SharedMemoryStruct =
		to_hsa_shared_memory_struct(SharedMemoryHandle);
	struct hsa_kfd_fmm_context *fmm_ctx = ctx->fmm_context;

	if (SizeInBytes >= (1ULL << ((sizeof(HSAuint32) * 8) + PAGE_SHIFT)))
		return HSAKMT_STATUS_INVALID_PARAMETER;

	aperture = fmm_find_aperture(fmm_ctx, MemoryAddress, &ApeInfo);
	if (!aperture)
		return HSAKMT_STATUS_INVALID_PARAMETER;

	pthread_mutex_lock(&aperture->fmm_mutex);
	obj = vm_find_object_by_address(aperture, MemoryAddress, 0);
	pthread_mutex_unlock(&aperture->fmm_mutex);
	if (!obj)
		return HSAKMT_STATUS_INVALID_PARAMETER;

	r = hsakmt_validate_nodeid(ctx, obj->node_id, &gpu_id);
	if (r != HSAKMT_STATUS_SUCCESS)
		return r;
	if (!gpu_id && hsakmt_is_dgpu) {
		/* Sharing non paged system memory. Use first GPU which was
		 * used during allocation. See fmm_allocate_host_gpu()
		 */
		if (!fmm_ctx->first_gpu_mem)
			return HSAKMT_STATUS_ERROR;

		gpu_id = fmm_ctx->first_gpu_mem->gpu_id;
	}
	exportArgs.handle = obj->handles[0].kfd;
	exportArgs.gpu_id = gpu_id;
	exportArgs.flags = obj->alloc_flags.mflags.Value;

	r = hsakmt_ioctl(ctx->fd, AMDKFD_IOC_IPC_EXPORT_HANDLE, (void *)&exportArgs);
	if (r)
		return HSAKMT_STATUS_ERROR;

	memcpy(SharedMemoryStruct->ShareHandle, exportArgs.share_handle,
			sizeof(SharedMemoryStruct->ShareHandle));
	SharedMemoryStruct->ApeInfo = ApeInfo;
	SharedMemoryStruct->SizeInPages = (HSAuint32) (SizeInBytes >> PAGE_SHIFT);
	SharedMemoryStruct->ExportGpuId = gpu_id;

	return HSAKMT_STATUS_SUCCESS;
}

HSAKMT_STATUS hsakmt_fmm_register_shared_memory(HsaKFDContext *ctx,
						const HsaSharedMemoryHandle *SharedMemoryHandle,
						HSAuint64 *SizeInBytes,
						void **MemoryAddress,
						uint32_t *gpu_id_array,
						uint32_t gpu_id_array_size)
{
	int r = 0;
	HSAKMT_STATUS err = HSAKMT_STATUS_ERROR;
	vm_object_t *obj = NULL;
	void *reservedMem = NULL;
	manageable_aperture_t *aperture;
	struct kfd_ioctl_ipc_import_handle_args importArgs = {0};
	struct kfd_ioctl_free_memory_of_gpu_args freeArgs = {0};
	const HsaSharedMemoryStruct *SharedMemoryStruct =
		to_const_hsa_shared_memory_struct(SharedMemoryHandle);
	HSAuint64 SizeInPages = SharedMemoryStruct->SizeInPages;
	HSAuint64 SizeInBytesCalc;
	HsaMemFlags mflags;
	struct hsa_kfd_fmm_context *fmm_ctx = ctx->fmm_context;
	bo_handle_t handle;

	SizeInBytesCalc = SizeInPages << PAGE_SHIFT;

	if (SizeInPages == 0) {
		pr_err("IPC import: size cannot be zero\n");
		return HSAKMT_STATUS_INVALID_PARAMETER;
	}

	if (gpu_id_array_size > 0 && !gpu_id_array)
		return HSAKMT_STATUS_INVALID_PARAMETER;

	memcpy(importArgs.share_handle, SharedMemoryStruct->ShareHandle,
			sizeof(importArgs.share_handle));
	importArgs.gpu_id = SharedMemoryStruct->ExportGpuId;

	aperture = fmm_get_aperture(fmm_ctx, SharedMemoryStruct->ApeInfo);
	if (!aperture)
		return HSAKMT_STATUS_INVALID_PARAMETER;

	HSAuint64 aperture_size = VOID_PTRS_SUB(aperture->limit, aperture->base) + 1;
	if (SizeInBytesCalc > aperture_size) {
		pr_err("IPC import: size 0x%llx exceeds aperture range 0x%llx\n",
				(unsigned long long)SizeInBytesCalc,
		(unsigned long long)aperture_size);
		return HSAKMT_STATUS_INVALID_PARAMETER;
	}

	pthread_mutex_lock(&aperture->fmm_mutex);
	reservedMem = aperture_reserve_area(ctx, aperture, NULL,
			(SizeInPages << PAGE_SHIFT), 0);
	if (!reservedMem) {
		err = HSAKMT_STATUS_NO_MEMORY;
		goto err_free_buffer;
	}

	importArgs.va_addr = (uint64_t)reservedMem;
	r = hsakmt_ioctl(ctx->fd, AMDKFD_IOC_IPC_IMPORT_HANDLE, (void *)&importArgs);
	if (r) {
		err = HSAKMT_STATUS_ERROR;
		goto err_import;
	}

	mflags.Value = importArgs.flags;
	handle.kfd = importArgs.handle;
	obj = aperture_allocate_object(aperture, reservedMem, handle,
			(SizeInPages << PAGE_SHIFT), mflags);
	if (!obj) {
		err = HSAKMT_STATUS_NO_MEMORY;
		goto err_free_mem;
	}

	if (importArgs.mmap_offset) {
		int32_t gpu_mem_id = gpu_mem_find_by_gpu_id(fmm_ctx, importArgs.gpu_id);
		void *ret;

		if (gpu_mem_id < 0) {
			vm_remove_object(aperture, obj);
			aperture_release_area(aperture, reservedMem,
					(SizeInPages << PAGE_SHIFT));
			err = HSAKMT_STATUS_ERROR;
			goto err_free_mem;
		}
		obj->node_id = fmm_ctx->gpu_mem[gpu_mem_id].node_id;
		pthread_mutex_unlock(&aperture->fmm_mutex);

		ret = fmm_map_to_cpu(reservedMem, (SizeInPages << PAGE_SHIFT),
				true, fmm_ctx->gpu_mem[gpu_mem_id].drm_render_fd,
				importArgs.mmap_offset);

		if (ret == MAP_FAILED) {
			pthread_mutex_lock(&aperture->fmm_mutex);
			vm_remove_object(aperture, obj);
			aperture_release_area(aperture, reservedMem,
					(SizeInPages << PAGE_SHIFT));
			err = HSAKMT_STATUS_ERROR;
			goto err_free_mem_handle;
		}
	} else {
		pthread_mutex_unlock(&aperture->fmm_mutex);
	}

	*MemoryAddress = reservedMem;
	*SizeInBytes = (SizeInPages << PAGE_SHIFT);

	if (gpu_id_array_size > 0) {
		obj->registered_device_id_array = gpu_id_array;
		obj->registered_device_id_array_size = gpu_id_array_size;
	}
	obj->is_imported_kfd_bo = true;

	return HSAKMT_STATUS_SUCCESS;
err_free_mem_handle:
	freeArgs.handle = importArgs.handle;
	if (hsakmt_ioctl(ctx->fd, AMDKFD_IOC_FREE_MEMORY_OF_GPU, &freeArgs) != 0) {
		pr_err("Failed to free GPU memory for handle %llu\n", freeArgs.handle);
	}
err_free_mem:
err_free_buffer:
err_import:
	pthread_mutex_unlock(&aperture->fmm_mutex);
	return err;
}

HSAKMT_STATUS hsakmt_fmm_deregister_memory(HsaKFDContext *ctx, void *address)
{
	manageable_aperture_t *aperture;
	vm_object_t *object;
	struct hsa_kfd_fmm_context *fmm_ctx = ctx->fmm_context;

	object = vm_find_object(fmm_ctx, address, 0, &aperture);
	if (!object) {
		/* No vm_object: either a random system memory address (APU
		 * no-op) or a host range registered via the SVM API, which
		 * does not create a vm_object. For the latter, drop a
		 * reference and, when the last one is gone, issue the inverse
		 * SET_ATTR to revoke GPU access.
		 */
		if (ctx->hsakmt_is_svm_api_supported) {
			struct svm_revoke_range *rr = NULL;
			uint64_t gpu_mask;
			bool gpu_all;
			int nr, i;

			if (!fmm_ctx->svm.svm_host_unregister)
				return HSAKMT_STATUS_SUCCESS;

			/* Revoke only the sub-ranges no surviving registration
			 * still covers, and within those only the GPUs this
			 * range was mapped to. svm_api_mutex is held across the
			 * ioctls so a concurrent map cannot land a grant
			 * between the refcount reaching zero and the NO_ACCESS
			 * below.
			 */
			pthread_mutex_lock(&fmm_ctx->svm_api_mutex);
			nr = svm_api_range_put_locked(fmm_ctx, address, &rr,
						      &gpu_mask, &gpu_all);
			for (i = 0; i < nr; i++) {
				/* Hand the ioctl to the worker and return; the
				 * queue keeps it ordered against a later grant
				 * for the same pages. Fall back to issuing it
				 * here if the worker or the queue entry cannot
				 * be had.
				 */
				if (svm_revoke_enqueue_locked(ctx, rr[i].addr,
							      rr[i].size,
							      gpu_mask, gpu_all))
					continue;

				fmm_unregister_mem_svm_api(ctx, rr[i].addr,
							   rr[i].size,
							   gpu_mask, gpu_all);
			}
			pthread_mutex_unlock(&fmm_ctx->svm_api_mutex);
			free(rr);
			return HSAKMT_STATUS_SUCCESS;
		}
		/* On APUs we assume it's a random system memory address
		 * where registration and dergistration is a no-op
		 */
		return !hsakmt_is_dgpu ?
			HSAKMT_STATUS_SUCCESS :
			HSAKMT_STATUS_MEMORY_NOT_REGISTERED;
	}
	/* Successful vm_find_object returns with aperture locked */

	if (aperture == &fmm_ctx->cpuvm_aperture) {
		/* API-allocated system memory on APUs, deregistration
		 * is a no-op
		 */
		pthread_mutex_unlock(&aperture->fmm_mutex);
		return HSAKMT_STATUS_SUCCESS;
	}

	if (object->metadata || object->userptr || object->is_imported_kfd_bo) {
		/* An object with metadata is an imported graphics
		 * buffer. Deregistering imported graphics buffers or
		 * userptrs means releasing the BO.
		 */
		pthread_mutex_unlock(&aperture->fmm_mutex);
		__fmm_release(ctx, object, aperture);
		return HSAKMT_STATUS_SUCCESS;
	}

	if (!object->registered_device_id_array ||
		object->registered_device_id_array_size <= 0) {
		pthread_mutex_unlock(&aperture->fmm_mutex);
		return HSAKMT_STATUS_MEMORY_NOT_REGISTERED;
	}

	if (object->registered_device_id_array) {
		free(object->registered_device_id_array);
		object->registered_device_id_array = NULL;
		object->registered_device_id_array_size = 0;
	}
	if (object->registered_node_id_array)
		free(object->registered_node_id_array);
	object->registered_node_id_array = NULL;
	object->registration_count = 0;

	pthread_mutex_unlock(&aperture->fmm_mutex);

	return HSAKMT_STATUS_SUCCESS;
}

/*
 * This function unmaps all nodes on current mapped nodes list that are not included on nodes_to_map
 * and maps nodes_to_map
 */

HSAKMT_STATUS hsakmt_fmm_map_to_gpu_nodes(HsaKFDContext *ctx,
		void *address, uint64_t size,
		uint32_t *nodes_to_map, uint64_t num_of_nodes,
		uint64_t *gpuvm_address)
{
	manageable_aperture_t *aperture = NULL;
	vm_object_t *object;
	uint32_t i;
	uint32_t *registered_node_id_array, registered_node_id_array_size;
	HSAKMT_STATUS ret;
	int retcode = 0;
	struct hsa_kfd_fmm_context *fmm_ctx = ctx->fmm_context;

	if (!num_of_nodes || !nodes_to_map || !address)
		return HSAKMT_STATUS_INVALID_PARAMETER;

	object = vm_find_object(fmm_ctx, address, size, &aperture);
	if (!object && !ctx->hsakmt_is_svm_api_supported)
		return HSAKMT_STATUS_ERROR;
	/* Successful vm_find_object returns with aperture locked */

	/* allocates VA only */
	if (object && object->handles[0].kfd == 0 && !object->is_svm_paged) {
		pthread_mutex_unlock(&aperture->fmm_mutex);
		return HSAKMT_STATUS_INVALID_PARAMETER;
	}

	/* allocates buffer only, should be mapped by GEM API */
	if (aperture == &fmm_ctx->mem_handle_aperture) {
		pthread_mutex_unlock(&aperture->fmm_mutex);
		return HSAKMT_STATUS_INVALID_PARAMETER;
	}

	/* APU memory is not supported by this function */
	if (aperture &&
	   (aperture == &fmm_ctx->cpuvm_aperture || !aperture->is_cpu_accessible)) {
		pthread_mutex_unlock(&aperture->fmm_mutex);
		return HSAKMT_STATUS_ERROR;
	}

	if ((ctx->hsakmt_is_svm_api_supported && !object) ||
	    (object && (object->userptr || object->is_svm_paged) &&
	     !(hsakmt_enable_drm && object->handles[0].drm &&
	       is_supported_on_drm(object->alloc_flags)))) {
		retcode = _fmm_map_to_gpu_userptr(ctx, address, size, gpuvm_address,
				object, nodes_to_map, num_of_nodes * sizeof(uint32_t));
		if (object)
			pthread_mutex_unlock(&aperture->fmm_mutex);
		return retcode ? HSAKMT_STATUS_ERROR : HSAKMT_STATUS_SUCCESS;
	}

	/* Verify that all nodes to map are registered already */
	registered_node_id_array = fmm_ctx->all_gpu_id_array;
	registered_node_id_array_size = fmm_ctx->all_gpu_id_array_size;
	if (object->registered_device_id_array_size > 0 &&
			object->registered_device_id_array) {
		registered_node_id_array = object->registered_device_id_array;
		registered_node_id_array_size = object->registered_device_id_array_size;
	}
	for (i = 0 ; i < num_of_nodes; i++) {
		if (!id_in_array(nodes_to_map[i], registered_node_id_array,
					registered_node_id_array_size)) {
			pthread_mutex_unlock(&aperture->fmm_mutex);
			return HSAKMT_STATUS_ERROR;
		}
	}

	/* Unmap buffer from all nodes that have this buffer mapped that are not included on nodes_to_map array */
	if (object->mapped_device_id_array_size > 0) {
		uint32_t temp_node_id_array[object->mapped_device_id_array_size];
		uint32_t temp_node_id_array_size = 0;

		for (i = 0 ; i < object->mapped_device_id_array_size / sizeof(uint32_t); i++) {
			if (!id_in_array(object->mapped_device_id_array[i],
					nodes_to_map,
					num_of_nodes*sizeof(uint32_t)))
				temp_node_id_array[temp_node_id_array_size++] =
					object->mapped_device_id_array[i];
		}
		temp_node_id_array_size *= sizeof(uint32_t);

		if (temp_node_id_array_size) {
			ret = _fmm_unmap_from_gpu(ctx, aperture, address,
					temp_node_id_array,
					temp_node_id_array_size,
					object);
			if (ret != HSAKMT_STATUS_SUCCESS) {
				pthread_mutex_unlock(&aperture->fmm_mutex);
				return ret;
			}
		}
	}

	/* Remove already mapped nodes from nodes_to_map
	 * to generate the final map list
	 */
	uint32_t map_node_id_array[num_of_nodes];
	uint32_t map_node_id_array_size = 0;

	for (i = 0; i < num_of_nodes; i++) {
		if (!id_in_array(nodes_to_map[i],
				object->mapped_device_id_array,
				object->mapped_device_id_array_size))
			map_node_id_array[map_node_id_array_size++] =
				nodes_to_map[i];
	}

	if (map_node_id_array_size)
		retcode = _fmm_map_to_gpu(ctx, aperture, address, size, object,
				map_node_id_array,
				map_node_id_array_size * sizeof(uint32_t));

	pthread_mutex_unlock(&aperture->fmm_mutex);

	if (retcode != 0)
		return HSAKMT_STATUS_ERROR;

	return HSAKMT_STATUS_SUCCESS;
}

HSAKMT_STATUS hsakmt_fmm_get_mem_info(HsaKFDContext *ctx,
				const void *address, HsaPointerInfo *info)
{
	HSAKMT_STATUS ret = HSAKMT_STATUS_SUCCESS;
	uint32_t i;
	manageable_aperture_t *aperture;
	vm_object_t *vm_obj;
	struct hsa_kfd_fmm_context *fmm_ctx = ctx->fmm_context;

	memset(info, 0, sizeof(HsaPointerInfo));

	vm_obj = vm_find_object(fmm_ctx, address, UINT64_MAX, &aperture);
	if (!vm_obj) {
		info->Type = HSA_POINTER_UNKNOWN;
		return HSAKMT_STATUS_ERROR;
	}
	/* Successful vm_find_object returns with the aperture locked */

	if (vm_obj->is_imported_kfd_bo)
		info->Type = HSA_POINTER_REGISTERED_SHARED;
	else if (vm_obj->metadata)
		info->Type = HSA_POINTER_REGISTERED_GRAPHICS;
	else if (vm_obj->userptr)
		info->Type = HSA_POINTER_REGISTERED_USER;
	else if (vm_obj->handles[0].kfd == 0)
		info->Type = HSA_POINTER_RESERVED_ADDR;
	else
		info->Type = HSA_POINTER_ALLOCATED;

	info->Node = vm_obj->node_id;
	info->GPUAddress = (HSAuint64)vm_obj->start;
	info->SizeInBytes = vm_obj->size;
	/* registered nodes */
	info->NRegisteredNodes =
		vm_obj->registered_device_id_array_size / sizeof(uint32_t);
	if (info->NRegisteredNodes && !vm_obj->registered_node_id_array) {
		vm_obj->registered_node_id_array = (uint32_t *)
			(uint32_t *)malloc(vm_obj->registered_device_id_array_size);
		if (!vm_obj->registered_node_id_array) {
			pthread_mutex_unlock(&aperture->fmm_mutex);
			return HSAKMT_STATUS_NO_MEMORY;
		}
		/* vm_obj->registered_node_id_array allocated here will be
		 * freed whenever the registration is changed (deregistration or
		 * register to new nodes) or the memory being freed
		 */
		for (i = 0; i < info->NRegisteredNodes; i++)
			hsakmt_gpuid_to_nodeid(ctx, vm_obj->registered_device_id_array[i],
				&vm_obj->registered_node_id_array[i]);
	}
	info->RegisteredNodes = vm_obj->registered_node_id_array;
	/* mapped nodes */
	info->NMappedNodes =
		vm_obj->mapped_device_id_array_size / sizeof(uint32_t);
	if (info->NMappedNodes && !vm_obj->mapped_node_id_array) {
		vm_obj->mapped_node_id_array =
			(uint32_t *)malloc(vm_obj->mapped_device_id_array_size);
		if (!vm_obj->mapped_node_id_array) {
			pthread_mutex_unlock(&aperture->fmm_mutex);
			return HSAKMT_STATUS_NO_MEMORY;
		}
		/* vm_obj->mapped_node_id_array allocated here will be
		 * freed whenever the mapping is changed (unmapped or map
		 * to new nodes) or memory being freed
		 */
		for (i = 0; i < info->NMappedNodes; i++)
			hsakmt_gpuid_to_nodeid(ctx, vm_obj->mapped_device_id_array[i],
				&vm_obj->mapped_node_id_array[i]);
	}
	info->MappedNodes = vm_obj->mapped_node_id_array;
	info->UserData = vm_obj->user_data;

	info->MemFlags = vm_obj->alloc_flags.mflags;

	if (info->Type == HSA_POINTER_REGISTERED_USER) {
		info->CPUAddress = vm_obj->userptr;
		info->SizeInBytes = vm_obj->userptr_size;
		info->GPUAddress += ((HSAuint64)info->CPUAddress & (PAGE_SIZE - 1));
	} else if (info->Type == HSA_POINTER_ALLOCATED) {
		info->CPUAddress = vm_obj->start;
	}

	pthread_mutex_unlock(&aperture->fmm_mutex);
	return ret;
}

#ifdef SANITIZER_AMDGPU
HSAKMT_STATUS hsakmt_fmm_replace_asan_header_page(HsaKFDContext *ctx, void* address)
{
	HSAKMT_STATUS ret = HSAKMT_STATUS_SUCCESS;
	manageable_aperture_t* aperture;
	vm_object_t* vm_obj;
	struct hsa_kfd_fmm_context *fmm_ctx = ctx->fmm_context;

	vm_obj = vm_find_object(fmm_ctx, address, UINT64_MAX, &aperture);
	if (!vm_obj)
		return HSAKMT_STATUS_ERROR;
	/* Successful vm_find_object returns with the aperture locked */

	/* If this is a GPU-mapped memory, remap the first page to be normal system memory*/
	if (vm_obj->mmap_fd) {
		void* p = mmap(address,
				PAGE_SIZE,
				PROT_WRITE | PROT_READ, MAP_ANONYMOUS | MAP_PRIVATE | MAP_FIXED,
				-1,
				0);

		if (p == MAP_FAILED)
			ret = HSAKMT_STATUS_ERROR;
	}

	pthread_mutex_unlock(&aperture->fmm_mutex);
	return ret;
}

HSAKMT_STATUS hsakmt_fmm_return_asan_header_page(HsaKFDContext *ctx, void* address)
{
	HSAKMT_STATUS ret = HSAKMT_STATUS_SUCCESS;
	manageable_aperture_t* aperture;
	vm_object_t* vm_obj;
	struct hsa_kfd_fmm_context *fmm_ctx = ctx->fmm_context;

	vm_obj = vm_find_object(fmm_ctx, address, UINT64_MAX, &aperture);
	if (!vm_obj)
		return HSAKMT_STATUS_ERROR;
	/* Successful vm_find_object returns with the aperture locked */

	/* If this is a GPU-mapped memory, remap the first page back to the original GPU memory*/
	if (vm_obj->mmap_fd) {
		off_t mmap_offset = vm_obj->mmap_offset + ((char*)address - (char*)vm_obj->start);
		void* p = mmap(address,
				PAGE_SIZE,
				vm_obj->mmap_flags,
				MAP_SHARED | MAP_FIXED,
				vm_obj->mmap_fd,
				mmap_offset);

		if (p == MAP_FAILED)
			ret = HSAKMT_STATUS_ERROR;
	}

	pthread_mutex_unlock(&aperture->fmm_mutex);
	return ret;
}
#endif

HSAKMT_STATUS hsakmt_fmm_set_mem_user_data(HsaKFDContext *ctx,
					    const void *mem, void *usr_data)
{
	manageable_aperture_t *aperture;
	vm_object_t *vm_obj;
	struct hsa_kfd_fmm_context *fmm_ctx = ctx->fmm_context;

	vm_obj = vm_find_object(fmm_ctx, mem, 0, &aperture);
	if (!vm_obj)
		return HSAKMT_STATUS_ERROR;

	vm_obj->user_data = usr_data;

	pthread_mutex_unlock(&aperture->fmm_mutex);
	return HSAKMT_STATUS_SUCCESS;
}

static void fmm_clear_aperture(manageable_aperture_t *app)
{
	rbtree_node_t *n;

	pthread_mutex_init(&app->fmm_mutex, NULL);

	while ((n = rbtree_node_any(&app->tree, MID)))
		vm_remove_object(app, vm_object_entry(n, 0));

	while (app->vm_ranges) {
		void *next_range = app->vm_ranges->next;
		vm_remove_area(app, app->vm_ranges);
		app->vm_ranges = next_range;
	}
}

/* This is a special funcion that should be called only from the child process
 * after a fork(). This will clear all vm_objects and mmaps duplicated from
 * the parent.
 */
void hsakmt_fmm_clear_all_mem(HsaKFDContext *ctx)
{
	uint32_t i;
	
	struct hsa_kfd_fmm_context *fmm_ctx = ctx->fmm_context;

	/* This runs in the child after a fork, where the revoke worker does
	 * not exist and its queue describes the parent's ranges.
	 */
	svm_revoke_worker_reset(fmm_ctx);
	/* Close render node FDs. The child process needs to open new ones */
	for (i = 0; i < DRM_RENDER_NODE_MAX_COUNT; i++) {

		if (fmm_ctx->amdgpu_handle[i]) {
			hsakmt_amdgpu_device_deinitialize(fmm_ctx->amdgpu_handle[i]);
			fmm_ctx->amdgpu_handle[i] = NULL;
		} else if (fmm_ctx->drm_render_fds[i]) {
			close(fmm_ctx->drm_render_fds[i]);
		}
		fmm_ctx->drm_render_fds[i] = 0;
	}

	hsakmt_fmm_clear_all_aperture(ctx);
}

void hsakmt_fmm_clear_all_aperture(HsaKFDContext *ctx)
{
	uint32_t i;
	void *map_addr;
	
	struct hsa_kfd_fmm_context *fmm_ctx = ctx->fmm_context;

	fmm_clear_aperture(&fmm_ctx->mem_handle_aperture);
	fmm_clear_aperture(&fmm_ctx->cpuvm_aperture);
	fmm_clear_aperture(&fmm_ctx->svm.apertures[SVM_DEFAULT]);
	fmm_clear_aperture(&fmm_ctx->svm.apertures[SVM_COHERENT]);

	if (fmm_ctx->dgpu_shared_aperture_limit) {
		HSAuint64 dgpu_size =
			(HSAuint64)(fmm_ctx->dgpu_shared_aperture_limit) -
			(HSAuint64)(fmm_ctx->dgpu_shared_aperture_base) + 1;

		if (hsakmt_use_model) {
			/* In model mode, hsaKmtCloseKFDCtx frees the fmm context
			 * after this call, so the "remap-and-keep" path used for
			 * fork() inheritance would leak the SVM reservation and
			 * make the next hsa_init in the same process fail to
			 * reserve SVM address space. Release it instead.
			 */
			munmap(fmm_ctx->dgpu_shared_aperture_base, dgpu_size);
			fmm_ctx->dgpu_shared_aperture_base = NULL;
			fmm_ctx->dgpu_shared_aperture_limit = NULL;
		} else {
			/* Use the same dgpu range as the parent. If failed, then set
			 * hsakmt_is_dgpu_mem_init to false. Later on dgpu_mem_init will try
			 * to get a new range
			 */
			map_addr = mmap(fmm_ctx->dgpu_shared_aperture_base,
				dgpu_size, PROT_NONE,
				MAP_ANONYMOUS | MAP_NORESERVE | MAP_PRIVATE | MAP_FIXED, -1, 0);

			if (map_addr == MAP_FAILED) {
				munmap(fmm_ctx->dgpu_shared_aperture_base, dgpu_size);

				fmm_ctx->dgpu_shared_aperture_base = NULL;
				fmm_ctx->dgpu_shared_aperture_limit = NULL;
			}
		}
	}

	/* Nothing is initialized. */
	if (!fmm_ctx->gpu_mem)
		return;

	for (i = 0; i < fmm_ctx->gpu_mem_count; i++) {
		fmm_clear_aperture(&fmm_ctx->gpu_mem[i].gpuvm_aperture);
		fmm_clear_aperture(&fmm_ctx->gpu_mem[i].scratch_physical);
	}

	hsakmt_fmm_destroy_process_apertures(ctx);
}

static void print_alloc_flags(alloc_flags_t alloc_flags) {
	static const char *domain_to_str[] = {
		"INVALID",
		"VRAM",
		"SYSTEM",
		"USERMEM",
		"DOORBELL",
		"SCRATCH",
		"SCRATCH_HOST",
		"MMIO"
	};
	static const uint32_t domain_to_str_size = sizeof(domain_to_str) / sizeof(char *);

	static const char *mflags_to_str[] = {
		"NonPaged",
		NULL,  // CachePolicy: 2-bit field
		NULL,
		"ReadOnly",
		NULL,  // PageSize: 2-bit field
		NULL,
		"HostAccess",
		"NoSubstitute",
		"GDSMemory",
		"Scratch",
		"AtomicAccessFull",
		"AtomicAccessPartial",
		"ExecuteAccess",
		"CoarseGrain",
		"AQLQueueMemory",
		"FixedAddress",
		"NoNUMABind",
		"Uncached",
		"NoAddress",
		"OnlyAddress",
		"ExtendedCoherent",
		"GTTAccess",
		"Contiguous"
	};
	static const uint32_t mflags_to_str_size = sizeof(mflags_to_str) / sizeof(char *);

	static const char *cachingtype_to_str[] = {
		"CACHED",
		"NONCACHED",
		"WRITECOMBINED",
		"RESERVED"
	};

	static const char *pagesize_to_str[] = {
		"4KB",
		"64KB",
		"2MB",
		"1GB"
	};

	uint32_t domain = (uint32_t) alloc_flags.domain;

	pr_info("alloc_flags: { domain: %u (%s), mflags: 0x%08x ( ",
		domain, (domain < domain_to_str_size ? domain_to_str[domain] : "INVALID"), alloc_flags.mflags.Value);
	for (uint32_t i = 0; i < mflags_to_str_size; i++) {
		if (((alloc_flags.mflags.Value) >> i) & 1) {
			const char *name = mflags_to_str[i];
			if (name) {
				pr_info("%s ", name);
			} else if (i == 1) {
				pr_info("CachePoliy: %s\n", (cachingtype_to_str[(alloc_flags.mflags.Value >> i) & 0x3]));
				i++;
			} else if (i == 4) {
				pr_info("PageSize: %s\n", (pagesize_to_str[(alloc_flags.mflags.Value >> i) & 0x3]));
				i++;
			}
		}
	}
	pr_info(")\n");

}

