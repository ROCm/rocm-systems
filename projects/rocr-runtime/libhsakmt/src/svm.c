/*
 * Copyright © 2020 Advanced Micro Devices, Inc.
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
#include "libhsakmt.h"
#include <stdlib.h>
#include <string.h>
#include <errno.h>
#include <fcntl.h>
#include <unistd.h>
#include <inttypes.h>
#include <pthread.h>
#include <sys/mman.h>
#include <sys/time.h>

/*
 * Ranges where the application passed HSA_SVM_ATTR_GRANULARITY explicitly.
 * When HSA_SVM_GRANULARITY is set, later SetAttr calls that omit GRANULARITY
 * must not inject the env value over those ranges (including a later ACCESS).
 */
struct svm_explicit_gran_range {
	uint64_t start;
	uint64_t size;
	struct svm_explicit_gran_range *next;
};

static pthread_mutex_t svm_explicit_gran_lock = PTHREAD_MUTEX_INITIALIZER;
static struct svm_explicit_gran_range *svm_explicit_gran_list;

static bool svm_ranges_overlap(uint64_t a, uint64_t asz, uint64_t b, uint64_t bsz)
{
	return a < (b + bsz) && b < (a + asz);
}

static bool svm_has_explicit_granularity(uint64_t start, uint64_t size)
{
	struct svm_explicit_gran_range *r;
	bool found = false;

	pthread_mutex_lock(&svm_explicit_gran_lock);
	for (r = svm_explicit_gran_list; r; r = r->next) {
		if (svm_ranges_overlap(start, size, r->start, r->size)) {
			found = true;
			break;
		}
	}
	pthread_mutex_unlock(&svm_explicit_gran_lock);

	return found;
}

/* Merge overlapping/adjacent ranges so the list stays compact. */
static void svm_record_explicit_granularity(uint64_t start, uint64_t size)
{
	struct svm_explicit_gran_range *r, **pp;
	uint64_t end = start + size;

	if (!size)
		return;

	pthread_mutex_lock(&svm_explicit_gran_lock);

	pp = &svm_explicit_gran_list;
	while (*pp) {
		uint64_t r_start = (*pp)->start;
		uint64_t r_end = r_start + (*pp)->size;

		/* Gap on either side: leave this node alone. */
		if (end < r_start || start > r_end) {
			pp = &(*pp)->next;
			continue;
		}

		/* Overlap or abut: absorb into [start, end) and drop the node. */
		if (r_start < start)
			start = r_start;
		if (r_end > end)
			end = r_end;
		r = *pp;
		*pp = r->next;
		free(r);
	}

	r = malloc(sizeof(*r));
	if (!r) {
		pthread_mutex_unlock(&svm_explicit_gran_lock);
		pr_warn("failed to record explicit SVM granularity range\n");
		return;
	}
	r->start = start;
	r->size = end - start;
	r->next = svm_explicit_gran_list;
	svm_explicit_gran_list = r;

	pthread_mutex_unlock(&svm_explicit_gran_lock);
}

void hsakmt_svm_clear_explicit_granularity(void)
{
	struct svm_explicit_gran_range *r, *next;

	pthread_mutex_lock(&svm_explicit_gran_lock);
	r = svm_explicit_gran_list;
	svm_explicit_gran_list = NULL;
	pthread_mutex_unlock(&svm_explicit_gran_lock);

	while (r) {
		next = r->next;
		free(r);
		r = next;
	}
}

/* Helper functions for calling KFD SVM ioctl */

HSAKMT_STATUS HSAKMTAPI
hsaKmtSVMSetAttrCtx(HsaKFDContext *ctx,
		 void *start_addr, HSAuint64 size, unsigned int nattr,
		 HSA_SVM_ATTRIBUTE *attrs)
{
	struct kfd_ioctl_svm_args *args;
	bool set_granularity;
	bool set_access;
	HSAuint64 s_attr;
	HSAKMT_STATUS r;
	HSAuint32 i;

	CHECK_KFD_OPEN();
	CHECK_KFD_MINOR_VERSION(5);

	pr_debug("%s: address 0x%p size 0x%lx\n", __func__, start_addr, size);

	if (!start_addr || !size)
		return HSAKMT_STATUS_INVALID_PARAMETER;
	if ((uint64_t)start_addr & (PAGE_SIZE - 1))
		return HSAKMT_STATUS_INVALID_PARAMETER;
	if (size & (PAGE_SIZE - 1))
		return HSAKMT_STATUS_INVALID_PARAMETER;

	/* Check ioctl size-field limit (14 bits = 16383 bytes max, ~2044 attrs) */
	if (sizeof(*args) + (nattr + 1) * sizeof(*attrs) > ((1UL << _IOC_SIZEBITS) - 1))
		return HSAKMT_STATUS_INVALID_PARAMETER;

	s_attr = sizeof(*attrs) * nattr;
	args = malloc(sizeof(*args) + s_attr + sizeof(*attrs));
	if (!args)
		return HSAKMT_STATUS_NO_MEMORY;

	args->start_addr = (uint64_t)start_addr;
	args->size = size;
	args->op = KFD_IOCTL_SVM_OP_SET_ATTR;
	args->nattr = nattr;
	memcpy(args->attrs, attrs, s_attr);

	set_granularity = false;
	set_access = false;
	for (i = 0; i < nattr; i++) {
		if (attrs[i].type == HSA_SVM_ATTR_GRANULARITY)
			set_granularity = true;

		if (attrs[i].type != KFD_IOCTL_SVM_ATTR_PREFERRED_LOC &&
		    attrs[i].type != KFD_IOCTL_SVM_ATTR_PREFETCH_LOC &&
		    attrs[i].type != KFD_IOCTL_SVM_ATTR_ACCESS &&
		    attrs[i].type != KFD_IOCTL_SVM_ATTR_ACCESS_IN_PLACE &&
		    attrs[i].type != KFD_IOCTL_SVM_ATTR_NO_ACCESS)
		    continue;

		set_access = true;
		if (attrs[i].type == KFD_IOCTL_SVM_ATTR_PREFERRED_LOC &&
		    attrs[i].value == INVALID_NODEID) {
			args->attrs[i].value = KFD_IOCTL_SVM_LOCATION_UNDEFINED;
			continue;
		}

		r = hsakmt_validate_nodeid(ctx, attrs[i].value, &args->attrs[i].value);
		if (r != HSAKMT_STATUS_SUCCESS) {
			pr_debug("invalid node ID: %d\n", attrs[i].value);
			goto out;
		} else if (!args->attrs[i].value &&
			   (attrs[i].type == KFD_IOCTL_SVM_ATTR_ACCESS ||
			    attrs[i].type == KFD_IOCTL_SVM_ATTR_ACCESS_IN_PLACE ||
			    attrs[i].type == KFD_IOCTL_SVM_ATTR_NO_ACCESS)) {
			pr_debug("CPU node invalid for access attribute\n");
			r = HSAKMT_STATUS_INVALID_NODE_UNIT;
			goto out;
		}
	}

	/*
	 * Apply HSA_SVM_GRANULARITY only when the caller did not set
	 * GRANULARITY and this VA was never given an explicit GRANULARITY
	 * in a prior successful SetAttr.
	 */
	if (hsakmt_svm_granularity >= 0 && !set_granularity && set_access &&
	    !svm_has_explicit_granularity((uint64_t)start_addr, size)) {
		args->attrs[i].type = HSA_SVM_ATTR_GRANULARITY;
		args->attrs[i].value = hsakmt_svm_granularity;
		args->nattr++;
		s_attr = s_attr + sizeof(*attrs);
	}

	/* Driver does one copy_from_user, with extra attrs size */
	r = hsakmt_ioctl(ctx->fd, AMDKFD_IOC_SVM + (s_attr << _IOC_SIZESHIFT), args);
	if (r) {
		pr_debug("op set range attrs failed %s\n", strerror(errno));
		r = HSAKMT_STATUS_ERROR;
		goto out;
	}

	if (hsakmt_svm_granularity >= 0 && set_granularity)
		svm_record_explicit_granularity((uint64_t)start_addr, size);

	r = HSAKMT_STATUS_SUCCESS;

out:
	free(args);
	return r;
}

HSAKMT_STATUS HSAKMTAPI
hsaKmtSVMGetAttrCtx(HsaKFDContext *ctx,
		 void *start_addr, HSAuint64 size, unsigned int nattr,
		 HSA_SVM_ATTRIBUTE *attrs)
{
	struct kfd_ioctl_svm_args *args;
	HSAuint64 s_attr;
	HSAKMT_STATUS r;
	HSAuint32 i;

	CHECK_KFD_OPEN();
	CHECK_KFD_MINOR_VERSION(5);

	pr_debug("%s: address 0x%p size 0x%lx\n", __func__, start_addr, size);

	if (!start_addr || !size)
		return HSAKMT_STATUS_INVALID_PARAMETER;
	if ((uint64_t)start_addr & (PAGE_SIZE - 1))
		return HSAKMT_STATUS_INVALID_PARAMETER;
	if (size & (PAGE_SIZE - 1))
		return HSAKMT_STATUS_INVALID_PARAMETER;

	/* Check ioctl size-field limit (14 bits = 16383 bytes max, ~2044 attrs) */
	if (sizeof(*args) + nattr * sizeof(*attrs) > ((1UL << _IOC_SIZEBITS) - 1))
		return HSAKMT_STATUS_INVALID_PARAMETER;

	s_attr = sizeof(*attrs) * nattr;
	args = malloc(sizeof(*args) + s_attr);
	if (!args)
		return HSAKMT_STATUS_NO_MEMORY;

	args->start_addr = (uint64_t)start_addr;
	args->size = size;
	args->op = KFD_IOCTL_SVM_OP_GET_ATTR;
	args->nattr = nattr;
	memcpy(args->attrs, attrs, s_attr);

	for (i = 0; i < nattr; i++) {
		if (attrs[i].type != KFD_IOCTL_SVM_ATTR_ACCESS &&
		    attrs[i].type != KFD_IOCTL_SVM_ATTR_ACCESS_IN_PLACE &&
		    attrs[i].type != KFD_IOCTL_SVM_ATTR_NO_ACCESS)
		    continue;

		r = hsakmt_validate_nodeid(ctx, attrs[i].value, &args->attrs[i].value);
		if (r != HSAKMT_STATUS_SUCCESS) {
			pr_debug("invalid node ID: %d\n", attrs[i].value);
			goto out;
		} else if (!args->attrs[i].value) {
			pr_debug("CPU node invalid for access attribute\n");
			r = HSAKMT_STATUS_INVALID_NODE_UNIT;
			goto out;
		}
	}

	/* Driver does one copy_from_user, with extra attrs size */
	r = hsakmt_ioctl(ctx->fd, AMDKFD_IOC_SVM + (s_attr << _IOC_SIZESHIFT), args);
	if (r) {
		pr_debug("op get range attrs failed %s\n", strerror(errno));
		r = HSAKMT_STATUS_ERROR;
		goto out;
	}

	memcpy(attrs, args->attrs, s_attr);

	for (i = 0; i < nattr; i++) {
		if (attrs[i].type != KFD_IOCTL_SVM_ATTR_PREFERRED_LOC &&
		    attrs[i].type != KFD_IOCTL_SVM_ATTR_PREFETCH_LOC &&
		    attrs[i].type != KFD_IOCTL_SVM_ATTR_ACCESS &&
		    attrs[i].type != KFD_IOCTL_SVM_ATTR_ACCESS_IN_PLACE &&
		    attrs[i].type != KFD_IOCTL_SVM_ATTR_NO_ACCESS)
			continue;

		switch (attrs[i].value) {
		case KFD_IOCTL_SVM_LOCATION_SYSMEM:
			attrs[i].value = 0;
			break;
		case KFD_IOCTL_SVM_LOCATION_UNDEFINED:
			attrs[i].value = INVALID_NODEID;
			break;
		default:
			r = hsakmt_gpuid_to_nodeid(ctx, attrs[i].value, &attrs[i].value);
			if (r != HSAKMT_STATUS_SUCCESS) {
				pr_debug("invalid GPU ID: %d\n",
					 attrs[i].value);
				goto out;
			}
		}
	}

	r = HSAKMT_STATUS_SUCCESS;

out:
	free(args);
	return r;
}

static HSAKMT_STATUS
hsaKmtSetGetXNACKModeCtx(HsaKFDContext *ctx, HSAint32 * enable)
{
	struct kfd_ioctl_set_xnack_mode_args args;

	CHECK_KFD_OPEN();
	CHECK_KFD_MINOR_VERSION(5);

	args.xnack_enabled = *enable;

	if (hsakmt_ioctl(ctx->fd, AMDKFD_IOC_SET_XNACK_MODE, &args)) {
		if (errno == EPERM) {
			pr_debug("set mode not supported %s\n",
				 strerror(errno));
			return HSAKMT_STATUS_NOT_SUPPORTED;
		} else if (errno == EBUSY) {
			pr_debug("hsakmt_ioctl queues not empty %s\n",
				 strerror(errno));
		}
		return HSAKMT_STATUS_ERROR;
	}

	*enable = args.xnack_enabled;

	return HSAKMT_STATUS_SUCCESS;
}

HSAKMT_STATUS HSAKMTAPI
hsaKmtSetXNACKModeCtx(HsaKFDContext *ctx, HSAint32 enable)
{
	return hsaKmtSetGetXNACKModeCtx(ctx, &enable);
}

HSAKMT_STATUS HSAKMTAPI
hsaKmtGetXNACKModeCtx(HsaKFDContext *ctx, HSAint32 * enable)
{
	*enable = -1;
	return hsaKmtSetGetXNACKModeCtx(ctx, enable);
}


HSAKMT_STATUS HSAKMTAPI
hsaKmtSVMSetAttr(void *start_addr, HSAuint64 size, unsigned int nattr,
		 HSA_SVM_ATTRIBUTE *attrs)
{
	return hsaKmtSVMSetAttrCtx(&hsakmt_primary_kfd_ctx, start_addr, size, nattr, attrs);
}

HSAKMT_STATUS HSAKMTAPI
hsaKmtSVMGetAttr(void *start_addr, HSAuint64 size, unsigned int nattr,
		 HSA_SVM_ATTRIBUTE *attrs)
{
	return hsaKmtSVMGetAttrCtx(&hsakmt_primary_kfd_ctx, start_addr, size, nattr, attrs);
}

static HSAKMT_STATUS
hsaKmtSetGetXNACKMode(HSAint32 * enable)
{
	return hsaKmtSetGetXNACKModeCtx(&hsakmt_primary_kfd_ctx, enable);
}

HSAKMT_STATUS HSAKMTAPI
hsaKmtSetXNACKMode(HSAint32 enable)
{
	return hsaKmtSetGetXNACKMode(&enable);
}

HSAKMT_STATUS HSAKMTAPI
hsaKmtGetXNACKMode(HSAint32 * enable)
{
	*enable = -1;
	return hsaKmtSetGetXNACKMode(enable);
}
