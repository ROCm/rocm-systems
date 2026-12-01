/*
 * Copyright © 2023 Advanced Micro Devices, Inc.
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
#include "fmm.h"
#include "kfd_ioctl.h"
#include <assert.h>
#include <errno.h>
#include <stddef.h>
#include <amdgpu.h>
#include "hsakmt/drm/amdgpu_drm.h"

#define INVALID_TRACE_ID 0x0

#define PCS_DRM_PROFILER_VERSION 2

#define PCS_ASSERT_SAME_MEMBER(hsa_member, drm_member)                          \
    _Static_assert(offsetof(HsaPcSamplingInfo, hsa_member) ==                   \
                   offsetof(struct drm_amdgpu_pcs_sample_info, drm_member) &&   \
                   sizeof(((HsaPcSamplingInfo *)0)->hsa_member) ==              \
                   sizeof(((struct drm_amdgpu_pcs_sample_info *)0)->drm_member),\
                   "HsaPcSamplingInfo." #hsa_member " does not match "          \
                   "drm_amdgpu_pcs_sample_info." #drm_member)

_Static_assert(sizeof(HsaPcSamplingInfo) == sizeof(struct drm_amdgpu_pcs_sample_info),
               "HsaPcSamplingInfo does not match drm_amdgpu_pcs_sample_info");
PCS_ASSERT_SAME_MEMBER(value, interval);
PCS_ASSERT_SAME_MEMBER(value_min, interval_min);
PCS_ASSERT_SAME_MEMBER(value_max, interval_max);
PCS_ASSERT_SAME_MEMBER(flags, flags);
PCS_ASSERT_SAME_MEMBER(method, method);
PCS_ASSERT_SAME_MEMBER(units, type);
_Static_assert((int)HSA_PC_SAMPLING_METHOD_KIND_HOSTTRAP_V1 == AMDGPU_PCS_METHOD_HOSTTRAP &&
               (int)HSA_PC_SAMPLING_METHOD_KIND_STOCHASTIC_V1 == AMDGPU_PCS_METHOD_STOCHASTIC,
               "HSA_PC_SAMPLING_METHOD_KIND does not match amdgpu_pcs_method");
_Static_assert((int)HSA_PC_SAMPLING_UNIT_INTERVAL_MICROSECONDS == AMDGPU_PCS_TYPE_TIME_US &&
               (int)HSA_PC_SAMPLING_UNIT_INTERVAL_CYCLES == AMDGPU_PCS_TYPE_CLOCK_CYCLES &&
               (int)HSA_PC_SAMPLING_UNIT_INTERVAL_INSTRUCTIONS == AMDGPU_PCS_TYPE_INSTRUCTIONS,
               "HSA_PC_SAMPLING_UNIT_INTERVAL does not match amdgpu_pcs_type");

/* The libdrm device of a node; there is none for a CPU node or with the model */
static HSAKMT_STATUS pcs_drm_get_device(HSAuint32 NodeId, amdgpu_device_handle *dev)
{
    HsaAMDGPUDeviceHandle handle = NULL;
    HSAKMT_STATUS ret;

    ret = hsakmt_fmm_get_amdgpu_device_handle(&hsakmt_primary_kfd_ctx, NodeId, &handle);
    if (ret != HSAKMT_STATUS_SUCCESS)
        return ret;
    if (!handle)
        return HSAKMT_STATUS_NOT_SUPPORTED;

    *dev = (amdgpu_device_handle)handle;
    return HSAKMT_STATUS_SUCCESS;
}

/* libdrm returns 0 or a negative errno */
static HSAKMT_STATUS pcs_drm_status(int err)
{
    switch (-err) {
    case 0:
        return HSAKMT_STATUS_SUCCESS;
    case ENOSPC:
        return HSAKMT_STATUS_BUFFER_TOO_SMALL;
    case EINVAL:
        return HSAKMT_STATUS_INVALID_PARAMETER;
    case ENOMEM:
        return HSAKMT_STATUS_NO_MEMORY;
    case EOPNOTSUPP:
    case ENOTTY:
    case EACCES:
    case ENODEV:
        return HSAKMT_STATUS_NOT_SUPPORTED;
    case EBUSY:
        return HSAKMT_STATUS_UNAVAILABLE;
    case EEXIST:
    case EALREADY:
        return HSAKMT_STATUS_KERNEL_ALREADY_OPENED;
    default:
        return HSAKMT_STATUS_ERROR;
    }
}

static HSAKMT_STATUS pcs_drm_support(void)
{
    uint32_t num_nodes = hsakmt_get_num_sysfs_nodes(&hsakmt_primary_kfd_ctx);
    uint32_t node;

    for (node = 0; node < num_nodes; node++) {
        amdgpu_device_handle dev;
        uint32_t version = 0;

        if (pcs_drm_get_device(node, &dev) != HSAKMT_STATUS_SUCCESS)
            continue;

        if (!amdgpu_profiler_version(dev, &version) &&
            version >= PCS_DRM_PROFILER_VERSION)
            return HSAKMT_STATUS_SUCCESS;
    }

    return HSAKMT_STATUS_NOT_SUPPORTED;
}

HSAKMT_STATUS HSAKMTAPI hsaKmtPcSamplingSupport(void)
{
    CHECK_KFD_OPEN();

    if (hsakmt_enable_drm)
        return pcs_drm_support();

    CHECK_KFD_MINOR_VERSION(16);

    return HSAKMT_STATUS_SUCCESS;
}

HSAKMT_STATUS HSAKMTAPI hsaKmtPcSamplingQueryCapabilities(HSAuint32 NodeId, void *sample_info,
                            HSAuint32 sample_info_sz, HSAuint32 *size)
{
    struct kfd_ioctl_pc_sample_args args = {0};
    uint32_t gpu_id;

    if (size == NULL)
        return HSAKMT_STATUS_INVALID_PARAMETER;

    CHECK_KFD_OPEN();
    if (!hsakmt_enable_drm)
        CHECK_KFD_MINOR_VERSION(16);

    HSAKMT_STATUS ret = hsakmt_validate_nodeid(&hsakmt_primary_kfd_ctx, NodeId, &gpu_id);
    if (ret != HSAKMT_STATUS_SUCCESS) {
        pr_err("[%s] invalid node ID: %d\n", __func__, NodeId);
        return ret;
    }
    assert(sizeof(HsaPcSamplingInfo) == sizeof(struct kfd_pc_sample_info));

    if (hsakmt_enable_drm) {
        amdgpu_device_handle dev;

        *size = 0;
        ret = pcs_drm_get_device(NodeId, &dev);
        if (ret != HSAKMT_STATUS_SUCCESS)
            return ret;

        return pcs_drm_status(amdgpu_pc_sampling_query_capabilities(dev,
                                  (struct drm_amdgpu_pcs_sample_info *)sample_info,
                                  sample_info_sz, 0, size, NULL));
    }

    args.op = KFD_IOCTL_PCS_OP_QUERY_CAPABILITIES;
    args.gpu_id = gpu_id;
    args.sample_info_ptr = (uint64_t)sample_info;
    args.num_sample_info = sample_info_sz;
    args.flags = 0;

    int err = hsakmt_ioctl(hsakmt_primary_kfd_ctx.fd, AMDKFD_IOC_PC_SAMPLE, &args);

    *size = args.num_sample_info;

    if (err) {
        switch (errno) {
        case ENOSPC:
                return HSAKMT_STATUS_BUFFER_TOO_SMALL;
        case EINVAL:
                return HSAKMT_STATUS_INVALID_PARAMETER;
        case EOPNOTSUPP:
        case ENOTTY:
                return HSAKMT_STATUS_NOT_SUPPORTED;
        case EBUSY:
                return HSAKMT_STATUS_UNAVAILABLE;
        default:
                return HSAKMT_STATUS_ERROR;
        }
    }

    return HSAKMT_STATUS_SUCCESS;
}

HSAKMT_STATUS HSAKMTAPI hsaKmtPcSamplingCreate(HSAuint32 NodeId, HsaPcSamplingInfo *sample_info,
						HsaPcSamplingTraceId *traceId)
{
    struct kfd_ioctl_pc_sample_args args = {0};
    uint32_t gpu_id;

    if (sample_info == NULL || traceId == NULL)
        return HSAKMT_STATUS_INVALID_PARAMETER;

    CHECK_KFD_OPEN();

    *traceId = INVALID_TRACE_ID;
    HSAKMT_STATUS ret = hsakmt_validate_nodeid(&hsakmt_primary_kfd_ctx, NodeId, &gpu_id);
    if (ret != HSAKMT_STATUS_SUCCESS) {
        pr_err("[%s] invalid node ID: %d\n", __func__, NodeId);
        return ret;
    }

    if (hsakmt_enable_drm) {
        amdgpu_device_handle dev;

        ret = pcs_drm_get_device(NodeId, &dev);
        if (ret != HSAKMT_STATUS_SUCCESS)
            return ret;

        return pcs_drm_status(amdgpu_pc_sampling_create(dev,
                                  (struct drm_amdgpu_pcs_sample_info *)sample_info,
                                  traceId));
    }

    args.op = KFD_IOCTL_PCS_OP_CREATE;
    args.gpu_id = gpu_id;
    args.sample_info_ptr = (uint64_t)sample_info;
    args.num_sample_info = 1;
    args.trace_id = INVALID_TRACE_ID;

    int err = hsakmt_ioctl(hsakmt_primary_kfd_ctx.fd, AMDKFD_IOC_PC_SAMPLE, &args);
    if (err) {
        switch (errno) {
        case EINVAL:
            return HSAKMT_STATUS_INVALID_PARAMETER;
        case ENOMEM:
            return HSAKMT_STATUS_NO_MEMORY;
        case EBUSY:
            return HSAKMT_STATUS_UNAVAILABLE;
        default:
            return HSAKMT_STATUS_ERROR;
        }
    }

    *traceId = args.trace_id;
    return HSAKMT_STATUS_SUCCESS;
}

HSAKMT_STATUS HSAKMTAPI hsaKmtPcSamplingDestroy(HSAuint32 NodeId, HsaPcSamplingTraceId traceId)
{
    struct kfd_ioctl_pc_sample_args args = {0};
    uint32_t gpu_id;

    if (traceId == INVALID_TRACE_ID)
        return HSAKMT_STATUS_INVALID_HANDLE;

    CHECK_KFD_OPEN();

    HSAKMT_STATUS ret = hsakmt_validate_nodeid(&hsakmt_primary_kfd_ctx, NodeId, &gpu_id);
    if (ret != HSAKMT_STATUS_SUCCESS) {
        pr_err("[%s] invalid node ID: %d\n", __func__, NodeId);
        return ret;
    }

    if (hsakmt_enable_drm) {
        amdgpu_device_handle dev;

        ret = pcs_drm_get_device(NodeId, &dev);
        if (ret != HSAKMT_STATUS_SUCCESS)
            return ret;

        return pcs_drm_status(amdgpu_pc_sampling_destroy(dev, traceId));
    }

    hsaKmtPcSamplingStop(NodeId, traceId);

    args.op = KFD_IOCTL_PCS_OP_DESTROY;
    args.gpu_id = gpu_id;
    args.trace_id = traceId;

    int err = hsakmt_ioctl(hsakmt_primary_kfd_ctx.fd, AMDKFD_IOC_PC_SAMPLE, &args);
    if (err) {
        if (errno == EINVAL)
            return HSAKMT_STATUS_INVALID_PARAMETER;
        return HSAKMT_STATUS_ERROR;
    }

    return HSAKMT_STATUS_SUCCESS;
}

HSAKMT_STATUS HSAKMTAPI hsaKmtPcSamplingStart(HSAuint32 NodeId, HsaPcSamplingTraceId traceId)
{
    struct kfd_ioctl_pc_sample_args args = {0};
    uint32_t gpu_id;

    if (traceId == INVALID_TRACE_ID)
        return HSAKMT_STATUS_INVALID_HANDLE;

    CHECK_KFD_OPEN();

    HSAKMT_STATUS ret = hsakmt_validate_nodeid(&hsakmt_primary_kfd_ctx, NodeId, &gpu_id);
    if (ret != HSAKMT_STATUS_SUCCESS) {
        pr_err("[%s] invalid node ID: %d\n", __func__, NodeId);
        return ret;
    }

    if (hsakmt_enable_drm) {
        amdgpu_device_handle dev;

        ret = pcs_drm_get_device(NodeId, &dev);
        if (ret != HSAKMT_STATUS_SUCCESS)
            return ret;

        return pcs_drm_status(amdgpu_pc_sampling_start(dev, traceId));
    }

    args.op = KFD_IOCTL_PCS_OP_START;
    args.gpu_id = gpu_id;
    args.trace_id = traceId;

    int err = hsakmt_ioctl(hsakmt_primary_kfd_ctx.fd, AMDKFD_IOC_PC_SAMPLE, &args);
    if (err) {
        switch (errno) {
        case EINVAL:
            return HSAKMT_STATUS_INVALID_PARAMETER;
        case ENOMEM:
            return HSAKMT_STATUS_OUT_OF_RESOURCES;
        case EBUSY:
            return HSAKMT_STATUS_UNAVAILABLE;
        case EALREADY:
            return HSAKMT_STATUS_KERNEL_ALREADY_OPENED;
        default:
            return HSAKMT_STATUS_ERROR;
        }
    }

    return HSAKMT_STATUS_SUCCESS;
}

HSAKMT_STATUS HSAKMTAPI hsaKmtPcSamplingStop(HSAuint32 NodeId, HsaPcSamplingTraceId traceId)
{
    struct kfd_ioctl_pc_sample_args args = {0};
    uint32_t gpu_id;

    if (traceId == INVALID_TRACE_ID)
        return HSAKMT_STATUS_INVALID_HANDLE;

    CHECK_KFD_OPEN();

    HSAKMT_STATUS ret = hsakmt_validate_nodeid(&hsakmt_primary_kfd_ctx, NodeId, &gpu_id);
    if (ret != HSAKMT_STATUS_SUCCESS) {
        pr_err("[%s] invalid node ID: %d\n", __func__, NodeId);
        return ret;
    }

    if (hsakmt_enable_drm) {
        amdgpu_device_handle dev;

        ret = pcs_drm_get_device(NodeId, &dev);
        if (ret != HSAKMT_STATUS_SUCCESS)
            return ret;

        return pcs_drm_status(amdgpu_pc_sampling_stop(dev, traceId));
    }

    args.op = KFD_IOCTL_PCS_OP_STOP;
    args.gpu_id = gpu_id;
    args.trace_id = traceId;

    int err = hsakmt_ioctl(hsakmt_primary_kfd_ctx.fd, AMDKFD_IOC_PC_SAMPLE, &args);
    if (err) {
        switch (errno) {
        case EINVAL:
            return HSAKMT_STATUS_INVALID_PARAMETER;
        case EALREADY:
            return HSAKMT_STATUS_KERNEL_ALREADY_OPENED;
        default:
            return HSAKMT_STATUS_ERROR;
        }
    }
    return HSAKMT_STATUS_SUCCESS;
}
