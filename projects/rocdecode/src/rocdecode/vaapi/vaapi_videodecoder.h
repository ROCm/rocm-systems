/*
Copyright (c) 2023 - 2026 Advanced Micro Devices, Inc. All rights reserved.

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in
all copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT.  IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
THE SOFTWARE.
*/

#pragma once

#include <iostream>
#include <fstream>
#include <sstream>
#include <vector>
#include <string>
#include <cstring>
#include <memory>
#include <mutex>
#include <algorithm>
#include <unordered_map>

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <d3d12.h>
#include <dxgi1_2.h>
#include <va/va_win32.h>
#include "d3d12_interop.h"
#else
#include <fcntl.h>
#include <unistd.h>
#include <dirent.h>
#include <sys/stat.h>
#include <libdrm/amdgpu_drm.h>
#include <libdrm/amdgpu.h>
#include <va/va_drm.h>
#endif

#include <va/va.h>
#include <va/va_drmcommon.h>
#include "vaapi_loader.h"
#include "../../commons.h"
#include "../../../api/rocdecode/rocdecode.h"

#define CHECK_HIP(call) {\
    hipError_t hip_status = call;\
    if (hip_status != hipSuccess) {\
        CriticalLog(g_rocdec_logger, ROCDEC_STR("HIP failure: ") + #call + " failed with 'status: " + ROCDEC_STR(hipGetErrorName(hip_status)) + "' at " + __FILE__ + ":" + ROCDEC_TOSTR(__LINE__));\
        return ROCDEC_RUNTIME_ERROR;\
    }\
}

#define CHECK_VAAPI(call) {\
    VAStatus va_status = call;\
    if (va_status != VA_STATUS_SUCCESS) {\
        CriticalLog(g_rocdec_logger, ROCDEC_STR("VAAPI failure: ") + #call + " failed with 'status: " + ROCDEC_TOSTR(va_status) + ": " + ROCDEC_STR(vaErrorStr(va_status)) + "' at " + __FILE__ + ":" + ROCDEC_TOSTR(__LINE__));\
        return ROCDEC_RUNTIME_ERROR;\
    }\
}

#define INIT_SLICE_PARAM_LIST_NUM 16 // initial slice parameter buffer list size

#ifndef _WIN32
typedef enum {
    kSpx = 0, // Single Partition Accelerator
    kDpx = 1, // Dual Partition Accelerator
    kTpx = 2, // Triple Partition Accelerator
    kQpx = 3, // Quad Partition Accelerator
    kCpx = 4, // Core Partition Accelerator
} ComputePartition;
#endif

/**
 * @brief Capabilities of a single VLD-capable VA profile.
 *
 * Filled by DecodeSurfaceAttribs() from the VASurfaceAttrib list of a VLD config, so that
 * both platforms share one VA_FOURCC_* -> rocDecVideoSurfaceFormat mapping. On Linux the
 * record is transient, probed on demand by CheckDecCapForCodecType(). On Windows the probe
 * VADisplay is terminated as soon as GetVaContext() has finished enumerating profiles, so
 * the record is cached and every later capability query is answered from it rather than
 * from the VA driver. See VaContext::ProbeAllProfileCaps().
 */
typedef struct {
    uint32_t rt_format_attrib;
    // rocDecVideoSurfaceFormat bitmask derived from the VA_FOURCC_* values reported by
    // VASurfaceAttribPixelFormat.
    uint32_t output_format_mask;
    uint32_t max_width;
    uint32_t max_height;
    uint32_t min_width;
    uint32_t min_height;
} VaProfileCaps;

/**
 * @brief Decodes the VASurfaceAttrib list of a VLD config into a VaProfileCaps record.
 *
 * Fields with no matching attribute in the list are left untouched, so pass a value-
 * initialized record to get zeros for anything the driver does not report.
 */
void DecodeSurfaceAttribs(const VASurfaceAttrib *attr_list, unsigned int attr_count, VaProfileCaps &caps);

typedef struct {
    int device_id;
    std::string gpu_uuid;
    std::string gpu_pci_bdf;
#ifndef _WIN32
    int drm_fd;
#else
    LUID adapter_luid;
    // Capabilities of every VLD-capable profile, probed once while the probe display was alive.
    std::unordered_map<VAProfile, VaProfileCaps> profile_caps;
#endif
    VADisplay va_display;
    hipDeviceProp_t hip_dev_prop;
    uint32_t num_dec_engines;
    int num_va_profiles;
    std::vector<VAProfile> va_profile_list; // supported profiles by the current GPU
    VAProfile va_profile; // current profile used
    VAConfigID va_config_id;
    bool config_attributes_probed;
    uint32_t rt_format_attrib;
    uint32_t output_format_mask;
    uint32_t max_width;
    uint32_t max_height;
    uint32_t min_width;
    uint32_t min_height;
} VaContextInfo;

class VaapiVideoDecoder {
public:
    VaapiVideoDecoder(RocDecoderCreateInfo &decoder_create_info);
    ~VaapiVideoDecoder();
    rocDecStatus InitializeDecoder();
    rocDecStatus SubmitDecode(const RocdecPicParams *pPicParams);
    rocDecStatus GetDecodeStatus(int pic_idx, RocdecDecodeStatus* decode_status);
#ifndef _WIN32
    rocDecStatus ExportSurface(int pic_idx, VADRMPRIMESurfaceDescriptor &va_drm_prime_surface_desc);
#else
    // Interop path (forwarders into D3D12Interop): tiled D3D12 decode texture ->
    // linear staging buffer -> HIP import. Implementation lives in d3d12_interop.cpp.
    rocDecStatus CopyToStagingBuffer(int pic_idx);
    rocDecStatus ExportStagingInterop(int pic_idx, D3D12Interop::StagingInteropInfo &out);
#endif
    rocDecStatus SyncSurface(int pic_idx);
    rocDecStatus ReconfigureDecoder(RocdecReconfigureDecoderInfo *reconfig_params);

private:
    // Keeps the VA loader alive until this decoder's destructor has made its last VA call,
    // even if VaContext is destroyed first (e.g. a decoder released from a static object at exit).
    std::shared_ptr<VaapiLoader> va_loader_;
    RocDecoderCreateInfo decoder_create_info_;
    bool output_surface_format_override_;
    VADisplay va_display_;
    VAConfigAttrib va_config_attrib_;
    VAConfigID va_config_id_;
    VAProfile va_profile_;
    VAContextID va_context_id_;
    std::vector<VASurfaceID> va_surface_ids_;
    bool supports_modifiers_;
#ifdef _WIN32
    // All D3D12 device/resource/staging state lives in this helper (see d3d12_interop.h).
    std::unique_ptr<D3D12Interop> d3d12_interop_;
#endif

    VABufferID pic_params_buf_id_;
    VABufferID iq_matrix_buf_id_;
    std::vector<VABufferID> slice_params_buf_id_ = std::vector<VABufferID>(INIT_SLICE_PARAM_LIST_NUM, 0);
    uint32_t num_slices_;
    VABufferID slice_data_buf_id_;

    void SetNativeOutputFormat();
    void ValidateOutputFormat();
    void CheckOutputFormat();
    // Returns ROCDEC_NOT_SUPPORTED if the caps report the codec config as unsupported or don't include output_format, or
    // the error from rocDecGetDecoderCaps if the query fails. Also returns the caps it queried in decode_caps.
    rocDecStatus CheckCodecConfigSupport(int device_id, rocDecVideoCodec codec_type, rocDecVideoChromaFormat chroma_format, uint32_t bit_depth_minus8, rocDecVideoSurfaceFormat output_format, RocdecDecodeCaps &decode_caps);
    rocDecStatus CreateDecoderConfig();
    rocDecStatus CreateSurfaces();
    rocDecStatus CreateContext();
    rocDecStatus DestroySurfacesAndContext();
    rocDecStatus DestroyDataBuffers();
    // A failed reconfiguration leaves the decoder without a VA context until a later reconfiguration succeeds
    bool IsConfigured() const { return va_context_id_ != 0; }
};

// The VaContext singleton class providing access to the the GPU VA services
class VaContext {
public:
    int num_devices_;
    std::vector<VaContextInfo> va_contexts_;

    static VaContext& GetInstance() {
        static VaContext instance;
        return instance;
    }
    rocDecStatus GetVaContext(int device_id, uint32_t *va_ctx_id);
    rocDecStatus GetVaDisplay(uint32_t va_ctx_id, VADisplay *va_display);
    rocDecStatus CheckDecCapForCodecType(RocdecDecodeCaps *dec_cap);
    std::shared_ptr<VaapiLoader> GetVaLoader() { return va_loader_; }
#ifdef _WIN32
    rocDecStatus GetAdapterLuid(int device_id, LUID *adapter_luid);
#endif

private:
    std::mutex mutex;
#ifndef _WIN32
    /**
     * @brief A map that associates GPU UUIDs with their corresponding render node indices.
     *
     * This unordered map uses GPU UUIDs as keys (std::string) and maps them to their
     * respective render node indices (int). It provides a fast lookup mechanism to
     * retrieve the render node index for a given GPU UUID.
     */
    std::unordered_map<std::string, int> gpu_uuids_to_render_nodes_map_;
    std::unordered_map<std::string, ComputePartition> gpu_uuids_to_compute_partition_map_;

    // GPU PCI BDF -> render node index / compute partition (primary match key).
    std::unordered_map<std::string, int> gpu_pci_bdf_to_render_nodes_map_;
    std::unordered_map<std::string, ComputePartition> gpu_pci_bdf_to_compute_partition_map_;
#else
    // Probes the capabilities of every VLD-capable profile into profile_caps. Must be called
    // with the probe display still alive and the mutex held; a failure on an individual profile
    // is skipped rather than propagated, leaving that profile reported as unsupported.
    void ProbeAllProfileCaps(uint32_t va_ctx_idx);
#endif
    VaContext();
    VaContext(const VaContext&) = delete;
    VaContext& operator = (const VaContext) = delete;
    ~VaContext();

    // Owns the dlopen handle and VA function pointer table, shared with every
    // VaapiVideoDecoder so the loader outlives all VADisplay handles regardless
    // of whether VaContext or a decoder is destroyed last.
    std::shared_ptr<VaapiLoader> va_loader_;

    rocDecStatus InitHIP(int device_id, hipDeviceProp_t& hip_dev_prop);
#ifndef _WIN32
    rocDecStatus InitVAAPI(int va_ctx_idx, std::string drm_node);
    void GetVisibleDevices(std::vector<int>& visible_devices_vetor);
    void GetDrmNodeOffset(std::string device_name, uint8_t device_id, std::vector<int>& visible_devices, ComputePartition current_compute_partition, int &offset);
    void GetGpuUuids();

    // Returns the lowercased PCI BDF (function suffix stripped) for a render node, or "" if not a PCI device.
    std::string GetRenderNodeBusId(const std::string& render_node_name);

    // Returns the lowest-numbered /dev/dri/renderD* node, or "" if none.
    std::string GetFirstAvailableDrmNode();
#else
    rocDecStatus InitVAAPI(int va_ctx_idx, const LUID* adapter_luid);
#endif
};
