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

#include <optional>
#include "../commons.h"
#include "roc_decoder.h"

namespace {

// Makes a HIP device current for the scope and restores the calling thread's device on exit.
// HIP's current device is per thread, so a decoder's HIP calls (importing and freeing the
// interop memory) must select its device whichever thread calls in.
class DeviceGuard {
public:
    explicit DeviceGuard(int device_id) : device_id_(device_id) {
        status_ = hipGetDevice(&prev_device_id_);
        if (status_ == hipSuccess && prev_device_id_ != device_id_) {
            status_ = hipSetDevice(device_id_);
            switched_ = status_ == hipSuccess;
        }
        if (status_ != hipSuccess) {
            CriticalLog(g_rocdec_logger, "Failed to make HIP device " + ROCDEC_TOSTR(device_id_) + " current: " + ROCDEC_STR(hipGetErrorName(status_)));
        }
    }
    ~DeviceGuard() {
        if (switched_) {
            hipError_t hip_status = hipSetDevice(prev_device_id_);
            if (hip_status != hipSuccess) {
                CriticalLog(g_rocdec_logger, "Failed to restore HIP device " + ROCDEC_TOSTR(prev_device_id_) + ": " + ROCDEC_STR(hipGetErrorName(hip_status)));
            }
        }
    }
    bool Ok() const { return status_ == hipSuccess; }
    DeviceGuard(const DeviceGuard &) = delete;
    DeviceGuard &operator=(const DeviceGuard &) = delete;

private:
    int device_id_;
    int prev_device_id_ = 0;
    bool switched_ = false;
    hipError_t status_ = hipSuccess;
};

// Scaling to target_width x target_height is not implemented, and rocDecGetVideoFrame returns the whole decoded
// surface. Accept only a target that asks for no scaling: 0, or the display_rect size (rounded up to even, as
// the size is documented to be aligned to 2). An empty display_rect stands for the coded width x height.
bool IsTargetSizeSupported(int16_t left, int16_t top, int16_t right, int16_t bottom, uint32_t width, uint32_t height,
                           uint32_t target_width, uint32_t target_height) {
    bool has_display_area = right > left && bottom > top;
    uint32_t disp_width = has_display_area ? right - left : width;
    uint32_t disp_height = has_display_area ? bottom - top : height;
    auto matches = [](uint32_t target, uint32_t disp) { return target == 0 || target == disp || target == ((disp + 1) & ~1u); };
    if (matches(target_width, disp_width) && matches(target_height, disp_height)) {
        return true;
    }
    CriticalLog(g_rocdec_logger, "Scaling is not supported: target size " + ROCDEC_TOSTR(target_width) + "x" + ROCDEC_TOSTR(target_height) +
                " differs from the display size " + ROCDEC_TOSTR(disp_width) + "x" + ROCDEC_TOSTR(disp_height) + ".");
    return false;
}

// The parser reports min_num_decode_surfaces as a uint8_t, and SubmitDecode treats a reference picture index of 0xFF
// as no picture, so a decoder can't use more than 255 surfaces. The count is checked before any surface is created or
// released: every surface takes device memory and host bookkeeping, so a huge count would exhaust them inside the call.
constexpr uint32_t kMaxNumDecodeSurfaces = 255;

bool IsNumDecodeSurfacesValid(uint32_t num_decode_surfaces) {
    if (num_decode_surfaces >= 1 && num_decode_surfaces <= kMaxNumDecodeSurfaces) {
        return true;
    }
    CriticalLog(g_rocdec_logger, "Invalid number of decode surfaces " + ROCDEC_TOSTR(num_decode_surfaces) + ": it must be 1 to " +
                ROCDEC_TOSTR(kMaxNumDecodeSurfaces) + ".");
    return false;
}

}  // namespace

RocDecoder::RocDecoder(RocDecoderCreateInfo& decoder_create_info): va_video_decoder_{decoder_create_info}, decoder_create_info_{decoder_create_info},
    device_id_{decoder_create_info.device_id} {
}

 RocDecoder::~RocDecoder() {
    // The interop memory belongs to the decoder's device. Switch only when there is some to free:
    // a decoder that never imported a frame (or failed to initialize, e.g. on an invalid device)
    // has none. If the device can't be made current, still try to free it; the guard has logged
    // the failure.
    std::optional<DeviceGuard> device_guard;
    for (const auto &interop : hip_interop_) {
        if (interop.hip_mapped_device_mem != nullptr || interop.hip_ext_mem != nullptr) {
            device_guard.emplace(device_id_);
            break;
        }
    }
    // clean up the VA-API/HIP interop memories
    for(auto i = 0; i < hip_interop_.size(); i++) {
        if (hip_interop_[i].hip_mapped_device_mem != nullptr) {
            hipError_t hip_status = hipFree(hip_interop_[i].hip_mapped_device_mem);
            if (hip_status != hipSuccess) {
                CriticalLog(g_rocdec_logger, "hipFree failed for picture idx = " + ROCDEC_TOSTR(i));
            }
        }
        if (hip_interop_[i].hip_ext_mem != nullptr) {
            hipError_t hip_status = hipDestroyExternalMemory(hip_interop_[i].hip_ext_mem);
            if (hip_status != hipSuccess) {
                CriticalLog(g_rocdec_logger, "hipDestroyExternalMemory failed for picture idx = " + ROCDEC_TOSTR(i));
            }
        }
#ifdef _WIN32
        if (hip_interop_[i].d3d12_shared_handle != nullptr) {
            CloseHandle(hip_interop_[i].d3d12_shared_handle);
        }
#endif
    }
}

 rocDecStatus RocDecoder::InitializeDecoder() {
    FunctionEntryLogWithArgs(g_rocdec_logger, "");
    rocDecStatus rocdec_status = ROCDEC_SUCCESS;
    if (!IsNumDecodeSurfacesValid(decoder_create_info_.num_decode_surfaces)) {
        FunctionExitLog(g_rocdec_logger);
        return ROCDEC_INVALID_PARAMETER;
    }
    const auto &rect = decoder_create_info_.display_rect;
    if (!IsTargetSizeSupported(rect.left, rect.top, rect.right, rect.bottom, decoder_create_info_.width, decoder_create_info_.height,
                               decoder_create_info_.target_width, decoder_create_info_.target_height)) {
        FunctionExitLog(g_rocdec_logger);
        return ROCDEC_NOT_SUPPORTED;
    }
    hip_interop_.resize(decoder_create_info_.num_decode_surfaces);
    for (auto i = 0; i < hip_interop_.size(); i++) {
        memset((void *)&hip_interop_[i], 0, sizeof(hip_interop_[i]));
    }
    rocdec_status = va_video_decoder_.InitializeDecoder();
    if (rocdec_status != ROCDEC_SUCCESS) {
        CriticalLog(g_rocdec_logger, "Failed to initialize the VAAPI Video decoder.");
        FunctionExitLog(g_rocdec_logger);
        return rocdec_status;
    }
    FunctionExitLog(g_rocdec_logger);
    return rocdec_status;
 }

rocDecStatus RocDecoder::DecodeFrame(RocdecPicParams *pic_params) {
    FunctionEntryLogWithArgs(g_rocdec_logger, RocDecFmtPtr(pic_params));
    rocDecStatus rocdec_status = ROCDEC_SUCCESS;
    rocdec_status = va_video_decoder_.SubmitDecode(pic_params);
    if (rocdec_status != ROCDEC_SUCCESS) {
        ErrorLog(g_rocdec_logger, "Decode submission is not successful.");
    }
    FunctionExitLog(g_rocdec_logger);
    return rocdec_status;
}

rocDecStatus RocDecoder::GetDecodeStatus(int pic_idx, RocdecDecodeStatus* decode_status) {
    FunctionEntryLogWithArgs(g_rocdec_logger, ROCDEC_TOSTR(pic_idx) + ", " + RocDecFmtPtr(decode_status));
    rocDecStatus rocdec_status = ROCDEC_SUCCESS;
    rocdec_status = va_video_decoder_.GetDecodeStatus(pic_idx, decode_status);
    if (rocdec_status != ROCDEC_SUCCESS) {
        ErrorLog(g_rocdec_logger, "Failed to query the decode status.");
    }
    FunctionExitLog(g_rocdec_logger);
    return rocdec_status;
}

rocDecStatus RocDecoder::ReconfigureDecoder(RocdecReconfigureDecoderInfo *reconfig_params) {
    FunctionEntryLogWithArgs(g_rocdec_logger, RocDecFmtPtr(reconfig_params));
    if (reconfig_params == nullptr || reconfig_params->width == 0 || reconfig_params->height == 0 ||
        !IsNumDecodeSurfacesValid(reconfig_params->num_decode_surfaces) || reconfig_params->bit_depth_minus_8 > 2) {
        FunctionExitLog(g_rocdec_logger);
        return ROCDEC_INVALID_PARAMETER;
    }
    const auto &rect = reconfig_params->display_rect;
    if (!IsTargetSizeSupported(rect.left, rect.top, rect.right, rect.bottom, reconfig_params->width, reconfig_params->height,
                               reconfig_params->target_width, reconfig_params->target_height)) {
        FunctionExitLog(g_rocdec_logger);
        return ROCDEC_NOT_SUPPORTED;
    }
    // Freeing the interop memory below must run on the decoder's device.
    DeviceGuard device_guard(device_id_);
    if (!device_guard.Ok()) {
        FunctionExitLog(g_rocdec_logger);
        return ROCDEC_RUNTIME_ERROR;
    }
    rocDecStatus rocdec_status;
    for (int pic_idx = 0; pic_idx < hip_interop_.size(); pic_idx++) {
        rocdec_status = FreeVideoFrame(pic_idx);
        if (rocdec_status != ROCDEC_SUCCESS) {
            ErrorLog(g_rocdec_logger, "Releasing the video frame for picture idx = " + ROCDEC_TOSTR(pic_idx) + " failed during reconfiguration.");
            FunctionExitLog(g_rocdec_logger);
            return rocdec_status;
        }
    }
    if (hip_interop_.size() != reconfig_params->num_decode_surfaces) {
        hip_interop_.resize(reconfig_params->num_decode_surfaces);
    }
    rocdec_status = va_video_decoder_.ReconfigureDecoder(reconfig_params);
    if (rocdec_status != ROCDEC_SUCCESS) {
        CriticalLog(g_rocdec_logger, "Reconfiguration of the decoder failed.");
        FunctionExitLog(g_rocdec_logger);
        return rocdec_status;
    }
    FunctionExitLog(g_rocdec_logger);
    return rocdec_status;
}

#ifndef _WIN32
// Import the surface into HIP on first use. The caller must have validated pic_idx, waited for the
// decode to finish, and made the decoder's device current (DeviceGuard).
rocDecStatus RocDecoder::EnsureInterop(int pic_idx) {
    FunctionEntryLogWithArgs(g_rocdec_logger, ROCDEC_TOSTR(pic_idx));
    rocDecStatus rocdec_status = ROCDEC_SUCCESS;
    // do the VA-API/HIP interop once per surface and save it for reusing
    if (hip_interop_[pic_idx].hip_mapped_device_mem == nullptr) {
        hipExternalMemoryHandleDesc external_mem_handle_desc = {};
        hipExternalMemoryBufferDesc external_mem_buffer_desc = {};
        // Linux path: export as DRM PRIME FD
        VADRMPRIMESurfaceDescriptor va_drm_prime_surface_desc = {};

        rocdec_status = va_video_decoder_.ExportSurface(pic_idx, va_drm_prime_surface_desc);
        if (rocdec_status != ROCDEC_SUCCESS) {
            ErrorLog(g_rocdec_logger, "Failed to export surface for picture idx = " + ROCDEC_TOSTR(pic_idx));
            FunctionExitLog(g_rocdec_logger);
            return rocdec_status;
        }

        if (va_drm_prime_surface_desc.num_layers == 0 || va_drm_prime_surface_desc.num_layers > 3) {
            ErrorLog(g_rocdec_logger, "VA-API returned an unsupported value for num_layers. num_layers = " + ROCDEC_TOSTR(va_drm_prime_surface_desc.num_layers));
            FunctionExitLog(g_rocdec_logger);
            return ROCDEC_RUNTIME_ERROR;
        }

        external_mem_handle_desc.type = hipExternalMemoryHandleTypeOpaqueFd;
        external_mem_handle_desc.handle.fd = va_drm_prime_surface_desc.objects[0].fd;
        external_mem_handle_desc.size = va_drm_prime_surface_desc.objects[0].size;

        CHECK_HIP(hipImportExternalMemory(&hip_interop_[pic_idx].hip_ext_mem, &external_mem_handle_desc));

        external_mem_buffer_desc.size = va_drm_prime_surface_desc.objects[0].size;
        CHECK_HIP(hipExternalMemoryGetMappedBuffer((void**)&hip_interop_[pic_idx].hip_mapped_device_mem, hip_interop_[pic_idx].hip_ext_mem, &external_mem_buffer_desc));

        hip_interop_[pic_idx].width = va_drm_prime_surface_desc.width;
        hip_interop_[pic_idx].height = va_drm_prime_surface_desc.height;

        for (int i = 0; i < va_drm_prime_surface_desc.num_layers; i++) {
            hip_interop_[pic_idx].offset[i] = va_drm_prime_surface_desc.layers[i].offset[0];
            hip_interop_[pic_idx].pitch[i] = va_drm_prime_surface_desc.layers[i].pitch[0];
        }

        hip_interop_[pic_idx].num_layers = va_drm_prime_surface_desc.num_layers;

        for (auto i = 0; i < va_drm_prime_surface_desc.num_objects; ++i) {
            close(va_drm_prime_surface_desc.objects[i].fd);
        }
    }
    FunctionExitLog(g_rocdec_logger);
    return rocdec_status;
}
#endif

rocDecStatus RocDecoder::GetVideoFrame(int pic_idx, void *dev_mem_ptr[3], uint32_t horizontal_pitch[3], RocdecProcParams *vid_postproc_params) {
    FunctionEntryLogWithArgs(g_rocdec_logger, ROCDEC_TOSTR(pic_idx) + ", " + RocDecFmtPtr(dev_mem_ptr) + ", " +
                             RocDecFmtPtr(horizontal_pitch) + ", " + RocDecFmtPtr(vid_postproc_params));
    if (pic_idx >= hip_interop_.size() || dev_mem_ptr == nullptr || vid_postproc_params == nullptr) {
        CriticalLog(g_rocdec_logger, "Invalid parameters.");
        FunctionExitLog(g_rocdec_logger);
        return ROCDEC_INVALID_PARAMETER;
    }
    // Import the interop memory on the decoder's device, whichever thread calls in.
    DeviceGuard device_guard(device_id_);
    if (!device_guard.Ok()) {
        FunctionExitLog(g_rocdec_logger);
        return ROCDEC_RUNTIME_ERROR;
    }
    rocDecStatus rocdec_status = ROCDEC_SUCCESS;

    // wait on current surface to make sure that it is ready for the HIP interop
    rocdec_status = va_video_decoder_.SyncSurface(pic_idx);
    if (rocdec_status != ROCDEC_SUCCESS) {
        ErrorLog(g_rocdec_logger, "Failed to export surface for picture idx = " + ROCDEC_TOSTR(pic_idx));
        FunctionExitLog(g_rocdec_logger);
        return rocdec_status;
    }

#ifndef _WIN32
    rocdec_status = EnsureInterop(pic_idx);
    if (rocdec_status != ROCDEC_SUCCESS) {
        FunctionExitLog(g_rocdec_logger);
        return rocdec_status;
    }
#else
    // Windows interop: D3D12 NV12/P016 surfaces are tiled on AMD, so each frame is
    // GPU-copied (CopyTextureRegion) from the tiled decode texture into a linear staging
    // buffer, which is then imported into HIP. The HIP import is set up once per surface
    // slot on the first frame and reused; only the tiled→linear copy repeats per frame.
    rocdec_status = va_video_decoder_.CopyToStagingBuffer(pic_idx);
    if (rocdec_status != ROCDEC_SUCCESS) {
        ErrorLog(g_rocdec_logger, "CopyToStagingBuffer failed for pic_idx=" + ROCDEC_TOSTR(pic_idx));
        FunctionExitLog(g_rocdec_logger);
        return rocdec_status;
    }

    if (hip_interop_[pic_idx].hip_mapped_device_mem == nullptr) {
        D3D12Interop::StagingInteropInfo interop = {};
        rocdec_status = va_video_decoder_.ExportStagingInterop(pic_idx, interop);
        if (rocdec_status != ROCDEC_SUCCESS) {
            ErrorLog(g_rocdec_logger, "ExportStagingInterop failed for pic_idx=" + ROCDEC_TOSTR(pic_idx));
            FunctionExitLog(g_rocdec_logger);
            return rocdec_status;
        }
        InfoLog(g_rocdec_logger, "Staging buffer size for pic_idx=" + ROCDEC_TOSTR(pic_idx) +
                ": " + ROCDEC_TOSTR(interop.size) + " bytes");

        hipExternalMemoryHandleDesc external_mem_handle_desc = {};
        external_mem_handle_desc.type = hipExternalMemoryHandleTypeD3D12Resource;
        external_mem_handle_desc.handle.win32.handle = interop.shared_handle;
        external_mem_handle_desc.size = interop.size;

        hipError_t hip_status = hipImportExternalMemory(&hip_interop_[pic_idx].hip_ext_mem, &external_mem_handle_desc);
        if (hip_status != hipSuccess) {
            CriticalLog(g_rocdec_logger, ROCDEC_STR("HIP failure: hipImportExternalMemory failed with status: ") + ROCDEC_STR(hipGetErrorName(hip_status)));
            CloseHandle(interop.shared_handle);
            FunctionExitLog(g_rocdec_logger);
            return ROCDEC_RUNTIME_ERROR;
        }

        hipExternalMemoryBufferDesc buf_desc = {};
        buf_desc.size = interop.size;
        hip_status = hipExternalMemoryGetMappedBuffer((void**)&hip_interop_[pic_idx].hip_mapped_device_mem,
                                                      hip_interop_[pic_idx].hip_ext_mem, &buf_desc);
        if (hip_status != hipSuccess) {
            CriticalLog(g_rocdec_logger, ROCDEC_STR("HIP failure: hipExternalMemoryGetMappedBuffer failed with status: ") + ROCDEC_STR(hipGetErrorName(hip_status)));
            hipDestroyExternalMemory(hip_interop_[pic_idx].hip_ext_mem);
            hip_interop_[pic_idx].hip_ext_mem = nullptr;
            CloseHandle(interop.shared_handle);
            FunctionExitLog(g_rocdec_logger);
            return ROCDEC_RUNTIME_ERROR;
        }

        hip_interop_[pic_idx].width = decoder_create_info_.width;
        hip_interop_[pic_idx].height = decoder_create_info_.height;
        hip_interop_[pic_idx].num_layers = interop.num_planes;
        for (uint32_t i = 0; i < interop.num_planes && i < 3; i++) {
            hip_interop_[pic_idx].pitch[i] = interop.pitches[i];
            hip_interop_[pic_idx].offset[i] = interop.offsets[i];
        }
        hip_interop_[pic_idx].d3d12_shared_handle = interop.shared_handle;
        InfoLog(g_rocdec_logger, "Staging D3D12<->HIP interop active for pic_idx=" + ROCDEC_TOSTR(pic_idx));
    }
#endif

    for (uint32_t i = 0; i < hip_interop_[pic_idx].num_layers; i++) {
        dev_mem_ptr[i] = hip_interop_[pic_idx].hip_mapped_device_mem + hip_interop_[pic_idx].offset[i];
        horizontal_pitch[i] = hip_interop_[pic_idx].pitch[i];
    }
    FunctionExitLog(g_rocdec_logger);
    return rocdec_status;
}

rocDecStatus RocDecoder::FreeVideoFrame(int pic_idx) {
    FunctionEntryLogWithArgs(g_rocdec_logger, ROCDEC_TOSTR(pic_idx));
    if (pic_idx >= hip_interop_.size()) {
        FunctionExitLog(g_rocdec_logger);
        return ROCDEC_INVALID_PARAMETER;
    }

    if (hip_interop_[pic_idx].hip_mapped_device_mem != nullptr)
        CHECK_HIP(hipFree(hip_interop_[pic_idx].hip_mapped_device_mem));
    if (hip_interop_[pic_idx].hip_ext_mem != nullptr)
        CHECK_HIP(hipDestroyExternalMemory(hip_interop_[pic_idx].hip_ext_mem));
#ifdef _WIN32
    if (hip_interop_[pic_idx].d3d12_shared_handle != nullptr)
        CloseHandle(hip_interop_[pic_idx].d3d12_shared_handle);
#endif

    memset((void *)&hip_interop_[pic_idx], 0, sizeof(hip_interop_[pic_idx]));
    FunctionExitLog(g_rocdec_logger);
    return ROCDEC_SUCCESS;
}
