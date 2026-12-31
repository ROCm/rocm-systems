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

#include "vaapi_videodecoder.h"

#include <algorithm>
#include <cctype>
#include <stdlib.h>

// ---------------------------------------------------------------------------
// VA-API call redirection through the dlopen vtable.
//
// All va*() calls in this translation unit are macro-redirected through
// g_va_loader->fn.*, which resolves to the isolated librocm_sysdeps_va.so.2
// loaded with dlopen(RTLD_NOW | RTLD_LOCAL | RTLD_DEEPBIND). This prevents system libva.so.2
// (e.g. loaded by libavcodec in the same process) from winning the symbol
// table and intercepting rocdecode's VA calls.
//
// On Windows the vtable is populated from rocm_sysdeps_va_win32.dll and
// rocm_sysdeps_va.dll loaded at runtime via LoadLibraryExW, so rocdecode.dll
// carries no link-time dependency on the sysdeps VA DLLs.
//
// Macros are defined here, after the headers, so that:
//  - Type declarations from <va/va.h> are still visible for the compiler.
//  - The CHECK_VAAPI macro (which calls vaErrorStr at invocation time, not
//    definition time) is also transparently redirected.
// ---------------------------------------------------------------------------
static VaapiLoader *g_va_loader = nullptr;

// clang-format off
#ifdef _WIN32
#define vaGetDisplayWin32(...)        (g_va_loader->fn.vaGetDisplayWin32(__VA_ARGS__))
#else
#define vaGetDisplayDRM(...)          (g_va_loader->fn.vaGetDisplayDRM(__VA_ARGS__))
#endif
#define vaInitialize(...)             (g_va_loader->fn.vaInitialize(__VA_ARGS__))
#define vaTerminate(...)              (g_va_loader->fn.vaTerminate(__VA_ARGS__))
#define vaSetInfoCallback(...)        (g_va_loader->fn.vaSetInfoCallback(__VA_ARGS__))
#define vaQueryVendorString(...)      (g_va_loader->fn.vaQueryVendorString(__VA_ARGS__))
#define vaErrorStr(...)               (g_va_loader->fn.vaErrorStr(__VA_ARGS__))
#define vaMaxNumProfiles(...)         (g_va_loader->fn.vaMaxNumProfiles(__VA_ARGS__))
#define vaMaxNumEntrypoints(...)      (g_va_loader->fn.vaMaxNumEntrypoints(__VA_ARGS__))
#define vaQueryConfigProfiles(...)    (g_va_loader->fn.vaQueryConfigProfiles(__VA_ARGS__))
#define vaQueryConfigEntrypoints(...) (g_va_loader->fn.vaQueryConfigEntrypoints(__VA_ARGS__))
#define vaGetConfigAttributes(...)    (g_va_loader->fn.vaGetConfigAttributes(__VA_ARGS__))
#define vaCreateConfig(...)           (g_va_loader->fn.vaCreateConfig(__VA_ARGS__))
#define vaDestroyConfig(...)          (g_va_loader->fn.vaDestroyConfig(__VA_ARGS__))
#define vaQuerySurfaceAttributes(...) (g_va_loader->fn.vaQuerySurfaceAttributes(__VA_ARGS__))
#define vaCreateSurfaces(...)         (g_va_loader->fn.vaCreateSurfaces(__VA_ARGS__))
#define vaDestroySurfaces(...)        (g_va_loader->fn.vaDestroySurfaces(__VA_ARGS__))
#define vaCreateContext(...)          (g_va_loader->fn.vaCreateContext(__VA_ARGS__))
#define vaDestroyContext(...)         (g_va_loader->fn.vaDestroyContext(__VA_ARGS__))
#define vaCreateBuffer(...)           (g_va_loader->fn.vaCreateBuffer(__VA_ARGS__))
#define vaDestroyBuffer(...)          (g_va_loader->fn.vaDestroyBuffer(__VA_ARGS__))
#define vaBeginPicture(...)           (g_va_loader->fn.vaBeginPicture(__VA_ARGS__))
#define vaRenderPicture(...)          (g_va_loader->fn.vaRenderPicture(__VA_ARGS__))
#define vaEndPicture(...)             (g_va_loader->fn.vaEndPicture(__VA_ARGS__))
#define vaQuerySurfaceStatus(...)     (g_va_loader->fn.vaQuerySurfaceStatus(__VA_ARGS__))
#define vaSyncSurface(...)            (g_va_loader->fn.vaSyncSurface(__VA_ARGS__))
#define vaExportSurfaceHandle(...)    (g_va_loader->fn.vaExportSurfaceHandle(__VA_ARGS__))
// clang-format on

// Every rocDecVideoSurfaceFormat that stores 16 bits per sample. Used to keep the capability mask
// from advertising a 16-bit output format for 8-bit content.
static const uint16_t k16BitOutputFormatMask =
    (1 << rocDecVideoSurfaceFormat_P016) |
    (1 << rocDecVideoSurfaceFormat_YUV444_16Bit) |
    (1 << rocDecVideoSurfaceFormat_YUV420_16Bit) |
    (1 << rocDecVideoSurfaceFormat_YUV422_16Bit);

VaapiVideoDecoder::VaapiVideoDecoder(RocDecoderCreateInfo &decoder_create_info) : decoder_create_info_{decoder_create_info},
    output_surface_format_override_{false}, va_display_{0}, va_config_attrib_{{}}, va_config_id_{0}, va_profile_ {VAProfileNone},
    va_context_id_{0}, va_surface_ids_{}, supports_modifiers_{false},
    pic_params_buf_id_{0}, iq_matrix_buf_id_{0}, num_slices_{0},
    slice_data_buf_id_{0} {
#ifdef _WIN32
    d3d12_interop_ = std::make_unique<D3D12Interop>();
#endif
};

VaapiVideoDecoder::~VaapiVideoDecoder() {
    if (va_display_) {
        rocDecStatus rocdec_status = ROCDEC_SUCCESS;
        rocdec_status = DestroyDataBuffers();
        if (rocdec_status != ROCDEC_SUCCESS) {
            CriticalLog(g_rocdec_logger, "DestroyDataBuffers failed");
        }
        VAStatus va_status = VA_STATUS_SUCCESS;
        if (!va_surface_ids_.empty()) {
            va_status = vaDestroySurfaces(va_display_, va_surface_ids_.data(), static_cast<int>(va_surface_ids_.size()));
            if (va_status != VA_STATUS_SUCCESS) {
                CriticalLog(g_rocdec_logger, "vaDestroySurfaces failed");
            }
        }
#ifdef _WIN32
        // Release D3D12 resources after the VA surfaces that referenced them are destroyed.
        d3d12_interop_.reset();
#endif
        if (va_context_id_) {
            va_status = vaDestroyContext(va_display_, va_context_id_);
            if (va_status != VA_STATUS_SUCCESS) {
                CriticalLog(g_rocdec_logger, "vaDestroyContext failed");
            }
        }
        if (va_config_id_) {
            va_status = vaDestroyConfig(va_display_, va_config_id_);
            if (va_status != VA_STATUS_SUCCESS) {
                CriticalLog(g_rocdec_logger, "vaDestroyConfig failed");
            }
        }
        if (vaTerminate(va_display_) != VA_STATUS_SUCCESS) {
            CriticalLog(g_rocdec_logger, "Failed to terminate VA");
        }
    }
}

void VaapiVideoDecoder::ValidateOutputFormat() {
    // When content is 8-bit; a 16-bit output format would exceed the content bit depth.
    if (decoder_create_info_.bit_depth_minus_8 == 0) {
        rocDecVideoSurfaceFormat adjusted = decoder_create_info_.output_format;
        switch (decoder_create_info_.output_format) {
            case rocDecVideoSurfaceFormat_P016:
                adjusted = rocDecVideoSurfaceFormat_NV12;
                break;
            case rocDecVideoSurfaceFormat_YUV444_16Bit:
                adjusted = rocDecVideoSurfaceFormat_YUV444;
                break;
            case rocDecVideoSurfaceFormat_YUV420_16Bit:
                adjusted = rocDecVideoSurfaceFormat_YUV420;
                break;
            case rocDecVideoSurfaceFormat_YUV422_16Bit:
                adjusted = rocDecVideoSurfaceFormat_YUV422;
                break;
            default:
                break; // already an 8-bit format, no adjustment needed
        }
        if (adjusted != decoder_create_info_.output_format) {
            WarningLog(g_rocdec_logger, ("output_format (" + ROCDEC_TOSTR(static_cast<uint32_t>(decoder_create_info_.output_format)) +
                ") bit depth exceeds content bit depth (bit_depth_minus_8 = " +
                ROCDEC_TOSTR(decoder_create_info_.bit_depth_minus_8) + "). Adjusting output_format to " +
                ROCDEC_TOSTR(static_cast<uint32_t>(adjusted)) + "."));
            decoder_create_info_.output_format = adjusted;
        }
    }
}

void VaapiVideoDecoder::SetNativeOutputFormat() {
    switch (decoder_create_info_.chroma_format) {
        case rocDecVideoChromaFormat_Monochrome:
        case rocDecVideoChromaFormat_420:
            decoder_create_info_.output_format = (decoder_create_info_.bit_depth_minus_8 > 0) ? rocDecVideoSurfaceFormat_P016 : rocDecVideoSurfaceFormat_NV12;
            break;
        case rocDecVideoChromaFormat_422:
            decoder_create_info_.output_format = (decoder_create_info_.bit_depth_minus_8 > 0) ? rocDecVideoSurfaceFormat_YUV422_16Bit : rocDecVideoSurfaceFormat_YUV422;
            break;
        case rocDecVideoChromaFormat_444:
            decoder_create_info_.output_format = (decoder_create_info_.bit_depth_minus_8 > 0) ? rocDecVideoSurfaceFormat_YUV444_16Bit : rocDecVideoSurfaceFormat_YUV444;
            break;
        default:
            decoder_create_info_.output_format = rocDecVideoSurfaceFormat_NV12;
            break;
    }
}

void VaapiVideoDecoder::CheckOutputFormat() {
    if (decoder_create_info_.output_format == rocDecVideoSurfaceFormat_Native) {
        output_surface_format_override_ = false;
        // Resolve Native to the concrete format that matches the stream's chroma format and bit depth.
        SetNativeOutputFormat();
    } else {
        output_surface_format_override_ = true;
        ValidateOutputFormat();
    }
}

rocDecStatus VaapiVideoDecoder::InitializeDecoder() {
    FunctionEntryLogWithArgs(g_rocdec_logger, "");
    rocDecStatus rocdec_status = ROCDEC_SUCCESS;

    // Check if the output surface format is set by the user or native.
    CheckOutputFormat();

    // Before initializing the VAAPI, first check to see if the requested codec config is supported
    RocdecDecodeCaps decode_caps = {};
    rocdec_status = CheckCodecConfigSupport(decoder_create_info_.device_id, decoder_create_info_.codec_type, decoder_create_info_.chroma_format,
        decoder_create_info_.bit_depth_minus_8, decoder_create_info_.output_format, decode_caps);
    if (rocdec_status != ROCDEC_SUCCESS) {
        FunctionExitLog(g_rocdec_logger);
        return rocdec_status;
    }
    // A coded size outside the range in the caps would only fail later, when the VA surfaces or context are created,
    // and be reported as a runtime error. A maximum of 0 means the driver reported none, so it isn't checked.
    const uint32_t width = decoder_create_info_.width;
    const uint32_t height = decoder_create_info_.height;
    if (width < decode_caps.min_width || height < decode_caps.min_height ||
        (decode_caps.max_width != 0 && width > decode_caps.max_width) ||
        (decode_caps.max_height != 0 && height > decode_caps.max_height)) {
        CriticalLog(g_rocdec_logger, "The coded size " + ROCDEC_TOSTR(width) + "x" + ROCDEC_TOSTR(height) +
                    " is outside the supported range of " + ROCDEC_TOSTR(decode_caps.min_width) + "x" + ROCDEC_TOSTR(decode_caps.min_height) +
                    " to " + ROCDEC_TOSTR(decode_caps.max_width) + "x" + ROCDEC_TOSTR(decode_caps.max_height) + ".");
        FunctionExitLog(g_rocdec_logger);
        return ROCDEC_NOT_SUPPORTED;
    }

    VaContext& va_ctx = VaContext::GetInstance();
    va_loader_ = va_ctx.GetVaLoader();
    uint32_t va_ctx_id;
    if ((rocdec_status = va_ctx.GetVaContext(decoder_create_info_.device_id, &va_ctx_id)) != ROCDEC_SUCCESS) {
        CriticalLog(g_rocdec_logger, "Failed to get VA context.");
        FunctionExitLog(g_rocdec_logger);
        return rocdec_status;
    }
    if ((rocdec_status = va_ctx.GetVaDisplay(va_ctx_id, &va_display_)) != ROCDEC_SUCCESS) {
        CriticalLog(g_rocdec_logger, "Failed to get VA display.");
        FunctionExitLog(g_rocdec_logger);
        return rocdec_status;
    }
    rocdec_status = CreateDecoderConfig();
    if (rocdec_status != ROCDEC_SUCCESS) {
        CriticalLog(g_rocdec_logger, "Failed to create a VAAPI decoder configuration.");
        FunctionExitLog(g_rocdec_logger);
        return rocdec_status;
    }
    rocdec_status = CreateSurfaces();
    if (rocdec_status != ROCDEC_SUCCESS) {
        CriticalLog(g_rocdec_logger, "Failed to create VAAPI surfaces.");
        FunctionExitLog(g_rocdec_logger);
        return rocdec_status;
    }
    rocdec_status = CreateContext();
    if (rocdec_status != ROCDEC_SUCCESS) {
        CriticalLog(g_rocdec_logger, "Failed to create a VAAPI context.");
        FunctionExitLog(g_rocdec_logger);
        return rocdec_status;
    }
    FunctionExitLog(g_rocdec_logger);
    return rocdec_status;
}

rocDecStatus VaapiVideoDecoder::SubmitDecode(const RocdecPicParams *pPicParams) {
    FunctionEntryLogWithArgs(g_rocdec_logger, RocDecFmtPtr(pPicParams));
    void *pic_params_ptr, *iq_matrix_ptr, *slice_params_ptr;
    uint32_t pic_params_size, iq_matrix_size, slice_params_size;
    bool scaling_list_enabled = false;
    VASurfaceID curr_surface_id;
    // The picture indices are converted to VA surface IDs in this copy, so the caller's RocdecPicParams is only read,
    // whether the call succeeds or fails, and can be submitted again (to retry, or to another decoder).
    auto va_pic_params = pPicParams->pic_params;
    // VA surface IDs of the AV1 anchor frames, since anchor_frames_list points to the caller's array
    std::vector<int> va_anchor_frames;

    if (!IsConfigured()) {
        ErrorLog(g_rocdec_logger, "The VAAPI decoder has no valid configuration; a previous reconfiguration failed.");
        FunctionExitLog(g_rocdec_logger);
        return ROCDEC_RUNTIME_ERROR;
    }
    // Get the surface id for the current picture, assuming 1:1 mapping between DPB and VAAPI decoded surfaces.
    if (pPicParams->curr_pic_idx >= va_surface_ids_.size() || pPicParams->curr_pic_idx < 0) {
        ErrorLog(g_rocdec_logger, "curr_pic_idx exceeded the VAAPI surface pool limit.");
        FunctionExitLog(g_rocdec_logger);
        return ROCDEC_INVALID_PARAMETER;
    }
    curr_surface_id = va_surface_ids_[pPicParams->curr_pic_idx];

    // Upload data buffers
    switch (decoder_create_info_.codec_type) {
        case rocDecVideoCodec_HEVC: {
            va_pic_params.hevc.curr_pic.pic_idx = curr_surface_id;
            for (int i = 0; i < 15; i++) {
                if (va_pic_params.hevc.ref_frames[i].pic_idx != 0xFF) {
                    if (va_pic_params.hevc.ref_frames[i].pic_idx >= va_surface_ids_.size() || va_pic_params.hevc.ref_frames[i].pic_idx < 0) {
                        ErrorLog(g_rocdec_logger, "Reference frame index exceeded the VAAPI surface pool limit.");
                        FunctionExitLog(g_rocdec_logger);
                        return ROCDEC_INVALID_PARAMETER;
                    }
                    va_pic_params.hevc.ref_frames[i].pic_idx = va_surface_ids_[va_pic_params.hevc.ref_frames[i].pic_idx];
                }
            }
            pic_params_ptr = (void*)&va_pic_params.hevc;
            pic_params_size = sizeof(RocdecHevcPicParams);

            if (va_pic_params.hevc.pic_fields.bits.scaling_list_enabled_flag) {
                scaling_list_enabled = true;
                iq_matrix_ptr = (void*)&pPicParams->iq_matrix.hevc;
                iq_matrix_size = sizeof(RocdecHevcIQMatrix);
            }

            slice_params_ptr = (void*)pPicParams->slice_params.hevc;
            slice_params_size = sizeof(RocdecHevcSliceParams);

            if ((pic_params_size != sizeof(VAPictureParameterBufferHEVC)) || (scaling_list_enabled && (iq_matrix_size != sizeof(VAIQMatrixBufferHEVC))) || 
                (slice_params_size != sizeof(VASliceParameterBufferHEVC))) {
                    ErrorLog(g_rocdec_logger, "HEVC data_buffer parameter_size not matching vaapi parameter buffer size.");
                    FunctionExitLog(g_rocdec_logger);
                    return ROCDEC_RUNTIME_ERROR;
            }
            break;
        }

        case rocDecVideoCodec_AVC: {
            va_pic_params.avc.curr_pic.pic_idx = curr_surface_id;
            for (int i = 0; i < 16; i++) {
                if (va_pic_params.avc.ref_frames[i].pic_idx != 0xFF) {
                    if (va_pic_params.avc.ref_frames[i].pic_idx >= va_surface_ids_.size() || va_pic_params.avc.ref_frames[i].pic_idx < 0) {
                        ErrorLog(g_rocdec_logger, "Reference frame index exceeded the VAAPI surface pool limit.");
                        FunctionExitLog(g_rocdec_logger);
                        return ROCDEC_INVALID_PARAMETER;
                    }
                    va_pic_params.avc.ref_frames[i].pic_idx = va_surface_ids_[va_pic_params.avc.ref_frames[i].pic_idx];
                }
            }
            pic_params_ptr = (void*)&va_pic_params.avc;
            pic_params_size = sizeof(RocdecAvcPicParams);

            scaling_list_enabled = true;
            iq_matrix_ptr = (void*)&pPicParams->iq_matrix.avc;
            iq_matrix_size = sizeof(RocdecAvcIQMatrix);

            slice_params_ptr = (void*)pPicParams->slice_params.avc;
            slice_params_size = sizeof(RocdecAvcSliceParams);

            if ((pic_params_size != sizeof(VAPictureParameterBufferH264)) || (iq_matrix_size != sizeof(VAIQMatrixBufferH264)) || (slice_params_size != sizeof(VASliceParameterBufferH264))) {
                    ErrorLog(g_rocdec_logger, "AVC data_buffer parameter_size not matching vaapi parameter buffer size.");
                    FunctionExitLog(g_rocdec_logger);
                    return ROCDEC_RUNTIME_ERROR;
            }
            break;
        }

        case rocDecVideoCodec_VP9: {
            for (int i = 0; i < 8; i++) {
                if (va_pic_params.vp9.reference_frames[i] != 0xFF) {
                    if (va_pic_params.vp9.reference_frames[i] >= va_surface_ids_.size()) {
                        ErrorLog(g_rocdec_logger, "Reference frame index exceeded the VAAPI surface pool limit.");
                        FunctionExitLog(g_rocdec_logger);
                        return ROCDEC_INVALID_PARAMETER;
                    }
                    va_pic_params.vp9.reference_frames[i] = va_surface_ids_[va_pic_params.vp9.reference_frames[i]];
                }
            }
            pic_params_ptr = (void*)&va_pic_params.vp9;
            pic_params_size = sizeof(RocdecVp9PicParams);
            slice_params_ptr = (void*)pPicParams->slice_params.vp9;
            slice_params_size = sizeof(RocdecVp9SliceParams);
            if ((pic_params_size != sizeof(VADecPictureParameterBufferVP9)) || (slice_params_size != sizeof(VASliceParameterBufferVP9))) {
                    ErrorLog(g_rocdec_logger, "VP9 data_buffer parameter_size not matching vaapi parameter buffer size.");
                    FunctionExitLog(g_rocdec_logger);
                    return ROCDEC_RUNTIME_ERROR;
            }
            break;
        }

        case rocDecVideoCodec_AV1: {
            va_pic_params.av1.current_frame = curr_surface_id;

            if (va_pic_params.av1.current_display_picture != 0xFF) {
                if (va_pic_params.av1.current_display_picture >= va_surface_ids_.size() || va_pic_params.av1.current_display_picture < 0) {
                    ErrorLog(g_rocdec_logger, "Current display picture index exceeded the VAAPI surface pool limit.");
                    FunctionExitLog(g_rocdec_logger);
                    return ROCDEC_INVALID_PARAMETER;
                }
                va_pic_params.av1.current_display_picture = va_surface_ids_[va_pic_params.av1.current_display_picture];
            }

            if (va_pic_params.av1.anchor_frames_num > 0) {
                va_anchor_frames.resize(va_pic_params.av1.anchor_frames_num);
                for (int i = 0; i < va_pic_params.av1.anchor_frames_num; i++) {
                    int anchor_frame_idx = pPicParams->pic_params.av1.anchor_frames_list[i];
                    if (anchor_frame_idx >= va_surface_ids_.size() || anchor_frame_idx < 0) {
                        ErrorLog(g_rocdec_logger, "Anchor frame index exceeded the VAAPI surface pool limit.");
                        FunctionExitLog(g_rocdec_logger);
                        return ROCDEC_INVALID_PARAMETER;
                    }
                    va_anchor_frames[i] = va_surface_ids_[anchor_frame_idx];
                }
                va_pic_params.av1.anchor_frames_list = va_anchor_frames.data();
            }

            for (int i = 0; i < 8; i++) {
                if (va_pic_params.av1.ref_frame_map[i] != 0xFF) {
                    if (va_pic_params.av1.ref_frame_map[i] >= va_surface_ids_.size() || va_pic_params.av1.ref_frame_map[i] < 0) {
                        ErrorLog(g_rocdec_logger, "Reference frame index exceeded the VAAPI surface pool limit.");
                        FunctionExitLog(g_rocdec_logger);
                        return ROCDEC_INVALID_PARAMETER;
                    }
                    va_pic_params.av1.ref_frame_map[i] = va_surface_ids_[va_pic_params.av1.ref_frame_map[i]];
                }
            }

            pic_params_ptr = (void*)&va_pic_params.av1;
            pic_params_size = sizeof(RocdecAv1PicParams);

            slice_params_ptr = (void*)pPicParams->slice_params.av1;
            slice_params_size = sizeof(RocdecAv1SliceParams);

            if ((pic_params_size != sizeof(VADecPictureParameterBufferAV1)) || (slice_params_size != sizeof(VASliceParameterBufferAV1))) {
                    CriticalLog(g_rocdec_logger, "AV1 data_buffer parameter_size not matching vaapi parameter buffer size.");
                    FunctionExitLog(g_rocdec_logger);
                    return ROCDEC_RUNTIME_ERROR;
            }
            break;
        }

        default: {
            CriticalLog(g_rocdec_logger, "The codec type is not supported.");
            FunctionExitLog(g_rocdec_logger);
            return ROCDEC_NOT_SUPPORTED;
        }
    }

    // A picture needs its slice data and at least one slice parameter buffer; vaCreateBuffer would otherwise read from a
    // null pointer or queue a picture with no data. Checked before the previous frame's buffers are destroyed.
    if (pPicParams->bitstream_data == nullptr || pPicParams->bitstream_data_len == 0) {
        ErrorLog(g_rocdec_logger, "The picture has no bitstream data.");
        FunctionExitLog(g_rocdec_logger);
        return ROCDEC_INVALID_PARAMETER;
    }
    if (pPicParams->num_slices == 0 || slice_params_ptr == nullptr) {
        ErrorLog(g_rocdec_logger, "The picture has no slice parameters.");
        FunctionExitLog(g_rocdec_logger);
        return ROCDEC_INVALID_PARAMETER;
    }

    // Destroy the data buffers of the previous frame
    rocDecStatus rocdec_status = DestroyDataBuffers();
    if (rocdec_status != ROCDEC_SUCCESS) {
        CriticalLog(g_rocdec_logger, "Failed to destroy VAAPI buffer.");
        FunctionExitLog(g_rocdec_logger);
        return rocdec_status;
    }

    CHECK_VAAPI(vaCreateBuffer(va_display_, va_context_id_, VAPictureParameterBufferType, pic_params_size, 1, pic_params_ptr, &pic_params_buf_id_));
    if (scaling_list_enabled) {
        CHECK_VAAPI(vaCreateBuffer(va_display_, va_context_id_, VAIQMatrixBufferType, iq_matrix_size, 1, iq_matrix_ptr, &iq_matrix_buf_id_));
    }
    // Resize if needed
    num_slices_ = pPicParams->num_slices;
    if (num_slices_ > slice_params_buf_id_.size()) {
        slice_params_buf_id_.resize(num_slices_, {0});
    }
    for (uint32_t i = 0; i < num_slices_; i++) {
        CHECK_VAAPI(vaCreateBuffer(va_display_, va_context_id_, VASliceParameterBufferType, slice_params_size, 1, slice_params_ptr, &slice_params_buf_id_[i]));
        slice_params_ptr = (void*)((uint8_t*)slice_params_ptr + slice_params_size);
    }
    CHECK_VAAPI(vaCreateBuffer(va_display_, va_context_id_, VASliceDataBufferType, pPicParams->bitstream_data_len, 1, (void*)pPicParams->bitstream_data, &slice_data_buf_id_));

    // Sumbmit buffers to VAAPI driver
    CHECK_VAAPI(vaBeginPicture(va_display_, va_context_id_, curr_surface_id));
    CHECK_VAAPI(vaRenderPicture(va_display_, va_context_id_, &pic_params_buf_id_, 1));
    if (scaling_list_enabled) {
        CHECK_VAAPI(vaRenderPicture(va_display_, va_context_id_, &iq_matrix_buf_id_, 1));
    }
    CHECK_VAAPI(vaRenderPicture(va_display_, va_context_id_, slice_params_buf_id_.data(), num_slices_));
    CHECK_VAAPI(vaRenderPicture(va_display_, va_context_id_, &slice_data_buf_id_, 1));
    CHECK_VAAPI(vaEndPicture(va_display_, va_context_id_));

    FunctionExitLog(g_rocdec_logger);
    return ROCDEC_SUCCESS;
}

rocDecStatus VaapiVideoDecoder::GetDecodeStatus(int pic_idx, RocdecDecodeStatus *decode_status) {
    FunctionEntryLogWithArgs(g_rocdec_logger, ROCDEC_TOSTR(pic_idx) + ", " + RocDecFmtPtr(decode_status));
    VASurfaceStatus va_surface_status;
    if (!IsConfigured()) {
        ErrorLog(g_rocdec_logger, "The VAAPI decoder has no valid configuration; a previous reconfiguration failed.");
        FunctionExitLog(g_rocdec_logger);
        return ROCDEC_RUNTIME_ERROR;
    }
    if (pic_idx >= va_surface_ids_.size() || decode_status == nullptr) {
        FunctionExitLog(g_rocdec_logger);
        return ROCDEC_INVALID_PARAMETER;
    }
    CHECK_VAAPI(vaQuerySurfaceStatus(va_display_, va_surface_ids_[pic_idx], &va_surface_status));
    switch (va_surface_status) {
        case VASurfaceRendering:
            decode_status->decode_status = rocDecodeStatus_InProgress;
            break;
        case VASurfaceReady:
            decode_status->decode_status = rocDecodeStatus_Success;
            break;
        default:
           decode_status->decode_status = rocDecodeStatus_Invalid;
    }
    FunctionExitLog(g_rocdec_logger);
    return ROCDEC_SUCCESS;
}

#ifndef _WIN32
rocDecStatus VaapiVideoDecoder::ExportSurface(int pic_idx, VADRMPRIMESurfaceDescriptor &va_drm_prime_surface_desc) {
    FunctionEntryLogWithArgs(g_rocdec_logger, ROCDEC_TOSTR(pic_idx));
    if (!IsConfigured()) {
        ErrorLog(g_rocdec_logger, "The VAAPI decoder has no valid configuration; a previous reconfiguration failed.");
        FunctionExitLog(g_rocdec_logger);
        return ROCDEC_RUNTIME_ERROR;
    }
    if (pic_idx >= va_surface_ids_.size()) {
        FunctionExitLog(g_rocdec_logger);
        return ROCDEC_INVALID_PARAMETER;
    }
    CHECK_VAAPI(vaExportSurfaceHandle(va_display_, va_surface_ids_[pic_idx],
                VA_SURFACE_ATTRIB_MEM_TYPE_DRM_PRIME_2,
                VA_EXPORT_SURFACE_READ_ONLY |
                VA_EXPORT_SURFACE_SEPARATE_LAYERS,
                &va_drm_prime_surface_desc));

    FunctionExitLog(g_rocdec_logger);
    return ROCDEC_SUCCESS;
}
#else
// Thin forwarders into the D3D12Interop helper (implementation in d3d12_interop.cpp).
rocDecStatus VaapiVideoDecoder::CopyToStagingBuffer(int pic_idx) {
    return d3d12_interop_->CopyToStagingBuffer(pic_idx);
}

rocDecStatus VaapiVideoDecoder::ExportStagingInterop(int pic_idx, D3D12Interop::StagingInteropInfo &out) {
    return d3d12_interop_->ExportStagingInterop(pic_idx, out);
}
#endif

rocDecStatus VaapiVideoDecoder::SyncSurface(int pic_idx) {
    FunctionEntryLogWithArgs(g_rocdec_logger, ROCDEC_TOSTR(pic_idx));
    if (!IsConfigured()) {
        ErrorLog(g_rocdec_logger, "The VAAPI decoder has no valid configuration; a previous reconfiguration failed.");
        FunctionExitLog(g_rocdec_logger);
        return ROCDEC_RUNTIME_ERROR;
    }
    if (pic_idx >= va_surface_ids_.size()) {
        FunctionExitLog(g_rocdec_logger);
        return ROCDEC_INVALID_PARAMETER;
    }
    CHECK_VAAPI(vaSyncSurface(va_display_, va_surface_ids_[pic_idx]));
    FunctionExitLog(g_rocdec_logger);
    return ROCDEC_SUCCESS;
}

rocDecStatus VaapiVideoDecoder::ReconfigureDecoder(RocdecReconfigureDecoderInfo *reconfig_params) {
    FunctionEntryLogWithArgs(g_rocdec_logger, RocDecFmtPtr(reconfig_params));
    if (reconfig_params == nullptr) {
        FunctionExitLog(g_rocdec_logger);
        return ROCDEC_INVALID_PARAMETER;
    }
    if (va_display_ == 0) {
        CriticalLog(g_rocdec_logger, "VAAPI decoder has not been initialized but reconfiguration of the decoder has been requested.");
        FunctionExitLog(g_rocdec_logger);
        return ROCDEC_NOT_SUPPORTED;
    }
    // From here on, a failure leaves the decoder without surfaces or a context, so later calls return an
    // error instead of passing stale or invalid VA handles to the driver. A later successful reconfiguration
    // restores the decoder.
    rocDecStatus rocdec_status = DestroySurfacesAndContext();
    if (rocdec_status != ROCDEC_SUCCESS) {
        CriticalLog(g_rocdec_logger, "Failed to release the VAAPI surfaces and context during the decoder reconfiguration.");
        FunctionExitLog(g_rocdec_logger);
        return rocdec_status;
    }
    // Need to re-create VA config if bit depth changes, or if a previous reconfiguration failed to create it
    bool create_va_config = va_config_id_ == 0 || decoder_create_info_.bit_depth_minus_8 != reconfig_params->bit_depth_minus_8;
    if (create_va_config && va_config_id_) {
        CHECK_VAAPI(vaDestroyConfig(va_display_, va_config_id_));
        va_config_id_ = 0;
    }

    decoder_create_info_.width = reconfig_params->width;
    decoder_create_info_.height = reconfig_params->height;
    decoder_create_info_.num_decode_surfaces = reconfig_params->num_decode_surfaces;
    decoder_create_info_.target_height = reconfig_params->target_height;
    decoder_create_info_.target_width = reconfig_params->target_width;
    decoder_create_info_.bit_depth_minus_8 = reconfig_params->bit_depth_minus_8;

    // Adjust output format if needed
    if (output_surface_format_override_) {
        ValidateOutputFormat();
    } else {
        SetNativeOutputFormat();
    }

    if (create_va_config) {
        rocdec_status = CreateDecoderConfig();
        if (rocdec_status != ROCDEC_SUCCESS) {
            CriticalLog(g_rocdec_logger, "Failed to create a VAAPI decoder configuration.");
            FunctionExitLog(g_rocdec_logger);
            return rocdec_status;
        }
    }
    rocdec_status = CreateSurfaces();
    if (rocdec_status != ROCDEC_SUCCESS) {
        CriticalLog(g_rocdec_logger, "Failed to create VAAPI surfaces during the decoder reconfiguration.");
        DestroySurfacesAndContext();
        FunctionExitLog(g_rocdec_logger);
        return rocdec_status;
    }
    rocdec_status = CreateContext();
    if (rocdec_status != ROCDEC_SUCCESS) {
        CriticalLog(g_rocdec_logger, "Failed to create a VAAPI context during the decoder reconfiguration.");
        DestroySurfacesAndContext();
        FunctionExitLog(g_rocdec_logger);
        return rocdec_status;
    }
    FunctionExitLog(g_rocdec_logger);
    return rocdec_status;
}

rocDecStatus VaapiVideoDecoder::CheckCodecConfigSupport(int device_id, rocDecVideoCodec codec_type, rocDecVideoChromaFormat chroma_format, uint32_t bit_depth_minus8, rocDecVideoSurfaceFormat output_format, RocdecDecodeCaps &decode_caps) {
    FunctionEntryLogWithArgs(g_rocdec_logger, ROCDEC_TOSTR(device_id) + ", " + ROCDEC_TOSTR(codec_type) + ", " +
                             ROCDEC_TOSTR(chroma_format) + ", " + ROCDEC_TOSTR(bit_depth_minus8) + ", " + ROCDEC_TOSTR(output_format));
    decode_caps.device_id = device_id;
    decode_caps.codec_type = codec_type;
    decode_caps.chroma_format = chroma_format;
    decode_caps.bit_depth_minus_8 = bit_depth_minus8;
    // A failed query, such as for a device_id that doesn't exist, says nothing about the codec config. Return its error, as
    // rocDecGetDecoderCaps does, so a device or setup problem isn't reported as an unsupported codec.
    rocDecStatus rocdec_status = rocDecGetDecoderCaps(&decode_caps);
    if (rocdec_status != ROCDEC_SUCCESS) {
        CriticalLog(g_rocdec_logger, "Failed to query the decode capabilities of device_id " + ROCDEC_TOSTR(device_id) + ".");
        FunctionExitLog(g_rocdec_logger);
        return rocdec_status;
    }
    if (decode_caps.is_supported == 0 || (decode_caps.output_format_mask & (1 << output_format)) == 0) {
        CriticalLog(g_rocdec_logger, "The codec config combination is not supported.");
        FunctionExitLog(g_rocdec_logger);
        return ROCDEC_NOT_SUPPORTED;
    }
    FunctionExitLog(g_rocdec_logger);
    return ROCDEC_SUCCESS;
}

rocDecStatus VaapiVideoDecoder::CreateDecoderConfig() {
    FunctionEntryLogWithArgs(g_rocdec_logger, "");
    switch (decoder_create_info_.codec_type) {
        case rocDecVideoCodec_HEVC:
            if (decoder_create_info_.bit_depth_minus_8 == 0) {
                va_profile_ = VAProfileHEVCMain;
            } else if (decoder_create_info_.bit_depth_minus_8 == 2) {
                va_profile_ = VAProfileHEVCMain10;
            }
            break;
        case rocDecVideoCodec_AVC:
            va_profile_ = VAProfileH264Main;
            break;
        case rocDecVideoCodec_VP9:
            if (decoder_create_info_.bit_depth_minus_8 == 0) {
                va_profile_ = VAProfileVP9Profile0;
            } else if (decoder_create_info_.bit_depth_minus_8 == 2) {
                va_profile_ = VAProfileVP9Profile2;
            }
            break;
        case rocDecVideoCodec_AV1:
#if VA_CHECK_VERSION(1, 23, 0)
            if (decoder_create_info_.bit_depth_minus_8 == 4) {
                va_profile_ = VAProfileAV1Profile2;
            } else
#endif
            {
                va_profile_ = VAProfileAV1Profile0;
            }
            break;
        default:
            CriticalLog(g_rocdec_logger, "The codec type is not supported.");
            FunctionExitLog(g_rocdec_logger);
            return ROCDEC_NOT_SUPPORTED;
    }
    va_config_attrib_.type = VAConfigAttribRTFormat;
    CHECK_VAAPI(vaGetConfigAttributes(va_display_, va_profile_, VAEntrypointVLD, &va_config_attrib_, 1));
    CHECK_VAAPI(vaCreateConfig(va_display_, va_profile_, VAEntrypointVLD, &va_config_attrib_, 1, &va_config_id_));
    unsigned int num_attribs = 0;
    CHECK_VAAPI(vaQuerySurfaceAttributes(va_display_, va_config_id_, nullptr, &num_attribs));
    std::vector<VASurfaceAttrib> attribs(num_attribs);
    CHECK_VAAPI(vaQuerySurfaceAttributes(va_display_, va_config_id_, attribs.data(), &num_attribs));
    for (auto attrib : attribs) {
        if (attrib.type == VASurfaceAttribDRMFormatModifiers) {
            supports_modifiers_ = true;
            break;
        }
    }
    FunctionExitLog(g_rocdec_logger);
    return ROCDEC_SUCCESS;
}

rocDecStatus VaapiVideoDecoder::CreateSurfaces() {
    FunctionEntryLogWithArgs(g_rocdec_logger, "");
    if (decoder_create_info_.num_decode_surfaces < 1) {
        CriticalLog(g_rocdec_logger, "Invalid number of decode surfaces.");
        FunctionExitLog(g_rocdec_logger);
        return ROCDEC_INVALID_PARAMETER;
    }
    std::vector<VASurfaceAttrib> surf_attribs;
    VASurfaceAttrib surf_attrib;
    surf_attrib.type = VASurfaceAttribPixelFormat;
    surf_attrib.flags = VA_SURFACE_ATTRIB_SETTABLE;
    surf_attrib.value.type = VAGenericValueTypeInteger;
    uint32_t surface_format;
    switch (decoder_create_info_.chroma_format) {
        case rocDecVideoChromaFormat_Monochrome: {
            surface_format = VA_RT_FORMAT_YUV400;
            surf_attrib.value.value.i = VA_FOURCC_Y800;
        }
            break;
        case rocDecVideoChromaFormat_420: {
            // If the user sets the output surface format
            // Special case for 8-bit output requirement even when the stream is 10-bit and above
            if (output_surface_format_override_ && decoder_create_info_.output_format == rocDecVideoSurfaceFormat_NV12) {
                surface_format = VA_RT_FORMAT_YUV420;
                surf_attrib.value.value.i = VA_FOURCC_NV12;
            } else {
                if (decoder_create_info_.bit_depth_minus_8 == 2) {
                    surface_format = VA_RT_FORMAT_YUV420_10;
                    surf_attrib.value.value.i = VA_FOURCC_P010;
                } else if (decoder_create_info_.bit_depth_minus_8 == 4) {
                    surface_format = VA_RT_FORMAT_YUV420_12;
                    surf_attrib.value.value.i = VA_FOURCC_P012;
                } else {
                    surface_format = VA_RT_FORMAT_YUV420;
                    surf_attrib.value.value.i = VA_FOURCC_NV12;
                }
            }
        }
            break;
        case rocDecVideoChromaFormat_422: {
            if (decoder_create_info_.bit_depth_minus_8 == 2) {
                surface_format = VA_RT_FORMAT_YUV422_10;
                surf_attrib.value.value.i = VA_FOURCC_Y210;
            } else if (decoder_create_info_.bit_depth_minus_8 == 4) {
                surface_format = VA_RT_FORMAT_YUV422_12;
                surf_attrib.value.value.i = VA_FOURCC_Y212;
            } else {
                surface_format = VA_RT_FORMAT_YUV422;
                surf_attrib.value.value.i = VA_FOURCC_422H;
            }
        }
            break;
        case rocDecVideoChromaFormat_444: {
            if (decoder_create_info_.bit_depth_minus_8 == 2) {
                surface_format = VA_RT_FORMAT_YUV444_10;
                surf_attrib.value.value.i = VA_FOURCC_Y410;
            } else if (decoder_create_info_.bit_depth_minus_8 == 4) {
                surface_format = VA_RT_FORMAT_YUV444_12;
                surf_attrib.value.value.i = VA_FOURCC_Y412;
            } else {
                surface_format = VA_RT_FORMAT_YUV444;
                surf_attrib.value.value.i = VA_FOURCC_444P;
            }
        }
            break;
        default:
            CriticalLog(g_rocdec_logger, "The surface type is not supported");
            FunctionExitLog(g_rocdec_logger);
            return ROCDEC_NOT_SUPPORTED;
    }
    surf_attribs.push_back(surf_attrib);
#ifndef _WIN32
    uint64_t mod_linear = 0;
    VADRMFormatModifierList modifier_list = {
        .num_modifiers = 1,
        .modifiers = &mod_linear,
    };
    if (supports_modifiers_) {
        surf_attrib.type = VASurfaceAttribDRMFormatModifiers;
        surf_attrib.value.type = VAGenericValueTypePointer;
        surf_attrib.value.value.p = &modifier_list;
        surf_attribs.push_back(surf_attrib);
    }
    // Size the surface pool only now, so an earlier return leaves no surface IDs the driver never created
    va_surface_ids_.resize(decoder_create_info_.num_decode_surfaces);
    VAStatus va_status = vaCreateSurfaces(va_display_, surface_format, decoder_create_info_.width,
        decoder_create_info_.height, va_surface_ids_.data(), static_cast<int>(va_surface_ids_.size()), surf_attribs.data(), static_cast<int>(surf_attribs.size()));
    if (va_status != VA_STATUS_SUCCESS) {
        CriticalLog(g_rocdec_logger, ROCDEC_STR("VAAPI failure: vaCreateSurfaces failed with 'status: ") + ROCDEC_TOSTR(va_status) + ": " + ROCDEC_STR(vaErrorStr(va_status)) + "'");
        // Don't keep surface IDs the driver never created
        va_surface_ids_.clear();
        FunctionExitLog(g_rocdec_logger);
        return ROCDEC_RUNTIME_ERROR;
    }
#else
    // Windows (vaon12): pre-create shared D3D12 decode textures, hand them to VA-API as
    // external surfaces, then build the staging infrastructure. All D3D12 work lives in the
    // D3D12Interop helper; the VA display concern (adapter LUID) is resolved here.
    LUID adapter_luid = {};
    {
        rocDecStatus luid_status = VaContext::GetInstance().GetAdapterLuid(decoder_create_info_.device_id, &adapter_luid);
        if (luid_status != ROCDEC_SUCCESS) {
            FunctionExitLog(g_rocdec_logger);
            return luid_status;
        }
    }

    // Phase 1: create D3D12 device + shared decode textures (before vaCreateSurfaces).
    rocDecStatus d3d12_status = d3d12_interop_->CreateSharedResources(
        decoder_create_info_.output_format, decoder_create_info_.width, decoder_create_info_.height,
        decoder_create_info_.num_decode_surfaces, surf_attrib.value.value.i, adapter_luid);
    if (d3d12_status != ROCDEC_SUCCESS) {
        FunctionExitLog(g_rocdec_logger);
        return d3d12_status;
    }

    // Tell VA-API to use our pre-created shared D3D12 resources as external surfaces.
    VASurfaceAttrib ext_attrib;
    ext_attrib.type = VASurfaceAttribMemoryType;
    ext_attrib.flags = VA_SURFACE_ATTRIB_SETTABLE;
    ext_attrib.value.type = VAGenericValueTypeInteger;
    ext_attrib.value.value.i = VA_SURFACE_ATTRIB_MEM_TYPE_D3D12_RESOURCE;
    surf_attribs.push_back(ext_attrib);

    VASurfaceAttrib ext_buf_attrib;
    ext_buf_attrib.type = VASurfaceAttribExternalBufferDescriptor;
    ext_buf_attrib.flags = VA_SURFACE_ATTRIB_SETTABLE;
    ext_buf_attrib.value.type = VAGenericValueTypePointer;
    ext_buf_attrib.value.value.p = const_cast<ID3D12Resource**>(d3d12_interop_->GetSharedResources());
    surf_attribs.push_back(ext_buf_attrib);

    // Size the surface pool only now, so an earlier return leaves no surface IDs the driver never created
    va_surface_ids_.resize(decoder_create_info_.num_decode_surfaces);
    VAStatus va_status = vaCreateSurfaces(va_display_, surface_format, decoder_create_info_.width,
        decoder_create_info_.height, va_surface_ids_.data(), static_cast<int>(va_surface_ids_.size()), surf_attribs.data(), static_cast<int>(surf_attribs.size()));
    if (va_status != VA_STATUS_SUCCESS) {
        CriticalLog(g_rocdec_logger, ROCDEC_STR("VAAPI failure: vaCreateSurfaces failed with 'status: ") + ROCDEC_TOSTR(va_status) + ": " + ROCDEC_STR(vaErrorStr(va_status)) + "'");
        // Don't keep surface IDs the driver never created
        va_surface_ids_.clear();
        FunctionExitLog(g_rocdec_logger);
        return ROCDEC_RUNTIME_ERROR;
    }

    // Phase 2: create linear staging buffers + copy infrastructure (after vaCreateSurfaces).
    d3d12_status = d3d12_interop_->CreateStagingInfrastructure(decoder_create_info_.num_decode_surfaces);
    if (d3d12_status != ROCDEC_SUCCESS) {
        FunctionExitLog(g_rocdec_logger);
        return d3d12_status;
    }
#endif
    FunctionExitLog(g_rocdec_logger);
    return ROCDEC_SUCCESS;
}

rocDecStatus VaapiVideoDecoder::CreateContext() {
    FunctionEntryLogWithArgs(g_rocdec_logger, "");
    VAContextID va_context_id = 0;
    CHECK_VAAPI(vaCreateContext(va_display_, va_config_id_, decoder_create_info_.width, decoder_create_info_.height,
        VA_PROGRESSIVE, va_surface_ids_.data(), static_cast<int>(va_surface_ids_.size()), &va_context_id));
    va_context_id_ = va_context_id;
    FunctionExitLog(g_rocdec_logger);
    return ROCDEC_SUCCESS;
}

rocDecStatus VaapiVideoDecoder::DestroySurfacesAndContext() {
    FunctionEntryLogWithArgs(g_rocdec_logger, "");
    // Forget the handles even if the driver fails to destroy them, so they are never used again
    rocDecStatus rocdec_status = ROCDEC_SUCCESS;
    if (!va_surface_ids_.empty()) {
        VAStatus va_status = vaDestroySurfaces(va_display_, va_surface_ids_.data(), static_cast<int>(va_surface_ids_.size()));
        if (va_status != VA_STATUS_SUCCESS) {
            CriticalLog(g_rocdec_logger, ROCDEC_STR("vaDestroySurfaces failed with 'status: ") + ROCDEC_TOSTR(va_status) + ": " + ROCDEC_STR(vaErrorStr(va_status)) + "'");
            rocdec_status = ROCDEC_RUNTIME_ERROR;
        }
        va_surface_ids_.clear();
    }
    if (va_context_id_) {
        VAStatus va_status = vaDestroyContext(va_display_, va_context_id_);
        if (va_status != VA_STATUS_SUCCESS) {
            CriticalLog(g_rocdec_logger, ROCDEC_STR("vaDestroyContext failed with 'status: ") + ROCDEC_TOSTR(va_status) + ": " + ROCDEC_STR(vaErrorStr(va_status)) + "'");
            rocdec_status = ROCDEC_RUNTIME_ERROR;
        }
        va_context_id_ = 0;
    }
    FunctionExitLog(g_rocdec_logger);
    return rocdec_status;
}

rocDecStatus VaapiVideoDecoder::DestroyDataBuffers() {
    FunctionEntryLogWithArgs(g_rocdec_logger, "");
    if (pic_params_buf_id_) {
        CHECK_VAAPI(vaDestroyBuffer(va_display_, pic_params_buf_id_));
        pic_params_buf_id_ = 0;
    }
    if (iq_matrix_buf_id_) {
        CHECK_VAAPI(vaDestroyBuffer(va_display_, iq_matrix_buf_id_));
        iq_matrix_buf_id_ = 0;
    }
    for (uint32_t i = 0; i < num_slices_; i++) {
        if (slice_params_buf_id_[i]) {
            CHECK_VAAPI(vaDestroyBuffer(va_display_, slice_params_buf_id_[i]));
            slice_params_buf_id_[i] = 0;
        }
    }
    if (slice_data_buf_id_) {
        CHECK_VAAPI(vaDestroyBuffer(va_display_, slice_data_buf_id_));
        slice_data_buf_id_ = 0;
    }
    FunctionExitLog(g_rocdec_logger);
    return ROCDEC_SUCCESS;
}

VaContext::VaContext() {
    // Create the loader before any VA call so the redirect macros are valid.
    // Throws std::runtime_error on failure (propagates to the first caller of
    // VaContext::GetInstance()).
    // The deleter runs when the last owner (VaContext or a decoder) releases the
    // loader, and nulls the global pointer first so that any accidental later
    // macro invocation fails visibly rather than calling through a dangling pointer.
    va_loader_ = std::shared_ptr<VaapiLoader>(new VaapiLoader(), [](VaapiLoader *loader) {
        g_va_loader = nullptr;
        delete loader;
    });
    g_va_loader = va_loader_.get();
#ifndef _WIN32
    GetGpuUuids();
#endif
}

VaContext::~VaContext() {
    for (int i = 0; i < va_contexts_.size(); i++) {
#ifndef _WIN32
        if (va_contexts_[i].drm_fd != -1) {
            close(va_contexts_[i].drm_fd);
        }
#endif
        if (va_contexts_[i].va_display) {
            if (vaTerminate(va_contexts_[i].va_display) != VA_STATUS_SUCCESS) {
                CriticalLog(g_rocdec_logger, "Failed to terminate VA");
            }
        }
    }
    // Release this reference only; decoders that outlive VaContext still hold
    // the loader, and its deleter nulls g_va_loader once the last one is gone.
    va_loader_.reset();
};

rocDecStatus VaContext::GetVaContext(int device_id, uint32_t *va_ctx_id) {
    FunctionEntryLogWithArgs(g_rocdec_logger, ROCDEC_TOSTR(device_id) + ", " + RocDecFmtPtr(va_ctx_id));
    std::lock_guard<std::mutex> lock(mutex);
    bool found_existing = false;
    uint32_t va_ctx_idx = 0;
    hipDeviceProp_t hip_dev_prop;
    rocDecStatus rocdec_status = ROCDEC_SUCCESS;
    rocdec_status = InitHIP(device_id, hip_dev_prop);
    if (rocdec_status != ROCDEC_SUCCESS) {
        CriticalLog(g_rocdec_logger, "Failed to initialize the HIP.");
        FunctionExitLog(g_rocdec_logger);
        return rocdec_status;
    }
    std::string gpu_uuid(hip_dev_prop.uuid.bytes, sizeof(hip_dev_prop.uuid.bytes));

    // Match by PCI BDF (consistent between HIP and sysfs), with unique_id as fallback.
    char pci_bus_id_buf[64] = {0};
    std::string gpu_pci_bdf;
    if (hipDeviceGetPCIBusId(pci_bus_id_buf, sizeof(pci_bus_id_buf), device_id) == hipSuccess) {
        gpu_pci_bdf = pci_bus_id_buf;
        std::transform(gpu_pci_bdf.begin(), gpu_pci_bdf.end(), gpu_pci_bdf.begin(),
                       [](unsigned char c) { return std::tolower(c); });
        // Drop the PCI function suffix so partition children match their base BDF.
        size_t dot_pos = gpu_pci_bdf.find_last_of('.');
        if (dot_pos != std::string::npos) {
            gpu_pci_bdf = gpu_pci_bdf.substr(0, dot_pos);
        }
    }

    // Reuse a context only when both the HIP device and its PCI BDF match. Partitions of one card
    // (DPX/TPX/QPX/CPX) share the BDF above, but each partition is a separate HIP device with its own
    // render node, so matching on the BDF alone would run a later partition on the first partition's node.
    if (!va_contexts_.empty()) {
        for (va_ctx_idx = 0; va_ctx_idx < va_contexts_.size(); va_ctx_idx++) {
            if (va_contexts_[va_ctx_idx].device_id == device_id && va_contexts_[va_ctx_idx].gpu_pci_bdf == gpu_pci_bdf) {
                found_existing = true;
                break;
            }
        }
    }
    if (found_existing) {
        *va_ctx_id = va_ctx_idx;
        FunctionExitLog(g_rocdec_logger);
        return ROCDEC_SUCCESS;
    } else {
        va_contexts_.resize(va_contexts_.size() + 1);
        va_ctx_idx = static_cast<uint32_t>(va_contexts_.size() - 1);

        va_contexts_[va_ctx_idx].device_id = device_id;
        va_contexts_[va_ctx_idx].gpu_uuid.assign(gpu_uuid);
        va_contexts_[va_ctx_idx].gpu_pci_bdf = gpu_pci_bdf;
        va_contexts_[va_ctx_idx].hip_dev_prop = hip_dev_prop;
#ifndef _WIN32
        va_contexts_[va_ctx_idx].drm_fd = -1;
#else
        memcpy(&va_contexts_[va_ctx_idx].adapter_luid, hip_dev_prop.luid, sizeof(LUID));
#endif
        va_contexts_[va_ctx_idx].va_display = 0;
        va_contexts_[va_ctx_idx].num_dec_engines = 1;
        va_contexts_[va_ctx_idx].va_profile = VAProfileNone;
        va_contexts_[va_ctx_idx].config_attributes_probed = false;

#ifndef _WIN32
        std::vector<int> visible_devices;
        GetVisibleDevices(visible_devices);

        int offset = 0;
        ComputePartition current_compute_partition = kSpx;
        {
            auto bdf_it = gpu_pci_bdf_to_compute_partition_map_.find(gpu_pci_bdf);
            if (bdf_it != gpu_pci_bdf_to_compute_partition_map_.end()) {
                current_compute_partition = bdf_it->second;
            } else {
                auto uuid_it = gpu_uuids_to_compute_partition_map_.find(gpu_uuid);
                if (uuid_it != gpu_uuids_to_compute_partition_map_.end()) {
                    current_compute_partition = uuid_it->second;
                }
            }
        }
        GetDrmNodeOffset(va_contexts_[va_ctx_idx].hip_dev_prop.name, va_contexts_[va_ctx_idx].device_id, visible_devices, current_compute_partition, offset);

        int render_node_id = -1;
        {
            auto bdf_it = gpu_pci_bdf_to_render_nodes_map_.find(gpu_pci_bdf);
            if (bdf_it != gpu_pci_bdf_to_render_nodes_map_.end()) {
                render_node_id = bdf_it->second;
            } else {
                auto uuid_it = gpu_uuids_to_render_nodes_map_.find(gpu_uuid);
                if (uuid_it != gpu_uuids_to_render_nodes_map_.end()) {
                    render_node_id = uuid_it->second;
                }
            }
        }

        std::string drm_node;
        if (render_node_id >= 0) {
            drm_node = "/dev/dri/renderD" + std::to_string(render_node_id + offset);
        } else {
            drm_node = GetFirstAvailableDrmNode();
            if (drm_node.empty()) {
                drm_node = "/dev/dri/renderD128";
            }
        }

        if (g_rocdec_logger.GetLogLevel() >= kRocDecLogInfo) {
            InfoLog(g_rocdec_logger, "gpu_uuids_to_render_nodes_map_:");
            for (const auto& entry : gpu_uuids_to_render_nodes_map_) {
                InfoLog(g_rocdec_logger, "  " + entry.first + " -> renderD" + std::to_string(entry.second));
            }
            InfoLog(g_rocdec_logger, "gpu_pci_bdf_to_render_nodes_map_:");
            for (const auto& entry : gpu_pci_bdf_to_render_nodes_map_) {
                InfoLog(g_rocdec_logger, "  " + entry.first + " -> renderD" + std::to_string(entry.second));
            }

            auto partition_name = [](ComputePartition p) -> const char* {
                switch (p) {
                    case kSpx: return "SPX";
                    case kDpx: return "DPX";
                    case kTpx: return "TPX";
                    case kQpx: return "QPX";
                    case kCpx: return "CPX";
                    default:   return "unknown";
                }
            };
            InfoLog(g_rocdec_logger, "Selected GPU UUID: " + gpu_uuid);
            InfoLog(g_rocdec_logger, "Selected GPU BDF: " + gpu_pci_bdf);
            InfoLog(g_rocdec_logger, "Selected compute partition: " + std::string(partition_name(current_compute_partition)));
            InfoLog(g_rocdec_logger, "Selected DRM node: " + drm_node);
        }

        // A failure from here on must not leave the new entry behind: the next call for this device
        // would find it and return it as initialized instead of retrying. Release what InitVAAPI()
        // acquired for it and remove it; it is the last entry, and the mutex is still held.
        auto discard_va_context = [this, va_ctx_idx]() {
            auto& ctx = va_contexts_[va_ctx_idx];
            if (ctx.va_display && vaTerminate(ctx.va_display) != VA_STATUS_SUCCESS) {
                CriticalLog(g_rocdec_logger, "Failed to terminate VA");
            }
            if (ctx.drm_fd != -1) {
                close(ctx.drm_fd);
            }
            va_contexts_.pop_back();
        };

        rocdec_status = InitVAAPI(va_ctx_idx, drm_node);
        if (rocdec_status != ROCDEC_SUCCESS) {
            CriticalLog(g_rocdec_logger, "Failed to initialize the VAAPI.");
            discard_va_context();
            FunctionExitLog(g_rocdec_logger);
            return rocdec_status;
        }

        amdgpu_device_handle dev_handle;
        uint32_t major_version = 0, minor_version = 0;
        if (amdgpu_device_initialize(va_contexts_[va_ctx_idx].drm_fd, &major_version, &minor_version, &dev_handle)) {
            CriticalLog(g_rocdec_logger, "GPU device initialization failed: " + drm_node);
            discard_va_context();
            FunctionExitLog(g_rocdec_logger);
            return ROCDEC_DEVICE_INVALID;
        }
        if (amdgpu_query_hw_ip_count(dev_handle, AMDGPU_HW_IP_VCN_DEC, &va_contexts_[va_ctx_idx].num_dec_engines)) {
            CriticalLog(g_rocdec_logger, "Failed to get the number of video decode engines.");
        }
        amdgpu_device_deinitialize(dev_handle);
#else
        rocdec_status = InitVAAPI(va_ctx_idx, &va_contexts_[va_ctx_idx].adapter_luid);
        if (rocdec_status != ROCDEC_SUCCESS) {
            CriticalLog(g_rocdec_logger, "Failed to initialize the VAAPI via vaon12.");
            va_contexts_.pop_back();
            FunctionExitLog(g_rocdec_logger);
            return rocdec_status;
        }
#endif

        // Probe VA profiles
        va_contexts_[va_ctx_idx].num_va_profiles = vaMaxNumProfiles(va_contexts_[va_ctx_idx].va_display);
        va_contexts_[va_ctx_idx].va_profile_list.resize(va_contexts_[va_ctx_idx].num_va_profiles);
#ifndef _WIN32
        VAStatus va_status = vaQueryConfigProfiles(va_contexts_[va_ctx_idx].va_display, va_contexts_[va_ctx_idx].va_profile_list.data(), &va_contexts_[va_ctx_idx].num_va_profiles);
        if (va_status != VA_STATUS_SUCCESS) {
            CriticalLog(g_rocdec_logger, ROCDEC_STR("VAAPI failure: vaQueryConfigProfiles failed with 'status: ")
                + ROCDEC_TOSTR(va_status) + ": " + ROCDEC_STR(vaErrorStr(va_status)) + "'");
            discard_va_context();
            FunctionExitLog(g_rocdec_logger);
            return ROCDEC_RUNTIME_ERROR;
        }
#else
        // On Windows the probe display must not survive past this function. During
        // DLL_PROCESS_DETACH the D3D12 video interface is no longer responsive and
        // vaTerminate() hangs indefinitely. Eagerly probe every VLD-capable profile now
        // so that later capability queries are answered from the cache (profile_caps)
        // without needing a display. The vaInitialize() done by InitVAAPI() above is
        // then paired with the vaTerminate() here — strictly within this one function.
        {
            VAStatus va_status = vaQueryConfigProfiles(va_contexts_[va_ctx_idx].va_display,
                va_contexts_[va_ctx_idx].va_profile_list.data(), &va_contexts_[va_ctx_idx].num_va_profiles);
            if (va_status == VA_STATUS_SUCCESS) {
                ProbeAllProfileCaps(va_ctx_idx);
            } else {
                CriticalLog(g_rocdec_logger, ROCDEC_STR("VAAPI failure: vaQueryConfigProfiles failed with 'status: ")
                    + ROCDEC_TOSTR(va_status) + ": " + ROCDEC_STR(vaErrorStr(va_status)) + "'");
                va_contexts_[va_ctx_idx].num_va_profiles = 0;
            }
            if (vaTerminate(va_contexts_[va_ctx_idx].va_display) != VA_STATUS_SUCCESS) {
                CriticalLog(g_rocdec_logger, "Failed to terminate the VA probe display");
            }
            va_contexts_[va_ctx_idx].va_display = 0;
            if (va_status != VA_STATUS_SUCCESS) {
                va_contexts_.pop_back();
                FunctionExitLog(g_rocdec_logger);
                return ROCDEC_RUNTIME_ERROR;
            }
        }
#endif

        *va_ctx_id = va_ctx_idx;
        FunctionExitLog(g_rocdec_logger);
        return ROCDEC_SUCCESS;
    }
}

rocDecStatus VaContext::GetVaDisplay(uint32_t va_ctx_id, VADisplay *va_display) {
    FunctionEntryLogWithArgs(g_rocdec_logger, ROCDEC_TOSTR(va_ctx_id) + ", " + RocDecFmtPtr(va_display));
    std::lock_guard<std::mutex> lock(mutex);
    if (va_ctx_id >= va_contexts_.size()) {
        CriticalLog(g_rocdec_logger, "Invalid VA context Id.");
        *va_display = 0;
        FunctionExitLog(g_rocdec_logger);
        return ROCDEC_INVALID_PARAMETER;
    } else {
#ifndef _WIN32
        VADisplay new_va_display = vaGetDisplayDRM(va_contexts_[va_ctx_id].drm_fd);
#else
        VADisplay new_va_display = vaGetDisplayWin32(&va_contexts_[va_ctx_id].adapter_luid);
#endif
        if (!new_va_display) {
            CriticalLog(g_rocdec_logger, "Failed to create VA display.");
            FunctionExitLog(g_rocdec_logger);
            return ROCDEC_NOT_INITIALIZED;
        }
        std::string va_driver_path;
        vaSetInfoCallback(new_va_display, [](void* user_context, const char* message) {
            std::string msg(message);
            if (msg.find("Trying to open") != std::string::npos) {
                *static_cast<std::string*>(user_context) = msg;
            }
        }, &va_driver_path);
        int major_version = 0, minor_version = 0;
        VAStatus va_status = vaInitialize(new_va_display, &major_version, &minor_version);
        vaSetInfoCallback(new_va_display, nullptr, nullptr);
        if (va_status != VA_STATUS_SUCCESS) {
            CriticalLog(g_rocdec_logger, std::string("vaInitialize failed: ") + vaErrorStr(va_status));
            FunctionExitLog(g_rocdec_logger);
            return ROCDEC_RUNTIME_ERROR;
        }
        InfoLog(g_rocdec_logger, "VA-API version " + std::to_string(major_version) + "." + std::to_string(minor_version));
        const char* vendor_str = vaQueryVendorString(new_va_display);
        InfoLog(g_rocdec_logger, "VA-API vendor: " + std::string(vendor_str ? vendor_str : "<unknown>"));
        if (!va_driver_path.empty()) {
            InfoLog(g_rocdec_logger, va_driver_path);
        }
        *va_display = new_va_display;
        FunctionExitLog(g_rocdec_logger);
        return ROCDEC_SUCCESS;
    }
}

void DecodeSurfaceAttribs(const VASurfaceAttrib *attr_list, unsigned int attr_count, VaProfileCaps &caps) {
    for (unsigned int k = 0; k < attr_count; k++) {
        switch (attr_list[k].type) {
            case VASurfaceAttribPixelFormat: {
                switch (attr_list[k].value.value.i) {
                    case VA_FOURCC_NV12:
                        caps.output_format_mask |= 1 << rocDecVideoSurfaceFormat_NV12;
                        break;
                    case VA_FOURCC_P016:
                    case VA_FOURCC_P012:
                    case VA_FOURCC_P010:
                        caps.output_format_mask |= 1 << rocDecVideoSurfaceFormat_P016;
                        break;
                    default:
                        break;
                }
                break;
            }
            case VASurfaceAttribMinWidth:
                caps.min_width = attr_list[k].value.value.i;
                break;
            case VASurfaceAttribMinHeight:
                caps.min_height = attr_list[k].value.value.i;
                break;
            case VASurfaceAttribMaxWidth:
                caps.max_width = attr_list[k].value.value.i;
                break;
            case VASurfaceAttribMaxHeight:
                caps.max_height = attr_list[k].value.value.i;
                break;
            default:
                break;
        }
    }
}

#ifdef _WIN32
rocDecStatus VaContext::GetAdapterLuid(int device_id, LUID *adapter_luid) {
    FunctionEntryLogWithArgs(g_rocdec_logger, ROCDEC_TOSTR(device_id));
    if (adapter_luid == nullptr) {
        FunctionExitLog(g_rocdec_logger);
        return ROCDEC_INVALID_PARAMETER;
    }
    std::lock_guard<std::mutex> lock(mutex);
    for (const auto& ctx : va_contexts_) {
        if (ctx.device_id == device_id) {
            *adapter_luid = ctx.adapter_luid;
            FunctionExitLog(g_rocdec_logger);
            return ROCDEC_SUCCESS;
        }
    }
    CriticalLog(g_rocdec_logger, "No VA context found for device_id=" + ROCDEC_TOSTR(device_id));
    FunctionExitLog(g_rocdec_logger);
    return ROCDEC_INVALID_PARAMETER;
}

void VaContext::ProbeAllProfileCaps(uint32_t va_ctx_idx) {
    auto& ctx = va_contexts_[va_ctx_idx];
    int max_entrypoints = vaMaxNumEntrypoints(ctx.va_display);
    if (max_entrypoints <= 0) {
        ErrorLog(g_rocdec_logger, "vaMaxNumEntrypoints() returned " + ROCDEC_TOSTR(max_entrypoints) +
                 " for device_id=" + ROCDEC_TOSTR(ctx.device_id) +
                 ". No decode profile could be probed, so capability queries will fail.");
        return;
    }
    std::vector<VAEntrypoint> entrypoints(max_entrypoints);

    for (int i = 0; i < ctx.num_va_profiles; i++) {
        VAProfile profile = ctx.va_profile_list[i];
        if (profile == VAProfileNone) continue;

        // Check whether this profile supports VLD (decode) entrypoint.
        int num_ep = 0;
        VAStatus st = vaQueryConfigEntrypoints(ctx.va_display, profile, entrypoints.data(), &num_ep);
        if (st != VA_STATUS_SUCCESS) continue;
        if (num_ep > max_entrypoints) num_ep = max_entrypoints;
        bool has_vld = false;
        for (int e = 0; e < num_ep; e++) {
            if (entrypoints[e] == VAEntrypointVLD) { has_vld = true; break; }
        }
        if (!has_vld) continue;

        // Probe config attributes for this profile.
        VAConfigAttrib va_config_attrib;
        va_config_attrib.type = VAConfigAttribRTFormat;
        st = vaGetConfigAttributes(ctx.va_display, profile, VAEntrypointVLD, &va_config_attrib, 1);
        if (st != VA_STATUS_SUCCESS) continue;

        VAConfigID config_id = 0;
        st = vaCreateConfig(ctx.va_display, profile, VAEntrypointVLD, &va_config_attrib, 1, &config_id);
        if (st != VA_STATUS_SUCCESS) continue;

        unsigned int attr_count = 0;
        st = vaQuerySurfaceAttributes(ctx.va_display, config_id, nullptr, &attr_count);
        std::vector<VASurfaceAttrib> attr_list(attr_count);
        if (st == VA_STATUS_SUCCESS && attr_count > 0) {
            st = vaQuerySurfaceAttributes(ctx.va_display, config_id, attr_list.data(), &attr_count);
        }
        vaDestroyConfig(ctx.va_display, config_id);
        if (st != VA_STATUS_SUCCESS) continue;

        VaProfileCaps caps = {};
        caps.rt_format_attrib = va_config_attrib.value;
        DecodeSurfaceAttribs(attr_list.data(), attr_count, caps);
        ctx.profile_caps[profile] = caps;
    }

    // Individual profile failures above are skipped silently, since a driver legitimately
    // advertises profiles it cannot decode. Probing none of them is different: the cache stays
    // empty, and rather than answer every later rocDecGetDecoderCaps() with "unsupported" -- which
    // reads as a GPU without decode support rather than a failed probe -- CheckDecCapForCodecType()
    // fails those queries outright. Record the reason once here, where the detail is still known.
    if (ctx.profile_caps.empty()) {
        ErrorLog(g_rocdec_logger, "No VLD-capable VA profile could be probed out of " +
                 ROCDEC_TOSTR(ctx.num_va_profiles) + " profile(s) advertised for device_id=" +
                 ROCDEC_TOSTR(ctx.device_id) + ". Capability queries for this device will fail.");
    }
}
#endif

rocDecStatus VaContext::CheckDecCapForCodecType(RocdecDecodeCaps *dec_cap) {
    FunctionEntryLogWithArgs(g_rocdec_logger, RocDecFmtPtr(dec_cap));
    if (dec_cap == nullptr) {
        CriticalLog(g_rocdec_logger, "Null decode capability struct pointer.");
        FunctionExitLog(g_rocdec_logger);
        return ROCDEC_INVALID_PARAMETER;
    }
    // Clear every OUT field first. Only a supported configuration fills them in, at the end, so every other return
    // leaves them 0, as documented for an unsupported configuration, instead of the values from an earlier query on
    // the same struct or whatever an uninitialized struct held.
    dec_cap->is_supported = 0;
    dec_cap->num_decoders = 0;
    dec_cap->output_format_mask = 0;
    dec_cap->max_width = 0;
    dec_cap->max_height = 0;
    dec_cap->min_width = 0;
    dec_cap->min_height = 0;
    rocDecStatus rocdec_status = ROCDEC_SUCCESS;
    uint32_t va_ctx_id;
    rocdec_status = GetVaContext(dec_cap->device_id, &va_ctx_id);
    if (rocdec_status != ROCDEC_SUCCESS) {
        CriticalLog(g_rocdec_logger, "Failed to initialize.");
        FunctionExitLog(g_rocdec_logger);
        return rocdec_status;
    }

    std::lock_guard<std::mutex> lock(mutex);

    // GetVaContext() above already returned any initialization failure (driver not loadable, render
    // node inaccessible, libva and the driver disagreeing on a version). A probe that still produced
    // no decode profile means the driver initialized but advertised none, which is not an answer
    // about the hardware either. Reporting that as is_supported=0 makes a driver regression
    // indistinguishable from a GPU that never had a decoder, which is how a conformance sweep ends
    // up skipping every stream and reporting success. Fail the query instead, so the caller gets an
    // error rather than a verdict it cannot tell apart from a hardware limitation.
#ifndef _WIN32
    // A positive count is not evidence of decode capability: drivers advertise VAProfileNone for
    // the video post-processing entrypoint, so a list holding nothing else is the same failed-probe
    // case as an empty one.
    // Bound by the buffer as well as the count, in case a driver reports more than it filled.
    const size_t num_probed_profiles = std::min<size_t>(std::max(va_contexts_[va_ctx_id].num_va_profiles, 0),
                                                        va_contexts_[va_ctx_id].va_profile_list.size());
    const bool probe_empty = std::none_of(va_contexts_[va_ctx_id].va_profile_list.begin(),
                                          va_contexts_[va_ctx_id].va_profile_list.begin() + num_probed_profiles,
                                          [](VAProfile p) { return p != VAProfileNone; });
#else
    // On Windows every capability query is answered from the profile_caps cache, so an empty cache
    // is the failure even when the driver did advertise profiles: none of them probed VLD-capable.
    const bool probe_empty = va_contexts_[va_ctx_id].profile_caps.empty();
#endif
    if (probe_empty) {
        ErrorLog(g_rocdec_logger, "No decode profile could be probed for device_id=" +
                 ROCDEC_TOSTR(va_contexts_[va_ctx_id].device_id) + " out of " +
                 ROCDEC_TOSTR(va_contexts_[va_ctx_id].num_va_profiles) + " VA profile(s) advertised. "
                 "No capability can be reported; this is not a statement that the GPU lacks a decoder.");
        FunctionExitLog(g_rocdec_logger);
        return ROCDEC_NOT_INITIALIZED;
    }

    VAProfile va_profile = VAProfileNone;
    switch (dec_cap->codec_type) {
        case rocDecVideoCodec_HEVC: {
            if (dec_cap->bit_depth_minus_8 == 0) {
                va_profile = VAProfileHEVCMain;
            } else if (dec_cap->bit_depth_minus_8 == 2) {
                va_profile = VAProfileHEVCMain10;
            }
            break;
        }
        case rocDecVideoCodec_AVC: {
            va_profile = VAProfileH264Main;
            break;
        }
        case rocDecVideoCodec_VP9: {
            if (dec_cap->bit_depth_minus_8 == 0) {
                va_profile = VAProfileVP9Profile0;
            } else if (dec_cap->bit_depth_minus_8 == 2) {
                va_profile = VAProfileVP9Profile2;
            }
            break;
        }
        case rocDecVideoCodec_AV1: {
            if (dec_cap->bit_depth_minus_8 == 4) {
                // AV1 12-bit requires AV1 Profile 2 (Professional), which is only expressible with
                // libva >= 1.23. On older libva it must not fall back to Profile 0 (8/10-bit), which
                // would falsely report 12-bit as supported; leave va_profile as VAProfileNone so it is
                // reported unsupported.
#if VA_CHECK_VERSION(1, 23, 0)
                va_profile = VAProfileAV1Profile2;
#endif
            } else {
                va_profile = VAProfileAV1Profile0;
            }
            break;
        }
        default: {
            FunctionExitLog(g_rocdec_logger);
            return ROCDEC_SUCCESS;
        }
    }

    // A codec/bit-depth combination that maps to no VA profile (e.g. HEVC or VP9 12-bit) leaves
    // va_profile as VAProfileNone. Some drivers advertise VAProfileNone in the profile list (for the
    // video post-processing entrypoint), so it would pass the profile-list match below and then fail
    // vaCreateConfig() for VAEntrypointVLD. Treat it as an unsupported codec configuration instead.
    if (va_profile == VAProfileNone) {
        FunctionExitLog(g_rocdec_logger);
        return ROCDEC_SUCCESS;
    }

#ifndef _WIN32
    int i;
    for (i = 0; i < va_contexts_[va_ctx_id].num_va_profiles; i++) {
        if (va_contexts_[va_ctx_id].va_profile_list[i] == va_profile) {
            break;
        }
    }
    if (i == va_contexts_[va_ctx_id].num_va_profiles) {
        FunctionExitLog(g_rocdec_logger);
        return ROCDEC_SUCCESS;
    }

    // Check if the config attributes of the profile have been probed before
    if (va_profile != va_contexts_[va_ctx_id].va_profile || va_contexts_[va_ctx_id].config_attributes_probed == false) {
        va_contexts_[va_ctx_id].va_profile = va_profile;

        VAConfigAttrib va_config_attrib;
        unsigned int attr_count;
        std::vector<VASurfaceAttrib> attr_list;
        va_config_attrib.type = VAConfigAttribRTFormat;
        CHECK_VAAPI(vaGetConfigAttributes(va_contexts_[va_ctx_id].va_display, va_contexts_[va_ctx_id].va_profile, VAEntrypointVLD, &va_config_attrib, 1));
        va_contexts_[va_ctx_id].rt_format_attrib = va_config_attrib.value;

        CHECK_VAAPI(vaCreateConfig(va_contexts_[va_ctx_id].va_display, va_contexts_[va_ctx_id].va_profile, VAEntrypointVLD, &va_config_attrib, 1, &va_contexts_[va_ctx_id].va_config_id));
        CHECK_VAAPI(vaQuerySurfaceAttributes(va_contexts_[va_ctx_id].va_display, va_contexts_[va_ctx_id].va_config_id, 0, &attr_count));
        attr_list.resize(attr_count);
        CHECK_VAAPI(vaQuerySurfaceAttributes(va_contexts_[va_ctx_id].va_display, va_contexts_[va_ctx_id].va_config_id, attr_list.data(), &attr_count));
        CHECK_VAAPI(vaDestroyConfig(va_contexts_[va_ctx_id].va_display, va_contexts_[va_ctx_id].va_config_id));

        // Start from a zeroed record so that an attribute the driver omits for this profile
        // reports 0 rather than the value left behind by the previously probed profile.
        VaProfileCaps caps = {};
        DecodeSurfaceAttribs(attr_list.data(), attr_count, caps);
        va_contexts_[va_ctx_id].output_format_mask = caps.output_format_mask;
        va_contexts_[va_ctx_id].min_width = caps.min_width;
        va_contexts_[va_ctx_id].min_height = caps.min_height;
        va_contexts_[va_ctx_id].max_width = caps.max_width;
        va_contexts_[va_ctx_id].max_height = caps.max_height;
        va_contexts_[va_ctx_id].config_attributes_probed = true;
    }
#else
    // On Windows, capabilities were probed eagerly by ProbeAllProfileCaps() during
    // GetVaContext(). Look up the cached record; a miss means the profile is unsupported.
    {
        auto it = va_contexts_[va_ctx_id].profile_caps.find(va_profile);
        if (it == va_contexts_[va_ctx_id].profile_caps.end()) {
            FunctionExitLog(g_rocdec_logger);
            return ROCDEC_SUCCESS;
        }
        const VaProfileCaps& caps = it->second;
        va_contexts_[va_ctx_id].rt_format_attrib = caps.rt_format_attrib;
        va_contexts_[va_ctx_id].output_format_mask = caps.output_format_mask;
        va_contexts_[va_ctx_id].max_width = caps.max_width;
        va_contexts_[va_ctx_id].max_height = caps.max_height;
        va_contexts_[va_ctx_id].min_width = caps.min_width;
        va_contexts_[va_ctx_id].min_height = caps.min_height;
    }
#endif

    // Check chroma format
    switch (dec_cap->chroma_format) {
        case rocDecVideoChromaFormat_Monochrome: {
            if ((va_contexts_[va_ctx_id].rt_format_attrib & VA_RT_FORMAT_YUV400) == 0) {
                FunctionExitLog(g_rocdec_logger);
                return ROCDEC_SUCCESS;
            }
            break;
        }
        case rocDecVideoChromaFormat_420: {
            if ((va_contexts_[va_ctx_id].rt_format_attrib & (VA_RT_FORMAT_YUV420 | VA_RT_FORMAT_YUV420_10 | VA_RT_FORMAT_YUV420_12)) == 0) {
                FunctionExitLog(g_rocdec_logger);
                return ROCDEC_SUCCESS;
            }
            break;
        }
        case rocDecVideoChromaFormat_422: {
            if ((va_contexts_[va_ctx_id].rt_format_attrib & (VA_RT_FORMAT_YUV422 | VA_RT_FORMAT_YUV422_10 | VA_RT_FORMAT_YUV422_12)) == 0) {
                FunctionExitLog(g_rocdec_logger);
                return ROCDEC_SUCCESS;
            }
            break;
        }
        case rocDecVideoChromaFormat_444: {
            if ((va_contexts_[va_ctx_id].rt_format_attrib & (VA_RT_FORMAT_YUV444 | VA_RT_FORMAT_YUV444_10 | VA_RT_FORMAT_YUV444_12)) == 0) {
                FunctionExitLog(g_rocdec_logger);
                return ROCDEC_SUCCESS;
            }
            break;
        }
        default: {
            FunctionExitLog(g_rocdec_logger);
            return ROCDEC_SUCCESS;
        }
    }
    // Check bit depth
    switch (dec_cap->bit_depth_minus_8) {
        case 0: {
            if ((va_contexts_[va_ctx_id].rt_format_attrib & (VA_RT_FORMAT_YUV420 | VA_RT_FORMAT_YUV422 | VA_RT_FORMAT_YUV444 | VA_RT_FORMAT_YUV400)) == 0) {
                FunctionExitLog(g_rocdec_logger);
                return ROCDEC_SUCCESS;
            }
            break;
        }
        case 2: {
            if ((va_contexts_[va_ctx_id].rt_format_attrib & (VA_RT_FORMAT_YUV420_10 | VA_RT_FORMAT_YUV422_10 | VA_RT_FORMAT_YUV444_10)) == 0) {
                FunctionExitLog(g_rocdec_logger);
                return ROCDEC_SUCCESS;
            }
            break;
        }
        case 4: {
            if ((va_contexts_[va_ctx_id].rt_format_attrib & (VA_RT_FORMAT_YUV420_12 | VA_RT_FORMAT_YUV422_12 | VA_RT_FORMAT_YUV444_12)) == 0) {
                FunctionExitLog(g_rocdec_logger);
                return ROCDEC_SUCCESS;
            }
            break;
        }
        default: {
            FunctionExitLog(g_rocdec_logger);
            return ROCDEC_SUCCESS;
        }
    }

    dec_cap->is_supported = 1;
    dec_cap->num_decoders = va_contexts_[va_ctx_id].num_dec_engines;
    dec_cap->output_format_mask = va_contexts_[va_ctx_id].output_format_mask;
    // Check to ensure 10-bit output format is not set for an 8-bit stream
    if (dec_cap->bit_depth_minus_8 == 0) {
        dec_cap->output_format_mask &= ~k16BitOutputFormatMask;
    }
    dec_cap->max_width = va_contexts_[va_ctx_id].max_width;
    dec_cap->max_height = va_contexts_[va_ctx_id].max_height;
    dec_cap->min_width = va_contexts_[va_ctx_id].min_width;
    dec_cap->min_height = va_contexts_[va_ctx_id].min_height;
    FunctionExitLog(g_rocdec_logger);
    return ROCDEC_SUCCESS;
}

rocDecStatus VaContext::InitHIP(int device_id, hipDeviceProp_t& hip_dev_prop) {
    FunctionEntryLogWithArgs(g_rocdec_logger, ROCDEC_TOSTR(device_id));
    CHECK_HIP(hipGetDeviceCount(&num_devices_));
    if (num_devices_ < 1) {
        CriticalLog(g_rocdec_logger, "Didn't find any GPU.");
        FunctionExitLog(g_rocdec_logger);
        return ROCDEC_DEVICE_INVALID;
    }
    if (device_id >= num_devices_) {
        CriticalLog(g_rocdec_logger, "ERROR: the requested device_id is not found!");
        FunctionExitLog(g_rocdec_logger);
        return ROCDEC_DEVICE_INVALID;
    }
    CHECK_HIP(hipSetDevice(device_id));
    CHECK_HIP(hipGetDeviceProperties(&hip_dev_prop, device_id));
    FunctionExitLog(g_rocdec_logger);
    return ROCDEC_SUCCESS;
}

#ifndef _WIN32
rocDecStatus VaContext::InitVAAPI(int va_ctx_idx, std::string drm_node) {
    FunctionEntryLogWithArgs(g_rocdec_logger, ROCDEC_TOSTR(va_ctx_idx) + ", " + drm_node);
    InfoLog(g_rocdec_logger, "Opening DRM node: " + drm_node);
    va_contexts_[va_ctx_idx].drm_fd = open(drm_node.c_str(), O_RDWR);
    if (va_contexts_[va_ctx_idx].drm_fd < 0) {
        CriticalLog(g_rocdec_logger, "Failed to open drm node: " + drm_node);
        FunctionExitLog(g_rocdec_logger);
        return ROCDEC_NOT_INITIALIZED;
    }
    va_contexts_[va_ctx_idx].va_display = vaGetDisplayDRM(va_contexts_[va_ctx_idx].drm_fd);
    if (!va_contexts_[va_ctx_idx].va_display) {
        CriticalLog(g_rocdec_logger, "Failed to create VA display.");
        FunctionExitLog(g_rocdec_logger);
        return ROCDEC_NOT_INITIALIZED;
    }
    std::string va_driver_path;
    vaSetInfoCallback(va_contexts_[va_ctx_idx].va_display, [](void* user_context, const char* message) {
        std::string msg(message);
        if (msg.find("Trying to open") != std::string::npos) {
            *static_cast<std::string*>(user_context) = msg;
        }
    }, &va_driver_path);
    int major_version = 0, minor_version = 0;
    VAStatus va_status = vaInitialize(va_contexts_[va_ctx_idx].va_display, &major_version, &minor_version);
    vaSetInfoCallback(va_contexts_[va_ctx_idx].va_display, nullptr, nullptr);
    if (va_status != VA_STATUS_SUCCESS) {
        CriticalLog(g_rocdec_logger, std::string("vaInitialize failed: ") + vaErrorStr(va_status));
        FunctionExitLog(g_rocdec_logger);
        return ROCDEC_RUNTIME_ERROR;
    }
    InfoLog(g_rocdec_logger, "VA-API version " + std::to_string(major_version) + "." + std::to_string(minor_version));
    const char* vendor_str = vaQueryVendorString(va_contexts_[va_ctx_idx].va_display);
    InfoLog(g_rocdec_logger, "VA-API vendor: " + std::string(vendor_str ? vendor_str : "<unknown>"));
    if (!va_driver_path.empty()) {
        InfoLog(g_rocdec_logger, va_driver_path);
    }
    FunctionExitLog(g_rocdec_logger);
    return ROCDEC_SUCCESS;
}
#else
rocDecStatus VaContext::InitVAAPI(int va_ctx_idx, const LUID* adapter_luid) {
    FunctionEntryLogWithArgs(g_rocdec_logger, ROCDEC_TOSTR(va_ctx_idx));
    InfoLog(g_rocdec_logger, "Initializing VA-API via vaon12 (LUID: " +
            ROCDEC_TOSTR(adapter_luid->HighPart) + ":" + ROCDEC_TOSTR(adapter_luid->LowPart) + ")");

    va_contexts_[va_ctx_idx].va_display = vaGetDisplayWin32(adapter_luid);
    if (!va_contexts_[va_ctx_idx].va_display) {
        CriticalLog(g_rocdec_logger, "Failed to create VA display via vaGetDisplayWin32.");
        FunctionExitLog(g_rocdec_logger);
        return ROCDEC_NOT_INITIALIZED;
    }
    std::string va_driver_path;
    vaSetInfoCallback(va_contexts_[va_ctx_idx].va_display, [](void* user_context, const char* message) {
        std::string msg(message);
        if (msg.find("Trying to open") != std::string::npos) {
            *static_cast<std::string*>(user_context) = msg;
        }
    }, &va_driver_path);
    int major_version = 0, minor_version = 0;
    VAStatus va_status = vaInitialize(va_contexts_[va_ctx_idx].va_display, &major_version, &minor_version);
    vaSetInfoCallback(va_contexts_[va_ctx_idx].va_display, nullptr, nullptr);
    if (va_status != VA_STATUS_SUCCESS) {
        CriticalLog(g_rocdec_logger, std::string("vaInitialize failed: ") + vaErrorStr(va_status));
        FunctionExitLog(g_rocdec_logger);
        return ROCDEC_RUNTIME_ERROR;
    }
    InfoLog(g_rocdec_logger, "VA-API version " + std::to_string(major_version) + "." + std::to_string(minor_version));
    const char* vendor_str = vaQueryVendorString(va_contexts_[va_ctx_idx].va_display);
    InfoLog(g_rocdec_logger, "VA-API vendor: " + std::string(vendor_str ? vendor_str : "<unknown>"));
    if (!va_driver_path.empty()) {
        InfoLog(g_rocdec_logger, va_driver_path);
    }
    FunctionExitLog(g_rocdec_logger);
    return ROCDEC_SUCCESS;
}
#endif

#ifndef _WIN32
void VaContext::GetVisibleDevices(std::vector<int>& visible_devices_vetor) {
    FunctionEntryLogWithArgs(g_rocdec_logger, "");
    // First, check if the ROCR_VISIBLE_DEVICES environment variable is present
    const char *visible_devices = std::getenv("ROCR_VISIBLE_DEVICES");
    // If ROCR_VISIBLE_DEVICES is not present, check if HIP_VISIBLE_DEVICES is present
    if (visible_devices == nullptr) {
        visible_devices = std::getenv("HIP_VISIBLE_DEVICES");
    }
    // Parse via a helper that copies before tokenising, so the std::getenv()
    // buffer (the process environment) is never modified (mutating it is UB).
    visible_devices_vetor = ParseVisibleDevicesCsv(visible_devices);
    std::sort(visible_devices_vetor.begin(), visible_devices_vetor.end());
    FunctionExitLog(g_rocdec_logger);
}

void VaContext::GetDrmNodeOffset(std::string device_name, uint8_t device_id, std::vector<int>& visible_devices, ComputePartition current_compute_partition, int &offset) {
    switch (current_compute_partition) {
        case kSpx:
            offset = 0;
            break;
        case kDpx:
            if (device_id < visible_devices.size()) {
                offset = (visible_devices[device_id] % 2);
            } else {
                offset = (device_id % 2);
            }
            break;
        case kTpx:
            if (device_id < visible_devices.size()) {
               offset = (visible_devices[device_id] % 3);
            } else {
                offset = (device_id % 3);
            }
            break;
        case kQpx:
            if (device_id < visible_devices.size()) {
                offset = (visible_devices[device_id] % 4);
            } else {
                offset = (device_id % 4);
            }
            break;
        case kCpx:
            // Note: The MI300 series share the same gfx_arch_name (gfx942).
            // Therefore, we cannot use gfx942 to distinguish between MI300X, MI300A etc.
            // Instead, use the device name to identify MI300A etc.
            std::string mi300a = "MI300A";
            size_t found_mi300a = device_name.find(mi300a);
            std::string mi308 = "MI308";
            size_t found_mi308 = device_name.find(mi308);
            if (found_mi300a != std::string::npos) {
                if (device_id < visible_devices.size()) {
                    offset = (visible_devices[device_id] % 6);
                } else {
                    offset = (device_id % 6);
                }
            } else if (found_mi308 != std::string::npos) {
                if (device_id < visible_devices.size()) {
                    offset = (visible_devices[device_id] % 4);
                } else {
                    offset = (device_id % 4);
                }
            } else {
                if (device_id < visible_devices.size()) {
                    offset = (visible_devices[device_id] % 8);
                } else {
                    offset = (device_id % 8);
                }
            }
            break;
    }
}

/**
 * @brief Retrieves GPU UUIDs and maps them to render node IDs and compute partitions.
 *
 * This function iterates through all render nodes in the /dev/dri directory,
 * extracts the render node ID from the filename, and then reads the unique GPU
 * UUID from the corresponding sysfs path. It maps each unique GPU UUID to its
 * corresponding render node ID and stores this mapping in the gpu_uuids_to_render_nodes_map_.
 * Additionally, it maps the unique GPU UUID to the current compute partition if available.
 */
void VaContext::GetGpuUuids() {
    std::string dri_path = "/dev/dri";
    DIR* dir = opendir(dri_path.c_str());
    if (dir) {
        struct dirent* entry;
        // Iterate through all render nodes
        while ((entry = readdir(dir)) != nullptr) {
            std::string filename = entry->d_name;
            // Check if the file name starts with "renderD"
            if (filename.find("renderD") == 0) {
                // Extract the integer part from the render node name (e.g., 128 from renderD128)
                int render_id = std::stoi(filename.substr(7));
                std::string sys_device_path = "/sys/class/drm/" + filename + "/device";
                struct stat info;
                if (stat(sys_device_path.c_str(), &info) == 0) {
                    std::string bus_id = GetRenderNodeBusId(filename);
                    if (!bus_id.empty()) {
                        gpu_pci_bdf_to_render_nodes_map_[bus_id] = render_id;
                    }
                    std::string unique_id_path = sys_device_path + "/unique_id";
                    std::ifstream unique_id_file(unique_id_path);
                    std::string unique_id;
                    if (unique_id_file.is_open() && std::getline(unique_id_file, unique_id)) {
                        if (!unique_id.empty()) {
                            // Map the unique GPU UUID to the render node ID
                            gpu_uuids_to_render_nodes_map_[unique_id] = render_id;
                        }
                    }
                    unique_id_file.close();
                    if (!unique_id.empty()) {
                        unique_id_path = sys_device_path + "/current_compute_partition";
                        std::ifstream partition_file(unique_id_path);
                        std::string partition;
                        ComputePartition current_compute_partition = kSpx;
                        if (partition_file.is_open() && std::getline(partition_file, partition)) {
                            if (!partition.empty()) {
                                if (partition.compare("SPX") == 0 || partition.compare("spx") == 0) {
                                    current_compute_partition = kSpx;
                                } else if (partition.compare("DPX") == 0 || partition.compare("dpx") == 0) {
                                    current_compute_partition = kDpx;
                                } else if (partition.compare("TPX") == 0 || partition.compare("tpx") == 0) {
                                    current_compute_partition = kTpx;
                                } else if (partition.compare("QPX") == 0 || partition.compare("qpx") == 0) {
                                    current_compute_partition = kQpx;
                                } else if (partition.compare("CPX") == 0 || partition.compare("cpx") == 0) {
                                    current_compute_partition = kCpx;
                                }
                                // Map the unique GPU UUID to the compute partition
                                gpu_uuids_to_compute_partition_map_[unique_id] = current_compute_partition;
                                if (!bus_id.empty()) {
                                    gpu_pci_bdf_to_compute_partition_map_[bus_id] = current_compute_partition;
                                }
                            }
                        }
                        partition_file.close();
                    }
                }
            }
        }
        closedir(dir);
    }
}
std::string VaContext::GetRenderNodeBusId(const std::string& render_node_name) {
    std::string device_link = "/sys/class/drm/" + render_node_name + "/device";
    char* resolved = realpath(device_link.c_str(), nullptr);
    if (resolved == nullptr) {
        return "";
    }
    std::string path(resolved);
    free(resolved);
    size_t pos = path.find_last_of('/');
    std::string bus_id = (pos == std::string::npos) ? path : path.substr(pos + 1);
    if (bus_id.find(':') == std::string::npos || bus_id.find('.') == std::string::npos) {
        return "";
    }
    std::transform(bus_id.begin(), bus_id.end(), bus_id.begin(),
                   [](unsigned char c) { return std::tolower(c); });
    size_t dot_pos = bus_id.find_last_of('.');
    if (dot_pos != std::string::npos) {
        bus_id = bus_id.substr(0, dot_pos);
    }
    return bus_id;
}

std::string VaContext::GetFirstAvailableDrmNode() {
    std::string dri_path = "/dev/dri";
    DIR* dir = opendir(dri_path.c_str());
    if (!dir) {
        return "";
    }
    int min_render_id = -1;
    struct dirent* entry;
    while ((entry = readdir(dir)) != nullptr) {
        std::string filename = entry->d_name;
        if (filename.find("renderD") == 0 && filename.size() > 7) {
            try {
                int render_id = std::stoi(filename.substr(7));
                if (min_render_id < 0 || render_id < min_render_id) {
                    min_render_id = render_id;
                }
            } catch (...) {
            }
        }
    }
    closedir(dir);
    if (min_render_id < 0) {
        return "";
    }
    return "/dev/dri/renderD" + std::to_string(min_render_id);
}
#endif // !_WIN32
