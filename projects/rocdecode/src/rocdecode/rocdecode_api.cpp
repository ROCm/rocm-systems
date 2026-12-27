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
#include "dec_handle.h"
#include "rocdecode/rocdecode.h"
#include "vaapi_videodecoder.h"
#include "../commons.h"

namespace rocdecode {

/*****************************************************************************************************/
//! \fn rocDecStatus ROCDECAPI rocDecCreateDecoder(rocDecDecoderHandle *decoder_handle, RocDecoderCreateInfo *decoder_create_info)
//! Create the decoder object based on decoder_create_info. A handle to the created decoder is returned
/*****************************************************************************************************/
rocDecStatus ROCDECAPI
rocDecCreateDecoder(rocDecDecoderHandle *decoder_handle, RocDecoderCreateInfo *decoder_create_info) {
    FunctionEntryLogWithArgs(g_rocdec_logger, RocDecFmtPtr(decoder_handle) + ", " + RocDecFmtPtr(decoder_create_info));
    // A failed create returns NULL in *decoder_handle. Clearing it first covers every failure below, so a caller that
    // destroys the handle after a failed create can't destroy a stale handle left in its variable.
    if (decoder_handle != nullptr) {
        *decoder_handle = nullptr;
    }
    if (decoder_handle == nullptr || decoder_create_info == nullptr) {
        CriticalLog(g_rocdec_logger, "Null pointer");
        FunctionExitLog(g_rocdec_logger);
        return ROCDEC_INVALID_PARAMETER;
    }
    rocDecDecoderHandle handle = nullptr;
    try {
        handle = new DecHandle(*decoder_create_info);
    }
    catch(const std::exception& e) {
        CriticalLog(g_rocdec_logger, "Error: Failed to init the rocDecode handle, " + ROCDEC_STR(e.what()));
        FunctionExitLog(g_rocdec_logger);
        return ROCDEC_NOT_INITIALIZED;
    }
    rocDecStatus ret = ROCDEC_SUCCESS;
    try {
        // Construct the VaContext singleton (which loads the VA-API libraries and can throw) before
        // InitializeDecoder, so a loader failure is caught below and the create returns
        // ROCDEC_NOT_INITIALIZED with no handle, ahead of any error that InitializeDecoder would report
        // for decoder_create_info.
        VaContext::GetInstance();
        ret = static_cast<DecHandle *>(handle)->roc_decoder_->InitializeDecoder();
    }
    catch(const std::exception& e) {
        CriticalLog(g_rocdec_logger, "Error: Failed to initialize VA-API, " + ROCDEC_STR(e.what()));
        delete static_cast<DecHandle *>(handle);
        FunctionExitLog(g_rocdec_logger);
        return ROCDEC_NOT_INITIALIZED;
    }
    if (ret != ROCDEC_SUCCESS) {
        // A failed create returns no handle, so the caller has nothing to destroy. Free what InitializeDecoder
        // allocated before it failed, such as the VA display and surfaces, here.
        delete static_cast<DecHandle *>(handle);
        FunctionExitLog(g_rocdec_logger);
        return ret;
    }
    *decoder_handle = handle;
    FunctionExitLog(g_rocdec_logger);
    return ret;
}

/*****************************************************************************************************/
//! \fn rocDecStatus ROCDECAPI rocDecDestroyDecoder(rocDecDecoderHandle decoder_handle)
//! Destroy the decoder object
/*****************************************************************************************************/
rocDecStatus ROCDECAPI
rocDecDestroyDecoder(rocDecDecoderHandle decoder_handle) {
    FunctionEntryLogWithArgs(g_rocdec_logger, RocDecFmtPtr(decoder_handle));
    if (decoder_handle == nullptr) {
        FunctionExitLog(g_rocdec_logger);
        return ROCDEC_INVALID_PARAMETER;
    }
    auto handle = static_cast<DecHandle *>(decoder_handle);
    delete handle;
    FunctionExitLog(g_rocdec_logger);
    return ROCDEC_SUCCESS;
}

/**********************************************************************************************************************/
//! \fn rocDecStatus ROCDECAPI rocdecGetDecoderCaps(RocdecDecodeCaps *pdc)
//! Queries decode capabilities of AMD's VCN decoder based on codec type, chroma_format and BitDepthMinus8 parameters.
//! 1. Application fills IN parameters codec_type, chroma_format and BitDepthMinus8 of RocdecDecodeCaps structure
//! 2. On calling rocdecGetDecoderCaps, driver fills OUT parameters if the IN parameters are supported
//!    If IN parameters passed to the driver are not supported by AMD-VCN-HW, then all OUT params are set to 0.
/**********************************************************************************************************************/
rocDecStatus ROCDECAPI
rocDecGetDecoderCaps(RocdecDecodeCaps *pdc) {
    FunctionEntryLogWithArgs(g_rocdec_logger, RocDecFmtPtr(pdc));
    if (pdc == nullptr) {
        FunctionExitLog(g_rocdec_logger);
        return ROCDEC_INVALID_PARAMETER;
    }
    rocDecStatus ret = ROCDEC_SUCCESS;
    try {
        // Constructs the VaContext singleton on first use, which loads the VA-API libraries and can throw.
        ret = VaContext::GetInstance().CheckDecCapForCodecType(pdc);
    }
    catch(const std::exception& e) {
        CriticalLog(g_rocdec_logger, "Error: Failed to initialize VA-API, " + ROCDEC_STR(e.what()));
        FunctionExitLog(g_rocdec_logger);
        return ROCDEC_NOT_INITIALIZED;
    }
    if (ret != ROCDEC_SUCCESS) {
        CriticalLog(g_rocdec_logger, "Error: Failed to obtain decoder capabilities from driver.");
        FunctionExitLog(g_rocdec_logger);
        return ret;
    }
    FunctionExitLog(g_rocdec_logger);
    return ROCDEC_SUCCESS;
}

/*****************************************************************************************************/
//! \fn rocDecStatus ROCDECAPI rocDecDecodeFrame(rocDecDecoderHandle decoder_handle, RocdecPicParams *pic_params)
//! Decodes a single picture
//! Submits the frame for HW decoding 
/*****************************************************************************************************/
rocDecStatus ROCDECAPI
rocDecDecodeFrame(rocDecDecoderHandle decoder_handle, RocdecPicParams *pic_params) {
    FunctionEntryLogWithArgs(g_rocdec_logger, RocDecFmtPtr(decoder_handle) + ", " + RocDecFmtPtr(pic_params));
    if (decoder_handle == nullptr || pic_params == nullptr) {
        FunctionExitLog(g_rocdec_logger);
        return ROCDEC_INVALID_PARAMETER;
    }
    auto handle = static_cast<DecHandle *>(decoder_handle);
    rocDecStatus ret;
    try {
        ret = handle->roc_decoder_->DecodeFrame(pic_params);
    }
    catch(const std::exception& e) {
        handle->CaptureError(e.what());
        CriticalLog(g_rocdec_logger, ROCDEC_STR(e.what()));
        FunctionExitLog(g_rocdec_logger);
        return ROCDEC_RUNTIME_ERROR;
    }
    FunctionExitLog(g_rocdec_logger);
    return ret;
}

/************************************************************************************************************/
//! \fn rocDecStatus ROCDECAPI RocdecGetDecodeStatus(rocDecDecoderHandle decoder_handle, int pic_idx, RocdecDecodeStatus* decode_status);
//! Get the decode status for frame corresponding to pic_idx
//! Please note that this API makes a non-blocking call and returns the status of the frame associated with nPicIdx at the time of the call,
//! without waiting for the decoding to complete. The decode_status->decode_status can be either rocDecodeStatus_Success, indicating that
//! the decoding has been completed, or rocDecodeStatus_InProgress, which means that the decoding is still in progress.
/************************************************************************************************************/
rocDecStatus ROCDECAPI
rocDecGetDecodeStatus(rocDecDecoderHandle decoder_handle, int pic_idx, RocdecDecodeStatus* decode_status) {
    FunctionEntryLogWithArgs(g_rocdec_logger, RocDecFmtPtr(decoder_handle) + ", " + ROCDEC_TOSTR(pic_idx) + ", " + RocDecFmtPtr(decode_status));
    if (decoder_handle == nullptr || decode_status == nullptr) {
        FunctionExitLog(g_rocdec_logger);
        return ROCDEC_INVALID_PARAMETER;
    }
    auto handle = static_cast<DecHandle *>(decoder_handle);
    rocDecStatus ret;
    try {
        ret = handle->roc_decoder_->GetDecodeStatus(pic_idx, decode_status);
    }
    catch(const std::exception& e) {
        handle->CaptureError(e.what());
        CriticalLog(g_rocdec_logger, ROCDEC_STR(e.what()));
        FunctionExitLog(g_rocdec_logger);
        return ROCDEC_RUNTIME_ERROR;
    }
    FunctionExitLog(g_rocdec_logger);
    return ret;
}

/*********************************************************************************************************/
//! \fn rocDecStatus ROCDECAPI rocDecReconfigureDecoder(rocDecDecoderHandle decoder_handle, RocdecReconfigureDecoderInfo *reconfig_params)
//! Used to reuse single decoder for multiple clips. Currently supports resolution change and display area change
//! for same codec. Must be called during RocdecParserParams::pfn_sequence_callback
/*********************************************************************************************************/
rocDecStatus ROCDECAPI
rocDecReconfigureDecoder(rocDecDecoderHandle decoder_handle, RocdecReconfigureDecoderInfo *reconfig_params) {
    FunctionEntryLogWithArgs(g_rocdec_logger, RocDecFmtPtr(decoder_handle) + ", " + RocDecFmtPtr(reconfig_params));
    if (decoder_handle == nullptr || reconfig_params == nullptr) {
        FunctionExitLog(g_rocdec_logger);
        return ROCDEC_INVALID_PARAMETER;
    }
    auto handle = static_cast<DecHandle *>(decoder_handle);
    rocDecStatus ret;
    try {
        ret = handle->roc_decoder_->ReconfigureDecoder(reconfig_params);
    }
    catch(const std::exception& e) {
        handle->CaptureError(e.what());
        CriticalLog(g_rocdec_logger, ROCDEC_STR(e.what()));
        FunctionExitLog(g_rocdec_logger);
        return ROCDEC_RUNTIME_ERROR;
    }
    FunctionExitLog(g_rocdec_logger);
    return ret;
}

/************************************************************************************************************************/
//! \fn rocDecStatus ROCDECAPI rocDecGetVideoFrame(rocDecDecoderHandle decoder_handle, int pic_idx, unsigned int *dev_mem_ptr,
//!         unsigned int *horizontal_pitch, RocdecProcParams *vid_postproc_params);
//! Map video frame corresponding to pic_idx for use in HIP. Returns HIP device pointer and associated
//! pitch(horizontal stride) of the video frame. Returns device memory pointers for each plane (Y, U and V) separately.
//! Please note that this API is a blocking call. If the video frame associated with the pic_idx is not ready, the call
//! will wait for the decoding to complete before mapping the video frame for use in HIP.
/************************************************************************************************************************/
rocDecStatus ROCDECAPI
rocDecGetVideoFrame(rocDecDecoderHandle decoder_handle, int pic_idx,
                    void *dev_mem_ptr[3], uint32_t *horizontal_pitch, RocdecProcParams *vid_postproc_params) {
    FunctionEntryLogWithArgs(g_rocdec_logger, RocDecFmtPtr(decoder_handle) + ", " + ROCDEC_TOSTR(pic_idx) + ", " +
                             RocDecFmtPtr(dev_mem_ptr) + ", " + RocDecFmtPtr(horizontal_pitch) + ", " + RocDecFmtPtr(vid_postproc_params));
    if (decoder_handle == nullptr || dev_mem_ptr == nullptr || horizontal_pitch == nullptr || vid_postproc_params == nullptr) {
        FunctionExitLog(g_rocdec_logger);
        return ROCDEC_INVALID_PARAMETER;
    }
    auto handle = static_cast<DecHandle *>(decoder_handle);
    rocDecStatus ret;
    try {
        ret = handle->roc_decoder_->GetVideoFrame(pic_idx, dev_mem_ptr, horizontal_pitch, vid_postproc_params);
    }
    catch(const std::exception& e) {
        handle->CaptureError(e.what());
        CriticalLog(g_rocdec_logger, ROCDEC_STR(e.what()));
        FunctionExitLog(g_rocdec_logger);
        return ROCDEC_RUNTIME_ERROR;
    }
    FunctionExitLog(g_rocdec_logger);
    return ret;
}

/*****************************************************************************************************/
//! \fn const char* ROCDECAPI rocDecGetErrorName(rocDecStatus rocdec_status)
//! \ingroup group_amd_rocdecode
//! Return name of the specified error code in text form.
/*****************************************************************************************************/
const char* ROCDECAPI rocDecGetErrorName(rocDecStatus rocdec_status) {
    FunctionEntryLogWithArgs(g_rocdec_logger, ROCDEC_TOSTR(rocdec_status));
    const char* name;
    switch (rocdec_status) {
        case ROCDEC_SUCCESS:
            name = "ROCDEC_SUCCESS";
            break;
        case ROCDEC_DEVICE_INVALID:
            name = "ROCDEC_DEVICE_INVALID";
            break;
        case ROCDEC_CONTEXT_INVALID:
            name = "ROCDEC_CONTEXT_INVALID";
            break;
        case ROCDEC_RUNTIME_ERROR:
            name = "ROCDEC_RUNTIME_ERROR";
            break;
        case ROCDEC_OUTOF_MEMORY:
            name = "ROCDEC_OUTOF_MEMORY";
            break;
        case ROCDEC_INVALID_PARAMETER:
            name = "ROCDEC_INVALID_PARAMETER";
            break;
        case ROCDEC_NOT_IMPLEMENTED:
            name = "ROCDEC_NOT_IMPLEMENTED";
            break;
        case ROCDEC_NOT_INITIALIZED:
            name = "ROCDEC_NOT_INITIALIZED";
            break;
        case ROCDEC_NOT_SUPPORTED:
            name = "ROCDEC_NOT_SUPPORTED";
            break;
        default:
            name = "UNKNOWN_ERROR";
            break;
    }
    FunctionExitLog(g_rocdec_logger);
    return name;
}
} //namespace rocdecode