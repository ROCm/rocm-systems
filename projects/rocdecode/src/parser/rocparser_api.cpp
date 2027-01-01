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
#include "parser_handle.h"
#include "../commons.h"

namespace rocdecode {

// The display delay limit leaves room for the largest DPB size each parser passes to CheckAndAdjustDecBufPoolSize.
static_assert(MAX_DEC_BUF_POOL_DPB_SIZE >= AVC_MAX_DPB_FRAMES, "AVC DPB size exceeds MAX_DEC_BUF_POOL_DPB_SIZE");
static_assert(MAX_DEC_BUF_POOL_DPB_SIZE >= HEVC_MAX_DPB_FRAMES, "HEVC DPB size exceeds MAX_DEC_BUF_POOL_DPB_SIZE");
static_assert(MAX_DEC_BUF_POOL_DPB_SIZE >= VP9_BUFFER_POOL_MAX_SIZE, "VP9 buffer pool size exceeds MAX_DEC_BUF_POOL_DPB_SIZE");
static_assert(MAX_DEC_BUF_POOL_DPB_SIZE >= BUFFER_POOL_MAX_SIZE * 2, "AV1 film grain buffer pool size exceeds MAX_DEC_BUF_POOL_DPB_SIZE");

/************************************************************************************************/
//! \ingroup FUNCTS
//! \fn rocParserStatus ROCDECAPI rocDecCreateVideoParser(RocdecVideoParser *parser_handle, RocdecParserParams *parser_params)
//! Create video parser object and initialize
/************************************************************************************************/
rocDecStatus ROCDECAPI
rocDecCreateVideoParser(RocdecVideoParser *parser_handle, RocdecParserParams *parser_params) {
    FunctionEntryLogWithArgs(g_rocdec_logger, RocDecFmtPtr(parser_handle) + ", " + RocDecFmtPtr(parser_params));
    if (parser_handle == nullptr || parser_params == nullptr) {
        FunctionExitLog(g_rocdec_logger);
        return ROCDEC_INVALID_PARAMETER;
    }

    if (parser_params->codec_type != rocDecVideoCodec_HEVC &&
        parser_params->codec_type != rocDecVideoCodec_AVC &&
        parser_params->codec_type != rocDecVideoCodec_VP9 &&
        parser_params->codec_type != rocDecVideoCodec_AV1) {
        CriticalLog(g_rocdec_logger, "Error: The current version of rocDecode officially supports only the H.265 (HEVC), H.264 (AVC), AV1 and VP9 codecs.");
        FunctionExitLog(g_rocdec_logger);
        return ROCDEC_NOT_IMPLEMENTED;
    }

    if (parser_params->max_num_decode_surfaces > MAX_DEC_BUF_POOL_SIZE || parser_params->max_display_delay > MAX_DISPLAY_DELAY) {
        CriticalLog(g_rocdec_logger, "Error: max_num_decode_surfaces " + ROCDEC_TOSTR(parser_params->max_num_decode_surfaces) +
                    " and max_display_delay " + ROCDEC_TOSTR(parser_params->max_display_delay) + " must not exceed " +
                    ROCDEC_TOSTR(MAX_DEC_BUF_POOL_SIZE) + " and " + ROCDEC_TOSTR(MAX_DISPLAY_DELAY) + ".");
        FunctionExitLog(g_rocdec_logger);
        return ROCDEC_INVALID_PARAMETER;
    }

    RocdecVideoParser handle = nullptr;
    try {
        handle = new RocParserHandle(parser_params);
    }
    catch(const std::exception& e) {
        CriticalLog(g_rocdec_logger, "Error: Failed to init the rocDecode handle, " + ROCDEC_STR(e.what()));
        FunctionExitLog(g_rocdec_logger);
        return ROCDEC_RUNTIME_ERROR;
    }
    *parser_handle = handle;
    FunctionExitLog(g_rocdec_logger);
    return rocDecStatus::ROCDEC_SUCCESS;
}

/************************************************************************************************/
//! \ingroup FUNCTS
//! \fn rocParserStatus ROCDECAPI rocDecParseVideoData(RocdecVideoParser parser_handle, RocdecSourceDataPacket *packet)
//! Parse the video data from source data packet in packet
//! Extracts parameter sets like SPS, PPS, bitstream etc. from packet and
//! calls back pfn_decode_picture with RocdecPicParams data for kicking of HW decoding
//! calls back pfn_sequence_callback with RocdecVideoFormat data for initial sequence header or when
//! the decoder encounters a video format change
//! calls back pfn_display_picture with ROCDECPARSERDISPINFO data to display a video frame
/************************************************************************************************/
rocDecStatus ROCDECAPI
rocDecParseVideoData(RocdecVideoParser parser_handle, RocdecSourceDataPacket *packet) {
    FunctionEntryLogWithArgs(g_rocdec_logger, RocDecFmtPtr(parser_handle) + ", " + RocDecFmtPtr(packet));
    if (parser_handle == nullptr || packet == nullptr) {
        FunctionExitLog(g_rocdec_logger);
        return ROCDEC_INVALID_PARAMETER;
    }
    auto roc_parser_handle = static_cast<RocParserHandle *>(parser_handle);
    rocDecStatus ret;
    try {
        ret = roc_parser_handle->ParseVideoData(packet);
    }
    catch(const std::exception& e) {
        roc_parser_handle->CaptureError(e.what());
        CriticalLog(g_rocdec_logger, ROCDEC_STR(e.what()));
        FunctionExitLog(g_rocdec_logger);
        return ROCDEC_RUNTIME_ERROR;
    }
    FunctionExitLog(g_rocdec_logger);
    return ret;
}

/************************************************************************************************/
//! \ingroup FUNCTS
//! \fn rocDecStatus ROCDECAPI rocDecDestroyVideoParser(RocdecVideoParser parser_handle)
//! Destroy the video parser object
/************************************************************************************************/
extern rocDecStatus ROCDECAPI
rocDecDestroyVideoParser(RocdecVideoParser parser_handle) {
    FunctionEntryLogWithArgs(g_rocdec_logger, RocDecFmtPtr(parser_handle));
    if (parser_handle == nullptr) {
        FunctionExitLog(g_rocdec_logger);
        return ROCDEC_INVALID_PARAMETER;
    }
    auto roc_parser_handle = static_cast<RocParserHandle *>(parser_handle);
    rocDecStatus ret;
    try {
        ret = roc_parser_handle->DestroyParser();
    }
    catch(const std::exception& e) {
        roc_parser_handle->CaptureError(e.what());
        delete roc_parser_handle;
        CriticalLog(g_rocdec_logger, ROCDEC_STR(e.what()));
        FunctionExitLog(g_rocdec_logger);
        return ROCDEC_RUNTIME_ERROR;
    }
    delete roc_parser_handle;
    FunctionExitLog(g_rocdec_logger);
    return ret;
}
} //namespace rocdecode