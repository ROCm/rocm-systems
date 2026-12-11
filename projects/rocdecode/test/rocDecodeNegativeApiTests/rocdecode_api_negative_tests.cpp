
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

#include "rocdecode_api_negative_tests.h"
#include <cstdint>
#include <cstdio>
#include <iterator>
#include <string>
#include <vector>

RocDecodeApiNegativeTests:: RocDecodeApiNegativeTests() : decoder_create_info_{} {};

RocDecodeApiNegativeTests::~RocDecodeApiNegativeTests() {
    rocDecDestroyDecoder(decoder_handle_);
    rocDecDestroyVideoParser(parser_handle_);
}

int RocDecodeApiNegativeTests::TestInvalidCreateDecoder() {
    std::cout << "info: Executing negative test cases for the rocDecCreateDecoder API" << std::endl;
    // Scenario 1: Pass nullptr for decoder_handle and decoder_create_info
    rocDecStatus rocdecode_status = rocDecCreateDecoder(nullptr, nullptr);
    if (rocdecode_status != ROCDEC_INVALID_PARAMETER) {
        std::cerr << "Expected ROCDEC_INVALID_PARAMETER but got " << rocDecGetErrorName(rocdecode_status) << std::endl;
        return EXIT_FAILURE;
    }

    // Scenario 2: Pass an empty decoder_create_info_
    rocdecode_status = rocDecCreateDecoder(&decoder_handle_, &decoder_create_info_);
    if (rocdecode_status != ROCDEC_INVALID_PARAMETER) {
        std::cerr << "Expected ROCDEC_INVALID_PARAMETER but got " << rocDecGetErrorName(rocdecode_status) << std::endl;
        return EXIT_FAILURE;
    }
    rocdecode_status = rocDecDestroyDecoder(decoder_handle_);
    if (rocdecode_status != ROCDEC_SUCCESS) {
        std::cerr << "Expected ROCDEC_SUCCESS but got " << rocDecGetErrorName(rocdecode_status) << std::endl;
        return EXIT_FAILURE;
    }

    // Scenario 3: Pass invalid device_id in decoder_create_info
    decoder_create_info_.device_id = 255; // Assuming 255 is an invalid device ID
    decoder_create_info_.num_decode_surfaces = 1;
    rocdecode_status = rocDecCreateDecoder(&decoder_handle_, &decoder_create_info_);
    if (rocdecode_status != ROCDEC_NOT_SUPPORTED) {
        std::cerr << "Expected ROCDEC_NOT_SUPPORTED but got " << rocDecGetErrorName(rocdecode_status) << std::endl;
        return EXIT_FAILURE;
    }
    rocdecode_status = rocDecDestroyDecoder(decoder_handle_);
    if (rocdecode_status != ROCDEC_SUCCESS) {
        std::cerr << "Expected ROCDEC_SUCCESS but got " << rocDecGetErrorName(rocdecode_status) << std::endl;
        return EXIT_FAILURE;
    }

    // Scenario 4: Pass zero width and height in decoder_create_info
    decoder_create_info_.device_id = 0; // Reset to valid device ID
    decoder_create_info_.width = 0;
    decoder_create_info_.height = 0;
    rocdecode_status = rocDecCreateDecoder(&decoder_handle_, &decoder_create_info_);
    if (rocdecode_status != ROCDEC_NOT_SUPPORTED) {
        std::cerr << "Expected ROCDEC_NOT_SUPPORTED but got " << rocDecGetErrorName(rocdecode_status) << std::endl;
        return EXIT_FAILURE;
    }
    rocdecode_status = rocDecDestroyDecoder(decoder_handle_);
    if (rocdecode_status != ROCDEC_SUCCESS) {
        std::cerr << "Expected ROCDEC_SUCCESS but got " << rocDecGetErrorName(rocdecode_status) << std::endl;
        return EXIT_FAILURE;
    }

    // Scenario 5: Pass unsupported codec type
    decoder_create_info_.width = 1920;
    decoder_create_info_.height = 1080;
    decoder_create_info_.codec_type = static_cast<rocDecVideoCodec>(999); // Invalid codec type
    rocdecode_status = rocDecCreateDecoder(&decoder_handle_, &decoder_create_info_);
    if (rocdecode_status != ROCDEC_NOT_SUPPORTED) {
        std::cerr << "Expected ROCDEC_NOT_SUPPORTED but got " << rocDecGetErrorName(rocdecode_status) << std::endl;
        return EXIT_FAILURE;
    }
    rocdecode_status = rocDecDestroyDecoder(decoder_handle_);
    if (rocdecode_status != ROCDEC_SUCCESS) {
        std::cerr << "Expected ROCDEC_SUCCESS but got " << rocDecGetErrorName(rocdecode_status) << std::endl;
        return EXIT_FAILURE;
    }

    // Scenario 6: Pass unsupported chroma_format
    decoder_create_info_.codec_type = rocDecVideoCodec_HEVC;
    decoder_create_info_.chroma_format = static_cast<rocDecVideoChromaFormat>(999);
    rocdecode_status = rocDecCreateDecoder(&decoder_handle_, &decoder_create_info_);
    if (rocdecode_status != ROCDEC_NOT_SUPPORTED) {
        std::cerr << "Expected ROCDEC_NOT_SUPPORTED but got " << rocDecGetErrorName(rocdecode_status) << std::endl;
        return EXIT_FAILURE;
    }
    rocdecode_status = rocDecDestroyDecoder(decoder_handle_);
    if (rocdecode_status != ROCDEC_SUCCESS) {
        std::cerr << "Expected ROCDEC_SUCCESS but got " << rocDecGetErrorName(rocdecode_status) << std::endl;
        return EXIT_FAILURE;
    }

    // Scenario 7: Pass unsupported bit_depth
    decoder_create_info_.chroma_format = rocDecVideoChromaFormat_420;
    decoder_create_info_.bit_depth_minus_8 = 6;
    rocdecode_status = rocDecCreateDecoder(&decoder_handle_, &decoder_create_info_);
    if (rocdecode_status != ROCDEC_NOT_SUPPORTED) {
        std::cerr << "Expected ROCDEC_NOT_SUPPORTED but got " << rocDecGetErrorName(rocdecode_status) << std::endl;
        return EXIT_FAILURE;
    }
    rocdecode_status = rocDecDestroyDecoder(decoder_handle_);
    if (rocdecode_status != ROCDEC_SUCCESS) {
        std::cerr << "Expected ROCDEC_SUCCESS but got " << rocDecGetErrorName(rocdecode_status) << std::endl;
        return EXIT_FAILURE;
    }

    // Scenario 8: Request scaling (target size differs from display_rect size), which is not supported.
    // A display_rect with no area stands for the whole 1920x1080 frame, so 960x1080 is scaling too.
    decoder_create_info_.bit_depth_minus_8 = 2;
    struct {
        decltype(decoder_create_info_.display_rect) display_rect;
        uint32_t target_width;
        uint32_t target_height;
    } const scaling_requests[] = {
        {{0, 0, 1920, 1080}, 960, 540},
        {{0, 0, 1920, 1080}, 1920, 1088},
        {{0, 0, 960, 0}, 960, 1080},
    };
    for (const auto &request : scaling_requests) {
        decoder_create_info_.display_rect = request.display_rect;
        decoder_create_info_.target_width = request.target_width;
        decoder_create_info_.target_height = request.target_height;
        rocdecode_status = rocDecCreateDecoder(&decoder_handle_, &decoder_create_info_);
        if (rocdecode_status != ROCDEC_NOT_SUPPORTED) {
            std::cerr << "Expected ROCDEC_NOT_SUPPORTED but got " << rocDecGetErrorName(rocdecode_status) << std::endl;
            return EXIT_FAILURE;
        }
        rocdecode_status = rocDecDestroyDecoder(decoder_handle_);
        if (rocdecode_status != ROCDEC_SUCCESS) {
            std::cerr << "Expected ROCDEC_SUCCESS but got " << rocDecGetErrorName(rocdecode_status) << std::endl;
            return EXIT_FAILURE;
        }
    }

    // Create a valid decoder_handle - This step ensures a valid decoder_handle_ is available for subsequent negative testing of other rocDecode APIs.
    decoder_create_info_.display_rect = {0, 0, 1920, 1080};
    decoder_create_info_.target_width = 1920;
    decoder_create_info_.target_height = 1080;
    rocdecode_status = rocDecCreateDecoder(&decoder_handle_, &decoder_create_info_);
    if (rocdecode_status != ROCDEC_SUCCESS) {
        std::cerr << "Expected ROCDEC_SUCCESS but got " << rocDecGetErrorName(rocdecode_status) << std::endl;
        return EXIT_FAILURE;
    }
    return EXIT_SUCCESS;
}

int RocDecodeApiNegativeTests::TestInvalidDestroyDecoder() {
    std::cout << "info: Executing negative test cases for the rocDecDestroyDecoder API" << std::endl;
    //Scenario 1: Pass nullptr for decoder_handle
    rocDecStatus rocdecode_status = rocDecDestroyDecoder(nullptr);
    if (rocdecode_status != ROCDEC_INVALID_PARAMETER) {
        std::cerr << "Expected ROCDEC_INVALID_PARAMETER but got " << rocDecGetErrorName(rocdecode_status) << std::endl;
        return EXIT_FAILURE;
    }
    return EXIT_SUCCESS;
}

int RocDecodeApiNegativeTests::TestInvalidGetDecoderCaps() {
    std::cout << "info: Executing negative test cases for the rocDecGetDecoderCaps API" << std::endl;
    // Scenario 1: Pass nullptr for decode_caps
    rocDecStatus rocdecode_status = rocDecGetDecoderCaps(nullptr);
    if (rocdecode_status != ROCDEC_INVALID_PARAMETER) {
        std::cerr << "Expected ROCDEC_INVALID_PARAMETER but got " << rocDecGetErrorName(rocdecode_status) << std::endl;
        return EXIT_FAILURE;
    }
    // Scenario 2: Pass a decode_caps structure with unsupported codec type
    RocdecDecodeCaps decode_caps = {};
    decode_caps.codec_type = static_cast<rocDecVideoCodec>(-1); // Invalid codec type
    rocdecode_status = rocDecGetDecoderCaps(&decode_caps);
    if (rocdecode_status != ROCDEC_SUCCESS || decode_caps.is_supported != 0) {
        std::cerr << "Expected ROCDEC_INVALID_PARAMETER but got " << rocDecGetErrorName(rocdecode_status) << std::endl;
        return EXIT_FAILURE;
    }

    return EXIT_SUCCESS;
}

int RocDecodeApiNegativeTests::TestInvalidDecodeFrame() {
    std::cout << "info: Executing negative test cases for the rocDecDecodeFrame API" << std::endl;
    // Scenario 1: Pass nullptr for pic_params
    rocDecStatus rocdecode_status = rocDecDecodeFrame(decoder_handle_, nullptr);
    if (rocdecode_status != ROCDEC_INVALID_PARAMETER) {
        std::cerr << "Expected ROCDEC_INVALID_PARAMETER but got " << rocDecGetErrorName(rocdecode_status) << std::endl;
        return EXIT_FAILURE;
    }

    // Scenario 2: Pass invalid curr_pic_idx
    RocdecPicParams pic_params = {};
    pic_params.curr_pic_idx = -1;
    rocdecode_status = rocDecDecodeFrame(decoder_handle_, &pic_params);
    if (rocdecode_status != ROCDEC_INVALID_PARAMETER) {
        std::cerr << "Expected ROCDEC_INVALID_PARAMETER but got " << rocDecGetErrorName(rocdecode_status) << std::endl;
        return EXIT_FAILURE;
    }

    // Scenario 3: Pass invalid reference frame index
    pic_params.curr_pic_idx = 0;
    pic_params.pic_params.hevc.ref_frames[0].pic_idx = -1;
    rocdecode_status = rocDecDecodeFrame(decoder_handle_, &pic_params);
    if (rocdecode_status != ROCDEC_INVALID_PARAMETER) {
        std::cerr << "Expected ROCDEC_INVALID_PARAMETER but got " << rocDecGetErrorName(rocdecode_status) << std::endl;
        return EXIT_FAILURE;
    }

    return EXIT_SUCCESS;
}

int RocDecodeApiNegativeTests::TestInvalidGetDecodeStatus() {
    std::cout << "info: Executing negative test cases for the rocDecGetDecodeStatus API" << std::endl;
    // Scenario 1: Test with invalid picture parameters
    rocDecStatus rocdecode_status = rocDecGetDecodeStatus(decoder_handle_, 0, nullptr);
    if (rocdecode_status != ROCDEC_INVALID_PARAMETER) {
        std::cerr << "Expected ROCDEC_INVALID_PARAMETER but got " << rocDecGetErrorName(rocdecode_status) << std::endl;
        return EXIT_FAILURE;
    }

    // Scenario 2: Pass with invalid parameter for pic_idx
    int pic_idx = 100;
    RocdecDecodeStatus decode_status;
    rocdecode_status = rocDecGetDecodeStatus(decoder_handle_, pic_idx, &decode_status);
    if (rocdecode_status != ROCDEC_INVALID_PARAMETER) {
        std::cerr << "Expected ROCDEC_INVALID_PARAMETER but got " << rocDecGetErrorName(rocdecode_status) << std::endl;
        return EXIT_FAILURE;
    }
    return EXIT_SUCCESS;
}

int RocDecodeApiNegativeTests::TestInvalidReconfigureDecoder() {
    std::cout << "info: Executing negative test cases for the rocDecReconfigureDecoder API" << std::endl;
    // Scenario 1: Pass nullptr for reconfig_params
    rocDecStatus rocdecode_status = rocDecReconfigureDecoder(decoder_handle_, nullptr);
    if (rocdecode_status != ROCDEC_INVALID_PARAMETER) {
        std::cerr << "Expected ROCDEC_INVALID_PARAMETER but got " << rocDecGetErrorName(rocdecode_status) << std::endl;
        return EXIT_FAILURE;
    }

    // Scenario 2: Pass an invalid decoder handle
    RocdecReconfigureDecoderInfo reconfig_params = {};
    rocdecode_status = rocDecReconfigureDecoder(nullptr, &reconfig_params);
    if (rocdecode_status != ROCDEC_INVALID_PARAMETER) {
        std::cerr << "Expected ROCDEC_INVALID_PARAMETER but got " << rocDecGetErrorName(rocdecode_status) << std::endl;
        return EXIT_FAILURE;
    }

    // Scenario 3: Pass uninitialized reconfig_params
    rocdecode_status = rocDecReconfigureDecoder(decoder_handle_, &reconfig_params);
    if (rocdecode_status != ROCDEC_INVALID_PARAMETER) {
        std::cerr << "Expected ROCDEC_INVALID_PARAMETER but got " << rocDecGetErrorName(rocdecode_status) << std::endl;
        return EXIT_FAILURE;
    }

    // Scenario 4: Pass invalid width and height in reconfig_params
    reconfig_params.width = 0;
    reconfig_params.height = 0;
    rocdecode_status = rocDecReconfigureDecoder(decoder_handle_, &reconfig_params);
    if (rocdecode_status != ROCDEC_INVALID_PARAMETER) {
        std::cerr << "Expected ROCDEC_NOT_SUPPORTED but got " << rocDecGetErrorName(rocdecode_status) << std::endl;
        return EXIT_FAILURE;
    }

    // Scenario 5: Pass unsupported bit_depth in reconfig_params
    reconfig_params.width = 1920;
    reconfig_params.height = 1080;
    reconfig_params.bit_depth_minus_8 = 4; // Unsupported bit depth
    rocdecode_status = rocDecReconfigureDecoder(decoder_handle_, &reconfig_params);
    if (rocdecode_status != ROCDEC_INVALID_PARAMETER) {
        std::cerr << "Expected ROCDEC_NOT_SUPPORTED but got " << rocDecGetErrorName(rocdecode_status) << std::endl;
        return EXIT_FAILURE;
    }

    // Scenario 6: Request scaling (target size differs from display_rect size), which is not supported
    reconfig_params.bit_depth_minus_8 = decoder_create_info_.bit_depth_minus_8;
    reconfig_params.num_decode_surfaces = decoder_create_info_.num_decode_surfaces;
    reconfig_params.display_rect = {0, 0, 1920, 1080};
    reconfig_params.target_width = 960;
    reconfig_params.target_height = 540;
    rocdecode_status = rocDecReconfigureDecoder(decoder_handle_, &reconfig_params);
    if (rocdecode_status != ROCDEC_NOT_SUPPORTED) {
        std::cerr << "Expected ROCDEC_NOT_SUPPORTED but got " << rocDecGetErrorName(rocdecode_status) << std::endl;
        return EXIT_FAILURE;
    }

    return EXIT_SUCCESS;
}

int RocDecodeApiNegativeTests::TestFailedReconfigureDecoder() {
    std::cout << "info: Executing test cases for using the decoder after a failed rocDecReconfigureDecoder" << std::endl;
    // 100000x100000 fails in vaCreateSurfaces; 9000x9000 gets its surfaces but fails in vaCreateContext
    const uint32_t unsupported_sizes[] = {100000, 9000};
    for (uint32_t size : unsupported_sizes) {
        // Scenario 1: Reconfigure to a resolution the hardware cannot decode
        RocdecReconfigureDecoderInfo reconfig_params = {};
        reconfig_params.width = size;
        reconfig_params.height = size;
        reconfig_params.target_width = reconfig_params.width;
        reconfig_params.target_height = reconfig_params.height;
        reconfig_params.num_decode_surfaces = decoder_create_info_.num_decode_surfaces;
        reconfig_params.bit_depth_minus_8 = decoder_create_info_.bit_depth_minus_8;
        rocDecStatus rocdecode_status = rocDecReconfigureDecoder(decoder_handle_, &reconfig_params);
        if (rocdecode_status != ROCDEC_RUNTIME_ERROR) {
            std::cerr << "Expected ROCDEC_RUNTIME_ERROR but got " << rocDecGetErrorName(rocdecode_status) << std::endl;
            return EXIT_FAILURE;
        }

        // Scenario 2: Decode, query and map on the decoder that failed to reconfigure; each call must return an error
        RocdecPicParams pic_params = {};
        rocdecode_status = rocDecDecodeFrame(decoder_handle_, &pic_params);
        if (rocdecode_status != ROCDEC_RUNTIME_ERROR) {
            std::cerr << "Expected ROCDEC_RUNTIME_ERROR but got " << rocDecGetErrorName(rocdecode_status) << std::endl;
            return EXIT_FAILURE;
        }
        RocdecDecodeStatus decode_status = {};
        rocdecode_status = rocDecGetDecodeStatus(decoder_handle_, 0, &decode_status);
        if (rocdecode_status != ROCDEC_RUNTIME_ERROR) {
            std::cerr << "Expected ROCDEC_RUNTIME_ERROR but got " << rocDecGetErrorName(rocdecode_status) << std::endl;
            return EXIT_FAILURE;
        }
        void *dev_mem_ptr[3] = {};
        uint32_t horizontal_pitch[3] = {};
        RocdecProcParams vid_postproc_params = {};
        rocdecode_status = rocDecGetVideoFrame(decoder_handle_, 0, dev_mem_ptr, horizontal_pitch, &vid_postproc_params);
        if (rocdecode_status != ROCDEC_RUNTIME_ERROR) {
            std::cerr << "Expected ROCDEC_RUNTIME_ERROR but got " << rocDecGetErrorName(rocdecode_status) << std::endl;
            return EXIT_FAILURE;
        }

        // Scenario 3: Reconfigure back to the original resolution; the decoder must recover
        reconfig_params.width = decoder_create_info_.width;
        reconfig_params.height = decoder_create_info_.height;
        reconfig_params.target_width = reconfig_params.width;
        reconfig_params.target_height = reconfig_params.height;
        rocdecode_status = rocDecReconfigureDecoder(decoder_handle_, &reconfig_params);
        if (rocdecode_status != ROCDEC_SUCCESS) {
            std::cerr << "Expected ROCDEC_SUCCESS but got " << rocDecGetErrorName(rocdecode_status) << std::endl;
            return EXIT_FAILURE;
        }
        rocdecode_status = rocDecGetDecodeStatus(decoder_handle_, 0, &decode_status);
        if (rocdecode_status != ROCDEC_SUCCESS) {
            std::cerr << "Expected ROCDEC_SUCCESS but got " << rocDecGetErrorName(rocdecode_status) << std::endl;
            return EXIT_FAILURE;
        }
    }
    return EXIT_SUCCESS;
}

int RocDecodeApiNegativeTests::TestinvalidGetVideoFrame() {
    std::cout << "info: Executing negative test cases for the rocDecGetVideoFrame API" << std::endl;
    // Scenario 1: Pass nullptr for dev_mem_ptr, horizontal_pitch, and vid_postproc_params
    rocDecStatus rocdecode_status = rocDecGetVideoFrame(decoder_handle_, 0, nullptr, nullptr, nullptr);
    if (rocdecode_status != ROCDEC_INVALID_PARAMETER) {
        std::cerr << "Expected ROCDEC_INVALID_PARAMETER but got " << rocDecGetErrorName(rocdecode_status) << std::endl;
        return EXIT_FAILURE;
    }

    // Scenario 2: Pass an invalid picture index
    void *dev_mem_ptr[3] = {};
    uint32_t horizontal_pitch[3] = {};
    RocdecProcParams vid_postproc_params = {};
    rocdecode_status = rocDecGetVideoFrame(decoder_handle_, -1, dev_mem_ptr, horizontal_pitch, &vid_postproc_params);
    if (rocdecode_status != ROCDEC_INVALID_PARAMETER) {
        std::cerr << "Expected ROCDEC_INVALID_PARAMETER but got " << rocDecGetErrorName(rocdecode_status) << std::endl;
        return EXIT_FAILURE;
    }
    return EXIT_SUCCESS;
}

int RocDecodeApiNegativeTests::TestinvalidGetErrorName(){
    std::cout << "info: Executing negative test cases for the rocDecGetErrorName API" << std::endl;
    // Scenario 1: Pass an invalid error code
    rocDecStatus invalid_status = static_cast<rocDecStatus>(-999); // Invalid error code
    const char *error_name = rocDecGetErrorName(invalid_status);
    if (error_name == nullptr) {
        std::cerr << "Expected a valid error but got nullptr" << std::endl;
        return EXIT_FAILURE;
    }

    // Scenario 2: Pass a valid error code and ensure it returns a non-null name
    for (int i = 0; i >= -8; i--) {
        rocDecStatus valid_status = static_cast<rocDecStatus>(i);;
        error_name = rocDecGetErrorName(valid_status);
        if (error_name == nullptr) {
            std::cerr << "Expected a valid error but got nullptr" << std::endl;
            return EXIT_FAILURE;
        }
    }

    // Scenario 3: Pass a boundary value (e.g., maximum enum value + 1)
    rocDecStatus boundary_status = static_cast<rocDecStatus>(ROCDEC_SUCCESS + 1);
    error_name = rocDecGetErrorName(boundary_status);
    if (error_name == nullptr) {
        std::cerr << "Expected a valid error but got nullptr" << std::endl;
        return EXIT_FAILURE;
    }

    return EXIT_SUCCESS;
}

int RocDecodeApiNegativeTests::TestinvalidCreateVideoParser() {
    std::cout << "info: Executing negative test cases for the rocDecCreateVideoParser API" << std::endl;

    // Scenario 1: Pass nullptr for parser_handle and parser parameter
    rocDecStatus rocdecode_status = rocDecCreateVideoParser(nullptr, nullptr);
    if (rocdecode_status != ROCDEC_INVALID_PARAMETER) {
        std::cerr << "Expected ROCDEC_INVALID_PARAMETER but got " << rocDecGetErrorName(rocdecode_status) << std::endl;
        return EXIT_FAILURE;
    }

    // Scenario 2: Pass a valid parser_handle but nullptr for parser parameter
    rocdecode_status = rocDecCreateVideoParser(&parser_handle_, nullptr);
    if (rocdecode_status != ROCDEC_INVALID_PARAMETER) {
        std::cerr << "Expected ROCDEC_INVALID_PARAMETER but got " << rocDecGetErrorName(rocdecode_status) << std::endl;
        return EXIT_FAILURE;
    }

    // Scenario 3: Pass invalid code_type
    RocdecParserParams params = {};
    params.codec_type = static_cast<rocDecVideoCodec>(999); // Invalid codec type
    rocdecode_status = rocDecCreateVideoParser(&parser_handle_, &params);
    if (rocdecode_status != ROCDEC_NOT_IMPLEMENTED) {
        std::cerr << "Expected ROCDEC_NOT_IMPLEMENTED but got " << rocDecGetErrorName(rocdecode_status) << std::endl;
        return EXIT_FAILURE;
    }

    // Scenario 4: Create a dummy parser_handle for testing other parser APIs
    params.codec_type = rocDecVideoCodec_HEVC; // Invalid codec type
    rocdecode_status = rocDecCreateVideoParser(&parser_handle_, &params);
    if (rocdecode_status != ROCDEC_SUCCESS) {
        std::cerr << "Expected ROCDEC_SUCCESS but got " << rocDecGetErrorName(rocdecode_status) << std::endl;
        return EXIT_FAILURE;
    }
    return EXIT_SUCCESS;
}

int RocDecodeApiNegativeTests::TestinvalidParseVideoData() {
    std::cout << "info: Executing negative test cases for the rocDecParseVideoData API" << std::endl;
    // Scenario 1: Pass nullptr for parser_handle and parser parameter
    rocDecStatus rocdecode_status = rocDecParseVideoData(nullptr, nullptr);
    if (rocdecode_status != ROCDEC_INVALID_PARAMETER) {
        std::cerr << "Expected ROCDEC_INVALID_PARAMETER but got " << rocDecGetErrorName(rocdecode_status) << std::endl;
        return EXIT_FAILURE;
    }
    // Scenario 2: Pass a parser_handle with a nullptr packet
    rocdecode_status = rocDecParseVideoData(parser_handle_, nullptr);
    if (rocdecode_status != ROCDEC_INVALID_PARAMETER) {
        std::cerr << "Expected ROCDEC_INVALID_PARAMETER but got " << rocDecGetErrorName(rocdecode_status) << std::endl;
        return EXIT_FAILURE;
    }

    // Scenario 3: Pass a packet initialized to 0
    RocdecSourceDataPacket packet = {};
    rocdecode_status = rocDecParseVideoData(parser_handle_, &packet);
    if (rocdecode_status != ROCDEC_INVALID_PARAMETER) {
        std::cerr << "Expected ROCDEC_INVALID_PARAMETER but got " << rocDecGetErrorName(rocdecode_status) << std::endl;
        return EXIT_FAILURE;
    }

    return EXIT_SUCCESS;
}

int RocDecodeApiNegativeTests::TestinvalidDestroyVideoParser() {
    std::cout << "info: Executing negative test cases for the rocDecDestroyVideoParser API" << std::endl;
    // Scenario 1: Pass nullptr for parser_handle
    rocDecStatus rocdecode_status = rocDecDestroyVideoParser(nullptr);
    if (rocdecode_status != ROCDEC_INVALID_PARAMETER) {
        std::cerr << "Expected ROCDEC_INVALID_PARAMETER but got " << rocDecGetErrorName(rocdecode_status) << std::endl;
        return EXIT_FAILURE;
    }
    return EXIT_SUCCESS;
}

int RocDecodeApiNegativeTests::TestinvalidCreateBitstreamReader() {
    std::cout << "info: Executing negative test cases for the rocDecCreateBitstreamReader API" << std::endl;

    // Scenario 1: Pass nullptr for bs_reader_handle and input_file_path
    rocDecStatus rocdecode_status = rocDecCreateBitstreamReader(nullptr, nullptr);
    if (rocdecode_status != ROCDEC_INVALID_PARAMETER) {
        std::cerr << "Expected ROCDEC_INVALID_PARAMETER but got " << rocDecGetErrorName(rocdecode_status) << std::endl;
        return EXIT_FAILURE;
    }

    // Scenario 2: Pass a valid bs_reader_handle but nullptr for input_file_path
    RocdecBitstreamReader bs_reader_handle;
    rocdecode_status = rocDecCreateBitstreamReader(&bs_reader_handle, nullptr);
    if (rocdecode_status != ROCDEC_INVALID_PARAMETER) {
        std::cerr << "Expected ROCDEC_INVALID_PARAMETER but got " << rocDecGetErrorName(rocdecode_status) << std::endl;
        return EXIT_FAILURE;
    }
    return EXIT_SUCCESS;
}

int RocDecodeApiNegativeTests::TestinvalidGetBitstreamCodecType() {
    std::cout << "info: Executing negative test cases for the rocDecGetBitstreamCodecType API" << std::endl;

    // Scenario 1: Pass nullptr for bs_reader_handle and codec_type
    rocDecStatus rocdecode_status = rocDecGetBitstreamCodecType(nullptr, nullptr);
    if (rocdecode_status != ROCDEC_INVALID_PARAMETER) {
        std::cerr << "Expected ROCDEC_INVALID_PARAMETER but got " << rocDecGetErrorName(rocdecode_status) << std::endl;
        return EXIT_FAILURE;
    }

    // Scenario 2: Pass a valid bs_reader_handle but nullptr for codec_type
    RocdecBitstreamReader bs_reader_handle;
    rocdecode_status = rocDecGetBitstreamCodecType(&bs_reader_handle, nullptr);
    if (rocdecode_status != ROCDEC_INVALID_PARAMETER) {
        std::cerr << "Expected ROCDEC_INVALID_PARAMETER but got " << rocDecGetErrorName(rocdecode_status) << std::endl;
        return EXIT_FAILURE;
    }

    return EXIT_SUCCESS;
}

int RocDecodeApiNegativeTests::TestinvalidGetBitstreamBitDepth() {
    std::cout << "info: Executing negative test cases for the rocDecGetBitstreamBitDepth API" << std::endl;
    // Scenario 1: Pass nullptr for bs_reader_handle and bit_depth
    rocDecStatus rocdecode_status = rocDecGetBitstreamBitDepth(nullptr, nullptr);
    if (rocdecode_status != ROCDEC_INVALID_PARAMETER) {
        std::cerr << "Expected ROCDEC_INVALID_PARAMETER but got " << rocDecGetErrorName(rocdecode_status) << std::endl;
        return EXIT_FAILURE;
    }

    // Scenario 2: Pass a valid bs_reader_handle but nullptr for bit_depth
    RocdecBitstreamReader bs_reader_handle;
    rocdecode_status = rocDecGetBitstreamBitDepth(&bs_reader_handle, nullptr);
    if (rocdecode_status != ROCDEC_INVALID_PARAMETER) {
        std::cerr << "Expected ROCDEC_INVALID_PARAMETER but got " << rocDecGetErrorName(rocdecode_status) << std::endl;
        return EXIT_FAILURE;
    }

    return EXIT_SUCCESS;
}

int RocDecodeApiNegativeTests::TestinvalidGetBitstreamPicData() {
    std::cout << "info: Executing negative test cases for the rocDecGetBitstreamPicData API" << std::endl;
    // Scenario 1: Pass nullptr for all parameters
    rocDecStatus rocdecode_status = rocDecGetBitstreamPicData(nullptr, nullptr, nullptr, nullptr);
    if (rocdecode_status != ROCDEC_INVALID_PARAMETER) {
        std::cerr << "Expected ROCDEC_INVALID_PARAMETER but got " << rocDecGetErrorName(rocdecode_status) << std::endl;
        return EXIT_FAILURE;
    }

    // Scenario 2: Pass a valid bs_reader_handle but nullptr for pic_data, pic_size, and pts
    RocdecBitstreamReader bs_reader_handle;
    rocdecode_status = rocDecGetBitstreamPicData(&bs_reader_handle, nullptr, nullptr, nullptr);
    if (rocdecode_status != ROCDEC_INVALID_PARAMETER) {
        std::cerr << "Expected ROCDEC_INVALID_PARAMETER but got " << rocDecGetErrorName(rocdecode_status) << std::endl;
        return EXIT_FAILURE;
    }

    return EXIT_SUCCESS;
}

int RocDecodeApiNegativeTests::TestinvalidDestroyBitstreamReader() {
    std::cout << "info: Executing negative test cases for the rocDecDestroyBitstreamReader API" << std::endl;
    // Scenario 1: Pass nullptr for bs_reader_handle
    rocDecStatus rocdecode_status = rocDecDestroyBitstreamReader(nullptr);
    if (rocdecode_status != ROCDEC_INVALID_PARAMETER) {
        std::cerr << "Expected ROCDEC_INVALID_PARAMETER but got " << rocDecGetErrorName(rocdecode_status) << std::endl;
        return EXIT_FAILURE;
    }
    return EXIT_SUCCESS;
}

namespace {

// Writes bits most significant first, for building AV1 sequence header payloads.
class BitWriter {
    public:
        void Put(int num_bits, uint64_t value) {
            for (int i = num_bits - 1; i >= 0; i--) {
                bits_.push_back((value >> i) & 1);
            }
        }
        void PutZeros(int num_bits) { bits_.insert(bits_.end(), num_bits, 0); }
        std::vector<uint8_t> Bytes() const {
            std::vector<uint8_t> bytes((bits_.size() + 7) / 8, 0);
            for (size_t i = 0; i < bits_.size(); i++) {
                bytes[i / 8] |= bits_[i] << (7 - i % 8);
            }
            return bytes;
        }
    private:
        std::vector<uint8_t> bits_;
};

enum UvlcForm { kUvlcComplete, kUvlc32LeadingZeros, kUvlcNoTerminator };

// AV1 sequence header OBU payload (profile 0, timing info with equal_picture_interval) whose
// num_ticks_per_picture_minus_1 uvlc() takes the given form.
std::vector<uint8_t> Av1SequenceHeader(UvlcForm uvlc) {
    BitWriter w;
    w.Put(3, 0);        // seq_profile
    w.Put(2, 0);        // still_picture, reduced_still_picture_header
    w.Put(1, 1);        // timing_info_present_flag
    w.Put(32, 1);       // num_units_in_display_tick
    w.Put(32, 30);      // time_scale
    w.Put(1, 1);        // equal_picture_interval
    if (uvlc == kUvlcNoTerminator) {
        w.PutZeros(40); // the payload ends inside the leading zeros
        return w.Bytes();
    }
    if (uvlc == kUvlc32LeadingZeros) {
        w.PutZeros(32);
        w.Put(1, 1);    // terminator; no value bits follow 32 leading zeros
    } else {
        w.PutZeros(2);
        w.Put(1, 1);
        w.Put(2, 1);    // value bits
    }
    w.Put(1, 0);        // decoder_model_info_present_flag
    w.Put(1, 0);        // initial_display_delay_present_flag
    w.Put(5, 0);        // operating_points_cnt_minus_1
    w.Put(12, 0);       // operating_point_idc[0]
    w.Put(5, 0);        // seq_level_idx[0]
    w.Put(4, 15);       // frame_width_bits_minus_1
    w.Put(4, 15);       // frame_height_bits_minus_1
    w.Put(16, 351);     // max_frame_width_minus_1
    w.Put(16, 287);     // max_frame_height_minus_1
    w.Put(1, 0);        // frame_id_numbers_present_flag
    w.Put(3, 0);        // use_128x128_superblock, enable_filter_intra, enable_intra_edge_filter
    w.Put(5, 0);        // enable_interintra_compound .. enable_order_hint
    w.Put(2, 3);        // seq_choose_screen_content_tools, seq_choose_integer_mv
    w.Put(3, 0);        // enable_superres, enable_cdef, enable_restoration
    w.Put(1, 1);        // high_bitdepth
    w.Put(3, 1);        // mono_chrome, color_description_present_flag, trailing one bit
    return w.Bytes();
}

std::vector<uint8_t> Obu(int obu_type, const std::vector<uint8_t> &payload) {
    std::vector<uint8_t> obu = {static_cast<uint8_t>((obu_type << 3) | 0x2)};  // obu_has_size_field
    size_t size = payload.size();
    do {
        obu.push_back((size & 0x7F) | (size > 0x7F ? 0x80 : 0));
        size >>= 7;
    } while (size);
    obu.insert(obu.end(), payload.begin(), payload.end());
    return obu;
}

std::vector<uint8_t> Ivf(const char *fourcc, uint32_t first_frame_size, const std::vector<uint8_t> &frame) {
    std::vector<uint8_t> ivf = {'D', 'K', 'I', 'F', 0, 0, 32, 0};
    ivf.insert(ivf.end(), fourcc, fourcc + 4);
    const uint8_t rest_of_file_header[] = {0x60, 0x01, 0x20, 0x01, 30, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0};
    ivf.insert(ivf.end(), std::begin(rest_of_file_header), std::end(rest_of_file_header));
    for (int i = 0; i < 4; i++) {
        ivf.push_back((first_frame_size >> (8 * i)) & 0xFF);
    }
    ivf.insert(ivf.end(), 8, 0);  // timestamp
    ivf.insert(ivf.end(), frame.begin(), frame.end());
    return ivf;
}

std::vector<uint8_t> Concat(std::initializer_list<std::vector<uint8_t>> parts) {
    std::vector<uint8_t> out;
    for (const auto &part : parts) {
        out.insert(out.end(), part.begin(), part.end());
    }
    return out;
}

}  // namespace

int RocDecodeApiNegativeTests::TestMalformedBitstreamFiles() {
    std::cout << "info: Executing malformed input file test cases for rocDecCreateBitstreamReader" << std::endl;
    enum { kObuSequenceHeader = 1, kObuTemporalDelimiter = 2, kObuFrameHeader = 3, kObuTileGroup = 4, kObuFrame = 6, kObuPadding = 15 };
    const std::vector<uint8_t> filler(16, 0xAA);
    // A temporal unit the AV1 probe recognizes.
    const std::vector<uint8_t> av1_temporal_unit = Concat({Obu(kObuTemporalDelimiter, {}), Obu(kObuSequenceHeader, Av1SequenceHeader(kUvlcComplete)), Obu(kObuFrame, filler)});
    // Padding OBUs each claiming about 16 MB: a probe not bounded by the bytes read walks off its buffer.
    std::vector<uint8_t> av1_long_skips;
    for (int i = 0; i < 14; i++) {
        av1_long_skips.insert(av1_long_skips.end(), {(kObuPadding << 3) | 0x2, 0xFF, 0xFF, 0xFF, 0x07});
    }
    // Without a temporal delimiter or frame OBU, the sequence header decides whether the AV1 probe score passes.
    auto seq_header_decides = [&](UvlcForm uvlc) {
        std::vector<uint8_t> frame = Concat({Obu(kObuSequenceHeader, Av1SequenceHeader(uvlc)), Obu(kObuFrameHeader, filler), Obu(kObuTileGroup, filler)});
        return Ivf("AV01", static_cast<uint32_t>(frame.size()), frame);
    };
    std::vector<uint8_t> short_ivf = Ivf("AV01", static_cast<uint32_t>(av1_temporal_unit.size()), av1_temporal_unit);
    short_ivf.resize(40);  // shorter than the IVF file and frame headers
    const std::vector<uint8_t> vp9_key_frame = {0x82, 0x49, 0x83, 0x42, 0x00, 0xAA, 0xAA, 0xAA};

    struct MalformedFile {
        const char *name;
        std::vector<uint8_t> bytes;
        rocDecVideoCodec expected_codec;
    };
    const MalformedFile files[] = {
        {"av1_ivf_frame_size_ffffffff", Ivf("AV01", 0xFFFFFFFF, av1_long_skips), rocDecVideoCodec_NumCodecs},
        {"av1_ivf_frame_size_80000000", Ivf("AV01", 0x80000000, av1_long_skips), rocDecVideoCodec_NumCodecs},
        {"av1_ivf_shorter_than_headers", short_ivf, rocDecVideoCodec_NumCodecs},
        {"av1_ivf_frame_size_ffffffff_valid_frame", Ivf("AV01", 0xFFFFFFFF, av1_temporal_unit), rocDecVideoCodec_AV1},
        {"vp9_ivf_frame_size_ffffffff", Ivf("VP90", 0xFFFFFFFF, vp9_key_frame), rocDecVideoCodec_VP9},
        {"av1_seq_header_uvlc_complete", seq_header_decides(kUvlcComplete), rocDecVideoCodec_AV1},
        {"av1_seq_header_uvlc_32_leading_zeros", seq_header_decides(kUvlc32LeadingZeros), rocDecVideoCodec_AV1},
        {"av1_seq_header_uvlc_truncated", seq_header_decides(kUvlcNoTerminator), rocDecVideoCodec_NumCodecs},
    };

    int result = EXIT_SUCCESS;
    for (const auto &file : files) {
        std::cout << "info: Probing " << file.name << std::endl;
        // Written to the working directory with C stdio. The MinGW-built test on the Windows CI failed to start with
        // std::filesystem (STATUS_ENTRYPOINT_NOT_FOUND), so C++ library file I/O is avoided.
        std::string path = std::string("rocdecode_negative_test_") + file.name + ".ivf";
        FILE *out = fopen(path.c_str(), "wb");
        bool written = out && fwrite(file.bytes.data(), 1, file.bytes.size(), out) == file.bytes.size();
        if (out && fclose(out) != 0) {
            written = false;
        }
        if (!written) {
            std::cerr << "Failed to write " << path << std::endl;
            return EXIT_FAILURE;
        }
        RocdecBitstreamReader bs_reader_handle = nullptr;
        rocDecVideoCodec codec = rocDecVideoCodec_NumCodecs;
        rocDecStatus rocdecode_status = rocDecCreateBitstreamReader(&bs_reader_handle, path.c_str());
        if (rocdecode_status == ROCDEC_SUCCESS) {
            rocdecode_status = rocDecGetBitstreamCodecType(bs_reader_handle, &codec);
            rocDecDestroyBitstreamReader(bs_reader_handle);
        }
        std::remove(path.c_str());
        if (rocdecode_status != ROCDEC_SUCCESS) {
            std::cerr << file.name << ": expected ROCDEC_SUCCESS but got " << rocDecGetErrorName(rocdecode_status) << std::endl;
            result = EXIT_FAILURE;
        } else if (codec != file.expected_codec) {
            std::cerr << file.name << ": expected codec " << file.expected_codec << " but got " << codec << std::endl;
            result = EXIT_FAILURE;
        }
    }
    return result;
}

int RocDecodeApiNegativeTests::RunTests() {
    if (TestInvalidCreateDecoder() || TestInvalidDestroyDecoder() || TestInvalidGetDecoderCaps() || TestInvalidDecodeFrame() ||
        TestInvalidGetDecodeStatus() || TestInvalidReconfigureDecoder() || TestFailedReconfigureDecoder() ||
        TestinvalidGetVideoFrame() || TestinvalidGetErrorName() ||
        TestinvalidCreateVideoParser() || TestinvalidParseVideoData() || TestinvalidDestroyVideoParser() ||
        TestinvalidCreateBitstreamReader() || TestinvalidGetBitstreamCodecType() || TestinvalidGetBitstreamBitDepth() ||
        TestinvalidGetBitstreamPicData() || TestinvalidDestroyBitstreamReader() || TestMalformedBitstreamFiles()) {
            std::cerr << "One or more negative tests failed." << std::endl;
            return EXIT_FAILURE;
        } else {
            return EXIT_SUCCESS;
        }
}