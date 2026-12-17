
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

#include <string>
#include <utility>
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

int RocDecodeApiNegativeTests::TestCreateDecoderSizeOutsideCaps() {
    std::cout << "info: Executing test cases for rocDecCreateDecoder with a coded size outside the range in the decoder caps" << std::endl;
    // Each configuration is checked against the min/max coded size that rocDecGetDecoderCaps reports for it
    const struct {
        rocDecVideoCodec codec_type;
        uint32_t bit_depth_minus_8;
    } configs[] = {{rocDecVideoCodec_AVC, 0}, {rocDecVideoCodec_HEVC, 2}};
    for (const auto &config : configs) {
        RocdecDecodeCaps decode_caps = {};
        decode_caps.codec_type = config.codec_type;
        decode_caps.chroma_format = rocDecVideoChromaFormat_420;
        decode_caps.bit_depth_minus_8 = config.bit_depth_minus_8;
        const std::string config_name = "codec_type " + std::to_string(config.codec_type) + " with bit_depth_minus_8 " + std::to_string(config.bit_depth_minus_8);
        rocDecStatus rocdecode_status = rocDecGetDecoderCaps(&decode_caps);
        if (rocdecode_status != ROCDEC_SUCCESS) {
            std::cerr << config_name << ": expected ROCDEC_SUCCESS from rocDecGetDecoderCaps but got " << rocDecGetErrorName(rocdecode_status) << std::endl;
            return EXIT_FAILURE;
        }
        if (!decode_caps.is_supported) {
            std::cout << "info: " << config_name << " is not supported, skipped" << std::endl;
            continue;
        }
        // Creates a decoder with the given coded size, destroys the handle it returns and returns the status of the create
        auto create_decoder = [&config](uint32_t width, uint32_t height) {
            RocDecoderCreateInfo create_info = {};
            create_info.codec_type = config.codec_type;
            create_info.chroma_format = rocDecVideoChromaFormat_420;
            create_info.bit_depth_minus_8 = config.bit_depth_minus_8;
            create_info.width = width;
            create_info.height = height;
            create_info.max_width = width;
            create_info.max_height = height;
            create_info.num_decode_surfaces = 1;
            create_info.num_output_surfaces = 1;
            create_info.output_format = rocDecVideoSurfaceFormat_Native;
            rocDecDecoderHandle handle = nullptr;
            rocDecStatus status = rocDecCreateDecoder(&handle, &create_info);
            if (handle != nullptr) {
                rocDecDestroyDecoder(handle);
            }
            return status;
        };
        struct CodedSize {
            uint32_t width;
            uint32_t height;
        };
        std::vector<CodedSize> unsupported_sizes, supported_sizes;
        // Scenario 1: A width or height below the minimum must return ROCDEC_NOT_SUPPORTED; the minimum itself must succeed
        if (decode_caps.min_width > 0 && decode_caps.min_height > 0) {
            unsupported_sizes.push_back({decode_caps.min_width / 2u, decode_caps.min_height});
            unsupported_sizes.push_back({decode_caps.min_width, decode_caps.min_height / 2u});
            supported_sizes.push_back({decode_caps.min_width, decode_caps.min_height});
        } else {
            std::cout << "info: " << config_name << " reports no minimum size, minimum checks skipped" << std::endl;
        }
        // Scenario 2: Same above the maximum, when the caps report one
        if (decode_caps.max_width > 0 && decode_caps.max_height > 0) {
            unsupported_sizes.push_back({decode_caps.max_width + 16, decode_caps.max_height});
            unsupported_sizes.push_back({decode_caps.max_width, decode_caps.max_height + 16});
            supported_sizes.push_back({decode_caps.max_width, decode_caps.max_height});
        } else {
            std::cout << "info: " << config_name << " reports no maximum size, maximum checks skipped" << std::endl;
        }
        for (const auto &size : unsupported_sizes) {
            rocdecode_status = create_decoder(size.width, size.height);
            if (rocdecode_status != ROCDEC_NOT_SUPPORTED) {
                std::cerr << config_name << ": expected ROCDEC_NOT_SUPPORTED for " << size.width << "x" << size.height << " but got "
                          << rocDecGetErrorName(rocdecode_status) << " (" << rocdecode_status << ")" << std::endl;
                return EXIT_FAILURE;
            }
        }
        for (const auto &size : supported_sizes) {
            rocdecode_status = create_decoder(size.width, size.height);
            if (rocdecode_status != ROCDEC_SUCCESS) {
                std::cerr << config_name << ": expected ROCDEC_SUCCESS for " << size.width << "x" << size.height << " but got "
                          << rocDecGetErrorName(rocdecode_status) << " (" << rocdecode_status << ")" << std::endl;
                return EXIT_FAILURE;
            }
        }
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

int RocDecodeApiNegativeTests::TestDecodeFrameKeepsPicParams() {
    std::cout << "info: Executing test cases for rocDecDecodeFrame leaving the caller's RocdecPicParams unchanged" << std::endl;
    // Each picture has valid picture indices followed by a reference index one past the decoder's surfaces. The call must
    // fail without changing RocdecPicParams or the AV1 anchor frame list it points to, including the indices checked
    // before the invalid one, so the caller can correct the index and submit the same parameters again. The picture
    // also has a bitstream and a slice that covers it, so the call still reaches the index checks if checks on those are
    // added before them.
    const uint32_t num_decode_surfaces = 4;
    const int invalid_idx = static_cast<int>(num_decode_surfaces);
    const uint32_t width = 1920, height = 1080;
    const rocDecVideoCodec codecs[] = {rocDecVideoCodec_HEVC, rocDecVideoCodec_AVC, rocDecVideoCodec_VP9, rocDecVideoCodec_AV1};
    int result = EXIT_SUCCESS;
    for (rocDecVideoCodec codec : codecs) {
        const std::string config_name = "codec_type " + std::to_string(codec) + " (8-bit 4:2:0, " + std::to_string(width) + "x" + std::to_string(height) + ")";
        RocdecDecodeCaps decode_caps = {};
        decode_caps.codec_type = codec;
        decode_caps.chroma_format = rocDecVideoChromaFormat_420;
        decode_caps.bit_depth_minus_8 = 0;
        rocDecStatus rocdecode_status = rocDecGetDecoderCaps(&decode_caps);
        if (rocdecode_status != ROCDEC_SUCCESS) {
            std::cerr << config_name << ": expected ROCDEC_SUCCESS from rocDecGetDecoderCaps but got " << rocDecGetErrorName(rocdecode_status) << " (" << rocdecode_status << ")" << std::endl;
            return EXIT_FAILURE;
        }
        if (!decode_caps.is_supported || width < decode_caps.min_width || height < decode_caps.min_height ||
            (decode_caps.max_width > 0 && width > decode_caps.max_width) || (decode_caps.max_height > 0 && height > decode_caps.max_height)) {
            std::cout << "info: " << config_name << " is not supported, skipped" << std::endl;
            continue;
        }
        RocDecoderCreateInfo create_info = {};
        create_info.codec_type = codec;
        create_info.chroma_format = rocDecVideoChromaFormat_420;
        create_info.output_format = rocDecVideoSurfaceFormat_NV12;
        create_info.width = create_info.max_width = create_info.target_width = width;
        create_info.height = create_info.max_height = create_info.target_height = height;
        create_info.num_decode_surfaces = num_decode_surfaces;
        create_info.num_output_surfaces = 1;
        rocDecDecoderHandle decoder = nullptr;
        rocdecode_status = rocDecCreateDecoder(&decoder, &create_info);
        if (rocdecode_status != ROCDEC_SUCCESS) {
            std::cerr << config_name << ": expected ROCDEC_SUCCESS from rocDecCreateDecoder but got " << rocDecGetErrorName(rocdecode_status) << " (" << rocdecode_status << ")" << std::endl;
            if (decoder != nullptr) {
                rocDecDestroyDecoder(decoder);
            }
            return EXIT_FAILURE;
        }

        uint8_t bitstream[16] = {};
        RocdecHevcSliceParams hevc_slice = {};
        RocdecAvcSliceParams avc_slice = {};
        RocdecVp9SliceParams vp9_slice = {};
        RocdecAv1SliceParams av1_slice = {};
        hevc_slice.slice_data_size = avc_slice.slice_data_size = vp9_slice.slice_data_size = av1_slice.slice_data_size = sizeof(bitstream);
        int anchor_frames[2] = {0, 2};
        RocdecPicParams pic_params = {};
        pic_params.pic_width = static_cast<int>(width);
        pic_params.pic_height = static_cast<int>(height);
        pic_params.curr_pic_idx = 1;
        pic_params.bitstream_data = bitstream;
        pic_params.bitstream_data_len = sizeof(bitstream);
        pic_params.num_slices = 1;
        switch (codec) {
            case rocDecVideoCodec_HEVC: {
                RocdecHevcPicParams &hevc = pic_params.pic_params.hevc;
                hevc.curr_pic.pic_idx = 1;
                for (auto &ref_frame : hevc.ref_frames) {
                    ref_frame.pic_idx = 0xFF;
                }
                hevc.ref_frames[0].pic_idx = 2;
                hevc.ref_frames[1].pic_idx = 3;
                hevc.ref_frames[2].pic_idx = invalid_idx;
                pic_params.slice_params.hevc = &hevc_slice;
                break;
            }
            case rocDecVideoCodec_AVC: {
                RocdecAvcPicParams &avc = pic_params.pic_params.avc;
                avc.curr_pic.pic_idx = 1;
                for (auto &ref_frame : avc.ref_frames) {
                    ref_frame.pic_idx = 0xFF;
                }
                avc.ref_frames[0].pic_idx = 2;
                avc.ref_frames[1].pic_idx = 3;
                avc.ref_frames[2].pic_idx = invalid_idx;
                pic_params.slice_params.avc = &avc_slice;
                break;
            }
            case rocDecVideoCodec_VP9: {
                RocdecVp9PicParams &vp9 = pic_params.pic_params.vp9;
                for (auto &ref_frame : vp9.reference_frames) {
                    ref_frame = 0xFF;
                }
                vp9.reference_frames[0] = 2;
                vp9.reference_frames[1] = 3;
                vp9.reference_frames[2] = invalid_idx;
                pic_params.slice_params.vp9 = &vp9_slice;
                break;
            }
            case rocDecVideoCodec_AV1: {
                RocdecAv1PicParams &av1 = pic_params.pic_params.av1;
                av1.current_frame = 1;
                av1.current_display_picture = 3;
                av1.anchor_frames_num = 2;
                av1.anchor_frames_list = anchor_frames;
                for (auto &ref_frame : av1.ref_frame_map) {
                    ref_frame = 0xFF;
                }
                av1.ref_frame_map[0] = 2;
                av1.ref_frame_map[1] = invalid_idx;
                pic_params.slice_params.av1 = &av1_slice;
                break;
            }
            default:
                break;
        }
        RocdecPicParams pic_params_before;
        memcpy(&pic_params_before, &pic_params, sizeof(pic_params));
        const int anchor_frames_before[2] = {anchor_frames[0], anchor_frames[1]};

        rocdecode_status = rocDecDecodeFrame(decoder, &pic_params);
        rocDecDestroyDecoder(decoder);
        // Each codec is checked, so a failure report lists every codec that fails
        if (rocdecode_status != ROCDEC_INVALID_PARAMETER) {
            std::cerr << config_name << ": expected ROCDEC_INVALID_PARAMETER for reference index " << invalid_idx << " but got " << rocDecGetErrorName(rocdecode_status) << " (" << rocdecode_status << ")" << std::endl;
            result = EXIT_FAILURE;
        } else if (memcmp(&pic_params_before, &pic_params, sizeof(pic_params)) != 0) {
            size_t offset = 0;
            while (reinterpret_cast<const uint8_t *>(&pic_params_before)[offset] == reinterpret_cast<const uint8_t *>(&pic_params)[offset]) {
                offset++;
            }
            std::cerr << config_name << ": rocDecDecodeFrame returned " << rocDecGetErrorName(rocdecode_status) << " (" << rocdecode_status << ") but changed the RocdecPicParams it was passed, first at byte offset " << offset << std::endl;
            result = EXIT_FAILURE;
        } else if (anchor_frames[0] != anchor_frames_before[0] || anchor_frames[1] != anchor_frames_before[1]) {
            std::cerr << config_name << ": rocDecDecodeFrame returned " << rocDecGetErrorName(rocdecode_status) << " (" << rocdecode_status << ") but changed anchor_frames_list from {"
                      << anchor_frames_before[0] << ", " << anchor_frames_before[1] << "} to {" << anchor_frames[0] << ", " << anchor_frames[1] << "}" << std::endl;
            result = EXIT_FAILURE;
        }
    }
    return result;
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

namespace {

// Display callbacks seen by TestParseVideoDataNotifyEos()
struct EndOfStreamDisplayCounts {
    bool in_end_of_stream_packet = false;  // set while a packet with ROCDEC_PKT_ENDOFSTREAM is parsed
    bool null_call_in_stream = false;      // set by a call with NULL, cleared by the test when it starts a stream
    int pictures = 0;                      // calls with a RocdecParserDispInfo
    int pictures_in_end_of_stream_packet = 0;
    int pictures_after_null = 0;           // calls with a RocdecParserDispInfo after a call with NULL in the same stream
    int null_calls = 0;                    // calls with a NULL RocdecParserDispInfo
    int null_calls_elsewhere = 0;          // calls with NULL outside a packet with ROCDEC_PKT_ENDOFSTREAM, for example
                                           // in a packet without it or in rocDecDestroyVideoParser
};

int ROCDECAPI EndOfStreamSequenceCallback(void *, RocdecVideoFormat *) { return 1; }
int ROCDECAPI EndOfStreamDecodeCallback(void *, RocdecPicParams *) { return 1; }
int ROCDECAPI EndOfStreamDisplayCallback(void *user_data, RocdecParserDispInfo *disp_info) {
    EndOfStreamDisplayCounts *counts = static_cast<EndOfStreamDisplayCounts *>(user_data);
    if (disp_info == nullptr) {
        counts->null_calls++;
        counts->null_call_in_stream = true;
        if (!counts->in_end_of_stream_packet) {
            counts->null_calls_elsewhere++;
        }
    } else {
        counts->pictures++;
        if (counts->in_end_of_stream_packet) {
            counts->pictures_in_end_of_stream_packet++;
        }
        if (counts->null_call_in_stream) {
            counts->pictures_after_null++;
        }
    }
    return 1;
}

// The decode callback only reports success, so these tests need no decoder and no GPU.
rocDecStatus CreateEndOfStreamTestParser(rocDecVideoCodec codec, bool display_callback, EndOfStreamDisplayCounts *counts,
                                         RocdecVideoParser *parser_handle) {
    RocdecParserParams params = {};
    params.codec_type = codec;
    params.max_num_decode_surfaces = 1;
    params.max_display_delay = 1;
    params.user_data = counts;
    params.pfn_sequence_callback = EndOfStreamSequenceCallback;
    params.pfn_decode_picture = EndOfStreamDecodeCallback;
    params.pfn_display_picture = display_callback ? EndOfStreamDisplayCallback : nullptr;
    return rocDecCreateVideoParser(parser_handle, &params);
}

rocDecStatus ParseEndOfStreamTestPacket(RocdecVideoParser parser_handle, EndOfStreamDisplayCounts *counts, const uint8_t *payload,
                                        uint32_t payload_size, uint32_t flags) {
    RocdecSourceDataPacket packet = {};
    packet.payload = payload;
    packet.payload_size = payload_size;
    packet.flags = flags;
    counts->in_end_of_stream_packet = (flags & ROCDEC_PKT_ENDOFSTREAM) != 0;
    rocDecStatus rocdecode_status = rocDecParseVideoData(parser_handle, &packet);
    counts->in_end_of_stream_packet = false;
    return rocdecode_status;
}

// 8 frames of 64x64 H.264 Main profile, decode order I P B B P B B P, one picture per entry of
// kNotifyEosAvcPictureSizes. These are the pictures that rocDecGetBitstreamPicData returns from the file that this
// command writes, which drops the first zero byte of the first start code:
//   ffmpeg -f lavfi -i testsrc=size=64x64:rate=25 -frames:v 8 -pix_fmt yuv420p -c:v libx264 -preset medium
//     -profile:v main -bf 2 -g 8 -x264-params scenecut=0:b-pyramid=0:keyint=8:min-keyint=8:ref=2:crf=45
//     -bsf:v filter_units=remove_types=6 -f h264 notify_eos.264
const uint8_t kNotifyEosAvcStream[] = {
    0x00, 0x00, 0x01, 0x67, 0x4d, 0x40, 0x0a, 0xe9, 0x88, 0x4d, 0x80, 0x88, 0x00, 0x00, 0x03, 0x00,
    0x08, 0x00, 0x00, 0x03, 0x01, 0x90, 0x78, 0x91, 0x29, 0xc0, 0x00, 0x00, 0x00, 0x01, 0x68, 0xea,
    0xe0, 0x4d, 0x2c, 0x80, 0x00, 0x00, 0x01, 0x65, 0x88, 0x84, 0x00, 0xcf, 0x1b, 0x57, 0xba, 0x3e,
    0x0b, 0x48, 0x08, 0xb1, 0xba, 0x75, 0xb0, 0xdf, 0xed, 0x23, 0x52, 0xd4, 0x6f, 0xff, 0xd1, 0x39,
    0xe9, 0x91, 0xdc, 0x3f, 0xd8, 0x3f, 0x61, 0xaf, 0x56, 0x21, 0xcb, 0x59, 0x91, 0x5f, 0x4f, 0x55,
    0x4a, 0x0c, 0xce, 0x37, 0x07, 0x24, 0x50, 0x1f, 0xf3, 0xc0, 0xcf, 0x29, 0xd7, 0xec, 0x5f, 0xeb,
    0xbc, 0xff, 0x93, 0x97, 0x41, 0xab, 0x84, 0x78, 0x47, 0x8a, 0xf9, 0xfb, 0xe4, 0x70, 0xc2, 0x4b,
    0x8b, 0x58, 0x21, 0xa5, 0x45, 0x8a, 0xec, 0xd2, 0x5c, 0x82, 0xa5, 0x38, 0x24, 0x16, 0xf7, 0x7d,
    0xf7, 0xe9, 0x3e, 0x6c, 0xd9, 0x68, 0xfb, 0x0e, 0xb0, 0xf0, 0x1c, 0x53, 0x6c, 0x5b, 0xc3, 0xd5,
    0x24, 0x4a, 0xfd, 0x63, 0xdf, 0xfa, 0xa2, 0x88, 0xe7, 0x43, 0xd9, 0x5d, 0xa0, 0xd4, 0xb2, 0x29,
    0xe1, 0x91, 0x44, 0xa6, 0x05, 0x17, 0x84, 0x10, 0xca, 0x49, 0xbd, 0x29, 0xba, 0xc6, 0xdb, 0x2f,
    0x98, 0xf3, 0x42, 0x23, 0xf9, 0x8d, 0x4d, 0x64, 0x9b, 0x5d, 0x03, 0xe7, 0x78, 0x19, 0x28, 0xf3,
    0x06, 0x14, 0xb4, 0x0c, 0x22, 0x91, 0xf0, 0x44, 0x90, 0xc6, 0x9d, 0xcd, 0xdb, 0xfa, 0xff, 0xcd,
    0xdd, 0x59, 0xc0, 0x45, 0x32, 0x6b, 0x39, 0x17, 0xde, 0xc6, 0xc0, 0x9f, 0x3e, 0x47, 0x35, 0xfd,
    0x79, 0xc2, 0xfd, 0x34, 0x7e, 0xe0, 0xd4, 0x63, 0x27, 0x33, 0x3a, 0xd0, 0x86, 0x0c, 0x4c, 0x2d,
    0x9c, 0x89, 0x3e, 0xd7, 0x48, 0xb2, 0xde, 0xa1, 0x1d, 0x5d, 0xa3, 0x85, 0x0a, 0x4a, 0x75, 0xd5,
    0xfc, 0xf8, 0x9f, 0x67, 0xbd, 0xde, 0xa5, 0x81, 0x00, 0x00, 0x00, 0x01, 0x41, 0x9a, 0x26, 0xd8,
    0x8c, 0xff, 0x89, 0xfa, 0xeb, 0xd7, 0x24, 0x25, 0x6f, 0x18, 0x00, 0x00, 0x00, 0x01, 0x01, 0x9e,
    0x42, 0xf2, 0x33, 0xff, 0xa9, 0x81, 0x00, 0x00, 0x00, 0x01, 0x01, 0x9e, 0x44, 0xf2, 0x33, 0xff,
    0xa9, 0x80, 0x00, 0x00, 0x00, 0x01, 0x41, 0x9a, 0x4c, 0xbf, 0x08, 0x64, 0xca, 0x61, 0x19, 0xff,
    0x8b, 0xfe, 0x3d, 0x64, 0xa6, 0xb5, 0x92, 0xe1, 0x00, 0x00, 0x00, 0x01, 0x01, 0x9e, 0x68, 0xf2,
    0x33, 0xff, 0xa9, 0x81, 0x00, 0x00, 0x00, 0x01, 0x01, 0x9e, 0x6a, 0xf2, 0x33, 0xff, 0xa9, 0x81,
    0x00, 0x00, 0x00, 0x01, 0x41, 0x9a, 0x6e, 0xbf, 0x08, 0x64, 0xca, 0x61, 0x19, 0xff, 0x8c, 0xd4,
    0x96, 0x09, 0xd6, 0x99, 0x41,
};
const uint32_t kNotifyEosAvcPictureSizes[] = {265, 18, 12, 12, 22, 12, 12, 20};

} // namespace

int RocDecodeApiNegativeTests::TestParseVideoDataNotifyEos() {
    std::cout << "info: Executing ROCDEC_PKT_NOTIFY_EOS test cases for the rocDecParseVideoData API" << std::endl;
    int result = EXIT_SUCCESS;

    // Each codec parser handles the end of stream packet itself, so the NULL call is checked for every codec. A new
    // parser needs no bitstream for this: the end of stream packet flushes an empty buffer, so the only display
    // callback expected is the NULL one that ROCDEC_PKT_NOTIFY_EOS asks for. The order and failure checks further
    // down use AVC only: RocParserHandle sends the NULL call the same way for every codec, once the codec parser has
    // handled the packet.
    const struct {
        rocDecVideoCodec codec;
        const char *name;
    } codecs[] = {{rocDecVideoCodec_AVC, "AVC"}, {rocDecVideoCodec_HEVC, "HEVC"}, {rocDecVideoCodec_AV1, "AV1"}, {rocDecVideoCodec_VP9, "VP9"}};
    const struct {
        uint32_t flags;
        bool display_callback;
        int expected_null_calls;
        const char *name;
    } empty_cases[] = {
        {ROCDEC_PKT_ENDOFSTREAM | ROCDEC_PKT_NOTIFY_EOS, true, 1, "ROCDEC_PKT_ENDOFSTREAM | ROCDEC_PKT_NOTIFY_EOS"},
        {ROCDEC_PKT_ENDOFSTREAM, true, 0, "ROCDEC_PKT_ENDOFSTREAM"},
        // There is nothing to count without a display callback, so this case only checks that the call returns
        // ROCDEC_SUCCESS without crashing.
        {ROCDEC_PKT_ENDOFSTREAM | ROCDEC_PKT_NOTIFY_EOS, false, 0, "ROCDEC_PKT_ENDOFSTREAM | ROCDEC_PKT_NOTIFY_EOS without a display callback"},
    };
    for (const auto &codec : codecs) {
        for (const auto &test_case : empty_cases) {
            EndOfStreamDisplayCounts counts;
            RocdecVideoParser parser_handle = nullptr;
            rocDecStatus rocdecode_status = CreateEndOfStreamTestParser(codec.codec, test_case.display_callback, &counts, &parser_handle);
            if (rocdecode_status != ROCDEC_SUCCESS) {
                std::cerr << codec.name << ", " << test_case.name << ": rocDecCreateVideoParser returned status " << rocdecode_status << std::endl;
                result = EXIT_FAILURE;
                continue;
            }
            rocdecode_status = ParseEndOfStreamTestPacket(parser_handle, &counts, nullptr, 0, test_case.flags);
            rocDecDestroyVideoParser(parser_handle);
            if (rocdecode_status != ROCDEC_SUCCESS || counts.null_calls != test_case.expected_null_calls || counts.pictures != 0) {
                std::cerr << codec.name << ", " << test_case.name << ": expected status " << ROCDEC_SUCCESS << " and "
                          << test_case.expected_null_calls << " display callback(s) with NULL, but got status " << rocdecode_status
                          << ", " << counts.null_calls << " with NULL and " << counts.pictures << " with a picture" << std::endl;
                result = EXIT_FAILURE;
            }
        }
    }

    // An end of stream packet that fails has not flushed the remaining pictures, so it gets no NULL call. The AVC
    // parser rejects a payload without a start code.
    {
        const uint8_t no_start_code[8] = {0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff};
        const char *name = "AVC, ROCDEC_PKT_ENDOFSTREAM | ROCDEC_PKT_NOTIFY_EOS with a payload that fails to parse";
        EndOfStreamDisplayCounts counts;
        RocdecVideoParser parser_handle = nullptr;
        rocDecStatus rocdecode_status = CreateEndOfStreamTestParser(rocDecVideoCodec_AVC, true, &counts, &parser_handle);
        if (rocdecode_status != ROCDEC_SUCCESS) {
            std::cerr << name << ": rocDecCreateVideoParser returned status " << rocdecode_status << std::endl;
            result = EXIT_FAILURE;
        } else {
            rocdecode_status = ParseEndOfStreamTestPacket(parser_handle, &counts, no_start_code, sizeof(no_start_code),
                                                          ROCDEC_PKT_ENDOFSTREAM | ROCDEC_PKT_NOTIFY_EOS);
            rocDecDestroyVideoParser(parser_handle);
            if (rocdecode_status == ROCDEC_SUCCESS || counts.null_calls != 0) {
                std::cerr << name << ": expected an error status and no display callback with NULL, but got status "
                          << rocdecode_status << " and " << counts.null_calls << " with NULL" << std::endl;
                result = EXIT_FAILURE;
            }
        }
    }

    // With pictures, check that the NULL call comes after all of them, that ROCDEC_PKT_NOTIFY_EOS without
    // ROCDEC_PKT_ENDOFSTREAM asks for nothing, and that a parser that goes on to another stream sends the NULL call at
    // the end of each one. The display delay of 1 leaves at least the last picture of a stream for its end of stream
    // packet to output, so a NULL call sent before it would be seen.
    const struct {
        uint32_t picture_flags;       // flags of every packet with a picture
        uint32_t last_picture_flags;  // added to the flags of the packet with the last picture
        uint32_t end_flags;           // flags of an empty packet sent after the pictures, 0 to send none
        int streams;                  // times the pictures and the empty packet are sent to the same parser
        int expected_null_calls;      // per stream
        const char *name;
    } stream_cases[] = {
        {0, 0, ROCDEC_PKT_ENDOFSTREAM, 1, 0, "pictures, then ROCDEC_PKT_ENDOFSTREAM"},
        // Other flags don't matter, such as the ROCDEC_PKT_TIMESTAMP that RocVideoDecoder adds to every packet.
        {0, 0, ROCDEC_PKT_TIMESTAMP | ROCDEC_PKT_ENDOFSTREAM | ROCDEC_PKT_NOTIFY_EOS, 1, 1,
         "pictures, then ROCDEC_PKT_TIMESTAMP | ROCDEC_PKT_ENDOFSTREAM | ROCDEC_PKT_NOTIFY_EOS"},
        {ROCDEC_PKT_NOTIFY_EOS, 0, ROCDEC_PKT_ENDOFSTREAM, 1, 0, "pictures with ROCDEC_PKT_NOTIFY_EOS, then ROCDEC_PKT_ENDOFSTREAM"},
        {0, ROCDEC_PKT_ENDOFSTREAM | ROCDEC_PKT_NOTIFY_EOS, 0, 1, 1, "pictures, the last one with ROCDEC_PKT_ENDOFSTREAM | ROCDEC_PKT_NOTIFY_EOS"},
        {0, 0, ROCDEC_PKT_ENDOFSTREAM | ROCDEC_PKT_NOTIFY_EOS, 2, 1, "two streams, each with pictures, then ROCDEC_PKT_ENDOFSTREAM | ROCDEC_PKT_NOTIFY_EOS"},
    };
    const int num_pictures = static_cast<int>(sizeof(kNotifyEosAvcPictureSizes) / sizeof(kNotifyEosAvcPictureSizes[0]));
    for (const auto &test_case : stream_cases) {
        EndOfStreamDisplayCounts counts;
        RocdecVideoParser parser_handle = nullptr;
        rocDecStatus rocdecode_status = CreateEndOfStreamTestParser(rocDecVideoCodec_AVC, true, &counts, &parser_handle);
        if (rocdecode_status != ROCDEC_SUCCESS) {
            std::cerr << "AVC, " << test_case.name << ": rocDecCreateVideoParser returned status " << rocdecode_status << std::endl;
            result = EXIT_FAILURE;
            continue;
        }
        for (int stream = 0; stream < test_case.streams && rocdecode_status == ROCDEC_SUCCESS; stream++) {
            counts.null_call_in_stream = false;
            const uint8_t *picture = kNotifyEosAvcStream;
            for (int i = 0; i < num_pictures && rocdecode_status == ROCDEC_SUCCESS; i++) {
                uint32_t flags = test_case.picture_flags | (i == num_pictures - 1 ? test_case.last_picture_flags : 0);
                rocdecode_status = ParseEndOfStreamTestPacket(parser_handle, &counts, picture, kNotifyEosAvcPictureSizes[i], flags);
                picture += kNotifyEosAvcPictureSizes[i];
            }
            if (rocdecode_status == ROCDEC_SUCCESS && test_case.end_flags != 0) {
                rocdecode_status = ParseEndOfStreamTestPacket(parser_handle, &counts, nullptr, 0, test_case.end_flags);
            }
        }
        rocDecDestroyVideoParser(parser_handle);
        const int expected_pictures = num_pictures * test_case.streams;
        const int expected_null_calls = test_case.expected_null_calls * test_case.streams;
        if (rocdecode_status != ROCDEC_SUCCESS || counts.pictures != expected_pictures || counts.pictures_in_end_of_stream_packet < test_case.streams ||
            counts.null_calls != expected_null_calls || counts.null_calls_elsewhere != 0 || counts.pictures_after_null != 0) {
            std::cerr << "AVC, " << test_case.name << ": expected status " << ROCDEC_SUCCESS << ", " << expected_pictures
                      << " pictures, at least one per stream from its end of stream packet, then " << expected_null_calls
                      << " display callback(s) with NULL, but got status " << rocdecode_status << ", " << counts.pictures << " pictures ("
                      << counts.pictures_in_end_of_stream_packet << " from end of stream packets, " << counts.pictures_after_null
                      << " after a NULL call in the same stream) and " << counts.null_calls << " with NULL (" << counts.null_calls_elsewhere
                      << " outside end of stream packets)" << std::endl;
            result = EXIT_FAILURE;
        }
    }
    return result;
}

namespace {

// Writes syntax elements most significant bit first, as the VP9 and AV1 headers code them.
class HeaderBitWriter {
public:
    void Put(uint32_t value, int num_bits) {
        for (int i = num_bits - 1; i >= 0; i--) {
            if (bit_ == 0) {
                data_.push_back(0);
            }
            if ((value >> i) & 1) {
                data_.back() |= 0x80 >> bit_;
            }
            bit_ = (bit_ + 1) % 8;
        }
    }
    // The bytes written so far, the last one padded with zero bits
    const std::vector<uint8_t> &Bytes() const { return data_; }

private:
    std::vector<uint8_t> data_;
    int bit_ = 0;
};

// A VP9 key frame, or intra only frame, of size x size pixels (VP9 bitstream specification 6.2). The uncompressed header
// is followed by zero bytes for the compressed header and the tile data, which the parser hands to the decoder without
// reading them. Profile 0 is written as 8 bit 4:2:0, profile 1 as 8 bit with the given subsampling (4:4:4 by default),
// and profile 2 as 10 bit 4:2:0.
std::vector<uint8_t> Vp9FormatChangeFrame(uint32_t profile, bool intra_only, uint32_t size = 64, uint32_t subsampling_x = 0,
                                          uint32_t subsampling_y = 0) {
    HeaderBitWriter bits;
    bits.Put(2, 2);             // frame_marker
    bits.Put(profile & 1, 1);   // profile_low_bit
    bits.Put(profile >> 1, 1);  // profile_high_bit
    bits.Put(0, 1);             // show_existing_frame
    bits.Put(intra_only, 1);    // frame_type: KEY_FRAME, or NON_KEY_FRAME for an intra only frame
    bits.Put(!intra_only, 1);   // show_frame: intra_only is coded only in a frame that is not shown
    bits.Put(0, 1);             // error_resilient_mode
    if (intra_only) {
        bits.Put(1, 1);         // intra_only
        bits.Put(0, 2);         // reset_frame_context
    }
    bits.Put(0x498342, 24);     // frame_sync_code
    // color_config(), which an intra only frame of profile 0 doesn't code: it is 8 bit 4:2:0
    if (!intra_only || profile > 0) {
        if (profile >= 2) {
            bits.Put(0, 1);     // ten_or_twelve_bit: 10 bit
        }
        bits.Put(2, 3);         // color_space: CS_BT_709
        bits.Put(0, 1);         // color_range
        if (profile == 1) {
            bits.Put(subsampling_x, 1);
            bits.Put(subsampling_y, 1);
            bits.Put(0, 1);     // reserved_zero
        }
    }
    if (intra_only) {
        bits.Put(0xFF, 8);      // refresh_frame_flags
    }
    bits.Put(size - 1, 16);     // frame_width_minus_1
    bits.Put(size - 1, 16);     // frame_height_minus_1
    bits.Put(0, 1);             // render_and_frame_size_different
    bits.Put(1, 1);             // refresh_frame_context
    bits.Put(0, 1);             // frame_parallel_decoding_mode
    bits.Put(0, 2);             // frame_context_idx
    bits.Put(0, 6);             // loop_filter_level
    bits.Put(0, 3);             // loop_filter_sharpness
    bits.Put(0, 1);             // loop_filter_delta_enabled
    bits.Put(1, 8);             // base_q_idx
    bits.Put(0, 3);             // delta_coded of delta_q_y_dc, delta_q_uv_dc and delta_q_uv_ac
    bits.Put(0, 1);             // segmentation_enabled
    bits.Put(0, 1);             // tile_rows_log2; a frame up to 448 pixels wide codes no increment_tile_cols_log2
    bits.Put(1, 16);            // header_size_in_bytes
    std::vector<uint8_t> frame = bits.Bytes();
    frame.insert(frame.end(), 8, 0);
    return frame;
}

// Appends an OBU with obu_has_size_field set and a payload shorter than 128 bytes.
void AppendFormatChangeObu(std::vector<uint8_t> &temporal_unit, uint32_t obu_type, const std::vector<uint8_t> &payload) {
    temporal_unit.push_back(static_cast<uint8_t>((obu_type << 3) | 2));
    temporal_unit.push_back(static_cast<uint8_t>(payload.size()));
    temporal_unit.insert(temporal_unit.end(), payload.begin(), payload.end());
}

// A temporal unit with a temporal delimiter, a reduced still picture sequence header and a 64x64 key frame (AV1
// bitstream specification 5), 4:2:0 or monochrome, of 8 or 10 bit. The frame header is followed by zero bytes for the
// data of its one tile, which the parser hands to the decoder without reading it. seq_profile 1 makes it 4:4:4 instead.
// A nonzero render_height gives the frame a render size of 64 x render_height, and bad_film_grain ends its header with
// film grain parameters that have more luma points (15) than allowed (14), which the parser rejects after it has read the
// rest of the header.
std::vector<uint8_t> Av1FormatChangeFrame(bool ten_bit, bool mono_chrome, uint32_t render_height = 0, bool bad_film_grain = false,
                                          uint32_t seq_profile = 0) {
    HeaderBitWriter seq;
    seq.Put(seq_profile, 3);    // seq_profile
    seq.Put(1, 1);              // still_picture
    seq.Put(1, 1);              // reduced_still_picture_header
    seq.Put(0, 5);              // seq_level_idx[0]
    seq.Put(5, 4);              // frame_width_bits_minus_1
    seq.Put(5, 4);              // frame_height_bits_minus_1
    seq.Put(63, 6);             // max_frame_width_minus_1
    seq.Put(63, 6);             // max_frame_height_minus_1
    seq.Put(0, 3);              // use_128x128_superblock, enable_filter_intra, enable_intra_edge_filter
    seq.Put(0, 3);              // enable_superres, enable_cdef, enable_restoration
    seq.Put(ten_bit, 1);        // high_bitdepth
    if (seq_profile != 1) {
        seq.Put(mono_chrome, 1);  // mono_chrome, which seq_profile 1 doesn't code: it is 4:4:4
    }
    seq.Put(0, 1);              // color_description_present_flag
    seq.Put(0, 1);              // color_range
    if (!mono_chrome) {
        if (seq_profile == 0) {
            seq.Put(0, 2);      // chroma_sample_position, coded only for 4:2:0
        }
        seq.Put(0, 1);          // separate_uv_delta_q
    }
    seq.Put(bad_film_grain, 1); // film_grain_params_present
    seq.Put(1, 1);              // trailing_one_bit

    HeaderBitWriter frame;
    frame.Put(0, 1);            // disable_cdf_update
    frame.Put(0, 1);            // allow_screen_content_tools
    frame.Put(render_height != 0, 1);      // render_and_frame_size_different
    if (render_height != 0) {
        frame.Put(63, 16);                 // render_width_minus_1
        frame.Put(render_height - 1, 16);  // render_height_minus_1
    }
    frame.Put(1, 1);            // uniform_tile_spacing_flag
    frame.Put(1, 8);            // base_q_idx
    frame.Put(0, mono_chrome ? 1 : 3);  // delta_coded of DeltaQYDc, and of DeltaQUDc and DeltaQUAc unless monochrome
    frame.Put(0, 1);            // using_qmatrix
    frame.Put(0, 1);            // segmentation_enabled
    frame.Put(0, 1);            // delta_q_present
    frame.Put(0, 6);            // loop_filter_level[0]
    frame.Put(0, 6);            // loop_filter_level[1]
    frame.Put(0, 3);            // loop_filter_sharpness
    frame.Put(0, 1);            // loop_filter_delta_enabled
    frame.Put(0, 1);            // tx_mode_select
    frame.Put(0, 1);            // reduced_tx_set
    if (bad_film_grain) {
        frame.Put(1, 1);        // apply_grain
        frame.Put(0, 16);       // grain_seed
        frame.Put(15, 4);       // num_y_points, at most 14
    }
    std::vector<uint8_t> frame_obu = frame.Bytes();
    frame_obu.insert(frame_obu.end(), 8, 0);

    std::vector<uint8_t> temporal_unit;
    AppendFormatChangeObu(temporal_unit, 2, {});           // OBU_TEMPORAL_DELIMITER
    AppendFormatChangeObu(temporal_unit, 1, seq.Bytes());  // OBU_SEQUENCE_HEADER
    AppendFormatChangeObu(temporal_unit, 6, frame_obu);    // OBU_FRAME
    return temporal_unit;
}

typedef std::pair<uint32_t, int> PictureFormat;  // bit depth and rocDecVideoChromaFormat

// Sequence and decode callbacks seen by TestParseVideoDataFormatChange()
struct FormatChangeCallbacks {
    rocDecVideoCodec codec = rocDecVideoCodec_VP9;
    uint32_t rejected_bit_depth = 0;       // the sequence callback rejects this bit depth, as an app without such a decoder does,
    int rejections_left = 0;               // this many times
    std::vector<PictureFormat> sequences;  // format of each sequence callback, accepted or not
    int keep_surfaces = 0;                 // sequence callbacks with ROCDEC_RECONFIG_KEEP_SURFACES
    int cropped = 0;                       // sequence callbacks with a display area other than the coded frame
    PictureFormat decoder_format = {0, -1};  // format of the last sequence that the sequence callback accepted
    int pictures = 0;                      // decode callbacks
    int pictures_of_another_format = 0;    // decode callbacks with a format other than decoder_format
};

int ROCDECAPI FormatChangeSequenceCallback(void *user_data, RocdecVideoFormat *video_format) {
    FormatChangeCallbacks *callbacks = static_cast<FormatChangeCallbacks *>(user_data);
    const PictureFormat format(video_format->bit_depth_luma_minus8 + 8, video_format->chroma_format);
    callbacks->sequences.push_back(format);
    if (video_format->reconfig_options == ROCDEC_RECONFIG_KEEP_SURFACES) {
        callbacks->keep_surfaces++;
    }
    const auto &area = video_format->display_area;
    if (area.left != 0 || area.top != 0 || area.right != static_cast<int>(video_format->coded_width) ||
        area.bottom != static_cast<int>(video_format->coded_height)) {
        callbacks->cropped++;
    }
    // An app that rejects the sequence keeps its decoder of the format before.
    if (format.first == callbacks->rejected_bit_depth && callbacks->rejections_left > 0) {
        callbacks->rejections_left--;
        return 0;
    }
    callbacks->decoder_format = format;
    return 1;
}

int ROCDECAPI FormatChangeDecodeCallback(void *user_data, RocdecPicParams *pic_params) {
    FormatChangeCallbacks *callbacks = static_cast<FormatChangeCallbacks *>(user_data);
    uint32_t bit_depth, mono_chrome = 0, subsampling_x, subsampling_y;
    if (callbacks->codec == rocDecVideoCodec_VP9) {
        const RocdecVp9PicParams &vp9 = pic_params->pic_params.vp9;
        bit_depth = vp9.bit_depth;
        subsampling_x = vp9.pic_fields.bits.subsampling_x;
        subsampling_y = vp9.pic_fields.bits.subsampling_y;
    } else {
        const RocdecAv1PicParams &av1 = pic_params->pic_params.av1;
        bit_depth = 8 + 2 * av1.bit_depth_idx;
        mono_chrome = av1.seq_info_fields.fields.mono_chrome;
        subsampling_x = av1.seq_info_fields.fields.subsampling_x;
        subsampling_y = av1.seq_info_fields.fields.subsampling_y;
    }
    int chroma_format = mono_chrome ? rocDecVideoChromaFormat_Monochrome
                        : subsampling_x && subsampling_y ? rocDecVideoChromaFormat_420
                        : subsampling_x ? rocDecVideoChromaFormat_422 : rocDecVideoChromaFormat_444;
    callbacks->pictures++;
    if (callbacks->decoder_format != PictureFormat(bit_depth, chroma_format)) {
        callbacks->pictures_of_another_format++;
    }
    return 1;
}

int ROCDECAPI FormatChangeDisplayCallback(void *, RocdecParserDispInfo *) { return 1; }

// For example "8 bit 4:2:0, 10 bit 4:2:0", for the failure messages
std::string PictureFormatNames(const std::vector<PictureFormat> &formats) {
    const char *chroma_names[] = {"4:0:0", "4:2:0", "4:2:2", "4:4:4"};
    std::string names;
    for (const PictureFormat &format : formats) {
        names += (names.empty() ? "" : ", ") + std::to_string(format.first) + " bit " +
                 (format.second >= 0 && format.second <= 3 ? chroma_names[format.second] : "chroma format " + std::to_string(format.second));
    }
    return names.empty() ? "none" : names;
}

} // namespace

int RocDecodeApiNegativeTests::TestParseVideoDataFormatChange() {
    std::cout << "info: Executing bit depth and chroma format change test cases for the rocDecParseVideoData API" << std::endl;
    int result = EXIT_SUCCESS;

    // A decoder is created for one bit depth and chroma format, so the parser has to call the sequence callback before
    // the first picture of another one, also when the frame size stays the same, with new surfaces, and hand the decode
    // callback only pictures in the format of the last sequence that the callback accepted. The decode callback only
    // reports success, so these tests need no decoder and no GPU.
    const PictureFormat k8Bit420 = {8, rocDecVideoChromaFormat_420};
    const PictureFormat k10Bit420 = {10, rocDecVideoChromaFormat_420};
    const PictureFormat k8Bit422 = {8, rocDecVideoChromaFormat_422};
    const PictureFormat k8Bit444 = {8, rocDecVideoChromaFormat_444};
    const PictureFormat k8BitMonochrome = {8, rocDecVideoChromaFormat_Monochrome};
    const struct {
        const char *name;
        rocDecVideoCodec codec;
        std::vector<std::vector<uint8_t>> frames;
        std::vector<PictureFormat> expected_sequences;
        int expected_pictures;
        const char *expected_results = nullptr;  // S for each frame that rocDecParseVideoData has to accept, E for each one it
                                                 // has to reject; nullptr for all S
        uint32_t rejected_bit_depth = 0;         // the sequence callback rejects this bit depth
        int rejections = 0;                      // that many times
        int expected_keep_surfaces = 0;          // sequence callbacks with ROCDEC_RECONFIG_KEEP_SURFACES
    } test_cases[] = {
        {"VP9 key frames of 8, 10 and 8 bit", rocDecVideoCodec_VP9,
         {Vp9FormatChangeFrame(0, false), Vp9FormatChangeFrame(2, false), Vp9FormatChangeFrame(0, false)}, {k8Bit420, k10Bit420, k8Bit420}, 3},
        {"VP9 4:4:4 key frame after a 4:2:0 key frame", rocDecVideoCodec_VP9,
         {Vp9FormatChangeFrame(0, false), Vp9FormatChangeFrame(1, false)}, {k8Bit420, k8Bit444}, 2},
        {"VP9 4:2:2 key frame after a 4:2:0 key frame", rocDecVideoCodec_VP9,
         {Vp9FormatChangeFrame(0, false), Vp9FormatChangeFrame(1, false, 64, 1, 0)}, {k8Bit420, k8Bit422}, 2},
        {"VP9 10 bit intra only frame after an 8 bit key frame", rocDecVideoCodec_VP9,
         {Vp9FormatChangeFrame(0, false), Vp9FormatChangeFrame(2, true)}, {k8Bit420, k10Bit420}, 2},
        // A smaller intra only frame of the same format would keep the surfaces, but surfaces of another format can't be
        // kept. As they are replaced, an intra only frame that changes the format can also be larger.
        {"VP9 10 bit intra only frame smaller than the 8 bit key frame before it", rocDecVideoCodec_VP9,
         {Vp9FormatChangeFrame(0, false, 128), Vp9FormatChangeFrame(2, true, 64)}, {k8Bit420, k10Bit420}, 2},
        {"VP9 10 bit intra only frame larger than the 8 bit key frame before it", rocDecVideoCodec_VP9,
         {Vp9FormatChangeFrame(0, false, 64), Vp9FormatChangeFrame(2, true, 128)}, {k8Bit420, k10Bit420}, 2},
        // Without a sequence before it, the reference slots that an intra only frame doesn't refresh hold no picture, so a
        // stream that starts with one is skipped, as before.
        {"VP9 stream that starts with an intra only frame", rocDecVideoCodec_VP9, {Vp9FormatChangeFrame(2, true)}, {}, 0},
        // A smaller 8 bit intra only frame keeps the surfaces, but a 10 bit key frame of that size gets new ones.
        {"VP9 10 bit key frame of the size of an 8 bit intra only frame that kept the surfaces", rocDecVideoCodec_VP9,
         {Vp9FormatChangeFrame(0, false, 128), Vp9FormatChangeFrame(0, true, 64), Vp9FormatChangeFrame(2, false, 64)},
         {k8Bit420, k8Bit420, k10Bit420}, 3, nullptr, 0, 0, 1},
        // Key frames that keep the format and the size don't start a new sequence.
        {"VP9 key frames of the same format", rocDecVideoCodec_VP9,
         {Vp9FormatChangeFrame(2, false), Vp9FormatChangeFrame(2, false)}, {k10Bit420}, 2},
        // A format that the sequence callback rejects, or that the parser can't report, such as 4:4:0, makes
        // rocDecParseVideoData return an error for every frame in that format, also for the frames after the first one,
        // which keep it, so the decoder never gets a picture in a format it wasn't created for. The last key frame is
        // larger, so that the sequence callback is called for it whether or not the parser retries the rejected
        // sequence until a frame of the accepted format.
        {"VP9 10 bit key frames that the sequence callback rejects", rocDecVideoCodec_VP9,
         {Vp9FormatChangeFrame(0, false), Vp9FormatChangeFrame(2, false), Vp9FormatChangeFrame(2, false), Vp9FormatChangeFrame(0, false, 128)},
         {k8Bit420, k10Bit420, k10Bit420, k8Bit420}, 2, "SEES", 10, 2},
        {"VP9 4:4:0 key frames", rocDecVideoCodec_VP9,
         {Vp9FormatChangeFrame(0, false), Vp9FormatChangeFrame(1, false, 64, 0, 1), Vp9FormatChangeFrame(1, false, 64, 0, 1),
          Vp9FormatChangeFrame(0, false, 128)},
         {k8Bit420, k8Bit420}, 2, "SEES"},
        // After the sequence callback rejects a 10 bit key frame and then accepts a smaller 10 bit intra only frame, the
        // surfaces are replaced, as the decoder is still the 8 bit one.
        {"VP9 10 bit intra only frame after the 10 bit key frame before it was rejected", rocDecVideoCodec_VP9,
         {Vp9FormatChangeFrame(0, false, 128), Vp9FormatChangeFrame(2, false, 128), Vp9FormatChangeFrame(2, true, 64)},
         {k8Bit420, k10Bit420, k10Bit420}, 2, "SES", 10, 1},
        {"AV1 key frames of 8, 10 and 8 bit", rocDecVideoCodec_AV1,
         {Av1FormatChangeFrame(false, false), Av1FormatChangeFrame(true, false), Av1FormatChangeFrame(false, false)},
         {k8Bit420, k10Bit420, k8Bit420}, 3},
        {"AV1 monochrome key frame after a 4:2:0 key frame", rocDecVideoCodec_AV1,
         {Av1FormatChangeFrame(false, false), Av1FormatChangeFrame(false, true)}, {k8Bit420, k8BitMonochrome}, 2},
        {"AV1 4:4:4 key frame after a 4:2:0 key frame", rocDecVideoCodec_AV1,
         {Av1FormatChangeFrame(false, false), Av1FormatChangeFrame(false, false, 0, false, 1)}, {k8Bit420, k8Bit444}, 2},
        {"AV1 key frames of the same format", rocDecVideoCodec_AV1,
         {Av1FormatChangeFrame(true, false), Av1FormatChangeFrame(true, false)}, {k10Bit420}, 2},
        // Only a frame header that the parser accepts starts a new sequence for a format change: the sequence callback
        // takes the display area from the frame header, and a rejected one would give its render size to the frames that
        // follow.
        {"AV1 10 bit key frame after a rejected 10 bit key frame of another render size", rocDecVideoCodec_AV1,
         {Av1FormatChangeFrame(false, false), Av1FormatChangeFrame(true, false, 32, true), Av1FormatChangeFrame(true, false)},
         {k8Bit420, k10Bit420}, 2, "SES"},
        // As for VP9, a format that the sequence callback rejects makes rocDecParseVideoData return an error, and the
        // decoder gets no picture in that format.
        {"AV1 10 bit key frame that the sequence callback rejects", rocDecVideoCodec_AV1,
         {Av1FormatChangeFrame(false, false), Av1FormatChangeFrame(true, false)},
         {k8Bit420, k10Bit420}, 1, "SE", 10, 1},
    };
    for (const auto &test_case : test_cases) {
        FormatChangeCallbacks callbacks;
        callbacks.codec = test_case.codec;
        callbacks.rejected_bit_depth = test_case.rejected_bit_depth;
        callbacks.rejections_left = test_case.rejections;
        RocdecParserParams params = {};
        params.codec_type = test_case.codec;
        params.max_num_decode_surfaces = 1;
        params.max_display_delay = 1;
        params.user_data = &callbacks;
        params.pfn_sequence_callback = FormatChangeSequenceCallback;
        params.pfn_decode_picture = FormatChangeDecodeCallback;
        params.pfn_display_picture = FormatChangeDisplayCallback;
        RocdecVideoParser parser_handle = nullptr;
        rocDecStatus rocdecode_status = rocDecCreateVideoParser(&parser_handle, &params);
        if (rocdecode_status != ROCDEC_SUCCESS) {
            std::cerr << test_case.name << ": rocDecCreateVideoParser returned status " << rocdecode_status << std::endl;
            result = EXIT_FAILURE;
            continue;
        }
        std::string results;
        for (const auto &frame : test_case.frames) {
            RocdecSourceDataPacket packet = {};
            packet.payload = frame.data();
            packet.payload_size = static_cast<uint32_t>(frame.size());
            results += rocDecParseVideoData(parser_handle, &packet) == ROCDEC_SUCCESS ? "S" : "E";
        }
        RocdecSourceDataPacket packet = {};
        packet.flags = ROCDEC_PKT_ENDOFSTREAM;
        rocdecode_status = rocDecParseVideoData(parser_handle, &packet);
        rocDecDestroyVideoParser(parser_handle);
        const std::string expected_results = test_case.expected_results ? test_case.expected_results : std::string(test_case.frames.size(), 'S');
        if (rocdecode_status != ROCDEC_SUCCESS || results != expected_results || callbacks.sequences != test_case.expected_sequences ||
            callbacks.keep_surfaces != test_case.expected_keep_surfaces || callbacks.cropped != 0 ||
            callbacks.pictures != test_case.expected_pictures || callbacks.pictures_of_another_format != 0) {
            std::cerr << test_case.name << ": expected results " << expected_results << " (S success, E error), status "
                      << ROCDEC_SUCCESS << " at the end of the stream, sequence callbacks for "
                      << PictureFormatNames(test_case.expected_sequences) << ", " << test_case.expected_keep_surfaces << " of them "
                      << "keeping the surfaces and none with a display area other than the coded frame, and "
                      << test_case.expected_pictures << " pictures, each in the format of "
                      << "the last sequence that the sequence callback accepted, but got results " << results << ", status "
                      << rocdecode_status << ", sequence callbacks for " << PictureFormatNames(callbacks.sequences) << ", "
                      << callbacks.keep_surfaces << " of them keeping the surfaces and " << callbacks.cropped << " with another "
                      << "display area, and " << callbacks.pictures << " pictures, " << callbacks.pictures_of_another_format
                      << " of them in another format" << std::endl;
            result = EXIT_FAILURE;
        }
    }
    return result;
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

int RocDecodeApiNegativeTests::RunTests() {
    if (TestInvalidCreateDecoder() || TestCreateDecoderSizeOutsideCaps() || TestInvalidDestroyDecoder() || TestInvalidGetDecoderCaps() || TestInvalidDecodeFrame() ||
        TestDecodeFrameKeepsPicParams() ||
        TestInvalidGetDecodeStatus() || TestInvalidReconfigureDecoder() || TestFailedReconfigureDecoder() ||
        TestinvalidGetVideoFrame() || TestinvalidGetErrorName() ||
        TestinvalidCreateVideoParser() || TestinvalidParseVideoData() || TestParseVideoDataNotifyEos() || TestParseVideoDataFormatChange() ||
        TestinvalidDestroyVideoParser() ||
        TestinvalidCreateBitstreamReader() || TestinvalidGetBitstreamCodecType() || TestinvalidGetBitstreamBitDepth() ||
        TestinvalidGetBitstreamPicData() || TestinvalidDestroyBitstreamReader()) {
            std::cerr << "One or more negative tests failed." << std::endl;
            return EXIT_FAILURE;
        } else {
            return EXIT_SUCCESS;
        }
}