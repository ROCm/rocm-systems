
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
        TestinvalidCreateVideoParser() || TestinvalidParseVideoData() || TestinvalidDestroyVideoParser() ||
        TestinvalidCreateBitstreamReader() || TestinvalidGetBitstreamCodecType() || TestinvalidGetBitstreamBitDepth() ||
        TestinvalidGetBitstreamPicData() || TestinvalidDestroyBitstreamReader()) {
            std::cerr << "One or more negative tests failed." << std::endl;
            return EXIT_FAILURE;
        } else {
            return EXIT_SUCCESS;
        }
}