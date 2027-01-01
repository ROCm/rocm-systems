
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
#include <cstring>
#include <iterator>
#include <array>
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
    // A failed create returns no decoder: it sets *decoder_handle to NULL, and there is nothing to destroy. Each failed
    // create below that has a handle to set checks that the handle is NULL after the call.
    auto check_handle_null = [](const std::string &scenario, rocDecStatus status, rocDecDecoderHandle handle,
                                rocDecDecoderHandle handle_before) {
        if (handle == nullptr) {
            return true;
        }
        std::cerr << scenario << ": rocDecCreateDecoder failed with " << rocDecGetErrorName(status) << " (" << status << ") but "
                  << (handle == handle_before ? "left the decoder handle unchanged" : "returned a decoder handle") << " instead of setting it to NULL"
                  << std::endl;
        return false;
    };
    // Scenario 1: Pass nullptr for decoder_handle and decoder_create_info
    rocDecStatus rocdecode_status = rocDecCreateDecoder(nullptr, nullptr);
    if (rocdecode_status != ROCDEC_INVALID_PARAMETER) {
        std::cerr << "Expected ROCDEC_INVALID_PARAMETER but got " << rocDecGetErrorName(rocdecode_status) << std::endl;
        return EXIT_FAILURE;
    }

    // Scenario 2: Pass an empty decoder_create_info_, then a null decoder_create_info. The handle isn't null before either
    // call, so a failed create that leaves it unchanged is caught too.
    int sentinel = 0;
    rocDecDecoderHandle sentinel_handle = &sentinel;
    rocdecode_status = rocDecCreateDecoder(&sentinel_handle, &decoder_create_info_);
    if (rocdecode_status != ROCDEC_INVALID_PARAMETER) {
        std::cerr << "Expected ROCDEC_INVALID_PARAMETER but got " << rocDecGetErrorName(rocdecode_status) << std::endl;
        return EXIT_FAILURE;
    }
    if (!check_handle_null("Scenario 2 (empty decoder_create_info)", rocdecode_status, sentinel_handle, &sentinel)) {
        return EXIT_FAILURE;
    }
    sentinel_handle = &sentinel;
    rocdecode_status = rocDecCreateDecoder(&sentinel_handle, nullptr);
    if (rocdecode_status != ROCDEC_INVALID_PARAMETER) {
        std::cerr << "Scenario 2 (null decoder_create_info): expected ROCDEC_INVALID_PARAMETER but got " << rocDecGetErrorName(rocdecode_status)
                  << " (" << rocdecode_status << ")" << std::endl;
        return EXIT_FAILURE;
    }
    if (!check_handle_null("Scenario 2 (null decoder_create_info)", rocdecode_status, sentinel_handle, &sentinel)) {
        return EXIT_FAILURE;
    }

    // Scenario 3: Pass invalid device_id in decoder_create_info. The decode capabilities of a device that doesn't exist can't be
    // queried, so rocDecCreateDecoder must return the error that rocDecGetDecoderCaps returns for it, ROCDEC_DEVICE_INVALID,
    // rather than report the codec as unsupported with ROCDEC_NOT_SUPPORTED. The codec config (HEVC 8-bit 4:2:0, 1920x1080) is
    // valid, so the device_id is the only thing wrong.
    decoder_create_info_.device_id = 255; // Assuming 255 is an invalid device ID
    decoder_create_info_.num_decode_surfaces = 1;
    RocDecoderCreateInfo invalid_device_create_info = decoder_create_info_;
    invalid_device_create_info.codec_type = rocDecVideoCodec_HEVC;
    invalid_device_create_info.chroma_format = rocDecVideoChromaFormat_420;
    invalid_device_create_info.width = 1920;
    invalid_device_create_info.height = 1080;
    RocdecDecodeCaps invalid_device_caps = {};
    invalid_device_caps.device_id = invalid_device_create_info.device_id;
    invalid_device_caps.codec_type = invalid_device_create_info.codec_type;
    invalid_device_caps.chroma_format = invalid_device_create_info.chroma_format;
    invalid_device_caps.bit_depth_minus_8 = invalid_device_create_info.bit_depth_minus_8;
    rocDecStatus caps_status = rocDecGetDecoderCaps(&invalid_device_caps);
    rocdecode_status = rocDecCreateDecoder(&decoder_handle_, &invalid_device_create_info);
    if (caps_status != ROCDEC_DEVICE_INVALID || rocdecode_status != ROCDEC_DEVICE_INVALID) {
        std::cerr << "Expected ROCDEC_DEVICE_INVALID for device_id 255 but rocDecGetDecoderCaps returned "
                  << rocDecGetErrorName(caps_status) << " (" << caps_status << ") and rocDecCreateDecoder returned "
                  << rocDecGetErrorName(rocdecode_status) << " (" << rocdecode_status << ")" << std::endl;
        return EXIT_FAILURE;
    }
    if (!check_handle_null("Scenario 3 (device_id 255)", rocdecode_status, decoder_handle_, nullptr)) {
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
    if (!check_handle_null("Scenario 4 (width and height 0)", rocdecode_status, decoder_handle_, nullptr)) {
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
    if (!check_handle_null("Scenario 5 (codec_type 999)", rocdecode_status, decoder_handle_, nullptr)) {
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
    if (!check_handle_null("Scenario 6 (chroma_format 999)", rocdecode_status, decoder_handle_, nullptr)) {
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
    if (!check_handle_null("Scenario 7 (bit_depth_minus_8 6)", rocdecode_status, decoder_handle_, nullptr)) {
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
        if (!check_handle_null("Scenario 8 (target " + std::to_string(request.target_width) + "x" + std::to_string(request.target_height) + ")",
                               rocdecode_status, decoder_handle_, nullptr)) {
            return EXIT_FAILURE;
        }
    }

    // Scenario 9: num_decode_surfaces must be 1 to 255. A larger count must fail before any surface is created, even
    // UINT32_MAX; 256 is tried first, so a library without the check fails there instead of allocating UINT32_MAX
    // surfaces. Creating with 255 and reconfiguring to 255 must succeed. The decoders are HEVC 8-bit 4:2:0 at the minimum
    // coded size in the caps (at least 64x64), to keep 255 surfaces small; TestInvalidReconfigureDecoder checks that
    // reconfigure rejects larger counts. The decoders use their own handles, and decoder_handle_ may still hold a handle
    // destroyed above, so clear it, or the destructor would destroy it again if a check below fails.
    decoder_handle_ = nullptr;
    RocdecDecodeCaps decode_caps = {};
    decode_caps.codec_type = rocDecVideoCodec_HEVC;
    decode_caps.chroma_format = rocDecVideoChromaFormat_420;
    decode_caps.bit_depth_minus_8 = 0;
    rocdecode_status = rocDecGetDecoderCaps(&decode_caps);
    if (rocdecode_status != ROCDEC_SUCCESS) {
        std::cerr << "HEVC 8-bit 4:2:0: expected ROCDEC_SUCCESS from rocDecGetDecoderCaps but got " << rocDecGetErrorName(rocdecode_status)
                  << " (" << rocdecode_status << ")" << std::endl;
        return EXIT_FAILURE;
    }
    if (!decode_caps.is_supported) {
        std::cout << "info: HEVC 8-bit 4:2:0 is not supported, num_decode_surfaces checks skipped" << std::endl;
    } else {
        const uint32_t width = decode_caps.min_width > 64 ? decode_caps.min_width : 64;
        const uint32_t height = decode_caps.min_height > 64 ? decode_caps.min_height : 64;
        const std::string config_name = "HEVC 8-bit 4:2:0 " + std::to_string(width) + "x" + std::to_string(height);
        // Creates a decoder with num_decode_surfaces and, if that succeeds and reconfigure_surfaces isn't 0, reconfigures it to
        // reconfigure_surfaces. Destroys the handle it gets and returns the create's status, or the reconfigure's if it made one.
        auto create_decoder = [width, height](uint32_t num_decode_surfaces, uint32_t reconfigure_surfaces = 0) {
            RocDecoderCreateInfo create_info = {};
            create_info.codec_type = rocDecVideoCodec_HEVC;
            create_info.chroma_format = rocDecVideoChromaFormat_420;
            create_info.width = width;
            create_info.height = height;
            create_info.max_width = width;
            create_info.max_height = height;
            create_info.num_decode_surfaces = num_decode_surfaces;
            create_info.num_output_surfaces = 1;
            create_info.output_format = rocDecVideoSurfaceFormat_Native;
            rocDecDecoderHandle handle = nullptr;
            rocDecStatus status = rocDecCreateDecoder(&handle, &create_info);
            if (status == ROCDEC_SUCCESS && reconfigure_surfaces != 0) {
                RocdecReconfigureDecoderInfo reconfig_params = {};
                reconfig_params.width = width;
                reconfig_params.height = height;
                reconfig_params.num_decode_surfaces = reconfigure_surfaces;
                status = rocDecReconfigureDecoder(handle, &reconfig_params);
            }
            if (handle != nullptr) {
                rocDecDestroyDecoder(handle);
            }
            return status;
        };
        for (uint32_t num_decode_surfaces : {256u, UINT32_MAX}) {
            rocdecode_status = create_decoder(num_decode_surfaces);
            if (rocdecode_status != ROCDEC_INVALID_PARAMETER) {
                std::cerr << config_name << " with " << num_decode_surfaces << " decode surfaces: expected ROCDEC_INVALID_PARAMETER but got "
                          << rocDecGetErrorName(rocdecode_status) << " (" << rocdecode_status << ")" << std::endl;
                return EXIT_FAILURE;
            }
        }
        rocdecode_status = create_decoder(255);
        if (rocdecode_status != ROCDEC_SUCCESS) {
            std::cerr << config_name << " with 255 decode surfaces: expected ROCDEC_SUCCESS but got " << rocDecGetErrorName(rocdecode_status)
                      << " (" << rocdecode_status << ")" << std::endl;
            return EXIT_FAILURE;
        }
        rocdecode_status = create_decoder(1, 255);
        if (rocdecode_status != ROCDEC_SUCCESS) {
            std::cerr << config_name << " with 1 decode surface, reconfigured to 255: expected ROCDEC_SUCCESS but got "
                      << rocDecGetErrorName(rocdecode_status) << " (" << rocdecode_status << ")" << std::endl;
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
        // Creates a decoder with the given coded size, destroys the handle it returns and returns the status of the create.
        // returned_handle tells whether the create returned a handle: a failed create must not, and a successful one must.
        auto create_decoder = [&config](uint32_t width, uint32_t height, bool &returned_handle) {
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
            returned_handle = handle != nullptr;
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
            bool returned_handle = false;
            rocdecode_status = create_decoder(size.width, size.height, returned_handle);
            if (rocdecode_status != ROCDEC_NOT_SUPPORTED) {
                std::cerr << config_name << ": expected ROCDEC_NOT_SUPPORTED for " << size.width << "x" << size.height << " but got "
                          << rocDecGetErrorName(rocdecode_status) << " (" << rocdecode_status << ")" << std::endl;
                return EXIT_FAILURE;
            }
            if (returned_handle) {
                std::cerr << config_name << ": rocDecCreateDecoder failed with " << rocDecGetErrorName(rocdecode_status) << " (" << rocdecode_status
                          << ") for " << size.width << "x" << size.height << " but returned a decoder handle" << std::endl;
                return EXIT_FAILURE;
            }
        }
        for (const auto &size : supported_sizes) {
            bool returned_handle = false;
            rocdecode_status = create_decoder(size.width, size.height, returned_handle);
            if (rocdecode_status != ROCDEC_SUCCESS) {
                std::cerr << config_name << ": expected ROCDEC_SUCCESS for " << size.width << "x" << size.height << " but got "
                          << rocDecGetErrorName(rocdecode_status) << " (" << rocdecode_status << ")" << std::endl;
                return EXIT_FAILURE;
            }
            if (!returned_handle) {
                std::cerr << config_name << ": rocDecCreateDecoder succeeded for " << size.width << "x" << size.height
                          << " but returned no decoder handle" << std::endl;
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
    // Scenario 3: Every OUT field must be 0 for a configuration that isn't supported, whatever the struct held before the
    // call, such as the caps from an earlier query or uninitialized memory, and must be written for one that is. Each query
    // starts from OUT fields that no real caps hold. The sweep includes codecs that are never supported, such as JPEG, and a
    // 9-bit depth, so it finds unsupported configurations on any GPU.
    int num_configs = 0, num_unsupported = 0;
    for (int codec = rocDecVideoCodec_MPEG1; codec < rocDecVideoCodec_NumCodecs; codec++) {
        for (int chroma = rocDecVideoChromaFormat_Monochrome; chroma <= rocDecVideoChromaFormat_444; chroma++) {
            for (uint32_t bit_depth_minus_8 : {0u, 1u, 2u, 4u}) {
                RocdecDecodeCaps caps = {};
                caps.codec_type = static_cast<rocDecVideoCodec>(codec);
                caps.chroma_format = static_cast<rocDecVideoChromaFormat>(chroma);
                caps.bit_depth_minus_8 = bit_depth_minus_8;
                caps.is_supported = 0xAB;
                caps.num_decoders = 0xAB;
                caps.output_format_mask = 0xABAB;
                caps.max_width = 0xABABABAB;
                caps.max_height = 0xABABABAB;
                caps.min_width = 0xABAB;
                caps.min_height = 0xABAB;
                const std::string config_name = "codec_type " + std::to_string(codec) + ", chroma_format " + std::to_string(chroma) +
                                                ", bit_depth_minus_8 " + std::to_string(bit_depth_minus_8);
                rocdecode_status = rocDecGetDecoderCaps(&caps);
                if (rocdecode_status != ROCDEC_SUCCESS) {
                    std::cerr << config_name << ": expected ROCDEC_SUCCESS from rocDecGetDecoderCaps but got "
                              << rocDecGetErrorName(rocdecode_status) << " (" << rocdecode_status << ")" << std::endl;
                    return EXIT_FAILURE;
                }
                num_configs++;
                bool out_fields_ok;
                if (caps.is_supported == 1) {
                    out_fields_ok = caps.num_decoders != 0xAB && caps.output_format_mask != 0xABAB && caps.max_width != 0xABABABAB &&
                                    caps.max_height != 0xABABABAB && caps.min_width != 0xABAB && caps.min_height != 0xABAB;
                } else {
                    num_unsupported++;
                    out_fields_ok = caps.is_supported == 0 && caps.num_decoders == 0 && caps.output_format_mask == 0 && caps.max_width == 0 &&
                                    caps.max_height == 0 && caps.min_width == 0 && caps.min_height == 0;
                }
                if (!out_fields_ok) {
                    std::cerr << config_name << ": expected is_supported 1 with every other OUT field written, or 0 with every other "
                              << "OUT field 0, but got is_supported " << static_cast<unsigned>(caps.is_supported) << ", num_decoders "
                              << static_cast<unsigned>(caps.num_decoders) << ", output_format_mask 0x" << std::hex << caps.output_format_mask
                              << std::dec << ", max_width " << caps.max_width << ", max_height " << caps.max_height << ", min_width "
                              << caps.min_width << ", min_height " << caps.min_height << std::endl;
                    return EXIT_FAILURE;
                }
            }
        }
    }
    std::cout << "info: rocDecGetDecoderCaps reported " << num_unsupported << " of " << num_configs
              << " configurations as unsupported, each with every OUT field 0" << std::endl;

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

int RocDecodeApiNegativeTests::TestDecodeFrameMissingData() {
    std::cout << "info: Executing negative test cases for rocDecDecodeFrame with missing bitstream data or slice parameters" << std::endl;
    // Each picture has valid picture indices and no references, so only the removed bitstream data or slice parameters
    // can make the call fail. A valid picture is not submitted, since its zeroed bitstream would be decoded by the GPU.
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
        create_info.num_decode_surfaces = 4;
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
        RocdecPicParams valid_pic_params = {};
        valid_pic_params.pic_width = static_cast<int>(width);
        valid_pic_params.pic_height = static_cast<int>(height);
        valid_pic_params.curr_pic_idx = 0;
        valid_pic_params.bitstream_data = bitstream;
        valid_pic_params.bitstream_data_len = sizeof(bitstream);
        valid_pic_params.num_slices = 1;
        switch (codec) {
            case rocDecVideoCodec_HEVC:
                for (auto &ref_frame : valid_pic_params.pic_params.hevc.ref_frames) {
                    ref_frame.pic_idx = 0xFF;
                }
                valid_pic_params.slice_params.hevc = &hevc_slice;
                break;
            case rocDecVideoCodec_AVC:
                for (auto &ref_frame : valid_pic_params.pic_params.avc.ref_frames) {
                    ref_frame.pic_idx = 0xFF;
                }
                valid_pic_params.slice_params.avc = &avc_slice;
                break;
            case rocDecVideoCodec_VP9:
                for (auto &ref_frame : valid_pic_params.pic_params.vp9.reference_frames) {
                    ref_frame = 0xFF;
                }
                valid_pic_params.slice_params.vp9 = &vp9_slice;
                break;
            case rocDecVideoCodec_AV1:
                valid_pic_params.pic_params.av1.current_display_picture = 0xFF;
                for (auto &ref_frame : valid_pic_params.pic_params.av1.ref_frame_map) {
                    ref_frame = 0xFF;
                }
                valid_pic_params.slice_params.av1 = &av1_slice;
                break;
            default:
                break;
        }

        struct MissingDataCase {
            const char *name;
            void (*apply)(RocdecPicParams &);
        };
        const MissingDataCase cases[] = {
            {"bitstream_data NULL with a non-zero bitstream_data_len", [](RocdecPicParams &p) { p.bitstream_data = nullptr; }},
            {"bitstream_data_len 0", [](RocdecPicParams &p) { p.bitstream_data_len = 0; }},
            {"num_slices 0", [](RocdecPicParams &p) { p.num_slices = 0; }},
            // Every slice_params member is a pointer in the same union, so clearing one clears the codec's pointer
            {"slice_params NULL with num_slices 1", [](RocdecPicParams &p) { memset(&p.slice_params, 0, sizeof(p.slice_params)); }},
        };
        for (const MissingDataCase &missing : cases) {
            RocdecPicParams pic_params = valid_pic_params;
            missing.apply(pic_params);
            rocdecode_status = rocDecDecodeFrame(decoder, &pic_params);
            // Each case is checked, so a failure report lists every case that fails
            if (rocdecode_status != ROCDEC_INVALID_PARAMETER) {
                std::cerr << config_name << ": expected ROCDEC_INVALID_PARAMETER for " << missing.name << " but got " << rocDecGetErrorName(rocdecode_status) << " (" << rocdecode_status << ")" << std::endl;
                result = EXIT_FAILURE;
            }
        }
        rocDecDestroyDecoder(decoder);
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

    // Scenario 7: Pass more decode surfaces than the maximum of 255, 256 first and then UINT32_MAX. The call must fail
    // before it changes the decoder, so the decoder still has its surface afterwards, and frame 0, mapped before the
    // call, is still mapped. The mapping check is skipped where frame 0 can't be mapped before anything is decoded.
    reconfig_params.target_width = 0;
    reconfig_params.target_height = 0;
    void *dev_mem_ptr[3] = {};
    uint32_t horizontal_pitch[3] = {};
    RocdecProcParams vid_postproc_params = {};
    size_t mapped_size = 0;
    const bool frame_mapped = rocDecGetVideoFrame(decoder_handle_, 0, dev_mem_ptr, horizontal_pitch, &vid_postproc_params) == ROCDEC_SUCCESS &&
                              hipMemPtrGetInfo(dev_mem_ptr[0], &mapped_size) == hipSuccess && mapped_size > 0;
    if (!frame_mapped) {
        std::cout << "info: frame 0 could not be mapped before decoding, so the mapping check after a rejected reconfigure is skipped" << std::endl;
    }
    for (uint32_t num_decode_surfaces : {256u, UINT32_MAX}) {
        reconfig_params.num_decode_surfaces = num_decode_surfaces;
        rocdecode_status = rocDecReconfigureDecoder(decoder_handle_, &reconfig_params);
        if (rocdecode_status != ROCDEC_INVALID_PARAMETER) {
            std::cerr << "Reconfigure to " << num_decode_surfaces << " decode surfaces: expected ROCDEC_INVALID_PARAMETER but got "
                      << rocDecGetErrorName(rocdecode_status) << " (" << rocdecode_status << ")" << std::endl;
            return EXIT_FAILURE;
        }
        RocdecDecodeStatus decode_status = {};
        rocdecode_status = rocDecGetDecodeStatus(decoder_handle_, 0, &decode_status);
        if (rocdecode_status != ROCDEC_SUCCESS) {
            std::cerr << "rocDecGetDecodeStatus after the rejected reconfigure to " << num_decode_surfaces << " decode surfaces: expected ROCDEC_SUCCESS but got "
                      << rocDecGetErrorName(rocdecode_status) << " (" << rocdecode_status << ")" << std::endl;
            return EXIT_FAILURE;
        }
        if (frame_mapped) {
            hipError_t hip_status = hipMemPtrGetInfo(dev_mem_ptr[0], &mapped_size);
            if (hip_status != hipSuccess) {
                std::cerr << "Frame 0 is no longer mapped after the rejected reconfigure to " << num_decode_surfaces << " decode surfaces: hipMemPtrGetInfo returned "
                          << hipGetErrorName(hip_status) << " (" << hip_status << ")" << std::endl;
                return EXIT_FAILURE;
            }
        }
    }
    // A valid reconfigure must still succeed after the rejected ones. Like any reconfigure, it also releases frame 0.
    reconfig_params.num_decode_surfaces = decoder_create_info_.num_decode_surfaces;
    rocdecode_status = rocDecReconfigureDecoder(decoder_handle_, &reconfig_params);
    if (rocdecode_status != ROCDEC_SUCCESS) {
        std::cerr << "Reconfigure back to " << decoder_create_info_.num_decode_surfaces << " decode surfaces after the rejected ones: expected ROCDEC_SUCCESS but got "
                  << rocDecGetErrorName(rocdecode_status) << " (" << rocdecode_status << ")" << std::endl;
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
    int result = EXIT_SUCCESS;
    // Scenario 1: Every rocDecStatus code, including ROCDEC_SUCCESS, returns its own name
    const struct {
        rocDecStatus status;
        const char *name;
    } status_names[] = {
        {ROCDEC_SUCCESS, "ROCDEC_SUCCESS"},
        {ROCDEC_DEVICE_INVALID, "ROCDEC_DEVICE_INVALID"},
        {ROCDEC_CONTEXT_INVALID, "ROCDEC_CONTEXT_INVALID"},
        {ROCDEC_RUNTIME_ERROR, "ROCDEC_RUNTIME_ERROR"},
        {ROCDEC_OUTOF_MEMORY, "ROCDEC_OUTOF_MEMORY"},
        {ROCDEC_INVALID_PARAMETER, "ROCDEC_INVALID_PARAMETER"},
        {ROCDEC_NOT_IMPLEMENTED, "ROCDEC_NOT_IMPLEMENTED"},
        {ROCDEC_NOT_INITIALIZED, "ROCDEC_NOT_INITIALIZED"},
        {ROCDEC_NOT_SUPPORTED, "ROCDEC_NOT_SUPPORTED"},
    };
    for (const auto &entry : status_names) {
        const char *error_name = rocDecGetErrorName(entry.status);
        if (error_name == nullptr || strcmp(error_name, entry.name) != 0) {
            std::cerr << "Expected " << entry.name << " from rocDecGetErrorName(" << static_cast<int>(entry.status) << ") but got "
                      << (error_name ? error_name : "nullptr") << std::endl;
            result = EXIT_FAILURE;
        }
    }

    // Scenario 2: Values that aren't rocDecStatus codes, -999 and ROCDEC_SUCCESS + 1, return UNKNOWN_ERROR
    const int unknown_values[] = {-999, ROCDEC_SUCCESS + 1};
    for (int value : unknown_values) {
        const char *error_name = rocDecGetErrorName(static_cast<rocDecStatus>(value));
        if (error_name == nullptr || strcmp(error_name, "UNKNOWN_ERROR") != 0) {
            std::cerr << "Expected UNKNOWN_ERROR from rocDecGetErrorName(" << value << ") but got "
                      << (error_name ? error_name : "nullptr") << std::endl;
            result = EXIT_FAILURE;
        }
    }

    return result;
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

    // Scenario 4: Pass a decode surface count or display delay the decode buffer pool can't hold. Each would make the
    // parser allocate a pool of that size, and a display delay of 0xFFFFFFFF used to wrap to -1.
    struct {
        uint32_t max_num_decode_surfaces;
        uint32_t max_display_delay;
    } const oversized_params[] = {{256, 0}, {0x7FFFFFFF, 0}, {0xFFFFFFFF, 0}, {0, 236}, {0, 0x7FFFFFFF}, {0, 0x80000000}, {0, 0xFFFFFFFF}};
    params.codec_type = rocDecVideoCodec_HEVC;
    for (const auto &oversized : oversized_params) {
        params.max_num_decode_surfaces = oversized.max_num_decode_surfaces;
        params.max_display_delay = oversized.max_display_delay;
        RocdecVideoParser parser_handle = nullptr;
        rocdecode_status = rocDecCreateVideoParser(&parser_handle, &params);
        if (rocdecode_status != ROCDEC_INVALID_PARAMETER) {
            std::cerr << "max_num_decode_surfaces " << params.max_num_decode_surfaces << ", max_display_delay " << params.max_display_delay
                      << ": expected ROCDEC_INVALID_PARAMETER but got " << rocDecGetErrorName(rocdecode_status) << std::endl;
            if (rocdecode_status == ROCDEC_SUCCESS) {
                rocDecDestroyVideoParser(parser_handle);
            }
            return EXIT_FAILURE;
        }
    }

    // Scenario 5: The largest surface count and display delay are accepted by every codec
    const rocDecVideoCodec parser_codecs[] = {rocDecVideoCodec_AVC, rocDecVideoCodec_HEVC, rocDecVideoCodec_AV1, rocDecVideoCodec_VP9};
    params.max_num_decode_surfaces = 255;
    params.max_display_delay = 235;
    for (rocDecVideoCodec codec : parser_codecs) {
        params.codec_type = codec;
        RocdecVideoParser parser_handle = nullptr;
        rocdecode_status = rocDecCreateVideoParser(&parser_handle, &params);
        if (rocdecode_status != ROCDEC_SUCCESS) {
            std::cerr << "Codec " << codec << ", max_num_decode_surfaces 255, max_display_delay 235: expected ROCDEC_SUCCESS but got "
                      << rocDecGetErrorName(rocdecode_status) << std::endl;
            return EXIT_FAILURE;
        }
        rocDecDestroyVideoParser(parser_handle);
    }
    params.max_num_decode_surfaces = 0;
    params.max_display_delay = 0;

    // Scenario 6: Create a dummy parser_handle for testing other parser APIs
    params.codec_type = rocDecVideoCodec_HEVC;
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
// and profile 2 as 10 bit 4:2:0. color_space is CS_BT_709 by default. With CS_RGB, which needs profile 1, color_range and
// the subsampling aren't coded: it is full range 4:4:4.
std::vector<uint8_t> Vp9FormatChangeFrame(uint32_t profile, bool intra_only, uint32_t size = 64, uint32_t subsampling_x = 0,
                                          uint32_t subsampling_y = 0, uint32_t color_space = 2, uint32_t color_range = 0) {
    const uint32_t kColorSpaceRgb = 7;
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
        bits.Put(color_space, 3);
        if (color_space != kColorSpaceRgb) {
            bits.Put(color_range, 1);
            if (profile == 1) {
                bits.Put(subsampling_x, 1);
                bits.Put(subsampling_y, 1);
            }
        }
        if (profile == 1) {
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
// rest of the header. color_description holds color_primaries, transfer_characteristics and matrix_coefficients, or
// nothing to leave them out of the sequence header. With the sRGB one, {1, 13, 0}, which needs seq_profile 1, color_range
// isn't coded: it is full range.
std::vector<uint8_t> Av1FormatChangeFrame(bool ten_bit, bool mono_chrome, uint32_t render_height = 0, bool bad_film_grain = false,
                                          uint32_t seq_profile = 0, const std::vector<uint32_t> &color_description = {},
                                          uint32_t color_range = 0) {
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
    seq.Put(!color_description.empty(), 1);  // color_description_present_flag
    for (uint32_t code : color_description) {
        seq.Put(code, 8);
    }
    if (color_description != std::vector<uint32_t>{1, 13, 0}) {
        seq.Put(color_range, 1);
    }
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

namespace {

// video_signal_description as {video_format, video_full_range_flag, color_primaries, transfer_characteristics,
// matrix_coefficients}
typedef std::array<int, 5> ColorDescription;

// Sequence and decode callbacks seen by TestParseVideoDataColorDescription()
struct ColorDescriptionCallbacks {
    std::vector<ColorDescription> sequences;  // description of each sequence callback
    std::string reconfig_options;             // of each sequence callback: N for new surfaces, K for keeping them
    int pictures = 0;                         // decode callbacks
};

int ROCDECAPI ColorDescriptionSequenceCallback(void *user_data, RocdecVideoFormat *video_format) {
    ColorDescriptionCallbacks *callbacks = static_cast<ColorDescriptionCallbacks *>(user_data);
    const auto &description = video_format->video_signal_description;
    callbacks->sequences.push_back({description.video_format, description.video_full_range_flag, description.color_primaries,
                                    description.transfer_characteristics, description.matrix_coefficients});
    callbacks->reconfig_options += video_format->reconfig_options == ROCDEC_RECONFIG_KEEP_SURFACES ? "K" : "N";
    return 1;
}

int ROCDECAPI ColorDescriptionDecodeCallback(void *user_data, RocdecPicParams *) {
    static_cast<ColorDescriptionCallbacks *>(user_data)->pictures++;
    return 1;
}

// For example "{5, 0, 2, 2, 1} {5, 1, 2, 2, 5}", for the failure messages
std::string ColorDescriptionNames(const std::vector<ColorDescription> &descriptions) {
    std::string names;
    for (const ColorDescription &description : descriptions) {
        names += names.empty() ? "{" : " {";
        for (size_t i = 0; i < description.size(); i++) {
            names += (i ? ", " : "") + std::to_string(description[i]);
        }
        names += "}";
    }
    return names.empty() ? "none" : names;
}

} // namespace

int RocDecodeApiNegativeTests::TestParseVideoDataColorDescription() {
    std::cout << "info: Executing color description test cases for the rocDecParseVideoData API" << std::endl;
    int result = EXIT_SUCCESS;

    // The sequence callback has to report the color description that the stream codes, and 5 (video_format) or 2 (the other
    // codes), which mean unspecified, for what it doesn't code. A matrix_coefficients of 0 means that the pictures are RGB.
    // These tests need no decoder and no GPU.
    struct TestCase {
        std::string name;
        rocDecVideoCodec codec;
        std::vector<std::vector<uint8_t>> frames;
        std::vector<ColorDescription> expected_sequences;
        const char *expected_reconfig_options;
    };
    const auto vp9_frame = [](uint32_t color_space, uint32_t color_range, uint32_t size = 64) {
        return Vp9FormatChangeFrame(0, false, size, 0, 0, color_space, color_range);
    };
    const auto av1_frame = [](const std::vector<uint32_t> &color_description, uint32_t color_range, bool ten_bit = false) {
        return Av1FormatChangeFrame(ten_bit, false, 0, false, 0, color_description, color_range);
    };
    std::vector<TestCase> test_cases = {
        {"VP9 CS_RGB", rocDecVideoCodec_VP9, {Vp9FormatChangeFrame(1, false, 64, 0, 0, 7)}, {{5, 1, 2, 2, 0}}, "N"},
        // An intra only frame of profile 0 codes no color description: it is BT.601 and, as in libvpx, limited range.
        {"VP9 smaller intra only frame after a key frame of another color description", rocDecVideoCodec_VP9,
         {vp9_frame(2, 1, 128), Vp9FormatChangeFrame(0, true, 64)}, {{5, 1, 2, 2, 1}, {5, 0, 2, 2, 5}}, "NK"},
        {"AV1 without a color description, limited range", rocDecVideoCodec_AV1, {av1_frame({}, 0)}, {{5, 0, 2, 2, 2}}, "N"},
        {"AV1 without a color description, full range", rocDecVideoCodec_AV1, {av1_frame({}, 1)}, {{5, 1, 2, 2, 2}}, "N"},
        {"AV1 monochrome BT.709, full range", rocDecVideoCodec_AV1,
         {Av1FormatChangeFrame(false, true, 0, false, 0, {1, 1, 1}, 1)}, {{5, 1, 1, 1, 1}}, "N"},
        {"AV1 sRGB", rocDecVideoCodec_AV1, {Av1FormatChangeFrame(false, false, 0, false, 1, {1, 13, 0})}, {{5, 1, 1, 13, 0}}, "N"},
        {"AV1 10 bit BT.2020 PQ", rocDecVideoCodec_AV1, {av1_frame({9, 16, 9}, 0, true)}, {{5, 0, 9, 16, 9}}, "N"},
    };
    // matrix_coefficients for color_space 0 to 6: CS_UNKNOWN, CS_BT_601, CS_BT_709, CS_SMPTE_170, CS_SMPTE_240, CS_BT_2020
    // and CS_RESERVED
    const int vp9_matrix_coefficients[] = {2, 5, 1, 6, 7, 9, 2};
    for (int color_space = 0; color_space < 7; color_space++) {
        for (int color_range = 0; color_range < 2; color_range++) {
            test_cases.push_back({"VP9 color_space " + std::to_string(color_space) + ", color_range " + std::to_string(color_range), rocDecVideoCodec_VP9,
                                  {vp9_frame(color_space, color_range)}, {{5, color_range, 2, 2, vp9_matrix_coefficients[color_space]}}, "N"});
        }
    }
    for (const auto &test_case : test_cases) {
        ColorDescriptionCallbacks callbacks;
        RocdecParserParams params = {};
        params.codec_type = test_case.codec;
        params.max_num_decode_surfaces = 1;
        params.max_display_delay = 1;
        params.user_data = &callbacks;
        params.pfn_sequence_callback = ColorDescriptionSequenceCallback;
        params.pfn_decode_picture = ColorDescriptionDecodeCallback;
        params.pfn_display_picture = FormatChangeDisplayCallback;
        RocdecVideoParser parser_handle = nullptr;
        rocDecStatus rocdecode_status = rocDecCreateVideoParser(&parser_handle, &params);
        if (rocdecode_status != ROCDEC_SUCCESS) {
            std::cerr << test_case.name << ": rocDecCreateVideoParser returned status " << rocdecode_status << std::endl;
            result = EXIT_FAILURE;
            continue;
        }
        int errors = 0;
        for (const auto &frame : test_case.frames) {
            RocdecSourceDataPacket packet = {};
            packet.payload = frame.data();
            packet.payload_size = static_cast<uint32_t>(frame.size());
            errors += rocDecParseVideoData(parser_handle, &packet) != ROCDEC_SUCCESS;
        }
        rocDecDestroyVideoParser(parser_handle);
        if (errors != 0 || callbacks.pictures != static_cast<int>(test_case.frames.size()) ||
            callbacks.sequences != test_case.expected_sequences || callbacks.reconfig_options != test_case.expected_reconfig_options) {
            std::cerr << test_case.name << ": expected " << test_case.frames.size() << " pictures without an error and sequence callbacks with "
                      << "video_signal_description " << ColorDescriptionNames(test_case.expected_sequences) << " and reconfigure options "
                      << test_case.expected_reconfig_options << " (N new surfaces, K keep surfaces), but got " << callbacks.pictures
                      << " pictures, " << errors << " errors, " << ColorDescriptionNames(callbacks.sequences) << " and "
                      << callbacks.reconfig_options << std::endl;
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

int RocDecodeApiNegativeTests::TestBitstreamReaderIvfPts() {
    std::cout << "info: Executing IVF time stamp test cases for the rocDecGetBitstreamPicData API" << std::endl;
    // Each frame must be returned with the pts from its IVF frame header. The values use all 8 bytes, the sign bit and
    // a pts that goes backwards.
    const int64_t frame_pts[] = {0, 1001, 0x0123456789ABCDEF, -1, 5};
    const std::vector<uint8_t> vp9_key_frame = {0x82, 0x49, 0x83, 0x42, 0x00, 0xAA, 0xAA, 0xAA};
    std::vector<uint8_t> ivf = {'D', 'K', 'I', 'F', 0, 0, 32, 0, 'V', 'P', '9', '0', 0x60, 0x01, 0x20, 0x01,
                                30, 0, 0, 0, 1, 0, 0, 0, 5, 0, 0, 0, 0, 0, 0, 0};
    auto add_frame = [&](int64_t pts, size_t payload_size) {
        for (int i = 0; i < 4; i++) {
            ivf.push_back((vp9_key_frame.size() >> (8 * i)) & 0xFF);
        }
        for (int i = 0; i < 8; i++) {
            ivf.push_back((static_cast<uint64_t>(pts) >> (8 * i)) & 0xFF);
        }
        ivf.insert(ivf.end(), vp9_key_frame.begin(), vp9_key_frame.begin() + payload_size);
    };
    for (int64_t pts : frame_pts) {
        add_frame(pts, vp9_key_frame.size());
    }
    // A last frame cut short by the end of the file ends the stream, so its pts must not be returned.
    add_frame(7777, 3);
    // Written to the working directory with C stdio. The MinGW-built test on the Windows CI fails with C++ library
    // file I/O.
    const char *path = "rocdecode_negative_test_vp9_ivf_pts.ivf";
    FILE *out = fopen(path, "wb");
    bool written = out && fwrite(ivf.data(), 1, ivf.size(), out) == ivf.size();
    if (out && fclose(out) != 0) {
        written = false;
    }
    if (!written) {
        std::cerr << "Failed to write " << path << std::endl;
        return EXIT_FAILURE;
    }

    int result = EXIT_SUCCESS;
    RocdecBitstreamReader bs_reader_handle = nullptr;
    rocDecStatus rocdecode_status = rocDecCreateBitstreamReader(&bs_reader_handle, path);
    if (rocdecode_status != ROCDEC_SUCCESS) {
        std::cerr << "Expected ROCDEC_SUCCESS from rocDecCreateBitstreamReader but got " << rocDecGetErrorName(rocdecode_status) << std::endl;
        result = EXIT_FAILURE;
    } else {
        // The last read, of the truncated frame, is the end of the stream: no data and pts 0.
        for (size_t i = 0; i <= std::size(frame_pts) && result == EXIT_SUCCESS; i++) {
            bool end_of_stream = i == std::size(frame_pts);
            int expected_size = end_of_stream ? 0 : static_cast<int>(vp9_key_frame.size());
            int64_t expected_pts = end_of_stream ? 0 : frame_pts[i];
            uint8_t *pic_data = nullptr;
            int pic_size = -1;
            int64_t pts = -2;
            rocdecode_status = rocDecGetBitstreamPicData(bs_reader_handle, &pic_data, &pic_size, &pts);
            if (rocdecode_status != ROCDEC_SUCCESS) {
                std::cerr << "Read " << i << ": expected ROCDEC_SUCCESS but got " << rocDecGetErrorName(rocdecode_status) << std::endl;
                result = EXIT_FAILURE;
            } else if (pic_size != expected_size || pts != expected_pts) {
                std::cerr << "Read " << i << ": expected size " << expected_size << " and pts " << expected_pts << " but got size "
                          << pic_size << " and pts " << pts << std::endl;
                result = EXIT_FAILURE;
            }
        }
        rocDecDestroyBitstreamReader(bs_reader_handle);
    }
    std::remove(path);
    return result;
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

    // A frame size that cannot fit in the reader's bitstream buffer must fail the first rocDecGetBitstreamPicData()
    // call rather than allocate that much or end the stream silently.
    struct MalformedFile {
        const char *name;
        std::vector<uint8_t> bytes;
        rocDecVideoCodec expected_codec;
        rocDecStatus expected_first_read;  // checked only when a codec is detected
    };
    const MalformedFile files[] = {
        {"av1_ivf_frame_size_ffffffff", Ivf("AV01", 0xFFFFFFFF, av1_long_skips), rocDecVideoCodec_NumCodecs, ROCDEC_SUCCESS},
        {"av1_ivf_frame_size_80000000", Ivf("AV01", 0x80000000, av1_long_skips), rocDecVideoCodec_NumCodecs, ROCDEC_SUCCESS},
        {"av1_ivf_shorter_than_headers", short_ivf, rocDecVideoCodec_NumCodecs, ROCDEC_SUCCESS},
        {"av1_ivf_frame_size_ffffffff_valid_frame", Ivf("AV01", 0xFFFFFFFF, av1_temporal_unit), rocDecVideoCodec_AV1, ROCDEC_RUNTIME_ERROR},
        {"av1_ivf_frame_size_7fffffff_valid_frame", Ivf("AV01", 0x7FFFFFFF, av1_temporal_unit), rocDecVideoCodec_AV1, ROCDEC_RUNTIME_ERROR},
        // The reader's 64 MiB bitstream buffer (BS_RING_SIZE) holds at most one byte less.
        {"av1_ivf_frame_size_64mb_valid_frame", Ivf("AV01", 64 * 1024 * 1024, av1_temporal_unit), rocDecVideoCodec_AV1, ROCDEC_RUNTIME_ERROR},
        {"vp9_ivf_frame_size_ffffffff", Ivf("VP90", 0xFFFFFFFF, vp9_key_frame), rocDecVideoCodec_VP9, ROCDEC_RUNTIME_ERROR},
        {"av1_seq_header_uvlc_complete", seq_header_decides(kUvlcComplete), rocDecVideoCodec_AV1, ROCDEC_SUCCESS},
        {"av1_seq_header_uvlc_32_leading_zeros", seq_header_decides(kUvlc32LeadingZeros), rocDecVideoCodec_AV1, ROCDEC_SUCCESS},
        {"av1_seq_header_uvlc_truncated", seq_header_decides(kUvlcNoTerminator), rocDecVideoCodec_NumCodecs, ROCDEC_SUCCESS},
    };
    // rocDecGetErrorName() names only errors.
    auto status_name = [](rocDecStatus status) { return status == ROCDEC_SUCCESS ? "ROCDEC_SUCCESS" : rocDecGetErrorName(status); };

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
        rocDecStatus first_read = ROCDEC_SUCCESS;
        rocDecStatus rocdecode_status = rocDecCreateBitstreamReader(&bs_reader_handle, path.c_str());
        if (rocdecode_status == ROCDEC_SUCCESS) {
            rocdecode_status = rocDecGetBitstreamCodecType(bs_reader_handle, &codec);
            if (rocdecode_status == ROCDEC_SUCCESS && codec != rocDecVideoCodec_NumCodecs) {
                uint8_t *pic_data = nullptr;
                int pic_size = 0;
                int64_t pts = 0;
                first_read = rocDecGetBitstreamPicData(bs_reader_handle, &pic_data, &pic_size, &pts);
            }
            rocDecDestroyBitstreamReader(bs_reader_handle);
        }
        std::remove(path.c_str());
        if (rocdecode_status != ROCDEC_SUCCESS) {
            std::cerr << file.name << ": expected ROCDEC_SUCCESS but got " << status_name(rocdecode_status) << std::endl;
            result = EXIT_FAILURE;
        } else if (codec != file.expected_codec) {
            std::cerr << file.name << ": expected codec " << file.expected_codec << " but got " << codec << std::endl;
            result = EXIT_FAILURE;
        } else if (first_read != file.expected_first_read) {
            std::cerr << file.name << ": expected the first rocDecGetBitstreamPicData() to return " << status_name(file.expected_first_read)
                      << " but got " << status_name(first_read) << std::endl;
            result = EXIT_FAILURE;
        }
    }
    return result;
}

int RocDecodeApiNegativeTests::TestBitstreamReaderLargeIvfFrame() {
    std::cout << "info: Executing large IVF frame test case for the rocDecGetBitstreamPicData API" << std::endl;
    // A complete 32 MiB frame, larger than the reader's former 16 MiB buffer and within the current 64 MiB one, must be
    // returned whole. Checking the size and bytes catches a truncated read, which would return success with no data.
    enum { kObuSequenceHeader = 1, kObuTemporalDelimiter = 2, kObuFrame = 6, kObuPadding = 15 };
    const size_t frame_size = 32 * 1024 * 1024;
    std::vector<uint8_t> frame = Concat({Obu(kObuTemporalDelimiter, {}), Obu(kObuSequenceHeader, Av1SequenceHeader(kUvlcComplete)),
                                         Obu(kObuFrame, std::vector<uint8_t>(16, 0xAA))});
    // Fill the rest with a padding OBU whose payload varies, so misplaced bytes are detected. Its size field takes 4
    // bytes for a payload of 2^21 to 2^28 - 1 bytes.
    std::vector<uint8_t> padding(frame_size - frame.size() - 5);
    for (size_t i = 0; i < padding.size(); i++) {
        padding[i] = static_cast<uint8_t>(i * 31 + i / 4096);
    }
    std::vector<uint8_t> padding_obu = Obu(kObuPadding, padding);
    frame.insert(frame.end(), padding_obu.begin(), padding_obu.end());
    if (frame.size() != frame_size) {
        std::cerr << "Test setup: built a " << frame.size() << "-byte frame instead of " << frame_size << std::endl;
        return EXIT_FAILURE;
    }
    std::vector<uint8_t> ivf = Ivf("AV01", static_cast<uint32_t>(frame.size()), frame);
    // Written to the working directory with C stdio. The MinGW-built test on the Windows CI fails with C++ library
    // file I/O.
    const char *path = "rocdecode_negative_test_av1_ivf_32mb_frame.ivf";
    FILE *out = fopen(path, "wb");
    bool written = out && fwrite(ivf.data(), 1, ivf.size(), out) == ivf.size();
    if (out && fclose(out) != 0) {
        written = false;
    }
    if (!written) {
        std::cerr << "Failed to write " << path << std::endl;
        std::remove(path);
        return EXIT_FAILURE;
    }

    int result = EXIT_SUCCESS;
    RocdecBitstreamReader bs_reader_handle = nullptr;
    rocDecVideoCodec codec = rocDecVideoCodec_NumCodecs;
    rocDecStatus rocdecode_status = rocDecCreateBitstreamReader(&bs_reader_handle, path);
    if (rocdecode_status == ROCDEC_SUCCESS) {
        rocdecode_status = rocDecGetBitstreamCodecType(bs_reader_handle, &codec);
    }
    if (rocdecode_status != ROCDEC_SUCCESS || codec != rocDecVideoCodec_AV1) {
        std::cerr << "Expected an AV1 bitstream reader but got status " << rocdecode_status << " and codec " << codec << std::endl;
        result = EXIT_FAILURE;
    } else {
        uint8_t *pic_data = nullptr;
        int pic_size = -1;
        int64_t pts = 0;
        rocdecode_status = rocDecGetBitstreamPicData(bs_reader_handle, &pic_data, &pic_size, &pts);
        if (rocdecode_status != ROCDEC_SUCCESS) {
            std::cerr << "Expected ROCDEC_SUCCESS reading the 32 MiB frame but got " << rocDecGetErrorName(rocdecode_status) << std::endl;
            result = EXIT_FAILURE;
        } else if (pic_size != static_cast<int>(frame.size()) || !pic_data || memcmp(pic_data, frame.data(), frame.size()) != 0) {
            std::cerr << "Expected the whole " << frame.size() << "-byte frame but got " << pic_size << " bytes"
                      << (pic_size == static_cast<int>(frame.size()) ? " that differ" : "") << std::endl;
            result = EXIT_FAILURE;
        } else {
            // The next read is the end of the stream.
            rocdecode_status = rocDecGetBitstreamPicData(bs_reader_handle, &pic_data, &pic_size, &pts);
            if (rocdecode_status != ROCDEC_SUCCESS || pic_size != 0) {
                std::cerr << "Expected the end of the stream after the frame but got status " << rocdecode_status << " and size "
                          << pic_size << std::endl;
                result = EXIT_FAILURE;
            }
        }
    }
    if (bs_reader_handle) {
        rocDecDestroyBitstreamReader(bs_reader_handle);
    }
    std::remove(path);
    return result;
}

int RocDecodeApiNegativeTests::RunTests() {
    if (TestInvalidCreateDecoder() || TestCreateDecoderSizeOutsideCaps() || TestInvalidDestroyDecoder() || TestInvalidGetDecoderCaps() || TestInvalidDecodeFrame() ||
        TestDecodeFrameKeepsPicParams() || TestDecodeFrameMissingData() ||
        TestInvalidGetDecodeStatus() || TestInvalidReconfigureDecoder() || TestFailedReconfigureDecoder() ||
        TestinvalidGetVideoFrame() || TestinvalidGetErrorName() ||
        TestinvalidCreateVideoParser() || TestinvalidParseVideoData() || TestParseVideoDataNotifyEos() || TestParseVideoDataFormatChange() ||
        TestParseVideoDataColorDescription() ||
        TestinvalidDestroyVideoParser() ||
        TestinvalidCreateBitstreamReader() || TestinvalidGetBitstreamCodecType() || TestinvalidGetBitstreamBitDepth() ||
        TestinvalidGetBitstreamPicData() || TestBitstreamReaderIvfPts() || TestinvalidDestroyBitstreamReader() || TestMalformedBitstreamFiles() ||
        TestBitstreamReaderLargeIvfFrame()) {
            std::cerr << "One or more negative tests failed." << std::endl;
            return EXIT_FAILURE;
        } else {
            return EXIT_SUCCESS;
        }
}