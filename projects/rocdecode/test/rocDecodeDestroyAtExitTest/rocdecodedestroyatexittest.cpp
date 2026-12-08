/*
Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.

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

// Regression test: a decoder destroyed from the destructor of a static object, after main()
// returns. On Linux that destructor runs after rocDecode's internal VaContext singleton, which the
// first rocDecGetDecoderCaps or rocDecCreateDecoder call creates (here, the rocDecGetDecoderCaps
// call in main()), so it is destroyed first. The decoder must still be able to make its VA teardown
// calls at that point and the process must exit normally.
// (On Windows, rocdecode.dll is detached after the executable's static destructors, so the test
// passes without exercising that ordering.)

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include "rocdecode/rocdecode.h"

class DecoderOwner {
public:
    ~DecoderOwner() {
        if (!decoder_) {
            return;
        }
        rocDecStatus status = rocDecDestroyDecoder(decoder_);
        if (status != ROCDEC_SUCCESS) {
            fprintf(stderr, "rocDecDestroyDecoder from a static destructor failed: %s\n", rocDecGetErrorName(status));
            std::_Exit(1);
        }
        printf("rocDecDestroyDecoder from a static destructor succeeded\n");
    }
    rocDecDecoderHandle decoder_ = nullptr;
};

// Constructed before main(), so destroyed after any function-local static created inside main().
static DecoderOwner g_decoder_owner;

int main() {
    RocdecDecodeCaps caps;
    memset(&caps, 0, sizeof(caps));
    caps.device_id = 0;
    caps.codec_type = rocDecVideoCodec_HEVC;
    caps.chroma_format = rocDecVideoChromaFormat_420;
    caps.bit_depth_minus_8 = 0;
    rocDecStatus status = rocDecGetDecoderCaps(&caps);
    if (status != ROCDEC_SUCCESS) {
        fprintf(stderr, "rocDecGetDecoderCaps failed: %s\n", rocDecGetErrorName(status));
        return 1;
    }
    if (!caps.is_supported) {
        printf("Codec not supported on GPU, skipping!\n");
        return 77;
    }

    RocDecoderCreateInfo create_info;
    memset(&create_info, 0, sizeof(create_info));
    create_info.device_id = 0;
    create_info.codec_type = rocDecVideoCodec_HEVC;
    create_info.chroma_format = rocDecVideoChromaFormat_420;
    create_info.bit_depth_minus_8 = 0;
    create_info.output_format = rocDecVideoSurfaceFormat_NV12;
    create_info.width = create_info.max_width = create_info.target_width = 1920;
    create_info.height = create_info.max_height = create_info.target_height = 1080;
    create_info.num_decode_surfaces = 6;
    create_info.num_output_surfaces = 1;
    status = rocDecCreateDecoder(&g_decoder_owner.decoder_, &create_info);
    if (status != ROCDEC_SUCCESS) {
        fprintf(stderr, "rocDecCreateDecoder failed: %s\n", rocDecGetErrorName(status));
        return 1;
    }
    printf("Decoder created; it will be destroyed from a static destructor after main() returns\n");
    return 0;
}
