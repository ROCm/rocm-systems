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

// Regression test: rocDecGetDecodeStatusHost must report the status of the frame being displayed.
// It returned ROCDEC_SUCCESS for that frame without writing RocdecDecodeStatus, so an app read
// whatever its struct held before the call: 0 (rocDecodeStatus_Invalid) for a zeroed struct, which
// a correct app treats as not decoded. It also returned ROCDEC_RUNTIME_ERROR for any other index,
// where rocDecGetVideoFrameHost returns ROCDEC_INVALID_PARAMETER.
//
// For each codec, the first packets of the installed test stream are decoded with the host decoder.
// The display callback fills a RocdecDecodeStatus with a byte pattern and calls
// rocDecGetDecodeStatusHost for the displayed frame's picture_index: the call must return
// ROCDEC_SUCCESS and set decode_status to rocDecodeStatus_Success. The callback also calls it for
// two other indices, which must return ROCDEC_INVALID_PARAMETER and leave the struct unchanged, and
// with a null RocdecDecodeStatus pointer, which must return ROCDEC_INVALID_PARAMETER. Before any
// frame has been displayed, there is no frame to report on: the call must fail and leave the struct
// unchanged.
// The host decoder decodes on the CPU with avcodec, so no GPU is needed. A codec that the installed
// FFmpeg cannot decode is reported as skipped.

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>
#include "rocdecode/rocdecode_host.h"
#include "rocdecode/roc_bitstream_reader.h"

struct Packet {
    std::vector<uint8_t> data;
    int64_t pts;
};

struct DecoderState {
    rocDecDecoderHandle decoder = nullptr;
    int displayed = 0;                  // frames passed to the display callback
    int status_errors = 0;              // displayed frames whose status call didn't return ROCDEC_SUCCESS
    int unwritten = 0;                  // displayed frames whose status call left the struct unchanged
    int wrong_status = 0;               // displayed frames with a decode_status other than Success
    int bad_index_errors = 0;           // other indices not rejected with ROCDEC_INVALID_PARAMETER
    int bad_index_writes = 0;           // other indices for which the struct was written
    int null_status_errors = 0;         // null decode_status not rejected with ROCDEC_INVALID_PARAMETER
};

static const size_t kMaxPackets = 32;
static const uint8_t kFillByte = 0x5a;

static void FillStatus(RocdecDecodeStatus *status) {
    memset(status, kFillByte, sizeof(*status));
}

static bool StatusUnchanged(const RocdecDecodeStatus *status) {
    RocdecDecodeStatus filled;
    FillStatus(&filled);
    return memcmp(status, &filled, sizeof(filled)) == 0;
}

static int ROCDECAPI SequenceCallback(void *, RocdecVideoFormatHost *) {
    return 1;
}

static int ROCDECAPI DisplayCallback(void *user_data, RocdecParserDispInfo *disp_info) {
    DecoderState *state = static_cast<DecoderState *>(user_data);
    state->displayed++;
    int pic_idx = disp_info->picture_index;

    RocdecDecodeStatus status;
    FillStatus(&status);
    rocDecStatus result = rocDecGetDecodeStatusHost(state->decoder, pic_idx, &status);
    if (result != ROCDEC_SUCCESS) {
        state->status_errors++;
    } else if (StatusUnchanged(&status)) {
        state->unwritten++;
    } else if (status.decode_status != rocDecodeStatus_Success) {
        state->wrong_status++;
    }

    // Any index other than the displayed frame's is unknown to the host decoder, whatever its value.
    const int other_indices[] = {pic_idx + 1, -1};
    for (int other : other_indices) {
        FillStatus(&status);
        result = rocDecGetDecodeStatusHost(state->decoder, other, &status);
        if (result != ROCDEC_INVALID_PARAMETER) {
            state->bad_index_errors++;
        }
        if (!StatusUnchanged(&status)) {
            state->bad_index_writes++;
        }
    }

    // Once per stream: the library logs each rejected null pointer at Critical level.
    if (state->displayed == 1 && rocDecGetDecodeStatusHost(state->decoder, pic_idx, nullptr) != ROCDEC_INVALID_PARAMETER) {
        state->null_status_errors++;
    }
    return 1;
}

static rocDecStatus CreateDecoder(rocDecVideoCodec codec, DecoderState *state) {
    // As in the FFMpegVideoDecoder utility class, the size and format are placeholders: the host decoder
    // reports the stream's own through the sequence callback.
    RocDecoderHostCreateInfo create_info = {};
    create_info.codec_type = codec;
    create_info.num_decode_threads = 0;
    create_info.width = create_info.max_width = create_info.target_width = 1920;
    create_info.height = create_info.max_height = create_info.target_height = 1080;
    create_info.display_rect.right = 1920;
    create_info.display_rect.bottom = 1080;
    create_info.chroma_format = rocDecVideoChromaFormat_420;
    create_info.output_format = rocDecVideoSurfaceFormat_YUV420;
    create_info.num_output_surfaces = 1;
    create_info.user_data = state;
    create_info.pfn_sequence_callback = SequenceCallback;
    create_info.pfn_display_picture = DisplayCallback;
    return rocDecCreateDecoderHost(&state->decoder, &create_info);
}

static bool ReadPackets(const std::string &path, rocDecVideoCodec *codec, std::vector<Packet> *packets) {
    RocdecBitstreamReader reader;
    if (rocDecCreateBitstreamReader(&reader, path.c_str()) != ROCDEC_SUCCESS) {
        fprintf(stderr, "Cannot open %s\n", path.c_str());
        return false;
    }
    bool ok = rocDecGetBitstreamCodecType(reader, codec) == ROCDEC_SUCCESS;
    while (ok && packets->size() < kMaxPackets) {
        uint8_t *data = nullptr;
        int size = 0;
        int64_t pts = 0;
        if (rocDecGetBitstreamPicData(reader, &data, &size, &pts) != ROCDEC_SUCCESS || size <= 0) {
            break;
        }
        packets->push_back({std::vector<uint8_t>(data, data + size), pts});
    }
    rocDecDestroyBitstreamReader(reader);
    if (!ok || packets->empty()) {
        fprintf(stderr, "No packets read from %s\n", path.c_str());
        return false;
    }
    return true;
}

static bool Check(bool condition, const char *name, const char *what) {
    if (!condition) {
        printf("  FAIL %s: %s\n", name, what);
    }
    return condition;
}

static bool CheckCount(int count, const char *name, const char *what) {
    if (count) {
        printf("  FAIL %s: %d %s\n", name, count, what);
    }
    return count == 0;
}

// Returns 1 if the codec passes, 0 if it fails, and -1 if the installed FFmpeg cannot decode it.
static int RunCodec(const char *name, const std::string &path) {
    printf("%s: %s\n", name, path.c_str());
    rocDecVideoCodec codec;
    std::vector<Packet> packets;
    if (!ReadPackets(path, &codec, &packets)) {
        printf("  FAIL %s\n", name);
        return 0;
    }
    DecoderState state;
    rocDecStatus status = CreateDecoder(codec, &state);
    if (status == ROCDEC_NOT_SUPPORTED) {
        printf("  SKIP %s: the installed FFmpeg has no decoder for this codec\n", name);
        return -1;
    }
    if (status != ROCDEC_SUCCESS) {
        printf("  FAIL %s: rocDecCreateDecoderHost failed\n", name);
        return 0;
    }
    bool ok = true;

    // No frame has been displayed yet, so there is no frame whose status could be reported.
    RocdecDecodeStatus decode_status;
    FillStatus(&decode_status);
    status = rocDecGetDecodeStatusHost(state.decoder, 0, &decode_status);
    ok &= Check(status != ROCDEC_SUCCESS, name, "status call succeeded before any frame was displayed");
    ok &= Check(StatusUnchanged(&decode_status), name, "status call wrote the struct before any frame was displayed");

    for (size_t i = 0; i < packets.size(); i++) {
        RocdecPicParamsHost pic_params = {};
        pic_params.bitstream_data = packets[i].data.data();
        pic_params.bitstream_data_len = static_cast<uint32_t>(packets[i].data.size());
        pic_params.pts = packets[i].pts;
        if (rocDecDecodeFrameHost(state.decoder, &pic_params) != ROCDEC_SUCCESS) {
            printf("  FAIL %s: rocDecDecodeFrameHost failed for packet %zu\n", name, i);
            ok = false;
            break;
        }
    }
    if (ok) {
        // Drain the frames avcodec still holds for reordering.
        RocdecPicParamsHost eos = {};
        eos.flags = ROCDEC_PKT_ENDOFSTREAM;
        ok &= Check(rocDecDecodeFrameHost(state.decoder, &eos) == ROCDEC_SUCCESS, name, "rocDecDecodeFrameHost failed for the end of stream packet");
    }
    rocDecDestroyDecoderHost(state.decoder);

    printf("  %d frames displayed\n", state.displayed);
    ok &= Check(state.displayed > 0, name, "no frame displayed");
    ok &= CheckCount(state.status_errors, name, "displayed frames for which rocDecGetDecodeStatusHost failed");
    ok &= CheckCount(state.unwritten, name, "displayed frames for which rocDecGetDecodeStatusHost returned success but left decode_status unwritten");
    ok &= CheckCount(state.wrong_status, name, "displayed frames with a decode_status other than rocDecodeStatus_Success");
    ok &= CheckCount(state.bad_index_errors, name, "calls for an unknown picture index not rejected with ROCDEC_INVALID_PARAMETER");
    ok &= CheckCount(state.bad_index_writes, name, "calls for an unknown picture index that wrote decode_status");
    ok &= CheckCount(state.null_status_errors, name, "calls with a null decode_status not rejected with ROCDEC_INVALID_PARAMETER");
    printf("  %s %s\n", ok ? "PASS" : "FAIL", name);
    return ok ? 1 : 0;
}

static void ShowHelp(const char *program) {
    printf("Usage: %s -d <directory with the AMD_driving_virtual_20 test streams>\n", program);
}

int main(int argc, char **argv) {
    std::string dir;
    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "-d") && i + 1 < argc) {
            dir = argv[++i];
        } else {
            ShowHelp(argv[0]);
            return 1;
        }
    }
    if (dir.empty()) {
        ShowHelp(argv[0]);
        return 1;
    }
    const char *streams[][2] = {
        {"AVC", "AMD_driving_virtual_20-H264.264"},
        {"HEVC", "AMD_driving_virtual_20-H265.265"},
        {"AV1", "AMD_driving_virtual_20-AV1.ivf"},
        {"VP9", "AMD_driving_virtual_20-VP9.ivf"},
    };
    bool ok = true;
    int tested = 0;
    for (auto &stream : streams) {
        int result = RunCodec(stream[0], dir + "/" + stream[1]);
        if (result >= 0) {
            tested++;
            ok &= result == 1;
        }
    }
    if (tested == 0) {
        printf("rocDecode host decode status test skipped: the installed FFmpeg decodes none of the test streams\n");
        return 77;
    }
    printf("rocDecode host decode status test %s\n", ok ? "passed" : "failed");
    return ok ? 0 : 1;
}
