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

// Regression test: rocDecReconfigureDecoderHost must return when it is called with a new size after
// the host decoder has decoded and displayed frames. It waited forever on a condition variable that
// no thread signals, since the host decoder has no decode thread.
//
// For each codec, the first packets of the installed test stream are decoded with the host decoder.
// The display callback fetches each frame with rocDecGetVideoFrameHost and hashes its luma plane, so
// the runs below are compared frame by frame with two reference runs on fresh decoders: the packets up
// to the first displayed frame followed by an end of stream packet, and the whole stream followed by an
// end of stream packet. The reconfigures are made after the first displayed frame, once the decoder
// knows the stream's size; with frame threading, avcodec holds the first frames back for a few packets.
//   - Between decode calls: the reconfigure with a larger size is made from the main thread, under a
//     watchdog. It must return ROCDEC_SUCCESS and display the frames avcodec still held, as the end of
//     stream packet does; the whole stream, decoded next on the same decoder as a new clip, must then
//     produce the reference frames.
//   - Between decode calls with the current size: the reconfigure must return ROCDEC_SUCCESS and
//     display nothing, and the rest of the stream must produce the reference frames.
//   - From the sequence callback, as the API header asks, with a larger size: it must return
//     ROCDEC_SUCCESS and neither lose nor duplicate a frame.
// The host decoder decodes on the CPU with avcodec, so no GPU is needed. A codec that the installed
// FFmpeg cannot decode is reported as skipped.

#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <string>
#include <thread>
#include <vector>
#include "rocdecode/rocdecode_host.h"
#include "rocdecode/roc_bitstream_reader.h"

struct Packet {
    std::vector<uint8_t> data;
    int64_t pts;
};

struct DecoderState {
    rocDecDecoderHandle decoder = nullptr;
    int seq_callbacks = 0;
    uint32_t width = 0;                    // display size of the current sequence, for hashing the luma plane
    uint32_t height = 0;
    int bytes_per_sample = 1;
    std::vector<uint64_t> luma_hashes;     // one per displayed frame, in display order
    int frame_errors = 0;                  // rocDecGetVideoFrameHost failures in the display callback
    bool reconfigure_in_sequence_callback = false;
    int reconfigure_calls = 0;             // reconfigures made from the sequence callback
    rocDecStatus reconfigure_status = ROCDEC_SUCCESS;
};

static const size_t kMaxPackets = 64;
static const size_t kMaxPacketsToFirstFrame = 32;
static const size_t kMinPacketsAfterFirstFrame = 4;
static const int kReconfigureTimeoutSeconds = 20;
static const uint32_t kSizeIncrease = 64;

static RocdecReconfigureDecoderInfo MakeReconfigureInfo(uint32_t width, uint32_t height) {
    RocdecReconfigureDecoderInfo info = {};
    info.width = width;
    info.height = height;
    info.target_width = width;
    info.target_height = height;
    info.num_decode_surfaces = 4;
    info.display_rect.right = static_cast<int16_t>(width);
    info.display_rect.bottom = static_cast<int16_t>(height);
    info.target_rect.right = static_cast<int16_t>(width);
    info.target_rect.bottom = static_cast<int16_t>(height);
    return info;
}

static int ROCDECAPI SequenceCallback(void *user_data, RocdecVideoFormatHost *format_host) {
    DecoderState *state = static_cast<DecoderState *>(user_data);
    state->seq_callbacks++;
    const RocdecVideoFormat &format = format_host->video_format;
    state->width = format.display_area.right - format.display_area.left;
    state->height = format.display_area.bottom - format.display_area.top;
    state->bytes_per_sample = format.bit_depth_luma_minus8 > 0 ? 2 : 1;
    if (state->reconfigure_in_sequence_callback) {
        RocdecReconfigureDecoderInfo info = MakeReconfigureInfo(state->width + kSizeIncrease, state->height + kSizeIncrease);
        state->reconfigure_calls++;
        state->reconfigure_status = rocDecReconfigureDecoderHost(state->decoder, &info);
    }
    return 1;
}

static int ROCDECAPI DisplayCallback(void *user_data, RocdecParserDispInfo *disp_info) {
    DecoderState *state = static_cast<DecoderState *>(user_data);
    void *planes[3] = {};
    uint32_t line_size[3] = {};
    RocdecProcParams proc_params = {};
    if (rocDecGetVideoFrameHost(state->decoder, disp_info->picture_index, planes, line_size, &proc_params) != ROCDEC_SUCCESS ||
        planes[0] == nullptr) {
        state->frame_errors++;
        return 0;
    }
    // FNV-1a over the visible bytes of the luma plane
    uint64_t hash = 1469598103934665603ull;
    size_t row_bytes = static_cast<size_t>(state->width) * state->bytes_per_sample;
    for (uint32_t y = 0; y < state->height; y++) {
        const uint8_t *row = static_cast<const uint8_t *>(planes[0]) + static_cast<size_t>(y) * line_size[0];
        for (size_t x = 0; x < row_bytes; x++) {
            hash = (hash ^ row[x]) * 1099511628211ull;
        }
    }
    state->luma_hashes.push_back(hash);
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
    if (!ok || packets->size() <= kMinPacketsAfterFirstFrame) {
        fprintf(stderr, "Not enough packets read from %s\n", path.c_str());
        return false;
    }
    return true;
}

// Decodes packets [first, last) and, when end_stream is set, the end of stream packet after them.
static bool Decode(DecoderState *state, const std::vector<Packet> &packets, size_t first, size_t last, bool end_stream,
                   const char *name, const char *what) {
    for (size_t i = first; i < last; i++) {
        RocdecPicParamsHost pic_params = {};
        pic_params.bitstream_data = packets[i].data.data();
        pic_params.bitstream_data_len = static_cast<uint32_t>(packets[i].data.size());
        pic_params.pts = packets[i].pts;
        rocDecStatus status = rocDecDecodeFrameHost(state->decoder, &pic_params);
        if (status != ROCDEC_SUCCESS) {
            printf("  FAIL %s: %s: rocDecDecodeFrameHost failed for packet %zu with %s\n", name, what, i, rocDecGetErrorNameHost(status));
            return false;
        }
    }
    if (end_stream) {
        RocdecPicParamsHost pic_params = {};
        pic_params.flags = ROCDEC_PKT_ENDOFSTREAM;
        rocDecStatus status = rocDecDecodeFrameHost(state->decoder, &pic_params);
        if (status != ROCDEC_SUCCESS) {
            printf("  FAIL %s: %s: rocDecDecodeFrameHost failed for the end of stream packet with %s\n", name, what, rocDecGetErrorNameHost(status));
            return false;
        }
    }
    return true;
}

// Calls rocDecReconfigureDecoderHost on another thread. Without the fix the call never returns, so
// on timeout the process is ended with a failure instead of the test hanging until CTest kills it.
static rocDecStatus ReconfigureWithWatchdog(DecoderState *state, uint32_t width, uint32_t height, const char *name) {
    std::mutex mutex;
    std::condition_variable cv;
    bool done = false;
    rocDecStatus status = ROCDEC_RUNTIME_ERROR;
    std::thread worker([&] {
        RocdecReconfigureDecoderInfo info = MakeReconfigureInfo(width, height);
        rocDecStatus result = rocDecReconfigureDecoderHost(state->decoder, &info);
        std::lock_guard<std::mutex> lock(mutex);
        status = result;
        done = true;
        cv.notify_one();
    });
    std::unique_lock<std::mutex> lock(mutex);
    if (!cv.wait_for(lock, std::chrono::seconds(kReconfigureTimeoutSeconds), [&] { return done; })) {
        printf("  FAIL %s: rocDecReconfigureDecoderHost(%ux%u) did not return within %d s\n", name, width, height, kReconfigureTimeoutSeconds);
        printf("rocDecode host reconfigure test failed\n");
        fflush(stdout);
        std::_Exit(1);
    }
    lock.unlock();
    worker.join();
    return status;
}

static bool Check(bool condition, const char *name, const char *what) {
    if (!condition) {
        printf("  FAIL %s: %s\n", name, what);
    }
    return condition;
}

static bool SameFrames(const std::vector<uint64_t> &got, const std::vector<uint64_t> &expected, const char *name, const char *what) {
    if (got == expected) {
        return true;
    }
    printf("  FAIL %s: %s: displayed %zu frames, expected %zu", name, what, got.size(), expected.size());
    for (size_t i = 0; i < got.size() && i < expected.size(); i++) {
        if (got[i] != expected[i]) {
            printf(", first different frame at %zu", i);
            break;
        }
    }
    printf("\n");
    return false;
}

static void Append(std::vector<uint64_t> *to, const std::vector<uint64_t> &from) {
    to->insert(to->end(), from.begin(), from.end());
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

    // How many packets the decoder needs before it displays its first frame
    size_t first = 0;
    bool ok = true;
    {
        DecoderState probe;
        rocDecStatus status = CreateDecoder(codec, &probe);
        if (status == ROCDEC_NOT_SUPPORTED) {
            printf("  SKIP %s: the installed FFmpeg has no decoder for this codec\n", name);
            return -1;
        }
        if (status != ROCDEC_SUCCESS) {
            printf("  FAIL %s: rocDecCreateDecoderHost failed\n", name);
            return 0;
        }
        while (ok && probe.luma_hashes.empty() && first < packets.size() && first < kMaxPacketsToFirstFrame) {
            ok = Decode(&probe, packets, first, first + 1, false, name, "probe");
            first++;
        }
        rocDecDestroyDecoderHost(probe.decoder);
        ok &= Check(!probe.luma_hashes.empty(), name, "no frame displayed for the first packets");
        ok &= Check(first + kMinPacketsAfterFirstFrame <= packets.size(), name, "too few packets left after the first displayed frame");
        if (!ok) {
            printf("  FAIL %s\n", name);
            return 0;
        }
    }

    // Reference runs
    DecoderState ref_first, ref_all;
    if (CreateDecoder(codec, &ref_first) != ROCDEC_SUCCESS || CreateDecoder(codec, &ref_all) != ROCDEC_SUCCESS) {
        printf("  FAIL %s: rocDecCreateDecoderHost failed\n", name);
        return 0;
    }
    ok &= Decode(&ref_first, packets, 0, first, true, name, "reference, first packets");
    ok &= Decode(&ref_all, packets, 0, packets.size(), true, name, "reference, whole stream");
    printf("  reference: first frame after %zu packets, %zu frames for those packets, %zu frames for the whole stream of %zu packets\n",
           first, ref_first.luma_hashes.size(), ref_all.luma_hashes.size(), packets.size());
    ok &= Check(ref_first.frame_errors == 0 && ref_all.frame_errors == 0, name, "reference: rocDecGetVideoFrameHost failed in the display callback");
    ok &= Check(!ref_first.luma_hashes.empty() && ref_all.luma_hashes.size() > ref_first.luma_hashes.size(), name, "reference: too few frames displayed");
    ok &= Check(ref_first.width > 0 && ref_first.height > 0, name, "reference: the sequence callback reported no display size");
    rocDecDestroyDecoderHost(ref_first.decoder);
    rocDecDestroyDecoderHost(ref_all.decoder);
    if (!ok) {
        printf("  FAIL %s\n", name);
        return 0;
    }
    uint32_t width = ref_first.width, height = ref_first.height;
    rocDecStatus status;

    // New size between decode calls, then the whole stream again as a new clip on the same decoder
    {
        const char *what = "new size between decode calls";
        printf(" %s:\n", what);
        DecoderState state;
        ok &= Check(CreateDecoder(codec, &state) == ROCDEC_SUCCESS, name, "rocDecCreateDecoderHost failed");
        if (state.decoder) {
            ok &= Decode(&state, packets, 0, first, false, name, what);
            status = ReconfigureWithWatchdog(&state, width + kSizeIncrease, height + kSizeIncrease, name);
            printf("  rocDecReconfigureDecoderHost returned %s, %zu frames displayed so far\n", rocDecGetErrorNameHost(status), state.luma_hashes.size());
            ok &= Check(status == ROCDEC_SUCCESS, name, "rocDecReconfigureDecoderHost with a new size between decode calls failed");
            ok &= SameFrames(state.luma_hashes, ref_first.luma_hashes, name, "frames displayed by the reconfigure");
            ok &= Decode(&state, packets, 0, packets.size(), true, name, "whole stream after the reconfigure");
            std::vector<uint64_t> expected = ref_first.luma_hashes;
            Append(&expected, ref_all.luma_hashes);
            ok &= SameFrames(state.luma_hashes, expected, name, "frames displayed after decoding the whole stream following the reconfigure");
            ok &= Check(state.frame_errors == 0, name, "rocDecGetVideoFrameHost failed in the display callback");
            rocDecDestroyDecoderHost(state.decoder);
        }
    }

    // Current size between decode calls, then the rest of the stream
    {
        const char *what = "current size between decode calls";
        printf(" %s:\n", what);
        DecoderState state;
        ok &= Check(CreateDecoder(codec, &state) == ROCDEC_SUCCESS, name, "rocDecCreateDecoderHost failed");
        if (state.decoder) {
            ok &= Decode(&state, packets, 0, first, false, name, what);
            size_t displayed_before = state.luma_hashes.size();
            status = ReconfigureWithWatchdog(&state, width, height, name);
            printf("  rocDecReconfigureDecoderHost returned %s, %zu frames displayed so far\n", rocDecGetErrorNameHost(status), state.luma_hashes.size());
            ok &= Check(status == ROCDEC_SUCCESS, name, "rocDecReconfigureDecoderHost with the current size between decode calls failed");
            ok &= Check(state.luma_hashes.size() == displayed_before, name, "a reconfigure with the current size displayed frames");
            ok &= Decode(&state, packets, first, packets.size(), true, name, "rest of the stream after the reconfigure");
            ok &= SameFrames(state.luma_hashes, ref_all.luma_hashes, name, "frames displayed after a reconfigure with the current size");
            ok &= Check(state.frame_errors == 0, name, "rocDecGetVideoFrameHost failed in the display callback");
            rocDecDestroyDecoderHost(state.decoder);
        }
    }

    // New size from the sequence callback
    {
        const char *what = "new size from the sequence callback";
        printf(" %s:\n", what);
        DecoderState state;
        state.reconfigure_in_sequence_callback = true;
        ok &= Check(CreateDecoder(codec, &state) == ROCDEC_SUCCESS, name, "rocDecCreateDecoderHost failed");
        if (state.decoder) {
            ok &= Decode(&state, packets, 0, packets.size(), true, name, what);
            printf("  %d sequence callbacks, rocDecReconfigureDecoderHost returned %s, %zu frames displayed\n",
                   state.seq_callbacks, rocDecGetErrorNameHost(state.reconfigure_status), state.luma_hashes.size());
            ok &= Check(state.reconfigure_calls == state.seq_callbacks && state.reconfigure_calls > 0, name, "the sequence callback was not called");
            ok &= Check(state.reconfigure_status == ROCDEC_SUCCESS, name, "rocDecReconfigureDecoderHost from the sequence callback failed");
            ok &= SameFrames(state.luma_hashes, ref_all.luma_hashes, name, "frames displayed with a reconfigure from the sequence callback");
            ok &= Check(state.frame_errors == 0, name, "rocDecGetVideoFrameHost failed in the display callback");
            rocDecDestroyDecoderHost(state.decoder);
        }
    }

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
        printf("rocDecode host reconfigure test skipped: the installed FFmpeg decodes none of the test streams\n");
        return 77;
    }
    printf("rocDecode host reconfigure test %s\n", ok ? "passed" : "failed");
    return ok ? 0 : 1;
}
