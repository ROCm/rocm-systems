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

// stream_probe: run only the rocDecode parser over video streams and report, per stream,
// what the decoder would be asked to do. It finds conformance streams that exercise
// particular decoder paths, for example:
//   - streams that reconfigure the decoder: more than one sequence callback, with or without
//     a coded size or display area change;
//   - AV1 streams decoded with film grain into a separate output surface
//     (current_display_picture differs from curr_pic_idx).
// No decoder is created and nothing is decoded, so it does not use the GPU.
//
// Output, one line per input file:
//   <file> sequences=N coded_sizes=N display_changes=N pictures=N displayed=N grain=N fg_surface=N sizes=[WxH ...]

#include <algorithm>
#include <cstdio>
#include <exception>
#include <set>
#include <string>
#include <utility>
#include "video_demuxer.h"
#include "rocdecode/rocparser.h"

namespace {

struct StreamStats {
    rocDecVideoCodec codec = rocDecVideoCodec_HEVC;
    int sequences = 0;
    std::set<std::pair<uint32_t, uint32_t>> coded_sizes;
    int display_changes = 0;                 // sequence callbacks whose display area differs from the previous one
    bool have_display = false;
    int display[4] = {};                     // left, top, right, bottom of the previous sequence
    std::string size_log;                    // coded size of each sequence, in order (truncated)
    int pictures = 0;                        // pictures sent for decoding
    int displayed = 0;                       // pictures sent for display
    int grain_pictures = 0;                  // AV1: film grain applied to the picture
    int film_grain_surface = 0;              // AV1: decoded into a separate film-grain output surface
};

int ROCDECAPI HandleSequence(void *user_data, RocdecVideoFormat *format) {
    StreamStats &s = *static_cast<StreamStats *>(user_data);
    s.sequences++;
    s.coded_sizes.insert({format->coded_width, format->coded_height});
    int display[4] = {format->display_area.left, format->display_area.top, format->display_area.right, format->display_area.bottom};
    if (s.have_display && !std::equal(display, display + 4, s.display)) s.display_changes++;
    std::copy(display, display + 4, s.display);
    s.have_display = true;
    if (s.size_log.size() < 400) {
        if (!s.size_log.empty()) s.size_log += ' ';
        s.size_log += std::to_string(format->coded_width) + "x" + std::to_string(format->coded_height);
    }
    return static_cast<int>(format->min_num_decode_surfaces);
}

int ROCDECAPI HandleDecode(void *user_data, RocdecPicParams *params) {
    StreamStats &s = *static_cast<StreamStats *>(user_data);
    s.pictures++;
    if (s.codec == rocDecVideoCodec_AV1) {
        const RocdecAv1PicParams &av1 = params->pic_params.av1;
        if (av1.film_grain_info.film_grain_info_fields.bits.apply_grain) s.grain_pictures++;
        // 0xFF means no separate film-grain surface.
        if (av1.current_display_picture != 0xFF && av1.current_display_picture != params->curr_pic_idx) s.film_grain_surface++;
    }
    return 1;  // nothing is decoded
}

int ROCDECAPI HandleDisplay(void *user_data, RocdecParserDispInfo *) {
    static_cast<StreamStats *>(user_data)->displayed++;
    return 1;
}

bool ProbeStream(const char *path) {
    VideoDemuxer demuxer(path);
    if (demuxer.GetCodecID() == AV_CODEC_ID_NONE) {
        // The demuxer reports a file it cannot open by logging, not by throwing.
        printf("%s error=cannot_demux\n", path);
        return false;
    }
    StreamStats stats;
    stats.codec = AVCodec2RocDecVideoCodec(demuxer.GetCodecID());

    RocdecParserParams params = {};
    params.codec_type = stats.codec;
    params.max_num_decode_surfaces = 1;      // let the parser choose
    params.max_display_delay = 1;
    params.user_data = &stats;
    params.pfn_sequence_callback = HandleSequence;
    params.pfn_decode_picture = HandleDecode;
    params.pfn_display_picture = HandleDisplay;
    RocdecVideoParser parser = nullptr;
    rocDecStatus status = rocDecCreateVideoParser(&parser, &params);
    if (status != ROCDEC_SUCCESS) {
        printf("%s error=rocDecCreateVideoParser:%s\n", path, rocDecGetErrorName(status));
        return false;
    }
    bool ok = true;
    uint8_t *data = nullptr;
    int size = 0;
    int64_t pts = 0;
    do {
        demuxer.Demux(&data, &size, &pts);
        RocdecSourceDataPacket packet = {};
        packet.payload = data;
        packet.payload_size = static_cast<uint32_t>(size);
        packet.flags = ROCDEC_PKT_TIMESTAMP | (size == 0 ? ROCDEC_PKT_ENDOFSTREAM : 0);
        packet.pts = pts;
        status = rocDecParseVideoData(parser, &packet);
        if (status != ROCDEC_SUCCESS) {
            ok = false;
            break;
        }
    } while (size);
    rocDecDestroyVideoParser(parser);

    printf("%s sequences=%d coded_sizes=%zu display_changes=%d pictures=%d displayed=%d grain=%d fg_surface=%d sizes=[%s]%s\n",
           path, stats.sequences, stats.coded_sizes.size(), stats.display_changes, stats.pictures, stats.displayed,
           stats.grain_pictures, stats.film_grain_surface, stats.size_log.c_str(),
           ok ? "" : (std::string(" error=rocDecParseVideoData:") + rocDecGetErrorName(status)).c_str());
    return ok;
}

}  // namespace

int main(int argc, char **argv) {
    if (argc < 2) {
        fprintf(stderr, "Usage: %s <stream> [<stream> ...]\n"
                        "Runs only the rocDecode parser (no decoding, no GPU) and prints one line per stream:\n"
                        "  <file> sequences=N coded_sizes=N display_changes=N pictures=N displayed=N grain=N fg_surface=N sizes=[WxH ...]\n",
                argv[0]);
        return 2;
    }
    int failures = 0;
    for (int i = 1; i < argc; i++) {
        try {
            if (!ProbeStream(argv[i])) failures++;
        } catch (const std::exception &e) {
            printf("%s error=%s\n", argv[i], e.what());
            failures++;
        }
        fflush(stdout);
    }
    return failures ? 1 : 0;
}
