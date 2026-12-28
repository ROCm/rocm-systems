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
//   - streams whose format changes mid-stream (format_changes, broken down by parameter) and, of
//     those, the ones that make RocVideoDecoder call rocDecReconfigureDecoder (decoder_reconfigs);
//   - AV1 streams decoded with film grain into a separate output surface
//     (current_display_picture differs from curr_pic_idx).
// No decoder is created and nothing is decoded, so it does not use the GPU.
//
// Output, one line per input file:
//   <file> sequences=N format_changes=N decoder_reconfigs=N coded_sizes=N size_changes=N display_changes=N depth_changes=N
//          surface_changes=N chroma_changes=N format=<bits>bit/<chroma> surfaces=N pictures=N displayed=N
//          grain=N fg_surface=N sizes=[WxH ...]

#include <algorithm>
#include <cstdio>
#include <exception>
#include <filesystem>
#include <set>
#include <string>
#include <utility>
#include "video_demuxer.h"
#include "rocdecode/rocparser.h"

namespace {

// The sequence parameters RocVideoDecoder::ReconfigureDecoder compares to decide whether to
// reconfigure, plus the chroma format, which the decoder cannot change.
struct SequenceFormat {
    uint32_t coded_width = 0, coded_height = 0;
    int display[4] = {};                     // left, top, right, bottom
    int bit_depth = 0;
    rocDecVideoChromaFormat chroma = rocDecVideoChromaFormat_420;
    uint32_t surfaces = 0;                   // min_num_decode_surfaces
};

struct StreamStats {
    rocDecVideoCodec codec = rocDecVideoCodec_HEVC;
    int sequences = 0;
    SequenceFormat first, previous;
    // Sequence callbacks after the first that change at least one parameter, and how many
    // change each one. A callback with no change needs no reconfigure.
    int format_changes = 0;
    // Of those, the ones RocVideoDecoder passes to rocDecReconfigureDecoder: a coded size, bit
    // depth or decode surface change for which the parser asks for new surfaces. A display
    // area change alone, ROCDEC_RECONFIG_KEEP_SURFACES and a chroma change (unsupported) don't.
    int decoder_reconfigs = 0;
    int size_changes = 0;
    int display_changes = 0;
    int depth_changes = 0;
    int surface_changes = 0;
    int chroma_changes = 0;                  // not supported by the decoder
    std::set<std::pair<uint32_t, uint32_t>> coded_sizes;
    std::string size_log;                    // coded size of each sequence, in order (truncated)
    int pictures = 0;                        // pictures sent for decoding
    int displayed = 0;                       // pictures sent for display
    int grain_pictures = 0;                  // AV1: film grain applied to the picture
    int film_grain_surface = 0;              // AV1: decoded into a separate film-grain output surface
};

const char *ChromaName(rocDecVideoChromaFormat chroma) {
    switch (chroma) {
        case rocDecVideoChromaFormat_Monochrome: return "400";
        case rocDecVideoChromaFormat_420: return "420";
        case rocDecVideoChromaFormat_422: return "422";
        case rocDecVideoChromaFormat_444: return "444";
        default: return "unknown";
    }
}

int ROCDECAPI HandleSequence(void *user_data, RocdecVideoFormat *format) {
    StreamStats &s = *static_cast<StreamStats *>(user_data);
    SequenceFormat f;
    f.coded_width = format->coded_width;
    f.coded_height = format->coded_height;
    f.display[0] = format->display_area.left;
    f.display[1] = format->display_area.top;
    f.display[2] = format->display_area.right;
    f.display[3] = format->display_area.bottom;
    f.bit_depth = format->bit_depth_luma_minus8 + 8;
    f.chroma = format->chroma_format;
    f.surfaces = format->min_num_decode_surfaces;
    if (s.sequences == 0) {
        s.first = f;
    } else {
        const SequenceFormat &p = s.previous;
        bool size = f.coded_width != p.coded_width || f.coded_height != p.coded_height;
        bool display = !std::equal(f.display, f.display + 4, p.display);
        bool depth = f.bit_depth != p.bit_depth;
        bool surfaces = f.surfaces != p.surfaces;
        bool chroma = f.chroma != p.chroma;
        s.size_changes += size;
        s.display_changes += display;
        s.depth_changes += depth;
        s.surface_changes += surfaces;
        s.chroma_changes += chroma;
        s.format_changes += size || display || depth || surfaces || chroma;
        s.decoder_reconfigs += (size || depth || surfaces) && !chroma &&
                               format->reconfig_options == ROCDEC_RECONFIG_NEW_SURFACES;
    }
    s.previous = f;
    s.sequences++;
    s.coded_sizes.insert({format->coded_width, format->coded_height});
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
    std::string error;                       // empty if the whole stream was parsed
    uint8_t *data = nullptr;
    int size = 0;
    int64_t pts = 0;
    do {
        demuxer.Demux(&data, &size, &pts);
        // An empty packet also comes back on a demux error; report it rather than finishing the
        // stream early with partial counts.
        if (demuxer.DemuxFailed()) {
            error = "demux_failed";
            break;
        }
        RocdecSourceDataPacket packet = {};
        packet.payload = data;
        packet.payload_size = static_cast<uint32_t>(size);
        packet.flags = ROCDEC_PKT_TIMESTAMP | (size == 0 ? ROCDEC_PKT_ENDOFSTREAM : 0);
        packet.pts = pts;
        status = rocDecParseVideoData(parser, &packet);
        if (status != ROCDEC_SUCCESS) {
            error = std::string("rocDecParseVideoData:") + rocDecGetErrorName(status);
            break;
        }
    } while (size);
    rocDecDestroyVideoParser(parser);
    // Nothing to decode, e.g. a truncated or corrupted stream: videoDecode fails such a stream
    // with "No frames were decoded!", so report it instead of exiting 0.
    if (error.empty() && stats.pictures == 0) error = "no_pictures";

    printf("%s sequences=%d format_changes=%d decoder_reconfigs=%d coded_sizes=%zu size_changes=%d display_changes=%d depth_changes=%d "
           "surface_changes=%d chroma_changes=%d format=%s surfaces=%u pictures=%d displayed=%d grain=%d "
           "fg_surface=%d sizes=[%s]%s\n",
           path, stats.sequences, stats.format_changes, stats.decoder_reconfigs, stats.coded_sizes.size(), stats.size_changes, stats.display_changes,
           stats.depth_changes, stats.surface_changes, stats.chroma_changes,
           stats.sequences ? (std::to_string(stats.first.bit_depth) + "bit/" + ChromaName(stats.first.chroma)).c_str() : "none",
           stats.first.surfaces, stats.pictures, stats.displayed,
           stats.grain_pictures, stats.film_grain_surface, stats.size_log.c_str(),
           error.empty() ? "" : (" error=" + error).c_str());
    return error.empty();
}

}  // namespace

int main(int argc, char **argv) {
    if (argc < 2) {
        fprintf(stderr, "Usage: %s <stream> [<stream> ...]\n"
                        "Runs only the rocDecode parser (no decoding, no GPU) and prints one line per stream:\n"
                        "  <file> sequences=N format_changes=N decoder_reconfigs=N coded_sizes=N size_changes=N display_changes=N depth_changes=N\n"
                        "         surface_changes=N chroma_changes=N format=<bits>bit/<chroma> surfaces=N pictures=N displayed=N\n"
                        "         grain=N fg_surface=N sizes=[WxH ...]\n",
                argv[0]);
        return 2;
    }
    int failures = 0;
    for (int i = 1; i < argc; i++) {
        std::error_code ec;
        if (std::filesystem::is_directory(argv[i], ec)) {
            std::string dir = argv[i];
            while (dir.size() > 1 && dir.back() == '/') dir.pop_back();
            printf("%s error=is_a_directory (pass the stream files, e.g. %s/*)\n", argv[i], dir.c_str());
            failures++;
            continue;
        }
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
